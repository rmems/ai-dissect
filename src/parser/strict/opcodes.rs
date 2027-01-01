// SPDX-License-Identifier: Apache-2.0 OR MIT
//
//! Framing and operand bounds for the read-only protocol 4 scanner.

use anyhow::{Context, Result, bail, ensure};
use memchr::memchr;

const FRAME: u8 = 0x95;
const STOP: u8 = b'.';

#[derive(Clone, Copy)]
pub(super) struct Instruction<'a> {
    pub pos: usize,
    pub code: u8,
    pub data: &'a [u8],
    pub end: usize,
}

pub(super) fn walk(
    bytes: &[u8],
    mut visit: impl FnMut(Instruction<'_>, usize) -> Result<()>,
) -> Result<()> {
    let mut cursor = 2; // PROTO and version checked by the caller.
    let mut frame_end = None;
    let mut stack = StackDepth::default();
    while let Some(&code) = bytes.get(cursor) {
        if frame_end == Some(cursor) {
            frame_end = None;
        }
        if code == FRAME {
            let (body, end) = frame_bounds(bytes, cursor, frame_end)?;
            // A truncated final frame can still contain complete tensor rows.
            frame_end = Some(end);
            cursor = body;
            continue;
        }
        let op = instruction(bytes, cursor, frame_end)?;
        if code == STOP {
            return check_stop(op.end, bytes.len(), frame_end, stack.has_result());
        }
        stack
            .advance(code)
            .with_context(|| format!("pickle stack at {cursor:#x}"))?;
        visit(op, stack.values)?;
        cursor = op.end;
    }
    bail!("truncated pickle stream: missing STOP")
}

fn frame_bounds(bytes: &[u8], cursor: usize, frame_end: Option<usize>) -> Result<(usize, usize)> {
    ensure!(
        frame_end.is_none(),
        "unexpected pickle FRAME at {cursor:#x}"
    );
    bounds(bytes, cursor, 8)
}

#[derive(Clone, Copy)]
pub(super) enum MemoOp {
    Read(usize),
    Write(usize),
    Memorize,
}

pub(super) fn memo_op(op: Instruction<'_>) -> Result<Option<MemoOp>> {
    let access = match op.code {
        b'h' | b'g' | b'j' => MemoOp::Read(memo_index(op)?),
        b'p'..=b'r' => MemoOp::Write(memo_index(op)?),
        0x94 => MemoOp::Memorize,
        _ => return Ok(None),
    };
    Ok(Some(access))
}

fn memo_index(op: Instruction<'_>) -> Result<usize> {
    match op.code {
        b'h' | b'q' => Ok(op.data[0] as usize),
        b'j' | b'r' => Ok(u32::from_le_bytes(op.data.try_into().unwrap()) as usize),
        _ => std::str::from_utf8(&op.data[..op.data.len() - 1])?
            .trim()
            .parse()
            .context("invalid textual pickle memo index"),
    }
}

fn check_stop(end: usize, len: usize, frame_end: Option<usize>, has_result: bool) -> Result<()> {
    ensure!(has_result, "pickle STOP has no result");
    ensure!(end == len, "trailing bytes after pickle STOP");
    ensure!(frame_end.unwrap_or(end) == end, "truncated pickle FRAME");
    Ok(())
}

// Track operand counts and MARK depth only. No opcode evaluates an object.
#[derive(Default)]
struct StackDepth {
    values: usize,
    marks: Vec<usize>,
}

impl StackDepth {
    fn has_result(&self) -> bool {
        self.values > self.mark_floor()
    }

    fn mark_floor(&self) -> usize {
        self.marks.last().copied().unwrap_or(0)
    }

    fn advance(&mut self, code: u8) -> Result<()> {
        match code {
            b'(' => self.marks.push(self.values),
            b'0' if !self.has_result() && self.marks.pop().is_some() => {}
            b'1' | b'd' | b'e' | b'i' | b'l' | b'o' | b't' | b'u' | 0x90 | 0x91 => {
                self.finish_mark(code)?;
            }
            _ => self.apply_effect(code)?,
        }
        Ok(())
    }

    fn finish_mark(&mut self, code: u8) -> Result<()> {
        let floor = self.marks.pop().context("missing pickle MARK")?;
        check_mark_items(code, self.values - floor)?;
        self.values = floor;
        match code {
            b'1' => {}
            b'e' | b'u' | 0x90 => ensure!(self.has_result(), "missing pickle container"),
            _ => self.values += 1,
        }
        Ok(())
    }

    fn apply_effect(&mut self, code: u8) -> Result<()> {
        let (pop, push) = stack_effect(code);
        ensure!(
            self.values - self.mark_floor() >= pop,
            "pickle stack underflow"
        );
        self.values = self.values - pop + push;
        Ok(())
    }
}

fn check_mark_items(code: u8, items: usize) -> Result<()> {
    if code == b'o' {
        ensure!(items > 0, "pickle OBJ missing class operand");
    }
    if matches!(code, b'd' | b'u') {
        ensure!(
            items.is_multiple_of(2),
            "odd number of pickle dictionary items"
        );
    }
    Ok(())
}

fn stack_effect(code: u8) -> (usize, usize) {
    match code {
        b'0' => (1, 0),
        b'2' => (1, 2),
        b'Q' | 0x85 | b'p' | b'q' | b'r' | 0x94 => (1, 1),
        b'R' | b'a' | b'b' | 0x81 | 0x86 | 0x93 => (2, 1),
        b's' | 0x87 | 0x92 => (3, 1),
        _ => (0, 1),
    }
}

fn instruction(bytes: &[u8], pos: usize, frame_end: Option<usize>) -> Result<Instruction<'_>> {
    let code = bytes[pos];
    let (start, end) = operand_bounds(bytes, pos)
        .with_context(|| format!("invalid pickle opcode {code:#04x} at {pos:#x}"))?;
    if frame_end.is_some_and(|limit| end > limit) {
        bail!("pickle opcode at {pos:#x} crosses its FRAME boundary");
    }
    let data = bytes.get(start..end).context("truncated pickle operand")?;
    if matches!(code, 0x8c | b'X' | 0x8d) && std::str::from_utf8(data).is_err() {
        bail!("invalid Unicode operand encoding at {pos:#x}");
    }
    Ok(Instruction {
        pos,
        code,
        data,
        end,
    })
}

fn operand_bounds(bytes: &[u8], pos: usize) -> Result<(usize, usize)> {
    match bytes[pos] {
        b'C' | b'U' | 0x8a | 0x8c => bounds(bytes, pos, 1),
        b'B' | b'T' | b'X' | 0x8b => bounds(bytes, pos, 4),
        0x8d | 0x8e => bounds(bytes, pos, 8),
        code => inline_operand(bytes, pos + 1, code),
    }
}

fn inline_operand(bytes: &[u8], start: usize, code: u8) -> Result<(usize, usize)> {
    let end = match code {
        b'F' | b'I' | b'L' | b'P' | b'S' | b'V' | b'g' | b'p' => line_end(bytes, start)?,
        b'c' | b'i' => line_end(bytes, line_end(bytes, start)?)?,
        code => start + fixed_width(code)?,
    };
    Ok((start, end))
}

fn fixed_width(code: u8) -> Result<usize> {
    match code {
        b'K' | b'h' | b'q' | 0x82 => Ok(1),
        b'M' | 0x83 => Ok(2),
        b'J' | b'j' | b'r' | 0x84 => Ok(4),
        b'G' => Ok(8),
        0x81 | 0x85..=0x89 | 0x8f..=0x94 => Ok(0),
        b'('
        | b')'
        | b'.'
        | b'0'..=b'2'
        | b'N'
        | b'Q'
        | b'R'
        | b']'
        | b'a'
        | b'b'
        | b'd'
        | b'e'
        | b'l'
        | b'o'
        | b's'..=b'u'
        | b'}' => Ok(0),
        _ => bail!("unsupported protocol 4 opcode"),
    }
}

fn bounds(bytes: &[u8], pos: usize, width: usize) -> Result<(usize, usize)> {
    let start = pos + 1 + width;
    let prefix = bytes.get(pos + 1..start).context("truncated length")?;
    // BINSTRING and LONG4 encode signed i32 counts, unlike BINBYTES.
    if matches!(bytes[pos], b'T' | 0x8b) && prefix[3] & 0x80 != 0 {
        bail!("negative pickle operand length");
    }
    let mut len = [0; 8];
    len[..width].copy_from_slice(prefix);
    let len = usize::try_from(u64::from_le_bytes(len)).context("length does not fit")?;
    let end = start.checked_add(len).context("length overflow")?;
    Ok((start, end))
}

fn line_end(bytes: &[u8], start: usize) -> Result<usize> {
    let width = memchr(b'\n', &bytes[start..]).context("unterminated operand")?;
    Ok(start + width + 1)
}

#[cfg(test)]
mod tests {
    use super::bounds;

    #[test]
    fn negative_signed_lengths_are_rejected_before_checking_the_file_size() {
        for code in [b'T', 0x8b] {
            let prefix = [code, 0xff, 0xff, 0xff, 0xff];
            let err = bounds(&prefix, 0, 4).unwrap_err();
            assert!(err.to_string().contains("negative pickle operand length"));
        }
    }
}
