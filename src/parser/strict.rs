// SPDX-License-Identifier: Apache-2.0 OR MIT
//
//! Opcode boundary checks for strict raw dissection.

use anyhow::{Context, Result, bail};
use memchr::memchr;

use super::{
    AnchorSource, DTYPE_TAG_F32, DTYPE_TAG_I8, DtypeAnchor, DtypeAnchorScan, OP_BINBYTES,
    OP_BINBYTES8, OP_BINGET, OP_BININT, OP_BININT1, OP_BININT2, OP_EMPTY_TUPLE, OP_LONG_BINGET,
    OP_MARK, OP_MEMOIZE, OP_NEWFALSE, OP_NEWTRUE, OP_SHORT_BINBYTES, OP_SHORT_BINUNICODE,
    OP_STACK_GLOBAL, OP_TUPLE, OP_TUPLE1, OP_TUPLE2, OP_TUPLE3, SkippedAnchor, TensorDType,
    parse_shape_backward,
};

const OP_FRAME: u8 = 0x95;
const OP_STOP: u8 = b'.';

pub(super) fn scan_dtype_anchors(bytes: &[u8]) -> Result<DtypeAnchorScan> {
    let mut scan = DtypeAnchorScan::default();
    let mut pending = None;
    let mut previous = None;
    let mut metadata = Vec::new();
    walk_opcodes(bytes, |pos, end, operand| {
        let opcode = bytes[pos];
        if opcode == OP_MEMOIZE {
            return Ok(());
        }
        let prior = previous.replace(opcode);
        if opcode == OP_SHORT_BINUNICODE
            && matches!(prior, Some(OP_STACK_GLOBAL | OP_BINGET | OP_LONG_BINGET))
            && let Some(dtype) = dtype_tag(&bytes[pos..end])
        {
            if let Some(unfinished) = pending.take() {
                scan.skipped.push(missing_payload(unfinished));
            }
            match parse_shape_backward(&metadata, metadata.len()) {
                Ok(shape) => {
                    pending = Some(PendingTensor {
                        tag_pos: pos,
                        dtype,
                        shape,
                        state: State::ExpectFalse,
                    })
                }
                Err(err) => scan.skipped.push(SkippedAnchor {
                    byte_offset: pos as u64,
                    error: err.to_string(),
                }),
            }
        } else if let Some(mut tensor) = pending.take() {
            match tensor.advance(opcode, operand, end) {
                Ok(Some(anchor)) => scan.anchors.push(anchor),
                Ok(None) => pending = Some(tensor),
                Err(error) => scan.skipped.push(SkippedAnchor {
                    byte_offset: tensor.tag_pos as u64,
                    error: error.to_string(),
                }),
            }
        }
        // Reuse the shape decoder across legal frame splits. Only retain
        // contiguous shape and constructor opcodes, never byte string data.
        track_shape_metadata(&mut metadata, &bytes[pos..end]);
        Ok(())
    })?;
    if let Some(unfinished) = pending {
        scan.skipped.push(missing_payload(unfinished));
    }
    Ok(scan)
}

fn track_shape_metadata(metadata: &mut Vec<u8>, instruction: &[u8]) {
    match instruction[0] {
        OP_MARK => {
            metadata.clear();
            metadata.push(OP_MARK);
        }
        OP_BININT | OP_BININT1 | OP_BININT2 | OP_TUPLE | OP_TUPLE1 | OP_TUPLE2 | OP_TUPLE3
        | OP_EMPTY_TUPLE | OP_BINGET | OP_LONG_BINGET | OP_STACK_GLOBAL | OP_SHORT_BINUNICODE => {
            metadata.extend_from_slice(instruction);
        }
        _ => metadata.clear(),
    }
}

fn dtype_tag(tag: &[u8]) -> Option<TensorDType> {
    match tag {
        DTYPE_TAG_F32 => Some(TensorDType::F32),
        DTYPE_TAG_I8 => Some(TensorDType::I8),
        _ => None,
    }
}

fn missing_payload(tensor: PendingTensor) -> SkippedAnchor {
    SkippedAnchor {
        byte_offset: tensor.tag_pos as u64,
        error: "missing ndarray payload".into(),
    }
}

enum State {
    ExpectFalse,
    ExpectTrue,
    ExpectTuple,
    Reduce,
    DtypeBuild,
    FortranFlag,
    Payload,
}

struct PendingTensor {
    tag_pos: usize,
    dtype: TensorDType,
    shape: Vec<u64>,
    state: State,
}

impl PendingTensor {
    // Match the dtype constructor, then its BUILD, the ndarray fortran flag
    // and exactly one byte string. A later array cannot supply missing data.
    fn advance(
        &mut self,
        opcode: u8,
        operand: Option<usize>,
        end: usize,
    ) -> Result<Option<DtypeAnchor>> {
        self.state = match (&self.state, opcode) {
            (State::ExpectFalse, OP_NEWFALSE) => State::ExpectTrue,
            (State::ExpectTrue, OP_NEWTRUE) => State::ExpectTuple,
            (State::ExpectTuple, OP_TUPLE3) => State::Reduce,
            (State::Reduce, b'R') => State::DtypeBuild,
            (State::DtypeBuild, b'b') => State::FortranFlag,
            (State::DtypeBuild, _) => State::DtypeBuild,
            (State::FortranFlag, OP_NEWTRUE | OP_NEWFALSE) => State::Payload,
            (State::Payload, OP_SHORT_BINBYTES | OP_BINBYTES | OP_BINBYTES8) => {
                let start = operand.context("missing byte string operand")?;
                return Ok(Some(DtypeAnchor {
                    tag_pos: self.tag_pos,
                    dtype: self.dtype,
                    source: AnchorSource::Verified {
                        shape: std::mem::take(&mut self.shape),
                        offset: start as u64,
                        nbytes: (end - start) as u64,
                    },
                }));
            }
            (State::FortranFlag | State::Payload, _) => bail!("missing ndarray payload"),
            _ => bail!("malformed dtype postamble"),
        };
        Ok(None)
    }
}

fn walk_opcodes(
    bytes: &[u8],
    mut visit: impl FnMut(usize, usize, Option<usize>) -> Result<()>,
) -> Result<()> {
    let mut cursor = 2; // PROTO and version checked by the caller.
    let mut frame_end = None;
    let mut saw_value = false;
    while let Some(&opcode) = bytes.get(cursor) {
        if frame_end == Some(cursor) {
            frame_end = None;
        }
        let pos = cursor;
        if opcode == OP_FRAME {
            if frame_end.is_some() {
                bail!("unexpected pickle FRAME at {pos:#x}");
            }
            let (body, end) = length_prefixed(bytes, pos, 8)
                .with_context(|| format!("invalid pickle FRAME at {pos:#x}"))?;
            frame_end = Some(end);
            cursor = body;
            continue;
        }
        let (end, operand) = opcode_end(bytes, pos)
            .with_context(|| format!("invalid pickle opcode {opcode:#04x} at {pos:#x}"))?;
        if frame_end.is_some_and(|limit| end > limit) {
            bail!("pickle opcode at {pos:#x} crosses its FRAME boundary");
        }
        visit(pos, end, operand)?;
        if opcode == OP_STOP {
            if !saw_value {
                bail!("pickle STOP before any value");
            }
            if end != bytes.len() {
                bail!("trailing bytes after pickle STOP at {pos:#x}");
            }
            return Ok(());
        }
        saw_value = true;
        cursor = end;
    }
    bail!("truncated pickle stream: missing STOP")
}

fn opcode_end(bytes: &[u8], pos: usize) -> Result<(usize, Option<usize>)> {
    let width = match bytes[pos] {
        // Fixed-size operands.
        b'K' | b'h' | b'q' | 0x82 => 1,
        b'M' | 0x83 => 2,
        b'J' | b'j' | b'r' | 0x84 => 4,
        b'G' => 8,
        // Length-prefixed integers, strings and byte strings.
        b'C' | b'U' | 0x8a | 0x8c => return sized_operand(bytes, pos, 1),
        b'B' | b'T' | b'X' | 0x8b => return sized_operand(bytes, pos, 4),
        0x8d | 0x8e => return sized_operand(bytes, pos, 8),
        // Legacy newline-delimited operands.
        b'F' | b'I' | b'L' | b'P' | b'S' | b'V' | b'g' | b'p' => {
            return Ok((line_end(bytes, pos + 1)?, None));
        }
        b'c' | b'i' => return Ok((line_end(bytes, line_end(bytes, pos + 1)?)?, None)),
        // Stack and container instructions with no immediate operand.
        b'('
        | b')'
        | b'.'
        | b'0'
        | b'1'
        | b'2'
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
        | b's'
        | b't'
        | b'u'
        | b'}'
        | 0x81
        | 0x85..=0x89
        | 0x8f..=0x94 => 0,
        _ => bail!("unsupported protocol 4 opcode"),
    };
    let end = pos + 1 + width;
    if end > bytes.len() {
        bail!("truncated operand");
    }
    Ok((end, None))
}

fn sized_operand(bytes: &[u8], pos: usize, width: usize) -> Result<(usize, Option<usize>)> {
    let (start, end) = length_prefixed(bytes, pos, width)?;
    Ok((end, Some(start)))
}

fn length_prefixed(bytes: &[u8], pos: usize, width: usize) -> Result<(usize, usize)> {
    let start = pos + 1 + width;
    let prefix = bytes.get(pos + 1..start).context("truncated length")?;
    let mut len = [0; 8];
    len[..width].copy_from_slice(prefix);
    let len = usize::try_from(u64::from_le_bytes(len)).context("length does not fit")?;
    let end = start.checked_add(len).context("length overflow")?;
    if end > bytes.len() {
        bail!("declared length exceeds file");
    }
    Ok((start, end))
}

fn line_end(bytes: &[u8], start: usize) -> Result<usize> {
    let width = memchr(b'\n', &bytes[start..]).context("unterminated operand")?;
    Ok(start + width + 1)
}
