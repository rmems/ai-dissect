// SPDX-License-Identifier: Apache-2.0 OR MIT
//
//! Recognize shape tuples and dtype constructor references without evaluating objects.

use std::collections::HashMap;

use anyhow::{Context, Result, bail, ensure};

use super::opcodes::Instruction;
use crate::parser::{
    OP_BINGET, OP_BININT, OP_BININT1, OP_BININT2, OP_EMPTY_TUPLE, OP_LONG_BINGET, OP_MARK,
    OP_MEMOIZE, OP_SHORT_BINUNICODE, OP_STACK_GLOBAL, OP_TUPLE, OP_TUPLE1, OP_TUPLE3,
};

#[derive(Clone, Copy, Default, PartialEq)]
enum Symbol {
    Numpy,
    DtypeName,
    Constructor,
    #[default]
    Other,
}

fn string_symbol(data: &[u8]) -> Symbol {
    match data {
        b"numpy" => Symbol::Numpy,
        b"dtype" => Symbol::DtypeName,
        _ => Symbol::Other,
    }
}

#[derive(Default)]
pub(super) struct Metadata {
    memo: HashMap<usize, Symbol>,
    // Only the module and name immediately preceding STACK_GLOBAL are needed.
    recent: [Symbol; 2],
    integers: Vec<i32>,
    marked: bool,
    shape: Option<Result<Vec<u64>>>,
    since_shape: usize,
}

impl Metadata {
    // MEMOIZE, BINPUT and LONG_BINPUT store the current value without
    // advancing the ndarray grammar. Sparse indices never resize a buffer.
    pub fn store(&mut self, op: Instruction<'_>) -> bool {
        let slot = match op.code {
            OP_MEMOIZE => self.memo.len(),
            b'q' => op.data[0] as usize,
            b'r' => u32::from_le_bytes(op.data.try_into().unwrap()) as usize,
            _ => return false,
        };
        self.memo.insert(slot, self.recent[1]);
        true
    }

    pub fn observe(&mut self, op: Instruction<'_>) {
        let symbol = self.symbol(op);
        self.recent = [self.recent[1], symbol];
        self.since_shape += 1;
        if let Some(value) = integer(op) {
            self.integers.push(value);
            return;
        }
        if matches!(op.code, OP_EMPTY_TUPLE | OP_TUPLE | OP_TUPLE1..=OP_TUPLE3) {
            self.shape = Some(self.decode_shape(op.code));
            self.since_shape = 0;
        }
        self.integers.clear();
        self.marked = op.code == OP_MARK;
    }

    fn symbol(&self, op: Instruction<'_>) -> Symbol {
        match op.code {
            OP_SHORT_BINUNICODE | b'X' | 0x8d => string_symbol(op.data),
            OP_STACK_GLOBAL if self.recent == [Symbol::Numpy, Symbol::DtypeName] => {
                Symbol::Constructor
            }
            OP_BINGET => self.lookup(op.data[0] as usize),
            OP_LONG_BINGET => self.lookup(u32::from_le_bytes(op.data.try_into().unwrap()) as usize),
            _ => Symbol::Other,
        }
    }

    fn lookup(&self, slot: usize) -> Symbol {
        self.memo.get(&slot).copied().unwrap_or_default()
    }

    fn decode_shape(&self, code: u8) -> Result<Vec<u64>> {
        let rank = match code {
            OP_EMPTY_TUPLE => 0,
            OP_TUPLE => {
                ensure!(self.marked, "missing shape MARK");
                self.integers.len()
            }
            _ => usize::from(code - OP_TUPLE1 + 1),
        };
        let start = self
            .integers
            .len()
            .checked_sub(rank)
            .context("missing shape dimension")?;
        self.integers[start..]
            .iter()
            .map(|&value| u64::try_from(value).context("negative shape dimension"))
            .collect()
    }

    pub fn has_constructor(&self) -> bool {
        self.recent[1] == Symbol::Constructor
    }

    pub fn take_shape(&mut self) -> Result<Vec<u64>> {
        if !self.has_constructor() {
            bail!("invalid dtype constructor");
        }
        ensure!(
            matches!(self.since_shape, 1 | 3),
            "invalid shape before dtype constructor"
        );
        self.shape
            .take()
            .context("missing shape before dtype constructor")?
    }
}

fn integer(op: Instruction<'_>) -> Option<i32> {
    match op.code {
        OP_BININT1 => Some(i32::from(op.data[0])),
        OP_BININT2 => Some(i32::from(u16::from_le_bytes(op.data.try_into().unwrap()))),
        OP_BININT => Some(i32::from_le_bytes(op.data.try_into().unwrap())),
        _ => None,
    }
}
