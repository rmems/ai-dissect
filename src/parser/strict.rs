// SPDX-License-Identifier: Apache-2.0 OR MIT
//
//! Strict raw dissection recognizes protocol 4 instructions and the primitive
//! NumPy ndarray state used by the shard scanner. It never executes a pickle.

mod metadata;
mod opcodes;

use std::collections::HashSet;

use anyhow::{Result, bail, ensure};

use self::metadata::{ArrayShape, Dtype, Field, Metadata, Symbol};
use self::opcodes::{Instruction, MemoOp};
use super::{
    AnchorSource, DtypeAnchor, DtypeAnchorScan, OP_MARK, OP_NEWFALSE, OP_NEWTRUE,
    OP_SHORT_BINUNICODE, OP_TUPLE, OP_TUPLE3, SkippedAnchor, TensorDType,
};

pub(super) fn scan_dtype_anchors(bytes: &[u8], scan: &mut DtypeAnchorScan) -> Result<()> {
    let mut scanner = Scanner::default();
    opcodes::walk(bytes, |op, depth| scanner.visit(op, depth, scan))?;
    if let Some(pending) = scanner.pending {
        scan.skipped
            .push(pending.failure("incomplete ndarray state"));
        scanner.metadata.finish_ndarray_state();
    } else if scan.skipped.is_empty() {
        let incomplete = scanner.metadata.awaiting_ndarray_states().to_vec();
        for pos in incomplete {
            skip(scan, pos, "incomplete ndarray state");
        }
    }
    if let Some(dtype) = scanner.dtype.filter(|dtype| dtype.array.is_some()) {
        skip(scan, dtype.pos, "incomplete dtype state");
    }
    Ok(())
}

#[derive(Default)]
struct Scanner {
    metadata: Metadata,
    dtype: Option<PendingDtype>,
    pending: Option<PendingTensor>,
}

impl Scanner {
    fn visit(
        &mut self,
        op: Instruction<'_>,
        depth: usize,
        scan: &mut DtypeAnchorScan,
    ) -> Result<()> {
        let access = opcodes::memo_op(op)?;
        if let Some(slot) = self.metadata.store(access) {
            if let Some(dtype) = &mut self.dtype {
                dtype.memoize(slot);
            }
            return Ok(());
        }
        let slot = match access {
            Some(MemoOp::Read(slot)) => Some(slot),
            _ => None,
        };
        let symbol = self.metadata.symbol(op, depth, slot)?;
        if symbol == Symbol::Qw8ClassTag && op.code == super::OP_STACK_GLOBAL {
            scan.qw8_sites.push(op.pos);
        }
        let built_dtype = self.step(op, symbol, scan);
        if let Some(error) = self.metadata.observe(op, symbol, slot) {
            skip(scan, op.pos, error);
        }
        if let Some(dtype) = built_dtype {
            self.metadata.record_dtype(dtype.dtype, dtype.memo_slots);
            self.start_tensor(dtype.pos, dtype.dtype, dtype.array, scan);
        }
        self.metadata.update_stack(op.code, depth);
        Ok(())
    }

    fn step(
        &mut self,
        op: Instruction<'_>,
        symbol: Symbol,
        scan: &mut DtypeAnchorScan,
    ) -> Option<PendingDtype> {
        if let Some(mut pending) = self.pending.take() {
            match pending.advance(op, symbol) {
                Ok(Some(anchor)) => {
                    self.metadata.finish_ndarray_state();
                    scan.anchors.push(anchor);
                }
                Ok(None) => self.pending = Some(pending),
                Err(err) => {
                    self.metadata.finish_ndarray_state();
                    scan.skipped.push(pending.failure(&err.to_string()));
                }
            }
        } else if let Some(dtype) = self.dtype.take() {
            return self.advance_dtype(op, symbol, dtype, scan);
        } else {
            self.start_dtype(op, symbol, scan);
        }
        None
    }

    fn advance_dtype(
        &mut self,
        op: Instruction<'_>,
        symbol: Symbol,
        mut dtype: PendingDtype,
        scan: &mut DtypeAnchorScan,
    ) -> Option<PendingDtype> {
        match dtype.advance(op, symbol) {
            Ok(false) => self.dtype = Some(dtype),
            Ok(true) => return Some(dtype),
            Err(error) if dtype.array.is_some() => skip(scan, dtype.pos, &error.to_string()),
            Err(_) => {}
        }
        None
    }

    fn start_dtype(&mut self, op: Instruction<'_>, symbol: Symbol, scan: &mut DtypeAnchorScan) {
        let field = self.metadata.array.as_ref().map(|array| array.field);
        if let (Some(Field::Shape), Symbol::Dtype(dtype)) = (field, symbol) {
            let array = self.metadata.array.take();
            self.start_tensor(op.pos, dtype, array, scan);
            return;
        }
        if field == Some(Field::DamagedConstructor) && is_dtype_name(op.code) {
            self.metadata.array = None;
            skip(scan, op.pos, "invalid dtype constructor");
        } else if self.metadata.has_constructor() {
            self.read_dtype_argument(op, symbol, scan);
        }
    }

    fn read_dtype_argument(
        &mut self,
        op: Instruction<'_>,
        symbol: Symbol,
        scan: &mut DtypeAnchorScan,
    ) {
        let array = self
            .metadata
            .array
            .take()
            .filter(|array| array.field == Field::Constructor);
        if let Symbol::DtypeArg(dtype) = symbol {
            self.dtype = Some(PendingDtype::with_dtype(op.pos, dtype, array));
        } else if is_dtype_name(op.code) {
            self.dtype = Some(PendingDtype::new(op, array));
        } else if array.is_some() {
            skip(scan, op.pos, "expected a Unicode dtype argument");
        }
    }

    fn start_tensor(
        &mut self,
        pos: usize,
        dtype: Dtype,
        array: Option<ArrayShape>,
        scan: &mut DtypeAnchorScan,
    ) {
        if let Some(array) = array {
            match PendingTensor::new(pos, dtype, array) {
                Ok(tensor) => self.pending = Some(tensor),
                Err(error) => skip(scan, pos, &error.to_string()),
            }
        }
    }
}

fn is_dtype_name(code: u8) -> bool {
    matches!(code, OP_SHORT_BINUNICODE | b'X' | 0x8d)
}

fn skip(scan: &mut DtypeAnchorScan, pos: usize, error: &str) {
    scan.skipped.push(SkippedAnchor {
        byte_offset: pos as u64,
        error: error.to_owned(),
    });
}

const POSTAMBLE: &[u8] = &[OP_NEWFALSE, OP_NEWTRUE, OP_TUPLE3, b'R'];

struct PendingDtype {
    pos: usize,
    dtype: Dtype,
    array: Option<ArrayShape>,
    index: usize,
    memo_slots: HashSet<usize>,
}

impl PendingDtype {
    fn new(op: Instruction<'_>, array: Option<ArrayShape>) -> Self {
        let dtype = match op.data {
            b"f4" => Dtype::Supported(TensorDType::F32),
            b"i1" => Dtype::Supported(TensorDType::I8),
            _ => Dtype::Unsupported,
        };
        Self::with_dtype(op.pos, dtype, array)
    }

    fn with_dtype(pos: usize, dtype: Dtype, array: Option<ArrayShape>) -> Self {
        Self {
            pos,
            dtype,
            array,
            index: 0,
            memo_slots: HashSet::new(),
        }
    }

    fn memoize(&mut self, slot: usize) {
        // MEMOIZE immediately after REDUCE stores the object before BUILD.
        if self.index == POSTAMBLE.len() {
            self.memo_slots.insert(slot);
        } else {
            self.memo_slots.remove(&slot);
        }
    }

    fn advance(&mut self, op: Instruction<'_>, symbol: Symbol) -> Result<bool> {
        let Some(&expected) = POSTAMBLE.get(self.index) else {
            let index = self.index - POSTAMBLE.len();
            let complete = dtype_tuple_complete(index, op.code, symbol)?;
            if index == 1 && symbol != Symbol::Integer(3) {
                self.dtype = Dtype::InvalidVersion;
            }
            if index == 2 {
                self.dtype = validate_byte_order(self.dtype, symbol);
            }
            self.index += 1;
            return Ok(complete);
        };
        let matched = match self.index {
            0 => matches!(symbol, Symbol::Boolean(false)),
            1 => matches!(symbol, Symbol::Boolean(true)),
            _ => op.code == expected,
        };
        ensure!(matched, "malformed dtype postamble");
        self.index += 1;
        Ok(false)
    }
}

fn validate_byte_order(dtype: Dtype, symbol: Symbol) -> Dtype {
    match (dtype, symbol) {
        (Dtype::Supported(_), Symbol::LittleEndian)
        | (Dtype::Supported(TensorDType::I8), Symbol::ByteOrderIndependent) => dtype,
        (Dtype::Supported(_), _) => Dtype::InvalidByteOrder,
        _ => dtype,
    }
}

enum State {
    FortranFlag,
    Payload,
    ArrayTuple { offset: u64, nbytes: u64 },
    ArrayBuild { offset: u64, nbytes: u64 },
}

struct PendingTensor {
    tag_pos: usize,
    dtype: TensorDType,
    shape: Vec<u64>,
    state: State,
}

impl PendingTensor {
    fn new(tag_pos: usize, dtype: Dtype, array: ArrayShape) -> Result<Self> {
        let shape = array.validated()?;
        let dtype = match dtype {
            Dtype::Supported(dtype) => dtype,
            Dtype::Unsupported => bail!("unsupported dtype in ndarray state"),
            Dtype::InvalidByteOrder => bail!("invalid or unsupported dtype byte order"),
            Dtype::InvalidVersion => bail!("unsupported dtype state version"),
        };
        Ok(Self {
            tag_pos,
            dtype,
            shape,
            state: State::FortranFlag,
        })
    }

    fn failure(&self, message: &str) -> SkippedAnchor {
        SkippedAnchor {
            byte_offset: self.tag_pos as u64,
            error: message.to_owned(),
        }
    }

    fn advance(&mut self, op: Instruction<'_>, symbol: Symbol) -> Result<Option<DtypeAnchor>> {
        self.state = match self.state {
            State::FortranFlag => {
                ensure!(
                    matches!(symbol, Symbol::Boolean(_)),
                    "missing ndarray fortran flag"
                );
                State::Payload
            }
            State::Payload => match symbol {
                Symbol::Bytes { offset, nbytes, .. } => State::ArrayTuple { offset, nbytes },
                _ => bail!("missing ndarray payload"),
            },
            State::ArrayTuple { offset, nbytes } => {
                ensure!(op.code == OP_TUPLE, "incomplete ndarray state tuple");
                State::ArrayBuild { offset, nbytes }
            }
            State::ArrayBuild { offset, nbytes } => {
                ensure!(op.code == b'b', "missing ndarray BUILD");
                return Ok(Some(self.finish(offset, nbytes)));
            }
        };
        Ok(None)
    }

    fn finish(&mut self, offset: u64, nbytes: u64) -> DtypeAnchor {
        DtypeAnchor {
            tag_pos: self.tag_pos,
            dtype: self.dtype,
            source: AnchorSource::Verified {
                shape: std::mem::take(&mut self.shape),
                offset,
                nbytes,
            },
        }
    }
}

// Primitive NumPy dtype state: (version, byte order, subarray, names,
// fields, item size, alignment, flags). Only its own BUILD can close it.
fn dtype_tuple_complete(index: usize, code: u8, symbol: Symbol) -> Result<bool> {
    let valid = match index {
        0 => code == OP_MARK,
        1 => true, // The caller checks the resolved version.
        6..=8 => matches!(symbol, Symbol::Integer(_)),
        // The caller validates the resolved operand, including memo lookups.
        2 => true,
        3..=5 => symbol == Symbol::None,
        9 => code == OP_TUPLE,
        10 => code == b'b',
        _ => false,
    };
    ensure!(valid, "malformed dtype state tuple or BUILD");
    Ok(index == 10)
}
