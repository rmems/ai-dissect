// SPDX-License-Identifier: Apache-2.0 OR MIT
//
//! Strict raw dissection recognizes protocol 4 instructions and the primitive
//! NumPy ndarray state used by the shard scanner. It never executes a pickle.

mod metadata;
mod opcodes;

use anyhow::{Result, bail, ensure};

use self::metadata::Metadata;
use self::opcodes::Instruction;
use super::{
    AnchorSource, DtypeAnchor, DtypeAnchorScan, OP_BINBYTES, OP_BINBYTES8, OP_BINGET, OP_BININT,
    OP_BININT1, OP_BININT2, OP_LONG_BINGET, OP_MARK, OP_NEWFALSE, OP_NEWTRUE, OP_SHORT_BINBYTES,
    OP_SHORT_BINUNICODE, OP_TUPLE, OP_TUPLE3, SkippedAnchor, TensorDType,
};

pub(super) fn scan_dtype_anchors(bytes: &[u8], scan: &mut DtypeAnchorScan) -> Result<()> {
    let mut scanner = Scanner::default();
    opcodes::walk(bytes, |op| scanner.visit(op, scan))?;
    if let Some(pending) = scanner.pending {
        scan.skipped
            .push(pending.failure("incomplete ndarray state"));
    }
    Ok(())
}

#[derive(Default)]
struct Scanner {
    metadata: Metadata,
    pending: Option<PendingTensor>,
    // A bare "f4" or "i1" can be metadata. If the constructor was damaged,
    // require the independent dtype postamble before reporting an error.
    candidate: Option<(usize, usize)>,
}

impl Scanner {
    fn visit(&mut self, op: Instruction<'_>, scan: &mut DtypeAnchorScan) {
        if self.metadata.store(op) {
            return;
        }
        self.check_candidate(op, scan);
        if let Some(mut pending) = self.pending.take() {
            match pending.advance(op) {
                Ok(Some(anchor)) => scan.anchors.push(anchor),
                Ok(None) => self.pending = Some(pending),
                Err(err) => scan.skipped.push(pending.failure(&err.to_string())),
            }
        } else if matches!(op.code, OP_SHORT_BINUNICODE | b'X' | 0x8d) {
            self.start_candidate(op, scan);
        }
        self.metadata.observe(op);
    }

    fn start_candidate(&mut self, op: Instruction<'_>, scan: &mut DtypeAnchorScan) {
        let dtype = match op.data {
            b"f4" => Some(TensorDType::F32),
            b"i1" => Some(TensorDType::I8),
            _ => None,
        };
        if !self.metadata.has_constructor() {
            self.candidate = dtype.map(|_| (op.pos, 0));
            return;
        }
        match PendingTensor::new(op.pos, dtype, &mut self.metadata) {
            Ok(tensor) => self.pending = Some(tensor),
            Err(error) => scan.skipped.push(SkippedAnchor {
                byte_offset: op.pos as u64,
                error: error.to_string(),
            }),
        }
    }

    fn check_candidate(&mut self, op: Instruction<'_>, scan: &mut DtypeAnchorScan) {
        let Some((pos, index)) = self.candidate.take() else {
            return;
        };
        if op.code != POSTAMBLE[index] {
            return;
        }
        if index + 1 == POSTAMBLE.len() {
            scan.skipped.push(SkippedAnchor {
                byte_offset: pos as u64,
                error: "invalid dtype constructor".into(),
            });
        } else {
            self.candidate = Some((pos, index + 1));
        }
    }
}

const POSTAMBLE: &[u8] = &[OP_NEWFALSE, OP_NEWTRUE, OP_TUPLE3, b'R'];

enum State {
    Dtype(usize),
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
    fn new(tag_pos: usize, dtype: Option<TensorDType>, metadata: &mut Metadata) -> Result<Self> {
        let shape = metadata.take_shape()?;
        let Some(dtype) = dtype else {
            bail!("unsupported dtype in ndarray state")
        };
        Ok(Self {
            tag_pos,
            dtype,
            shape,
            state: State::Dtype(0),
        })
    }

    fn failure(&self, message: &str) -> SkippedAnchor {
        SkippedAnchor {
            byte_offset: self.tag_pos as u64,
            error: message.to_owned(),
        }
    }

    fn advance(&mut self, op: Instruction<'_>) -> Result<Option<DtypeAnchor>> {
        self.state = match self.state {
            State::Dtype(i) => dtype_state(i, op.code)?,
            State::FortranFlag => {
                ensure!(
                    matches!(op.code, OP_NEWTRUE | OP_NEWFALSE),
                    "missing ndarray fortran flag"
                );
                State::Payload
            }
            State::Payload => payload(op)?,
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

fn payload(op: Instruction<'_>) -> Result<State> {
    ensure!(
        matches!(op.code, OP_SHORT_BINBYTES | OP_BINBYTES | OP_BINBYTES8),
        "missing ndarray payload"
    );
    Ok(State::ArrayTuple {
        offset: (op.end - op.data.len()) as u64,
        nbytes: op.data.len() as u64,
    })
}

fn dtype_state(index: usize, code: u8) -> Result<State> {
    if let Some(&expected) = POSTAMBLE.get(index) {
        ensure!(code == expected, "malformed dtype postamble");
    } else if dtype_tuple_complete(index - POSTAMBLE.len(), code)? {
        return Ok(State::FortranFlag);
    }
    Ok(State::Dtype(index + 1))
}

// Primitive NumPy dtype state: (version, byte order, subarray, names,
// fields, item size, alignment, flags). Only its own BUILD can close it.
fn dtype_tuple_complete(index: usize, code: u8) -> Result<bool> {
    let valid = match index {
        0 => code == OP_MARK,
        1 | 6..=8 => matches!(code, OP_BININT | OP_BININT1 | OP_BININT2),
        2 => matches!(
            code,
            OP_SHORT_BINUNICODE | b'X' | 0x8d | OP_BINGET | OP_LONG_BINGET
        ),
        3..=5 => code == b'N',
        9 => code == OP_TUPLE,
        10 => code == b'b',
        _ => false,
    };
    ensure!(valid, "malformed dtype state tuple or BUILD");
    Ok(index == 10)
}
