// SPDX-License-Identifier: Apache-2.0 OR MIT
//
//! Track the operands used by the strict ndarray grammar.

use std::collections::HashMap;
use std::rc::Rc;

use anyhow::{Result, ensure};

use super::opcodes::Instruction;
use crate::parser::{
    OP_BINGET, OP_BININT, OP_BININT1, OP_BININT2, OP_EMPTY_TUPLE, OP_LONG_BINGET, OP_MARK,
    OP_MEMOIZE, OP_STACK_GLOBAL, OP_TUPLE, OP_TUPLE1, OP_TUPLE3, TensorDType,
};

#[derive(Clone, Copy, Default, PartialEq)]
pub(super) enum Symbol {
    Numpy,
    DtypeName,
    Constructor,
    Dtype(Dtype),
    LittleEndian,
    ByteOrderIndependent,
    #[default]
    Other,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Dtype {
    Supported(TensorDType),
    Unsupported,
    InvalidByteOrder,
}

#[derive(Clone, Copy, Default)]
enum ShapePrefix {
    #[default]
    Other,
    AfterReduce,
    ArrayMark,
    Dimensions {
        has_array_mark: bool,
    },
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Field {
    Shape,
    Module,
    Name,
    Constructor,
    DamagedConstructor,
    ReplacedShape,
}

pub(super) struct ArrayShape {
    dims: Option<Rc<[i32]>>,
    pub field: Field,
    has_mark: bool,
}

impl ArrayShape {
    pub fn validated(self) -> Result<Vec<u64>> {
        ensure!(self.has_mark, "missing ndarray state MARK");
        let dims = self
            .dims
            .ok_or_else(|| anyhow::anyhow!("unrecognized ndarray shape operand"))?;
        dims.iter()
            .copied()
            .map(|dim| u64::try_from(dim).map_err(|_| anyhow::anyhow!("negative shape dimension")))
            .collect()
    }

    fn advance(&mut self, code: u8, symbol: Symbol, shape: Option<Rc<[i32]>>) -> bool {
        self.field = match (self.field, code, symbol) {
            (Field::Shape, _, Symbol::Numpy) => Field::Module,
            (Field::Module, _, Symbol::DtypeName) => Field::Name,
            (Field::Name, _, Symbol::Other) => Field::DamagedConstructor,
            (Field::Shape | Field::Name, _, Symbol::Constructor) => Field::Constructor,
            (Field::Shape, b'0', _) => {
                self.dims = None;
                Field::ReplacedShape
            }
            (Field::ReplacedShape, OP_BINGET | OP_LONG_BINGET, _) => {
                self.dims = shape;
                Field::Shape
            }
            _ => return false,
        };
        true
    }
}

#[derive(Default)]
pub(super) struct Metadata {
    memo: HashMap<usize, Symbol>,
    memoized_shapes: HashMap<usize, Rc<[i32]>>,
    recent: [Symbol; 2],
    dimensions: Vec<Option<i32>>,
    prefix: ShapePrefix,
    pub array: Option<ArrayShape>,
}

impl Metadata {
    pub fn store(&mut self, op: Instruction<'_>) -> Option<usize> {
        let slot = match op.code {
            OP_MEMOIZE => self.memo.len(),
            b'q' => op.data[0] as usize,
            b'r' => u32::from_le_bytes(op.data.try_into().unwrap()) as usize,
            _ => return None,
        };
        self.memo.insert(slot, self.recent[1]);
        if let Some(array) = self
            .array
            .as_ref()
            .filter(|array| array.field == Field::Shape)
            && let Some(dims) = &array.dims
        {
            self.memoized_shapes.insert(slot, Rc::clone(dims));
        } else {
            self.memoized_shapes.remove(&slot);
        }
        Some(slot)
    }

    pub fn record_dtype(&mut self, dtype: Dtype, slots: &[usize]) {
        let symbol = Symbol::Dtype(dtype);
        self.recent[1] = symbol;
        for &slot in slots {
            self.memo.insert(slot, symbol);
        }
    }

    pub fn observe(&mut self, op: Instruction<'_>, symbol: Symbol) {
        self.recent = [self.recent[1], symbol];
        self.advance_array(op, symbol);
        self.observe_shape(op);
    }

    fn advance_array(&mut self, op: Instruction<'_>, symbol: Symbol) {
        let Some(mut array) = self.array.take() else {
            return;
        };
        let shape = if array.field == Field::ReplacedShape {
            memo_slot(op)
                .and_then(|slot| self.memoized_shapes.get(&slot))
                .cloned()
        } else {
            None
        };
        if array.advance(op.code, symbol, shape) {
            self.array = Some(array);
        }
    }

    fn observe_shape(&mut self, op: Instruction<'_>) {
        if let Some(shape) = self
            .decode_shape(op.code)
            .or_else(|| self.referenced_shape(op))
        {
            self.array = Some(shape);
        }
        if let Some(value) = integer(op) {
            self.dimensions.push(Some(value));
            return;
        }
        if op.code == b'N' && !self.dimensions.is_empty() {
            self.dimensions.push(None);
            return;
        }
        self.prefix = self.next_prefix(op.code);
        self.dimensions.clear();
    }

    fn next_prefix(&self, code: u8) -> ShapePrefix {
        match (code, self.prefix, self.dimensions.as_slice()) {
            (b'R', _, _) => ShapePrefix::AfterReduce,
            (OP_MARK, ShapePrefix::AfterReduce, []) => ShapePrefix::ArrayMark,
            (OP_MARK, ShapePrefix::AfterReduce | ShapePrefix::ArrayMark, [Some(1)]) => {
                ShapePrefix::Dimensions {
                    has_array_mark: matches!(self.prefix, ShapePrefix::ArrayMark),
                }
            }
            _ => ShapePrefix::Other,
        }
    }

    pub fn symbol(&self, op: Instruction<'_>) -> Symbol {
        match op.code {
            0x8c | b'X' | 0x8d => string_symbol(op.data),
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

    fn decode_shape(&self, code: u8) -> Option<ArrayShape> {
        let (dims, has_mark) = match (self.prefix, code) {
            (ShapePrefix::Dimensions { has_array_mark }, OP_TUPLE) => {
                (collect_dims(&self.dimensions), has_array_mark)
            }
            (
                ShapePrefix::AfterReduce | ShapePrefix::ArrayMark,
                OP_EMPTY_TUPLE | OP_TUPLE1..=OP_TUPLE3,
            ) => (
                fixed_shape(code, &self.dimensions)?,
                matches!(self.prefix, ShapePrefix::ArrayMark),
            ),
            _ => return None,
        };
        Some(ArrayShape {
            dims,
            field: Field::Shape,
            has_mark,
        })
    }

    fn referenced_shape(&self, op: Instruction<'_>) -> Option<ArrayShape> {
        match (self.prefix, self.dimensions.as_slice(), op.code) {
            (
                ShapePrefix::AfterReduce | ShapePrefix::ArrayMark,
                [Some(1)],
                b'N' | OP_BINGET | OP_LONG_BINGET,
            ) => {
                // A shape field is present even if its operand cannot be decoded.
                Some(ArrayShape {
                    dims: memo_slot(op)
                        .and_then(|slot| self.memoized_shapes.get(&slot))
                        .cloned(),
                    field: Field::Shape,
                    has_mark: matches!(self.prefix, ShapePrefix::ArrayMark),
                })
            }
            _ => None,
        }
    }

    pub fn has_constructor(&self) -> bool {
        self.recent[1] == Symbol::Constructor
    }
}

fn memo_slot(op: Instruction<'_>) -> Option<usize> {
    match op.code {
        OP_BINGET => Some(op.data[0] as usize),
        OP_LONG_BINGET => Some(u32::from_le_bytes(op.data.try_into().unwrap()) as usize),
        _ => None,
    }
}

fn fixed_shape(code: u8, operands: &[Option<i32>]) -> Option<Option<Rc<[i32]>>> {
    let [Some(1), dims @ ..] = operands else {
        return None;
    };
    let rank = match code {
        OP_EMPTY_TUPLE => 0,
        _ => usize::from(code - OP_TUPLE1 + 1),
    };
    if dims.len() == rank {
        Some(collect_dims(dims))
    } else {
        Some(None)
    }
}

fn collect_dims(operands: &[Option<i32>]) -> Option<Rc<[i32]>> {
    operands.iter().copied().collect()
}

fn string_symbol(data: &[u8]) -> Symbol {
    match data {
        b"numpy" => Symbol::Numpy,
        b"dtype" => Symbol::DtypeName,
        b"<" => Symbol::LittleEndian,
        b"|" => Symbol::ByteOrderIndependent,
        _ => Symbol::Other,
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
