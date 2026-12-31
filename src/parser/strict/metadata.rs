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
    Multiarray,
    ReconstructName,
    Reconstruct,
    NdarrayName,
    Ndarray,
    ReconstructTypeCode,
    ReconstructArgs,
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
    InvalidVersion,
}

#[derive(Clone, Copy, Default)]
enum ShapePrefix {
    #[default]
    Other,
    AfterReduce,
    ArrayMark,
    TupleMark,
    Dimensions {
        has_array_mark: bool,
    },
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Field {
    Shape,
    Module,
    Name,
    PoppedName,
    PoppedModule,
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
            (Field::Name, b'0', _) => Field::PoppedName,
            (Field::PoppedName, b'0', _) => Field::PoppedModule,
            (Field::Name, _, Symbol::Other) => Field::DamagedConstructor,
            (Field::Shape | Field::Name | Field::PoppedModule, _, Symbol::Constructor) => {
                Field::Constructor
            }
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
    reconstruction: Reconstruction,
    dimensions: Vec<Option<i32>>,
    tuple_value: Option<Rc<[i32]>>,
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
        if let Some(dims) = &self.tuple_value {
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

    pub fn observe(&mut self, op: Instruction<'_>, symbol: Symbol) -> Option<&'static str> {
        let error = self.state_version_error(op);
        self.recent = [self.recent[1], symbol];
        self.tuple_value = self.tuple_value(op);
        let abandoned = self.advance_array(op, symbol);
        let reconstructed = self
            .reconstruction
            .advance(op, symbol, self.tuple_value.as_deref());
        if matches!(self.reconstruction.stage, ReconstructStage::Arguments) {
            self.recent[1] = Symbol::ReconstructArgs;
        }
        self.observe_shape(op, reconstructed);
        error.or(abandoned.then_some("invalid ndarray dtype operand"))
    }

    fn state_version_error(&self, op: Instruction<'_>) -> Option<&'static str> {
        if !matches!(
            self.prefix,
            ShapePrefix::AfterReduce | ShapePrefix::ArrayMark
        ) || !self.dimensions.is_empty()
            || op.code == OP_MARK
        {
            return None;
        }
        (integer(op) != Some(1)).then_some("unsupported ndarray state version")
    }

    fn advance_array(&mut self, op: Instruction<'_>, symbol: Symbol) -> bool {
        let Some(mut array) = self.array.take() else {
            return false;
        };
        if array.advance(op.code, symbol, self.tuple_value.clone()) {
            self.array = Some(array);
            return false;
        }
        // NONE may be the first invalid dimension, rather than the entire shape.
        if array.field == Field::Shape && self.dimensions == [Some(1), None] {
            return !matches!(
                op.code,
                OP_BININT | OP_BININT1 | OP_BININT2 | OP_TUPLE1..=OP_TUPLE3
            );
        }
        true
    }

    fn observe_shape(&mut self, op: Instruction<'_>, reconstructed: bool) {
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
        self.prefix = self.next_prefix(op.code, reconstructed);
        self.dimensions.clear();
    }

    fn next_prefix(&self, code: u8, reconstructed: bool) -> ShapePrefix {
        match (code, self.prefix, self.dimensions.as_slice()) {
            (b'R', _, _) if reconstructed => ShapePrefix::AfterReduce,
            (OP_MARK, ShapePrefix::AfterReduce, []) => ShapePrefix::ArrayMark,
            (OP_MARK, ShapePrefix::AfterReduce | ShapePrefix::ArrayMark, [Some(1)]) => {
                ShapePrefix::Dimensions {
                    has_array_mark: matches!(self.prefix, ShapePrefix::ArrayMark),
                }
            }
            (OP_MARK, _, _) => ShapePrefix::TupleMark,
            _ => ShapePrefix::Other,
        }
    }

    pub fn symbol(&self, op: Instruction<'_>) -> Symbol {
        match op.code {
            0x8c | b'X' | 0x8d => string_symbol(op.data),
            OP_STACK_GLOBAL => global_symbol(self.recent),
            b'c' => direct_global_symbol(op.data),
            OP_BINGET => self.lookup(op.data[0] as usize),
            OP_LONG_BINGET => self.lookup(u32::from_le_bytes(op.data.try_into().unwrap()) as usize),
            b'C' | b'B' | 0x8e if op.data == b"b" => Symbol::ReconstructTypeCode,
            _ => Symbol::Other,
        }
    }

    fn lookup(&self, slot: usize) -> Symbol {
        self.memo.get(&slot).copied().unwrap_or_default()
    }

    fn tuple_value(&self, op: Instruction<'_>) -> Option<Rc<[i32]>> {
        match op.code {
            OP_EMPTY_TUPLE => Some(Rc::from([])),
            OP_TUPLE1..=OP_TUPLE3 => {
                let rank = usize::from(op.code - OP_TUPLE1 + 1);
                let start = self.dimensions.len().checked_sub(rank)?;
                collect_dims(&self.dimensions[start..])
            }
            OP_TUPLE
                if matches!(
                    self.prefix,
                    ShapePrefix::TupleMark | ShapePrefix::Dimensions { .. }
                ) =>
            {
                collect_dims(&self.dimensions)
            }
            _ => memo_slot(op)
                .and_then(|slot| self.memoized_shapes.get(&slot))
                .cloned(),
        }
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

#[derive(Clone, Copy, Default)]
enum ReconstructStage {
    #[default]
    Other,
    Callable,
    Module,
    ClassName,
    PoppedName,
    Class,
    Zero,
    Shape,
    TypeCode,
    Arguments,
}

#[derive(Default)]
struct Reconstruction {
    stage: ReconstructStage,
    marked: bool,
}

impl Reconstruction {
    fn advance(&mut self, op: Instruction<'_>, symbol: Symbol, tuple: Option<&[i32]>) -> bool {
        use ReconstructStage::*;
        let is_ndarray = matches!((self.stage, op.code), (Arguments, b'R'));
        self.stage = match (self.stage, symbol) {
            (_, Symbol::Reconstruct) => {
                self.marked = false;
                Callable
            }
            (Callable, Symbol::Numpy) => Module,
            (Module, Symbol::NdarrayName) => ClassName,
            (Callable | ClassName, Symbol::Ndarray) => Class,
            (Shape, Symbol::ReconstructTypeCode) => TypeCode,
            (Callable, Symbol::ReconstructArgs) => Arguments,
            _ => self.advance_opcode(op, tuple),
        };
        is_ndarray
    }

    fn advance_opcode(&mut self, op: Instruction<'_>, tuple: Option<&[i32]>) -> ReconstructStage {
        use ReconstructStage::*;
        match (self.stage, op.code, tuple) {
            (ClassName, b'0', _) => PoppedName,
            (PoppedName, b'0', _) => Callable,
            (Callable, OP_MARK, _) if !self.marked => {
                self.marked = true;
                Callable
            }
            (Class, _, _) if integer(op) == Some(0) => Zero,
            (Zero, OP_TUPLE1, _) => Shape,
            (Class, OP_BINGET | OP_LONG_BINGET, Some([0])) => Shape,
            (TypeCode, OP_TUPLE3, _) if !self.marked => Arguments,
            (TypeCode, OP_TUPLE, _) if self.marked => Arguments,
            _ => Other,
        }
    }
}

fn direct_global_symbol(data: &[u8]) -> Symbol {
    let Some(end) = memchr::memchr(b'\n', data) else {
        return Symbol::Other;
    };
    global_symbol([
        string_symbol(&data[..end]),
        string_symbol(&data[end + 1..data.len() - 1]),
    ])
}

fn global_symbol(names: [Symbol; 2]) -> Symbol {
    match names {
        [Symbol::Numpy, Symbol::DtypeName] => Symbol::Constructor,
        [Symbol::Numpy, Symbol::NdarrayName] => Symbol::Ndarray,
        [Symbol::Multiarray, Symbol::ReconstructName] => Symbol::Reconstruct,
        _ => Symbol::Other,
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
        b"ndarray" => Symbol::NdarrayName,
        b"numpy.core.multiarray" | b"numpy._core.multiarray" => Symbol::Multiarray,
        b"_reconstruct" => Symbol::ReconstructName,
        b"<" => Symbol::LittleEndian,
        b"|" => Symbol::ByteOrderIndependent,
        _ => Symbol::Other,
    }
}

pub(super) fn integer(op: Instruction<'_>) -> Option<i32> {
    match op.code {
        OP_BININT1 => Some(i32::from(op.data[0])),
        OP_BININT2 => Some(i32::from(u16::from_le_bytes(op.data.try_into().unwrap()))),
        OP_BININT => Some(i32::from_le_bytes(op.data.try_into().unwrap())),
        _ => None,
    }
}
