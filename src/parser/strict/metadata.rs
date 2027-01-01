// SPDX-License-Identifier: Apache-2.0 OR MIT
//
//! Track the operands used by the strict ndarray grammar.

use std::collections::HashMap;
use std::rc::Rc;

use anyhow::{Result, ensure};

use super::opcodes::{Instruction, MemoOp};
use crate::parser::{
    OP_BINGET, OP_BININT, OP_BININT1, OP_BININT2, OP_EMPTY_TUPLE, OP_LONG_BINGET, OP_MARK,
    OP_NEWFALSE, OP_NEWTRUE, OP_STACK_GLOBAL, OP_TUPLE, OP_TUPLE1, OP_TUPLE3, TensorDType,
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
    Bytes {
        offset: u64,
        nbytes: u64,
        type_code: bool,
    },
    ReconstructArgs,
    Qw8Module,
    Qw8ClassName,
    Qw8ClassTag,
    Boolean(bool),
    None,
    Integer(i64),
    Constructor,
    Dtype(Dtype),
    DtypeArg(Dtype),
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
    dims: Option<Rc<[i64]>>,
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

    fn advance(&mut self, code: u8, symbol: Symbol, shape: Option<Rc<[i64]>>) -> bool {
        if matches!(self.field, Field::Shape | Field::ReplacedShape) {
            return self.advance_shape(code, symbol, shape);
        }
        self.field = match (self.field, code, symbol) {
            (Field::Module, _, Symbol::DtypeName) => Field::Name,
            (Field::Name, b'0', _) => Field::PoppedName,
            (Field::PoppedName, b'0', _) => Field::PoppedModule,
            (Field::Name | Field::PoppedModule, _, Symbol::Constructor) => Field::Constructor,
            (Field::Name, _, _) => Field::DamagedConstructor,
            _ => return false,
        };
        true
    }

    fn advance_shape(&mut self, code: u8, symbol: Symbol, shape: Option<Rc<[i64]>>) -> bool {
        self.field = match (self.field, code, symbol) {
            (Field::Shape, _, Symbol::Numpy) => Field::Module,
            (Field::Shape, _, Symbol::Constructor) => Field::Constructor,
            (Field::Shape, b'0', _) => {
                self.dims = None;
                Field::ReplacedShape
            }
            (Field::ReplacedShape, b'g' | OP_BINGET | OP_LONG_BINGET, _) => {
                self.dims = shape;
                Field::Shape
            }
            _ => return false,
        };
        true
    }
}

type Operand = (Symbol, Option<Rc<[i64]>>);

#[derive(Default)]
pub(super) struct Metadata {
    memo: HashMap<usize, Symbol>,
    memoized_shapes: HashMap<usize, Rc<[i64]>>,
    current: Symbol,
    operands: Vec<Operand>,
    dimensions: Vec<Option<i64>>,
    tuple_value: Option<Rc<[i64]>>,
    prefix: ShapePrefix,
    pub array: Option<ArrayShape>,
    awaiting_states: Vec<usize>,
}

impl Metadata {
    // The opcode walker already validated the stack effect. Keep only metadata,
    // so POP, POP_MARK and DUP can expose an earlier operand to a memo write.
    pub fn update_stack(&mut self, code: u8, depth: usize) {
        match code {
            OP_MARK => return,
            b'0' | b'1' => self.operands.truncate(depth),
            b'2' => self.operands.push(self.operands.last().unwrap().clone()),
            _ => {
                self.operands.truncate(depth - 1);
                self.operands.push((self.current, self.tuple_value.clone()));
                return;
            }
        }
        (self.current, self.tuple_value) = self.operands.last().cloned().unwrap_or_default();
    }

    pub fn store(&mut self, access: Option<MemoOp>) -> Option<usize> {
        let slot = match access? {
            MemoOp::Memorize => self.memo.len(),
            MemoOp::Write(slot) => slot,
            MemoOp::Read(_) => return None,
        };
        self.memo.insert(slot, self.current);
        if let Some(dims) = &self.tuple_value {
            self.memoized_shapes.insert(slot, Rc::clone(dims));
        } else {
            self.memoized_shapes.remove(&slot);
        }
        Some(slot)
    }

    pub fn record_dtype(&mut self, dtype: Dtype, slots: impl IntoIterator<Item = usize>) {
        let symbol = Symbol::Dtype(dtype);
        self.current = symbol;
        for slot in slots {
            self.memo.insert(slot, symbol);
        }
    }

    pub fn observe(
        &mut self,
        op: Instruction<'_>,
        symbol: Symbol,
        slot: Option<usize>,
    ) -> Option<&'static str> {
        let error = self.state_error(op.code, symbol);
        // REDUCE consumes the callable and its argument tuple. Only a real
        // call to numpy._core.multiarray._reconstruct starts an array state.
        let reconstructed = op.code == b'R'
            && matches!(self.operands.as_slice(), [.., (Symbol::Reconstruct, _), _]);
        let malformed = reconstructed && self.current != Symbol::ReconstructArgs;
        if reconstructed && !malformed {
            self.awaiting_states.push(op.pos);
        }
        self.current = symbol;
        self.tuple_value = self.tuple_value(op.code, slot);
        let abandoned = self.advance_array(op, symbol);
        self.observe_shape(op, symbol, reconstructed && !malformed, slot);
        error
            .or(malformed.then_some("invalid ndarray reconstruction"))
            .or(abandoned.then_some("invalid ndarray dtype operand"))
    }

    fn state_error(&self, code: u8, symbol: Symbol) -> Option<&'static str> {
        if !matches!(
            self.prefix,
            ShapePrefix::AfterReduce | ShapePrefix::ArrayMark
        ) || code == OP_MARK
        {
            return None;
        }
        if self.dimensions.is_empty() {
            return (symbol != Symbol::Integer(1)).then_some("unsupported ndarray state version");
        }
        // Integer operands (including memo reads) are dimensions only once
        // a tuple closes. A dtype cannot directly follow a bare integer.
        (matches!(self.dimensions.as_slice(), [Some(1), Some(_), ..])
            && matches!(
                symbol,
                Symbol::Numpy | Symbol::Constructor | Symbol::Dtype(_)
            ))
        .then_some("unrecognized ndarray shape operand")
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
        let closing_shape = matches!(op.code, OP_TUPLE1..=OP_TUPLE3);
        let provisional = array.field == Field::Shape
            && matches!(self.dimensions.as_slice(), [Some(1), None, ..]);
        if provisional && is_integer_operand(op.code) {
            self.array = Some(array);
        }
        !(provisional && (is_integer_operand(op.code) || closing_shape))
    }

    fn observe_shape(
        &mut self,
        op: Instruction<'_>,
        symbol: Symbol,
        reconstructed: bool,
        slot: Option<usize>,
    ) {
        if let Some(shape) = self
            .decode_shape(op.code)
            .or_else(|| self.referenced_shape(op, symbol, slot))
        {
            self.array = Some(shape);
        }
        if let Symbol::Integer(value) = symbol {
            self.dimensions.push(Some(value));
            return;
        }
        if (is_noninteger_literal(op.code) || matches!(op.code, 0x8a | 0x8b))
            && (matches!(self.prefix, ShapePrefix::Dimensions { .. })
                || !self.dimensions.is_empty())
        {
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

    pub fn symbol(&self, op: Instruction<'_>, depth: usize, slot: Option<usize>) -> Result<Symbol> {
        if let Some(slot) = slot {
            return self.memo.get(&slot).copied().ok_or_else(|| {
                anyhow::anyhow!("unbound pickle memo slot {slot} at {:#x}", op.pos)
            });
        }
        if let (b'I', Some(boolean)) = (op.code, legacy_boolean(op.data)) {
            return Ok(Symbol::Boolean(boolean));
        }
        if let Some(value) = integer(op) {
            return Ok(Symbol::Integer(value));
        }
        Ok(match op.code {
            0x8c | b'X' | 0x8d => string_symbol(op.data),
            OP_NEWTRUE => Symbol::Boolean(true),
            OP_NEWFALSE => Symbol::Boolean(false),
            b'N' => Symbol::None,
            OP_STACK_GLOBAL => match self.operands.as_slice() {
                [.., (module, _), (name, _)] => global_symbol([*module, *name]),
                _ => Symbol::Other,
            },
            OP_TUPLE3 | OP_TUPLE => match &self.operands[depth - 1..] {
                [
                    (Symbol::Ndarray, _),
                    (_, shape),
                    (
                        Symbol::Bytes {
                            type_code: true, ..
                        },
                        _,
                    ),
                ] if shape.as_deref() == Some(&[0]) => Symbol::ReconstructArgs,
                _ => Symbol::Other,
            },
            b'c' => direct_global_symbol(op.data),
            b'C' | b'B' | 0x8e => Symbol::Bytes {
                offset: (op.end - op.data.len()) as u64,
                nbytes: op.data.len() as u64,
                type_code: op.data == b"b",
            },
            _ => Symbol::Other,
        })
    }

    fn tuple_value(&self, code: u8, slot: Option<usize>) -> Option<Rc<[i64]>> {
        match code {
            OP_EMPTY_TUPLE => Some(Rc::from([])),
            OP_TUPLE1..=OP_TUPLE3 => {
                let rank = usize::from(code - OP_TUPLE1 + 1);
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
            _ => slot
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

    fn referenced_shape(
        &self,
        op: Instruction<'_>,
        symbol: Symbol,
        slot: Option<usize>,
    ) -> Option<ArrayShape> {
        if !matches!(
            self.prefix,
            ShapePrefix::AfterReduce | ShapePrefix::ArrayMark
        ) || self.dimensions != [Some(1)]
            || matches!(symbol, Symbol::Integer(_))
            || (slot.is_none() && !is_noninteger_literal(op.code))
        {
            return None;
        }
        // A shape field is present even if its operand cannot be decoded.
        Some(ArrayShape {
            dims: slot
                .and_then(|slot| self.memoized_shapes.get(&slot))
                .cloned(),
            field: Field::Shape,
            has_mark: matches!(self.prefix, ShapePrefix::ArrayMark),
        })
    }

    pub fn has_constructor(&self) -> bool {
        self.current == Symbol::Constructor
    }

    pub fn finish_ndarray_state(&mut self) {
        self.awaiting_states.pop();
    }

    pub fn awaiting_ndarray_states(&self) -> &[usize] {
        &self.awaiting_states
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
        [Symbol::Qw8Module, Symbol::Qw8ClassName] => Symbol::Qw8ClassTag,
        _ => Symbol::Other,
    }
}

fn fixed_shape(code: u8, operands: &[Option<i64>]) -> Option<Option<Rc<[i64]>>> {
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

fn collect_dims(operands: &[Option<i64>]) -> Option<Rc<[i64]>> {
    operands.iter().copied().collect()
}

fn string_symbol(data: &[u8]) -> Symbol {
    match data {
        b"numpy" => Symbol::Numpy,
        b"dtype" => Symbol::DtypeName,
        b"ndarray" => Symbol::NdarrayName,
        b"numpy.core.multiarray" | b"numpy._core.multiarray" => Symbol::Multiarray,
        b"_reconstruct" => Symbol::ReconstructName,
        b"__main__" => Symbol::Qw8Module,
        b"QuantizedWeight8bit" => Symbol::Qw8ClassName,
        b"<" => Symbol::LittleEndian,
        b"|" => Symbol::ByteOrderIndependent,
        b"f4" => Symbol::DtypeArg(Dtype::Supported(TensorDType::F32)),
        b"i1" => Symbol::DtypeArg(Dtype::Supported(TensorDType::I8)),
        _ => Symbol::Other,
    }
}

fn is_integer_operand(code: u8) -> bool {
    matches!(
        code,
        OP_BININT | OP_BININT1 | OP_BININT2 | b'I' | b'L' | 0x8a | 0x8b
    )
}

fn is_noninteger_literal(code: u8) -> bool {
    // Keep invalid dimensions in their operand positions through the tuple close.
    matches!(code,
        b'N' | b'F' | b'G' | 0x88..=0x89 // None, floats and booleans
        | b']' | b'}' | 0x8f // empty list, dict and set
        | b'C' | b'B' | b'S' | b'T' | b'U' | b'V' | b'X' | 0x8c..=0x8e // bytes and strings
    )
}

fn integer(op: Instruction<'_>) -> Option<i64> {
    match op.code {
        OP_BININT1 => Some(i64::from(op.data[0])),
        OP_BININT2 => Some(i64::from(u16::from_le_bytes(op.data.try_into().unwrap()))),
        OP_BININT => Some(i64::from(i32::from_le_bytes(op.data.try_into().unwrap()))),
        b'I' => std::str::from_utf8(op.data)
            .ok()?
            .trim_end()
            .parse::<i64>()
            .ok(),
        b'L' => {
            let text = std::str::from_utf8(op.data).ok()?.trim_end();
            text.strip_suffix('L').unwrap_or(text).parse::<i64>().ok()
        }
        0x8a | 0x8b => long_dimension(op.data),
        _ => None,
    }
}

fn legacy_boolean(data: &[u8]) -> Option<bool> {
    match std::str::from_utf8(data).ok()?.trim_end() {
        "00" => Some(false),
        "01" => Some(true),
        _ => None,
    }
}

fn long_dimension(data: &[u8]) -> Option<i64> {
    let negative = data.last().is_some_and(|byte| byte & 0x80 != 0);
    let extension = if negative { 0xff } else { 0 };
    let len = data.len().min(8);
    let mut bytes = [extension; 8];
    bytes[..len].copy_from_slice(&data[..len]);
    let value = i64::from_le_bytes(bytes);
    if (value < 0) != negative || data[len..].iter().any(|&byte| byte != extension) {
        return None;
    }
    Some(value)
}
