//! Typed SSA optimising compiler graph between register bytecode and Cranelift IR.
//!
//! # Architecture
//!
//! The optimiser replaces per-opcode translation (where fast and slow paths rejoin after
//! every bytecode instruction, discarding all proven type and layout facts) with a typed
//! SSA graph where guards are explicit operations that exit to cold deoptimization blocks.
//!
//! ## SSA Graph
//!
//! An [`OptGraph`] owns a vector of basic [`Block`]s identified by [`BlockId`], a table of
//! [`FrameState`] snapshots referenced by deopt-capable instructions, and a monotonic
//! [`ValId`] allocator. Each [`Block`] contains:
//!
//! - `preds`: predecessor [`BlockId`]s in the CFG.
//! - `phis`: SSA [`Phi`] nodes joining register values from predecessors.
//! - `insts`: sequential [`Inst`] nodes, each producing a [`ValId`] with a [`Repr`] and [`Facts`].
//! - `term`: a single [`Terminator`] (`Jump`, `Branch`, `Return`, `Deopt`, or `Unreachable`).
//!
//! ## Representations and Facts
//!
//! Every SSA value carries:
//!
//! - A machine [`Repr`] (`I32`, `U32`, `F64`, `Bool`, or `Boxed`).
//! - Semantic [`Facts`]: static [`ValueType`], optional hidden-class shape ID, optional
//!   monomorphic callee `proto_id`, dense-array flag, optional [`TaKind`], and optional
//!   closed integer range `(min, max)`.
//!
//! ## Separate Check Operations and Deopt Exits
//!
//! Guards (`CheckInt`, `CheckNumber`, `CheckBool`, `CheckShape`, `CheckDenseArray`,
//! `CheckTypedArray`, `CheckBounds`, `CheckCallee`, `CheckValidityCell`, `CheckNotHole`)
//! do **not** rejoin the fast path. On failure they exit to a cold deoptimization stub
//! using the attached [`FrameState`] (`pc`, `live_regs`, and optional inlined `caller`
//! chain). Boxing happens only inside the cold exit path, so every proven fact remains
//! valid for all code dominated by the check until an instruction whose [`Effects`]
//! invalidates it.
//!
//! To prevent compile–deopt loops, [`OptGraph::deopted_pcs`] records bytecode PCs that
//! have already triggered a deoptimization exit. At those PCs the type pass keeps a boxed
//! joining fallback path instead of emitting a speculating check.
//!
//! ## Single "Can Change" Table ([`Effects`])
//!
//! Every [`Op`] has an explicit entry in [`op_effects`], returning an [`Effects`] bitmask
//! (`SHAPES`, `ELEMENTS`, `LENGTHS`, `GLOBALS`, `CALLS_JS`, `MAY_GC`, or `ALL`). Any
//! generic or unrecognised operation returns [`Effects::ALL`]. GVN, LICM, BCE, and
//! escape analysis all consult only [`op_effects`] and [`op_reads_effects`].
//!
//! ## Pass Pipeline
//!
//! 1. **build** ([`build`]): bytecode → SSA graph with CFG, liveness-driven phis,
//!    [`FrameState`] snapshots, and `(a op b) | 0` wrapping `i32` recognition.
//! 2. **types** ([`types`]): forward fixed-point type/representation inference and
//!    boundary check/unbox/box insertion (respecting `deopted_pcs`).
//! 3. **gvn** ([`gvn`]): dominator-tree value numbering and redundant check/load
//!    elimination invalidated by [`Effects`].
//! 4. **licm** ([`licm`]): loop-invariant check and load hoisting into preheaders.
//! 5. **bce** ([`bce`]): induction-variable detection and `CheckBounds` / overflow
//!    elimination.
//! 6. **escape** ([`escape`]): escape analysis and scalar-replacement scaffold for
//!    non-escaping allocations.
//! 7. **lower** ([`lower`]): SSA graph → Cranelift IR.

use std::collections::{HashMap, HashSet};
use std::ops::{BitAnd, BitOr, BitOrAssign};

pub mod bce;
pub mod build;
pub mod escape;
pub mod gvn;
pub mod licm;
pub mod lower;
pub mod types;

/// Basic block identifier inside an [`OptGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(pub u32);

impl BlockId {
    /// Returns the block index as a `usize`.
    #[inline]
    pub fn idx(self) -> usize {
        self.0 as usize
    }
}

/// SSA value identifier inside an [`OptGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValId(pub u32);

/// Machine-level representation assigned to an SSA value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Repr {
    /// Unboxed signed 32-bit integer.
    I32,
    /// Unboxed unsigned 32-bit integer.
    U32,
    /// Unboxed IEEE-754 64-bit float.
    F64,
    /// Unboxed boolean (`0` or `1`).
    Bool,
    /// NaN-boxed `JsValue` (64-bit).
    Boxed,
}

impl Repr {
    /// Lattice join of two representations.
    #[inline]
    pub fn join(self, other: Self) -> Self {
        if self == other {
            return self;
        }
        match (self, other) {
            (Self::I32, Self::F64) | (Self::F64, Self::I32) => Self::F64,
            (Self::U32, Self::F64) | (Self::F64, Self::U32) => Self::F64,
            (Self::I32, Self::U32) | (Self::U32, Self::I32) => Self::F64,
            _ => Self::Boxed,
        }
    }
}

/// Semantic JavaScript value type inferred for an SSA value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ValueType {
    /// Unknown or mixed type.
    Unknown,
    /// `undefined`.
    Undef,
    /// `null`.
    Null,
    /// `boolean`.
    Bool,
    /// Signed 32-bit integer.
    Int32,
    /// IEEE-754 number (int32 or f64).
    Number,
    /// JS string.
    String,
    /// Ordinary JS object.
    Object,
    /// JS `Array`.
    Array,
    /// JS `TypedArray`.
    TypedArray,
    /// JS function / closure.
    Function,
}

impl ValueType {
    /// Lattice join of two semantic value types.
    #[inline]
    pub fn join(self, other: Self) -> Self {
        if self == other {
            return self;
        }
        match (self, other) {
            (Self::Int32, Self::Number) | (Self::Number, Self::Int32) => Self::Number,
            (Self::Array, Self::Object) | (Self::Object, Self::Array) => Self::Object,
            (Self::TypedArray, Self::Object) | (Self::Object, Self::TypedArray) => Self::Object,
            (Self::Function, Self::Object) | (Self::Object, Self::Function) => Self::Object,
            _ => Self::Unknown,
        }
    }
}

/// TypedArray element kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TaKind {
    /// `Int8Array`
    I8,
    /// `Uint8Array`
    U8,
    /// `Uint8ClampedArray`
    U8C,
    /// `Int16Array`
    I16,
    /// `Uint16Array`
    U16,
    /// `Int32Array`
    I32,
    /// `Uint32Array`
    U32,
    /// `Float32Array`
    F32,
    /// `Float64Array`
    F64,
}

/// Proven semantic facts attached to an SSA value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Facts {
    /// Inferred JS value type.
    pub ty: ValueType,
    /// Proven hidden-class shape ID, if known.
    pub shape: Option<u32>,
    /// Proven monomorphic callee prototype ID, if known.
    pub callee_proto: Option<u32>,
    /// True if proven to be a dense ordinary JS array (no holes/getters/sparse storage).
    pub dense_array: bool,
    /// Proven `TypedArray` element kind, if known.
    pub ta_kind: Option<TaKind>,
    /// Proven closed integer range `(min, max)`, if known.
    pub range: Option<(i64, i64)>,
}

impl Default for Facts {
    fn default() -> Self {
        Self::unknown()
    }
}

impl Facts {
    /// Unknown facts (lattice top).
    #[inline]
    pub const fn unknown() -> Self {
        Self {
            ty: ValueType::Unknown,
            shape: None,
            callee_proto: None,
            dense_array: false,
            ta_kind: None,
            range: None,
        }
    }

    /// Exact signed 32-bit integer facts with an optional range.
    #[inline]
    pub const fn int32(range: Option<(i64, i64)>) -> Self {
        Self {
            ty: ValueType::Int32,
            shape: None,
            callee_proto: None,
            dense_array: false,
            ta_kind: None,
            range,
        }
    }

    /// General number facts.
    #[inline]
    pub const fn number() -> Self {
        Self {
            ty: ValueType::Number,
            shape: None,
            callee_proto: None,
            dense_array: false,
            ta_kind: None,
            range: None,
        }
    }

    /// Boolean facts.
    #[inline]
    pub const fn boolean() -> Self {
        Self {
            ty: ValueType::Bool,
            shape: None,
            callee_proto: None,
            dense_array: false,
            ta_kind: None,
            range: None,
        }
    }

    /// `undefined` facts.
    #[inline]
    pub const fn undef() -> Self {
        Self {
            ty: ValueType::Undef,
            shape: None,
            callee_proto: None,
            dense_array: false,
            ta_kind: None,
            range: None,
        }
    }

    /// `null` facts.
    #[inline]
    pub const fn null() -> Self {
        Self {
            ty: ValueType::Null,
            shape: None,
            callee_proto: None,
            dense_array: false,
            ta_kind: None,
            range: None,
        }
    }

    /// String facts.
    #[inline]
    pub const fn string() -> Self {
        Self {
            ty: ValueType::String,
            shape: None,
            callee_proto: None,
            dense_array: false,
            ta_kind: None,
            range: None,
        }
    }

    /// Lattice join of two fact sets.
    #[inline]
    pub fn join(&self, other: &Self) -> Self {
        let range = match (self.range, other.range) {
            (Some((lo1, hi1)), Some((lo2, hi2))) => Some((lo1.min(lo2), hi1.max(hi2))),
            _ => None,
        };
        Self {
            ty: self.ty.join(other.ty),
            shape: if self.shape == other.shape {
                self.shape
            } else {
                None
            },
            callee_proto: if self.callee_proto == other.callee_proto {
                self.callee_proto
            } else {
                None
            },
            dense_array: self.dense_array && other.dense_array,
            ta_kind: if self.ta_kind == other.ta_kind {
                self.ta_kind
            } else {
                None
            },
            range,
        }
    }
}

/// Bitflag set describing what program state an [`Op`] may mutate or observe.
///
/// This is the **single source of truth** used by GVN, LICM, BCE, and escape analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Effects(pub u8);

impl Effects {
    /// No observable side effects.
    pub const NONE: Self = Self(0);
    /// May mutate hidden-class shapes, prototypes, or property attributes.
    pub const SHAPES: Self = Self(1 << 0);
    /// May mutate array or typed-array elements.
    pub const ELEMENTS: Self = Self(1 << 1);
    /// May mutate array/typed-array lengths or backing storage pointers.
    pub const LENGTHS: Self = Self(1 << 2);
    /// May mutate global bindings or global object properties.
    pub const GLOBALS: Self = Self(1 << 3);
    /// May execute arbitrary JavaScript (calls, getters, setters, `valueOf`, etc.).
    pub const CALLS_JS: Self = Self(1 << 4);
    /// May trigger garbage collection (allocations, calls).
    pub const MAY_GC: Self = Self(1 << 5);
    /// Conservative mask: may change everything.
    pub const ALL: Self = Self(0b0011_1111);

    /// Returns the raw bit representation.
    #[inline]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Returns `true` if no effect bits are set.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` if `self` and `other` share any effect bit.
    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Returns the union of two effect sets.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` if all bits in `other` are set in `self`.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

impl BitOr for Effects {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for Effects {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for Effects {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

/// Comparison operator kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CmpKind {
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `==`
    Eq,
    /// `===`
    StrictEq,
    /// `!=`
    Ne,
    /// `!==`
    StrictNe,
}

/// Arithmetic operator kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArithOp {
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
    /// `/`
    Div,
    /// `%`
    Mod,
    /// Unary `-`
    Neg,
}

/// Bitwise operator kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BitOp {
    /// `&`
    And,
    /// `|`
    Or,
    /// `^`
    Xor,
    /// `<<`
    Shl,
    /// `>>`
    Shr,
    /// `>>>`
    UShr,
    /// Unary `~`
    Not,
}

/// Single cached entry in a polymorphic property read ([`Op::GetPropPoly`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PropGetEntry {
    /// Own data property at fixed `slot` (inline or overflow).
    Own {
        /// Expected receiver hidden-class shape ID.
        shape: u32,
        /// Slot index on the receiver object.
        slot: u32,
    },
    /// 1-hop prototype data property on `holder_idx` guarded by `proto_shape`.
    Proto1Hop {
        /// Expected receiver hidden-class shape ID.
        shape: u32,
        /// Expected direct prototype handle index (`holder_idx`).
        holder_idx: u32,
        /// Expected hidden-class shape ID of the holder prototype.
        proto_shape: u32,
        /// Slot index on the holder prototype object.
        slot: u32,
    },
    /// Cached missing property on receiver `shape` with direct prototype `expected_proto_idx`.
    Missing {
        /// Expected receiver hidden-class shape ID.
        shape: u32,
        /// Expected direct prototype handle index (`0` for `null` prototype).
        expected_proto_idx: u32,
    },
    /// Multi-hop prototype data property on `holder_idx` guarded by a `ValidityCell`.
    ProtoChain {
        /// Expected receiver hidden-class shape ID.
        shape: u32,
        /// Expected direct prototype handle index (`0` for `null` prototype).
        expected_proto_idx: u32,
        /// Prototype holder arena handle index.
        holder_idx: u32,
        /// Slot index on the holder prototype object.
        slot: u32,
        /// Optional expected hidden-class shape ID of the holder prototype.
        proto_shape: Option<u32>,
        /// Raw pointer to the `ValidityCell`'s `AtomicU32` version word.
        validity_cell_ptr: usize,
        /// Expected `ValidityCell` version.
        expected_version: u32,
    },
}

/// Single cached entry in a polymorphic property write ([`Op::SetPropPoly`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PropSetEntry {
    /// Expected receiver hidden-class shape ID.
    pub shape: u32,
    /// Slot index on the receiver object (inline or overflow).
    pub slot: u32,
}

/// Single cached shape-transition entry in a polymorphic property write ([`Op::SetPropPoly`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PropTransitionEntry {
    /// Receiver shape before transition.
    pub old_shape: u32,
    /// Receiver shape after transition.
    pub new_shape: u32,
    /// Slot written by the transition (inline or overflow).
    pub slot: u32,
    /// Expected direct prototype handle index (`0` for `null` prototype).
    pub expected_proto_idx: u32,
    /// Raw pointer to the prototype `ValidityCell` `AtomicU32` version word (`0` if none).
    pub validity_cell_ptr: usize,
    /// Expected `ValidityCell` version when `validity_cell_ptr != 0`.
    pub expected_version: u32,
}

/// Deoptimization frame snapshot attached to a check or speculative instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameState {
    /// Prototype ID owning this frame (`graph.proto_id` for caller, callee ID when inlined).
    pub proto_id: u32,
    /// Bytecode PC to resume at in the interpreter on deoptimization.
    pub pc: u32,
    /// Live bytecode register mappings `(reg, value)` materialized only in the cold exit.
    pub live_regs: Vec<(u16, ValId)>,
    /// Outer caller frame state when inside an inlined callee.
    pub caller: Option<Box<FrameState>>,
}

/// Typed SSA operation.
#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    // --- Constants & entry ---
    /// Immediate signed 32-bit integer constant.
    ConstI32(i32),
    /// Immediate IEEE-754 64-bit float constant.
    ConstF64(f64),
    /// Immediate boolean constant.
    ConstBool(bool),
    /// `undefined` constant.
    ConstUndef,
    /// `null` constant.
    ConstNull,
    /// Opaque NaN-boxed `JsValue` constant bits.
    ConstBoxed(u64),
    /// Entry value of a bytecode register (parameter or initial `undefined`).
    Param(u16),
    /// Loads a boxed bytecode register directly from `ctx.regs[reg]` (OSR / handler entry).
    LoadReg {
        /// Bytecode register index.
        reg: u16,
    },
    /// General bytecode operation executed via `JitHelpers::exec_single_op`.
    BytecodeOp {
        /// Bytecode PC to execute.
        pc: u32,
        /// Optional destination register written by `exec_single_op`.
        dst: Option<u16>,
        /// Snapshot of all live registers at `pc` flushed before the helper call.
        frame: u32,
    },
    /// Cold-path `Throw` / `ThrowTypeError` executed via `JitHelpers::exec_single_op`.
    /// Excluded from `op_is_general_form` so cold throw branches never reject a function.
    ColdThrow {
        /// Bytecode PC of the throw opcode.
        pc: u32,
        /// Snapshot of all live registers at `pc` flushed before the helper call.
        frame: u32,
    },
    /// Constant string loaded from `proto.constants[const_idx]` via `JitHelpers::load_const_str`.
    LoadConstStr {
        /// Constant table index in the caller prototype.
        const_idx: u16,
    },
    /// Entry `this` binding.
    This,

    // --- Separate check operations (exit to cold deopt block on failure) ---
    /// Guard that `val` is a signed 32-bit integer.
    CheckInt {
        /// Value to check.
        val: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Guard that `val` is a number (int32 or f64).
    CheckNumber {
        /// Value to check.
        val: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Guard that `val` is a boolean.
    CheckBool {
        /// Value to check.
        val: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Guard that `obj` has hidden-class `shape`.
    CheckShape {
        /// Object value to check.
        obj: ValId,
        /// Expected hidden-class shape ID.
        shape: u32,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Guard that `obj` has hidden-class `shape` and is writable (not dict/frozen/prototype/host-override).
    CheckShapeWritable {
        /// Object value to check.
        obj: ValId,
        /// Expected hidden-class shape ID.
        shape: u32,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Guard that `obj` is a dense JS array or supported `TypedArray` with valid backing storage.
    CheckSeq {
        /// Sequence value (Array or TypedArray) to check.
        obj: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Guard that `obj` is a dense ordinary JS array.
    CheckDenseArray {
        /// Array value to check.
        obj: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Guard that `obj` is a `TypedArray` of element kind `kind`.
    CheckTypedArray {
        /// TypedArray value to check.
        obj: ValId,
        /// Expected element kind.
        kind: TaKind,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Guard that `0 <= idx < len`.
    CheckBounds {
        /// Index value.
        idx: ValId,
        /// Container length value.
        len: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Guard that `callee` is a closure whose prototype matches `proto_id`.
    CheckCallee {
        /// Callee value.
        callee: ValId,
        /// Expected function prototype ID.
        proto_id: u32,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Guard that a validity cell still matches `expected_version`.
    CheckValidityCell {
        /// Validity cell identifier.
        cell_id: u32,
        /// Expected monotonic version.
        expected_version: u32,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Guard that a loaded array element is not the array-hole sentinel.
    CheckNotHole {
        /// Element value to check.
        val: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Guard that `ctx.iteration_intact_ptr` still points to a non-zero byte.
    CheckIterationIntact {
        /// Deopt frame state index.
        frame: u32,
    },
    /// Guard that `Function.prototype.apply` is unmodified and `callee` is a plain
    /// `Function` with default `[[Prototype]]` and no own properties.
    CheckFnApplyIntact {
        /// Target function value on which `.apply` is being forwarded.
        callee: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Guard that `callee` matches `ctx.builtin_fn_bits[builtin_id]`.
    CheckArrayMethod {
        /// Callee value loaded from `.forEach`/`.reduce`/`.map`/`.filter`.
        callee: ValId,
        /// [`crate::ic::BuiltinId`] index.
        builtin_id: u8,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Guard that `ArraySpeciesCreate` for `arr` produces a plain `Array`.
    CheckArraySpeciesOk {
        /// Receiver array value.
        arr: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Guard that `arr` is an ordinary Array with default `Array.prototype` and unmodified method.
    CheckArrayProtoMethod {
        /// Receiver array value.
        arr: ValId,
        /// Constant-pool index of the method name.
        name_idx: u16,
        /// Property IC index for method lookup.
        ic_idx: u16,
        /// [`crate::ic::BuiltinId`] index.
        builtin_id: u8,
        /// Optional monomorphic 1-hop Array prototype entry `(holder_idx, proto_shape, holder_slot)`.
        mono_proto: Option<(u32, u32, u32)>,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Guard that `recv` is a plain `Map`/`Set` with no own properties, expected prototype,
    /// unchanged prototype shape, and unmodified builtin method slot.
    CheckCollectionProtoMethod {
        /// Receiver `Map` or `Set` value.
        recv: ValId,
        /// Expected [`crate::value::HeapKind`] discriminant (`Map` or `Set`).
        expected_kind: u8,
        /// Expected prototype holder cell index (`Map.prototype` / `Set.prototype`).
        holder_idx: u32,
        /// Expected prototype hidden class shape id.
        proto_shape: u32,
        /// Property slot index of the method on the prototype holder.
        holder_slot: u32,
        /// [`crate::ic::BuiltinId`] index.
        builtin_id: u8,
        /// Deopt frame state index (points at the fused `GetPropIc`).
        frame: u32,
    },

    // --- Boxing / unboxing / numeric conversions ---
    /// Unbox a known-int32 `Boxed` value to `I32`.
    UnboxI32(ValId),
    /// Unbox a known-number `Boxed` value to `F64`.
    UnboxF64(ValId),
    /// Unbox a known-bool `Boxed` value to `Bool`.
    UnboxBool(ValId),
    /// Box an `I32` value into a NaN-boxed `JsValue`.
    BoxI32(ValId),
    /// Box an `F64` value into a NaN-boxed `JsValue`.
    BoxF64(ValId),
    /// Box a `Bool` value into a NaN-boxed `JsValue`.
    BoxBool(ValId),
    /// Convert `I32` to `F64`.
    I32ToF64(ValId),
    /// Truncate `F64` to signed `I32` (`ToInt32`).
    F64ToI32(ValId),
    /// Truncate `F64` in `[-2^52, 2^52]` to signed `I32` modularly (`ToInt32`), deopting outside range or on NaN.
    TruncF64ToI32 {
        /// Source value (`F64`).
        val: ValId,
        /// Deopt frame state index.
        frame: u32,
    },

    // --- Arithmetic, bitwise, and comparisons ---
    /// Checked `I32` arithmetic. When `no_overflow` is `false`, overflow or divide-by-zero deopts.
    ArithI32 {
        /// Operation kind.
        op: ArithOp,
        /// Left operand (or sole operand for `Neg`).
        lhs: ValId,
        /// Right operand (`None` for unary `Neg`).
        rhs: Option<ValId>,
        /// True when proven not to overflow (e.g. by BCE).
        no_overflow: bool,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Wrapping 32-bit integer arithmetic (e.g. `(a + b) | 0`), never deopts.
    ArithI32Wrap {
        /// Operation kind.
        op: ArithOp,
        /// Left operand (or sole operand for `Neg`).
        lhs: ValId,
        /// Right operand (`None` for unary `Neg`).
        rhs: Option<ValId>,
    },
    /// IEEE-754 `F64` arithmetic.
    ArithF64 {
        /// Operation kind.
        op: ArithOp,
        /// Left operand (or sole operand for `Neg`).
        lhs: ValId,
        /// Right operand (`None` for unary `Neg`).
        rhs: Option<ValId>,
    },
    /// Bitwise `I32` operation.
    BitI32 {
        /// Operation kind.
        op: BitOp,
        /// Left operand (or sole operand for `Not`).
        lhs: ValId,
        /// Right operand (`None` for unary `Not`).
        rhs: Option<ValId>,
    },
    /// Unboxed `I32` comparison producing `Bool`.
    CmpI32 {
        /// Comparison kind.
        kind: CmpKind,
        /// Left operand.
        lhs: ValId,
        /// Right operand.
        rhs: ValId,
    },
    /// Unboxed `F64` comparison producing `Bool`.
    CmpF64 {
        /// Comparison kind.
        kind: CmpKind,
        /// Left operand.
        lhs: ValId,
        /// Right operand.
        rhs: ValId,
    },
    /// Boxed comparison (may invoke `valueOf`/`toString` for abstract comparisons).
    CmpBoxed {
        /// Comparison kind.
        kind: CmpKind,
        /// Left operand.
        lhs: ValId,
        /// Right operand.
        rhs: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// JavaScript `ToBoolean` producing `Bool`.
    Truthy(ValId),
    /// Boolean logical negation `!val`.
    NotBool(ValId),

    // --- Generic boxed operations (used when types are unknown or PC already deopted) ---
    /// Generic JS arithmetic on boxed values (may invoke `ToPrimitive` / concat strings).
    GenericArith {
        /// Operation kind.
        op: ArithOp,
        /// Left operand (or sole operand for `Neg`).
        lhs: ValId,
        /// Right operand (`None` for unary `Neg`).
        rhs: Option<ValId>,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Generic JS bitwise operation on boxed values (`ToInt32`).
    GenericBit {
        /// Operation kind.
        op: BitOp,
        /// Left operand (or sole operand for `Not`).
        lhs: ValId,
        /// Right operand (`None` for unary `Not`).
        rhs: Option<ValId>,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Generic JS `ToNumeric` coercion on a boxed value.
    GenericToNumeric {
        /// Source operand.
        src: ValId,
        /// Deopt frame state index.
        frame: u32,
    },

    // --- Arrays, typed arrays, objects, allocations, calls ---
    /// Reads the length of a dense JS array.
    ArrayLen {
        /// Array value (already guarded by `CheckDenseArray`).
        arr: ValId,
    },
    /// Reads the backing element pointer of a dense JS array.
    ArrayDataPtr {
        /// Array value (already guarded by `CheckDenseArray`).
        arr: ValId,
    },
    /// Reads the element length of a `TypedArray`.
    TypedArrayLen {
        /// TypedArray value (already guarded by `CheckTypedArray`).
        ta: ValId,
    },
    /// Reads the backing buffer pointer of a `TypedArray`.
    TypedArrayDataPtr {
        /// TypedArray value (already guarded by `CheckTypedArray`).
        ta: ValId,
    },
    /// Reads the non-negative `i32` length of a dense JS array or `TypedArray` (already guarded by `CheckSeq`).
    LoadSeqLen {
        /// Sequence value (Array or TypedArray).
        obj: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Reads the backing data pointer of a dense JS array or `TypedArray` (already guarded by `CheckSeq`).
    LoadSeqDataPtr {
        /// Sequence value (Array or TypedArray).
        obj: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Reads the `shape_or_tag` header word of a dense JS array or `TypedArray`.
    LoadSeqTag {
        /// Sequence value (Array or TypedArray).
        obj: ValId,
    },
    /// Speculative guard that `obj` is a dense Vec-backed JS array (`FAST_META_ARRAY`).
    CheckDenseVecArray {
        /// Array value to check.
        obj: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Reads the non-negative `i32` length of a `FAST_META_ARRAY` (already guarded by `CheckDenseVecArray`).
    LoadDenseVecLen {
        /// Dense Vec array value.
        obj: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Reads the backing data pointer (`hdr + 24`) of a `FAST_META_ARRAY` (already guarded by `CheckDenseVecArray`).
    LoadDenseVecDataPtr {
        /// Dense Vec array value.
        obj: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Speculatively loads an `i32` element from a `FAST_META_ARRAY` at a bounds-checked index.
    LoadDenseVecElem {
        /// Hoisted backing data pointer from [`Op::LoadDenseVecDataPtr`].
        data: ValId,
        /// Bounds-checked element index.
        idx: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Loads an element from a sequence at a bounds-checked index (dense `Array` or `TypedArray`).
    LoadSeqElement {
        /// Sequence value (Array or TypedArray).
        obj: ValId,
        /// Hoisted backing data pointer from [`Op::LoadSeqDataPtr`].
        data: ValId,
        /// Hoisted `shape_or_tag` from [`Op::LoadSeqTag`].
        tag: ValId,
        /// Bounds-checked element index.
        idx: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Stores an element into a sequence at a bounds-checked index (dense `Array` or `TypedArray`).
    StoreSeqElement {
        /// Sequence value (Array or TypedArray).
        obj: ValId,
        /// Hoisted backing data pointer from [`Op::LoadSeqDataPtr`].
        data: ValId,
        /// Hoisted `shape_or_tag` from [`Op::LoadSeqTag`].
        tag: ValId,
        /// Bounds-checked element index.
        idx: ValId,
        /// Value to store.
        val: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Reads a global binding via `ctx.global_ics_ptr[name_idx]`.
    GetGlobal {
        /// Name constant index in `FunctionProto::constants`.
        name_idx: u16,
        /// True when the result feeds `OpCode::Typeof` directly and may return `undefined` if missing.
        allow_missing_for_typeof: bool,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Reads a global binding from a snapshotted `GlobalIcSlot` (used by inlined
    /// forwarding wrappers whose target global name is absent from the caller's constants).
    /// Guards realm 0 plus `global_lex_ptr[lex_slot].initialized` (lexical) or
    /// `global_struct_epoch == var_struct_epoch` (`var`); deopts cleanly on mismatch.
    GetGlobalDirect {
        /// `GlobalIcSlot::lex_slot` (`u32::MAX` if not a lexical global).
        lex_slot: u32,
        /// Shape slot index on realm 0 `globalThis` (`u32::MAX` if dict-mode, lexical, or none).
        var_slot_idx: u32,
        /// `Vm::global_struct_epoch` under which `var_slot_idx` / `var_dict_idx` is valid.
        var_struct_epoch: u64,
        /// `GlobalIcSlot::var_dict_idx` (`u32::MAX` if none).
        var_dict_idx: u32,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Writes a global binding via `ctx.global_ics_ptr[name_idx]`.
    SetGlobal {
        /// Name constant index in `FunctionProto::constants`.
        name_idx: u16,
        /// Value to store.
        val: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Reads a captured variable slot from an arena `Context` cell.
    LoadCtx {
        /// Parent links to walk from `ctx.context_bits`.
        depth: u16,
        /// Slot index inside the target context.
        slot: u16,
        /// If `true`, deopt on `TAG_EMPTY` (TDZ check); otherwise yield `undefined`.
        checked: bool,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Loads a `JsFunction` cell's immutable `context_id: u32` (`0` if the function has no closure context).
    LoadFnCtx {
        /// Function value (`JsFunction` handle).
        func: ValId,
    },
    /// Reads a captured variable slot from an arena `Context` chain starting at `ctx_id`.
    LoadCtxFrom {
        /// Starting context cell offset (`I32`, from `LoadFnCtx`).
        ctx_id: ValId,
        /// Parent links to walk from `ctx_id`.
        depth: u16,
        /// Slot index inside the target context.
        slot: u16,
        /// If `true`, deopt on `TAG_EMPTY` (TDZ check); otherwise yield `undefined`.
        checked: bool,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Writes a captured variable slot in an arena `Context` chain starting at `ctx_id`.
    StoreCtxFrom {
        /// Starting context cell offset (`I32`, from `LoadFnCtx`).
        ctx_id: ValId,
        /// Parent links to walk from `ctx_id`.
        depth: u16,
        /// Slot index inside the target context.
        slot: u16,
        /// Value to store.
        val: ValId,
        /// If `true`, deopt if the existing slot is `TAG_EMPTY` (TDZ check).
        checked: bool,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Loads an element from a backing data pointer at a bounds-checked index.
    LoadElement {
        /// Backing data pointer value.
        data: ValId,
        /// Bounds-checked element index.
        idx: ValId,
        /// `None` for dense JS arrays, `Some(kind)` for typed arrays.
        kind: Option<TaKind>,
    },
    /// Stores an element into a backing data pointer at a bounds-checked index.
    StoreElement {
        /// Backing data pointer value.
        data: ValId,
        /// Bounds-checked element index.
        idx: ValId,
        /// Value to store.
        val: ValId,
        /// `None` for dense JS arrays, `Some(kind)` for typed arrays.
        kind: Option<TaKind>,
    },
    /// Loads an own object slot at a shape-guarded offset.
    LoadField {
        /// Object value (already guarded by `CheckShape`).
        obj: ValId,
        /// Fixed slot offset.
        slot: u32,
    },
    /// Generic property load via `JitHelpers::get_prop` (used outside loops for prototype methods).
    GetProp {
        /// Receiver object value.
        obj: ValId,
        /// Property name constant index.
        name_idx: u16,
        /// Inline cache slot index.
        ic_idx: u16,
        /// True when the IC has recorded getter entries (routed to old tier 2 until inline getters land).
        has_getter: bool,
        /// True when reading property `"call"` (enables `hasOwnProperty.call` fast path).
        is_call_prop: bool,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Polymorphic property read with inline/overflow own & proto dispatch,
    /// falling back directly to `JitHelpers::get_prop` on miss.
    GetPropPoly {
        /// Receiver object value.
        obj: ValId,
        /// Property name constant index.
        name_idx: u16,
        /// Property name atom ID + 1 for `mega_prop_cache` fallback (`0` = none).
        name_atom: u32,
        /// Inline cache slot index.
        ic_idx: u16,
        /// Cached shape entries (up to 8).
        entries: Box<[PropGetEntry]>,
        /// True when reading property `"call"` (enables `hasOwnProperty.call` fast path).
        is_call_prop: bool,
        /// True when all cached entries are own data properties on `HeapKind::Function`.
        is_fn_own: bool,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Monomorphic `super.prop` read guarded by home shape, home proto, validity cell, and
    /// holder shape/length, falling back to `JitHelpers::exec_single_op` on miss.
    GetSuperProp {
        /// Home object value.
        home: ValId,
        /// Bytecode PC of the `GetSuperPropIc` op (for slow fallback).
        pc: u32,
        /// Destination register index (for slow fallback).
        dst: u16,
        /// Expected home object shape id.
        expected_shape: u32,
        /// Expected home object prototype arena index (`0` = none).
        expected_proto_idx: u32,
        /// Holder prototype arena index.
        holder_idx: u32,
        /// Optional expected holder shape id.
        holder_shape: Option<u32>,
        /// Holder property slot index.
        holder_slot: u32,
        /// Raw pointer to `ValidityCell` version counter.
        validity_cell_ptr: usize,
        /// Expected `ValidityCell` version.
        expected_version: u32,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Megamorphic property read probing the VM-wide direct-mapped cache,
    /// falling back directly to `JitHelpers::get_prop` on miss.
    GetPropMega {
        /// Receiver object value.
        obj: ValId,
        /// Property name constant index.
        name_idx: u16,
        /// Interned property atom id (`atom.0 < u32::MAX`).
        atom_id: u32,
        /// Inline cache slot index.
        ic_idx: u16,
        /// True when reading property `"call"` (enables `hasOwnProperty.call` fast path).
        is_call_prop: bool,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Fast path for reading a 1-hop prototype data property (e.g. `.push`, `.slice`, `.test`)
    /// from an `Array`, `String`, `RegExp`, `Map`, or `Set` receiver's monomorphic prototype,
    /// falling back to `JitHelpers::get_prop` on miss.
    GetArrayProtoProp {
        /// Receiver value.
        obj: ValId,
        /// Expected receiver `HeapKind`.
        receiver_kind: crate::value::HeapKind,
        /// Property name constant index.
        name_idx: u16,
        /// Inline cache slot index.
        ic_idx: u16,
        /// Holder prototype arena cell index.
        holder_idx: u32,
        /// Expected `ShapeId` of `holder_idx`.
        proto_shape: u32,
        /// Property slot index on `holder_idx`.
        holder_slot: u32,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Direct compiled fast path for a monomorphic `Proxy` `get` trap site.
    GetPropProxy {
        /// Proxy receiver value.
        obj: ValId,
        /// Property name constant index (for slow fallback).
        name_idx: u16,
        /// Inline cache slot index (for slow fallback).
        ic_idx: u16,
        /// Expected hidden class of the plain non-dict `handler` object.
        handler_shape: u32,
        /// Inline property slot index of `"get"` on `handler`.
        trap_slot: u16,
        /// Expected `FunctionProto` id of the `"get"` trap closure.
        trap_proto_id: u32,
        /// Expected hidden class of the plain non-dict, non-frozen `target` object.
        target_shape: u32,
        /// Interned property key string handle bits passed as trap arg `q`.
        key_str_bits: u64,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Multi-part string concatenation (`+` chain) lowered to `JitHelpers::concat_n`.
    ConcatN {
        /// Concatenated operand values in left-to-right order.
        parts: Box<[ValId]>,
        /// Deopt frame state index (from the start of the chain).
        frame: u32,
    },
    /// Computed property read via `JitHelpers::get_index` (avoids `exec_single_op`).
    GetIndexSlow {
        /// Receiver object value.
        obj: ValId,
        /// Computed property key value.
        key: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Computed string-key property read probing `mega_prop_cache`,
    /// falling back to `JitHelpers::get_index` on miss.
    GetIndexKeyed {
        /// Receiver object value.
        obj: ValId,
        /// Computed property key value.
        key: ValId,
        /// Optional `(idx, snap_shape, snap_packed)` from the enclosing `for..in` `ObjectKeys`.
        for_in_slot: Option<(ValId, ValId, ValId)>,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Property existence check (`key in obj`) via `JitHelpers::runtime_op` (`RuntimeOp::In`).
    HasProp {
        /// Property key value.
        key: ValId,
        /// Target object value.
        obj: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Produces an array of enumerable own property keys for `for..in`.
    ObjectKeys {
        /// Target object value.
        obj: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Captures the `for..in` shape snapshot (`TAG_INT | shape`, or `TAG_UNDEFINED`).
    ForInSnapShape {
        /// Target object value.
        obj: ValId,
        /// Associated `Op::ObjectKeys` result value.
        keys: ValId,
    },
    /// Captures the `for..in` `(proto_idx << 28) | for_in_proto_ver` snapshot as an f64 bit pattern,
    /// or `TAG_UNDEFINED`.
    ForInSnapPacked {
        /// Target object value.
        obj: ValId,
        /// Associated `Op::ObjectKeys` result value.
        keys: ValId,
    },
    /// Returns `true` if `key` still exists on `obj` during `for..in` enumeration.
    ForInHasKey {
        /// Target object value.
        obj: ValId,
        /// Property key value.
        key: ValId,
        /// Optional `(shape, proto+ver)` snapshot values from [`Op::ForInSnapShape`] /
        /// [`Op::ForInSnapPacked`].
        snap: Option<(ValId, ValId)>,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Stores an own object slot at a shape-guarded offset.
    StoreField {
        /// Object value (already guarded by `CheckShape`).
        obj: ValId,
        /// Fixed slot offset.
        slot: u32,
        /// Value to store.
        val: ValId,
    },
    /// Direct property store/define via `JitHelpers::set_prop` or `define_own_prop`.
    SetProp {
        /// Receiver object value.
        obj: ValId,
        /// Property name constant index.
        name_idx: u16,
        /// Inline cache slot index.
        ic_idx: u16,
        /// Value to store.
        val: ValId,
        /// If `true`, calls `define_own_prop`; otherwise calls `set_prop`.
        define_own: bool,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Polymorphic own-property write with inline/overflow slot overwrites and
    /// shape-transition arms, falling back to `JitHelpers::define_own_prop` /
    /// `JitHelpers::set_prop` on miss.
    SetPropPoly {
        /// Receiver object value.
        obj: ValId,
        /// Property name constant index.
        name_idx: u16,
        /// Inline cache slot index.
        ic_idx: u16,
        /// Value to store.
        val: ValId,
        /// Cached writable own-property shape entries.
        entries: Box<[PropSetEntry]>,
        /// Cached shape-transition entries (mixed with `entries` or polymorphic transitions).
        transitions: Box<[PropTransitionEntry]>,
        /// If `true`, calls `define_own_prop` on miss; otherwise calls `set_prop`.
        define_own: bool,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Megamorphic property write probing the VM-wide direct-mapped cache,
    /// falling back directly to `JitHelpers::set_prop` on miss.
    SetPropMega {
        /// Receiver object value.
        obj: ValId,
        /// Property name constant index.
        name_idx: u16,
        /// Interned property atom id (`atom.0 < u32::MAX`).
        atom_id: u32,
        /// Inline cache slot index.
        ic_idx: u16,
        /// Value to store.
        val: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Shape-transition property write for null- or ordinary-prototype objects via
    /// inline transition (for plain inline slots) or `JitHelpers::set_prop_transition`,
    /// falling back to `JitHelpers::define_own_prop` / `JitHelpers::set_prop` on miss.
    SetPropTransition {
        /// Receiver object value.
        obj: ValId,
        /// Property name constant index.
        name_idx: u16,
        /// Inline cache slot index.
        ic_idx: u16,
        /// Value to store.
        val: ValId,
        /// Receiver shape before transition.
        old_shape: u32,
        /// Receiver shape after transition.
        new_shape: u32,
        /// Slot written by the transition.
        slot: u32,
        /// Expected direct prototype handle index (`0` for `null` prototype).
        expected_proto_idx: u32,
        /// Raw pointer to the prototype `ValidityCell` `AtomicU32` version word (`0` if none).
        validity_cell_ptr: usize,
        /// Expected `ValidityCell` version when `validity_cell_ptr != 0`.
        expected_version: u32,
        /// If `true`, `CreateDataPropertyOrThrow` semantics (inline transition + `define_own_prop` miss).
        define_own: bool,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Monomorphic/polymorphic private field read with inline arena shape+slot checks
    /// (up to 4 shapes), falling back to `exec_single_op` on miss.
    GetPrivate {
        /// Receiver object value.
        obj: ValId,
        /// Inline cache slot index.
        ic_idx: u16,
        /// Expected `(shape, slot)` pairs (1..=4 entries).
        entries: Box<[(u32, u32)]>,
        /// Bytecode PC for cold fallback.
        pc: u32,
        /// Destination bytecode register for cold fallback.
        dst: u16,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Monomorphic/polymorphic private field write with inline arena shape+slot checks
    /// (up to 4 shapes), falling back to `exec_single_op` on miss.
    SetPrivate {
        /// Receiver object value.
        obj: ValId,
        /// Value to store.
        val: ValId,
        /// Inline cache slot index.
        ic_idx: u16,
        /// Expected `(shape, slot)` pairs (1..=4 entries).
        entries: Box<[(u32, u32)]>,
        /// Bytecode PC for cold fallback.
        pc: u32,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Allocates an ordinary object with `shape` and `slot_count` slots.
    AllocObject {
        /// Initial hidden-class shape ID.
        shape: u32,
        /// Inline slot count.
        slot_count: u16,
    },
    /// Allocates an empty ordinary object via `JitHelpers::new_object`.
    NewObject {
        /// Deopt frame state index.
        frame: u32,
    },
    /// Allocates a fresh ordinary object with `final_shape` and directly initializes
    /// inline property slots `0..fields.len()` (all `< INLINE_PROP_SLOTS`).
    NewObjectWithShape {
        /// Final hidden-class shape ID after all fused transitions.
        final_shape: u32,
        /// Inline `(slot, val)` pairs to store directly into the new object.
        fields: Box<[(u32, ValId)]>,
        /// Deopt frame state index for the allocation slow path.
        frame: u32,
    },
    /// Allocates an array literal of `elems` via `JitHelpers::new_array`.
    NewArray {
        /// Element values (contiguous in source registers).
        elems: Box<[ValId]>,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Pushes an exception handler entry via `JitHelpers::push_try`.
    PushTry {
        /// Instruction index of catch handler (`u32::MAX` if absent).
        catch_target: u32,
        /// Register receiving thrown value in catch handler.
        catch_reg: u16,
        /// Instruction index of finally handler (`u32::MAX` if absent).
        finally_target: u32,
    },
    /// Pops the top exception handler entry via `JitHelpers::pop_try`.
    PopTry,
    /// Evaluates ECMAScript `typeof val` (inline primitive fast path + `JitHelpers::typeof_val`).
    Typeof {
        /// Operand value.
        val: ValId,
    },
    /// Allocates a closure for `proto_id`.
    AllocClosure {
        /// Function prototype ID.
        proto_id: u32,
    },
    /// Allocates a dense JS array with initial capacity `cap`.
    ArrayNewDense {
        /// Initial capacity (`I32`).
        cap: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Appends a single boxed value to a dense JS array via `JitHelpers::array_push_one`.
    ArrayPushOne {
        /// Target array value.
        arr: ValId,
        /// Boxed value to push.
        val: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Direct `Map`/`Set`/`WeakMap` method call after [`Op::CheckCollectionProtoMethod`].
    ///
    /// For `MapGet`, `MapHas`, `SetHas`, and `WEAKMAP_GET_BUILTIN_ID`, this lowers to a
    /// pure leaf C call with no frame flush, fuel sync, or error check.
    CollectionCall {
        /// Receiver `Map`, `Set`, or `WeakMap` value.
        recv: ValId,
        /// First argument (key/value).
        arg0: ValId,
        /// Optional second argument (value for `Map.prototype.set`, or guarded callee for
        /// `WEAKMAP_GET_BUILTIN_ID`).
        arg1: Option<ValId>,
        /// [`crate::ic::BuiltinId`] index, or `WEAKMAP_GET_BUILTIN_ID`.
        builtin_id: u8,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Stores a boxed value into a closure context slot.
    StoreCtx {
        /// Context chain depth (`0` = current frame context).
        depth: u16,
        /// Slot index within the target context.
        slot: u16,
        /// Value to store.
        val: ValId,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Stores a boxed value into a closure context slot after verifying the slot is initialized
    /// (not `TAG_EMPTY`), falling back to `JitHelpers::exec_single_op` on TDZ violation.
    StoreCtxChecked {
        /// Context chain depth (`0` = current frame context).
        depth: u16,
        /// Slot index within the target context.
        slot: u16,
        /// Value to store.
        val: ValId,
        /// Bytecode PC of the `StoreCtxChecked` op (for slow TDZ error fallback).
        pc: u32,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Direct or fallback JS call (may change everything and trigger GC).
    Call {
        /// Callee value.
        callee: ValId,
        /// Receiver (`this`) value.
        this_val: ValId,
        /// Call arguments.
        args: Box<[ValId]>,
        /// Optional call IC index in the caller prototype.
        call_ic_idx: Option<u32>,
        /// Expected monomorphic callee prototype id from the call IC, if known.
        expected_proto: Option<u32>,
        /// `0` = none, `1` = direct `obj.hasOwnProperty(key)`, `2` = `hasOwnProperty.call(obj, key)`,
        /// `3` = direct `str.trim()`, `4` = direct `arr.indexOf(x[, from])`.
        has_own_prop_kind: u8,
        /// Caller bytecode PC (for cold fallback).
        pc: u32,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Direct monomorphic built-in native call guarded by `ctx.builtin_fn_bits[builtin_id]`.
    /// Falls back to `JitHelpers::call` on guard miss.
    DirectNativeCall {
        /// Callee value.
        callee: ValId,
        /// Receiver (`this`) value.
        this_val: ValId,
        /// Call arguments.
        args: Box<[ValId]>,
        /// Target built-in ID.
        builtin_id: crate::ic::BuiltinId,
        /// Optional call IC index in the caller prototype (for cold fallback).
        call_ic_idx: Option<u32>,
        /// Deopt frame state index.
        frame: u32,
    },
    /// Generic JS call (may change everything and trigger GC).
    GenericCall {
        /// Callee value.
        callee: ValId,
        /// Call arguments.
        args: Vec<ValId>,
        /// Deopt frame state index.
        frame: u32,
    },

    // --- Graph utilities ---
    /// Alias for another SSA value (left by GVN/copy propagation).
    Copy(ValId),
    /// Eliminated instruction.
    Nop,
}

/// Returns the mutation/side-effect mask for `op`.
///
/// This is the **single** "can change" table consulted by all optimisation passes.
/// Every [`Op`] variant has an explicit arm; any generic operation returns [`Effects::ALL`].
#[inline]
pub fn op_effects(op: &Op) -> Effects {
    match op {
        Op::ConstI32(_)
        | Op::ConstF64(_)
        | Op::ConstBool(_)
        | Op::ConstUndef
        | Op::ConstNull
        | Op::ConstBoxed(_)
        | Op::LoadConstStr { .. }
        | Op::Param(_)
        | Op::LoadReg { .. }
        | Op::This
        | Op::CheckInt { .. }
        | Op::CheckNumber { .. }
        | Op::CheckBool { .. }
        | Op::CheckShape { .. }
        | Op::CheckShapeWritable { .. }
        | Op::CheckSeq { .. }
        | Op::CheckDenseArray { .. }
        | Op::CheckTypedArray { .. }
        | Op::CheckBounds { .. }
        | Op::CheckCallee { .. }
        | Op::CheckValidityCell { .. }
        | Op::CheckNotHole { .. }
        | Op::CheckIterationIntact { .. }
        | Op::CheckFnApplyIntact { .. }
        | Op::CheckArrayMethod { .. }
        | Op::CheckArrayProtoMethod { .. }
        | Op::CheckCollectionProtoMethod { .. }
        | Op::CheckArraySpeciesOk { .. }
        | Op::UnboxI32(_)
        | Op::UnboxF64(_)
        | Op::UnboxBool(_)
        | Op::BoxI32(_)
        | Op::BoxF64(_)
        | Op::BoxBool(_)
        | Op::I32ToF64(_)
        | Op::F64ToI32(_)
        | Op::TruncF64ToI32 { .. }
        | Op::ArithI32 { .. }
        | Op::ArithI32Wrap { .. }
        | Op::ArithF64 { .. }
        | Op::BitI32 { .. }
        | Op::CmpI32 { .. }
        | Op::CmpF64 { .. }
        | Op::Truthy(_)
        | Op::NotBool(_)
        | Op::ArrayLen { .. }
        | Op::ArrayDataPtr { .. }
        | Op::TypedArrayLen { .. }
        | Op::TypedArrayDataPtr { .. }
        | Op::LoadSeqLen { .. }
        | Op::LoadSeqDataPtr { .. }
        | Op::LoadSeqTag { .. }
        | Op::LoadSeqElement { .. }
        | Op::CheckDenseVecArray { .. }
        | Op::LoadDenseVecLen { .. }
        | Op::LoadDenseVecDataPtr { .. }
        | Op::LoadDenseVecElem { .. }
        | Op::GetGlobal { .. }
        | Op::GetGlobalDirect { .. }
        | Op::LoadCtx { .. }
        | Op::LoadFnCtx { .. }
        | Op::LoadCtxFrom { .. }
        | Op::LoadElement { .. }
        | Op::LoadField { .. }
        | Op::Copy(_)
        | Op::Nop => Effects::NONE,

        Op::StoreElement { .. } | Op::StoreSeqElement { .. } => Effects::ELEMENTS,
        Op::StoreField { .. } => Effects::SHAPES,
        Op::StoreCtx { .. } | Op::StoreCtxFrom { checked: false, .. } => Effects::GLOBALS,
        Op::StoreCtxChecked { .. } | Op::StoreCtxFrom { checked: true, .. } => Effects::ALL,
        Op::SetGlobal { .. } => Effects::GLOBALS,
        Op::AllocObject { .. }
        | Op::AllocClosure { .. }
        | Op::ArrayNewDense { .. }
        | Op::NewObject { .. }
        | Op::NewObjectWithShape { .. }
        | Op::NewArray { .. } => Effects::MAY_GC,
        Op::ArrayPushOne { .. } => Effects::ELEMENTS | Effects::LENGTHS | Effects::MAY_GC,
        Op::CollectionCall {
            arg1: None,
            builtin_id,
            ..
        } if *builtin_id == crate::ic::BuiltinId::MapGet.index() as u8
            || *builtin_id == crate::ic::BuiltinId::MapHas.index() as u8
            || *builtin_id == crate::ic::BuiltinId::SetHas.index() as u8 =>
        {
            Effects::NONE
        }
        Op::CollectionCall { builtin_id, .. } if *builtin_id == WEAKMAP_GET_BUILTIN_ID => {
            Effects::NONE
        }
        Op::CollectionCall { .. } => Effects::ELEMENTS | Effects::MAY_GC,
        Op::Typeof { .. } => Effects::NONE,
        Op::PushTry { .. } | Op::PopTry => Effects::ALL,
        Op::ForInSnapShape { .. } | Op::ForInSnapPacked { .. } => Effects::NONE,

        Op::CmpBoxed { .. }
        | Op::GetProp { .. }
        | Op::GetPropPoly { .. }
        | Op::GetSuperProp { .. }
        | Op::GetPropMega { .. }
        | Op::GetArrayProtoProp { .. }
        | Op::GetPropProxy { .. }
        | Op::GetIndexSlow { .. }
        | Op::GetIndexKeyed { .. }
        | Op::HasProp { .. }
        | Op::ObjectKeys { .. }
        | Op::ForInHasKey { .. }
        | Op::GetPrivate { .. }
        | Op::SetProp { .. }
        | Op::SetPropPoly { .. }
        | Op::SetPropMega { .. }
        | Op::SetPropTransition { .. }
        | Op::SetPrivate { .. }
        | Op::GenericArith { .. }
        | Op::ConcatN { .. }
        | Op::GenericBit { .. }
        | Op::GenericToNumeric { .. }
        | Op::Call { .. }
        | Op::DirectNativeCall { .. }
        | Op::GenericCall { .. }
        | Op::BytecodeOp { .. }
        | Op::ColdThrow { .. } => Effects::ALL,
    }
}

/// Returns the dependency effect mask whose mutation invalidates `op`'s proven result.
///
/// Used by both GVN (to kill tracked facts) and LICM (to decide if `op` is loop-invariant).
#[inline]
pub fn op_reads_effects(op: &Op) -> Effects {
    match op {
        Op::CheckShape { .. } | Op::CheckShapeWritable { .. } | Op::LoadField { .. } => {
            Effects::SHAPES
        }
        Op::LoadElement { .. } | Op::LoadSeqElement { .. } => Effects::ELEMENTS | Effects::LENGTHS,
        Op::LoadDenseVecElem { .. } | Op::CheckNotHole { .. } => Effects::ELEMENTS,
        Op::ArrayLen { .. }
        | Op::TypedArrayLen { .. }
        | Op::LoadSeqLen { .. }
        | Op::LoadDenseVecLen { .. } => Effects::LENGTHS,
        Op::ArrayDataPtr { .. }
        | Op::TypedArrayDataPtr { .. }
        | Op::LoadSeqDataPtr { .. }
        | Op::LoadDenseVecDataPtr { .. } => Effects::LENGTHS | Effects::MAY_GC,
        Op::CheckDenseArray { .. }
        | Op::CheckDenseVecArray { .. }
        | Op::CheckTypedArray { .. }
        | Op::CheckSeq { .. }
        | Op::LoadSeqTag { .. } => Effects::SHAPES | Effects::LENGTHS,
        Op::GetGlobal { .. }
        | Op::GetGlobalDirect { .. }
        | Op::LoadCtx { .. }
        | Op::LoadCtxFrom { .. } => Effects::GLOBALS,
        Op::CheckIterationIntact { .. }
        | Op::CheckFnApplyIntact { .. }
        | Op::CheckArrayMethod { .. }
        | Op::CheckArrayProtoMethod { .. }
        | Op::CheckCollectionProtoMethod { .. }
        | Op::CheckArraySpeciesOk { .. }
        | Op::CheckValidityCell { .. } => Effects::SHAPES | Effects::GLOBALS | Effects::CALLS_JS,
        Op::CollectionCall {
            arg1: None,
            builtin_id,
            ..
        } if *builtin_id == crate::ic::BuiltinId::MapGet.index() as u8
            || *builtin_id == crate::ic::BuiltinId::MapHas.index() as u8
            || *builtin_id == crate::ic::BuiltinId::SetHas.index() as u8 =>
        {
            Effects::ELEMENTS | Effects::CALLS_JS
        }
        Op::CollectionCall { builtin_id, .. } if *builtin_id == WEAKMAP_GET_BUILTIN_ID => {
            Effects::ELEMENTS | Effects::CALLS_JS
        }
        Op::GetPropPoly {
            entries,
            is_call_prop: false,
            ..
        } if !entries.is_empty()
            && entries
                .iter()
                .all(|e| matches!(e, PropGetEntry::Own { .. })) =>
        {
            Effects::SHAPES
        }
        Op::CmpBoxed { .. }
        | Op::GetProp { .. }
        | Op::GetPropPoly { .. }
        | Op::GetSuperProp { .. }
        | Op::GetPropMega { .. }
        | Op::GetArrayProtoProp { .. }
        | Op::GetPropProxy { .. }
        | Op::GetIndexSlow { .. }
        | Op::GetIndexKeyed { .. }
        | Op::HasProp { .. }
        | Op::ObjectKeys { .. }
        | Op::ForInSnapShape { .. }
        | Op::ForInSnapPacked { .. }
        | Op::ForInHasKey { .. }
        | Op::GetPrivate { .. }
        | Op::SetProp { .. }
        | Op::SetPropPoly { .. }
        | Op::SetPropMega { .. }
        | Op::SetPropTransition { .. }
        | Op::SetPrivate { .. }
        | Op::GenericArith { .. }
        | Op::ConcatN { .. }
        | Op::GenericBit { .. }
        | Op::GenericToNumeric { .. }
        | Op::Call { .. }
        | Op::DirectNativeCall { .. }
        | Op::GenericCall { .. }
        | Op::BytecodeOp { .. }
        | Op::ColdThrow { .. }
        | Op::PushTry { .. }
        | Op::PopTry
        | Op::LoadReg { .. } => Effects::ALL,
        Op::ConstI32(_)
        | Op::ConstF64(_)
        | Op::ConstBool(_)
        | Op::ConstUndef
        | Op::ConstNull
        | Op::ConstBoxed(_)
        | Op::LoadConstStr { .. }
        | Op::Param(_)
        | Op::This
        | Op::CheckInt { .. }
        | Op::CheckNumber { .. }
        | Op::CheckBool { .. }
        | Op::CheckBounds { .. }
        | Op::CheckCallee { .. }
        | Op::UnboxI32(_)
        | Op::UnboxF64(_)
        | Op::UnboxBool(_)
        | Op::BoxI32(_)
        | Op::BoxF64(_)
        | Op::BoxBool(_)
        | Op::I32ToF64(_)
        | Op::F64ToI32(_)
        | Op::TruncF64ToI32 { .. }
        | Op::ArithI32 { .. }
        | Op::ArithI32Wrap { .. }
        | Op::ArithF64 { .. }
        | Op::BitI32 { .. }
        | Op::CmpI32 { .. }
        | Op::CmpF64 { .. }
        | Op::Truthy(_)
        | Op::NotBool(_)
        | Op::StoreElement { .. }
        | Op::StoreSeqElement { .. }
        | Op::StoreField { .. }
        | Op::AllocObject { .. }
        | Op::AllocClosure { .. }
        | Op::NewObject { .. }
        | Op::NewObjectWithShape { .. }
        | Op::NewArray { .. }
        | Op::Typeof { .. }
        | Op::ArrayNewDense { .. }
        | Op::ArrayPushOne { .. }
        | Op::CollectionCall { .. }
        | Op::LoadFnCtx { .. }
        | Op::StoreCtx { .. }
        | Op::StoreCtxChecked { .. }
        | Op::StoreCtxFrom { .. }
        | Op::SetGlobal { .. }
        | Op::Copy(_)
        | Op::Nop => Effects::NONE,
    }
}

/// Calls `f` on every operand [`ValId`] read by `op`.
pub fn visit_op_operands(op: &Op, mut f: impl FnMut(ValId)) {
    match op {
        Op::ConstI32(_)
        | Op::ConstF64(_)
        | Op::ConstBool(_)
        | Op::ConstUndef
        | Op::ConstNull
        | Op::ConstBoxed(_)
        | Op::LoadConstStr { .. }
        | Op::Param(_)
        | Op::LoadReg { .. }
        | Op::BytecodeOp { .. }
        | Op::ColdThrow { .. }
        | Op::This
        | Op::CheckValidityCell { .. }
        | Op::CheckIterationIntact { .. }
        | Op::GetGlobal { .. }
        | Op::GetGlobalDirect { .. }
        | Op::LoadCtx { .. }
        | Op::AllocObject { .. }
        | Op::AllocClosure { .. }
        | Op::NewObject { .. }
        | Op::PushTry { .. }
        | Op::PopTry
        | Op::Nop => {}
        Op::NewObjectWithShape { fields, .. } => {
            for &(_, v) in fields.iter() {
                f(v);
            }
        }
        Op::NewArray { elems, .. } => {
            for &e in elems.iter() {
                f(e);
            }
        }
        Op::Typeof { val } => f(*val),
        Op::CheckInt { val, .. }
        | Op::CheckNumber { val, .. }
        | Op::CheckBool { val, .. }
        | Op::CheckNotHole { val, .. } => f(*val),
        Op::CheckShape { obj, .. }
        | Op::CheckShapeWritable { obj, .. }
        | Op::CheckSeq { obj, .. }
        | Op::CheckDenseArray { obj, .. }
        | Op::CheckTypedArray { obj, .. }
        | Op::CheckDenseVecArray { obj, .. }
        | Op::LoadDenseVecLen { obj, .. }
        | Op::LoadDenseVecDataPtr { obj, .. }
        | Op::LoadSeqLen { obj, .. }
        | Op::LoadSeqDataPtr { obj, .. }
        | Op::LoadSeqTag { obj }
        | Op::LoadField { obj, .. }
        | Op::GetProp { obj, .. }
        | Op::GetPropPoly { obj, .. }
        | Op::GetSuperProp { home: obj, .. }
        | Op::GetPropMega { obj, .. }
        | Op::GetArrayProtoProp { obj, .. }
        | Op::GetPropProxy { obj, .. }
        | Op::GetPrivate { obj, .. } => f(*obj),
        Op::ConcatN { parts, .. } => {
            for p in parts.iter() {
                f(*p);
            }
        }
        Op::CheckBounds { idx, len, .. } => {
            f(*idx);
            f(*len);
        }
        Op::CheckCallee { callee, .. }
        | Op::CheckFnApplyIntact { callee, .. }
        | Op::CheckArrayMethod { callee, .. } => f(*callee),
        Op::CheckArraySpeciesOk { arr, .. } | Op::CheckArrayProtoMethod { arr, .. } => f(*arr),
        Op::CheckCollectionProtoMethod { recv, .. } => f(*recv),
        Op::ArrayNewDense { cap, .. } => f(*cap),
        Op::ArrayPushOne { arr, val, .. } => {
            f(*arr);
            f(*val);
        }
        Op::CollectionCall {
            recv, arg0, arg1, ..
        } => {
            f(*recv);
            f(*arg0);
            if let Some(a1) = arg1 {
                f(*a1);
            }
        }
        Op::GetIndexSlow { obj, key, .. } => {
            f(*obj);
            f(*key);
        }
        Op::GetIndexKeyed {
            obj,
            key,
            for_in_slot,
            ..
        } => {
            f(*obj);
            f(*key);
            if let Some((idx, s, p)) = for_in_slot {
                f(*idx);
                f(*s);
                f(*p);
            }
        }
        Op::HasProp { key, obj, .. } => {
            f(*key);
            f(*obj);
        }
        Op::ObjectKeys { obj, .. } => f(*obj),
        Op::ForInSnapShape { obj, keys } | Op::ForInSnapPacked { obj, keys } => {
            f(*obj);
            f(*keys);
        }
        Op::ForInHasKey { obj, key, snap, .. } => {
            f(*obj);
            f(*key);
            if let Some((s, p)) = snap {
                f(*s);
                f(*p);
            }
        }
        Op::LoadFnCtx { func } => f(*func),
        Op::LoadCtxFrom { ctx_id, .. } => f(*ctx_id),
        Op::StoreCtxFrom { ctx_id, val, .. } => {
            f(*ctx_id);
            f(*val);
        }
        Op::StoreCtx { val, .. } => f(*val),
        Op::StoreCtxChecked { val, .. } => f(*val),
        Op::SetGlobal { val, .. } => f(*val),
        Op::UnboxI32(v)
        | Op::UnboxF64(v)
        | Op::UnboxBool(v)
        | Op::BoxI32(v)
        | Op::BoxF64(v)
        | Op::BoxBool(v)
        | Op::I32ToF64(v)
        | Op::F64ToI32(v)
        | Op::TruncF64ToI32 { val: v, .. }
        | Op::Truthy(v)
        | Op::NotBool(v)
        | Op::Copy(v) => f(*v),
        Op::GenericToNumeric { src, .. } => f(*src),
        Op::ArithI32 { lhs, rhs, .. }
        | Op::ArithI32Wrap { lhs, rhs, .. }
        | Op::ArithF64 { lhs, rhs, .. }
        | Op::BitI32 { lhs, rhs, .. }
        | Op::GenericArith { lhs, rhs, .. }
        | Op::GenericBit { lhs, rhs, .. } => {
            f(*lhs);
            if let Some(r) = rhs {
                f(*r);
            }
        }
        Op::CmpI32 { lhs, rhs, .. }
        | Op::CmpF64 { lhs, rhs, .. }
        | Op::CmpBoxed { lhs, rhs, .. } => {
            f(*lhs);
            f(*rhs);
        }
        Op::ArrayLen { arr } | Op::ArrayDataPtr { arr } => f(*arr),
        Op::TypedArrayLen { ta } | Op::TypedArrayDataPtr { ta } => f(*ta),
        Op::LoadElement { data, idx, .. } | Op::LoadDenseVecElem { data, idx, .. } => {
            f(*data);
            f(*idx);
        }
        Op::StoreElement { data, idx, val, .. } => {
            f(*data);
            f(*idx);
            f(*val);
        }
        Op::LoadSeqElement {
            obj,
            data,
            tag,
            idx,
            ..
        } => {
            f(*obj);
            f(*data);
            f(*tag);
            f(*idx);
        }
        Op::StoreSeqElement {
            obj,
            data,
            tag,
            idx,
            val,
            ..
        } => {
            f(*obj);
            f(*data);
            f(*tag);
            f(*idx);
            f(*val);
        }
        Op::StoreField { obj, val, .. }
        | Op::SetProp { obj, val, .. }
        | Op::SetPropPoly { obj, val, .. }
        | Op::SetPropMega { obj, val, .. }
        | Op::SetPropTransition { obj, val, .. }
        | Op::SetPrivate { obj, val, .. } => {
            f(*obj);
            f(*val);
        }
        Op::Call {
            callee,
            this_val,
            args,
            ..
        } => {
            f(*callee);
            f(*this_val);
            for &a in args.iter() {
                f(a);
            }
        }
        Op::DirectNativeCall {
            callee,
            this_val,
            args,
            ..
        } => {
            f(*callee);
            f(*this_val);
            for &a in args.iter() {
                f(a);
            }
        }
        Op::GenericCall { callee, args, .. } => {
            f(*callee);
            for &a in args {
                f(a);
            }
        }
    }
}

/// Rewrites every operand [`ValId`] in `op` using `f`.
pub fn rewrite_op_operands(op: &mut Op, mut f: impl FnMut(ValId) -> ValId) {
    match op {
        Op::ConstI32(_)
        | Op::ConstF64(_)
        | Op::ConstBool(_)
        | Op::ConstUndef
        | Op::ConstNull
        | Op::ConstBoxed(_)
        | Op::LoadConstStr { .. }
        | Op::Param(_)
        | Op::LoadReg { .. }
        | Op::BytecodeOp { .. }
        | Op::ColdThrow { .. }
        | Op::This
        | Op::CheckValidityCell { .. }
        | Op::CheckIterationIntact { .. }
        | Op::GetGlobal { .. }
        | Op::GetGlobalDirect { .. }
        | Op::LoadCtx { .. }
        | Op::AllocObject { .. }
        | Op::AllocClosure { .. }
        | Op::NewObject { .. }
        | Op::PushTry { .. }
        | Op::PopTry
        | Op::Nop => {}
        Op::NewObjectWithShape { fields, .. } => {
            for (_, v) in fields.iter_mut() {
                *v = f(*v);
            }
        }
        Op::NewArray { elems, .. } => {
            for e in elems.iter_mut() {
                *e = f(*e);
            }
        }
        Op::Typeof { val } => *val = f(*val),
        Op::CheckInt { val, .. }
        | Op::CheckNumber { val, .. }
        | Op::CheckBool { val, .. }
        | Op::CheckNotHole { val, .. } => *val = f(*val),
        Op::CheckShape { obj, .. }
        | Op::CheckShapeWritable { obj, .. }
        | Op::CheckSeq { obj, .. }
        | Op::CheckDenseArray { obj, .. }
        | Op::CheckTypedArray { obj, .. }
        | Op::CheckDenseVecArray { obj, .. }
        | Op::LoadDenseVecLen { obj, .. }
        | Op::LoadDenseVecDataPtr { obj, .. }
        | Op::LoadSeqLen { obj, .. }
        | Op::LoadSeqDataPtr { obj, .. }
        | Op::LoadSeqTag { obj }
        | Op::LoadField { obj, .. }
        | Op::GetProp { obj, .. }
        | Op::GetPropPoly { obj, .. }
        | Op::GetSuperProp { home: obj, .. }
        | Op::GetPropMega { obj, .. }
        | Op::GetArrayProtoProp { obj, .. }
        | Op::GetPropProxy { obj, .. }
        | Op::GetPrivate { obj, .. } => *obj = f(*obj),
        Op::ConcatN { parts, .. } => {
            for p in parts.iter_mut() {
                *p = f(*p);
            }
        }
        Op::CheckBounds { idx, len, .. } => {
            *idx = f(*idx);
            *len = f(*len);
        }
        Op::CheckCallee { callee, .. }
        | Op::CheckFnApplyIntact { callee, .. }
        | Op::CheckArrayMethod { callee, .. } => *callee = f(*callee),
        Op::CheckArraySpeciesOk { arr, .. } | Op::CheckArrayProtoMethod { arr, .. } => {
            *arr = f(*arr)
        }
        Op::CheckCollectionProtoMethod { recv, .. } => *recv = f(*recv),
        Op::ArrayNewDense { cap, .. } => *cap = f(*cap),
        Op::ArrayPushOne { arr, val, .. } => {
            *arr = f(*arr);
            *val = f(*val);
        }
        Op::CollectionCall {
            recv, arg0, arg1, ..
        } => {
            *recv = f(*recv);
            *arg0 = f(*arg0);
            if let Some(a1) = arg1 {
                *a1 = f(*a1);
            }
        }
        Op::GetIndexSlow { obj, key, .. } => {
            *obj = f(*obj);
            *key = f(*key);
        }
        Op::GetIndexKeyed {
            obj,
            key,
            for_in_slot,
            ..
        } => {
            *obj = f(*obj);
            *key = f(*key);
            if let Some((idx, s, p)) = for_in_slot {
                *idx = f(*idx);
                *s = f(*s);
                *p = f(*p);
            }
        }
        Op::HasProp { key, obj, .. } => {
            *key = f(*key);
            *obj = f(*obj);
        }
        Op::ObjectKeys { obj, .. } => *obj = f(*obj),
        Op::ForInSnapShape { obj, keys } | Op::ForInSnapPacked { obj, keys } => {
            *obj = f(*obj);
            *keys = f(*keys);
        }
        Op::ForInHasKey { obj, key, snap, .. } => {
            *obj = f(*obj);
            *key = f(*key);
            if let Some((s, p)) = snap {
                *s = f(*s);
                *p = f(*p);
            }
        }
        Op::LoadFnCtx { func } => *func = f(*func),
        Op::LoadCtxFrom { ctx_id, .. } => *ctx_id = f(*ctx_id),
        Op::StoreCtxFrom { ctx_id, val, .. } => {
            *ctx_id = f(*ctx_id);
            *val = f(*val);
        }
        Op::StoreCtx { val, .. } => *val = f(*val),
        Op::StoreCtxChecked { val, .. } => *val = f(*val),
        Op::SetGlobal { val, .. } => *val = f(*val),
        Op::UnboxI32(v)
        | Op::UnboxF64(v)
        | Op::UnboxBool(v)
        | Op::BoxI32(v)
        | Op::BoxF64(v)
        | Op::BoxBool(v)
        | Op::I32ToF64(v)
        | Op::F64ToI32(v)
        | Op::TruncF64ToI32 { val: v, .. }
        | Op::Truthy(v)
        | Op::NotBool(v)
        | Op::Copy(v) => *v = f(*v),
        Op::GenericToNumeric { src, .. } => *src = f(*src),
        Op::ArithI32 { lhs, rhs, .. }
        | Op::ArithI32Wrap { lhs, rhs, .. }
        | Op::ArithF64 { lhs, rhs, .. }
        | Op::BitI32 { lhs, rhs, .. }
        | Op::GenericArith { lhs, rhs, .. }
        | Op::GenericBit { lhs, rhs, .. } => {
            *lhs = f(*lhs);
            if let Some(r) = rhs {
                *r = f(*r);
            }
        }
        Op::CmpI32 { lhs, rhs, .. }
        | Op::CmpF64 { lhs, rhs, .. }
        | Op::CmpBoxed { lhs, rhs, .. } => {
            *lhs = f(*lhs);
            *rhs = f(*rhs);
        }
        Op::ArrayLen { arr } | Op::ArrayDataPtr { arr } => *arr = f(*arr),
        Op::TypedArrayLen { ta } | Op::TypedArrayDataPtr { ta } => *ta = f(*ta),
        Op::LoadElement { data, idx, .. } | Op::LoadDenseVecElem { data, idx, .. } => {
            *data = f(*data);
            *idx = f(*idx);
        }
        Op::StoreElement { data, idx, val, .. } => {
            *data = f(*data);
            *idx = f(*idx);
            *val = f(*val);
        }
        Op::LoadSeqElement {
            obj,
            data,
            tag,
            idx,
            ..
        } => {
            *obj = f(*obj);
            *data = f(*data);
            *tag = f(*tag);
            *idx = f(*idx);
        }
        Op::StoreSeqElement {
            obj,
            data,
            tag,
            idx,
            val,
            ..
        } => {
            *obj = f(*obj);
            *data = f(*data);
            *tag = f(*tag);
            *idx = f(*idx);
            *val = f(*val);
        }
        Op::StoreField { obj, val, .. }
        | Op::SetProp { obj, val, .. }
        | Op::SetPropPoly { obj, val, .. }
        | Op::SetPropMega { obj, val, .. }
        | Op::SetPropTransition { obj, val, .. }
        | Op::SetPrivate { obj, val, .. } => {
            *obj = f(*obj);
            *val = f(*val);
        }
        Op::Call {
            callee,
            this_val,
            args,
            ..
        } => {
            *callee = f(*callee);
            *this_val = f(*this_val);
            for a in args.iter_mut() {
                *a = f(*a);
            }
        }
        Op::DirectNativeCall {
            callee,
            this_val,
            args,
            ..
        } => {
            *callee = f(*callee);
            *this_val = f(*this_val);
            for a in args.iter_mut() {
                *a = f(*a);
            }
        }
        Op::GenericCall { callee, args, .. } => {
            *callee = f(*callee);
            for a in args {
                *a = f(*a);
            }
        }
    }
}

/// Single SSA instruction.
#[derive(Debug, Clone)]
pub struct Inst {
    /// Result SSA value ID.
    pub id: ValId,
    /// Operation performed.
    pub op: Op,
    /// Machine representation of the result value.
    pub repr: Repr,
    /// Proven semantic facts about the result value.
    pub facts: Facts,
    /// Originating bytecode PC.
    pub pc: u32,
}

/// SSA phi node at a basic block entry.
#[derive(Debug, Clone)]
pub struct Phi {
    /// Result SSA value ID.
    pub id: ValId,
    /// Bytecode register merged by this phi.
    pub reg: u16,
    /// Machine representation chosen for this phi.
    pub repr: Repr,
    /// Joined semantic facts across all incoming edges.
    pub facts: Facts,
    /// Incoming `(predecessor_block, value)` pairs.
    pub args: Vec<(BlockId, ValId)>,
}

/// Control-flow terminator of a basic [`Block`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Terminator {
    /// Unconditional jump to target block.
    Jump(BlockId),
    /// Conditional branch on a boolean (or truthy) SSA value.
    Branch {
        /// Condition value.
        cond: ValId,
        /// Target when truthy.
        then_bb: BlockId,
        /// Target when falsy.
        else_bb: BlockId,
    },
    /// Return a value from the function.
    Return(ValId),
    /// Unconditional cold deoptimization exit.
    Deopt {
        /// Index into [`OptGraph::frames`].
        frame: u32,
    },
    /// Unreachable block terminator (placeholder before wiring).
    Unreachable,
}

impl Terminator {
    /// Returns the outgoing successor blocks without allocating.
    #[inline]
    pub fn succs(self) -> [Option<BlockId>; 2] {
        match self {
            Self::Jump(t) => [Some(t), None],
            Self::Branch {
                then_bb, else_bb, ..
            } => [Some(then_bb), Some(else_bb)],
            Self::Return(_) | Self::Deopt { .. } | Self::Unreachable => [None, None],
        }
    }
}

/// Single basic block in an [`OptGraph`].
#[derive(Debug, Clone)]
pub struct Block {
    /// Block identifier (equals its index in [`OptGraph::blocks`]).
    pub id: BlockId,
    /// Starting bytecode PC for this block.
    pub start_pc: u32,
    /// Predecessor block IDs.
    pub preds: Vec<BlockId>,
    /// Block-entry SSA phi nodes.
    pub phis: Vec<Phi>,
    /// Sequential SSA instructions.
    pub insts: Vec<Inst>,
    /// Block terminator.
    pub term: Terminator,
    /// True if this block is the header of a natural loop.
    pub is_loop_header: bool,
    /// True when the block sits inside an inlined callback loop where mid-loop
    /// deoptimization to the pre-loop call PC would re-execute side effects.
    pub no_deopt_speculation: bool,
}

/// Loop-invariant guard metadata for a pure `for..in` loop whose body cannot mutate
/// objects, shapes, prototypes, or run user JS.
#[derive(Debug, Clone)]
pub struct PureForInLoop {
    /// Loop header block.
    pub header: BlockId,
    /// Preheader block dominating `header` where the guard is emitted once.
    pub preheader: BlockId,
    /// All blocks in the loop body (including `header`).
    pub body: Vec<BlockId>,
    /// Target object value.
    pub obj: ValId,
    /// Shape snapshot value (`Op::ForInSnapShape`).
    pub snap_shape: ValId,
    /// Packed proto+ver snapshot value (`Op::ForInSnapPacked`).
    pub snap_packed: ValId,
    /// Keys array value (`Op::ObjectKeys`).
    pub keys: ValId,
    /// `Op::LoadSeqElement` results inside `body` whose values are only consumed by
    /// `PureForInLoop` fast-pathed `ForInHasKey` / `GetIndexKeyed` ops in the same block
    /// (with no intervening flag-clearing op and not live in any deopt frame).
    pub dead_key_loads: Vec<ValId>,
}

/// Typed SSA control-flow graph for a single function (plus any inlined callees).
#[derive(Debug, Clone)]
pub struct OptGraph {
    /// Function prototype identifier.
    pub proto_id: u32,
    /// Number of named formal parameters.
    pub param_count: u16,
    /// Total bytecode register count.
    pub reg_count: u16,
    /// Basic blocks indexed by `BlockId::idx()`.
    pub blocks: Vec<Block>,
    /// Deoptimization frame states referenced by check ops.
    pub frames: Vec<FrameState>,
    /// Bytecode PCs that have previously deoptimized (avoid re-speculating into a loop).
    pub deopted_pcs: HashSet<u32>,
    /// Observed shape, element, and key feedback for `GetIndex` / `SetIndex` PCs.
    pub index_feedback: HashMap<u32, crate::jit::IndexFeedback>,
    /// Next unallocated [`ValId`].
    pub next_val: u32,
    /// Entry block ID.
    pub entry: BlockId,
    /// Optional OSR entry bytecode PC when compiling an on-stack-replacement entry.
    pub osr_entry: Option<u32>,
    /// Optional destination register indexed by bytecode PC (for unspecialized fallback lowering).
    pub pc_dst: Vec<Option<u16>>,
    /// Validity cells pinned by prototype-chain IC guards embedded as raw pointers in code.
    pub validity_cells: Vec<crate::vm::ValidityCellGuard>,
    /// Set by `escape` when a non-escaping loop-local object could not be eliminated solely
    /// because of a surviving `FrameState` reference (needs virtual-object deopt materialization).
    pub needs_virtual_deopt_materialization: bool,
    /// Pure `for..in` loops eligible for preheader-guarded fast enumeration.
    pub pure_for_in_loops: Vec<PureForInLoop>,
    /// `Op::GetPropPoly` instructions hoisted into a loop preheader (must deopt on miss).
    pub hoisted_get_prop_poly: HashSet<ValId>,
    /// `Op::GetGlobal` instructions hoisted into a loop preheader (must deopt on miss).
    pub hoisted_get_global: HashSet<ValId>,
    /// `Op::ObjectKeys` instructions hoisted out of an outer loop (must deopt on miss).
    pub hoisted_object_keys: HashSet<ValId>,
    /// Loops eligible for loop-carried numeric global promotion.
    pub promoted_global_loops: Vec<PromotedGlobalLoop>,
    /// Loop-invariant `Op::StoreField` instructions sunk out of pure loops and flushed once
    /// on loop exit / deopt / return.
    pub sunk_store_field_loops: Vec<SunkStoreFieldLoop>,
}

/// Metadata for a loop-invariant `Op::StoreField` sunk out of a pure loop and flushed once
/// on every loop exit, deopt, and return.
#[derive(Debug, Clone)]
pub struct SunkStoreFieldLoop {
    /// Unique preheader block dominating the loop.
    pub preheader: BlockId,
    /// Loop header block.
    pub header: BlockId,
    /// All blocks in the loop body.
    pub body: Vec<BlockId>,
    /// The `Op::StoreField` instruction ID being sunk.
    pub store_id: ValId,
    /// Loop-invariant receiver object SSA value (guarded by `CheckShapeWritable`).
    pub obj: ValId,
    /// Property slot index on `obj`.
    pub slot: u32,
    /// Representation of the stored value (`Repr::I32`/`U32`/`F64`/`Bool`/`Boxed`).
    pub repr: Repr,
}

/// A natural loop where one or more numeric global variables are promoted to unboxed
/// `f64` Cranelift variables for the duration of the loop, guarded once in the preheader
/// and written back on every exit/deopt/return.
#[derive(Debug, Clone)]
pub struct PromotedGlobalLoop {
    /// Unique preheader block dominating the loop.
    pub preheader: BlockId,
    /// Loop header block.
    pub header: BlockId,
    /// All blocks in the loop body.
    pub body: Vec<BlockId>,
    /// Preheader-safe deoptimization frame state index for the preheader guard.
    pub preheader_frame: u32,
    /// Constant-pool name indices of promoted globals (read and written in the loop).
    pub name_idxs: Vec<u16>,
}

impl OptGraph {
    /// Creates a new empty graph with no blocks yet.
    pub fn new(proto_id: u32, param_count: u16, reg_count: u16, deopted_pcs: HashSet<u32>) -> Self {
        Self {
            proto_id,
            param_count,
            reg_count,
            blocks: Vec::new(),
            frames: Vec::new(),
            deopted_pcs,
            index_feedback: HashMap::new(),
            next_val: 0,
            entry: BlockId(0),
            osr_entry: None,
            pc_dst: Vec::new(),
            validity_cells: Vec::new(),
            needs_virtual_deopt_materialization: false,
            pure_for_in_loops: Vec::new(),
            hoisted_get_prop_poly: HashSet::new(),
            hoisted_get_global: HashSet::new(),
            hoisted_object_keys: HashSet::new(),
            promoted_global_loops: Vec::new(),
            sunk_store_field_loops: Vec::new(),
        }
    }

    /// Allocates a fresh [`ValId`].
    #[inline]
    pub fn fresh_val(&mut self) -> ValId {
        let id = ValId(self.next_val);
        self.next_val += 1;
        id
    }

    /// Appends a new basic block starting at `start_pc` and returns its [`BlockId`].
    pub fn add_block(&mut self, start_pc: u32) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(Block {
            id,
            start_pc,
            preds: Vec::new(),
            phis: Vec::new(),
            insts: Vec::new(),
            term: Terminator::Unreachable,
            is_loop_header: false,
            no_deopt_speculation: false,
        });
        id
    }

    /// Records a [`FrameState`] and returns its index.
    pub fn add_frame(&mut self, frame: FrameState) -> u32 {
        let idx = self.frames.len() as u32;
        self.frames.push(frame);
        idx
    }

    /// Returns a reference to block `id`.
    #[inline]
    pub fn block(&self, id: BlockId) -> &Block {
        &self.blocks[id.idx()]
    }

    /// Returns a mutable reference to block `id`.
    #[inline]
    pub fn block_mut(&mut self, id: BlockId) -> &mut Block {
        &mut self.blocks[id.idx()]
    }

    /// Recomputes `preds` for every block from terminators.
    pub fn rebuild_preds(&mut self) {
        for b in &mut self.blocks {
            b.preds.clear();
        }
        let edges: Vec<(BlockId, BlockId)> = self
            .blocks
            .iter()
            .flat_map(|b| {
                let from = b.id;
                b.term
                    .succs()
                    .into_iter()
                    .flatten()
                    .map(move |to| (from, to))
            })
            .collect();
        for (from, to) in edges {
            if to.idx() < self.blocks.len() && !self.blocks[to.idx()].preds.contains(&from) {
                self.blocks[to.idx()].preds.push(from);
            }
        }
    }

    /// Collects a map from every defined [`ValId`] to its current [`Repr`].
    pub fn repr_map(&self) -> HashMap<ValId, Repr> {
        let mut map = HashMap::with_capacity(self.next_val as usize);
        for b in &self.blocks {
            for phi in &b.phis {
                map.insert(phi.id, phi.repr);
            }
            for inst in &b.insts {
                map.insert(inst.id, inst.repr);
            }
        }
        map
    }

    /// Collects a map from every defined [`ValId`] to its current [`Facts`].
    pub fn facts_map(&self) -> HashMap<ValId, Facts> {
        let mut map = HashMap::with_capacity(self.next_val as usize);
        for b in &self.blocks {
            for phi in &b.phis {
                map.insert(phi.id, phi.facts);
            }
            for inst in &b.insts {
                map.insert(inst.id, inst.facts);
            }
        }
        map
    }

    /// Applies a value substitution map across all instructions, phis, terminators, and frame states.
    pub fn apply_value_subst(&mut self, subst: &HashMap<ValId, ValId>) {
        if subst.is_empty() {
            return;
        }
        let resolve = |mut v: ValId| -> ValId {
            let mut steps = 0usize;
            while let Some(&next) = subst.get(&v) {
                if next == v || steps >= 64 {
                    break;
                }
                v = next;
                steps += 1;
            }
            v
        };
        for b in &mut self.blocks {
            for phi in &mut b.phis {
                for (_, val) in &mut phi.args {
                    *val = resolve(*val);
                }
            }
            for inst in &mut b.insts {
                rewrite_op_operands(&mut inst.op, resolve);
            }
            match &mut b.term {
                Terminator::Branch { cond, .. } => *cond = resolve(*cond),
                Terminator::Return(v) => *v = resolve(*v),
                Terminator::Jump(_) | Terminator::Deopt { .. } | Terminator::Unreachable => {}
            }
        }
        for frame in &mut self.frames {
            let mut cur = Some(frame);
            while let Some(f) = cur {
                for (_, v) in &mut f.live_regs {
                    *v = resolve(*v);
                }
                cur = f.caller.as_deref_mut();
            }
        }
    }

    /// Verifies structural and SSA dominance invariants on the graph.
    pub fn verify(&self) -> Result<(), String> {
        if self.blocks.is_empty() {
            return Ok(());
        }
        if self.entry.idx() >= self.blocks.len() {
            return Err(format!(
                "entry block {:?} out of range (len {})",
                self.entry,
                self.blocks.len()
            ));
        }

        let dom = DomTree::compute(self);
        let reachable: HashSet<BlockId> = dom.rpo.iter().copied().collect();

        // 1. Entry block must have no predecessors.
        if !self.block(self.entry).preds.is_empty() {
            return Err(format!(
                "entry block {:?} has predecessors: {:?}",
                self.entry,
                self.block(self.entry).preds
            ));
        }

        // Collect reachable predecessors from reachable terminators and ensure none target entry.
        let mut reach_preds: Vec<Vec<BlockId>> = vec![Vec::new(); self.blocks.len()];
        for &bb in &dom.rpo {
            for succ in self.block(bb).term.succs().into_iter().flatten() {
                if succ == self.entry {
                    return Err(format!(
                        "reachable block {:?} terminator targets entry block {:?}",
                        bb, self.entry
                    ));
                }
                if succ.idx() < self.blocks.len() && !reach_preds[succ.idx()].contains(&bb) {
                    reach_preds[succ.idx()].push(bb);
                }
            }
        }

        // 2. Build def_block map across reachable blocks: position 0 = phi, 1 + idx = inst.
        let mut def_block: HashMap<ValId, (BlockId, usize)> =
            HashMap::with_capacity(self.next_val as usize);
        for &bb in &dom.rpo {
            let block = self.block(bb);
            for phi in &block.phis {
                def_block.insert(phi.id, (bb, 0));
            }
            for (idx, inst) in block.insts.iter().enumerate() {
                def_block.insert(inst.id, (bb, 1 + idx));
            }
        }

        let check_val = |val: ValId,
                         use_bb: BlockId,
                         use_pos: usize,
                         allow_same_pos: bool,
                         ctx: &str|
         -> Result<(), String> {
            let Some(&(def_bb, def_pos)) = def_block.get(&val) else {
                return Err(format!(
                    "{ctx} in {use_bb:?} uses undefined/unreachable {val:?}"
                ));
            };
            if !dom.dominates(def_bb, use_bb) {
                return Err(format!(
                    "{ctx} in {use_bb:?} uses {val:?} defined in non-dominating {def_bb:?}"
                ));
            }
            if def_bb == use_bb {
                let ordered = if allow_same_pos {
                    def_pos <= use_pos
                } else {
                    def_pos < use_pos
                };
                if !ordered {
                    return Err(format!(
                        "{ctx} in {use_bb:?} at pos {use_pos} uses {val:?} defined at pos {def_pos}"
                    ));
                }
            }
            Ok(())
        };

        let check_frame = |frame_idx: u32,
                           use_bb: BlockId,
                           use_pos: usize,
                           ctx: &str|
         -> Result<(), String> {
            let Some(mut frame) = self.frames.get(frame_idx as usize) else {
                return Err(format!(
                    "{ctx} in {use_bb:?} references invalid frame {frame_idx}"
                ));
            };
            loop {
                for &(_, val) in &frame.live_regs {
                    check_val(val, use_bb, use_pos, true, ctx)?;
                }
                if let Some(caller) = frame.caller.as_deref() {
                    frame = caller;
                } else {
                    if frame.proto_id != self.proto_id {
                        return Err(format!(
                            "{ctx} in {use_bb:?} outermost frame {frame_idx} has proto {} != graph proto {}",
                            frame.proto_id, self.proto_id
                        ));
                    }
                    if frame.live_regs.len() != self.reg_count as usize {
                        return Err(format!(
                            "{ctx} in {use_bb:?} outermost frame {frame_idx} has {} live_regs != graph reg_count {}",
                            frame.live_regs.len(),
                            self.reg_count
                        ));
                    }
                    break;
                }
            }
            Ok(())
        };

        // 3. Check phi predecessor matching and phi operand dominance.
        for &bb in &dom.rpo {
            let block = self.block(bb);
            let rpreds = &reach_preds[bb.idx()];
            for phi in &block.phis {
                if rpreds.len() > 1 {
                    let mut counts: HashMap<BlockId, usize> = HashMap::with_capacity(rpreds.len());
                    for &(pred, _) in &phi.args {
                        if !reachable.contains(&pred) || !rpreds.contains(&pred) {
                            return Err(format!(
                                "phi {:?} in {bb:?} has unexpected predecessor arg from {pred:?}",
                                phi.id
                            ));
                        }
                        *counts.entry(pred).or_insert(0) += 1;
                    }
                    for &pred in rpreds {
                        match counts.get(&pred).copied().unwrap_or(0) {
                            0 => {
                                return Err(format!(
                                    "phi {:?} in {bb:?} missing reachable predecessor {pred:?}",
                                    phi.id
                                ));
                            }
                            1 => {}
                            n => {
                                return Err(format!(
                                    "phi {:?} in {bb:?} has {n} args for predecessor {pred:?}",
                                    phi.id
                                ));
                            }
                        }
                    }
                } else {
                    for &pred in rpreds {
                        if !phi.args.iter().any(|&(p, _)| p == pred) {
                            return Err(format!(
                                "phi {:?} in {bb:?} missing reachable predecessor {pred:?}",
                                phi.id
                            ));
                        }
                    }
                }

                for &(pred, val) in &phi.args {
                    if reachable.contains(&pred) {
                        let Some(&(def_bb, _)) = def_block.get(&val) else {
                            return Err(format!(
                                "phi {:?} in {bb:?} arg from {pred:?} uses undefined/unreachable {val:?}",
                                phi.id
                            ));
                        };
                        if !dom.dominates(def_bb, pred) {
                            return Err(format!(
                                "phi {:?} in {bb:?} arg from {pred:?} uses {val:?} defined in non-dominating {def_bb:?}",
                                phi.id
                            ));
                        }
                    }
                }
            }
        }

        // 4. Check instruction operands, FrameStates, and terminator uses.
        for &bb in &dom.rpo {
            let block = self.block(bb);
            for (idx, inst) in block.insts.iter().enumerate() {
                let inst_pos = 1 + idx;
                let mut err: Option<String> = None;
                visit_op_operands(&inst.op, |val| {
                    if err.is_none()
                        && let Err(e) = check_val(val, bb, inst_pos, false, "inst operand")
                    {
                        err = Some(e);
                    }
                });
                if let Some(e) = err {
                    return Err(e);
                }
                if let Some(frame_idx) = op_frame(&inst.op) {
                    check_frame(frame_idx, bb, inst_pos, "FrameState")?;
                }
            }
            match block.term {
                Terminator::Branch { cond, .. } => {
                    check_val(cond, bb, usize::MAX, true, "branch cond")?;
                }
                Terminator::Return(val) => {
                    check_val(val, bb, usize::MAX, true, "return value")?;
                }
                Terminator::Deopt { frame } => {
                    check_frame(frame, bb, usize::MAX, "deopt FrameState")?;
                }
                Terminator::Jump(_) | Terminator::Unreachable => {}
            }
        }

        Ok(())
    }
}

/// Exhaustively returns the `frame: u32` index carried by `op`, if any.
#[inline]
pub(super) fn op_frame(op: &Op) -> Option<u32> {
    match op {
        Op::BytecodeOp { frame, .. }
        | Op::ColdThrow { frame, .. }
        | Op::CheckInt { frame, .. }
        | Op::CheckNumber { frame, .. }
        | Op::CheckBool { frame, .. }
        | Op::CheckShape { frame, .. }
        | Op::CheckShapeWritable { frame, .. }
        | Op::CheckSeq { frame, .. }
        | Op::CheckDenseArray { frame, .. }
        | Op::CheckTypedArray { frame, .. }
        | Op::CheckBounds { frame, .. }
        | Op::CheckCallee { frame, .. }
        | Op::CheckValidityCell { frame, .. }
        | Op::CheckNotHole { frame, .. }
        | Op::CheckIterationIntact { frame, .. }
        | Op::CheckFnApplyIntact { frame, .. }
        | Op::CheckArrayMethod { frame, .. }
        | Op::CheckArrayProtoMethod { frame, .. }
        | Op::CheckCollectionProtoMethod { frame, .. }
        | Op::CheckArraySpeciesOk { frame, .. }
        | Op::TruncF64ToI32 { frame, .. }
        | Op::ArithI32 { frame, .. }
        | Op::CmpBoxed { frame, .. }
        | Op::GenericArith { frame, .. }
        | Op::GenericBit { frame, .. }
        | Op::GenericToNumeric { frame, .. }
        | Op::LoadSeqLen { frame, .. }
        | Op::LoadSeqDataPtr { frame, .. }
        | Op::CheckDenseVecArray { frame, .. }
        | Op::LoadDenseVecLen { frame, .. }
        | Op::LoadDenseVecDataPtr { frame, .. }
        | Op::LoadDenseVecElem { frame, .. }
        | Op::LoadSeqElement { frame, .. }
        | Op::StoreSeqElement { frame, .. }
        | Op::GetGlobal { frame, .. }
        | Op::GetGlobalDirect { frame, .. }
        | Op::SetGlobal { frame, .. }
        | Op::LoadCtx { frame, .. }
        | Op::LoadCtxFrom { frame, .. }
        | Op::GetProp { frame, .. }
        | Op::GetPropPoly { frame, .. }
        | Op::GetSuperProp { frame, .. }
        | Op::GetPropMega { frame, .. }
        | Op::GetArrayProtoProp { frame, .. }
        | Op::GetPropProxy { frame, .. }
        | Op::ConcatN { frame, .. }
        | Op::GetIndexSlow { frame, .. }
        | Op::GetIndexKeyed { frame, .. }
        | Op::HasProp { frame, .. }
        | Op::ObjectKeys { frame, .. }
        | Op::ForInHasKey { frame, .. }
        | Op::SetProp { frame, .. }
        | Op::SetPropPoly { frame, .. }
        | Op::SetPropMega { frame, .. }
        | Op::SetPropTransition { frame, .. }
        | Op::GetPrivate { frame, .. }
        | Op::SetPrivate { frame, .. }
        | Op::NewObject { frame, .. }
        | Op::NewObjectWithShape { frame, .. }
        | Op::NewArray { frame, .. }
        | Op::ArrayNewDense { frame, .. }
        | Op::ArrayPushOne { frame, .. }
        | Op::CollectionCall { frame, .. }
        | Op::StoreCtx { frame, .. }
        | Op::StoreCtxChecked { frame, .. }
        | Op::StoreCtxFrom { frame, .. }
        | Op::Call { frame, .. }
        | Op::DirectNativeCall { frame, .. }
        | Op::GenericCall { frame, .. } => Some(*frame),
        Op::ConstI32(_)
        | Op::ConstF64(_)
        | Op::ConstBool(_)
        | Op::ConstUndef
        | Op::ConstNull
        | Op::ConstBoxed(_)
        | Op::Param(_)
        | Op::LoadReg { .. }
        | Op::LoadConstStr { .. }
        | Op::This
        | Op::UnboxI32(_)
        | Op::UnboxF64(_)
        | Op::UnboxBool(_)
        | Op::BoxI32(_)
        | Op::BoxF64(_)
        | Op::BoxBool(_)
        | Op::I32ToF64(_)
        | Op::F64ToI32(_)
        | Op::ArithI32Wrap { .. }
        | Op::ArithF64 { .. }
        | Op::BitI32 { .. }
        | Op::CmpI32 { .. }
        | Op::CmpF64 { .. }
        | Op::Truthy(_)
        | Op::NotBool(_)
        | Op::ArrayLen { .. }
        | Op::ArrayDataPtr { .. }
        | Op::TypedArrayLen { .. }
        | Op::TypedArrayDataPtr { .. }
        | Op::LoadSeqTag { .. }
        | Op::LoadElement { .. }
        | Op::StoreElement { .. }
        | Op::LoadFnCtx { .. }
        | Op::LoadField { .. }
        | Op::ForInSnapShape { .. }
        | Op::ForInSnapPacked { .. }
        | Op::StoreField { .. }
        | Op::AllocObject { .. }
        | Op::PushTry { .. }
        | Op::PopTry
        | Op::Typeof { .. }
        | Op::AllocClosure { .. }
        | Op::Copy(_)
        | Op::Nop => None,
    }
}

/// Dominator tree computed via the Cooper–Harvey–Kennedy iterative algorithm.
#[derive(Debug, Clone)]
pub struct DomTree {
    /// Blocks in reverse postorder starting from the entry block.
    pub rpo: Vec<BlockId>,
    /// Immediate dominator indexed by `BlockId::idx()`.
    pub idom: Vec<Option<BlockId>>,
    /// Dominator tree children indexed by `BlockId::idx()`.
    pub children: Vec<Vec<BlockId>>,
}

impl DomTree {
    /// Computes the dominator tree for `graph`.
    pub fn compute(graph: &OptGraph) -> Self {
        let n = graph.blocks.len();
        if n == 0 {
            return Self {
                rpo: Vec::new(),
                idom: Vec::new(),
                children: Vec::new(),
            };
        }

        // Compute postorder DFS from entry.
        let mut visited = vec![false; n];
        let mut postorder = Vec::with_capacity(n);
        let mut stack: Vec<(BlockId, u8)> = vec![(graph.entry, 0)];
        visited[graph.entry.idx()] = true;

        while let Some((b, stage)) = stack.pop() {
            if stage == 1 {
                postorder.push(b);
                continue;
            }
            stack.push((b, 1));
            for succ in graph.blocks[b.idx()].term.succs().into_iter().flatten() {
                if succ.idx() < n && !visited[succ.idx()] {
                    visited[succ.idx()] = true;
                    stack.push((succ, 0));
                }
            }
        }

        postorder.reverse();
        let rpo = postorder;
        let mut rpo_num = vec![usize::MAX; n];
        for (idx, &b) in rpo.iter().enumerate() {
            rpo_num[b.idx()] = idx;
        }

        let mut idom: Vec<Option<BlockId>> = vec![None; n];
        idom[graph.entry.idx()] = Some(graph.entry);

        let intersect = |mut b1: BlockId, mut b2: BlockId, idom: &[Option<BlockId>]| -> BlockId {
            while b1 != b2 {
                while rpo_num[b1.idx()] > rpo_num[b2.idx()] {
                    if let Some(d) = idom[b1.idx()] {
                        b1 = d;
                    } else {
                        break;
                    }
                }
                while rpo_num[b2.idx()] > rpo_num[b1.idx()] {
                    if let Some(d) = idom[b2.idx()] {
                        b2 = d;
                    } else {
                        break;
                    }
                }
                if rpo_num[b1.idx()] == rpo_num[b2.idx()] && b1 != b2 {
                    break;
                }
            }
            b1
        };

        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new_idom: Option<BlockId> = None;
                for &p in &graph.blocks[b.idx()].preds {
                    if idom[p.idx()].is_some() {
                        new_idom = Some(match new_idom {
                            None => p,
                            Some(cur) => intersect(p, cur, &idom),
                        });
                    }
                }
                if let Some(d) = new_idom
                    && idom[b.idx()] != Some(d)
                {
                    idom[b.idx()] = Some(d);
                    changed = true;
                }
            }
        }

        let mut children: Vec<Vec<BlockId>> = vec![Vec::new(); n];
        for &b in &rpo {
            if b == graph.entry {
                continue;
            }
            if let Some(parent) = idom[b.idx()]
                && parent != b
            {
                children[parent.idx()].push(b);
            }
        }

        Self {
            rpo,
            idom,
            children,
        }
    }

    /// Returns `true` if block `a` dominates block `b`.
    pub fn dominates(&self, a: BlockId, mut b: BlockId) -> bool {
        if a.idx() >= self.idom.len() || b.idx() >= self.idom.len() {
            return false;
        }
        loop {
            if b == a {
                return true;
            }
            match self.idom[b.idx()] {
                Some(parent) if parent != b => b = parent,
                _ => return false,
            }
        }
    }

    /// Returns reachable blocks in dominator-tree preorder.
    pub fn preorder(&self) -> Vec<BlockId> {
        let Some(&entry) = self.rpo.first() else {
            return Vec::new();
        };
        let mut order = Vec::with_capacity(self.rpo.len());
        let mut stack = vec![entry];
        while let Some(b) = stack.pop() {
            order.push(b);
            for &child in self.children[b.idx()].iter().rev() {
                stack.push(child);
            }
        }
        order
    }
}

/// Natural loop detected via back-edges in the dominator tree.
#[derive(Debug, Clone)]
pub struct NaturalLoop {
    /// Loop header block (dominates all blocks in `body`).
    pub header: BlockId,
    /// Back-edge predecessor blocks jumping to `header`.
    pub latches: Vec<BlockId>,
    /// All blocks belonging to this loop (including `header`).
    pub body: Vec<BlockId>,
    /// Fast membership set for `body`.
    pub body_set: HashSet<BlockId>,
    /// Preheader block, if a single outside predecessor dominates the header.
    pub preheader: Option<BlockId>,
}

/// All natural loops in an [`OptGraph`], sorted innermost-first.
#[derive(Debug, Clone, Default)]
pub struct LoopInfo {
    /// Natural loops ordered from smallest (innermost) to largest (outermost).
    pub loops: Vec<NaturalLoop>,
}

impl LoopInfo {
    /// Finds all natural loops in `graph` using `dom`.
    pub fn find_loops(graph: &OptGraph, dom: &DomTree) -> Self {
        let mut header_latches: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
        for b in &graph.blocks {
            for succ in b.term.succs().into_iter().flatten() {
                if dom.dominates(succ, b.id) {
                    header_latches.entry(succ).or_default().push(b.id);
                }
            }
        }

        let mut loops = Vec::with_capacity(header_latches.len());
        for (header, latches) in header_latches {
            let mut body_set = HashSet::new();
            body_set.insert(header);
            let mut work = Vec::new();
            for &latch in &latches {
                if body_set.insert(latch) {
                    work.push(latch);
                }
            }
            while let Some(cur) = work.pop() {
                for &pred in &graph.blocks[cur.idx()].preds {
                    if body_set.insert(pred) {
                        work.push(pred);
                    }
                }
            }
            let mut body: Vec<BlockId> = body_set.iter().copied().collect();
            body.sort();

            // A single outside predecessor is immediately usable as a preheader.
            let outside_preds: Vec<BlockId> = graph.blocks[header.idx()]
                .preds
                .iter()
                .copied()
                .filter(|p| !body_set.contains(p))
                .collect();
            let preheader = if outside_preds.len() == 1 {
                let ph = outside_preds[0];
                if dom.dominates(ph, header)
                    && graph.blocks[ph.idx()].term == Terminator::Jump(header)
                {
                    Some(ph)
                } else {
                    None
                }
            } else {
                None
            };

            loops.push(NaturalLoop {
                header,
                latches,
                body,
                body_set,
                preheader,
            });
        }

        // Innermost loops first.
        loops.sort_by_key(|l| (l.body.len(), l.header));
        Self { loops }
    }
}

/// Attaches `for_in_slot` metadata to `Op::GetIndexKeyed` after trivial Phis have been
/// simplified by GVN/BCE, so `for (var k in o) ... o[k]` reads inline slots directly
/// while `o` keeps its loop-entry shape.
fn attach_for_in_slots(graph: &mut OptGraph) {
    let mut snap_shape_by_keys: crate::fxhash::FxHashMap<ValId, ValId> =
        crate::fxhash::FxHashMap::default();
    let mut snap_packed_by_keys: crate::fxhash::FxHashMap<ValId, ValId> =
        crate::fxhash::FxHashMap::default();
    let mut raw_obj_keys_src: crate::fxhash::FxHashMap<ValId, ValId> =
        crate::fxhash::FxHashMap::default();
    let mut dense_data_obj: crate::fxhash::FxHashMap<ValId, ValId> =
        crate::fxhash::FxHashMap::default();
    let mut key_src: crate::fxhash::FxHashMap<ValId, (ValId, ValId)> =
        crate::fxhash::FxHashMap::default();

    for bb in &graph.blocks {
        for inst in &bb.insts {
            match inst.op {
                Op::ObjectKeys { obj, .. } => {
                    raw_obj_keys_src.insert(inst.id, obj);
                }
                Op::ForInSnapShape { keys, .. } => {
                    snap_shape_by_keys.insert(keys, inst.id);
                }
                Op::ForInSnapPacked { keys, .. } => {
                    snap_packed_by_keys.insert(keys, inst.id);
                }
                Op::LoadDenseVecDataPtr { obj, .. } => {
                    dense_data_obj.insert(inst.id, obj);
                }
                _ => {}
            }
        }
    }
    if snap_shape_by_keys.is_empty() || snap_packed_by_keys.is_empty() {
        return;
    }
    // Only record ObjectKeys that have BOTH a ForInSnapShape and a ForInSnapPacked,
    // so user Object.keys(o) (or an ObjectKeys without snap) can never match.
    let mut obj_keys_src: crate::fxhash::FxHashMap<ValId, ValId> =
        crate::fxhash::FxHashMap::default();
    for (keys_id, obj) in raw_obj_keys_src {
        if snap_shape_by_keys.contains_key(&keys_id) && snap_packed_by_keys.contains_key(&keys_id) {
            obj_keys_src.insert(keys_id, obj);
        }
    }
    if obj_keys_src.is_empty() {
        return;
    }
    for bb in &graph.blocks {
        for inst in &bb.insts {
            match inst.op {
                Op::LoadSeqElement { obj, idx, .. }
                | Op::GetIndexKeyed { obj, key: idx, .. }
                | Op::GetIndexSlow { obj, key: idx, .. } => {
                    if obj_keys_src.contains_key(&obj) {
                        key_src.insert(inst.id, (obj, idx));
                    }
                }
                Op::LoadDenseVecElem { data, idx, .. } => {
                    if let Some(&obj) = dense_data_obj.get(&data)
                        && obj_keys_src.contains_key(&obj)
                    {
                        key_src.insert(inst.id, (obj, idx));
                    }
                }
                _ => {}
            }
        }
    }
    if key_src.is_empty() {
        return;
    }

    let dom = DomTree::compute(graph);
    let mut def_loc: Vec<Option<(BlockId, usize)>> = vec![None; graph.next_val as usize];
    for &bb_id in &dom.rpo {
        let bb = &graph.blocks[bb_id.idx()];
        for phi in &bb.phis {
            if let Some(slot) = def_loc.get_mut(phi.id.0 as usize) {
                *slot = Some((bb_id, 0));
            }
        }
        for (i, inst) in bb.insts.iter().enumerate() {
            if let Some(slot) = def_loc.get_mut(inst.id.0 as usize) {
                *slot = Some((bb_id, 1 + i));
            }
        }
    }
    let strictly_dominates = |val: ValId, use_bb: BlockId, use_pos: usize| -> bool {
        match def_loc.get(val.0 as usize).copied().flatten() {
            Some((dbb, dpos)) => {
                (dbb == use_bb && dpos < use_pos) || (dbb != use_bb && dom.dominates(dbb, use_bb))
            }
            None => false,
        }
    };

    for &use_bb in &dom.rpo {
        let bb = &mut graph.blocks[use_bb.idx()];
        for (inst_idx, inst) in bb.insts.iter_mut().enumerate() {
            let use_pos = 1 + inst_idx;
            if let Op::GetIndexKeyed {
                obj,
                key,
                ref mut for_in_slot,
                ..
            } = inst.op
                && for_in_slot.is_none()
                && let Some(&(keys_v, idx_v)) = key_src.get(&key)
                && obj_keys_src.get(&keys_v).copied() == Some(obj)
                && let Some(&s) = snap_shape_by_keys.get(&keys_v)
                && let Some(&p) = snap_packed_by_keys.get(&keys_v)
                && strictly_dominates(idx_v, use_bb, use_pos)
                && strictly_dominates(s, use_bb, use_pos)
                && strictly_dominates(p, use_bb, use_pos)
            {
                *for_in_slot = Some((idx_v, s, p));
            }
        }
    }

    // Identify pure `for..in` loops where a single loop-invariant `(obj, snap_shape, snap_packed)`
    // can be checked once in the preheader and reused across the loop body.
    let mut keys_by_snap: crate::fxhash::FxHashMap<(ValId, ValId), ValId> =
        crate::fxhash::FxHashMap::default();
    for (&keys_id, &s) in &snap_shape_by_keys {
        if let Some(&p) = snap_packed_by_keys.get(&keys_id)
            && obj_keys_src.contains_key(&keys_id)
        {
            keys_by_snap.insert((s, p), keys_id);
        }
    }
    let loops = LoopInfo::find_loops(graph, &dom);
    let mut pure_for_in_loops = Vec::new();
    for lp in &loops.loops {
        let Some(preheader) = lp.preheader else {
            continue;
        };
        let mut target: Option<(ValId, ValId, ValId, ValId)> = None;
        let mut saw_for_in_op = false;
        let mut ok = true;
        for &bb_id in &lp.body {
            for inst in &graph.blocks[bb_id.idx()].insts {
                match inst.op {
                    Op::ForInHasKey {
                        obj,
                        snap: Some((s, p)),
                        ..
                    } => {
                        let Some(&keys_v) = keys_by_snap.get(&(s, p)) else {
                            ok = false;
                            break;
                        };
                        if let Some(prev) = target {
                            if prev != (obj, s, p, keys_v) {
                                ok = false;
                                break;
                            }
                        } else {
                            target = Some((obj, s, p, keys_v));
                        }
                        saw_for_in_op = true;
                    }
                    Op::GetIndexKeyed {
                        obj,
                        for_in_slot: Some((_, s, p)),
                        ..
                    } => {
                        let Some(&keys_v) = keys_by_snap.get(&(s, p)) else {
                            ok = false;
                            break;
                        };
                        if let Some(prev) = target {
                            if prev != (obj, s, p, keys_v) {
                                ok = false;
                                break;
                            }
                        } else {
                            target = Some((obj, s, p, keys_v));
                        }
                        saw_for_in_op = true;
                    }
                    Op::ForInHasKey { snap: None, .. }
                    | Op::GetIndexKeyed {
                        for_in_slot: None, ..
                    } => {
                        ok = false;
                        break;
                    }
                    ref op => {
                        let eff = op_effects(op);
                        if eff != Effects::NONE
                            && !matches!(
                                op,
                                Op::StoreCtx { .. }
                                    | Op::StoreCtxFrom { checked: false, .. }
                                    | Op::GetGlobal { .. }
                                    | Op::SetGlobal { .. }
                                    | Op::GenericArith {
                                        op: ArithOp::Add,
                                        ..
                                    }
                            )
                        {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if !ok {
                break;
            }
        }
        if !ok || !saw_for_in_op {
            continue;
        }
        let Some((obj, snap_shape, snap_packed, keys)) = target else {
            continue;
        };
        let dom_preheader = |v: ValId| -> bool {
            match def_loc.get(v.0 as usize).copied().flatten() {
                Some((dbb, _)) => !lp.body_set.contains(&dbb) && dom.dominates(dbb, preheader),
                None => false,
            }
        };
        if dom_preheader(obj)
            && dom_preheader(snap_shape)
            && dom_preheader(snap_packed)
            && dom_preheader(keys)
        {
            let mut dead_key_loads = Vec::new();
            let mut frame_live_vals: crate::fxhash::FxHashSet<ValId> =
                crate::fxhash::FxHashSet::default();
            let mut collected_frames = false;
            let mut phi_term_vals: crate::fxhash::FxHashSet<ValId> =
                crate::fxhash::FxHashSet::default();
            for &bb_id in &lp.body {
                let bb = &graph.blocks[bb_id.idx()];
                for (load_pos, load_inst) in bb.insts.iter().enumerate() {
                    let Op::LoadSeqElement { obj: load_obj, .. } = load_inst.op else {
                        continue;
                    };
                    if load_obj != keys {
                        continue;
                    }
                    let load_id = load_inst.id;
                    if !collected_frames {
                        for fs in &graph.frames {
                            let mut cur = Some(fs);
                            while let Some(f) = cur {
                                for &(_, v) in &f.live_regs {
                                    frame_live_vals.insert(v);
                                }
                                cur = f.caller.as_deref();
                            }
                        }
                        for b in &graph.blocks {
                            for phi in &b.phis {
                                for &(_, v) in &phi.args {
                                    phi_term_vals.insert(v);
                                }
                            }
                            match b.term {
                                Terminator::Branch { cond, .. } => {
                                    phi_term_vals.insert(cond);
                                }
                                Terminator::Return(v) => {
                                    phi_term_vals.insert(v);
                                }
                                Terminator::Jump(_)
                                | Terminator::Deopt { .. }
                                | Terminator::Unreachable => {}
                            }
                        }
                        collected_frames = true;
                    }
                    if frame_live_vals.contains(&load_id) || phi_term_vals.contains(&load_id) {
                        continue;
                    }
                    let mut load_ok = true;
                    let mut last_use_pos: Option<usize> = None;
                    for (use_bb_idx, use_bb) in graph.blocks.iter().enumerate() {
                        for (use_pos, use_inst) in use_bb.insts.iter().enumerate() {
                            let mut uses_load = false;
                            visit_op_operands(&use_inst.op, |v| {
                                if v == load_id {
                                    uses_load = true;
                                }
                            });
                            if !uses_load {
                                continue;
                            }
                            let is_matching_consumer = match use_inst.op {
                                Op::ForInHasKey {
                                    obj: o,
                                    key: k,
                                    snap: Some((s, p)),
                                    ..
                                } => {
                                    o == obj && k == load_id && s == snap_shape && p == snap_packed
                                }
                                Op::GetIndexKeyed {
                                    obj: o,
                                    key: k,
                                    for_in_slot: Some((_, s, p)),
                                    ..
                                } => {
                                    o == obj && k == load_id && s == snap_shape && p == snap_packed
                                }
                                _ => false,
                            };
                            if !is_matching_consumer
                                || use_bb_idx != bb_id.idx()
                                || use_pos <= load_pos
                            {
                                load_ok = false;
                                break;
                            }
                            last_use_pos =
                                Some(last_use_pos.map_or(use_pos, |prev| prev.max(use_pos)));
                        }
                        if !load_ok {
                            break;
                        }
                    }
                    if load_ok
                        && let Some(end_pos) = last_use_pos
                        && !bb.insts[load_pos + 1..end_pos].iter().any(|mid| {
                            matches!(
                                mid.op,
                                Op::GenericArith {
                                    op: ArithOp::Add,
                                    ..
                                }
                            )
                        })
                    {
                        dead_key_loads.push(load_id);
                    }
                }
            }
            pure_for_in_loops.push(PureForInLoop {
                header: lp.header,
                preheader,
                body: lp.body.clone(),
                obj,
                snap_shape,
                snap_packed,
                keys,
                dead_key_loads,
            });
        }
    }
    graph.pure_for_in_loops = pure_for_in_loops;

    // Hoist `Op::ObjectKeys` out of outer loops when `obj` is loop-invariant and the loop
    // contains no shape-mutating, deleting, or JS-calling ops.
    hoist_outer_object_keys(graph, &dom, &loops);
}

fn hoist_outer_object_keys(graph: &mut OptGraph, dom: &DomTree, loops: &LoopInfo) {
    for lp in &loops.loops {
        let Some(preheader) = lp.preheader else {
            continue;
        };
        let mut loop_defs: HashSet<ValId> = HashSet::new();
        let mut candidate: Option<(BlockId, usize, ValId, ValId, u32)> = None;
        for &bb_id in &lp.body {
            let bb = &graph.blocks[bb_id.idx()];
            for phi in &bb.phis {
                loop_defs.insert(phi.id);
            }
            for (ii, inst) in bb.insts.iter().enumerate() {
                loop_defs.insert(inst.id);
                if let Op::ObjectKeys { obj, frame } = inst.op {
                    candidate = Some((bb_id, ii, inst.id, obj, frame));
                }
            }
        }
        let Some((ok_bb, ok_ii, ok_id, ok_obj, ok_frame)) = candidate else {
            continue;
        };
        if loop_defs.contains(&ok_obj) {
            continue;
        }
        // Only hoist if no instruction in the loop can mutate shapes, prototypes, or run user JS.
        let mut safe = true;
        for &bb_id in &lp.body {
            for inst in &graph.blocks[bb_id.idx()].insts {
                let op = &inst.op;
                let ok_op = op_effects(op) == Effects::NONE
                    || matches!(
                        op,
                        Op::GetGlobal { .. }
                            | Op::SetGlobal { .. }
                            | Op::StoreCtx { .. }
                            | Op::StoreCtxFrom { checked: false, .. }
                            | Op::GenericArith {
                                op: ArithOp::Add,
                                ..
                            }
                    )
                    || match *op {
                        Op::ObjectKeys { obj, .. } => obj == ok_obj && inst.id == ok_id,
                        Op::ForInSnapShape { obj, keys } | Op::ForInSnapPacked { obj, keys } => {
                            obj == ok_obj && keys == ok_id
                        }
                        Op::ForInHasKey {
                            obj, snap: Some(_), ..
                        }
                        | Op::GetIndexKeyed {
                            obj,
                            for_in_slot: Some(_),
                            ..
                        } => obj == ok_obj,
                        _ => false,
                    };
                if !ok_op {
                    safe = false;
                    break;
                }
            }
            if !safe {
                break;
            }
        }
        if !safe {
            continue;
        }
        let mut header_phi_pre: HashMap<ValId, ValId> = HashMap::new();
        for phi in &graph.blocks[lp.header.idx()].phis {
            if let Some(&(_, v)) = phi.args.iter().find(|&&(p, _)| p == preheader) {
                header_phi_pre.insert(phi.id, v);
            }
        }
        let mut def_block: HashMap<ValId, BlockId> = HashMap::new();
        for b in &graph.blocks {
            for phi in &b.phis {
                def_block.insert(phi.id, b.id);
            }
            for inst in &b.insts {
                def_block.insert(inst.id, b.id);
            }
        }
        let header_frame = graph.blocks[lp.header.idx()]
            .insts
            .iter()
            .find_map(|i| match i.op {
                Op::CheckInt { frame, .. }
                | Op::CheckNumber { frame, .. }
                | Op::CheckBool { frame, .. }
                | Op::GetGlobal { frame, .. }
                | Op::LoadCtx { frame, .. }
                | Op::ForInHasKey { frame, .. }
                | Op::GetIndexKeyed { frame, .. }
                | Op::ObjectKeys { frame, .. } => Some(frame),
                _ => None,
            })
            .unwrap_or(ok_frame);
        let header_start_pc = graph.blocks[lp.header.idx()].start_pc;
        let Some(new_frame) = licm::remap_frame_for_preheader(
            graph,
            header_frame,
            &loop_defs,
            &header_phi_pre,
            &def_block,
            dom,
            preheader,
            Some(header_start_pc),
            false,
        ) else {
            continue;
        };
        let mut moved = graph.blocks[ok_bb.idx()].insts[ok_ii].clone();
        if let Op::ObjectKeys { ref mut frame, .. } = moved.op {
            *frame = new_frame;
        }
        graph.blocks[ok_bb.idx()].insts[ok_ii].op = Op::Nop;
        graph.blocks[ok_bb.idx()]
            .insts
            .retain(|inst| !matches!(inst.op, Op::Nop));
        graph.blocks[preheader.idx()].insts.push(moved);
        graph.hoisted_object_keys.insert(ok_id);
    }
}

/// Sentinel `builtin_id` used by [`Op::CheckCollectionProtoMethod`] and
/// [`Op::CollectionCall`] for `WeakMap.prototype.get(key)`.
pub(super) const WEAKMAP_GET_BUILTIN_ID: u8 = u8::MAX;

/// Identifies natural loops (outermost-first) where numeric globals are read and written
/// (or written only with known numeric values) with no JS calls or opaque bytecode ops,
/// eligible for loop-carried `f64` promotion.
fn find_promoted_global_loops(graph: &mut OptGraph) {
    const MAX_PROMOTED_PER_LOOP: usize = 4;

    let dom = DomTree::compute(graph);
    let loops = LoopInfo::find_loops(graph, &dom);
    if loops.loops.is_empty() {
        return;
    }

    let mut def_block: HashMap<ValId, BlockId> = HashMap::new();
    let mut val_repr: HashMap<ValId, Repr> = HashMap::new();
    for b in &graph.blocks {
        for phi in &b.phis {
            def_block.insert(phi.id, b.id);
            val_repr.insert(phi.id, phi.repr);
        }
        for inst in &b.insts {
            def_block.insert(inst.id, b.id);
            val_repr.insert(inst.id, inst.repr);
        }
    }

    let mut covered_globals: HashMap<BlockId, HashSet<u16>> = HashMap::new();
    let mut result = Vec::new();

    // Outermost-first so nested loops (e.g. `for (i) for (q in o) sink += o[q]`)
    // hoist and flush `sink` once around the outer loop.
    for lp in loops.loops.iter().rev() {
        let Some(preheader) = lp.preheader else {
            continue;
        };
        if !matches!(
            graph.blocks[preheader.idx()].term,
            Terminator::Jump(t) if t == lp.header
        ) {
            continue;
        }
        if graph
            .deopted_pcs
            .contains(&graph.blocks[lp.header.idx()].start_pc)
        {
            continue;
        }

        let mut get_globals: HashSet<u16> = HashSet::new();
        let mut set_globals: HashSet<u16> = HashSet::new();
        let mut set_non_numeric: HashSet<u16> = HashSet::new();
        let mut ok = true;
        let mut candidate_frame: Option<u32> = None;
        let mut header_frame: Option<u32> = None;

        for &bb_id in &lp.body {
            let block = &graph.blocks[bb_id.idx()];
            for inst in &block.insts {
                if matches!(
                    inst.op,
                    Op::BytecodeOp { .. }
                        | Op::GetGlobalDirect { .. }
                        | Op::Call { .. }
                        | Op::DirectNativeCall { .. }
                        | Op::GenericCall { .. }
                ) {
                    ok = false;
                    break;
                }
                // `GetGlobal`, `SetGlobal`, `GenericArith`, `GetIndex`, `GetProp`,
                // `GetPropPoly`, and `ObjectKeys` are conservatively marked `CALLS_JS`
                // in `op_effects`; `lower.rs` flushes and reloads promoted globals around
                // their slow paths so fast paths stay completely in registers.
                if op_effects(&inst.op).intersects(Effects::CALLS_JS)
                    && !matches!(
                        inst.op,
                        Op::GetGlobal { .. }
                            | Op::SetGlobal { .. }
                            | Op::GenericArith { .. }
                            | Op::GetIndexKeyed { .. }
                            | Op::GetIndexSlow { .. }
                            | Op::ObjectKeys { .. }
                            | Op::GetProp { .. }
                            | Op::GetPropPoly { .. }
                            | Op::LoadField { .. }
                    )
                {
                    ok = false;
                    break;
                }
                let fidx = licm::op_frame_idx(&inst.op).or(match inst.op {
                    Op::SetGlobal { frame, .. } | Op::GenericArith { frame, .. } => Some(frame),
                    _ => None,
                });
                if let Some(fi) = fidx {
                    if let Some(fs) = graph.frames.get(fi as usize)
                        && graph.deopted_pcs.contains(&fs.pc)
                    {
                        ok = false;
                        break;
                    }
                    if bb_id == lp.header && header_frame.is_none() {
                        header_frame = Some(fi);
                    }
                    if candidate_frame.is_none() {
                        candidate_frame = Some(fi);
                    }
                }
                match inst.op {
                    Op::GetGlobal {
                        name_idx,
                        allow_missing_for_typeof: false,
                        ..
                    } => {
                        get_globals.insert(name_idx);
                    }
                    Op::SetGlobal { name_idx, val, .. } => {
                        set_globals.insert(name_idx);
                        if !matches!(
                            val_repr.get(&val).copied(),
                            Some(Repr::I32 | Repr::U32 | Repr::F64)
                        ) {
                            set_non_numeric.insert(name_idx);
                        }
                    }
                    _ => {}
                }
            }
            if !ok {
                break;
            }
        }
        if !ok {
            continue;
        }

        let mut name_idxs: Vec<u16> = set_globals
            .into_iter()
            .filter(|g| {
                (get_globals.contains(g) || !set_non_numeric.contains(g))
                    && !lp
                        .body
                        .iter()
                        .any(|bb| covered_globals.get(bb).is_some_and(|s| s.contains(g)))
            })
            .collect();
        if name_idxs.is_empty() {
            continue;
        }
        name_idxs.sort_unstable();
        name_idxs.truncate(MAX_PROMOTED_PER_LOOP);

        let Some(base_frame_idx) = header_frame.or(candidate_frame) else {
            continue;
        };
        let Some(base_fs) = graph.frames.get(base_frame_idx as usize).cloned() else {
            continue;
        };

        let mut loop_defs: HashSet<ValId> = HashSet::new();
        for &bb in &lp.body {
            let b = &graph.blocks[bb.idx()];
            for phi in &b.phis {
                loop_defs.insert(phi.id);
            }
            for inst in &b.insts {
                loop_defs.insert(inst.id);
            }
        }
        let mut header_phi_pre: HashMap<ValId, ValId> = HashMap::new();
        for phi in &graph.blocks[lp.header.idx()].phis {
            if let Some(&(_, v)) = phi.args.iter().find(|&&(p, _)| p == preheader) {
                header_phi_pre.insert(phi.id, v);
            }
        }
        let drop_loop_temps = header_frame.is_none();
        let Some((mut remapped_fs, _)) = licm::remap_frame_state_recursive(
            &base_fs,
            &loop_defs,
            &header_phi_pre,
            &def_block,
            &dom,
            preheader,
            drop_loop_temps,
        ) else {
            continue;
        };
        if header_frame.is_none() {
            remapped_fs.pc = graph.blocks[lp.header.idx()].start_pc;
        }
        let preheader_frame = graph.frames.len() as u32;
        graph.frames.push(remapped_fs);

        for &bb in &lp.body {
            let set = covered_globals.entry(bb).or_default();
            for &g in &name_idxs {
                set.insert(g);
            }
        }
        result.push(PromotedGlobalLoop {
            preheader,
            header: lp.header,
            body: lp.body.clone(),
            preheader_frame,
            name_idxs,
        });
    }

    graph.promoted_global_loops = result;
}

/// Finds pure loops containing loop-invariant `Op::StoreField { obj, slot, val }` whose
/// `Op::CheckShapeWritable { obj, .. }` guard already dominates the loop preheader, allowing
/// the store to be sunk out of the loop body and executed once on exit / deopt / return.
fn find_sunk_store_field_loops(graph: &mut OptGraph) {
    let dom = DomTree::compute(graph);
    let loops = LoopInfo::find_loops(graph, &dom);
    if loops.loops.is_empty() {
        return;
    }

    let mut def_block: HashMap<ValId, BlockId> = HashMap::new();
    let mut val_repr: HashMap<ValId, Repr> = HashMap::new();
    let mut check_writable_pos: HashMap<ValId, Vec<(BlockId, usize)>> = HashMap::new();
    let mut used_vals: HashSet<ValId> = HashSet::new();
    let mut preds: HashMap<BlockId, Vec<BlockId>> = HashMap::new();

    for b in &graph.blocks {
        for phi in &b.phis {
            def_block.insert(phi.id, b.id);
            val_repr.insert(phi.id, phi.repr);
            for &(_, v) in &phi.args {
                used_vals.insert(v);
            }
        }
        for (idx, inst) in b.insts.iter().enumerate() {
            def_block.insert(inst.id, b.id);
            val_repr.insert(inst.id, inst.repr);
            if let Op::CheckShapeWritable { obj, .. } = inst.op {
                check_writable_pos.entry(obj).or_default().push((b.id, idx));
            }
            visit_op_operands(&inst.op, |v| {
                used_vals.insert(v);
            });
        }
        match b.term {
            Terminator::Jump(t) => preds.entry(t).or_default().push(b.id),
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                used_vals.insert(cond);
                preds.entry(then_bb).or_default().push(b.id);
                preds.entry(else_bb).or_default().push(b.id);
            }
            Terminator::Return(v) => {
                used_vals.insert(v);
            }
            Terminator::Deopt { .. } | Terminator::Unreachable => {}
        }
    }
    for fs in &graph.frames {
        for &(_, v) in &fs.live_regs {
            used_vals.insert(v);
        }
    }

    let mut sunk_ids: HashSet<ValId> = HashSet::new();
    let mut result: Vec<SunkStoreFieldLoop> = Vec::new();

    // Outermost-first so a store in a doubly-nested pure loop sinks to the outermost exit.
    for lp in loops.loops.iter().rev() {
        let Some(preheader) = lp.preheader else {
            continue;
        };
        if !matches!(
            graph.blocks[preheader.idx()].term,
            Terminator::Jump(t) if t == lp.header
        ) {
            continue;
        }

        let mut candidates: Vec<(ValId, ValId, u32, ValId)> = Vec::new();
        let mut seen_targets: HashSet<(ValId, u32)> = HashSet::new();
        let mut ok = true;

        for &bb_id in &lp.body {
            let block = &graph.blocks[bb_id.idx()];
            for inst in &block.insts {
                if let Op::StoreField { obj, slot, val } = inst.op {
                    if sunk_ids.contains(&inst.id) || !seen_targets.insert((obj, slot)) {
                        ok = false;
                        break;
                    }
                    candidates.push((inst.id, obj, slot, val));
                    continue;
                }
                let eff = op_effects(&inst.op);
                if eff.intersects(
                    Effects::CALLS_JS
                        | Effects::SHAPES
                        | Effects::GLOBALS
                        | Effects::ELEMENTS
                        | Effects::LENGTHS
                        | Effects::MAY_GC,
                ) || matches!(
                    inst.op,
                    Op::BytecodeOp { .. }
                        | Op::GetGlobal { .. }
                        | Op::GetGlobalDirect { .. }
                        | Op::LoadField { .. }
                        | Op::LoadElement { .. }
                        | Op::LoadCtx { .. }
                        | Op::LoadFnCtx { .. }
                        | Op::LoadCtxFrom { .. }
                        | Op::StoreElement { .. }
                        | Op::StoreSeqElement { .. }
                        | Op::StoreCtx { .. }
                        | Op::StoreCtxFrom { .. }
                        | Op::StoreCtxChecked { .. }
                        | Op::SetGlobal { .. }
                ) {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
        }
        if !ok || candidates.is_empty() {
            continue;
        }

        // Verify every candidate is loop-invariant, unused, and guarded by a writable shape
        // check on `preheader` (or along a single-predecessor straight-line chain into it)
        // with no intervening shape/call effects.
        let mut loop_sunk: Vec<SunkStoreFieldLoop> = Vec::new();
        for (store_id, obj, slot, val) in candidates {
            if used_vals.contains(&store_id) {
                ok = false;
                break;
            }
            let Some(&def_bb) = def_block.get(&obj) else {
                ok = false;
                break;
            };
            if lp.body_set.contains(&def_bb) || !dom.dominates(def_bb, preheader) {
                ok = false;
                break;
            }
            let Some(positions) = check_writable_pos.get(&obj) else {
                ok = false;
                break;
            };
            let store_bb = def_block.get(&store_id).copied();
            let has_valid_check = positions.iter().any(|&(chk_bb, chk_idx)| {
                if let Some(sbb) = store_bb
                    && lp.body_set.contains(&chk_bb)
                    && dom.dominates(chk_bb, sbb)
                {
                    if chk_bb == sbb {
                        if let Some(store_pos) = graph.blocks[sbb.idx()]
                            .insts
                            .iter()
                            .position(|i| i.id == store_id)
                        {
                            return chk_idx < store_pos;
                        }
                        return false;
                    }
                    return true;
                }
                let mut cur = preheader;
                loop {
                    if cur == chk_bb {
                        return graph.blocks[chk_bb.idx()].insts[chk_idx + 1..]
                            .iter()
                            .all(|i| {
                                !op_effects(&i.op).intersects(Effects::SHAPES | Effects::CALLS_JS)
                            });
                    }
                    if graph.blocks[cur.idx()]
                        .insts
                        .iter()
                        .any(|i| op_effects(&i.op).intersects(Effects::SHAPES | Effects::CALLS_JS))
                    {
                        return false;
                    }
                    match preds.get(&cur) {
                        Some(ps) if ps.len() == 1 && !lp.body_set.contains(&ps[0]) => {
                            cur = ps[0];
                        }
                        _ => return false,
                    }
                }
            });
            if !has_valid_check {
                ok = false;
                break;
            }
            let repr = val_repr.get(&val).copied().unwrap_or(Repr::Boxed);
            loop_sunk.push(SunkStoreFieldLoop {
                preheader,
                header: lp.header,
                body: lp.body.clone(),
                store_id,
                obj,
                slot,
                repr,
            });
        }
        if !ok {
            continue;
        }
        for entry in loop_sunk {
            sunk_ids.insert(entry.store_id);
            result.push(entry);
        }
    }

    graph.sunk_store_field_loops = result;
}

/// Runs optimiser passes 2 → 3 → 4 → 5 → 6 in order on `graph`.
pub fn optimize(graph: &mut OptGraph) {
    types::run_types(graph);
    gvn::run_gvn(graph);
    licm::run_licm(graph);
    bce::run_bce(graph);
    attach_for_in_slots(graph);
    escape::run_escape(graph);
    find_promoted_global_loops(graph);
    find_sunk_store_field_loops(graph);
}

/// Reason why [`try_build_ir`] declined to compile a function through the typed SSA pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptRefusalReason {
    /// Function bytecode exceeds `MAX_OPT_CODE_LEN`.
    CodeTooLarge,
    /// Function register count exceeds `MAX_OPT_REGS`.
    TooManyRegs,
    /// Lowering to Cranelift IR failed.
    LowerFailed,
    /// Post-optimization SSA graph verification failed.
    VerifyFailed,
    /// Post-optimization graph still contains slow runtime-call fallback ops.
    GeneralForm {
        /// Short name of the first general-form op (or bytecode opcode name for `BytecodeOp`).
        op_name: &'static str,
        /// Bytecode PC of that op.
        pc: u32,
        /// Whether the op is inside a natural loop.
        in_loop: bool,
    },
}

/// Returns a short diagnostic name for a general-form [`Op`], decoding the bytecode opcode
/// name when `op` is [`Op::BytecodeOp`].
fn general_form_name(op: &Op, code: &[crate::bytecode::OpCode]) -> &'static str {
    use crate::bytecode::OpCode;
    match op {
        Op::BytecodeOp { pc, .. } => match code.get(*pc as usize) {
            Some(OpCode::MakeClosure { .. }) => "MakeClosure",
            Some(OpCode::LoadCtx { .. }) => "LoadCtx",
            Some(OpCode::LoadCtxChecked { .. }) => "LoadCtxChecked",
            Some(OpCode::StoreCtx { .. }) => "StoreCtx",
            Some(OpCode::StoreCtxChecked { .. }) => "StoreCtxChecked",
            Some(OpCode::PushContext { .. }) => "PushContext",
            Some(OpCode::PopContext) => "PopContext",
            Some(OpCode::CopyContext) => "CopyContext",
            Some(OpCode::GetGlobal { .. }) => "GetGlobal",
            Some(OpCode::SetGlobal { .. }) => "SetGlobal",
            Some(OpCode::New { .. }) => "New",
            Some(OpCode::NewSpread { .. }) => "NewSpread",
            Some(OpCode::CallSpread { .. }) => "CallSpread",
            Some(OpCode::CallMethodSpread { .. }) => "CallMethodSpread",
            Some(OpCode::DirectCall { .. }) => "DirectCall",
            Some(OpCode::DirectCallSpread { .. }) => "DirectCallSpread",
            Some(OpCode::CallApplyArgs { .. }) => "CallApplyArgs",
            Some(OpCode::CallSpreadArgs { .. }) => "CallSpreadArgs",
            Some(OpCode::SliceArgs { .. }) => "SliceArgs",
            Some(OpCode::SuperCall { .. }) => "SuperCall",
            Some(OpCode::SuperCallSpread { .. }) => "SuperCallSpread",
            Some(OpCode::SuperCallForward { .. }) => "SuperCallForward",
            Some(OpCode::GetSuperBase { .. }) => "GetSuperBase",
            Some(OpCode::GetSuperProp { .. }) => "GetSuperProp",
            Some(OpCode::GetSuperPropIc { .. }) => "GetSuperPropIc",
            Some(OpCode::SetSuperProp { .. }) => "SetSuperProp",
            Some(OpCode::BindSuperThis { .. }) => "BindSuperThis",
            Some(OpCode::LoadNewTarget { .. }) => "LoadNewTarget",
            Some(OpCode::GetArgCount { .. }) => "GetArgCount",
            Some(OpCode::GetArgIndex { .. }) => "GetArgIndex",
            Some(OpCode::ObjectSpread { .. }) => "ObjectSpread",
            Some(OpCode::ObjectRest { .. }) => "ObjectRest",
            Some(OpCode::ObjectKeys { .. }) => "ObjectKeys",
            Some(OpCode::ForInHasKey { .. }) => "ForInHasKey",
            Some(OpCode::ArrayPush { .. }) => "ArrayPush",
            Some(OpCode::ArraySpread { .. }) => "ArraySpread",
            Some(OpCode::ArraySlice { .. }) => "ArraySlice",
            Some(OpCode::DefineOwnPropIc { .. }) => "DefineOwnPropIc",
            Some(OpCode::DefineOwnIndex { .. }) => "DefineOwnIndex",
            Some(OpCode::DefineObjectProto { .. }) => "DefineObjectProto",
            Some(OpCode::DefineObjectAccessor { .. }) => "DefineObjectAccessor",
            Some(OpCode::DeleteProp { .. }) => "DeleteProp",
            Some(OpCode::GetPrivate { .. }) => "GetPrivate",
            Some(OpCode::SetPrivate { .. }) => "SetPrivate",
            Some(OpCode::InitPrivate { .. }) => "InitPrivate",
            Some(OpCode::HasPrivate { .. }) => "HasPrivate",
            Some(OpCode::AttachMethod { .. }) => "AttachMethod",
            Some(OpCode::AttachMethodKey { .. }) => "AttachMethodKey",
            Some(OpCode::AttachAccessor { .. }) => "AttachAccessor",
            Some(OpCode::AttachAccessorKey { .. }) => "AttachAccessorKey",
            Some(OpCode::InheritClass { .. }) => "InheritClass",
            Some(OpCode::NewRegExp { .. }) => "NewRegExp",
            Some(OpCode::GetTemplateObject { .. }) => "GetTemplateObject",
            Some(OpCode::GetIterator { .. }) => "GetIterator",
            Some(OpCode::IteratorNext { .. }) => "IteratorNext",
            Some(OpCode::Yield { .. }) => "Yield",
            Some(OpCode::Await { .. }) => "Await",
            Some(OpCode::Throw { .. }) => "Throw",
            Some(OpCode::ThrowTypeError { .. }) => "ThrowTypeError",
            Some(OpCode::PushTry { .. }) => "PushTry",
            Some(OpCode::PopTry) => "PopTry",
            Some(OpCode::EndFinally { .. }) => "EndFinally",
            Some(OpCode::PushWith { .. }) => "PushWith",
            Some(OpCode::PopWith) => "PopWith",
            Some(OpCode::HasWithProp { .. }) => "HasWithProp",
            Some(OpCode::ImportMeta { .. }) => "ImportMeta",
            Some(OpCode::DynamicImport { .. }) => "DynamicImport",
            Some(OpCode::In { .. }) => "In",
            Some(OpCode::Instanceof { .. }) => "Instanceof",
            Some(OpCode::ToString { .. }) => "ToString",
            Some(OpCode::ConcatN { .. }) => "ConcatN",
            Some(OpCode::PrepareIndexKey { .. }) => "PrepareIndexKey",
            _ => "BytecodeOp",
        },
        Op::GetProp { .. } => "GetProp",
        Op::SetProp { .. } => "SetProp",
        Op::SetPropTransition { .. } => "SetPropTransition",
        Op::GetIndexSlow { .. } => "GetIndexSlow",
        Op::GenericBit { .. } => "GenericBit",
        Op::GenericArith { .. } => "GenericArith",
        Op::GenericToNumeric { .. } => "GenericToNumeric",
        Op::Call { .. } => "Call(unknown)",
        Op::GenericCall { .. } => "GenericCall",
        Op::PushTry { .. } => "PushTry",
        Op::PopTry => "PopTry",
        Op::Typeof { .. } => "Typeof",
        Op::NewObject { .. } => "NewObject",
        Op::NewObjectWithShape { .. } => "NewObjectWithShape",
        Op::NewArray { .. } => "NewArray(large)",
        _ => "Other",
    }
}

fn prev_call_prop_name(proto: &crate::bytecode::FunctionProto, pc: u32) -> Option<&str> {
    let idx = pc as usize;
    if idx == 0 {
        return None;
    }
    let callee = match proto.code.get(idx)? {
        crate::bytecode::OpCode::CallMethod { callee, .. }
        | crate::bytecode::OpCode::Call { callee, .. } => *callee,
        _ => return None,
    };
    let start = idx.saturating_sub(12);
    for prev_idx in (start..idx).rev() {
        let op = proto.code.get(prev_idx)?;
        if let crate::bytecode::OpCode::GetPropIc { dst, name_idx, .. } = op
            && *dst == callee
        {
            return proto
                .constants
                .get(*name_idx as usize)
                .and_then(|c| match c {
                    crate::bytecode::Constant::String(s) => Some(s.as_ref()),
                    _ => None,
                });
        }
        if build::op_dst_reg(op) == Some(callee) {
            return None;
        }
    }
    None
}

/// Returns `true` for runtime-call fallback ops where old tier 2 has a faster form.
fn op_is_general_form(
    op: &Op,
    inst_pc: u32,
    proto: &crate::bytecode::FunctionProto,
    in_loop: bool,
    has_loop: bool,
    _omit_try_ops: bool,
) -> bool {
    use crate::bytecode::OpCode;
    match op {
        Op::BytecodeOp { pc, .. } => {
            in_loop
                || !matches!(
                    proto.code.get(*pc as usize),
                    Some(
                        OpCode::ObjectSpread { .. }
                            | OpCode::New { .. }
                            | OpCode::NewRegExp { .. }
                            | OpCode::ConcatN { .. }
                    )
                ) && !(has_loop
                    && matches!(
                        proto.code.get(*pc as usize),
                        Some(
                            OpCode::PushContext { .. }
                                | OpCode::PopContext
                                | OpCode::MakeClosure { .. }
                        )
                    ))
        }
        Op::Call {
            expected_proto: None,
            has_own_prop_kind: 0,
            call_ic_idx: Some(ic_idx),
            args,
            pc,
            ..
        } => {
            if !in_loop {
                return false;
            }
            if matches!(
                proto.call_ics.get(*ic_idx as usize).map(|ic| ic.target),
                Some(crate::ic::CallTarget::BoundFn { .. })
            ) {
                return true;
            }
            if let Some(name) = prev_call_prop_name(proto, *pc) {
                matches!((name, args.len()), ("concat", 1) | ("splice", 2))
            } else {
                false
            }
        }
        Op::DirectNativeCall {
            builtin_id: crate::ic::BuiltinId::StringSlice,
            args,
            ..
        } if in_loop && args.len() == 2 => {
            if let Some(
                OpCode::CallMethod { dst: slice_dst, .. } | OpCode::Call { dst: slice_dst, .. },
            ) = proto.code.get(inst_pc as usize)
                && let Some(OpCode::GetPropIc { obj, name_idx, .. }) =
                    proto.code.get(inst_pc as usize + 1)
                && obj == slice_dst
            {
                matches!(
                    proto.constants.get(*name_idx as usize),
                    Some(crate::bytecode::Constant::String(s)) if s.as_ref() == "length"
                )
            } else {
                false
            }
        }
        Op::GetProp {
            is_call_prop: false,
            ..
        }
        | Op::SetProp { .. }
        | Op::GetIndexSlow { .. }
        | Op::GenericBit { .. }
        | Op::GenericToNumeric { .. }
        | Op::GenericCall { .. } => true,
        Op::GenericArith { op, .. } => !matches!(op, ArithOp::Add),
        Op::NewArray { elems, .. } => elems.len() > crate::heap::arena_store::INLINE_ARRAY_CAP,
        _ => false,
    }
}

/// Output tuple returned by [`try_build_ir`]: deopt sites, embedded proto IDs, pinned
/// prototype validity guards, and call-site `SourceLoc` metadata.
pub type OptBuildOutput = (
    Vec<crate::jit::cranelift::DeoptSite>,
    Vec<u32>,
    Vec<crate::vm::ValidityCellGuard>,
    lower::OptSrcLocs,
);

/// Attempts to compile `proto` through the typed SSA optimiser pipeline (`build` →
/// `optimize` → `lower_to_cranelift`).
#[allow(clippy::too_many_arguments)]
pub fn try_build_ir<'a>(
    builder: &mut cranelift_frontend::FunctionBuilder<'_>,
    proto_id: u32,
    proto: &'a crate::bytecode::FunctionProto,
    deopted: &crate::fxhash::FxHashSet<u32>,
    index_feedback: &crate::fxhash::FxHashMap<u32, crate::jit::IndexFeedback>,
    osr_entry: Option<u32>,
    ptr_ty: cranelift_codegen::ir::types::Type,
    call_conv: cranelift_codegen::isa::CallConv,
    has_fuel_limit: bool,
    lookup_callee: &dyn Fn(u32) -> Option<crate::jit::cranelift::ProtoView<'a>>,
) -> Result<OptBuildOutput, OptRefusalReason> {
    let omit_try_ops = proto.can_omit_jit_try();
    let deopted_set: HashSet<u32> = deopted.iter().copied().collect();
    let index_fb_map: HashMap<u32, crate::jit::IndexFeedback> =
        index_feedback.iter().map(|(&k, &v)| (k, v)).collect();
    let mut graph = build::build_graph_with_lookup(
        proto_id,
        proto,
        deopted_set,
        index_fb_map,
        osr_entry,
        lookup_callee,
    )?;
    debug_assert_eq!(
        graph.verify(),
        Ok(()),
        "OptGraph SSA verify failed (after build)"
    );
    optimize(&mut graph);
    if let Err(err) = graph.verify() {
        debug_assert!(false, "OptGraph SSA verify failed (after optimize): {err}");
        return Err(OptRefusalReason::VerifyFailed);
    }
    if graph.needs_virtual_deopt_materialization {
        return Err(OptRefusalReason::GeneralForm {
            op_name: "VirtualObject",
            pc: 0,
            in_loop: true,
        });
    }
    let dom = DomTree::compute(&graph);
    let loop_info = LoopInfo::find_loops(&graph, &dom);
    let mut loop_blocks: HashSet<BlockId> = HashSet::new();
    for lp in &loop_info.loops {
        loop_blocks.extend(lp.body_set.iter().copied());
    }
    let mut outside_total: usize = 0;
    let mut outside_general: usize = 0;
    let mut first_outside_general: Option<(&'static str, u32)> = None;
    for &bid in &dom.rpo {
        let in_loop = loop_blocks.contains(&bid);
        for inst in &graph.blocks[bid.idx()].insts {
            if matches!(inst.op, Op::Nop) {
                continue;
            }
            let is_general = op_is_general_form(
                &inst.op,
                inst.pc,
                proto,
                in_loop,
                !loop_blocks.is_empty(),
                omit_try_ops,
            );
            if in_loop {
                if is_general {
                    return Err(OptRefusalReason::GeneralForm {
                        op_name: general_form_name(&inst.op, &proto.code),
                        pc: inst.pc,
                        in_loop: true,
                    });
                }
            } else {
                outside_total += 1;
                if is_general {
                    outside_general += 1;
                    if first_outside_general.is_none() {
                        first_outside_general =
                            Some((general_form_name(&inst.op, &proto.code), inst.pc));
                    }
                }
            }
        }
    }
    if outside_general * 20 > outside_total {
        let (op_name, pc) = first_outside_general.unwrap_or(("Other", 0));
        return Err(OptRefusalReason::GeneralForm {
            op_name,
            pc,
            in_loop: false,
        });
    }
    let mut embedded_proto_ids = Vec::new();
    crate::jit::record_embedded_proto_id(&mut embedded_proto_ids, graph.proto_id);
    for fs in &graph.frames {
        crate::jit::record_embedded_proto_id(&mut embedded_proto_ids, fs.proto_id);
    }
    for blk in &graph.blocks {
        for inst in &blk.insts {
            match inst.op {
                Op::Call {
                    expected_proto: Some(pid),
                    ..
                }
                | Op::CheckCallee { proto_id: pid, .. } => {
                    crate::jit::record_embedded_proto_id(&mut embedded_proto_ids, pid);
                }
                _ => {}
            }
        }
    }
    let (sites, srclocs) = lower::lower_to_cranelift(
        builder,
        &graph,
        ptr_ty,
        call_conv,
        has_fuel_limit,
        omit_try_ops,
    )
    .ok_or(OptRefusalReason::LowerFailed)?;
    Ok((sites, embedded_proto_ids, graph.validity_cells, srclocs))
}
