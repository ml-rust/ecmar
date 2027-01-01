//! Register bytecode definitions, function prototypes, and inline-cache slots.

use std::sync::Arc;

use crate::ic::IcSlot;

/// Execution tier of a compiled function prototype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    /// Baseline register bytecode interpreter.
    Tier0,
    /// Optimized bytecode with specialized integer fast paths and superinstructions.
    Tier1,
}

/// Constant pool entry stored inside a [`FunctionProto`].
#[derive(Debug, Clone, PartialEq)]
pub enum Constant {
    /// IEEE-754 floating-point literal.
    Number(f64),
    /// Arbitrary-precision integer literal (`BigInt`).
    BigInt(crate::bigint::JsBigInt),
    /// String literal or property/identifier name.
    String(Arc<str>),
    /// String literal containing at least one lone UTF-16 surrogate.
    Utf16String(Box<[u16]>),
}

/// Cached tagged template site descriptor stored on [`FunctionProto`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TemplateSite {
    /// Globally unique monotonic site identifier.
    pub site_id: u64,
    /// Cooked string segments (`None` for invalid escape sequences in tagged templates).
    pub cooked: Vec<Option<String>>,
    /// Raw string segments.
    pub raw: Vec<String>,
}

/// Outer binding that a lazily compiled function reaches through its closure context chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LazyCapture {
    /// Binding name as written in source (or a compiler-internal name).
    pub name: String,
    /// Parent links to walk from the closure's captured context.
    pub depth: u16,
    /// Slot index inside the target context.
    pub slot: u16,
    /// Whether the binding is `const` (assignment throws `TypeError`).
    pub is_const: bool,
    /// Whether reads must check for the uninitialized hole (TDZ).
    pub tdz: bool,
    /// Whether assignment throws only in strict mode (the name of a function expression).
    pub strict_only_const: bool,
    /// Number of [`EvalScope`]s outside the binding's scope.
    pub with_level: u32,
}

/// Compact register-machine instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpCode {
    /// Loads a constant pool entry into `dst`.
    LoadConst {
        /// Destination register.
        dst: u16,
        /// Constant pool index.
        idx: u16,
    },
    /// Loads an immediate 32-bit signed integer into `dst`.
    LoadSmi {
        /// Destination register.
        dst: u16,
        /// Signed integer literal.
        val: i32,
    },
    /// Loads `undefined` into `dst`.
    LoadUndef {
        /// Destination register.
        dst: u16,
    },
    /// Loads `null` into `dst`.
    LoadNull {
        /// Destination register.
        dst: u16,
    },
    /// Loads a boolean literal into `dst`.
    LoadBool {
        /// Destination register.
        dst: u16,
        /// Boolean value.
        val: bool,
    },
    /// Loads the current call frame's `this` binding into `dst`.
    LoadThis {
        /// Destination register.
        dst: u16,
    },
    /// Loads the current call frame's `new.target` binding into `dst`.
    LoadNewTarget {
        /// Destination register.
        dst: u16,
    },
    /// Updates the current frame's `this` binding if `src` holds an object-like value.
    BindSuperThis {
        /// Source register holding the `super(...)` return value.
        src: u16,
    },
    /// Copies `src` into `dst`.
    Move {
        /// Destination register.
        dst: u16,
        /// Source register.
        src: u16,
    },
    /// Reads a global binding by name constant index.
    GetGlobal {
        /// Destination register.
        dst: u16,
        /// Name constant index.
        name_idx: u16,
    },
    /// Writes a global binding by name constant index.
    SetGlobal {
        /// Name constant index.
        name_idx: u16,
        /// Source register.
        src: u16,
    },
    /// Pushes a fresh context with `slots` uninitialized slots.
    ///
    /// The new context's parent is the frame's current context.
    PushContext {
        /// Number of slots in the new context.
        slots: u16,
    },
    /// Pops the frame's current context and restores its parent.
    PopContext,
    /// Replaces the frame's current context with a shallow copy.
    ///
    /// Gives each loop iteration fresh `let` bindings that closures capture.
    CopyContext,
    /// Reads slot `slot` of the context `depth` parent links above the current one.
    ///
    /// An uninitialized slot reads as `undefined`.
    LoadCtx {
        /// Destination register.
        dst: u16,
        /// Parent links to walk from the current context.
        depth: u16,
        /// Slot index inside the target context.
        slot: u16,
    },
    /// Reads a context slot and throws `ReferenceError` when it is uninitialized (TDZ).
    LoadCtxChecked {
        /// Destination register.
        dst: u16,
        /// Parent links to walk from the current context.
        depth: u16,
        /// Slot index inside the target context.
        slot: u16,
        /// Binding name constant index for the error message.
        name_idx: u16,
    },
    /// Writes `src` into slot `slot` of the context `depth` parent links above the current one.
    StoreCtx {
        /// Parent links to walk from the current context.
        depth: u16,
        /// Slot index inside the target context.
        slot: u16,
        /// Source register.
        src: u16,
    },
    /// Writes a context slot and throws `ReferenceError` when it is still uninitialized (TDZ).
    StoreCtxChecked {
        /// Parent links to walk from the current context.
        depth: u16,
        /// Slot index inside the target context.
        slot: u16,
        /// Source register.
        src: u16,
        /// Binding name constant index for the error message.
        name_idx: u16,
    },
    /// Creates a closure from `proto_id` that captures the frame's current context.
    MakeClosure {
        /// Destination register.
        dst: u16,
        /// Function prototype identifier.
        proto_id: u32,
    },
    /// Reads a named property using an inline cache slot.
    GetPropIc {
        /// Destination register.
        dst: u16,
        /// Receiver object register.
        obj: u16,
        /// Property name constant index.
        name_idx: u16,
        /// Inline cache slot index in `FunctionProto::ics`.
        ic_idx: u16,
    },
    /// Writes a named property using an inline cache slot.
    SetPropIc {
        /// Receiver object register.
        obj: u16,
        /// Property name constant index.
        name_idx: u16,
        /// Value register.
        val: u16,
        /// Inline cache slot index in `FunctionProto::ics`.
        ic_idx: u16,
    },
    /// Defines an own writable/enumerable/configurable data property (`CreateDataPropertyOrThrow`)
    /// on `obj` with constant name `name_idx` using inline cache `ic_idx`.
    DefineOwnPropIc {
        /// Target object register.
        obj: u16,
        /// Constant-pool string index for property name.
        name_idx: u16,
        /// Value register.
        val: u16,
        /// Inline-cache slot index.
        ic_idx: u16,
    },
    /// Reads a computed property `obj[key]`.
    GetIndex {
        /// Destination register.
        dst: u16,
        /// Receiver register.
        obj: u16,
        /// Key register.
        key: u16,
    },
    /// Writes a computed property `obj[key] = val`.
    SetIndex {
        /// Receiver register.
        obj: u16,
        /// Key register.
        key: u16,
        /// Value register.
        val: u16,
    },
    /// Defines an own writable/enumerable/configurable data property (`CreateDataPropertyOrThrow`)
    /// on `obj` with computed key `key` and value `val`.
    DefineOwnIndex {
        /// Target object register.
        obj: u16,
        /// Computed key register.
        key: u16,
        /// Value register.
        val: u16,
    },
    /// Allocates an empty ordinary object into `dst`.
    NewObject {
        /// Destination register.
        dst: u16,
    },
    /// Allocates an array from contiguous registers `[start..start+count]`.
    NewArray {
        /// Destination register.
        dst: u16,
        /// First element register.
        start: u16,
        /// Element count.
        count: u16,
    },
    /// Loads (or allocates, caches, and returns) the tagged template object for `template_sites[idx]`.
    GetTemplateObject {
        /// Destination register receiving the template object array.
        dst: u16,
        /// Index into `FunctionProto::template_sites`.
        idx: u16,
    },
    /// Reads the current call frame's argument count (`arguments.length`) as an integer.
    GetArgCount {
        /// Destination register.
        dst: u16,
    },
    /// Reads the current call frame's argument at index `idx` (`arguments[idx]`).
    GetArgIndex {
        /// Destination register.
        dst: u16,
        /// Index register (integer fast path, `ToPropertyKey` fallback).
        idx: u16,
    },
    /// Calls `callee` with `this_arg` and the current frame's unescaped argument slice
    /// (`callee.apply(this_arg, arguments)`), guarding against patched `Function.prototype.apply`.
    CallApplyArgs {
        /// Destination register receiving the call result.
        dst: u16,
        /// Callee function register.
        callee: u16,
        /// Receiver (`this`) argument register.
        this_arg: u16,
        /// Call-site inline cache index.
        call_ic_idx: u16,
    },
    /// Calls `callee` with `this_arg` and the current frame's unescaped argument slice
    /// (`callee(...r)` where `r` is an unescaped forwarding rest parameter), guarding
    /// against patched `Array.prototype[Symbol.iterator]`.
    CallSpreadArgs {
        /// Destination register receiving the call result.
        dst: u16,
        /// Callee function register.
        callee: u16,
        /// Receiver (`this`) argument register.
        this_arg: u16,
        /// Call-site inline cache index.
        call_ic_idx: u16,
    },
    /// Slices the current frame's unescaped argument slice (`[].slice.call(arguments[, start[, end]])`)
    /// into a new dense array without materializing an `arguments` object or temporary `[]`.
    SliceArgs {
        /// Destination register receiving the new array.
        dst: u16,
        /// Register holding `start` when `argc >= 1`.
        start: u16,
        /// Register holding `end` when `argc == 2`.
        end: u16,
        /// Number of slice arguments after `arguments` (`0`, `1`, or `2`).
        argc: u8,
    },
    /// Pushes `val` onto array `arr`.
    ArrayPush {
        /// Array register.
        arr: u16,
        /// Value register.
        val: u16,
    },
    /// Appends all elements from iterable/array `src` onto array `arr`.
    ArraySpread {
        /// Destination array register.
        arr: u16,
        /// Source iterable register.
        src: u16,
    },
    /// Copies enumerable own properties from `src` onto object `dst`.
    ObjectSpread {
        /// Destination object register.
        dst: u16,
        /// Source object register.
        src: u16,
    },
    /// Slices `arr[start..]` into a new array stored in `dst`.
    ArraySlice {
        /// Destination array register.
        dst: u16,
        /// Source array register.
        arr: u16,
        /// Start element index.
        start: u16,
    },
    /// Copies enumerable own properties of `src` excluding keys in `exclude_arr` into `dst`.
    ObjectRest {
        /// Destination object register.
        dst: u16,
        /// Source object register.
        src: u16,
        /// Array register containing key strings to exclude.
        exclude_arr: u16,
    },
    /// Allocates a `RegExp` object from pattern and flags constant indices.
    NewRegExp {
        /// Destination register.
        dst: u16,
        /// Pattern constant index.
        pattern_idx: u16,
        /// Flags constant index.
        flags_idx: u16,
    },
    /// Reads a private member (`#name`) from `obj` with brand check.
    GetPrivate {
        /// Destination register.
        dst: u16,
        /// Receiver object register.
        obj: u16,
        /// Private name constant index.
        name_idx: u16,
        /// Inline cache slot index in `FunctionProto::ics`, or `u16::MAX` for none.
        ic_idx: u16,
    },
    /// Writes a private member (`#name`) on `obj` with brand check.
    SetPrivate {
        /// Receiver object register.
        obj: u16,
        /// Private name constant index.
        name_idx: u16,
        /// Value register.
        val: u16,
        /// Inline cache slot index in `FunctionProto::ics`, or `u16::MAX` for none.
        ic_idx: u16,
    },
    /// Initializes a private member slot (`#name`) on `obj`.
    InitPrivate {
        /// Receiver object register.
        obj: u16,
        /// Private name constant index.
        name_idx: u16,
        /// Value register.
        val: u16,
    },
    /// Checks whether private member (`#name`) exists on `obj`.
    HasPrivate {
        /// Destination register receiving boolean result.
        dst: u16,
        /// Receiver object register.
        obj: u16,
        /// Private name constant index.
        name_idx: u16,
        /// Inline cache slot index in `FunctionProto::ics`, or `u16::MAX` for none.
        ic_idx: u16,
    },
    /// Attaches a getter or setter accessor to a class constructor or its `.prototype`.
    AttachAccessor {
        /// Constructor closure register.
        ctor: u16,
        /// Property name constant index.
        name_idx: u16,
        /// Accessor closure register.
        func: u16,
        /// `true` for `static` accessors.
        is_static: bool,
        /// `true` for setter, `false` for getter.
        is_setter: bool,
    },
    /// Attaches a getter or setter accessor using a dynamic key register.
    AttachAccessorKey {
        /// Constructor closure register.
        ctor: u16,
        /// Property key register.
        key: u16,
        /// Accessor closure register.
        func: u16,
        /// `true` for `static` accessors.
        is_static: bool,
        /// `true` for setter, `false` for getter.
        is_setter: bool,
    },
    /// Produces an array of enumerable own property keys for `for..in`.
    ObjectKeys {
        /// Destination register receiving key array.
        dst: u16,
        /// Object register.
        obj: u16,
        /// Base of two consecutive snapshot registers `(shape, proto+ver)`, or `u16::MAX`.
        snap: u16,
    },
    /// Returns `true` if `key` still exists on `obj` during `for..in` enumeration.
    ForInHasKey {
        /// Destination register receiving a boolean.
        dst: u16,
        /// Target object register.
        obj: u16,
        /// Base of two consecutive snapshot registers `(shape, proto+ver)`, or `u16::MAX`.
        snap: u16,
        /// Key string register.
        key: u16,
    },
    /// Attaches a method to a class constructor or its `.prototype`.
    AttachMethod {
        /// Constructor closure register.
        ctor: u16,
        /// Method name constant index.
        name_idx: u16,
        /// Method closure register.
        func: u16,
        /// `true` for `static` methods.
        is_static: bool,
    },
    /// Attaches a method using a dynamic key register.
    AttachMethodKey {
        /// Constructor closure register.
        ctor: u16,
        /// Property key register.
        key: u16,
        /// Method closure register.
        func: u16,
        /// `true` for `static` methods.
        is_static: bool,
    },
    /// Links a subclass constructor to its superclass constructor.
    InheritClass {
        /// Subclass constructor register.
        sub_ctor: u16,
        /// Superclass constructor register.
        super_ctor: u16,
    },
    /// Generic `+` (numeric addition or string concatenation).
    Add {
        /// Destination register.
        dst: u16,
        /// Left operand register.
        a: u16,
        /// Right operand register.
        b: u16,
    },
    /// Tier-1 specialized `Smi` addition with generic fallback.
    AddInt {
        /// Destination register.
        dst: u16,
        /// Left operand register.
        a: u16,
        /// Right operand register.
        b: u16,
    },
    /// Tier-1 superinstruction incrementing integer local `dst` by 1.
    IncLocal {
        /// Register incremented in place.
        dst: u16,
    },
    /// Tier-1 superinstruction decrementing integer local `dst` by 1.
    DecLocal {
        /// Register decremented in place.
        dst: u16,
    },
    /// Converts `src` via ES2024 `ToNumeric` and writes the result to `dst`.
    ///
    /// Preserves `int`, `f64` (including `-0.0` and `NaN`), and `BigInt` values verbatim.
    ToNumeric {
        /// Destination register.
        dst: u16,
        /// Source register.
        src: u16,
    },
    /// Subtraction `a - b`.
    Sub {
        /// Destination register.
        dst: u16,
        /// Left operand register.
        a: u16,
        /// Right operand register.
        b: u16,
    },
    /// Multiplication `a * b`.
    Mul {
        /// Destination register.
        dst: u16,
        /// Left operand register.
        a: u16,
        /// Right operand register.
        b: u16,
    },
    /// Division `a / b`.
    Div {
        /// Destination register.
        dst: u16,
        /// Left operand register.
        a: u16,
        /// Right operand register.
        b: u16,
    },
    /// Modulo `a % b`.
    Mod {
        /// Destination register.
        dst: u16,
        /// Left operand register.
        a: u16,
        /// Right operand register.
        b: u16,
    },
    /// Exponentiation `a ** b`.
    Pow {
        /// Destination register.
        dst: u16,
        /// Left operand register.
        a: u16,
        /// Right operand register.
        b: u16,
    },
    /// Bitwise AND.
    BitAnd {
        /// Destination register.
        dst: u16,
        /// Left operand register.
        a: u16,
        /// Right operand register.
        b: u16,
    },
    /// Bitwise OR.
    BitOr {
        /// Destination register.
        dst: u16,
        /// Left operand register.
        a: u16,
        /// Right operand register.
        b: u16,
    },
    /// Bitwise XOR.
    BitXor {
        /// Destination register.
        dst: u16,
        /// Left operand register.
        a: u16,
        /// Right operand register.
        b: u16,
    },
    /// Left shift.
    Shl {
        /// Destination register.
        dst: u16,
        /// Left operand register.
        a: u16,
        /// Right operand register.
        b: u16,
    },
    /// Arithmetic right shift.
    Shr {
        /// Destination register.
        dst: u16,
        /// Left operand register.
        a: u16,
        /// Right operand register.
        b: u16,
    },
    /// Logical right shift.
    UShr {
        /// Destination register.
        dst: u16,
        /// Left operand register.
        a: u16,
        /// Right operand register.
        b: u16,
    },
    /// Abstract equality `==`.
    EqEq {
        /// Destination register.
        dst: u16,
        /// Left operand register.
        a: u16,
        /// Right operand register.
        b: u16,
    },
    /// Abstract inequality `!=`.
    BangEq {
        /// Destination register.
        dst: u16,
        /// Left operand register.
        a: u16,
        /// Right operand register.
        b: u16,
    },
    /// Strict equality `===`.
    StrictEq {
        /// Destination register.
        dst: u16,
        /// Left operand register.
        a: u16,
        /// Right operand register.
        b: u16,
    },
    /// Strict inequality `!==`.
    StrictNe {
        /// Destination register.
        dst: u16,
        /// Left operand register.
        a: u16,
        /// Right operand register.
        b: u16,
    },
    /// Less-than `<`.
    Lt {
        /// Destination register.
        dst: u16,
        /// Left operand register.
        a: u16,
        /// Right operand register.
        b: u16,
    },
    /// Tier-1 specialized `Smi` less-than with generic fallback.
    LessInt {
        /// Destination register.
        dst: u16,
        /// Left operand register.
        a: u16,
        /// Right operand register.
        b: u16,
    },
    /// Less-than-or-equal `<=`.
    LtEq {
        /// Destination register.
        dst: u16,
        /// Left operand register.
        a: u16,
        /// Right operand register.
        b: u16,
    },
    /// Greater-than `>`.
    Gt {
        /// Destination register.
        dst: u16,
        /// Left operand register.
        a: u16,
        /// Right operand register.
        b: u16,
    },
    /// Greater-than-or-equal `>=`.
    GtEq {
        /// Destination register.
        dst: u16,
        /// Left operand register.
        a: u16,
        /// Right operand register.
        b: u16,
    },
    /// Property existence test `key in obj`.
    In {
        /// Destination register.
        dst: u16,
        /// Property key register.
        a: u16,
        /// Target object register.
        b: u16,
    },
    /// Prototype chain check `obj instanceof ctor`.
    Instanceof {
        /// Destination register.
        dst: u16,
        /// Candidate instance register.
        a: u16,
        /// Constructor register.
        b: u16,
    },
    /// Unary negation `-src`.
    Neg {
        /// Destination register.
        dst: u16,
        /// Operand register.
        src: u16,
    },
    /// Unary numeric coercion `+src`.
    Pos {
        /// Destination register.
        dst: u16,
        /// Operand register.
        src: u16,
    },
    /// Logical negation `!src`.
    Not {
        /// Destination register.
        dst: u16,
        /// Operand register.
        src: u16,
    },
    /// Bitwise negation `~src`.
    BitNot {
        /// Destination register.
        dst: u16,
        /// Operand register.
        src: u16,
    },
    /// ECMAScript `typeof src`.
    Typeof {
        /// Destination register.
        dst: u16,
        /// Operand register.
        src: u16,
    },
    /// ECMAScript `ToString(src)` conversion (calls `toString` before `valueOf`, throws on Symbol).
    ToString {
        /// Destination register.
        dst: u16,
        /// Operand register.
        src: u16,
    },
    /// Coerces `[base..base+count]` left-to-right and concatenates them in one allocation.
    ///
    /// When `is_template` is `true`, uses `ToString` (`hint = "string"`).
    /// Otherwise (`+` chain), uses `ToPrimitive(Default)` followed by `ToString`.
    ConcatN {
        /// Destination register.
        dst: u16,
        /// First operand register.
        base: u16,
        /// Number of consecutive operand registers.
        count: u16,
        /// `true` for template literals (`ToString`), `false` for `+` chains (`ToPrimitive(Default)`).
        is_template: bool,
    },
    /// Unconditional forward/arbitrary jump.
    Jump {
        /// Target instruction index.
        target: u32,
    },
    /// Loop back-edge jump triggering fuel check and Tier-1 hotness profiling.
    LoopBack {
        /// Target loop header instruction index.
        target: u32,
    },
    /// Jumps to `target` when `cond` is falsy.
    JumpIfFalse {
        /// Condition register.
        cond: u16,
        /// Target instruction index.
        target: u32,
    },
    /// Jumps to `target` when `cond` is truthy.
    JumpIfTrue {
        /// Condition register.
        cond: u16,
        /// Target instruction index.
        target: u32,
    },
    /// Jumps to `target` when `val` is `null` or `undefined`.
    JumpIfNullish {
        /// Value register.
        val: u16,
        /// Target instruction index.
        target: u32,
    },
    /// Jumps to `target` when `val` is strictly `undefined`.
    JumpIfUndef {
        /// Value register.
        val: u16,
        /// Target instruction index.
        target: u32,
    },
    /// Calls `callee` with arguments `[base..base+argc]`.
    Call {
        /// Destination register receiving return value.
        dst: u16,
        /// Callee register.
        callee: u16,
        /// First argument register.
        base: u16,
        /// Number of arguments.
        argc: u16,
        /// Call-site inline cache index in `FunctionProto::call_ics`.
        call_ic_idx: u16,
    },
    /// Calls method `callee` with explicit `this` register.
    CallMethod {
        /// Destination register receiving return value.
        dst: u16,
        /// Receiver `this` register.
        this_reg: u16,
        /// Callee register.
        callee: u16,
        /// First argument register.
        base: u16,
        /// Number of arguments.
        argc: u16,
        /// Call-site inline cache index in `FunctionProto::call_ics`.
        call_ic_idx: u16,
    },
    /// Calls `super(...)` forwarding the current frame's `new.target`.
    SuperCall {
        /// Destination register receiving return value.
        dst: u16,
        /// Receiver `this` register.
        this_reg: u16,
        /// Superclass constructor register.
        callee: u16,
        /// First argument register.
        base: u16,
        /// Number of arguments.
        argc: u16,
    },
    /// Calls `super(...args_arr)` forwarding the current frame's `new.target`.
    SuperCallSpread {
        /// Destination register receiving return value.
        dst: u16,
        /// Receiver `this` register.
        this_reg: u16,
        /// Superclass constructor register.
        callee: u16,
        /// Array register holding call arguments.
        args_arr: u16,
    },
    /// Calls `super(...)` forwarding the current frame's raw argument list and `new.target`
    /// without allocating a rest array (default derived constructor).
    SuperCallForward {
        /// Destination register receiving return value.
        dst: u16,
    },
    /// Loads `[[GetPrototypeOf]](home)` for `super` property access without reading globals.
    GetSuperBase {
        /// Destination register receiving the prototype object (or `null`).
        dst: u16,
        /// Register holding the home object.
        home: u16,
    },
    /// Reads `base[key]` with explicit `receiver` (`Reflect.get(base, key, receiver)` semantics).
    GetSuperProp {
        /// Destination register receiving the property value.
        dst: u16,
        /// Register holding the prototype base object.
        base: u16,
        /// Register holding the property key.
        key: u16,
        /// Register holding the `this` receiver.
        receiver: u16,
    },
    /// Reads static-key `super.prop` via prototype-chain IC guarded by `home` shape and validity cell.
    GetSuperPropIc {
        /// Destination register receiving the property value.
        dst: u16,
        /// Register holding the home object.
        home: u16,
        /// Constant-pool index of the static property name string.
        key_idx: u16,
        /// Register holding the `this` receiver.
        receiver: u16,
        /// Inline cache slot index in `FunctionProto::ics` / `live_proto_ics`.
        ic_idx: u16,
    },
    /// Writes `base[key] = val` with explicit `receiver` (`Reflect.set(base, key, val, receiver)` semantics).
    SetSuperProp {
        /// Destination register receiving the boolean success flag.
        dst: u16,
        /// Register holding the prototype base object.
        base: u16,
        /// Register holding the property key.
        key: u16,
        /// Register holding the value to write.
        val: u16,
        /// Register holding the `this` receiver.
        receiver: u16,
    },
    /// Constructs a new instance with `new callee(args...)`.
    New {
        /// Destination register receiving the constructed instance.
        dst: u16,
        /// Constructor register.
        callee: u16,
        /// First argument register.
        base: u16,
        /// Number of arguments.
        argc: u16,
    },
    /// Calls `callee` with a syntactic direct `eval(...)` call site.
    DirectCall {
        /// Destination register receiving return value.
        dst: u16,
        /// Callee register.
        callee: u16,
        /// First argument register.
        base: u16,
        /// Number of arguments.
        argc: u16,
        /// Call-site inline cache index in `FunctionProto::call_ics`.
        call_ic_idx: u16,
    },
    /// Calls `callee` with arguments expanded from array register `args_arr`.
    CallSpread {
        /// Destination register receiving return value.
        dst: u16,
        /// Callee register.
        callee: u16,
        /// Array register holding call arguments.
        args_arr: u16,
    },
    /// Calls `callee` with spread arguments at a syntactic direct `eval(...args)` call site.
    DirectCallSpread {
        /// Destination register receiving return value.
        dst: u16,
        /// Callee register.
        callee: u16,
        /// Array register holding call arguments.
        args_arr: u16,
    },
    /// Calls method `callee` with explicit `this` and arguments from `args_arr`.
    CallMethodSpread {
        /// Destination register receiving return value.
        dst: u16,
        /// Receiver `this` register.
        this_reg: u16,
        /// Callee register.
        callee: u16,
        /// Array register holding call arguments.
        args_arr: u16,
    },
    /// Constructs a new instance with `new callee(...args_arr)`.
    NewSpread {
        /// Destination register receiving the constructed instance.
        dst: u16,
        /// Constructor register.
        callee: u16,
        /// Array register holding constructor arguments.
        args_arr: u16,
    },
    /// Returns `src` from the current call frame.
    Return {
        /// Return value register.
        src: u16,
    },
    /// Throws `src` as an exception.
    Throw {
        /// Thrown value register.
        src: u16,
    },
    /// Throws a runtime `TypeError` with message constant index `msg_idx`.
    ThrowTypeError {
        /// Message constant index.
        msg_idx: u16,
    },
    /// Checks `RequireObjectCoercible(obj)` and coerces object/function `key`
    /// via `ToPropertyKey`, writing the coerced key back to `key`.
    PrepareIndexKey {
        /// Object register to check for `null`/`undefined`.
        obj: u16,
        /// Key register to coerce if it holds an object or function.
        key: u16,
    },
    /// Pushes an exception handler entry.
    PushTry {
        /// Instruction index of catch handler (`u32::MAX` if absent).
        catch_target: u32,
        /// Register receiving thrown value in catch handler.
        catch_reg: u16,
        /// Instruction index of finally handler (`u32::MAX` if absent).
        finally_target: u32,
    },
    /// Pops the top exception handler entry.
    PopTry,
    /// Pushes `ToObject(obj)` onto the current frame's `with` scope stack.
    PushWith {
        /// Source register holding the object expression result.
        obj: u16,
    },
    /// Pops the top object from the current frame's `with` scope stack.
    PopWith,
    /// Searches the `with` scope stack (top-down) for `name_idx`.
    ///
    /// Writes `true` to `dst` and the matching object to `out_obj` on hit,
    /// or `false` to `dst` on miss.
    HasWithProp {
        /// Destination register receiving the boolean match result.
        dst: u16,
        /// Identifier name constant index.
        name_idx: u16,
        /// Destination register receiving the matching scope object on hit.
        out_obj: u16,
        /// Number of innermost `with` objects to skip.
        min_depth: u16,
        /// End of the search, as a number of innermost `with` objects (`0` = all).
        max_depth: u16,
    },
    /// Completes a `finally` block, rethrowing any pending exception targeting it.
    EndFinally {
        /// Start instruction index of the matching `finally` handler.
        finally_target: u32,
    },
    /// Suspends/unwraps a promise value inside an `async` function.
    Await {
        /// Destination register receiving fulfilled value.
        dst: u16,
        /// Source expression register.
        src: u16,
    },
    /// Suspends a generator or async generator, yielding `src`.
    Yield {
        /// Destination register receiving the next `.next(val)` argument.
        dst: u16,
        /// Register holding the yielded value.
        src: u16,
    },
    /// Obtains an iterator from `src` (array, string, generator, or `{ next }`).
    GetIterator {
        /// Destination register holding the iterator state or object.
        dst: u16,
        /// Source iterable register.
        src: u16,
        /// Whether this is an async iterator (`for await..of` / `async function*`).
        is_async: bool,
    },
    /// Advances `iter` with input `val`, storing `{ value, done }` (or Promise of it) in `dst`.
    IteratorNext {
        /// Destination register receiving `{ value, done }` step result.
        dst: u16,
        /// Iterator register produced by `GetIterator`.
        iter: u16,
        /// Input value register passed to `iter.next(val)`.
        val: u16,
    },
    /// Produces the current module's `import.meta` object (`{ url }`).
    ImportMeta {
        /// Destination register.
        dst: u16,
    },
    /// Dynamically imports a module specifier, returning a `Promise` to its namespace.
    DynamicImport {
        /// Destination register receiving the Promise.
        dst: u16,
        /// Specifier expression register.
        src: u16,
        /// Options expression register, or `u16::MAX` when omitted.
        options: u16,
        /// Import phase (`0` = evaluation, `1` = source, `2` = defer).
        phase: u8,
    },
    /// Sets `[[Prototype]]` on an object literal for Annex B `{ __proto__: proto }`.
    DefineObjectProto {
        /// Target object register.
        obj: u16,
        /// Prototype value register.
        proto: u16,
    },
    /// Defines a getter or setter accessor directly on an object literal.
    DefineObjectAccessor {
        /// Target object register.
        obj: u16,
        /// Property key register.
        key: u16,
        /// Accessor closure register.
        func: u16,
        /// `true` for setter, `false` for getter.
        is_setter: bool,
    },
    /// Deletes property `obj[key]`, storing the boolean outcome in `dst`.
    DeleteProp {
        /// Destination register receiving boolean outcome.
        dst: u16,
        /// Target object register.
        obj: u16,
        /// Property key register.
        key: u16,
    },
    /// No-op emitted after superinstruction fusion.
    Nop,
}

type TryStack = Vec<(u32, u16, u32)>;

/// Static exception handler range active over a contiguous bytecode interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TryRange {
    /// First instruction PC covered by this handler (inclusive).
    pub start_pc: u32,
    /// End instruction PC covered by this handler (exclusive).
    pub end_pc: u32,
    /// Catch handler PC, or `u32::MAX` when no catch block is present.
    pub catch_target: u32,
    /// Register receiving the caught exception value.
    pub catch_reg: u16,
    /// Finally handler PC, or `u32::MAX` when no finally block is present.
    pub finally_target: u32,
}

/// Index feedback bit: `Array` object observed at this PC.
pub const IDX_FB_ARRAY: u16 = 1 << 0;
/// Index feedback bit: `Float32Array` observed at this PC.
pub const IDX_FB_TA_F32: u16 = 1 << 1;
/// Index feedback bit: `Int32Array` observed at this PC.
pub const IDX_FB_TA_I32: u16 = 1 << 2;
/// Index feedback bit: `Float64Array` observed at this PC.
pub const IDX_FB_TA_F64: u16 = 1 << 3;
/// Index feedback bit: other object/primitive observed at this PC.
pub const IDX_FB_OTHER: u16 = 1 << 4;
/// Index feedback bit: `Uint8Array` observed at this PC.
pub const IDX_FB_TA_U8: u16 = 1 << 5;
/// Index feedback bit: `Uint32Array` observed at this PC.
pub const IDX_FB_TA_U32: u16 = 1 << 6;
/// Index feedback bit: `Int8Array` observed at this PC.
pub const IDX_FB_TA_I8: u16 = 1 << 7;
/// Index feedback bit: `Uint8ClampedArray` observed at this PC.
pub const IDX_FB_TA_U8C: u16 = 1 << 8;
/// Index feedback bit: `Int16Array` observed at this PC.
pub const IDX_FB_TA_I16: u16 = 1 << 9;
/// Index feedback bit: `Uint16Array` observed at this PC.
pub const IDX_FB_TA_U16: u16 = 1 << 10;

/// Representation of a deferred inner function body.
#[derive(Debug, Clone)]
pub enum LazyBodyRepr {
    /// Full parsed AST retained for lazy compilation.
    Ast {
        /// Formal parameter list.
        params: Arc<[crate::ast::Param]>,
        /// Function body statements.
        body: Arc<[crate::ast::Stmt]>,
    },
    /// Verified source byte range to be re-lexed and parsed on first call.
    Source {
        /// Formal parameter list.
        params: Arc<[crate::ast::Param]>,
        /// Byte offset of the opening `{` in the script source.
        body_start: u32,
        /// Byte offset immediately after the closing `}` in the script source.
        body_end: u32,
        /// 1-based line number of the opening `{` in the script source.
        body_start_line: u32,
        /// 1-based column number of the opening `{` in the script source.
        body_start_col: u32,
        /// Packed `PREPARSE_FLAG_*` bits summarizing dynamic/lexical features inside the body.
        flags: u8,
        /// Direct nested preparsed bodies sorted by `body_start` for O(1) cursor skipping.
        inner_functions: Box<[crate::ast::PreparsedBody]>,
        /// Whether this body belongs to an ES module (enables `import.meta` and module lexing).
        is_module: bool,
    },
}

/// Deferred body stored on an uncompiled inner function prototype.
#[derive(Debug, Clone)]
pub struct LazyFunctionBody {
    /// Optional function name for debugging/errors.
    pub name: Option<String>,
    /// Deferred representation of parameters and body.
    pub repr: LazyBodyRepr,
    /// Whether this function uses lexical `this` (arrow function).
    pub is_arrow: bool,
    /// Whether this function executes in ECMAScript strict mode.
    pub is_strict: bool,
    /// Outer bindings reachable through the closure's captured context chain.
    pub captures: Vec<LazyCapture>,
}

/// Prefix of the slot that holds the instance brand of a derived class.
///
/// Several evaluations of such a class can install private members on one object. Members
/// of the current evaluation use the plain names. Those of the others carry a suffix.
pub(crate) const DERIVED_BRAND_PREFIX: &str = "\0brand_d_";
/// `InitPrivate` name prefix: makes the evaluation in `val` current on `obj`, and installs
/// its brand if `obj` has none of its members yet.
pub(crate) const PRIVATE_CLAIM_PREFIX: &str = "\0own:";
/// `InitPrivate` name prefix: makes the evaluation in `val` current on `obj` if `obj` has
/// members of it.
pub(crate) const PRIVATE_SELECT_PREFIX: &str = "\0use:";
/// Like [`PRIVATE_SELECT_PREFIX`], but throws a `TypeError` if `obj` has no such members.
/// The name ends with `\0` and the accessed private name as written.
pub(crate) const PRIVATE_REQUIRE_PREFIX: &str = "\0req:";

/// Prefix on a `ThrowTypeError` constant for a failed non-derived private brand check.
pub(crate) const PRIVATE_ERR_PREFIX: &str = "\0priv:";

/// Returns the source-level private name without internal `\0<class_id>` / `\0<parked>` suffixes.
pub(crate) fn display_private_name(raw: &str) -> &str {
    raw.split('\0').next().unwrap_or(raw)
}

/// Formats a V8-compatible `TypeError` message for a failed private member access.
///
/// `spec` starts with a single-byte kind tag followed by the display name (field `#f` or class name):
/// - `'r'`: private field read
/// - `'w'`: private field write
/// - `'m'`: instance private method/accessor brand check
/// - `'s'`: static private method/accessor brand check
pub(crate) fn format_private_access_error(
    spec: &str,
    obj_is_null: bool,
    obj_is_undefined: bool,
) -> String {
    let mut chars = spec.chars();
    let Some(kind) = chars.next() else {
        return wrong_private_receiver("");
    };
    let name = display_private_name(chars.as_str());
    match kind {
        'r' => {
            if obj_is_null {
                format!("Cannot read properties of null (reading '{name}')")
            } else if obj_is_undefined {
                format!("Cannot read properties of undefined (reading '{name}')")
            } else {
                format!(
                    "Cannot read private member {name} from an object whose class did not declare it"
                )
            }
        }
        'w' => {
            if obj_is_null {
                format!("Cannot set properties of null (setting '{name}')")
            } else if obj_is_undefined {
                format!("Cannot set properties of undefined (setting '{name}')")
            } else {
                format!(
                    "Cannot write private member {name} to an object whose class did not declare it"
                )
            }
        }
        'm' => {
            if obj_is_null {
                format!("Cannot read properties of null (reading '{name}')")
            } else if obj_is_undefined {
                format!("Cannot read properties of undefined (reading '{name}')")
            } else {
                format!("Receiver must be an instance of class {name}")
            }
        }
        's' => format!("Receiver must be class {name}"),
        _ => wrong_private_receiver(spec),
    }
}

/// Message of the `TypeError` for access to private member `name` of another class.
pub(crate) fn wrong_private_receiver(name: &str) -> String {
    let name = display_private_name(name);
    format!("Cannot read private member {name} from an object whose class did not declare it")
}

/// Private name visible to direct `eval`.
#[derive(Debug, Clone)]
pub struct EvalPrivateName {
    /// Source name including the leading `#`.
    pub name: String,
    /// Private slot key unique to the declaring class.
    pub mangled: String,
    /// Binding holding the declaring class's brand token, if any.
    pub brand_binding: Option<String>,
    /// Private slot holding the brand token.
    pub brand_slot: String,
}

/// Object around a direct `eval` call whose properties are variables there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalScope {
    /// Next entry of the `with` scope stack.
    With,
    /// Variables that direct `eval` declared in a function. The context slot is `undefined`
    /// until there is one.
    Vars {
        /// Parent links to walk from the calling frame's lexical context.
        depth: u16,
        /// Slot index inside the target context.
        slot: u16,
    },
}

/// Bindings that the code of one direct `eval` call can reach.
#[derive(Debug, Clone, Default)]
pub struct EvalEnv {
    /// Binding used to resolve `super` and whether it is a static/home-object binding.
    pub super_ctx: Option<(String, bool)>,
    /// Private names in scope, innermost declaration only.
    pub private_names: Vec<EvalPrivateName>,
    /// Bindings visible at the call, relative to the calling frame's lexical context there.
    /// Innermost bindings only. Script globals are not listed.
    pub captures: Vec<LazyCapture>,
    /// Names in `captures` that `var` and `function` declarations of sloppy evaluated code
    /// refer to: the calling function's own variables and simple parameters.
    pub var_names: Vec<String>,
    /// `(depth, slot)` of the initialized flag and of `this` of the enclosing derived
    /// constructor, so `eval("super(...)")` updates them.
    pub derived_this: Option<[(u16, u16); 2]>,
    /// Objects around the call, outermost first.
    pub scopes: Vec<EvalScope>,
    /// Index in `scopes` of the variables that sloppy evaluated code declares. They are
    /// globals without it.
    pub var_scope: Option<u32>,
    /// Names of the bindings between the call and the scope that holds the variables of
    /// sloppy evaluated code. Its `var` declarations must not repeat them.
    pub conflict_names: Vec<String>,
}

/// `FunctionProto::call_flags`: function is declared `async`.
pub const CALL_FLAG_ASYNC: u32 = 1 << 0;
/// `FunctionProto::call_flags`: function is declared as a generator (`function*`).
pub const CALL_FLAG_GENERATOR: u32 = 1 << 1;
/// `FunctionProto::call_flags`: function uses lexical `this` (arrow function).
pub const CALL_FLAG_ARROW: u32 = 1 << 2;
/// `FunctionProto::call_flags`: function executes in ECMAScript strict mode.
pub const CALL_FLAG_STRICT: u32 = 1 << 3;
/// `FunctionProto::call_flags`: function is a class constructor (requires `new`).
pub const CALL_FLAG_CLASS_CTOR: u32 = 1 << 4;
/// `FunctionProto::call_flags`: function has a `...rest` parameter.
pub const CALL_FLAG_HAS_REST: u32 = 1 << 5;
/// `FunctionProto::call_flags`: function allocates an `arguments` object.
pub const CALL_FLAG_HAS_ARGUMENTS: u32 = 1 << 6;
/// `FunctionProto::call_flags`: function has a deferred lazy AST body.
pub const CALL_FLAG_LAZY: u32 = 1 << 7;
/// `FunctionProto::call_flags`: function contains at least one `OpCode::LoopBack`.
pub const CALL_FLAG_HAS_LOOP: u32 = 1 << 8;
/// `FunctionProto::call_flags`: function has been promoted to Tier-1 bytecode.
pub const CALL_FLAG_TIER1: u32 = 1 << 9;
/// `FunctionProto::call_flags`: function reads `new.target` directly, contains a
/// direct `eval`, or creates a child arrow closure that observes lexical `new.target`.
pub const CALL_FLAG_USES_NEW_TARGET: u32 = 1 << 10;
/// `FunctionProto::call_flags`: function contains `super(...)`, `BindSuperThis`, a
/// direct `eval` where `super()` is legal, or is a derived constructor body.
pub const CALL_FLAG_USES_SUPER_CALL: u32 = 1 << 11;
/// `FunctionProto::call_flags`: function contains `try`/`finally`/`with` opcodes.
pub const CALL_FLAG_HAS_TRY_OR_WITH: u32 = 1 << 12;
/// Set on every prototype compiled as part of an ES module so `import.meta` and
/// dynamic `import()` read the module URL from the closure's root `mod_ctx`.
pub const CALL_FLAG_MODULE: u32 = 1 << 13;
/// `FunctionProto::call_flags`: function is a non-constructor concise method or accessor.
pub const CALL_FLAG_NON_CONSTRUCTOR: u32 = 1 << 14;
/// `FunctionProto::call_flags`: function uses unescaped `arguments` via frame-arg opcodes.
pub const CALL_FLAG_UNESCAPED_ARGS: u32 = 1 << 15;
/// `FunctionProto::call_flags`: function contains enough natively-compiled
/// operations to benefit from Tier-2 (Cranelift) compilation.
pub const CALL_FLAG_BENEFITS_TIER2: u32 = 1 << 16;
/// `FunctionProto::call_flags`: retained bit matching `CALL_FLAG_HAS_LOOP` (all loops
/// including `for..in` participate uniformly in work-based compilation and OSR).
pub const CALL_FLAG_HAS_TIGHT_LOOP: u32 = 1 << 17;
/// Mask of `CALL_FLAG_*` bits computed from bytecode that `sync_call_flags` preserves.
const CALL_FLAG_CODE_MASK: u32 = CALL_FLAG_USES_NEW_TARGET
    | CALL_FLAG_USES_SUPER_CALL
    | CALL_FLAG_HAS_TRY_OR_WITH
    | CALL_FLAG_MODULE
    | CALL_FLAG_NON_CONSTRUCTOR
    | CALL_FLAG_UNESCAPED_ARGS;

/// Compact, allocation-free reference to the call site that invoked `eval` or `new Function`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EvalCallerInfo {
    pub(crate) proto_id: u32,
    pub(crate) pc: u32,
}

/// Builds a sorted table of byte offsets where each line in `src` starts.
///
/// Handles `\r\n`, `\n`, `\r`, `\u{2028}` (`E2 80 A8`), and `\u{2029}` (`E2 80 A9`).
pub(crate) fn build_line_starts(src: &str) -> Box<[u32]> {
    let bytes = src.as_bytes();
    let mut starts: Vec<u32> = Vec::with_capacity(bytes.len() / 32 + 1);
    starts.push(0);
    let mut i = 0usize;
    let len = bytes.len();
    while i < len {
        match bytes[i] {
            b'\n' => {
                i += 1;
                if let Ok(off) = u32::try_from(i) {
                    starts.push(off);
                }
            }
            b'\r' => {
                i += 1;
                if i < len && bytes[i] == b'\n' {
                    i += 1;
                }
                if let Ok(off) = u32::try_from(i) {
                    starts.push(off);
                }
            }
            0xE2 if i + 2 < len
                && bytes[i + 1] == 0x80
                && (bytes[i + 2] == 0xA8 || bytes[i + 2] == 0xA9) =>
            {
                i += 3;
                if let Ok(off) = u32::try_from(i) {
                    starts.push(off);
                }
            }
            _ => {
                i += 1;
            }
        }
    }
    starts.into_boxed_slice()
}

/// Source URL and 1-based starting line/column for a script or module.
#[derive(Debug, Clone)]
pub struct ScriptOrigin {
    /// Script URL or filename (empty for anonymous scripts).
    pub url: std::sync::Arc<str>,
    /// 1-based starting line number in the host document (default `1`).
    pub start_line: u32,
    /// 1-based starting UTF-16 column number on the first line (default `1`).
    pub start_column: u32,
    /// Optional V8-style eval origin header, e.g. `"eval at foo (app.js:10:5)"`.
    pub(crate) eval_origin: Option<std::sync::Arc<str>>,
    /// Optional lazy caller reference for `eval` / `new Function` origins.
    pub(crate) eval_caller: Option<EvalCallerInfo>,
    /// Shared lazily initialized line-start byte offsets for this script.
    line_starts: std::sync::Arc<std::sync::OnceLock<Box<[u32]>>>,
}

impl PartialEq for ScriptOrigin {
    fn eq(&self, other: &Self) -> bool {
        self.url == other.url
            && self.start_line == other.start_line
            && self.start_column == other.start_column
            && self.eval_origin == other.eval_origin
    }
}

impl Eq for ScriptOrigin {}

impl Default for ScriptOrigin {
    fn default() -> Self {
        Self {
            url: std::sync::Arc::from(""),
            start_line: 1,
            start_column: 1,
            eval_origin: None,
            eval_caller: None,
            line_starts: std::sync::Arc::new(std::sync::OnceLock::new()),
        }
    }
}

impl ScriptOrigin {
    /// Creates a [`ScriptOrigin`] for `url` starting at line `1`, column `1`.
    pub fn new(url: impl Into<std::sync::Arc<str>>) -> Self {
        Self {
            url: url.into(),
            start_line: 1,
            start_column: 1,
            eval_origin: None,
            eval_caller: None,
            line_starts: std::sync::Arc::new(std::sync::OnceLock::new()),
        }
    }

    /// Sets the 1-based starting line and UTF-16 column, clamping `0` to `1`.
    pub fn with_start(mut self, start_line: u32, start_column: u32) -> Self {
        self.start_line = start_line.max(1);
        self.start_column = start_column.max(1);
        self
    }

    /// Creates an eval origin pointing to `<anonymous>` with an optional caller header.
    #[allow(dead_code)]
    pub(crate) fn for_eval(eval_origin: Option<std::sync::Arc<str>>) -> Self {
        Self {
            url: std::sync::Arc::from("<anonymous>"),
            start_line: 1,
            start_column: 1,
            eval_origin,
            eval_caller: None,
            line_starts: std::sync::Arc::new(std::sync::OnceLock::new()),
        }
    }

    /// Creates an eval origin pointing to `<anonymous>` with a lazy caller reference.
    pub(crate) fn for_eval_caller(eval_caller: Option<EvalCallerInfo>) -> Self {
        Self {
            url: std::sync::Arc::from("<anonymous>"),
            start_line: 1,
            start_column: 1,
            eval_origin: None,
            eval_caller,
            line_starts: std::sync::Arc::new(std::sync::OnceLock::new()),
        }
    }

    /// Clones this origin with a new `eval_caller`, sharing the existing `line_starts` cache.
    pub(crate) fn with_eval_caller(&self, eval_caller: Option<EvalCallerInfo>) -> Self {
        Self {
            url: std::sync::Arc::clone(&self.url),
            start_line: self.start_line,
            start_column: self.start_column,
            eval_origin: self.eval_origin.clone(),
            eval_caller,
            line_starts: std::sync::Arc::clone(&self.line_starts),
        }
    }

    /// Returns the shared lazily initialized line-start byte offsets for `src`.
    #[inline]
    pub(crate) fn line_starts(&self, src: &str) -> &[u32] {
        self.line_starts.get_or_init(|| build_line_starts(src))
    }

    /// Returns the optional V8-style eval origin header, if this script came from `eval` or `Function`.
    pub fn eval_origin(&self) -> Option<&str> {
        self.eval_origin.as_deref()
    }
}

/// Compiled bytecode prototype for a script or function.
#[derive(Debug, Clone)]
pub struct FunctionProto {
    /// Optional function name for debugging/errors.
    pub name: Option<String>,
    /// Optional stack-trace-only inferred display name (e.g., `q.k`, `K.zed`, `a`).
    pub display_name: Option<String>,
    /// Number of named formal parameters (excluding rest).
    pub param_count: u16,
    /// Whether the final parameter is a `...rest` parameter.
    pub has_rest: bool,
    /// Total register frame size required.
    pub reg_count: u16,
    /// Whether this function is declared `async`.
    pub is_async: bool,
    /// Whether this function is declared as a generator (`function*`).
    pub is_generator: bool,
    /// Whether this function uses lexical `this` (arrow function).
    pub is_arrow: bool,
    /// Whether the body can read the enclosing `this` or `new.target`, computed once at
    /// compile time. `true` while the body is not compiled yet. Only arrows use it.
    pub observes_lexical_this: bool,
    /// Whether this function executes in ECMAScript strict mode.
    pub is_strict: bool,
    /// Whether this function is a class constructor (requires `new`).
    pub is_class_ctor: bool,
    /// Packed `CALL_FLAG_*` bits mirroring function-only call-path checks.
    pub call_flags: u32,
    /// Optional register holding the `arguments` array for non-arrow functions.
    pub arguments_reg: Option<u16>,
    /// Instruction stream.
    pub code: std::sync::Arc<Vec<OpCode>>,
    /// Constant pool.
    pub constants: std::sync::Arc<Vec<Constant>>,
    /// Realm property keys for string constants, parallel to `constants`.
    ///
    /// The VM fills this when it loads the prototype, so property and private-name
    /// opcodes never hash a name at run time. Empty until loaded.
    pub const_keys: std::sync::Arc<[Option<crate::atom::PropertyKey>]>,
    /// Inline property caches indexed by `ic_idx`.
    ics: Vec<IcSlot>,
    /// Pointer-stable live mirrors of prototype IC entries, indexed by `ic_idx`.
    pub live_proto_ics: Box<[crate::ic::LiveProtoIc]>,
    /// Call-site feedback inline caches indexed by `call_ic_idx`.
    pub call_ics: Vec<crate::ic::CallIc>,
    /// Tagged template site descriptors indexed by `OpCode::GetTemplateObject::idx`.
    pub template_sites: Vec<TemplateSite>,
    /// Current execution tier.
    pub tier: Tier,
    /// Hotness counter incremented on calls and loop back-edges.
    pub hotness: u32,
    /// Remaining ticks before the next tier/JIT compilation check (`0` = uninitialized,
    /// `1` = trigger on next tick, `u32::MAX` = disabled/done).
    pub compile_countdown: u32,
    /// Monotonic counter bumped whenever an inline cache on this prototype changes.
    pub ic_epoch: u32,
    /// Full-GC epoch at which this prototype's heap-handle inline caches were last swept/cleared.
    pub ic_gc_epoch: u32,
    /// Whether any inline cache on this prototype may contain weak heap handles.
    pub has_ic_handles: bool,
    /// Per-PC `GetIndex`/`SetIndex` receiver-kind bitmask (`IDX_FB_*`), lazily allocated.
    pub index_feedback: Vec<u16>,
    /// Lazily populated per-PC `instanceof` inline caches `(pc, ic)`.
    pub instanceof_ics: Vec<(u32, crate::ic::InstanceofIc)>,
    /// Lazily populated per-IC-index dictionary-read inline caches `(ic_idx, ic)`.
    pub dict_read_ics: Vec<(u32, crate::ic::DictReadIc)>,
    /// Lazily populated per-PC construct inline caches `(pc, ic)`.
    pub construct_ics: Vec<(u32, crate::ic::ConstructIc)>,
    /// Lazily populated per-call-IC-index bound-call metadata `(call_ic_idx, ic)`.
    pub bound_call_ics: Vec<(u16, crate::ic::BoundCallIc)>,
    /// Lazily populated per-IC-index `HostCollection` named-read caches `(ic_idx, ic)`.
    pub(crate) hc_named_ics: Vec<(u16, crate::ic::HcNamedIc)>,
    /// Whether this prototype contains at least one `OpCode::LoopBack` (populated at Tier-1 promotion).
    pub has_loop: bool,
    /// Deferred AST body awaiting first-call bytecode compilation.
    pub lazy_body: Option<Box<LazyFunctionBody>>,
    /// Whether direct `eval` inside this function allows `super.prop` / `super[key]`.
    pub eval_allow_super_property: bool,
    /// Whether direct `eval` inside this function allows `super(...)`.
    pub eval_allow_super_call: bool,
    /// Whether direct `eval` inside this function allows `new.target`.
    pub eval_allow_new_target: bool,
    /// Whether direct `eval` inside this function runs inside a class field initializer or `static` block.
    pub eval_in_class_field_init: bool,
    /// Environment of each direct `eval` call in `code`, as `(pc, env)` sorted by `pc`.
    pub eval_envs: Vec<(u32, std::sync::Arc<EvalEnv>)>,
    /// Exact source text for dynamic functions (`CreateDynamicFunction` `toString`).
    pub source_text: Option<Box<str>>,
    /// Shared script/module source text backing `source_start..source_end` for `toString`.
    pub source_arc: Option<std::sync::Arc<str>>,
    /// Start byte offset in `source_arc` for `Function.prototype.toString`.
    pub source_start: u32,
    /// End byte offset (exclusive) in `source_arc` for `Function.prototype.toString`.
    pub source_end: u32,
    /// Source origin (URL and 1-based starting line/column) for stack traces.
    pub script_origin: Option<std::sync::Arc<ScriptOrigin>>,
    /// Sorted `(pc, byte_offset)` pairs into `source_arc` (or `source_text`).
    pub pc_offsets: Box<[(u32, u32)]>,
    /// `(start_pc, end_pc, ctor_pc)` ranges for inlined instance-field initializers inside
    /// constructors (`ctor_pc == u32::MAX` uses `self.source_start`).
    pub field_init_pc_ranges: Box<[(u32, u32, u32)]>,
    /// Cached child `proto_id`s referenced by `OpCode::MakeClosure` in `code`.
    pub child_protos: Box<[u32]>,
    /// Pre-allocated NaN-boxed `JsValue` bits for `Constant::String` entries, parallel to `constants`.
    /// Empty until populated before Tier-2 compilation; `0` for non-string entries.
    pub const_str_bits: Vec<u64>,
}

pub(crate) static EMPTY_PROTO_CODE: std::sync::LazyLock<std::sync::Arc<Vec<OpCode>>> =
    std::sync::LazyLock::new(|| std::sync::Arc::new(Vec::new()));
pub(crate) static EMPTY_PROTO_CONSTANTS: std::sync::LazyLock<std::sync::Arc<Vec<Constant>>> =
    std::sync::LazyLock::new(|| std::sync::Arc::new(Vec::new()));

impl Default for FunctionProto {
    fn default() -> Self {
        Self {
            name: None,
            display_name: None,
            param_count: 0,
            has_rest: false,
            reg_count: 0,
            is_async: false,
            is_generator: false,
            is_arrow: false,
            observes_lexical_this: false,
            is_strict: false,
            is_class_ctor: false,
            call_flags: 0,
            arguments_reg: None,
            code: std::sync::Arc::clone(&EMPTY_PROTO_CODE),
            constants: std::sync::Arc::clone(&EMPTY_PROTO_CONSTANTS),
            const_keys: std::sync::Arc::from(Vec::new()),
            ics: Vec::new(),
            live_proto_ics: Box::new([]),
            call_ics: Vec::new(),
            template_sites: Vec::new(),
            tier: Tier::Tier0,
            hotness: 0,
            compile_countdown: 0,
            ic_epoch: 0,
            ic_gc_epoch: 0,
            has_ic_handles: false,
            index_feedback: Vec::new(),
            instanceof_ics: Vec::new(),
            dict_read_ics: Vec::new(),
            construct_ics: Vec::new(),
            bound_call_ics: Vec::new(),
            hc_named_ics: Vec::new(),
            has_loop: false,
            lazy_body: None,
            eval_allow_super_property: false,
            eval_allow_super_call: false,
            eval_allow_new_target: false,
            eval_in_class_field_init: false,
            eval_envs: Vec::new(),
            source_text: None,
            source_arc: None,
            source_start: 0,
            source_end: 0,
            script_origin: None,
            pc_offsets: Box::new([]),
            field_init_pc_ranges: Box::new([]),
            child_protos: Box::new([]),
            const_str_bits: Vec::new(),
        }
    }
}

impl FunctionProto {
    /// Recomputes `call_flags` from the prototype's current fields while
    /// preserving bytecode-derived flags (`CALL_FLAG_USES_NEW_TARGET`,
    /// `CALL_FLAG_USES_SUPER_CALL`, `CALL_FLAG_HAS_TRY_OR_WITH`).
    #[inline]
    pub fn sync_call_flags(&mut self) {
        let mut flags = self.call_flags & CALL_FLAG_CODE_MASK;
        if self.is_async {
            flags |= CALL_FLAG_ASYNC;
        }
        if self.is_generator {
            flags |= CALL_FLAG_GENERATOR;
        }
        if self.is_arrow {
            flags |= CALL_FLAG_ARROW;
        }
        if self.is_strict {
            flags |= CALL_FLAG_STRICT;
        }
        if self.is_class_ctor {
            flags |= CALL_FLAG_CLASS_CTOR;
        }
        if self.has_rest {
            flags |= CALL_FLAG_HAS_REST;
        }
        if self.arguments_reg.is_some() {
            flags |= CALL_FLAG_HAS_ARGUMENTS;
        }
        if self.lazy_body.is_some() {
            flags |= CALL_FLAG_LAZY;
        }
        if self.has_loop {
            flags |= CALL_FLAG_HAS_LOOP;
        }
        if self.tier == Tier::Tier1 {
            flags |= CALL_FLAG_TIER1;
        }
        let (_code_has_loop, benefits_tier2, has_tight_loop) =
            Self::compute_tier2_flags(&self.code);
        if benefits_tier2 {
            flags |= CALL_FLAG_BENEFITS_TIER2;
        }
        if has_tight_loop {
            flags |= CALL_FLAG_HAS_TIGHT_LOOP;
        }
        self.call_flags = flags;
    }

    /// Scans `code` once to compute `(has_loop, benefits_tier2, has_tight_loop)`.
    pub fn compute_tier2_flags(code: &[OpCode]) -> (bool, bool, bool) {
        let total = code.len();
        if total == 0 {
            return (false, false, false);
        }
        let mut has_loop = false;
        let mut native_ops = 0usize;
        let mut runtime_ops = 0usize;
        for op in code {
            match op {
                OpCode::LoopBack { .. } => has_loop = true,
                OpCode::ObjectKeys { .. } | OpCode::ForInHasKey { .. } => {
                    runtime_ops += 1;
                }
                OpCode::MakeClosure { .. }
                | OpCode::ArrayPush { .. }
                | OpCode::ObjectSpread { .. }
                | OpCode::ArraySpread { .. }
                | OpCode::New { .. }
                | OpCode::NewObject { .. }
                | OpCode::NewArray { .. }
                | OpCode::GetIterator { .. }
                | OpCode::IteratorNext { .. }
                | OpCode::CallSpread { .. }
                | OpCode::PushTry { .. }
                | OpCode::Throw { .. }
                | OpCode::DeleteProp { .. }
                | OpCode::In { .. }
                | OpCode::ToString { .. }
                | OpCode::ConcatN { .. } => {
                    runtime_ops += 1;
                }
                OpCode::Add { .. }
                | OpCode::AddInt { .. }
                | OpCode::IncLocal { .. }
                | OpCode::DecLocal { .. }
                | OpCode::Sub { .. }
                | OpCode::Mul { .. }
                | OpCode::Div { .. }
                | OpCode::Mod { .. }
                | OpCode::Pow { .. }
                | OpCode::BitAnd { .. }
                | OpCode::BitOr { .. }
                | OpCode::BitXor { .. }
                | OpCode::Shl { .. }
                | OpCode::Shr { .. }
                | OpCode::UShr { .. }
                | OpCode::EqEq { .. }
                | OpCode::BangEq { .. }
                | OpCode::StrictEq { .. }
                | OpCode::StrictNe { .. }
                | OpCode::Lt { .. }
                | OpCode::LessInt { .. }
                | OpCode::LtEq { .. }
                | OpCode::Gt { .. }
                | OpCode::GtEq { .. }
                | OpCode::GetPropIc { .. }
                | OpCode::SetPropIc { .. }
                | OpCode::GetIndex { .. }
                | OpCode::SetIndex { .. }
                | OpCode::Call { .. }
                | OpCode::CallMethod { .. } => {
                    native_ops += 1;
                }
                _ => {}
            }
        }
        let has_tight_loop = has_loop;
        let benefits = runtime_ops == 0
            || (has_loop && native_ops > runtime_ops)
            || !(runtime_ops.saturating_mul(3) >= total
                || (!has_loop
                    && runtime_ops.saturating_mul(4) >= total
                    && native_ops <= runtime_ops.saturating_mul(2)));
        (has_loop, benefits, has_tight_loop)
    }

    /// Returns the number of inline cache slots on this prototype.
    #[inline]
    pub fn ic_count(&self) -> usize {
        self.ics.len()
    }

    /// Returns `true` when this prototype has at least one inline cache slot.
    #[inline]
    pub fn has_ics(&self) -> bool {
        !self.ics.is_empty()
    }

    /// Returns an immutable reference to the compact inline cache slot at `idx`.
    #[inline]
    pub fn ic_slot(&self, idx: usize) -> Option<&IcSlot> {
        self.ics.get(idx)
    }

    /// Returns a mutable reference to the compact inline cache slot at `idx`.
    #[inline]
    pub fn ic_slot_mut(&mut self, idx: usize) -> Option<&mut IcSlot> {
        self.ics.get_mut(idx)
    }

    /// Returns the heap-allocated full cache at `idx`, if promoted.
    #[inline]
    pub fn ic(&self, idx: usize) -> Option<&crate::ic::PropertyIc> {
        self.ics.get(idx).and_then(IcSlot::as_full)
    }

    /// Promotes the slot at `idx` to a full heap-allocated cache if needed and returns it
    /// together with the newly allocated heap bytes (`size_of::<PropertyIc>()` if newly
    /// boxed, otherwise `0`).
    #[inline]
    pub fn ic_mut_with_delta(&mut self, idx: usize) -> Option<(&mut crate::ic::PropertyIc, usize)> {
        self.ics.get_mut(idx).map(IcSlot::as_full_mut_with_delta)
    }

    /// Promotes the slot at `idx` to a full heap-allocated cache if needed and returns it.
    #[inline]
    pub fn ic_mut(&mut self, idx: usize) -> Option<&mut crate::ic::PropertyIc> {
        self.ic_mut_with_delta(idx).map(|(ic, _)| ic)
    }

    /// Returns the slice of inline cache slots.
    #[inline]
    pub fn ics_slice(&self) -> &[IcSlot] {
        &self.ics
    }

    /// Returns a mutable slice of inline cache slots.
    #[inline]
    pub fn ics_slice_mut(&mut self) -> &mut [IcSlot] {
        &mut self.ics
    }

    /// Replaces this prototype's inline cache vector.
    #[inline]
    pub(crate) fn set_ics(&mut self, ics: Vec<IcSlot>) {
        self.ics = ics;
    }

    /// Moves `compiled`'s inline cache slots into `self`.
    #[inline]
    pub(crate) fn take_ics_from(&mut self, compiled: &mut FunctionProto) {
        self.ics = std::mem::take(&mut compiled.ics);
    }

    /// Lazily allocates `live_proto_ics` on first prototype IC entry.
    /// Once allocated, the backing slice is never resized or moved until `clear_dead`.
    /// Returns the number of newly allocated heap bytes (`0` if already allocated or empty).
    #[inline]
    pub(crate) fn ensure_live_proto_ics(&mut self) -> usize {
        if self.live_proto_ics.is_empty() && !self.ics.is_empty() {
            let slice = vec![crate::ic::LiveProtoIc::empty(); self.ics.len()].into_boxed_slice();
            let bytes = slice.len() * std::mem::size_of::<crate::ic::LiveProtoIc>();
            self.live_proto_ics = slice;
            return bytes;
        }
        0
    }

    /// Returns total heap bytes owned by inline cache slots and boxed `PropertyIc` entries.
    #[inline]
    pub fn ics_heap_bytes(&self) -> usize {
        let slots = self.ics.capacity() * std::mem::size_of::<IcSlot>();
        let boxes: usize = self.ics.iter().map(IcSlot::heap_bytes).sum();
        let live = self.live_proto_ics.len() * std::mem::size_of::<crate::ic::LiveProtoIc>();
        slots + boxes + live
    }

    /// Returns heap bytes held by inline property caches on this prototype.
    #[inline]
    pub(crate) fn ic_memory_bytes(&self) -> usize {
        self.ics_heap_bytes()
    }

    /// Returns total off-heap memory owned by this prototype's bytecode, constants, and caches.
    #[inline]
    pub(crate) fn external_memory_bytes(&self) -> usize {
        self.code.capacity() * std::mem::size_of::<OpCode>()
            + self.constants.capacity() * std::mem::size_of::<Constant>()
            + self.const_keys.len() * std::mem::size_of::<Option<crate::atom::PropertyKey>>()
            + self.ics_heap_bytes()
            + self.call_ics.capacity() * std::mem::size_of::<crate::ic::CallIc>()
            + self.index_feedback.capacity() * std::mem::size_of::<u16>()
            + self.instanceof_ics.capacity() * std::mem::size_of::<(u32, crate::ic::InstanceofIc)>()
            + self.dict_read_ics.capacity() * std::mem::size_of::<(u32, crate::ic::DictReadIc)>()
            + self.construct_ics.capacity() * std::mem::size_of::<(u32, crate::ic::ConstructIc)>()
            + self.bound_call_ics.capacity() * std::mem::size_of::<(u16, crate::ic::BoundCallIc)>()
            + self.hc_named_ics.capacity() * std::mem::size_of::<(u16, crate::ic::HcNamedIc)>()
            + self.pc_offsets.len() * std::mem::size_of::<(u32, u32)>()
    }

    /// Returns the cached bound-call metadata for `call_ic_idx`, if present.
    #[inline]
    pub fn bound_call_ic(&self, call_ic_idx: u16) -> Option<crate::ic::BoundCallIc> {
        self.bound_call_ics
            .iter()
            .find(|(idx, _)| *idx == call_ic_idx)
            .map(|(_, ic)| *ic)
    }

    /// Inserts or replaces the cached bound-call metadata for `call_ic_idx`.
    /// Returns the number of newly allocated heap bytes for `bound_call_ics`.
    pub fn set_bound_call_ic(&mut self, call_ic_idx: u16, entry: crate::ic::BoundCallIc) -> usize {
        if let Some((_, existing)) = self
            .bound_call_ics
            .iter_mut()
            .find(|(idx, _)| *idx == call_ic_idx)
        {
            *existing = entry;
            return 0;
        }
        let old_cap = self.bound_call_ics.capacity();
        self.bound_call_ics.push((call_ic_idx, entry));
        let new_cap = self.bound_call_ics.capacity();
        new_cap.saturating_sub(old_cap) * std::mem::size_of::<(u16, crate::ic::BoundCallIc)>()
    }

    /// Removes any cached bound-call metadata for `call_ic_idx`.
    pub fn clear_bound_call_ic(&mut self, call_ic_idx: u16) {
        self.bound_call_ics.retain(|(idx, _)| *idx != call_ic_idx);
    }

    /// Inserts or replaces the cached `HostCollection` named-read IC at `ic_idx`.
    /// Returns the byte capacity delta (positive when the backing `Vec` grew).
    #[cfg(feature = "jit")]
    pub(crate) fn record_hc_named_ic(&mut self, ic_idx: u16, entry: crate::ic::HcNamedIc) -> isize {
        if let Some((_, existing)) = self.hc_named_ics.iter_mut().find(|(idx, _)| *idx == ic_idx) {
            *existing = entry;
            return 0;
        }
        let old_cap = self.hc_named_ics.capacity();
        self.hc_named_ics.push((ic_idx, entry));
        let new_cap = self.hc_named_ics.capacity();
        (new_cap.saturating_sub(old_cap) * std::mem::size_of::<(u16, crate::ic::HcNamedIc)>())
            as isize
    }

    /// Removes any cached `HostCollection` named-read IC at `ic_idx`.
    #[cfg(feature = "jit")]
    pub(crate) fn remove_hc_named_ic(&mut self, ic_idx: u16) {
        self.hc_named_ics.retain(|(idx, _)| *idx != ic_idx);
    }

    /// Looks up a valid `HostCollection` named-read IC at `ic_idx`.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn lookup_hc_named_ic(&self, ic_idx: u16) -> Option<crate::ic::HcNamedIc> {
        let (_, entry) = self.hc_named_ics.iter().find(|(idx, _)| *idx == ic_idx)?;
        if let Some(g) = &entry.proto_cell
            && !g.is_valid()
        {
            return None;
        }
        Some(entry.clone())
    }

    /// Builds a minimal snapshot for background JIT compilation, sharing immutable `Arc` data
    /// and copying only the feedback fields read by Cranelift.
    #[cfg(feature = "jit")]
    pub fn snapshot_for_bg_jit(&self) -> Self {
        let ics_end = self
            .ics
            .iter()
            .rposition(|s| !s.is_empty())
            .map_or(0, |i| i + 1);
        let ics = if ics_end == 0 {
            Vec::new()
        } else {
            self.ics[..ics_end].to_vec()
        };
        let call_ics = if self.call_ics.is_empty() {
            Vec::new()
        } else {
            self.call_ics.clone()
        };
        let index_feedback = if self.index_feedback.is_empty() {
            Vec::new()
        } else {
            self.index_feedback.clone()
        };
        let instanceof_ics = if self.instanceof_ics.is_empty() {
            Vec::new()
        } else {
            self.instanceof_ics.clone()
        };
        let dict_read_ics = if self.dict_read_ics.is_empty() {
            Vec::new()
        } else {
            self.dict_read_ics.clone()
        };
        let construct_ics = if self.construct_ics.is_empty() {
            Vec::new()
        } else {
            self.construct_ics.clone()
        };
        let bound_call_ics = if self.bound_call_ics.is_empty() {
            Vec::new()
        } else {
            self.bound_call_ics.clone()
        };
        let hc_named_ics = if self.hc_named_ics.is_empty() {
            Vec::new()
        } else {
            self.hc_named_ics.clone()
        };
        Self {
            name: if crate::jit::cranelift::is_test_compile_panic_active() {
                self.name.clone()
            } else {
                None
            },
            display_name: self.display_name.clone(),
            param_count: self.param_count,
            has_rest: self.has_rest,
            reg_count: self.reg_count,
            is_async: self.is_async,
            is_generator: self.is_generator,
            is_arrow: self.is_arrow,
            observes_lexical_this: self.observes_lexical_this,
            is_strict: self.is_strict,
            is_class_ctor: self.is_class_ctor,
            arguments_reg: self.arguments_reg,
            code: std::sync::Arc::clone(&self.code),
            constants: std::sync::Arc::clone(&self.constants),
            const_keys: std::sync::Arc::clone(&self.const_keys),
            ics,
            live_proto_ics: Box::new([]),
            call_ics,
            template_sites: Vec::new(),
            field_init_pc_ranges: Box::default(),
            tier: self.tier,
            hotness: self.hotness,
            compile_countdown: 0,
            ic_epoch: self.ic_epoch,
            ic_gc_epoch: self.ic_gc_epoch,
            has_ic_handles: self.has_ic_handles,
            index_feedback,
            instanceof_ics,
            dict_read_ics,
            construct_ics,
            bound_call_ics,
            hc_named_ics,
            has_loop: self.has_loop,
            call_flags: self.call_flags & !CALL_FLAG_LAZY,
            lazy_body: None,
            eval_allow_super_property: self.eval_allow_super_property,
            eval_allow_super_call: self.eval_allow_super_call,
            eval_allow_new_target: self.eval_allow_new_target,
            eval_in_class_field_init: self.eval_in_class_field_init,
            eval_envs: Vec::new(),
            source_text: self.source_text.clone(),
            source_arc: self.source_arc.clone(),
            source_start: 0,
            source_end: 0,
            script_origin: self.script_origin.clone(),
            pc_offsets: self.pc_offsets.clone(),
            child_protos: Box::new([]),
            const_str_bits: self.const_str_bits.clone(),
        }
    }

    /// Appends a full `PropertyIc` slot for unit tests.
    #[cfg(all(test, feature = "jit"))]
    pub(crate) fn push_ic_for_test(&mut self, ic: crate::ic::PropertyIc) {
        self.ics.push(IcSlot::Full(Box::new(ic)));
    }

    /// Records an `IDX_FB_*` receiver-kind bit at `pc`.
    /// Returns `(changed, added_heap_bytes)`.
    pub fn record_index_feedback(&mut self, pc: usize, bit: u16) -> (bool, usize) {
        if pc >= self.code.len() {
            return (false, 0);
        }
        let mut added_bytes = 0;
        if self.index_feedback.len() < self.code.len() {
            let old_cap = self.index_feedback.capacity();
            self.index_feedback
                .reserve_exact(self.code.len() - self.index_feedback.len());
            self.index_feedback.resize(self.code.len(), 0);
            let new_cap = self.index_feedback.capacity();
            added_bytes = new_cap.saturating_sub(old_cap) * std::mem::size_of::<u16>();
        }
        let prev = self.index_feedback[pc];
        let next = prev | bit;
        if next != prev {
            self.index_feedback[pc] = next;
            self.ic_epoch = self.ic_epoch.wrapping_add(1);
            return (true, added_bytes);
        }
        (false, added_bytes)
    }

    /// Looks up the `instanceof` inline cache for bytecode index `pc`.
    #[inline]
    pub fn instanceof_ic(&self, pc: u32) -> Option<&crate::ic::InstanceofIc> {
        self.instanceof_ics
            .iter()
            .find(|(p, _)| *p == pc)
            .map(|(_, ic)| ic)
    }

    /// Records an `InstanceofIcEntry` at `pc`.
    /// Returns `(changed, added_heap_bytes)`.
    pub fn record_instanceof_ic(
        &mut self,
        pc: u32,
        entry: crate::ic::InstanceofIcEntry,
    ) -> (bool, usize) {
        if let Some((_, ic)) = self.instanceof_ics.iter_mut().find(|(p, _)| *p == pc) {
            let changed = ic.record(entry);
            if changed {
                self.ic_epoch = self.ic_epoch.wrapping_add(1);
            }
            return (changed, 0);
        }
        let old_cap = self.instanceof_ics.capacity();
        let mut ic = crate::ic::InstanceofIc::EMPTY;
        ic.record(entry);
        self.instanceof_ics.push((pc, ic));
        let new_cap = self.instanceof_ics.capacity();
        let added =
            new_cap.saturating_sub(old_cap) * std::mem::size_of::<(u32, crate::ic::InstanceofIc)>();
        self.ic_epoch = self.ic_epoch.wrapping_add(1);
        (true, added)
    }

    /// Looks up the construct inline cache for bytecode index `pc`.
    #[inline]
    pub fn construct_ic(&self, pc: u32) -> Option<&crate::ic::ConstructIc> {
        self.construct_ics
            .iter()
            .find(|(p, _)| *p == pc)
            .map(|(_, ic)| ic)
    }

    /// Records a [`crate::ic::ConstructIc`] target at `pc`.
    /// Returns `(changed, added_heap_bytes)`.
    pub fn record_construct_ic(
        &mut self,
        pc: u32,
        (callee_bits, prototype_bits): (u64, u64),
        proto_id: u32,
        initial_shape: crate::shape::ShapeId,
        cell: crate::vm::ValidityCellGuard,
        is_derived: bool,
    ) -> (bool, usize) {
        if let Some((_, ic)) = self.construct_ics.iter_mut().find(|(p, _)| *p == pc) {
            let changed = ic.record(
                callee_bits,
                proto_id,
                prototype_bits,
                initial_shape,
                cell,
                is_derived,
            );
            if changed {
                self.ic_epoch = self.ic_epoch.wrapping_add(1);
            }
            return (changed, 0);
        }
        let old_cap = self.construct_ics.capacity();
        let mut ic = crate::ic::ConstructIc::EMPTY;
        ic.record(
            callee_bits,
            proto_id,
            prototype_bits,
            initial_shape,
            cell,
            is_derived,
        );
        self.construct_ics.push((pc, ic));
        let new_cap = self.construct_ics.capacity();
        let added =
            new_cap.saturating_sub(old_cap) * std::mem::size_of::<(u32, crate::ic::ConstructIc)>();
        self.ic_epoch = self.ic_epoch.wrapping_add(1);
        (true, added)
    }

    /// Observes a constructed instance's final slot count for `pc` / `callee_bits`.
    pub fn observe_construct_slot_count(
        &mut self,
        pc: u32,
        callee_bits: u64,
        slot_count: usize,
    ) -> bool {
        if let Some((_, ic)) = self.construct_ics.iter_mut().find(|(p, _)| *p == pc)
            && ic.callee_bits == callee_bits
        {
            let grew = ic.observe_slot_count(slot_count);
            if grew {
                self.ic_epoch = self.ic_epoch.wrapping_add(1);
            }
            return grew;
        }
        false
    }

    /// Clears the construct inline cache at `pc` if present.
    pub fn clear_construct_ic(&mut self, pc: u32) -> bool {
        if let Some((_, ic)) = self.construct_ics.iter_mut().find(|(p, _)| *p == pc)
            && ic.is_valid()
        {
            ic.clear();
            self.ic_epoch = self.ic_epoch.wrapping_add(1);
            return true;
        }
        false
    }
    /// Looks up the dictionary-read inline cache for property IC index `ic_idx`.
    #[inline]
    pub fn dict_read_ic(&self, ic_idx: u32) -> Option<&crate::ic::DictReadIc> {
        self.dict_read_ics
            .iter()
            .find(|(idx, _)| *idx == ic_idx)
            .map(|(_, ic)| ic)
    }

    /// Records a [`crate::ic::DictReadIc`] at `ic_idx`.
    /// Returns `(changed, added_heap_bytes)`.
    pub fn record_dict_read_ic(
        &mut self,
        ic_idx: u32,
        entry: crate::ic::DictReadIc,
    ) -> (bool, usize) {
        if let Some((_, ic)) = self
            .dict_read_ics
            .iter_mut()
            .find(|(idx, _)| *idx == ic_idx)
        {
            if *ic == entry {
                return (false, 0);
            }
            *ic = entry;
            self.ic_epoch = self.ic_epoch.wrapping_add(1);
            return (true, 0);
        }
        let old_cap = self.dict_read_ics.capacity();
        self.dict_read_ics.push((ic_idx, entry));
        let new_cap = self.dict_read_ics.capacity();
        let added =
            new_cap.saturating_sub(old_cap) * std::mem::size_of::<(u32, crate::ic::DictReadIc)>();
        self.ic_epoch = self.ic_epoch.wrapping_add(1);
        (true, added)
    }

    /// Computes [`FunctionProto::observes_lexical_this`] for a compiled body.
    pub(crate) fn code_observes_lexical_this(code: &[OpCode]) -> bool {
        code.iter().any(|op| {
            matches!(
                op,
                OpCode::LoadThis { .. }
                    | OpCode::LoadNewTarget { .. }
                    | OpCode::BindSuperThis { .. }
                    | OpCode::MakeClosure { .. }
                    | OpCode::SuperCall { .. }
                    | OpCode::SuperCallSpread { .. }
                    | OpCode::SuperCallForward { .. }
                    | OpCode::DirectCall { .. }
                    | OpCode::DirectCallSpread { .. }
            )
        })
    }

    /// Scans `code` once at compile time to compute [`CALL_FLAG_USES_NEW_TARGET`],
    /// [`CALL_FLAG_USES_SUPER_CALL`], and [`CALL_FLAG_HAS_TRY_OR_WITH`].
    pub(crate) fn compute_code_call_flags(
        code: &[OpCode],
        is_derived_ctor: bool,
        eval_allow_super_call: bool,
        mut child_uses_new_target: impl FnMut(u32) -> bool,
    ) -> u32 {
        let mut flags = 0u32;
        for op in code {
            match *op {
                OpCode::LoadNewTarget { .. } => {
                    flags |= CALL_FLAG_USES_NEW_TARGET;
                }
                OpCode::DirectCall { .. } | OpCode::DirectCallSpread { .. } => {
                    flags |= CALL_FLAG_USES_NEW_TARGET;
                    if eval_allow_super_call {
                        flags |= CALL_FLAG_USES_SUPER_CALL;
                    }
                }
                OpCode::MakeClosure { proto_id, .. } => {
                    if child_uses_new_target(proto_id) {
                        flags |= CALL_FLAG_USES_NEW_TARGET;
                    }
                }
                OpCode::SuperCall { .. }
                | OpCode::SuperCallSpread { .. }
                | OpCode::BindSuperThis { .. } => {
                    flags |= CALL_FLAG_USES_SUPER_CALL;
                }
                OpCode::SuperCallForward { .. } => {
                    flags |= CALL_FLAG_USES_SUPER_CALL | CALL_FLAG_UNESCAPED_ARGS;
                }
                OpCode::PushTry { .. }
                | OpCode::PopTry
                | OpCode::EndFinally { .. }
                | OpCode::PushWith { .. }
                | OpCode::PopWith => {
                    flags |= CALL_FLAG_HAS_TRY_OR_WITH;
                }
                _ => {}
            }
        }
        if is_derived_ctor {
            flags |= CALL_FLAG_USES_SUPER_CALL;
        }
        flags
    }

    /// Returns `true` when this prototype has been hollowed out by GC reclamation.
    #[inline]
    pub fn is_dead(&self) -> bool {
        self.code.is_empty()
            && self.constants.is_empty()
            && self.lazy_body.is_none()
            && self.ics.is_empty()
            && self.template_sites.is_empty()
    }

    /// Releases bytecode, constants, ICs, template sites, and deferred AST owned by an
    /// unreachable prototype while preserving its slot index in `Vm::protos`.
    pub fn clear_dead(&mut self) {
        self.name = None;
        self.code = std::sync::Arc::clone(&EMPTY_PROTO_CODE);
        self.constants = std::sync::Arc::clone(&EMPTY_PROTO_CONSTANTS);
        self.const_keys = std::sync::Arc::from(Vec::new());
        self.ics = Vec::new();
        self.live_proto_ics = Box::new([]);
        self.call_ics = Vec::new();
        self.template_sites = Vec::new();
        self.bound_call_ics = Vec::new();
        self.index_feedback = Vec::new();
        self.lazy_body = None;
        self.call_flags &= !CALL_FLAG_LAZY;
        self.eval_envs = Vec::new();
        self.ic_gc_epoch = 0;
        self.has_ic_handles = false;
        self.compile_countdown = 0;
        self.source_text = None;
        self.source_arc = None;
        self.source_start = 0;
        self.source_end = 0;
        self.pc_offsets = Box::new([]);
        self.field_init_pc_ranges = Box::new([]);
        self.script_origin = None;
        self.child_protos = Box::new([]);
        self.const_str_bits = Vec::new();
    }

    /// Returns the exact source slice for `Function.prototype.toString`, if available.
    #[inline]
    pub fn source_slice(&self) -> Option<&str> {
        if self.source_end > self.source_start {
            self.source_arc
                .as_deref()
                .and_then(|s| s.get(self.source_start as usize..self.source_end as usize))
        } else {
            None
        }
    }

    /// Computes the exact active try-handler stack at every reachable PC using a CFG worklist.
    ///
    /// Returns `None` if `try` operations cannot be omitted safely in JIT code (e.g., generator/
    /// async functions, functions with no `PushTry`, functions with context/`with`/direct-`eval`
    /// ops, unbalanced `PopTry`, out-of-bounds targets, or conflicting try stacks at a merge).
    fn compute_jit_try_stacks(&self) -> Option<Vec<Option<TryStack>>> {
        if self.is_generator
            || self.is_async
            || (self.call_flags & CALL_FLAG_HAS_TRY_OR_WITH) == 0
            || self.code.is_empty()
        {
            return None;
        }
        let mut has_push_try = false;
        for op in self.code.iter() {
            match *op {
                OpCode::PushTry { .. } => has_push_try = true,
                OpCode::PushContext { .. }
                | OpCode::PopContext
                | OpCode::CopyContext
                | OpCode::PushWith { .. }
                | OpCode::DirectCall { .. }
                | OpCode::DirectCallSpread { .. } => return None,
                _ => {}
            }
        }
        if !has_push_try {
            return None;
        }

        let len = self.code.len();
        let mut stacks: Vec<Option<Vec<(u32, u16, u32)>>> = vec![None; len];
        stacks[0] = Some(Vec::new());
        let mut worklist = vec![0usize];

        let propagate = |dst: u32,
                         next_stack: Vec<(u32, u16, u32)>,
                         stacks: &mut [Option<TryStack>],
                         worklist: &mut Vec<usize>|
         -> bool {
            let idx = dst as usize;
            if idx >= len {
                return false;
            }
            match &stacks[idx] {
                None => {
                    stacks[idx] = Some(next_stack);
                    worklist.push(idx);
                    true
                }
                Some(existing) => existing == &next_stack,
            }
        };

        while let Some(pc) = worklist.pop() {
            let Some(stack) = stacks[pc].clone() else {
                continue;
            };
            let op = self.code[pc];

            // Propagate exception edges for any instruction executed under an active handler.
            if let Some(&(catch_target, _catch_reg, finally_target)) = stack.last() {
                if catch_target != u32::MAX {
                    let mut catch_stack = stack[..stack.len() - 1].to_vec();
                    if finally_target != u32::MAX {
                        catch_stack.push((u32::MAX, 0, finally_target));
                    }
                    if !propagate(catch_target, catch_stack, &mut stacks, &mut worklist) {
                        return None;
                    }
                }
                if finally_target != u32::MAX {
                    let fin_stack = stack[..stack.len() - 1].to_vec();
                    if !propagate(finally_target, fin_stack, &mut stacks, &mut worklist) {
                        return None;
                    }
                }
            }

            let next_pc = pc.saturating_add(1);
            match op {
                OpCode::PushTry {
                    catch_target,
                    catch_reg,
                    finally_target,
                } => {
                    if next_pc < len {
                        let mut pushed = stack;
                        pushed.push((catch_target, catch_reg, finally_target));
                        if !propagate(next_pc as u32, pushed, &mut stacks, &mut worklist) {
                            return None;
                        }
                    }
                }
                OpCode::PopTry => {
                    if stack.is_empty() {
                        return None;
                    }
                    if next_pc < len {
                        let mut popped = stack;
                        popped.pop();
                        if !propagate(next_pc as u32, popped, &mut stacks, &mut worklist) {
                            return None;
                        }
                    }
                }
                OpCode::Jump { target } | OpCode::LoopBack { target } => {
                    if !propagate(target, stack, &mut stacks, &mut worklist) {
                        return None;
                    }
                }
                OpCode::JumpIfFalse { target, .. }
                | OpCode::JumpIfTrue { target, .. }
                | OpCode::JumpIfNullish { target, .. }
                | OpCode::JumpIfUndef { target, .. } => {
                    if !propagate(target, stack.clone(), &mut stacks, &mut worklist) {
                        return None;
                    }
                    if next_pc < len
                        && !propagate(next_pc as u32, stack, &mut stacks, &mut worklist)
                    {
                        return None;
                    }
                }
                OpCode::Return { .. } | OpCode::Throw { .. } | OpCode::ThrowTypeError { .. } => {}
                _ => {
                    if next_pc < len
                        && !propagate(next_pc as u32, stack, &mut stacks, &mut worklist)
                    {
                        return None;
                    }
                }
            }
        }

        Some(stacks)
    }

    /// Returns `true` when Tier-2 JIT code may omit runtime `PushTry`/`PopTry` calls and
    /// materialize `frame.try_stack` lazily on cold `Error`/`Bailout`/`FuelExhausted` exits.
    pub fn can_omit_jit_try(&self) -> bool {
        self.compute_jit_try_stacks().is_some()
    }

    /// Computes a static table of contiguous [`TryRange`] entries when [`Self::can_omit_jit_try`]
    /// holds.
    pub fn compute_try_table(&self) -> Option<Vec<TryRange>> {
        let stacks = self.compute_jit_try_stacks()?;
        let mut ranges = Vec::new();
        let mut active: Vec<TryRange> = Vec::new();
        for (pc, stack_opt) in stacks.into_iter().enumerate() {
            let pc_u32 = pc as u32;
            let cur = stack_opt.unwrap_or_default();
            let mut common = 0usize;
            while common < active.len()
                && common < cur.len()
                && (
                    active[common].catch_target,
                    active[common].catch_reg,
                    active[common].finally_target,
                ) == cur[common]
            {
                common += 1;
            }
            while active.len() > common {
                if let Some(mut finished) = active.pop() {
                    finished.end_pc = pc_u32;
                    if finished.end_pc > finished.start_pc {
                        ranges.push(finished);
                    }
                }
            }
            for &(catch_target, catch_reg, finally_target) in &cur[common..] {
                active.push(TryRange {
                    start_pc: pc_u32,
                    end_pc: pc_u32,
                    catch_target,
                    catch_reg,
                    finally_target,
                });
            }
        }
        let end = self.code.len() as u32;
        for mut finished in active.drain(..) {
            finished.end_pc = end;
            if finished.end_pc > finished.start_pc {
                ranges.push(finished);
            }
        }
        Some(ranges)
    }

    /// Returns the outermost-to-innermost active [`TryRange`] stack immediately before executing
    /// `self.code[pc]`, or `None` if `try` omission is not valid for this prototype.
    pub fn try_stack_at_pc(&self, pc: u32) -> Option<Vec<TryRange>> {
        let stacks = self.compute_jit_try_stacks()?;
        let stack = stacks.get(pc as usize)?.as_ref()?;
        Some(
            stack
                .iter()
                .map(|&(catch_target, catch_reg, finally_target)| TryRange {
                    start_pc: pc,
                    end_pc: pc.saturating_add(1),
                    catch_target,
                    catch_reg,
                    finally_target,
                })
                .collect(),
        )
    }

    /// Returns the source byte offset associated with bytecode index `pc`, if recorded.
    #[inline]
    pub fn byte_offset_for_pc(&self, pc: u32) -> Option<u32> {
        let idx = self.pc_offsets.partition_point(|&(p, _)| p <= pc);
        idx.checked_sub(1).map(|i| self.pc_offsets[i].1)
    }

    /// Returns `Some(ctor_pc)` when `pc` falls inside an inlined instance-field initializer
    /// region (`ctor_pc == u32::MAX` means use `self.source_start`).
    #[inline]
    pub fn field_init_ctor_pc(&self, pc: u32) -> Option<u32> {
        self.field_init_pc_ranges
            .iter()
            .find(|&&(start, end, _)| start <= pc && pc < end)
            .map(|&(_, _, ctor_pc)| ctor_pc)
    }

    /// Resolves bytecode index `pc` to a 1-based `(line, utf16_col)` position in the script source.
    ///
    /// Computes line/column lazily from `source_arc` (or `source_text`), `pc_offsets`, and
    /// `script_origin`'s starting line/column. Handles `\r\n`, `\n`, `\r`, `\u{2028}`, and
    /// `\u{2029}` as line terminators, counting columns in UTF-16 code units.
    pub fn resolve_line_col(&self, pc: u32) -> Option<(u32, u32)> {
        let offset = self.byte_offset_for_pc(pc)?;
        self.resolve_offset_line_col(offset)
    }

    /// Resolves a source byte offset to a 1-based `(line, utf16_col)` position in the script source.
    pub fn resolve_offset_line_col(&self, offset: u32) -> Option<(u32, u32)> {
        let src = self.source_arc.as_deref().or(self.source_text.as_deref())?;
        let end = (offset as usize).min(src.len());
        let (start_line, start_col) = self
            .script_origin
            .as_deref()
            .map_or((1, 1), |o| (o.start_line.max(1), o.start_column.max(1)));
        let local_starts;
        let line_starts: &[u32] = if let Some(origin) = self.script_origin.as_deref() {
            origin.line_starts(src)
        } else {
            local_starts = build_line_starts(src);
            &local_starts
        };
        let line_idx = line_starts
            .partition_point(|&s| (s as usize) <= end)
            .saturating_sub(1);
        let line_start = (line_starts[line_idx] as usize).min(end);
        let line_slice = &src[line_start..end];
        let col_units: u32 = if line_slice.is_ascii() {
            line_slice.len() as u32
        } else {
            line_slice.encode_utf16().count() as u32
        };
        let line = start_line.saturating_add(line_idx as u32);
        let col = if line_idx == 0 {
            start_col.saturating_add(col_units)
        } else {
            1u32.saturating_add(col_units)
        };
        Some((line, col))
    }

    /// Attaches a shared [`ScriptOrigin`] to every prototype that does not already have one.
    pub fn attach_origin(protos: &mut [Self], origin: &std::sync::Arc<ScriptOrigin>) {
        for proto in protos {
            if proto.script_origin.is_none() {
                proto.script_origin = Some(std::sync::Arc::clone(origin));
            }
        }
    }

    /// Attaches a shared script source `Arc` to every prototype with a recorded source span
    /// or recorded PC byte offsets.
    pub fn attach_source_arc(protos: &mut [Self], source: &std::sync::Arc<str>) {
        for proto in protos {
            let needs_source = proto.source_end > proto.source_start
                || !proto.pc_offsets.is_empty()
                || proto
                    .lazy_body
                    .as_deref()
                    .is_some_and(|b| matches!(b.repr, LazyBodyRepr::Source { .. }));
            if needs_source && proto.source_arc.is_none() {
                proto.source_arc = Some(std::sync::Arc::clone(source));
            }
        }
    }

    /// Recomputes `child_protos` from `OpCode::MakeClosure` instructions in `code`.
    pub fn refresh_child_protos(&mut self) {
        let mut children = Vec::new();
        for op in self.code.iter() {
            if let OpCode::MakeClosure { proto_id, .. } = *op {
                children.push(proto_id);
            }
        }
        self.child_protos = children.into_boxed_slice();
    }

    /// Clears all weak heap-handle inline cache entries on this prototype and updates
    /// `ic_gc_epoch` to `new_gc_epoch`. Own-property shape-to-slot caches and `JsProto`
    /// call targets are preserved. Returns `true` if any entry was cleared.
    pub fn clear_heap_handle_ics(&mut self, new_gc_epoch: u32) -> bool {
        if !self.has_ic_handles {
            self.ic_gc_epoch = new_gc_epoch;
            return false;
        }
        let mut cleared = false;
        for ic_idx in 0..self.ics.len() {
            let cleared_proto = match self.ics.get_mut(ic_idx) {
                Some(IcSlot::Full(ic)) => {
                    let mut c = false;
                    if ic.proto_count() > 0 || ic.setter_count() > 0 {
                        ic.clear_proto();
                        c = true;
                    }
                    if ic.transition_count() > 0 {
                        ic.clear_transitions();
                        c = true;
                    }
                    c
                }
                _ => false,
            };
            if cleared_proto {
                if let Some(live) = self.live_proto_ics.get_mut(ic_idx) {
                    *live = crate::ic::LiveProtoIc::empty();
                }
                cleared = true;
            } else if let Some(live) = self.live_proto_ics.get_mut(ic_idx)
                && live.getter_bits != 0
            {
                *live = crate::ic::LiveProtoIc::empty();
                cleared = true;
            }
        }
        for call_ic in &mut self.call_ics {
            if matches!(
                call_ic.target,
                crate::ic::CallTarget::HostMethod { .. }
                    | crate::ic::CallTarget::FastHost { .. }
                    | crate::ic::CallTarget::BoundFn { .. }
            ) {
                call_ic.target = crate::ic::CallTarget::Uninitialized;
                cleared = true;
            }
        }
        if !self.bound_call_ics.is_empty() {
            self.bound_call_ics.clear();
            cleared = true;
        }
        if !self.hc_named_ics.is_empty() {
            self.hc_named_ics.clear();
            cleared = true;
        }
        for (_, ic) in &mut self.instanceof_ics {
            if ic.count != 0 {
                ic.clear();
                cleared = true;
            }
        }
        for (_, ic) in &mut self.dict_read_ics {
            if ic.is_valid() {
                ic.clear();
                cleared = true;
            }
        }
        for (_, ic) in &mut self.construct_ics {
            if ic.callee_bits != 0 || ic.prototype_bits != 0 {
                ic.clear_weak_handles();
                if !ic.has_proto_target() || ic.is_derived {
                    ic.clear();
                }
                cleared = true;
            }
        }
        self.has_ic_handles = false;
        self.ic_gc_epoch = new_gc_epoch;
        if cleared {
            self.ic_epoch = self.ic_epoch.wrapping_add(1);
        }
        cleared
    }

    /// Appends every weak heap [`crate::value::Handle`] embedded in this prototype's
    /// inline caches to `out` so background JIT jobs can pin them as GC roots.
    pub fn collect_ic_handles(&self, out: &mut Vec<crate::value::Handle>) {
        for &bits in &self.const_str_bits {
            if bits != 0
                && let Some(h) = crate::value::JsValue::from_bits(bits).as_handle()
            {
                out.push(h);
            }
        }
        if !self.has_ic_handles {
            return;
        }
        for slot in self.ics.iter() {
            if let IcSlot::Full(ic) = slot {
                for entry in ic.proto_entries().iter().flatten() {
                    if let Some(h) = entry.expected_proto {
                        out.push(h);
                    }
                    if entry.holder_handle.index() != 0 {
                        out.push(entry.holder_handle);
                    }
                    if let Some(h) = entry.getter.and_then(|v| v.as_handle()) {
                        out.push(h);
                    }
                }
                for entry in ic.setter_entries().iter().flatten() {
                    if let Some(h) = entry.expected_proto {
                        out.push(h);
                    }
                    if let Some(h) = entry.setter.as_handle() {
                        out.push(h);
                    }
                }
                for entry in ic.transition_entries().iter().flatten() {
                    if let Some(h) = entry.proto {
                        out.push(h);
                    }
                }
            }
        }
        for call_ic in &self.call_ics {
            match call_ic.target {
                crate::ic::CallTarget::HostMethod { callee_bits, .. }
                | crate::ic::CallTarget::FastHost { callee_bits, .. }
                | crate::ic::CallTarget::BoundFn { callee_bits, .. } => {
                    if let Some(h) = crate::value::JsValue::from_bits(callee_bits).as_handle() {
                        out.push(h);
                    }
                }
                _ => {}
            }
        }
        for (_, bic) in &self.bound_call_ics {
            for bits in [bic.callee_bits, bic.target_bits, bic.bound_this_bits] {
                if let Some(h) = crate::value::JsValue::from_bits(bits).as_handle() {
                    out.push(h);
                }
            }
            for &bits in &bic.bound_args[..bic.bound_argc.min(4) as usize] {
                if let Some(h) = crate::value::JsValue::from_bits(bits).as_handle() {
                    out.push(h);
                }
            }
        }
        for (_, ic) in &self.dict_read_ics {
            if ic.is_valid()
                && let Some(h) = crate::value::JsValue::from_bits(ic.obj_bits).as_handle()
            {
                out.push(h);
            }
        }
        for (_, ic) in &self.construct_ics {
            for bits in [ic.callee_bits, ic.prototype_bits] {
                if let Some(h) = crate::value::JsValue::from_bits(bits).as_handle() {
                    out.push(h);
                }
            }
        }
        for (_, ic) in &self.instanceof_ics {
            for entry in ic.entries[..ic.count.min(crate::ic::MAX_POLY_ENTRIES as u8) as usize]
                .iter()
                .flatten()
            {
                if let Some(h) = entry.receiver_proto {
                    out.push(h);
                }
                if let Some(h) = crate::value::JsValue::from_bits(entry.ctor_bits).as_handle() {
                    out.push(h);
                }
            }
        }
    }
}
