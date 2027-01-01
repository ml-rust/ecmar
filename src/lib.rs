//! Run JavaScript in a Rust application.
//!
//! ecmar implements JavaScript, the language defined by ECMAScript.
//! The application provides services such as file access and page layout.
//!
//! Start with a [`Realm`]. Each realm owns its globals and heap. Use
//! [`Realm::register_host_fn`] to expose Rust callbacks and [`Realm::drain_microtasks`]
//! to run pending Promise jobs at a host checkpoint.
//!
//! ```
//! use ecmar::{EcmaResult, Realm};
//!
//! fn main() -> EcmaResult<()> {
//!     let mut realm = Realm::new()?;
//!     realm.eval("const point = { x: 41 }")?;
//!     let answer = realm.eval("point.x + 1")?;
//!     assert_eq!(realm.format_value(answer), "42");
//!     Ok(())
//! }
//! ```
//!
//! Use [`JsValue::as_number`] for calculations and [`Realm::format_value`] for display.
//! Install a [`ModuleLoader`] when your scripts need to import other files.
//!
//! # GC rooting
//!
//! [`JsValue`] handles are GC-managed and are **not** automatically rooted when stored in
//! Rust locals across JS calls or allocations. Embedders must keep live values rooted by:
//!
//! - passing temporary locals to [`Vm::with_gc_roots`] across a call or allocation,
//! - attaching long-lived references via [`Vm::alloc_host_method_rooted`] /
//!   [`Realm::alloc_host_method_rooted`] or host object properties, or
//! - storing them in a JS object or array reachable from globals.
//!
//! [`VmConfig`] lets you budget work and limit tracked heap allocations. These limits
//! do not isolate untrusted code. The optional `jit` feature adds Cranelift
//! native compilation to the bytecode runtime.

#![doc(
    html_logo_url = "https://raw.githubusercontent.com/ml-rust/ecmar/main/docs/assets/icons/ecmar.svg",
    html_favicon_url = "https://raw.githubusercontent.com/ml-rust/ecmar/main/docs/assets/icons/favicon.ico"
)]
#![deny(unsafe_code)]

pub mod ast;
pub mod atom;
pub mod bigint;
pub mod builtins;
pub mod bytecode;
pub mod compiler;
pub mod error;
pub mod fxhash;
pub mod gc;
pub mod heap;
pub mod ic;
#[cfg(feature = "jit")]
pub mod jit;
pub mod lexer;
pub mod modules;
pub mod name;
pub mod parser;
pub mod property;
pub mod runtime;
pub mod shape;
pub mod tier1;
pub mod value;
pub mod vm;

pub use atom::{Atom, AtomTable, PropertyKey};
pub use bytecode::ScriptOrigin;
pub use error::{EcmaError, EcmaResult, EvalPhase};
pub use heap::{
    DEFAULT_MAX_HEAP_BYTES, Heap, HeapObject, JsObject, NativeFnId, RetainEdge, RetainEdgeKind,
    format_retaining_path,
};
pub use ic::{IcEntry, IcSlot, IcState, IcStats, PropertyIc};
pub use modules::{ModuleLoader, ModuleSource};
pub use property::{
    HostCollection, HostData, PropertyAttributes, PropertyDescriptor, PropertyKind,
};
pub use runtime::Realm;
pub use shape::{Shape, ShapeId, ShapeTable, SlotAttrs};
pub use value::{Handle, HeapKind, JsValue};
pub use vm::{
    CompiledCodeKind, CompiledFnLifecycle, ConsoleEntry, ConsoleLevel, DEFAULT_MAX_CALL_DEPTH,
    FastGetterFn, FastGetterSpec, FastHostFn, FastHostSpec, HostDataFn, HostErrorFactory, HostFn,
    HostMethodFn, JitDetailStatsSnapshot, JitTierKind, KeyKind, KeyedAccessOp, MemoryBreakdown,
    Microtask, MinorGcProfile, OptFnCodeSize, OwnPropertySnapshot, PropAccessKind, PropMissStat,
    RealmId, ReplaceReason, StopHandle, UncompiledCallStat, Vm, VmConfig, VmStats,
};
