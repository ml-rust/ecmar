//! Standalone pure-Rust ECMAScript engine.
//!
//! Features NaN-boxed 64-bit values, hidden-class shape transitions with inline
//! property caches, a Tier-0 register bytecode VM, a Tier-1 hot-path optimizer
//! with specialized integer arithmetic and superinstruction fusion, a bounded
//! mark-sweep garbage collector, a FIFO Promise microtask queue, and
//! cooperative fuel preemption.

#![cfg_attr(not(feature = "jit"), forbid(unsafe_code))]
#![cfg_attr(feature = "jit", deny(unsafe_code))]

pub mod ast;
pub mod builtins;
pub mod bytecode;
pub mod compiler;
pub mod error;
pub mod fxhash;
pub mod heap;
pub mod ic;
#[cfg(feature = "jit")]
pub mod jit;
pub mod lexer;
pub mod modules;
pub mod parser;
pub mod property;
pub mod runtime;
pub mod shape;
pub mod tier1;
pub mod value;
pub mod vm;

pub use error::{EcmaError, EcmaResult};
pub use heap::{DEFAULT_MAX_HEAP_BYTES, Heap, HeapObject, JsObject, NativeFnId, UpvalueId};
pub use ic::{IcEntry, IcState, IcStats, PropertyIc};
pub use modules::ModuleLoader;
pub use property::{HostData, PropertyAttributes, PropertyDescriptor, PropertyKind};
pub use runtime::Realm;
pub use shape::{Shape, ShapeId, ShapeTable};
pub use value::{Handle, HeapKind, JsValue};
pub use vm::{
    ConsoleEntry, ConsoleLevel, DEFAULT_MAX_CALL_DEPTH, HostFn, HostMethodFn, Microtask, Vm,
    VmConfig, VmStats,
};
