//! ECMAScript standard library builtins installed into every [`Vm`](crate::vm::Vm).

mod array;
mod collections;
mod install;
mod json;
mod object_math;
mod string;

pub use install::install_builtins;
