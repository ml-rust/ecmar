//! ECMAScript standard library builtins installed into every [`Vm`](crate::vm::Vm).

mod array;
mod collections;
mod date_symbol_regex;
mod install;
mod json;
mod object_math;
mod string;
mod typed_array;

pub use install::install_builtins;
pub(crate) use typed_array::{typed_array_get, typed_array_set_num};
