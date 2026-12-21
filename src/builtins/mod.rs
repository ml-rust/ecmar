//! ECMAScript standard library builtins installed into every [`Vm`](crate::vm::Vm).

mod array;
mod collections;
mod date_symbol_regex;
mod error_builtins;
mod eval_fn;
mod generator;
mod install;
mod json;
mod object_math;
mod string;
mod typed_array;

pub(crate) use date_symbol_regex::{
    alloc_regexp, ceil_char_boundary, extract_regexp, set_regexp_last_index,
};
pub(crate) use error_builtins::{alloc_error_object, format_error_object};
pub(crate) use generator::make_iter_result;
pub use install::install_builtins;
pub(crate) use json::parse_json_str;
pub(crate) use typed_array::{typed_array_get, typed_array_set_num};
