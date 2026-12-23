//! ECMAScript standard library builtins installed into every [`Vm`](crate::vm::Vm).

mod array;
mod bigint;
mod collections;
mod date;
mod date_symbol_regex;
mod disposable;
mod error_builtins;
mod eval_fn;
pub(crate) mod generator;
mod install;
mod intl;
mod iterator;
mod json;
mod number;
mod object_math;
mod proxy;
mod string;
mod temporal;
mod typed_array;
mod uri;
mod weak;

pub(crate) use array::unwrap_array_handle;
pub(crate) use bigint::to_bigint_value;
pub(crate) use date::DateData;
pub(crate) use date_symbol_regex::{
    alloc_regexp, ceil_char_boundary, escape_regexp_pattern, extract_regexp, set_regexp_last_index,
    validate_regexp_literal,
};
#[cfg(feature = "jit")]
pub(crate) use date_symbol_regex::{regexp_exec, regexp_test};
pub(crate) use error_builtins::{alloc_error_object, format_error_object};
pub(crate) use eval_fn::global_eval;
pub(crate) use generator::{gen_next, make_iter_result};
pub use install::install_builtins;
pub(crate) use iterator::{
    collect_iterable, iterator_instance_proto, try_array_iter_next, try_array_iter_next_raw,
};
pub(crate) use json::parse_json_str;
pub(crate) use object_math::{ArgumentsData, is_extensible_value};
pub(crate) use proxy::{
    proxy_apply, proxy_construct, proxy_define_property, proxy_delete_property,
    proxy_enumerable_own_keys, proxy_get, proxy_get_own_descriptor, proxy_get_prototype_of,
    proxy_get_with_handle, proxy_has, proxy_is_extensible, proxy_own_keys,
    proxy_prevent_extensions, proxy_set,
    proxy_set_with_handle,
};
pub(crate) use string::non_ascii_char_at_utf16;
#[cfg(feature = "jit")]
pub(crate) use string::{lookup_symbol_replace, str_replace_plain};
pub(crate) use typed_array::{
    typed_array_get, typed_array_get_mut, typed_array_set_num, write_element_value,
};
