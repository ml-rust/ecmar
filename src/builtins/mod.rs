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
pub(crate) mod install;
mod intl;
mod iterator;
mod json;
mod number;
pub(crate) mod object_math;
mod proxy;
pub(crate) mod regexp_fast;
mod shadow_realm;
pub(crate) mod string;
mod temporal;
mod typed_array;
mod typed_array_kernels;
mod uri;
mod weak;

#[cfg(feature = "jit")]
pub(crate) use array::{arr_join, arr_slice, array_is_array};
pub(crate) use array::{arr_values, unwrap_array_handle};
pub(crate) use bigint::to_bigint_value;
pub(crate) use collections::{
    has_default_iteration, is_plain_native_promise, map_entries, map_iter_next, set_iter_next,
    set_values, then_is_unobservable,
};
#[cfg(feature = "jit")]
pub(crate) use collections::{map_get, map_set};
pub(crate) use date::DateData;
pub(crate) use date_symbol_regex::{
    alloc_regexp, ceil_char_boundary, compile_effective_regex, escape_regexp_pattern,
    escape_regexp_pattern_u16, extract_regexp, set_regexp_last_index, validate_regexp_literal,
};
#[cfg(feature = "jit")]
pub(crate) use date_symbol_regex::{regexp_exec, regexp_test};
pub(crate) use error_builtins::{
    CapturedFrames, alloc_error_object, alloc_error_object_from_vm_error, append_awaited_frame,
    capture_stack_frames_now, format_error_object,
};
pub(crate) use eval_fn::{body_has_use_strict, global_eval};
pub(crate) use generator::{gen_next, make_iter_result};
/// Installs all standard ECMAScript built-in constructors, prototypes, and globals.
pub fn install_builtins(vm: &mut crate::vm::Vm) -> crate::error::EcmaResult<()> {
    install::install_builtins(vm)?;
    if let Some(&pi) = vm.cur_realm.globals.get("parseInt") {
        vm.tag_builtin(pi, crate::ic::BuiltinId::ParseInt);
    }
    Ok(())
}
pub(crate) use install::string_symbol_iterator;
pub(crate) use iterator::{
    array_iter_proto, async_from_sync_parts, builtin_iter_step, builtin_next_override,
    collect_iterable, is_builtin_source_iterator, iter_next_method, iterator_instance_proto,
    make_builtin_iterator, map_iter_proto, set_iter_proto, string_iter_proto,
};
pub(crate) use json::parse_json_str;
pub(crate) use object_math::{ArgumentsData, get_proto_handle, is_extensible_value};
#[cfg(feature = "jit")]
pub(crate) use object_math::{fn_apply, fn_call, obj_proto_has_own_property};
#[cfg(feature = "jit")]
pub(crate) use proxy::check_get_invariants;
pub(crate) use proxy::{
    proxy_apply, proxy_construct, proxy_define_property, proxy_delete_property,
    proxy_enumerable_own_keys, proxy_get, proxy_get_own_descriptor, proxy_get_prototype_of,
    proxy_get_with_handle, proxy_has, proxy_is_extensible, proxy_own_keys,
    proxy_prevent_extensions, proxy_set, proxy_set_with_handle, reflect_get_value,
    reflect_set_value,
};
pub(crate) use shadow_realm::call_wrapped;
#[cfg(feature = "jit")]
pub(crate) use string::{lookup_symbol_replace, str_replace_plain};
#[cfg(feature = "jit")]
pub(crate) use string::{str_index_of, str_slice, str_split};
pub(crate) use typed_array::{
    typed_array_current_length, typed_array_get, typed_array_get_mut, typed_array_set_num,
    visit_wait_async_roots, write_element_value,
};
