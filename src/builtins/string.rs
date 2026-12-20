//! `String.prototype` methods.

use crate::error::{EcmaError, EcmaResult};
use crate::value::{Handle, JsValue};
use crate::vm::Vm;

pub(crate) fn install(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let methods: [(&str, crate::vm::BuiltinFn); 11] = [
        ("slice", str_slice),
        ("split", str_split),
        ("trim", str_trim),
        ("toLowerCase", str_to_lower),
        ("toUpperCase", str_to_upper),
        ("includes", str_includes),
        ("replace", str_replace),
        ("indexOf", str_index_of),
        ("startsWith", str_starts_with),
        ("endsWith", str_ends_with),
        ("charAt", str_char_at),
    ];
    for (name, f) in methods {
        let val = vm.alloc_builtin(f)?;
        let _ = vm.heap.set_property(proto, name, val, &mut vm.shapes)?;
    }
    Ok(())
}

fn receiver_str(vm: &Vm, this: JsValue) -> EcmaResult<String> {
    vm.heap
        .as_str(this)
        .map(str::to_owned)
        .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))
}

fn str_slice(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    let chars: Vec<char> = s.chars().collect();
    let len = chars.len() as isize;
    let resolve = |val: Option<&JsValue>, default: isize| -> usize {
        let Some(v) = val else {
            return default.max(0) as usize;
        };
        let n = vm.to_number(*v) as isize;
        let idx = if n < 0 { len + n } else { n };
        idx.clamp(0, len) as usize
    };
    let start = resolve(args.first(), 0);
    let end = resolve(args.get(1), len);
    let out: String = if start < end {
        chars[start..end].iter().collect()
    } else {
        String::new()
    };
    vm.heap.alloc_string(out)
}

fn str_split(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    let parts: Vec<String> = match args.first() {
        None => vec![s],
        Some(sep_val) if sep_val.is_undefined() => vec![s],
        Some(sep_val) => {
            let sep = vm.format_value(*sep_val);
            if sep.is_empty() {
                s.chars().map(|c| c.to_string()).collect()
            } else {
                s.split(&sep).map(str::to_owned).collect()
            }
        }
    };
    let mut vals = Vec::with_capacity(parts.len());
    for p in parts {
        vals.push(vm.heap.alloc_string(p)?);
    }
    let h = vm.heap.alloc_array(vals)?;
    Ok(JsValue::from_handle(h))
}

fn str_trim(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    vm.heap.alloc_string(s.trim().to_owned())
}

fn str_to_lower(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    vm.heap.alloc_string(s.to_lowercase())
}

fn str_to_upper(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    vm.heap.alloc_string(s.to_uppercase())
}

fn str_includes(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    let needle = args
        .first()
        .map(|v| vm.format_value(*v))
        .unwrap_or_default();
    Ok(JsValue::from_bool(s.contains(&needle)))
}

fn str_replace(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    let needle = args
        .first()
        .map(|v| vm.format_value(*v))
        .unwrap_or_default();
    let replacement = args.get(1).map(|v| vm.format_value(*v)).unwrap_or_default();
    let out = s.replacen(&needle, &replacement, 1);
    vm.heap.alloc_string(out)
}

fn str_index_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    let needle = args
        .first()
        .map(|v| vm.format_value(*v))
        .unwrap_or_default();
    let idx = s.find(&needle).map(|i| i as i32).unwrap_or(-1);
    Ok(JsValue::from_int(idx))
}

fn str_starts_with(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    let needle = args
        .first()
        .map(|v| vm.format_value(*v))
        .unwrap_or_default();
    Ok(JsValue::from_bool(s.starts_with(&needle)))
}

fn str_ends_with(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    let needle = args
        .first()
        .map(|v| vm.format_value(*v))
        .unwrap_or_default();
    Ok(JsValue::from_bool(s.ends_with(&needle)))
}

fn str_char_at(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    let idx = args.first().map(|v| vm.to_number(*v) as usize).unwrap_or(0);
    let ch = s
        .chars()
        .nth(idx)
        .map(|c| c.to_string())
        .unwrap_or_default();
    vm.heap.alloc_string(ch)
}
