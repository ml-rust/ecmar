//! `String.prototype` methods.

use crate::builtins::{ceil_char_boundary, extract_regexp, set_regexp_last_index};
use crate::error::{EcmaError, EcmaResult};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

pub(crate) fn install(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let methods: [(&str, crate::vm::BuiltinFn); 29] = [
        ("slice", str_slice),
        ("split", str_split),
        ("trim", str_trim),
        ("trimStart", str_trim_start),
        ("trimLeft", str_trim_start),
        ("trimEnd", str_trim_end),
        ("trimRight", str_trim_end),
        ("toLowerCase", str_to_lower),
        ("toUpperCase", str_to_upper),
        ("includes", str_includes),
        ("replace", str_replace),
        ("replaceAll", str_replace_all),
        ("match", str_match),
        ("matchAll", str_match_all),
        ("search", str_search),
        ("indexOf", str_index_of),
        ("lastIndexOf", str_last_index_of),
        ("startsWith", str_starts_with),
        ("endsWith", str_ends_with),
        ("charAt", str_char_at),
        ("charCodeAt", str_char_code_at),
        ("codePointAt", str_code_point_at),
        ("at", str_at),
        ("concat", str_concat),
        ("padStart", str_pad_start),
        ("padEnd", str_pad_end),
        ("repeat", str_repeat),
        ("substring", str_substring),
        ("substr", str_substr),
    ];
    for (name, f) in methods {
        let val = vm.alloc_builtin(f)?;
        let _ = vm.heap.set_property(proto, name, val, &mut vm.shapes)?;
    }
    let ctor = vm.alloc_builtin(string_ctor)?;
    if let Some(nid) = ctor.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(crate::heap::HeapObject::NativeFn(id)) => Some(id.0),
        _ => None,
    }) {
        let from_cc = vm.alloc_builtin(str_from_char_code)?;
        let from_cp = vm.alloc_builtin(str_from_code_point)?;
        vm.set_native_prop(nid, "fromCharCode", from_cc)?;
        vm.set_native_prop(nid, "fromCodePoint", from_cp)?;
        vm.set_native_prop(nid, "prototype", JsValue::from_handle(proto))?;
    }
    vm.globals.insert("String".into(), ctor);
    Ok(())
}

fn string_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(&val) = args.first() else {
        return vm.heap.alloc_string(String::new());
    };
    if let Some(h) = val.as_handle()
        && h.kind() == HeapKind::Object
        && let Ok(to_str) = vm.get_property(val, "toString")
        && to_str
            .as_handle()
            .is_some_and(|fh| matches!(fh.kind(), HeapKind::Function | HeapKind::NativeFn))
    {
        let res = vm.call_value(to_str, val, &[])?;
        let s = vm.format_value(res);
        return vm.heap.alloc_string(s);
    }
    let s = vm.format_value(val);
    vm.heap.alloc_string(s)
}

fn str_from_char_code(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let units: Vec<u16> = args
        .iter()
        .map(|&v| {
            let n = vm.to_number(v);
            if n.is_finite() {
                (n.trunc() as i64) as u16
            } else {
                0
            }
        })
        .collect();
    let s = String::from_utf16_lossy(&units);
    vm.heap.alloc_string(s)
}

fn str_from_code_point(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let mut out = String::with_capacity(args.len());
    for &v in args {
        let n = vm.to_number(v);
        if !n.is_finite() || n.fract() != 0.0 || !(0.0..=0x10_FFFF as f64).contains(&n) {
            return Err(EcmaError::RangeError(format!("Invalid code point {n}")));
        }
        let Some(ch) = char::from_u32(n as u32) else {
            return Err(EcmaError::RangeError(format!("Invalid code point {n}")));
        };
        out.push(ch);
    }
    vm.heap.alloc_string(out)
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
            if let Some((regex, _, _, _)) = extract_regexp(vm, *sep_val) {
                let mut out = Vec::new();
                let mut last_end = 0usize;
                let mut pos = 0usize;
                loop {
                    let slice = &s[pos..];
                    match regex.try_captures(slice) {
                        Ok(Some(caps)) => {
                            let Some(m0) = caps.get(0) else {
                                break;
                            };
                            let abs_start = pos + m0.start();
                            let abs_end = pos + m0.end();
                            if abs_start == abs_end && (abs_end == last_end || abs_end == s.len()) {
                                if abs_end >= s.len() {
                                    break;
                                }
                                pos = ceil_char_boundary(&s, abs_end.saturating_add(1));
                                continue;
                            }
                            out.push(s[last_end..abs_start].to_owned());
                            for i in 1..caps.len() {
                                out.push(
                                    caps.get(i)
                                        .map(|m| m.as_str().to_owned())
                                        .unwrap_or_default(),
                                );
                            }
                            last_end = abs_end;
                            if abs_start == abs_end {
                                if abs_end >= s.len() {
                                    break;
                                }
                                pos = ceil_char_boundary(&s, abs_end.saturating_add(1));
                            } else {
                                pos = abs_end;
                            }
                        }
                        Ok(None) => break,
                        Err(_) => {
                            return Err(EcmaError::RangeError(
                                "RegExp backtracking limit exceeded".into(),
                            ));
                        }
                    }
                }
                out.push(s[last_end..].to_owned());
                out
            } else {
                let sep = vm.format_value(*sep_val);
                if sep.is_empty() {
                    s.chars().map(|c| c.to_string()).collect()
                } else {
                    s.split(&sep).map(str::to_owned).collect()
                }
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

fn is_callable(val: JsValue) -> bool {
    val.as_handle()
        .is_some_and(|h| matches!(h.kind(), HeapKind::Function | HeapKind::NativeFn))
}

fn expand_replacement(template: &str, full_match: &str, captures: &[Option<String>]) -> String {
    let mut out = String::with_capacity(template.len());
    let chars: Vec<char> = template.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '$' && i + 1 < chars.len() {
            match chars[i + 1] {
                '$' => {
                    out.push('$');
                    i += 2;
                }
                '&' => {
                    out.push_str(full_match);
                    i += 2;
                }
                d @ '1'..='9' => {
                    let idx = (d as usize) - ('1' as usize);
                    if let Some(Some(cap)) = captures.get(idx) {
                        out.push_str(cap);
                    }
                    i += 2;
                }
                other => {
                    out.push('$');
                    out.push(other);
                    i += 2;
                }
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn replace_with_regex(
    vm: &mut Vm,
    s: &str,
    regex: &regexr::Regex,
    global: bool,
    rep_arg: JsValue,
) -> EcmaResult<JsValue> {
    let rep_is_fn = is_callable(rep_arg);
    let rep_str = if rep_is_fn {
        String::new()
    } else {
        vm.format_value(rep_arg)
    };
    let mut out = String::with_capacity(s.len());
    let mut pos = 0usize;
    let mut replaced_any = false;
    loop {
        if replaced_any && !global {
            break;
        }
        let slice = &s[pos..];
        let caps = match regex.try_captures(slice) {
            Ok(Some(c)) => c,
            Ok(None) => break,
            Err(_) => {
                return Err(EcmaError::RangeError(
                    "RegExp backtracking limit exceeded".into(),
                ));
            }
        };
        let Some(m0) = caps.get(0) else {
            break;
        };
        let abs_start = pos + m0.start();
        let abs_end = pos + m0.end();
        out.push_str(&s[pos..abs_start]);
        if rep_is_fn {
            let mut call_args = Vec::with_capacity(caps.len() + 1);
            for i in 0..caps.len() {
                let v = match caps.get(i) {
                    Some(m) => vm.heap.alloc_string(m.as_str())?,
                    None => JsValue::undefined(),
                };
                call_args.push(v);
            }
            let char_idx = s[..abs_start].chars().count();
            call_args.push(JsValue::from_int(char_idx as i32));
            let res = vm.call_value(rep_arg, JsValue::undefined(), &call_args)?;
            out.push_str(&vm.format_value(res));
        } else {
            let mut groups = Vec::with_capacity(caps.len().saturating_sub(1));
            for i in 1..caps.len() {
                groups.push(caps.get(i).map(|m| m.as_str().to_owned()));
            }
            out.push_str(&expand_replacement(&rep_str, m0.as_str(), &groups));
        }
        replaced_any = true;
        if abs_start == abs_end {
            if abs_end >= s.len() {
                pos = s.len();
                break;
            }
            let next = ceil_char_boundary(s, abs_end.saturating_add(1));
            out.push_str(&s[abs_end..next]);
            pos = next;
        } else {
            pos = abs_end;
        }
    }
    out.push_str(&s[pos..]);
    vm.heap.alloc_string(out)
}

fn str_replace(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    let search = args.first().copied().unwrap_or_else(JsValue::undefined);
    let rep_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if let Some((regex, global, _, handle)) = extract_regexp(vm, search) {
        if global {
            set_regexp_last_index(vm, handle, 0);
        }
        return replace_with_regex(vm, &s, &regex, global, rep_arg);
    }
    let needle = vm.format_value(search);
    if is_callable(rep_arg) {
        if let Some(pos) = s.find(&needle) {
            let m_val = vm.heap.alloc_string(&needle)?;
            let char_idx = s[..pos].chars().count() as i32;
            let src_val = vm.heap.alloc_string(&s)?;
            let res = vm.call_value(
                rep_arg,
                JsValue::undefined(),
                &[m_val, JsValue::from_int(char_idx), src_val],
            )?;
            let mut out = String::with_capacity(s.len());
            out.push_str(&s[..pos]);
            out.push_str(&vm.format_value(res));
            out.push_str(&s[pos + needle.len()..]);
            return vm.heap.alloc_string(out);
        }
        return vm.heap.alloc_string(s);
    }
    let replacement = vm.format_value(rep_arg);
    let out = s.replacen(&needle, &replacement, 1);
    vm.heap.alloc_string(out)
}

fn str_replace_all(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    let search = args.first().copied().unwrap_or_else(JsValue::undefined);
    let rep_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if let Some((regex, global, _, handle)) = extract_regexp(vm, search) {
        if !global {
            return Err(EcmaError::TypeError(
                "String.prototype.replaceAll called with a non-global RegExp".into(),
            ));
        }
        set_regexp_last_index(vm, handle, 0);
        return replace_with_regex(vm, &s, &regex, true, rep_arg);
    }
    let needle = vm.format_value(search);
    if is_callable(rep_arg) {
        let mut out = String::with_capacity(s.len());
        let src_val = vm.heap.alloc_string(&s)?;
        if needle.is_empty() {
            let empty_val = vm.heap.alloc_string("")?;
            let mut char_idx = 0i32;
            for ch in s.chars() {
                let res = vm.call_value(
                    rep_arg,
                    JsValue::undefined(),
                    &[empty_val, JsValue::from_int(char_idx), src_val],
                )?;
                out.push_str(&vm.format_value(res));
                out.push(ch);
                char_idx += 1;
            }
            let res = vm.call_value(
                rep_arg,
                JsValue::undefined(),
                &[empty_val, JsValue::from_int(char_idx), src_val],
            )?;
            out.push_str(&vm.format_value(res));
            return vm.heap.alloc_string(out);
        }
        let mut pos = 0usize;
        while let Some(rel) = s[pos..].find(&needle) {
            let abs = pos + rel;
            out.push_str(&s[pos..abs]);
            let m_val = vm.heap.alloc_string(&needle)?;
            let char_idx = s[..abs].chars().count() as i32;
            let res = vm.call_value(
                rep_arg,
                JsValue::undefined(),
                &[m_val, JsValue::from_int(char_idx), src_val],
            )?;
            out.push_str(&vm.format_value(res));
            pos = abs + needle.len();
        }
        out.push_str(&s[pos..]);
        return vm.heap.alloc_string(out);
    }
    let replacement = vm.format_value(rep_arg);
    let out = s.replace(&needle, &replacement);
    vm.heap.alloc_string(out)
}

fn str_match(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    let arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    if let Some((regex, global, _, handle)) = extract_regexp(vm, arg) {
        if global {
            set_regexp_last_index(vm, handle, 0);
            let mut results = Vec::new();
            let mut pos = 0usize;
            loop {
                let slice = &s[pos..];
                match regex.try_find(slice) {
                    Ok(Some(m)) => {
                        let abs_start = pos + m.start();
                        let abs_end = pos + m.end();
                        results.push(vm.heap.alloc_string(m.as_str())?);
                        if abs_start == abs_end {
                            if abs_end >= s.len() {
                                break;
                            }
                            pos = ceil_char_boundary(&s, abs_end.saturating_add(1));
                        } else {
                            pos = abs_end;
                        }
                    }
                    Ok(None) => break,
                    Err(_) => {
                        return Err(EcmaError::RangeError(
                            "RegExp backtracking limit exceeded".into(),
                        ));
                    }
                }
            }
            if results.is_empty() {
                return Ok(JsValue::null());
            }
            let h = vm.heap.alloc_array(results)?;
            return Ok(JsValue::from_handle(h));
        }
        let caps = match regex.try_captures(&s) {
            Ok(Some(c)) => c,
            Ok(None) => return Ok(JsValue::null()),
            Err(_) => {
                return Err(EcmaError::RangeError(
                    "RegExp backtracking limit exceeded".into(),
                ));
            }
        };
        let mut items = Vec::with_capacity(caps.len());
        for i in 0..caps.len() {
            let v = match caps.get(i) {
                Some(m) => vm.heap.alloc_string(m.as_str())?,
                None => JsValue::undefined(),
            };
            items.push(v);
        }
        let h = vm.heap.alloc_array(items)?;
        return Ok(JsValue::from_handle(h));
    }
    let needle = vm.format_value(arg);
    if s.contains(&needle) {
        let v = vm.heap.alloc_string(needle)?;
        let h = vm.heap.alloc_array(vec![v])?;
        Ok(JsValue::from_handle(h))
    } else {
        Ok(JsValue::null())
    }
}

fn str_match_all(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    let arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let Some((regex, global, _, _)) = extract_regexp(vm, arg) else {
        return Err(EcmaError::TypeError(
            "String.prototype.matchAll requires a RegExp argument".into(),
        ));
    };
    if !global {
        return Err(EcmaError::TypeError(
            "String.prototype.matchAll called with a non-global RegExp".into(),
        ));
    }
    let mut all_matches = Vec::new();
    let mut pos = 0usize;
    loop {
        let slice = &s[pos..];
        let caps = match regex.try_captures(slice) {
            Ok(Some(c)) => c,
            Ok(None) => break,
            Err(_) => {
                return Err(EcmaError::RangeError(
                    "RegExp backtracking limit exceeded".into(),
                ));
            }
        };
        let Some(m0) = caps.get(0) else {
            break;
        };
        let abs_start = pos + m0.start();
        let abs_end = pos + m0.end();
        let mut items = Vec::with_capacity(caps.len());
        for i in 0..caps.len() {
            let v = match caps.get(i) {
                Some(m) => vm.heap.alloc_string(m.as_str())?,
                None => JsValue::undefined(),
            };
            items.push(v);
        }
        let arr_h = vm.heap.alloc_array(items)?;
        all_matches.push(JsValue::from_handle(arr_h));
        if abs_start == abs_end {
            if abs_end >= s.len() {
                break;
            }
            pos = ceil_char_boundary(&s, abs_end.saturating_add(1));
        } else {
            pos = abs_end;
        }
    }
    let out_h = vm.heap.alloc_array(all_matches)?;
    Ok(JsValue::from_handle(out_h))
}

fn str_search(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    let arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    if let Some((regex, _, _, _)) = extract_regexp(vm, arg) {
        return match regex.try_find(&s) {
            Ok(Some(m)) => {
                let char_idx = s[..m.start()].chars().count() as i32;
                Ok(JsValue::from_int(char_idx))
            }
            Ok(None) => Ok(JsValue::from_int(-1)),
            Err(_) => Err(EcmaError::RangeError(
                "RegExp backtracking limit exceeded".into(),
            )),
        };
    }
    let needle = vm.format_value(arg);
    let idx = s
        .find(&needle)
        .map(|i| s[..i].chars().count() as i32)
        .unwrap_or(-1);
    Ok(JsValue::from_int(idx))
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

fn str_trim_start(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    vm.heap.alloc_string(s.trim_start().to_owned())
}

fn str_trim_end(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    vm.heap.alloc_string(s.trim_end().to_owned())
}

fn str_pad(vm: &mut Vm, this: JsValue, args: &[JsValue], is_start: bool) -> EcmaResult<JsValue> {
    const MAX_PAD_CHARS: usize = 16 * 1024 * 1024;
    let s = receiver_str(vm, this)?;
    let target_f = args.first().map(|v| vm.to_number(*v)).unwrap_or(0.0);
    let target_len = if target_f.is_nan() || target_f <= 0.0 {
        0usize
    } else if target_f.is_infinite() || target_f > MAX_PAD_CHARS as f64 {
        return Err(EcmaError::RangeError("Invalid string length".into()));
    } else {
        target_f.trunc() as usize
    };
    let current_len = s.chars().count();
    if target_len <= current_len {
        return vm.heap.alloc_string(s);
    }
    let pad_str = match args.get(1).copied() {
        None => " ".to_owned(),
        Some(v) if v.is_undefined() => " ".to_owned(),
        Some(v) => vm.format_value(v),
    };
    if pad_str.is_empty() {
        return vm.heap.alloc_string(s);
    }
    let pad_chars: Vec<char> = pad_str.chars().collect();
    let fill_len = target_len - current_len;
    let mut filler = String::with_capacity(fill_len);
    for i in 0..fill_len {
        filler.push(pad_chars[i % pad_chars.len()]);
    }
    let out = if is_start {
        let mut buf = filler;
        buf.push_str(&s);
        buf
    } else {
        let mut buf = s;
        buf.push_str(&filler);
        buf
    };
    vm.heap.alloc_string(out)
}

fn str_pad_start(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    str_pad(vm, this, args, true)
}

fn str_pad_end(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    str_pad(vm, this, args, false)
}

fn str_repeat(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    const MAX_REPEAT_BYTES: usize = 64 * 1024 * 1024;
    let s = receiver_str(vm, this)?;
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(0.0);
    let n = if n.is_nan() { 0.0 } else { n };
    if n < 0.0 || n.is_infinite() {
        return Err(EcmaError::RangeError("Invalid count value".into()));
    }
    let count = n.trunc() as usize;
    if s.is_empty() || count == 0 {
        return vm.heap.alloc_string(String::new());
    }
    if s.len()
        .checked_mul(count)
        .is_none_or(|bytes| bytes > MAX_REPEAT_BYTES)
    {
        return Err(EcmaError::RangeError("Invalid string length".into()));
    }
    vm.heap.alloc_string(s.repeat(count))
}

fn str_substring(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    let chars: Vec<char> = s.chars().collect();
    let len = chars.len();
    let clamp = |val: Option<&JsValue>, default: usize| -> usize {
        let Some(v) = val else {
            return default;
        };
        if v.is_undefined() {
            return default;
        }
        let n = vm.to_number(*v);
        if n.is_nan() || n <= 0.0 {
            0
        } else if n.is_infinite() || n >= len as f64 {
            len
        } else {
            n.trunc() as usize
        }
    };
    let mut start = clamp(args.first(), 0);
    let mut end = clamp(args.get(1), len);
    if start > end {
        std::mem::swap(&mut start, &mut end);
    }
    let out: String = chars[start..end].iter().collect();
    vm.heap.alloc_string(out)
}

fn str_substr(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    let chars: Vec<char> = s.chars().collect();
    let len = chars.len() as isize;
    let raw_start = match args.first() {
        None => 0isize,
        Some(v) if v.is_undefined() => 0isize,
        Some(v) => {
            let n = vm.to_number(*v);
            if n.is_nan() {
                0
            } else if n.is_infinite() {
                if n < 0.0 { 0 } else { len }
            } else {
                n.trunc().clamp(-(len as f64), len as f64) as isize
            }
        }
    };
    let start = if raw_start < 0 {
        (len + raw_start).max(0) as usize
    } else {
        raw_start.min(len) as usize
    };
    let count = match args.get(1) {
        None => len.max(0) as usize,
        Some(v) if v.is_undefined() => len.max(0) as usize,
        Some(v) => {
            let n = vm.to_number(*v);
            if n.is_nan() || n <= 0.0 {
                0
            } else if n.is_infinite() || n >= len as f64 {
                len.max(0) as usize
            } else {
                n.trunc() as usize
            }
        }
    };
    let end = start.saturating_add(count).min(chars.len());
    let out: String = chars[start..end].iter().collect();
    vm.heap.alloc_string(out)
}

fn str_char_code_at(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(0.0);
    let idx = if n.is_nan() {
        0usize
    } else if n.is_infinite() || n < 0.0 {
        return Ok(JsValue::from_f64(f64::NAN));
    } else {
        n.trunc() as usize
    };
    let units: Vec<u16> = s.encode_utf16().collect();
    match units.get(idx) {
        Some(&u) => Ok(JsValue::from_int(i32::from(u))),
        None => Ok(JsValue::from_f64(f64::NAN)),
    }
}

fn str_code_point_at(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(0.0);
    let idx = if n.is_nan() {
        0usize
    } else if n.is_infinite() || n < 0.0 {
        return Ok(JsValue::undefined());
    } else {
        n.trunc() as usize
    };
    let units: Vec<u16> = s.encode_utf16().collect();
    let Some(&first) = units.get(idx) else {
        return Ok(JsValue::undefined());
    };
    if (0xD800..=0xDBFF).contains(&first)
        && let Some(&second) = units.get(idx + 1)
        && (0xDC00..=0xDFFF).contains(&second)
    {
        let cp = ((u32::from(first) - 0xD800) << 10) + (u32::from(second) - 0xDC00) + 0x10000;
        return Ok(JsValue::from_int(cp as i32));
    }
    Ok(JsValue::from_int(i32::from(first)))
}

fn str_last_index_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    let needle = args
        .first()
        .map(|v| vm.format_value(*v))
        .unwrap_or_default();
    let s_chars: Vec<char> = s.chars().collect();
    let n_chars: Vec<char> = needle.chars().collect();
    let s_len = s_chars.len();
    let max_pos = match args.get(1) {
        None => s_len,
        Some(v) if v.is_undefined() => s_len,
        Some(v) => {
            let n = vm.to_number(*v);
            if n.is_nan() || (n.is_infinite() && n > 0.0) {
                s_len
            } else if n <= 0.0 {
                0
            } else {
                (n.trunc() as usize).min(s_len)
            }
        }
    };
    if n_chars.is_empty() {
        return Ok(JsValue::from_int(max_pos as i32));
    }
    if n_chars.len() > s_len {
        return Ok(JsValue::from_int(-1));
    }
    let start_limit = max_pos.min(s_len - n_chars.len());
    for i in (0..=start_limit).rev() {
        if s_chars[i..i + n_chars.len()] == n_chars[..] {
            return Ok(JsValue::from_int(i as i32));
        }
    }
    Ok(JsValue::from_int(-1))
}

fn str_at(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = receiver_str(vm, this)?;
    let chars: Vec<char> = s.chars().collect();
    let len = chars.len() as isize;
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(0.0);
    let rel = if n.is_nan() || n == 0.0 {
        0isize
    } else if n.is_infinite() {
        return Ok(JsValue::undefined());
    } else {
        n.trunc() as isize
    };
    let k = if rel >= 0 { rel } else { len + rel };
    if k < 0 || k >= len {
        return Ok(JsValue::undefined());
    }
    vm.heap.alloc_string(chars[k as usize].to_string())
}

fn str_concat(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let mut out = receiver_str(vm, this)?;
    for &v in args {
        out.push_str(&vm.format_value(v));
    }
    vm.heap.alloc_string(out)
}
