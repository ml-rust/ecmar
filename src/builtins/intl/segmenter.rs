//! ECMA-402 segmentation, list, display-name, and duration built-ins:
//! `Intl.Segmenter`, `Intl.ListFormat`, `Intl.DisplayNames`, and `Intl.DurationFormat`.

use crate::builtins::iterator::{make_iterator_handle, next_iterator_value};
use crate::error::{EcmaError, EcmaResult};
use crate::property::HostData;
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

use super::{
    attach_methods_meta, check_options_arg, create_intl_ctor, get_opt_str,
    is_supported_numbering_system, make_part, require_ctor_instance, resolve_locale, set_fn_meta,
};

/// Installs `Segmenter`, `ListFormat`, `DisplayNames`, and `DurationFormat`.
pub(crate) fn install(vm: &mut Vm, intl: Handle, object_proto: Handle) -> EcmaResult<()> {
    install_segmenter(vm, intl, object_proto)?;
    install_list_format(vm, intl, object_proto)?;
    install_display_names(vm, intl, object_proto)?;
    install_duration_format(vm, intl, object_proto)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Intl.Segmenter
// ---------------------------------------------------------------------------

struct SegmenterData {
    locale: String,
    granularity: String,
}

impl HostData for SegmenterData {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

#[derive(Clone)]
struct SegmentEntry {
    segment: String,
    index: usize,
    is_word_like: Option<bool>,
}

struct SegmentsData {
    input: String,
    entries: Vec<SegmentEntry>,
    cursor: usize,
}

impl HostData for SegmentsData {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn is_grapheme_extend(c: char) -> bool {
    matches!(
        c,
        '\u{0300}'..='\u{036F}'
            | '\u{0E31}'
            | '\u{0E34}'..='\u{0E3A}'
            | '\u{0E47}'..='\u{0E4E}'
            | '\u{1AB0}'..='\u{1AFF}'
            | '\u{1DC0}'..='\u{1DFF}'
            | '\u{200D}'
            | '\u{20D0}'..='\u{20FF}'
            | '\u{FE00}'..='\u{FE0F}'
            | '\u{FE20}'..='\u{FE2F}'
            | '\u{1F3FB}'..='\u{1F3FF}'
    )
}

fn is_hangul_l(c: char) -> bool {
    matches!(c, '\u{1100}'..='\u{115F}')
}

fn is_hangul_v(c: char) -> bool {
    matches!(c, '\u{1160}'..='\u{11A7}')
}

fn is_hangul_t(c: char) -> bool {
    matches!(c, '\u{11A8}'..='\u{11FF}')
}

fn continues_grapheme(prev: char, next: char) -> bool {
    prev == '\u{200D}'
        || is_grapheme_extend(next)
        || (is_hangul_l(prev) && (is_hangul_l(next) || is_hangul_v(next)))
        || (is_hangul_v(prev) && (is_hangul_v(next) || is_hangul_t(next)))
        || (is_hangul_t(prev) && is_hangul_t(next))
}

fn split_segments(input: &str, granularity: &str) -> Vec<SegmentEntry> {
    let mut entries = Vec::new();
    match granularity {
        "word" => {
            let mut idx = 0usize;
            let mut utf16_pos = 0usize;
            let chars: Vec<(usize, char)> = input.char_indices().collect();
            while idx < chars.len() {
                let (start_byte, ch) = chars[idx];
                let is_word = ch.is_alphanumeric() || ch == '_';
                let mut end = idx + 1;
                if is_word {
                    while end < chars.len() {
                        let c = chars[end].1;
                        let prev = chars[end - 1].1;
                        let is_mid_num = matches!(c, '.' | ',')
                            && prev.is_ascii_digit()
                            && chars
                                .get(end + 1)
                                .is_some_and(|(_, next)| next.is_ascii_digit());
                        if c.is_alphanumeric()
                            || c == '_'
                            || continues_grapheme(prev, c)
                            || is_mid_num
                        {
                            end += 1;
                        } else {
                            break;
                        }
                    }
                } else {
                    while end < chars.len() && continues_grapheme(chars[end - 1].1, chars[end].1) {
                        end += 1;
                    }
                }
                let end_byte = chars.get(end).map_or(input.len(), |(b, _)| *b);
                let seg_utf16: usize = chars[idx..end].iter().map(|(_, c)| c.len_utf16()).sum();
                entries.push(SegmentEntry {
                    segment: input[start_byte..end_byte].to_owned(),
                    index: utf16_pos,
                    is_word_like: Some(is_word),
                });
                utf16_pos += seg_utf16;
                idx = end;
            }
        }
        "sentence" => {
            let mut start = 0usize;
            let mut utf16_start = 0usize;
            let mut utf16_cur = 0usize;
            let mut iter = input.char_indices().peekable();
            while let Some((i, c)) = iter.next() {
                utf16_cur += c.len_utf16();
                if matches!(c, '.' | '!' | '?') {
                    let mut end = i + c.len_utf8();
                    while let Some(&(ni, nc)) = iter.peek() {
                        if nc.is_whitespace() {
                            end = ni + nc.len_utf8();
                            utf16_cur += nc.len_utf16();
                            iter.next();
                        } else {
                            break;
                        }
                    }
                    entries.push(SegmentEntry {
                        segment: input[start..end].to_owned(),
                        index: utf16_start,
                        is_word_like: None,
                    });
                    start = end;
                    utf16_start = utf16_cur;
                }
            }
            if start < input.len() {
                entries.push(SegmentEntry {
                    segment: input[start..].to_owned(),
                    index: utf16_start,
                    is_word_like: None,
                });
            }
        }
        _ => {
            let chars: Vec<(usize, char)> = input.char_indices().collect();
            let mut idx = 0usize;
            let mut utf16_pos = 0usize;
            while idx < chars.len() {
                let start_byte = chars[idx].0;
                let mut end = idx + 1;
                while end < chars.len() && continues_grapheme(chars[end - 1].1, chars[end].1) {
                    end += 1;
                }
                let end_byte = chars.get(end).map_or(input.len(), |(b, _)| *b);
                let seg_utf16: usize = chars[idx..end].iter().map(|(_, c)| c.len_utf16()).sum();
                entries.push(SegmentEntry {
                    segment: input[start_byte..end_byte].to_owned(),
                    index: utf16_pos,
                    is_word_like: None,
                });
                utf16_pos += seg_utf16;
                idx = end;
            }
        }
    }
    entries
}

fn split_segments_utf16(units: &[u16], granularity: &str) -> Vec<SegmentEntry> {
    let mut entries = Vec::new();
    let mut utf16_pos = 0usize;
    let mut chunk = Vec::new();
    let mut i = 0usize;
    let flush = |chunk: &mut Vec<u16>,
                 utf16_pos: &mut usize,
                 granularity: &str,
                 entries: &mut Vec<SegmentEntry>| {
        if chunk.is_empty() {
            return;
        }
        let s = String::from_utf16_lossy(chunk);
        for mut e in split_segments(&s, granularity) {
            e.index += *utf16_pos;
            entries.push(e);
        }
        *utf16_pos += chunk.len();
        chunk.clear();
    };
    while i < units.len() {
        let u = units[i];
        if crate::heap::is_high_surrogate(u) {
            if i + 1 < units.len() && crate::heap::is_low_surrogate(units[i + 1]) {
                chunk.push(u);
                chunk.push(units[i + 1]);
                i += 2;
                continue;
            }
            flush(&mut chunk, &mut utf16_pos, granularity, &mut entries);
            entries.push(SegmentEntry {
                segment: crate::heap::encode_utf16_key(&[u]),
                index: utf16_pos,
                is_word_like: (granularity == "word").then_some(false),
            });
            utf16_pos += 1;
            i += 1;
        } else if crate::heap::is_low_surrogate(u) {
            flush(&mut chunk, &mut utf16_pos, granularity, &mut entries);
            entries.push(SegmentEntry {
                segment: crate::heap::encode_utf16_key(&[u]),
                index: utf16_pos,
                is_word_like: (granularity == "word").then_some(false),
            });
            utf16_pos += 1;
            i += 1;
        } else {
            chunk.push(u);
            i += 1;
        }
    }
    flush(&mut chunk, &mut utf16_pos, granularity, &mut entries);
    entries
}

fn input_utf16_len(input: &str) -> usize {
    if let Some(hex) = input.strip_prefix(crate::heap::UTF16_KEY_PREFIX) {
        hex.len() / 4
    } else {
        input.encode_utf16().count()
    }
}

fn make_segment_obj(vm: &mut Vm, input: &str, entry: &SegmentEntry) -> EcmaResult<JsValue> {
    let obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    let seg = vm.heap.alloc_string_from_key(&entry.segment)?;
    let inp = vm.heap.alloc_string_from_key(input)?;
    let _ = vm.heap.set_property(obj, "segment", seg, &mut vm.shapes)?;
    let _ = vm.heap.set_property(
        obj,
        "index",
        JsValue::from_int(entry.index as i32),
        &mut vm.shapes,
    )?;
    let _ = vm.heap.set_property(obj, "input", inp, &mut vm.shapes)?;
    if let Some(wl) = entry.is_word_like {
        let _ = vm
            .heap
            .set_property(obj, "isWordLike", JsValue::from_bool(wl), &mut vm.shapes)?;
    }
    Ok(JsValue::from_handle(obj))
}

fn install_segmenter(vm: &mut Vm, intl: Handle, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    create_intl_ctor(vm, intl, "Segmenter", proto, move |vm, this, args| {
        let obj = require_ctor_instance::<SegmenterData>(vm, this, proto, "Segmenter")?;
        let locales_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
        let tags = super::parse_requested_locales(vm, locales_arg)?;
        let selected = tags
            .iter()
            .find(|t| {
                super::parse_bcp47(t).is_ok_and(|p| !matches!(p.language.as_str(), "xyz" | "zxx"))
            })
            .map_or("en-US", String::as_str);
        let loc = super::parse_bcp47(selected)?;
        let opts = args.get(1).copied().unwrap_or_else(JsValue::undefined);
        if let Some(lm) = get_opt_str(vm, opts, "localeMatcher")?
            && !matches!(lm.as_str(), "lookup" | "best fit")
        {
            return Err(EcmaError::RangeError(format!(
                "Invalid localeMatcher value '{lm}'"
            )));
        }
        let granularity =
            get_opt_str(vm, opts, "granularity")?.unwrap_or_else(|| "grapheme".to_owned());
        if !matches!(granularity.as_str(), "grapheme" | "word" | "sentence") {
            return Err(EcmaError::RangeError(format!(
                "Invalid granularity value '{granularity}'"
            )));
        }
        vm.heap.set_host_data(
            obj,
            Box::new(SegmenterData {
                locale: loc.to_tag(),
                granularity,
            }),
        )?;
        Ok(JsValue::from_handle(obj))
    })?;

    attach_methods_meta(
        vm,
        proto,
        &[
            ("segment", seg_segment, 1),
            ("resolvedOptions", seg_resolved_options, 0),
        ],
    )?;
    Ok(())
}

fn seg_segment(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.Segmenter receiver".into(),
        ));
    };
    let raw_input = args.first().copied().unwrap_or_else(JsValue::undefined);
    if raw_input
        .as_handle()
        .is_some_and(|sh| sh.kind() == HeapKind::Symbol)
    {
        return Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a string".into(),
        ));
    }
    let prim_input = if raw_input.as_handle().is_some_and(|sh| {
        matches!(
            sh.kind(),
            HeapKind::Object | HeapKind::Array | HeapKind::Function | HeapKind::NativeFn
        )
    }) {
        let p = vm.to_primitive_hint(raw_input, "string")?;
        if p.as_handle()
            .is_some_and(|sh| sh.kind() == HeapKind::Symbol)
        {
            return Err(EcmaError::TypeError(
                "Cannot convert a Symbol value to a string".into(),
            ));
        }
        p
    } else {
        raw_input
    };
    let input = if let Some(key) = vm.heap.as_str_key(prim_input) {
        key.into_owned()
    } else {
        vm.format_value(prim_input)
    };
    let Some(d) = vm.heap.host_data::<SegmenterData>(h) else {
        return Err(EcmaError::TypeError(
            "Expected Intl.Segmenter receiver".into(),
        ));
    };
    let entries = if let Some(units) = crate::heap::decode_utf16_key(&input) {
        split_segments_utf16(&units, &d.granularity)
    } else {
        split_segments(&input, &d.granularity)
    };
    let segs_obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    let containing_fn = vm.alloc_builtin(segments_containing)?;
    set_fn_meta(vm, containing_fn, "containing", 1)?;
    let next_fn = vm.alloc_builtin(segments_next)?;
    set_fn_meta(vm, next_fn, "next", 0)?;
    let values_fn = vm.alloc_builtin(segments_values)?;
    set_fn_meta(vm, values_fn, "[Symbol.iterator]", 0)?;
    let _ = vm
        .heap
        .set_property(segs_obj, "containing", containing_fn, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(segs_obj, "next", next_fn, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(segs_obj, "values", values_fn, &mut vm.shapes)?;
    if let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied() {
        let sym_iter = vm.get_prop_ic(sym_ctor, "iterator", u32::MAX, 0)?;
        if !sym_iter.is_undefined() {
            let key = vm.to_property_key(sym_iter).into_owned();
            let _ = vm
                .heap
                .set_property(segs_obj, &key, values_fn, &mut vm.shapes)?;
        }
    }
    vm.heap.set_host_data(
        segs_obj,
        Box::new(SegmentsData {
            input,
            entries,
            cursor: 0,
        }),
    )?;
    Ok(JsValue::from_handle(segs_obj))
}

fn segments_values(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Segments receiver".into()));
    };
    let Some(sd) = vm.heap.host_data::<SegmentsData>(h) else {
        return Err(EcmaError::TypeError("Expected Segments receiver".into()));
    };
    let (input, entries) = (sd.input.clone(), sd.entries.clone());
    let iter_obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    let next_fn = vm.alloc_builtin(segments_next)?;
    let _ = vm
        .heap
        .set_property(iter_obj, "next", next_fn, &mut vm.shapes)?;
    vm.heap.set_host_data(
        iter_obj,
        Box::new(SegmentsData {
            input,
            entries,
            cursor: 0,
        }),
    )?;
    Ok(JsValue::from_handle(iter_obj))
}

fn segments_containing(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Segments receiver".into()));
    };
    if vm.heap.host_data::<SegmentsData>(h).is_none() {
        return Err(EcmaError::TypeError("Expected Segments receiver".into()));
    }
    let idx_f = vm.to_number_checked(args.first().copied().unwrap_or_else(JsValue::undefined))?;
    let idx_trunc = idx_f.trunc();
    let idx = if idx_trunc.is_nan() || idx_trunc == 0.0 {
        0usize
    } else if !idx_trunc.is_finite() || idx_trunc < 0.0 {
        return Ok(JsValue::undefined());
    } else {
        idx_trunc as usize
    };
    let found = match vm.heap.host_data::<SegmentsData>(h) {
        Some(sd) => {
            if idx >= input_utf16_len(&sd.input) {
                None
            } else {
                sd.entries
                    .iter()
                    .find(|e| idx >= e.index && idx < e.index + input_utf16_len(&e.segment))
                    .map(|e| (sd.input.clone(), e.clone()))
            }
        }
        None => None,
    };
    match found {
        Some((inp, entry)) => make_segment_obj(vm, &inp, &entry),
        None => Ok(JsValue::undefined()),
    }
}

fn segments_next(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return crate::builtins::make_iter_result(vm, JsValue::undefined(), true);
    };
    let next = match vm.heap.host_data_mut::<SegmentsData>(h) {
        Some(sd) => {
            if let Some(entry) = sd.entries.get(sd.cursor).cloned() {
                sd.cursor += 1;
                Some((sd.input.clone(), entry))
            } else {
                None
            }
        }
        None => None,
    };
    match next {
        Some((inp, entry)) => {
            let val = make_segment_obj(vm, &inp, &entry)?;
            crate::builtins::make_iter_result(vm, val, false)
        }
        None => crate::builtins::make_iter_result(vm, JsValue::undefined(), true),
    }
}

fn seg_resolved_options(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.Segmenter receiver".into(),
        ));
    };
    let Some(d) = vm.heap.host_data::<SegmenterData>(h) else {
        return Err(EcmaError::TypeError(
            "Expected Intl.Segmenter receiver".into(),
        ));
    };
    let (locale, granularity) = (d.locale.clone(), d.granularity.clone());
    let obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    let ls = vm.heap.alloc_string(locale)?;
    let gs = vm.heap.alloc_string(granularity)?;
    let _ = vm.heap.set_property(obj, "locale", ls, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(obj, "granularity", gs, &mut vm.shapes)?;
    Ok(JsValue::from_handle(obj))
}

// ---------------------------------------------------------------------------
// Intl.ListFormat
// ---------------------------------------------------------------------------

struct ListFormatData {
    locale: String,
    kind: String,
    style: String,
}

impl HostData for ListFormatData {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn list_connectors(
    locale: &str,
    kind: &str,
    style: &str,
) -> (&'static str, &'static str, &'static str) {
    let lang = locale.split('-').next().unwrap_or("en");
    if lang == "es" {
        return match (kind, style) {
            ("disjunction", _) => (", ", " o ", " o "),
            ("unit", "narrow") => (" ", " ", " "),
            ("unit", "short") => (", ", " y ", ", "),
            _ => (", ", " y ", " y "),
        };
    }
    match (kind, style) {
        ("disjunction", _) => (", ", " or ", ", or "),
        ("unit", "narrow") => (" ", " ", " "),
        ("unit", _) => (", ", ", ", ", "),
        ("conjunction", "short") => (", ", " & ", ", & "),
        ("conjunction", "narrow") => (", ", ", ", ", "),
        _ => (", ", " and ", ", and "),
    }
}

fn format_list_parts(cfg: &ListFormatData, items: &[String]) -> Vec<(&'static str, String)> {
    let mut parts = Vec::new();
    let (mid, pair, end) = list_connectors(&cfg.locale, &cfg.kind, &cfg.style);
    match items.len() {
        0 => {}
        1 => parts.push(("element", items[0].clone())),
        2 => {
            parts.push(("element", items[0].clone()));
            parts.push(("literal", pair.to_owned()));
            parts.push(("element", items[1].clone()));
        }
        n => {
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    let sep = if idx + 1 == n { end } else { mid };
                    parts.push(("literal", sep.to_owned()));
                }
                parts.push(("element", item.clone()));
            }
        }
    }
    parts
}

fn install_list_format(vm: &mut Vm, intl: Handle, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    create_intl_ctor(vm, intl, "ListFormat", proto, move |vm, this, args| {
        let obj = require_ctor_instance::<ListFormatData>(vm, this, proto, "ListFormat")?;
        let loc = resolve_locale(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?;
        let opts = args.get(1).copied().unwrap_or_else(JsValue::undefined);
        if !opts.is_undefined()
            && !opts.as_handle().is_some_and(|h| {
                matches!(
                    h.kind(),
                    HeapKind::Object
                        | HeapKind::Array
                        | HeapKind::Function
                        | HeapKind::NativeFn
                        | HeapKind::Proxy
                )
            })
        {
            return Err(EcmaError::TypeError(
                "Options argument must be an object".into(),
            ));
        }
        if let Some(lm) = get_opt_str(vm, opts, "localeMatcher")?
            && !matches!(lm.as_str(), "lookup" | "best fit")
        {
            return Err(EcmaError::RangeError(format!(
                "Invalid localeMatcher value '{lm}'"
            )));
        }
        let kind = get_opt_str(vm, opts, "type")?.unwrap_or_else(|| "conjunction".to_owned());
        if !matches!(kind.as_str(), "conjunction" | "disjunction" | "unit") {
            return Err(EcmaError::RangeError(format!(
                "Invalid type value '{kind}' for ListFormat"
            )));
        }
        let style = get_opt_str(vm, opts, "style")?.unwrap_or_else(|| "long".to_owned());
        if !matches!(style.as_str(), "long" | "short" | "narrow") {
            return Err(EcmaError::RangeError(format!(
                "Invalid style value '{style}' for ListFormat"
            )));
        }
        vm.heap.set_host_data(
            obj,
            Box::new(ListFormatData {
                locale: loc.to_tag(),
                kind,
                style,
            }),
        )?;
        Ok(JsValue::from_handle(obj))
    })?;

    attach_methods_meta(
        vm,
        proto,
        &[
            ("format", lf_format, 1),
            ("formatToParts", lf_format_to_parts, 1),
            ("resolvedOptions", lf_resolved_options, 0),
        ],
    )?;
    Ok(())
}

fn close_iterator_silent(vm: &mut Vm, iter_h: Handle) {
    let iter_val = JsValue::from_handle(iter_h);
    if let Ok(ret_fn) = vm.get_property(iter_val, "return")
        && !ret_fn.is_undefined()
        && !ret_fn.is_null()
    {
        let _ = vm.call_value(ret_fn, iter_val, &[]);
    }
}

fn collect_list_strings(vm: &mut Vm, arg: JsValue) -> EcmaResult<Vec<String>> {
    if arg.is_undefined() {
        return Ok(Vec::new());
    }
    let iter_h = make_iterator_handle(vm, arg)?;
    let mut out = Vec::new();
    let root_mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(iter_h));
    loop {
        match next_iterator_value(vm, iter_h) {
            Ok(Some(v)) => {
                let Some(s) = vm.heap.as_str(v) else {
                    close_iterator_silent(vm, iter_h);
                    vm.restore_roots(root_mark);
                    return Err(EcmaError::TypeError(
                        "Iterable element is not a string".into(),
                    ));
                };
                out.push(s.into_owned());
            }
            Ok(None) => break,
            Err(e) => {
                vm.restore_roots(root_mark);
                return Err(e);
            }
        }
    }
    vm.restore_roots(root_mark);
    Ok(out)
}

fn lf_format(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.ListFormat receiver".into(),
        ));
    };
    let items = collect_list_strings(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?;
    let Some(d) = vm.heap.host_data::<ListFormatData>(h) else {
        return Err(EcmaError::TypeError(
            "Expected Intl.ListFormat receiver".into(),
        ));
    };
    let parts = format_list_parts(d, &items);
    let mut out = String::new();
    for (_, v) in parts {
        out.push_str(&v);
    }
    vm.heap.alloc_string(out)
}

fn lf_format_to_parts(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.ListFormat receiver".into(),
        ));
    };
    let items = collect_list_strings(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?;
    let Some(d) = vm.heap.host_data::<ListFormatData>(h) else {
        return Err(EcmaError::TypeError(
            "Expected Intl.ListFormat receiver".into(),
        ));
    };
    let parts = format_list_parts(d, &items);
    let mut arr = Vec::with_capacity(parts.len());
    for (k, v) in parts {
        arr.push(make_part(vm, k, &v)?);
    }
    let ah = vm.heap.alloc_array(arr)?;
    Ok(JsValue::from_handle(ah))
}

fn lf_resolved_options(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.ListFormat receiver".into(),
        ));
    };
    let Some(d) = vm.heap.host_data::<ListFormatData>(h) else {
        return Err(EcmaError::TypeError(
            "Expected Intl.ListFormat receiver".into(),
        ));
    };
    let (locale, kind, style) = (d.locale.clone(), d.kind.clone(), d.style.clone());
    let obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    for (k, v) in [("locale", locale), ("type", kind), ("style", style)] {
        let s = vm.heap.alloc_string(v)?;
        let _ = vm.heap.set_property(obj, k, s, &mut vm.shapes)?;
    }
    Ok(JsValue::from_handle(obj))
}

// ---------------------------------------------------------------------------
// Intl.DisplayNames
// ---------------------------------------------------------------------------

struct DisplayNamesData {
    locale: String,
    kind: String,
    style: String,
    fallback: String,
    language_display: Option<String>,
}

impl HostData for DisplayNamesData {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn lookup_display_name(kind: &str, code: &str) -> Option<&'static str> {
    match kind {
        "language" => match code.to_ascii_lowercase().as_str() {
            "en" => Some("English"),
            "en-us" => Some("American English"),
            "en-gb" => Some("British English"),
            "ms" => Some("Malay"),
            "id" => Some("Indonesian"),
            "ja" => Some("Japanese"),
            "zh" => Some("Chinese"),
            "zh-hans" => Some("Simplified Chinese"),
            "zh-hant" => Some("Traditional Chinese"),
            "ko" => Some("Korean"),
            "fr" => Some("French"),
            "de" => Some("German"),
            "es" => Some("Spanish"),
            "pt" => Some("Portuguese"),
            "it" => Some("Italian"),
            "ar" => Some("Arabic"),
            "ru" => Some("Russian"),
            "hi" => Some("Hindi"),
            "th" => Some("Thai"),
            "vi" => Some("Vietnamese"),
            _ => None,
        },
        "region" => match code.to_ascii_uppercase().as_str() {
            "US" => Some("United States"),
            "GB" => Some("United Kingdom"),
            "MY" => Some("Malaysia"),
            "SG" => Some("Singapore"),
            "ID" => Some("Indonesia"),
            "JP" => Some("Japan"),
            "CN" => Some("China"),
            "TW" => Some("Taiwan"),
            "KR" => Some("South Korea"),
            "DE" => Some("Germany"),
            "FR" => Some("France"),
            "ES" => Some("Spain"),
            "IT" => Some("Italy"),
            "BR" => Some("Brazil"),
            "CA" => Some("Canada"),
            "AU" => Some("Australia"),
            "IN" => Some("India"),
            _ => None,
        },
        "script" => match code.to_ascii_lowercase().as_str() {
            "latn" => Some("Latin"),
            "hans" => Some("Simplified Han"),
            "hant" => Some("Traditional Han"),
            "jpan" => Some("Japanese"),
            "kore" => Some("Korean"),
            "arab" => Some("Arabic"),
            "cyrl" => Some("Cyrillic"),
            "deva" => Some("Devanagari"),
            "thai" => Some("Thai"),
            _ => None,
        },
        "currency" => match code.to_ascii_uppercase().as_str() {
            "AUD" => Some("Australian Dollar"),
            "BRL" => Some("Brazilian Real"),
            "CAD" => Some("Canadian Dollar"),
            "CHF" => Some("Swiss Franc"),
            "CNY" => Some("Chinese Yuan"),
            "EUR" => Some("Euro"),
            "GBP" => Some("British Pound"),
            "HKD" => Some("Hong Kong Dollar"),
            "IDR" => Some("Indonesian Rupiah"),
            "INR" => Some("Indian Rupee"),
            "JPY" => Some("Japanese Yen"),
            "KRW" => Some("South Korean Won"),
            "MXN" => Some("Mexican Peso"),
            "MYR" => Some("Malaysian Ringgit"),
            "NZD" => Some("New Zealand Dollar"),
            "RUB" => Some("Russian Ruble"),
            "SEK" => Some("Swedish Krona"),
            "SGD" => Some("Singapore Dollar"),
            "THB" => Some("Thai Baht"),
            "USD" => Some("US Dollar"),
            "ZAR" => Some("South African Rand"),
            _ => None,
        },
        "calendar" => match code.to_ascii_lowercase().as_str() {
            "buddhist" => Some("Buddhist Calendar"),
            "chinese" => Some("Chinese Calendar"),
            "coptic" => Some("Coptic Calendar"),
            "dangi" => Some("Dangi Calendar"),
            "ethioaa" => Some("Ethiopic Amete Alem Calendar"),
            "ethiopic" => Some("Ethiopic Calendar"),
            "gregory" => Some("Gregorian Calendar"),
            "hebrew" => Some("Hebrew Calendar"),
            "indian" => Some("Indian National Calendar"),
            "islamic" => Some("Islamic Calendar"),
            "islamic-civil" => Some("Islamic Calendar (tabular, civil epoch)"),
            "islamic-tbla" => Some("Islamic Calendar (tabular, astronomical epoch)"),
            "islamic-umalqura" => Some("Islamic Calendar (Umm al-Qura)"),
            "iso8601" => Some("ISO-8601 Calendar"),
            "japanese" => Some("Japanese Calendar"),
            "persian" => Some("Persian Calendar"),
            "roc" => Some("Minguo Calendar"),
            _ => None,
        },
        _ => None,
    }
}

fn install_display_names(vm: &mut Vm, intl: Handle, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    create_intl_ctor(vm, intl, "DisplayNames", proto, move |vm, this, args| {
        let obj = require_ctor_instance::<DisplayNamesData>(vm, this, proto, "DisplayNames")?;
        let loc = resolve_locale(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?;
        let opts = args.get(1).copied().unwrap_or_else(JsValue::undefined);
        if let Some(lm) = get_opt_str(vm, opts, "localeMatcher")?
            && !matches!(lm.as_str(), "lookup" | "best fit")
        {
            return Err(EcmaError::RangeError(format!(
                "Invalid localeMatcher value '{lm}'"
            )));
        }
        let style = get_opt_str(vm, opts, "style")?.unwrap_or_else(|| "long".to_owned());
        if !matches!(style.as_str(), "long" | "short" | "narrow") {
            return Err(EcmaError::RangeError(format!(
                "Invalid style value '{style}' for DisplayNames"
            )));
        }
        let fallback = get_opt_str(vm, opts, "fallback")?.unwrap_or_else(|| "code".to_owned());
        if !matches!(fallback.as_str(), "code" | "none") {
            return Err(EcmaError::RangeError(format!(
                "Invalid fallback value '{fallback}' for DisplayNames"
            )));
        }
        let kind = get_opt_str(vm, opts, "type")?.ok_or_else(|| {
            EcmaError::TypeError("Option 'type' is required for Intl.DisplayNames".into())
        })?;
        if !matches!(
            kind.as_str(),
            "language" | "region" | "script" | "currency" | "calendar" | "dateTimeField"
        ) {
            return Err(EcmaError::RangeError(format!(
                "Invalid type value '{kind}' for DisplayNames"
            )));
        }
        let ld = get_opt_str(vm, opts, "languageDisplay")?.unwrap_or_else(|| "dialect".to_owned());
        if !matches!(ld.as_str(), "dialect" | "standard") {
            return Err(EcmaError::RangeError(format!(
                "Invalid languageDisplay value '{ld}' for DisplayNames"
            )));
        }
        let language_display = if kind == "language" { Some(ld) } else { None };
        vm.heap.set_host_data(
            obj,
            Box::new(DisplayNamesData {
                locale: loc.to_tag(),
                kind,
                style,
                fallback,
                language_display,
            }),
        )?;
        Ok(JsValue::from_handle(obj))
    })?;

    attach_methods_meta(
        vm,
        proto,
        &[
            ("of", dn_of, 1),
            ("resolvedOptions", dn_resolved_options, 0),
        ],
    )?;
    Ok(())
}

fn is_valid_dn_code(kind: &str, code: &str) -> bool {
    match kind {
        "language" => {
            !code.is_empty()
                && super::parse_bcp47(code).is_ok_and(|loc| {
                    loc.calendar.is_none()
                        && loc.collation.is_none()
                        && loc.first_day_of_week.is_none()
                        && loc.hour_cycle.is_none()
                        && loc.numbering_system.is_none()
                        && loc.numeric.is_none()
                        && loc.case_first.is_none()
                        && loc.u_attributes.is_empty()
                        && loc.u_extra.is_empty()
                        && loc.other_extensions.is_empty()
                        && loc.private_use.is_none()
                })
        }
        "region" => {
            (code.len() == 2 && code.bytes().all(|b| b.is_ascii_alphabetic()))
                || (code.len() == 3 && code.bytes().all(|b| b.is_ascii_digit()))
        }
        "script" => code.len() == 4 && code.bytes().all(|b| b.is_ascii_alphabetic()),
        "currency" => code.len() == 3 && code.bytes().all(|b| b.is_ascii_alphabetic()),
        "calendar" => {
            !code.is_empty()
                && code.split('-').all(|s| {
                    (3..=8).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_alphanumeric())
                })
        }
        "dateTimeField" => matches!(
            code,
            "era"
                | "year"
                | "quarter"
                | "month"
                | "weekOfYear"
                | "weekday"
                | "day"
                | "dayPeriod"
                | "hour"
                | "minute"
                | "second"
                | "timeZoneName"
        ),
        _ => false,
    }
}

fn dn_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.DisplayNames receiver".into(),
        ));
    };
    let code = vm.format_value(args.first().copied().unwrap_or_else(JsValue::undefined));
    let Some(d) = vm.heap.host_data::<DisplayNamesData>(h) else {
        return Err(EcmaError::TypeError(
            "Expected Intl.DisplayNames receiver".into(),
        ));
    };
    if !is_valid_dn_code(&d.kind, &code) {
        return Err(EcmaError::RangeError(format!(
            "Invalid code '{code}' for DisplayNames type '{}'",
            d.kind
        )));
    }
    match lookup_display_name(&d.kind, &code) {
        Some(name) => vm.heap.alloc_string(name),
        None if d.fallback == "none" => Ok(JsValue::undefined()),
        None => vm.heap.alloc_string(&code),
    }
}

fn dn_resolved_options(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.DisplayNames receiver".into(),
        ));
    };
    let Some(d) = vm.heap.host_data::<DisplayNamesData>(h) else {
        return Err(EcmaError::TypeError(
            "Expected Intl.DisplayNames receiver".into(),
        ));
    };
    let (locale, kind, style, fallback, language_display) = (
        d.locale.clone(),
        d.kind.clone(),
        d.style.clone(),
        d.fallback.clone(),
        d.language_display.clone(),
    );
    let obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    for (k, v) in [
        ("locale", locale),
        ("style", style),
        ("type", kind),
        ("fallback", fallback),
    ] {
        let s = vm.heap.alloc_string(v)?;
        let _ = vm.heap.set_property(obj, k, s, &mut vm.shapes)?;
    }
    if let Some(ld) = language_display {
        let s = vm.heap.alloc_string(ld)?;
        let _ = vm
            .heap
            .set_property(obj, "languageDisplay", s, &mut vm.shapes)?;
    }
    Ok(JsValue::from_handle(obj))
}

// ---------------------------------------------------------------------------
// Intl.DurationFormat
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct DurationUnitConfig {
    style: String,
    display: String,
}

#[derive(Clone)]
struct DurationFormatData {
    locale: String,
    numbering_system: String,
    style: String,
    units: [DurationUnitConfig; 10],
    fractional_digits: Option<usize>,
}

impl HostData for DurationFormatData {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

const DURATION_FIELDS: [(&str, &str, &str, &str, &str); 10] = [
    ("years", "year", "years", "yr", "y"),
    ("months", "month", "months", "mo", "m"),
    ("weeks", "week", "weeks", "wk", "w"),
    ("days", "day", "days", "day", "d"),
    ("hours", "hour", "hours", "hr", "h"),
    ("minutes", "minute", "minutes", "min", "m"),
    ("seconds", "second", "seconds", "sec", "s"),
    ("milliseconds", "millisecond", "milliseconds", "ms", "ms"),
    (
        "microseconds",
        "microsecond",
        "microseconds",
        "\u{03bc}s",
        "\u{03bc}s",
    ),
    ("nanoseconds", "nanosecond", "nanoseconds", "ns", "ns"),
];

fn get_opt_fractional_digits(vm: &mut Vm, options: JsValue) -> EcmaResult<Option<usize>> {
    if !check_options_arg(options)? {
        return Ok(None);
    }
    let val = vm.get_prop_ic(options, "fractionalDigits", u32::MAX, 0)?;
    if val.is_undefined() {
        return Ok(None);
    }
    let n = vm.to_number(val);
    if !n.is_finite() || n.trunc() < 0.0 || n.trunc() > 9.0 {
        return Err(EcmaError::RangeError(
            "fractionalDigits must be an integer between 0 and 9".into(),
        ));
    }
    Ok(Some(n.trunc() as usize))
}

fn parse_iso_duration_str(raw: &str) -> EcmaResult<([i128; 10], bool)> {
    let err = || EcmaError::RangeError("Invalid ISO 8601 duration string".into());
    let mut s = raw;
    let mut neg = false;
    if let Some(rest) = s.strip_prefix('-').or_else(|| s.strip_prefix('\u{2212}')) {
        neg = true;
        s = rest;
    } else if let Some(rest) = s.strip_prefix('+') {
        s = rest;
    }
    s = s
        .strip_prefix('P')
        .or_else(|| s.strip_prefix('p'))
        .ok_or_else(err)?;
    if s.is_empty() {
        return Err(err());
    }
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut in_time = false;
    let mut vals = [0i128; 10];
    let mut any = false;
    let mut date_rank = 0u8;
    let mut time_rank = 0u8;
    let mut saw_frac = false;
    while i < bytes.len() {
        if bytes[i] == b'T' || bytes[i] == b't' {
            if in_time {
                return Err(err());
            }
            in_time = true;
            i += 1;
            if i == bytes.len() {
                return Err(err());
            }
            continue;
        }
        if saw_frac {
            return Err(err());
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == start || i >= bytes.len() {
            return Err(err());
        }
        let int_part: i128 = s[start..i].parse().map_err(|_| err())?;
        let mut frac_ns: i128 = 0;
        if bytes[i] == b'.' || bytes[i] == b',' {
            if !in_time {
                return Err(err());
            }
            i += 1;
            let fstart = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let flen = i - fstart;
            if flen == 0 || flen > 9 || i >= bytes.len() {
                return Err(err());
            }
            let frac_val: i128 = s[fstart..i].parse().map_err(|_| err())?;
            frac_ns = frac_val * 10i128.pow((9 - flen) as u32);
            saw_frac = true;
        }
        let unit = bytes[i].to_ascii_uppercase();
        i += 1;
        any = true;
        let signed = if neg { -int_part } else { int_part };
        if !in_time {
            let (idx, rank) = match unit {
                b'Y' => (0, 1),
                b'M' => (1, 2),
                b'W' => (2, 3),
                b'D' => (3, 4),
                _ => return Err(err()),
            };
            if rank <= date_rank {
                return Err(err());
            }
            date_rank = rank;
            vals[idx] = signed;
        } else {
            let (idx, rank, scale) = match unit {
                b'H' => (4, 1, 3_600i128),
                b'M' => (5, 2, 60i128),
                b'S' => (6, 3, 1i128),
                _ => return Err(err()),
            };
            if rank <= time_rank {
                return Err(err());
            }
            time_rank = rank;
            vals[idx] = signed;
            if frac_ns != 0 {
                let mut rem = frac_ns * scale;
                let extra_s = rem / 1_000_000_000;
                rem %= 1_000_000_000;
                if extra_s != 0 {
                    vals[6] = vals[6]
                        .checked_add(if neg { -extra_s } else { extra_s })
                        .ok_or_else(err)?;
                }
                let ms = rem / 1_000_000;
                rem %= 1_000_000;
                let us = rem / 1_000;
                let ns = rem % 1_000;
                vals[7] = if neg { -ms } else { ms };
                vals[8] = if neg { -us } else { us };
                vals[9] = if neg { -ns } else { ns };
            }
        }
    }
    if !any {
        return Err(err());
    }
    let has_nonzero = vals.iter().any(|&v| v != 0);
    Ok((vals, neg && has_nonzero))
}

fn read_duration_record(vm: &mut Vm, duration: JsValue) -> EcmaResult<([i128; 10], bool)> {
    if let Some(s) = vm.heap.as_str(duration) {
        return parse_iso_duration_str(&s);
    }
    let is_obj = duration.as_handle().is_some_and(|h| {
        matches!(
            h.kind(),
            crate::value::HeapKind::Object | crate::value::HeapKind::Array
        )
    });
    if !is_obj {
        return Err(EcmaError::TypeError(
            "Duration argument must be an object".into(),
        ));
    }
    if let Some(h) = duration.as_handle()
        && let Some(td) = vm
            .heap
            .host_data::<crate::builtins::temporal::TemporalDurationData>(h)
    {
        let raw = [
            td.years,
            td.months,
            td.weeks,
            td.days,
            td.hours,
            td.minutes,
            td.seconds,
            td.milliseconds,
            td.microseconds,
            td.nanoseconds,
        ];
        let mut vals = [0i128; 10];
        let mut neg = false;
        for (i, &n) in raw.iter().enumerate() {
            if n < 0.0 {
                neg = true;
            }
            vals[i] = if n == 0.0 { 0i128 } else { n as i128 };
        }
        let has_nonzero = vals.iter().any(|&v| v != 0);
        return Ok((vals, neg && has_nonzero));
    }
    let mut vals = [0i128; 10];
    let mut sign: i8 = 0;
    let mut any_defined = false;
    for (idx, &(key, _, _, _, _)) in DURATION_FIELDS.iter().enumerate() {
        let v = vm.get_prop_ic(duration, key, u32::MAX, 0)?;
        if v.is_undefined() {
            continue;
        }
        any_defined = true;
        let n = vm.to_number_checked(v)?;
        if !n.is_finite() || n.fract() != 0.0 {
            return Err(EcmaError::RangeError(format!(
                "Invalid duration value for '{key}'"
            )));
        }
        if idx <= 2 && n.abs() >= 4_294_967_296.0 {
            return Err(EcmaError::RangeError(
                "Duration years/months/weeks out of range".into(),
            ));
        }
        if idx > 2 && n.abs() >= 1e30 {
            return Err(EcmaError::RangeError(
                "Duration time fields out of range".into(),
            ));
        }
        let val = if n == 0.0 { 0i128 } else { n as i128 };
        if val > 0 {
            if sign < 0 {
                return Err(EcmaError::RangeError(
                    "Mixed positive and negative duration fields".into(),
                ));
            }
            sign = 1;
        } else if val < 0 {
            if sign > 0 {
                return Err(EcmaError::RangeError(
                    "Mixed positive and negative duration fields".into(),
                ));
            }
            sign = -1;
        }
        vals[idx] = val;
    }
    if !any_defined {
        return Err(EcmaError::TypeError(
            "Invalid duration-like object: no valid duration fields".into(),
        ));
    }

    // IsValidDurationRecord (ECMA-262 / Temporal) bounds check.
    const MAX_SECS: i128 = 9_007_199_254_740_992; // 2^53
    let total_ns: Option<i128> = (|| {
        let mut s = vals[3].abs().checked_mul(86_400)?;
        s = s.checked_add(vals[4].abs().checked_mul(3_600)?)?;
        s = s.checked_add(vals[5].abs().checked_mul(60)?)?;
        s = s.checked_add(vals[6].abs())?;
        let extra_s = vals[7]
            .abs()
            .checked_div(1_000)?
            .checked_add(vals[8].abs().checked_div(1_000_000)?)?
            .checked_add(vals[9].abs().checked_div(1_000_000_000)?)?;
        let rem_ns = (vals[7].abs() % 1_000)
            .checked_mul(1_000_000)?
            .checked_add((vals[8].abs() % 1_000_000).checked_mul(1_000)?)?
            .checked_add(vals[9].abs() % 1_000_000_000)?;
        let carry_s = rem_ns / 1_000_000_000;
        let total_s = s.checked_add(extra_s)?.checked_add(carry_s)?;
        if total_s >= MAX_SECS {
            None
        } else {
            Some(total_s)
        }
    })();
    if total_ns.is_none() {
        return Err(EcmaError::RangeError(
            "Duration time fields out of range".into(),
        ));
    }

    Ok((vals, sign < 0))
}

fn format_grouped_i128(mag: i128) -> String {
    let digits = format!("{mag}");
    if digits.len() <= 3 {
        return digits;
    }
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn truncate_fraction(full: &str, fractional_digits: Option<usize>, has_rem: bool) -> String {
    match fractional_digits {
        Some(0) => String::new(),
        Some(fd) => full[..fd.min(full.len())].to_owned(),
        None => {
            if !has_rem {
                String::new()
            } else {
                full.trim_end_matches('0').to_owned()
            }
        }
    }
}

fn format_duration_parts(
    vm: &mut Vm,
    data: &DurationFormatData,
    duration: JsValue,
) -> EcmaResult<Vec<(&'static str, String, Option<&'static str>)>> {
    let (vals, is_negative) = read_duration_record(vm, duration)?;
    let mut parts = Vec::new();
    let mut emitted_any = false;
    let mut need_sign = is_negative;

    let push_sep = |parts: &mut Vec<(&'static str, String, Option<&'static str>)>,
                    emitted: bool,
                    style: &str| {
        if emitted {
            parts.push((
                "literal",
                if style == "narrow" { " " } else { ", " }.to_owned(),
                None,
            ));
        }
    };

    let push_unit = |parts: &mut Vec<(&'static str, String, Option<&'static str>)>,
                     idx: usize,
                     mag: i128,
                     unit_style: &str,
                     with_sign: bool| {
        let &(_, singular, plural, short, narrow) = &DURATION_FIELDS[idx];
        if with_sign {
            parts.push(("minusSign", "-".to_owned(), Some(singular)));
        }
        parts.push(("integer", format_grouped_i128(mag), Some(singular)));
        if unit_style != "narrow" {
            parts.push(("literal", " ".to_owned(), Some(singular)));
        }
        let label = match unit_style {
            "short" if idx == 3 => {
                if mag == 1 {
                    singular
                } else {
                    plural
                }
            }
            "short" => short,
            "narrow" => narrow,
            _ => {
                if mag == 1 {
                    singular
                } else {
                    plural
                }
            }
        };
        parts.push(("unit", label.to_owned(), Some(singular)));
    };

    let mut idx = 0usize;
    while idx < 10 {
        let cfg = &data.units[idx];
        let is_numeric_like = matches!(cfg.style.as_str(), "numeric" | "2-digit");
        let next_is_numeric = idx + 1 < 10 && data.units[idx + 1].style == "numeric";

        if matches!(idx, 6..=8) && next_is_numeric {
            let (raw_sub, scale, width) = match idx {
                6 => (
                    vals[7].abs() * 1_000_000 + vals[8].abs() * 1_000 + vals[9].abs(),
                    1_000_000_000i128,
                    9usize,
                ),
                7 => (vals[8].abs() * 1_000 + vals[9].abs(), 1_000_000i128, 6usize),
                _ => (vals[9].abs(), 1_000i128, 3usize),
            };
            let carry = raw_sub / scale;
            let rem = raw_sub % scale;
            let int_val = vals[idx].abs() + carry;
            if int_val == 0 && rem == 0 && cfg.display == "auto" {
                break;
            }
            push_sep(&mut parts, emitted_any, &data.style);
            let &(_, singular, plural, short, narrow) = &DURATION_FIELDS[idx];
            if need_sign {
                parts.push(("minusSign", "-".to_owned(), Some(singular)));
            }
            let int_str = if cfg.style == "2-digit" {
                format!("{int_val:02}")
            } else {
                format_grouped_i128(int_val)
            };
            parts.push(("integer", int_str, Some(singular)));
            let full_frac = format!("{rem:0width$}");
            let frac_str = truncate_fraction(&full_frac, data.fractional_digits, rem != 0);
            if !frac_str.is_empty() {
                parts.push(("decimal", ".".to_owned(), Some(singular)));
                parts.push(("fraction", frac_str, Some(singular)));
            }
            if !is_numeric_like {
                if cfg.style != "narrow" {
                    parts.push(("literal", " ".to_owned(), Some(singular)));
                }
                let label = match cfg.style.as_str() {
                    "short" => short,
                    "narrow" => narrow,
                    _ => {
                        if int_val == 1 && rem == 0 {
                            singular
                        } else {
                            plural
                        }
                    }
                };
                parts.push(("unit", label.to_owned(), Some(singular)));
            }
            break;
        }

        if !is_numeric_like {
            let mag = vals[idx].abs();
            if mag == 0 && cfg.display == "auto" {
                idx += 1;
                continue;
            }
            push_sep(&mut parts, emitted_any, &data.style);
            push_unit(&mut parts, idx, mag, &cfg.style, need_sign);
            need_sign = false;
            emitted_any = true;
            idx += 1;
            continue;
        }

        // Numeric / 2-digit group (hours/minutes/seconds and optional sub-seconds).
        let raw_sub_ns = vals[7].abs() * 1_000_000 + vals[8].abs() * 1_000 + vals[9].abs();
        let carry_s = raw_sub_ns / 1_000_000_000;
        let rem_ns = raw_sub_ns % 1_000_000_000;
        let has_sub_seconds = raw_sub_ns != 0;
        let show_hours = idx == 4 && (vals[4] != 0 || data.units[4].display != "auto");
        let show_seconds =
            idx <= 6 && (vals[6] != 0 || has_sub_seconds || data.units[6].display != "auto");
        let show_minutes = idx <= 5
            && (vals[5] != 0 || data.units[5].display != "auto" || (show_hours && show_seconds));

        if idx == 4 && (show_hours || show_minutes || show_seconds) {
            push_sep(&mut parts, emitted_any, &data.style);
            let mut emitted_num = false;
            if show_hours {
                if need_sign {
                    parts.push(("minusSign", "-".to_owned(), Some("hour")));
                    need_sign = false;
                }
                let h = vals[4].abs();
                let h_s = if data.units[4].style == "2-digit" {
                    format!("{h:02}")
                } else {
                    format!("{h}")
                };
                parts.push(("integer", h_s, Some("hour")));
                emitted_num = true;
            }
            if show_minutes {
                if emitted_num {
                    parts.push(("literal", ":".to_owned(), None));
                }
                if need_sign {
                    parts.push(("minusSign", "-".to_owned(), Some("minute")));
                    need_sign = false;
                }
                let m = vals[5].abs();
                let m_s = if data.units[5].style == "2-digit" {
                    format!("{m:02}")
                } else {
                    format!("{m}")
                };
                parts.push(("integer", m_s, Some("minute")));
                emitted_num = true;
            }
            if show_seconds {
                if emitted_num {
                    parts.push(("literal", ":".to_owned(), None));
                }
                if need_sign {
                    parts.push(("minusSign", "-".to_owned(), Some("second")));
                }
                let s = vals[6].abs() + carry_s;
                let s_s = if data.units[6].style == "2-digit" {
                    format!("{s:02}")
                } else {
                    format!("{s}")
                };
                parts.push(("integer", s_s, Some("second")));
                let full = format!("{rem_ns:09}");
                let frac_str = truncate_fraction(&full, data.fractional_digits, rem_ns != 0);
                if !frac_str.is_empty() {
                    parts.push(("decimal", ".".to_owned(), Some("second")));
                    parts.push(("fraction", frac_str, Some("second")));
                }
            }
            break;
        }

        // Standalone numeric start at minutes/seconds/subseconds.
        if idx == 5 && (vals[5] != 0 || cfg.display != "auto") {
            push_sep(&mut parts, emitted_any, &data.style);
            if need_sign {
                parts.push(("minusSign", "-".to_owned(), Some("minute")));
            }
            let m = vals[5].abs();
            let s = vals[6].abs();
            parts.push(("integer", format!("{m}"), Some("minute")));
            if show_seconds {
                parts.push(("literal", ":".to_owned(), None));
                parts.push(("integer", format!("{s:02}"), Some("second")));
            }
            break;
        }

        let mag = vals[idx].abs();
        if mag == 0 && cfg.display == "auto" {
            idx += 1;
            continue;
        }
        push_sep(&mut parts, emitted_any, &data.style);
        push_unit(&mut parts, idx, mag, "short", need_sign);
        need_sign = false;
        emitted_any = true;
        idx += 1;
    }

    Ok(parts)
}

fn install_duration_format(vm: &mut Vm, intl: Handle, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    create_intl_ctor(vm, intl, "DurationFormat", proto, move |vm, this, args| {
        let obj = require_ctor_instance::<DurationFormatData>(vm, this, proto, "DurationFormat")?;
        let mut loc = resolve_locale(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?;
        let opts = args.get(1).copied().unwrap_or_else(JsValue::undefined);
        if let Some(lm) = get_opt_str(vm, opts, "localeMatcher")?
            && !matches!(lm.as_str(), "lookup" | "best fit")
        {
            return Err(EcmaError::RangeError(format!(
                "Invalid localeMatcher value '{lm}'"
            )));
        }

        let opt_nu = get_opt_str(vm, opts, "numberingSystem")?;
        if let Some(nu) = &opt_nu
            && !super::locale::is_valid_unicode_type(nu)
        {
            return Err(EcmaError::RangeError(format!(
                "Invalid numberingSystem value '{nu}'"
            )));
        }
        let loc_nu_valid = loc
            .numbering_system
            .as_deref()
            .filter(|nu| is_supported_numbering_system(nu))
            .map(str::to_owned);
        let opt_nu_valid = opt_nu
            .as_deref()
            .map(str::to_ascii_lowercase)
            .filter(|nu| is_supported_numbering_system(nu));
        let numbering_system = match (opt_nu_valid, loc_nu_valid) {
            (Some(on), Some(ln)) if on == ln => on,
            (Some(on), _) => {
                loc.numbering_system = None;
                on
            }
            (None, Some(ln)) => ln,
            (None, None) => {
                loc.numbering_system = None;
                "latn".to_owned()
            }
        };

        let style = get_opt_str(vm, opts, "style")?.unwrap_or_else(|| "short".to_owned());
        if !matches!(style.as_str(), "long" | "short" | "narrow" | "digital") {
            return Err(EcmaError::RangeError(format!(
                "Invalid style value '{style}' for DurationFormat"
            )));
        }

        let mut prev_style = String::new();
        let mut units_vec: Vec<DurationUnitConfig> = Vec::with_capacity(10);
        for (idx, &(key, _, _, _, _)) in DURATION_FIELDS.iter().enumerate() {
            let opt_u_style = get_opt_str(vm, opts, key)?;
            let allowed: &[&str] = match idx {
                0..=3 => &["long", "short", "narrow"],
                4..=6 => &["long", "short", "narrow", "numeric", "2-digit"],
                _ => &["long", "short", "narrow", "numeric"],
            };
            if let Some(us) = &opt_u_style
                && !allowed.contains(&us.as_str())
            {
                return Err(EcmaError::RangeError(format!(
                    "Invalid style value '{us}' for '{key}'"
                )));
            }
            let prev_is_numeric = matches!(prev_style.as_str(), "numeric" | "2-digit");
            let u_style = if let Some(us) = opt_u_style {
                if prev_is_numeric && !matches!(us.as_str(), "numeric" | "2-digit") {
                    return Err(EcmaError::RangeError(format!(
                        "Invalid style '{us}' for '{key}' following numeric unit"
                    )));
                }
                us
            } else if prev_is_numeric {
                if matches!(idx, 5 | 6) {
                    "2-digit".to_owned()
                } else {
                    "numeric".to_owned()
                }
            } else if style == "digital" {
                match idx {
                    0..=3 => "short".to_owned(),
                    4 => "numeric".to_owned(),
                    5 | 6 => "2-digit".to_owned(),
                    _ => "numeric".to_owned(),
                }
            } else {
                style.clone()
            };

            let display_key = format!("{key}Display");
            let opt_disp = get_opt_str(vm, opts, &display_key)?;
            if let Some(d) = &opt_disp
                && !matches!(d.as_str(), "auto" | "always")
            {
                return Err(EcmaError::RangeError(format!(
                    "Invalid display value '{d}' for '{display_key}'"
                )));
            }
            let default_disp = if matches!(u_style.as_str(), "numeric" | "2-digit")
                && (style == "digital" && matches!(idx, 4..=6))
            {
                "always"
            } else {
                "auto"
            };
            let u_display = opt_disp.unwrap_or_else(|| default_disp.to_owned());

            prev_style = u_style.clone();
            units_vec.push(DurationUnitConfig {
                style: u_style,
                display: u_display,
            });
        }

        let fractional_digits = get_opt_fractional_digits(vm, opts)?;
        let Ok(units): Result<[DurationUnitConfig; 10], _> = units_vec.try_into() else {
            return Err(EcmaError::TypeError("Internal DurationFormat error".into()));
        };

        vm.heap.set_host_data(
            obj,
            Box::new(DurationFormatData {
                locale: loc.to_tag(),
                numbering_system,
                style,
                units,
                fractional_digits,
            }),
        )?;
        Ok(JsValue::from_handle(obj))
    })?;

    attach_methods_meta(
        vm,
        proto,
        &[
            ("format", df_format, 1),
            ("formatToParts", df_format_to_parts, 1),
            ("resolvedOptions", df_resolved_options, 0),
        ],
    )?;
    Ok(())
}

fn df_format(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.DurationFormat receiver".into(),
        ));
    };
    let data = match vm.heap.host_data::<DurationFormatData>(h) {
        Some(d) => d.clone(),
        None => {
            return Err(EcmaError::TypeError(
                "Expected Intl.DurationFormat receiver".into(),
            ));
        }
    };
    let dur = args.first().copied().unwrap_or_else(JsValue::undefined);
    let parts = format_duration_parts(vm, &data, dur)?;
    let mut out = String::new();
    for (_, v, _) in parts {
        out.push_str(&v);
    }
    vm.heap.alloc_string(out)
}

fn df_format_to_parts(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.DurationFormat receiver".into(),
        ));
    };
    let data = match vm.heap.host_data::<DurationFormatData>(h) {
        Some(d) => d.clone(),
        None => {
            return Err(EcmaError::TypeError(
                "Expected Intl.DurationFormat receiver".into(),
            ));
        }
    };
    let dur = args.first().copied().unwrap_or_else(JsValue::undefined);
    let parts = format_duration_parts(vm, &data, dur)?;
    let mut arr = Vec::with_capacity(parts.len());
    for (k, v, unit) in parts {
        let part = make_part(vm, k, &v)?;
        if let Some(u) = unit
            && let Some(ph) = part.as_handle()
        {
            let us = vm.heap.alloc_string(u.to_owned())?;
            let _ = vm.heap.set_property(ph, "unit", us, &mut vm.shapes)?;
        }
        arr.push(part);
    }
    let ah = vm.heap.alloc_array(arr)?;
    Ok(JsValue::from_handle(ah))
}

fn df_resolved_options(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.DurationFormat receiver".into(),
        ));
    };
    let Some(d) = vm.heap.host_data::<DurationFormatData>(h).cloned() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.DurationFormat receiver".into(),
        ));
    };
    let obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    let ls = vm.heap.alloc_string(d.locale)?;
    let ns = vm.heap.alloc_string(d.numbering_system)?;
    let ss = vm.heap.alloc_string(d.style)?;
    let _ = vm.heap.set_property(obj, "locale", ls, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(obj, "numberingSystem", ns, &mut vm.shapes)?;
    let _ = vm.heap.set_property(obj, "style", ss, &mut vm.shapes)?;
    for (idx, &(key, _, _, _, _)) in DURATION_FIELDS.iter().enumerate() {
        let u_s = vm.heap.alloc_string(d.units[idx].style.clone())?;
        let d_s = vm.heap.alloc_string(d.units[idx].display.clone())?;
        let _ = vm.heap.set_property(obj, key, u_s, &mut vm.shapes)?;
        let disp_key = format!("{key}Display");
        let _ = vm.heap.set_property(obj, &disp_key, d_s, &mut vm.shapes)?;
    }
    if let Some(fd) = d.fractional_digits {
        let _ = vm.heap.set_property(
            obj,
            "fractionalDigits",
            JsValue::from_int(fd as i32),
            &mut vm.shapes,
        )?;
    }
    Ok(JsValue::from_handle(obj))
}
