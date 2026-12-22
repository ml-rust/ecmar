//! ECMA-402 segmentation, list, display-name, and duration built-ins:
//! `Intl.Segmenter`, `Intl.ListFormat`, `Intl.DisplayNames`, and `Intl.DurationFormat`.

use crate::builtins::iterator::{make_iterator_handle, next_iterator_value};
use crate::error::{EcmaError, EcmaResult};
use crate::property::HostData;
use crate::value::{Handle, JsValue};
use crate::vm::Vm;

use super::{
    attach_methods_meta, create_intl_ctor, get_opt_str, make_part, require_ctor_instance,
    resolve_locale, set_fn_meta,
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
                    while end < chars.len()
                        && (chars[end].1.is_alphanumeric()
                            || chars[end].1 == '_'
                            || continues_grapheme(chars[end - 1].1, chars[end].1))
                    {
                        end += 1;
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

fn make_segment_obj(vm: &mut Vm, input: &str, entry: &SegmentEntry) -> EcmaResult<JsValue> {
    let obj = vm.heap.alloc_object(vm.object_proto)?;
    let seg = vm.heap.alloc_string(&entry.segment)?;
    let inp = vm.heap.alloc_string(input)?;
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
        let loc = resolve_locale(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?;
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
    let input = vm.format_value(args.first().copied().unwrap_or_else(JsValue::undefined));
    let Some(d) = vm.heap.host_data::<SegmenterData>(h) else {
        return Err(EcmaError::TypeError(
            "Expected Intl.Segmenter receiver".into(),
        ));
    };
    let entries = split_segments(&input, &d.granularity);
    let segs_obj = vm.heap.alloc_object(vm.object_proto)?;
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
    if let Some(sym_ctor) = vm.globals.get("Symbol").copied() {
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
    let iter_obj = vm.heap.alloc_object(vm.object_proto)?;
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
            if idx >= sd.input.encode_utf16().count() {
                None
            } else {
                sd.entries
                    .iter()
                    .find(|e| idx >= e.index && idx < e.index + e.segment.encode_utf16().count())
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
    let obj = vm.heap.alloc_object(vm.object_proto)?;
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

fn list_connectors(kind: &str, style: &str) -> (&'static str, &'static str, &'static str) {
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
    let (mid, pair, end) = list_connectors(&cfg.kind, &cfg.style);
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
    let obj = vm.heap.alloc_object(vm.object_proto)?;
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
            "USD" => Some("US Dollar"),
            "EUR" => Some("Euro"),
            "GBP" => Some("British Pound"),
            "JPY" => Some("Japanese Yen"),
            "CNY" => Some("Chinese Yuan"),
            "MYR" => Some("Malaysian Ringgit"),
            "SGD" => Some("Singapore Dollar"),
            "IDR" => Some("Indonesian Rupiah"),
            "KRW" => Some("South Korean Won"),
            "INR" => Some("Indian Rupee"),
            "AUD" => Some("Australian Dollar"),
            "CAD" => Some("Canadian Dollar"),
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
        vm.heap.set_host_data(
            obj,
            Box::new(DisplayNamesData {
                locale: loc.to_tag(),
                kind,
                style,
                fallback,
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
        "language" => !code.is_empty() && super::parse_bcp47(code).is_ok(),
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
    let name = lookup_display_name(&d.kind, &code).unwrap_or(&code);
    vm.heap.alloc_string(name)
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
    let (locale, kind, style, fallback) = (
        d.locale.clone(),
        d.kind.clone(),
        d.style.clone(),
        d.fallback.clone(),
    );
    let obj = vm.heap.alloc_object(vm.object_proto)?;
    for (k, v) in [
        ("locale", locale),
        ("style", style),
        ("type", kind),
        ("fallback", fallback),
    ] {
        let s = vm.heap.alloc_string(v)?;
        let _ = vm.heap.set_property(obj, k, s, &mut vm.shapes)?;
    }
    Ok(JsValue::from_handle(obj))
}

// ---------------------------------------------------------------------------
// Intl.DurationFormat
// ---------------------------------------------------------------------------

struct DurationFormatData {
    locale: String,
    style: String,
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

fn format_duration_parts(
    vm: &mut Vm,
    style: &str,
    duration: JsValue,
) -> EcmaResult<Vec<(&'static str, String)>> {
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
    let mut parts = Vec::new();
    if style == "digital" {
        let mut h = 0i64;
        let mut m = 0i64;
        let mut s = 0i64;
        for (key, target) in [("hours", &mut h), ("minutes", &mut m), ("seconds", &mut s)] {
            let v = vm.get_prop_ic(duration, key, u32::MAX, 0)?;
            if !v.is_undefined() {
                *target = vm.to_number(v).trunc() as i64;
            }
        }
        parts.push(("integer", format!("{h}")));
        parts.push(("literal", ":".to_owned()));
        parts.push(("integer", format!("{m:02}")));
        parts.push(("literal", ":".to_owned()));
        parts.push(("integer", format!("{s:02}")));
        return Ok(parts);
    }

    let mut emitted = 0usize;
    for &(key, singular, plural, short, narrow) in &DURATION_FIELDS {
        let v = vm.get_prop_ic(duration, key, u32::MAX, 0)?;
        if v.is_undefined() {
            continue;
        }
        let n = vm.to_number(v);
        if n == 0.0 || !n.is_finite() {
            continue;
        }
        if emitted > 0 {
            parts.push((
                "literal",
                if style == "narrow" { " " } else { ", " }.to_owned(),
            ));
        }
        let num_s = if n.fract() == 0.0 {
            format!("{}", n as i64)
        } else {
            format!("{n}")
        };
        let label = match style {
            "short" => short,
            "narrow" => narrow,
            _ => {
                if n.abs() == 1.0 {
                    singular
                } else {
                    plural
                }
            }
        };
        parts.push(("integer", num_s));
        if style != "narrow" {
            parts.push(("literal", " ".to_owned()));
        }
        parts.push(("unit", label.to_owned()));
        emitted += 1;
    }
    Ok(parts)
}

fn install_duration_format(vm: &mut Vm, intl: Handle, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    create_intl_ctor(vm, intl, "DurationFormat", proto, move |vm, this, args| {
        let obj = require_ctor_instance::<DurationFormatData>(vm, this, proto, "DurationFormat")?;
        let loc = resolve_locale(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?;
        let opts = args.get(1).copied().unwrap_or_else(JsValue::undefined);
        if let Some(lm) = get_opt_str(vm, opts, "localeMatcher")?
            && !matches!(lm.as_str(), "lookup" | "best fit")
        {
            return Err(EcmaError::RangeError(format!(
                "Invalid localeMatcher value '{lm}'"
            )));
        }
        let style = get_opt_str(vm, opts, "style")?.unwrap_or_else(|| "short".to_owned());
        if !matches!(style.as_str(), "long" | "short" | "narrow" | "digital") {
            return Err(EcmaError::RangeError(format!(
                "Invalid style value '{style}' for DurationFormat"
            )));
        }
        vm.heap.set_host_data(
            obj,
            Box::new(DurationFormatData {
                locale: loc.to_tag(),
                style,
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
    let style = match vm.heap.host_data::<DurationFormatData>(h) {
        Some(d) => d.style.clone(),
        None => {
            return Err(EcmaError::TypeError(
                "Expected Intl.DurationFormat receiver".into(),
            ));
        }
    };
    let dur = args.first().copied().unwrap_or_else(JsValue::undefined);
    let parts = format_duration_parts(vm, &style, dur)?;
    let mut out = String::new();
    for (_, v) in parts {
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
    let style = match vm.heap.host_data::<DurationFormatData>(h) {
        Some(d) => d.style.clone(),
        None => {
            return Err(EcmaError::TypeError(
                "Expected Intl.DurationFormat receiver".into(),
            ));
        }
    };
    let dur = args.first().copied().unwrap_or_else(JsValue::undefined);
    let parts = format_duration_parts(vm, &style, dur)?;
    let mut arr = Vec::with_capacity(parts.len());
    for (k, v) in parts {
        arr.push(make_part(vm, k, &v)?);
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
    let Some(d) = vm.heap.host_data::<DurationFormatData>(h) else {
        return Err(EcmaError::TypeError(
            "Expected Intl.DurationFormat receiver".into(),
        ));
    };
    let (locale, style) = (d.locale.clone(), d.style.clone());
    let obj = vm.heap.alloc_object(vm.object_proto)?;
    let ls = vm.heap.alloc_string(locale)?;
    let ss = vm.heap.alloc_string(style)?;
    let _ = vm.heap.set_property(obj, "locale", ls, &mut vm.shapes)?;
    let _ = vm.heap.set_property(obj, "style", ss, &mut vm.shapes)?;
    Ok(JsValue::from_handle(obj))
}
