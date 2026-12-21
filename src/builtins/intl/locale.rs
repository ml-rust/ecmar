//! BCP 47 locale parser, canonicalizer, likely-subtags resolver, and `Intl.Locale`.

use crate::error::{EcmaError, EcmaResult};
use crate::heap::HeapObject;
use crate::property::HostData;
use crate::value::{Handle, JsValue};
use crate::vm::Vm;

use super::{attach_methods, create_intl_ctor, ctor_instance, get_opt_bool, get_opt_str};

/// Parsed representation of a BCP 47 locale tag with Unicode extension fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedLocale {
    pub(crate) language: String,
    pub(crate) script: Option<String>,
    pub(crate) region: Option<String>,
    pub(crate) calendar: Option<String>,
    pub(crate) collation: Option<String>,
    pub(crate) hour_cycle: Option<String>,
    pub(crate) numbering_system: Option<String>,
    pub(crate) numeric: Option<bool>,
    pub(crate) case_first: Option<String>,
}

impl ParsedLocale {
    /// Returns the base language-script-region tag without `-u-` extensions.
    pub(crate) fn base_name(&self) -> String {
        let mut out = self.language.clone();
        if let Some(script) = &self.script {
            out.push('-');
            out.push_str(script);
        }
        if let Some(region) = &self.region {
            out.push('-');
            out.push_str(region);
        }
        out
    }

    /// Formats the canonical BCP 47 tag including sorted `-u-` extension keys.
    pub(crate) fn to_tag(&self) -> String {
        let mut out = self.base_name();
        let mut ext = Vec::new();
        if let Some(cal) = &self.calendar {
            ext.push(format!("ca-{cal}"));
        }
        if let Some(col) = &self.collation {
            ext.push(format!("co-{col}"));
        }
        if let Some(hc) = &self.hour_cycle {
            ext.push(format!("hc-{hc}"));
        }
        if let Some(kf) = &self.case_first {
            ext.push(format!("kf-{kf}"));
        }
        if let Some(kn) = self.numeric {
            ext.push(if kn {
                "kn".to_owned()
            } else {
                "kn-false".to_owned()
            });
        }
        if let Some(nu) = &self.numbering_system {
            ext.push(format!("nu-{nu}"));
        }
        if !ext.is_empty() {
            out.push_str("-u-");
            out.push_str(&ext.join("-"));
        }
        out
    }

    /// Adds likely `script` and `region` subtags when omitted.
    pub(crate) fn maximized(&self) -> Self {
        let mut next = self.clone();
        let (def_script, def_region) = likely_subtags(&next.language, next.region.as_deref());
        if next.script.is_none()
            && let Some(s) = def_script
        {
            next.script = Some(s.to_owned());
        }
        if next.region.is_none()
            && let Some(r) = def_region
        {
            next.region = Some(r.to_owned());
        }
        next
    }

    /// Removes redundant `script` and `region` subtags that match likely defaults.
    pub(crate) fn minimized(&self) -> Self {
        let max = self.maximized();
        let (def_script, def_region) = likely_subtags(&max.language, None);
        let mut next = max.clone();
        if next.script.as_deref() == def_script {
            next.script = None;
        }
        if next.region.as_deref() == def_region {
            next.region = None;
        }
        next
    }
}

/// Host data attached to `Intl.Locale` instances.
pub(crate) struct LocaleData(pub(crate) ParsedLocale);

impl HostData for LocaleData {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// Returns `(likely_script, likely_region)` for common languages.
fn likely_subtags(
    lang: &str,
    region: Option<&str>,
) -> (Option<&'static str>, Option<&'static str>) {
    match lang {
        "en" => (Some("Latn"), Some("US")),
        "zh" => match region {
            Some("TW" | "HK" | "MO") => (Some("Hant"), Some("TW")),
            _ => (Some("Hans"), Some("CN")),
        },
        "ja" => (Some("Jpan"), Some("JP")),
        "ko" => (Some("Kore"), Some("KR")),
        "ar" => (Some("Arab"), Some("EG")),
        "hi" => (Some("Deva"), Some("IN")),
        "ru" => (Some("Cyrl"), Some("RU")),
        "de" => (Some("Latn"), Some("DE")),
        "fr" => (Some("Latn"), Some("FR")),
        "es" => (Some("Latn"), Some("ES")),
        "pt" => (Some("Latn"), Some("BR")),
        "it" => (Some("Latn"), Some("IT")),
        "nl" => (Some("Latn"), Some("NL")),
        "pl" => (Some("Latn"), Some("PL")),
        "uk" => (Some("Cyrl"), Some("UA")),
        "cs" => (Some("Latn"), Some("CZ")),
        "ms" => (Some("Latn"), Some("MY")),
        "id" => (Some("Latn"), Some("ID")),
        "th" => (Some("Thai"), Some("TH")),
        "vi" => (Some("Latn"), Some("VN")),
        "tr" => (Some("Latn"), Some("TR")),
        "sv" => (Some("Latn"), Some("SE")),
        _ => (None, None),
    }
}

fn title_case(s: &str) -> String {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out = String::with_capacity(s.len());
    for c in first.to_uppercase() {
        out.push(c);
    }
    for c in chars {
        for lc in c.to_lowercase() {
            out.push(lc);
        }
    }
    out
}

fn is_valid_subtag(part: &str) -> bool {
    !part.is_empty() && part.len() <= 8 && part.bytes().all(|b| b.is_ascii_alphanumeric())
}

fn is_valid_language_subtag(part: &str) -> bool {
    matches!(part.len(), 2..=3 | 5..=8) && part.bytes().all(|b| b.is_ascii_alphabetic())
}

fn is_valid_script_subtag(part: &str) -> bool {
    part.len() == 4 && part.bytes().all(|b| b.is_ascii_alphabetic())
}

fn is_valid_region_subtag(part: &str) -> bool {
    (part.len() == 2 && part.bytes().all(|b| b.is_ascii_alphabetic()))
        || (part.len() == 3 && part.bytes().all(|b| b.is_ascii_digit()))
}

/// Parses and validates a BCP 47 locale tag string.
pub(crate) fn parse_bcp47(raw: &str) -> EcmaResult<ParsedLocale> {
    let trimmed = raw.trim().replace('_', "-");
    if trimmed.is_empty() {
        return Err(EcmaError::RangeError("Empty locale tag".into()));
    }
    let parts: Vec<&str> = trimmed.split('-').collect();
    if parts.iter().any(|p| !is_valid_subtag(p)) {
        return Err(EcmaError::RangeError(format!("Invalid locale tag '{raw}'")));
    }
    let lang = parts[0].to_ascii_lowercase();
    if !(2..=3).contains(&lang.len()) || !lang.bytes().all(|b| b.is_ascii_alphabetic()) {
        return Err(EcmaError::RangeError(format!(
            "Invalid language subtag in '{raw}'"
        )));
    }

    let mut script = None;
    let mut region = None;
    let mut idx = 1usize;

    if let Some(&p) = parts.get(idx)
        && p.len() == 4
        && p.bytes().all(|b| b.is_ascii_alphabetic())
    {
        script = Some(title_case(p));
        idx += 1;
    }

    if let Some(&p) = parts.get(idx)
        && ((p.len() == 2 && p.bytes().all(|b| b.is_ascii_alphabetic()))
            || (p.len() == 3 && p.bytes().all(|b| b.is_ascii_digit())))
    {
        region = Some(p.to_ascii_uppercase());
        idx += 1;
    }

    let mut locale = ParsedLocale {
        language: lang,
        script,
        region,
        calendar: None,
        collation: None,
        hour_cycle: None,
        numbering_system: None,
        numeric: None,
        case_first: None,
    };

    while idx < parts.len() {
        if parts[idx].eq_ignore_ascii_case("u") {
            idx += 1;
            while idx < parts.len() && parts[idx].len() != 1 {
                let key = parts[idx].to_ascii_lowercase();
                if key.len() == 2 {
                    let mut val_parts = Vec::new();
                    idx += 1;
                    while let Some(&next) = parts.get(idx)
                        && next.len() >= 3
                    {
                        val_parts.push(next.to_ascii_lowercase());
                        idx += 1;
                    }
                    let val = if val_parts.is_empty() {
                        None
                    } else {
                        Some(val_parts.join("-"))
                    };
                    apply_u_ext(&mut locale, &key, val.as_deref());
                } else {
                    idx += 1;
                }
            }
        } else {
            idx += 1;
        }
    }

    Ok(locale)
}

fn apply_u_ext(locale: &mut ParsedLocale, key: &str, val: Option<&str>) {
    match key {
        "ca" => locale.calendar = val.map(str::to_owned),
        "co" => locale.collation = val.map(str::to_owned),
        "hc" => locale.hour_cycle = val.map(str::to_owned),
        "nu" => locale.numbering_system = val.map(str::to_owned),
        "kf" => locale.case_first = val.map(str::to_owned),
        "kn" => {
            locale.numeric = match val {
                Some("false") => Some(false),
                _ => Some(true),
            };
        }
        _ => {}
    }
}

/// Validates and canonicalizes a BCP 47 tag.
pub(crate) fn canonicalize_tag(raw: &str) -> EcmaResult<String> {
    Ok(parse_bcp47(raw)?.to_tag())
}

fn populate_locale_props(vm: &mut Vm, obj: Handle, loc: &ParsedLocale) -> EcmaResult<()> {
    let lang = vm.heap.alloc_string(&loc.language)?;
    let _ = vm
        .heap
        .set_property(obj, "language", lang, &mut vm.shapes)?;

    let script = match &loc.script {
        Some(s) => vm.heap.alloc_string(s)?,
        None => JsValue::undefined(),
    };
    let _ = vm
        .heap
        .set_property(obj, "script", script, &mut vm.shapes)?;

    let region = match &loc.region {
        Some(r) => vm.heap.alloc_string(r)?,
        None => JsValue::undefined(),
    };
    let _ = vm
        .heap
        .set_property(obj, "region", region, &mut vm.shapes)?;

    let base_name = vm.heap.alloc_string(loc.base_name())?;
    let _ = vm
        .heap
        .set_property(obj, "baseName", base_name, &mut vm.shapes)?;

    let opt_str_fields: [(&str, &Option<String>); 5] = [
        ("calendar", &loc.calendar),
        ("collation", &loc.collation),
        ("hourCycle", &loc.hour_cycle),
        ("numberingSystem", &loc.numbering_system),
        ("caseFirst", &loc.case_first),
    ];
    for (name, val) in opt_str_fields {
        let jv = match val {
            Some(s) => vm.heap.alloc_string(s)?,
            None => JsValue::undefined(),
        };
        let _ = vm.heap.set_property(obj, name, jv, &mut vm.shapes)?;
    }

    let numeric = match loc.numeric {
        Some(b) => JsValue::from_bool(b),
        None => JsValue::undefined(),
    };
    let _ = vm
        .heap
        .set_property(obj, "numeric", numeric, &mut vm.shapes)?;

    vm.heap
        .set_host_data(obj, Box::new(LocaleData(loc.clone())))?;
    Ok(())
}

/// Installs `Intl.Locale` onto the `Intl` namespace object.
pub(crate) fn install(vm: &mut Vm, intl: Handle, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    create_intl_ctor(vm, intl, "Locale", proto, move |vm, this, args| {
        let tag_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
        let mut parsed = if let Some(h) = tag_arg.as_handle()
            && let Some(existing) = vm.heap.host_data::<LocaleData>(h)
        {
            existing.0.clone()
        } else {
            let tag = vm.format_value(tag_arg);
            parse_bcp47(&tag)?
        };

        let opts = args.get(1).copied().unwrap_or_else(JsValue::undefined);
        if let Some(lang) = get_opt_str(vm, opts, "language")? {
            if !is_valid_language_subtag(&lang) {
                return Err(EcmaError::RangeError(format!(
                    "Invalid language subtag '{lang}'"
                )));
            }
            parsed.language = lang.to_ascii_lowercase();
        }
        if let Some(script) = get_opt_str(vm, opts, "script")? {
            if !is_valid_script_subtag(&script) {
                return Err(EcmaError::RangeError(format!(
                    "Invalid script subtag '{script}'"
                )));
            }
            parsed.script = Some(title_case(&script));
        }
        if let Some(region) = get_opt_str(vm, opts, "region")? {
            if !is_valid_region_subtag(&region) {
                return Err(EcmaError::RangeError(format!(
                    "Invalid region subtag '{region}'"
                )));
            }
            parsed.region = Some(region.to_ascii_uppercase());
        }
        if let Some(cal) = get_opt_str(vm, opts, "calendar")? {
            parsed.calendar = Some(cal.to_ascii_lowercase());
        }
        if let Some(col) = get_opt_str(vm, opts, "collation")? {
            parsed.collation = Some(col.to_ascii_lowercase());
        }
        if let Some(hc) = get_opt_str(vm, opts, "hourCycle")? {
            parsed.hour_cycle = Some(hc.to_ascii_lowercase());
        }
        if let Some(nu) = get_opt_str(vm, opts, "numberingSystem")? {
            parsed.numbering_system = Some(nu.to_ascii_lowercase());
        }
        if let Some(kf) = get_opt_str(vm, opts, "caseFirst")? {
            parsed.case_first = Some(kf.to_ascii_lowercase());
        }
        if let Some(kn) = get_opt_bool(vm, opts, "numeric")? {
            parsed.numeric = Some(kn);
        }

        let obj = ctor_instance(vm, this, proto)?;
        populate_locale_props(vm, obj, &parsed)?;
        Ok(JsValue::from_handle(obj))
    })?;

    attach_methods(
        vm,
        proto,
        &[
            ("toString", locale_to_string),
            ("maximize", locale_maximize),
            ("minimize", locale_minimize),
        ],
    )?;

    Ok(())
}

fn extract_locale(vm: &Vm, this: JsValue) -> EcmaResult<ParsedLocale> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Intl.Locale receiver".into()));
    };
    let Some(data) = vm.heap.host_data::<LocaleData>(h) else {
        return Err(EcmaError::TypeError("Expected Intl.Locale receiver".into()));
    };
    Ok(data.0.clone())
}

fn alloc_locale_obj(vm: &mut Vm, proto: Option<Handle>, loc: &ParsedLocale) -> EcmaResult<JsValue> {
    let obj = vm.heap.alloc_object(proto)?;
    populate_locale_props(vm, obj, loc)?;
    Ok(JsValue::from_handle(obj))
}

fn locale_to_string(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let loc = extract_locale(vm, this)?;
    vm.heap.alloc_string(loc.to_tag())
}

fn locale_maximize(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let loc = extract_locale(vm, this)?;
    let proto = this.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::Object(o)) => o.proto,
        _ => None,
    });
    alloc_locale_obj(vm, proto, &loc.maximized())
}

fn locale_minimize(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let loc = extract_locale(vm, this)?;
    let proto = this.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::Object(o)) => o.proto,
        _ => None,
    });
    alloc_locale_obj(vm, proto, &loc.minimized())
}
