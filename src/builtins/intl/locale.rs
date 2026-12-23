//! BCP 47 locale parser, canonicalizer, likely-subtags resolver, and `Intl.Locale`.

use crate::error::{EcmaError, EcmaResult};
use crate::heap::HeapObject;
use crate::property::{HostData, PropertyAttributes};
use crate::value::{Handle, JsValue};
use crate::vm::Vm;

use super::{
    attach_methods_meta, create_intl_ctor, get_opt_bool, get_opt_str, require_ctor_instance,
    set_fn_meta,
};

pub(super) fn is_valid_unicode_type(val: &str) -> bool {
    if val.is_empty() {
        return false;
    }
    val.split('-')
        .all(|seg| (3..=8).contains(&seg.len()) && seg.bytes().all(|b| b.is_ascii_alphanumeric()))
}

fn canonicalize_calendar(cal: &str) -> &str {
    match cal {
        "islamicc" => "islamic-civil",
        "ethiopic-amete-alem" => "ethioaa",
        _ => cal,
    }
}

fn canonicalize_region_with_context(region: &str, lang: &str, script: Option<&str>) -> String {
    let upper = region.to_ascii_uppercase();
    match upper.as_str() {
        "554" => "NZ".to_owned(),
        "840" => "US".to_owned(),
        "826" => "GB".to_owned(),
        "276" => "DE".to_owned(),
        "250" => "FR".to_owned(),
        "392" => "JP".to_owned(),
        "156" => "CN".to_owned(),
        "280" => "DE".to_owned(),
        "756" => "CH".to_owned(),
        "BU" => "MM".to_owned(),
        "CS" => "RS".to_owned(),
        "DD" => "DE".to_owned(),
        "FX" => "FR".to_owned(),
        "NT" => "SA".to_owned(),
        "SU" | "810" => {
            if lang == "hy" || script == Some("Armn") {
                "AM".to_owned()
            } else {
                "RU".to_owned()
            }
        }
        "TP" => "TL".to_owned(),
        "YU" => "RS".to_owned(),
        "ZR" => "CD".to_owned(),
        _ => upper,
    }
}

fn canonicalize_region(region: &str) -> String {
    canonicalize_region_with_context(region, "", None)
}

fn canonicalize_subdivision(val: &str) -> &str {
    match val {
        "no23" => "no50",
        "cn11" => "cnbj",
        "cz10a" => "cz110",
        "fra" | "frg" => "frges",
        "lud" => "lucl",
        _ => val,
    }
}

fn canonicalize_u_tz(val: &str) -> &str {
    match val {
        "cnckg" => "cnsha",
        "eire" => "iedub",
        "est" => "papty",
        "gmt0" => "gmt",
        "uct" | "zulu" => "utc",
        _ => val,
    }
}

fn canonicalize_u_key_value(key: &str, val: Option<&str>) -> Option<String> {
    match key {
        "kb" | "kc" | "kh" | "kk" | "kn" => match val {
            None | Some("true") | Some("yes") => None,
            Some(v) => Some(v.to_owned()),
        },
        "ks" => match val {
            None | Some("true") => None,
            Some("primary") => Some("level1".to_owned()),
            Some("tertiary") => Some("level3".to_owned()),
            Some(v) => Some(v.to_owned()),
        },
        "ms" => match val {
            None | Some("true") => None,
            Some("imperial") => Some("uksystem".to_owned()),
            Some(v) => Some(v.to_owned()),
        },
        "rg" | "sd" => match val {
            None | Some("true") => None,
            Some(v) => Some(canonicalize_subdivision(v).to_owned()),
        },
        "tz" => match val {
            None | Some("true") => None,
            Some(v) => Some(canonicalize_u_tz(v).to_owned()),
        },
        _ => match val {
            None | Some("true") => None,
            Some(v) => Some(v.to_owned()),
        },
    }
}

fn weekday_to_u_value(fw: &str) -> String {
    let lower = fw.to_ascii_lowercase();
    match lower.as_str() {
        "0" | "7" => "sun".to_owned(),
        "1" => "mon".to_owned(),
        "2" => "tue".to_owned(),
        "3" => "wed".to_owned(),
        "4" => "thu".to_owned(),
        "5" => "fri".to_owned(),
        "6" => "sat".to_owned(),
        "true" => String::new(),
        _ => lower,
    }
}

fn is_valid_variant_subtag(p: &str) -> bool {
    ((p.len() >= 5 && p.len() <= 8)
        || (p.len() == 4 && p.as_bytes().first().is_some_and(u8::is_ascii_digit)))
        && p.bytes().all(|b| b.is_ascii_alphanumeric())
}

/// Parsed representation of a BCP 47 locale tag with Unicode extension fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedLocale {
    pub(crate) language: String,
    pub(crate) script: Option<String>,
    pub(crate) region: Option<String>,
    pub(crate) variants: Vec<String>,
    pub(crate) calendar: Option<String>,
    pub(crate) collation: Option<String>,
    pub(crate) first_day_of_week: Option<String>,
    pub(crate) hour_cycle: Option<String>,
    pub(crate) numbering_system: Option<String>,
    pub(crate) numeric: Option<bool>,
    pub(crate) case_first: Option<String>,
    pub(crate) region_override: Option<String>,
    pub(crate) subdivision: Option<String>,
    pub(crate) u_attributes: Vec<String>,
    pub(crate) u_extra: Vec<(String, Option<String>)>,
    pub(crate) other_extensions: Vec<(u8, String)>,
    pub(crate) private_use: Option<String>,
}

impl ParsedLocale {
    /// Returns the base language-script-region-variants tag without `-u-` extensions.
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
        for v in &self.variants {
            out.push('-');
            out.push_str(v);
        }
        out
    }

    /// Formats the canonical BCP 47 tag including sorted extensions and private use.
    pub(crate) fn to_tag(&self) -> String {
        let mut out = self.base_name();
        let mut u_keys: Vec<(String, Option<String>)> = self.u_extra.clone();
        if let Some(cal) = &self.calendar {
            u_keys.push(("ca".to_owned(), (!cal.is_empty()).then(|| cal.clone())));
        }
        if let Some(col) = &self.collation {
            u_keys.push(("co".to_owned(), (!col.is_empty()).then(|| col.clone())));
        }
        if let Some(fw) = &self.first_day_of_week {
            u_keys.push(("fw".to_owned(), (!fw.is_empty()).then(|| fw.clone())));
        }
        if let Some(hc) = &self.hour_cycle {
            u_keys.push(("hc".to_owned(), (!hc.is_empty()).then(|| hc.clone())));
        }
        if let Some(kf) = &self.case_first {
            u_keys.push(("kf".to_owned(), (!kf.is_empty()).then(|| kf.clone())));
        }
        if let Some(kn) = self.numeric {
            u_keys.push(("kn".to_owned(), (!kn).then(|| "false".to_owned())));
        }
        if let Some(nu) = &self.numbering_system {
            u_keys.push(("nu".to_owned(), (!nu.is_empty()).then(|| nu.clone())));
        }
        u_keys.sort_by(|a, b| a.0.cmp(&b.0));

        let mut all_exts: Vec<(u8, String)> = self.other_extensions.clone();
        if !self.u_attributes.is_empty() || !u_keys.is_empty() {
            let mut u_parts: Vec<String> = self.u_attributes.clone();
            for (k, v) in u_keys {
                if let Some(val) = v {
                    u_parts.push(format!("{k}-{val}"));
                } else {
                    u_parts.push(k);
                }
            }
            all_exts.push((b'u', u_parts.join("-")));
        }
        all_exts.sort_by_key(|(s, _)| *s);
        for (singleton, body) in all_exts {
            out.push('-');
            out.push(singleton as char);
            out.push('-');
            out.push_str(&body);
        }
        if let Some(priv_use) = &self.private_use {
            out.push_str("-x-");
            out.push_str(priv_use);
        }
        out
    }

    /// Adds likely `script` and `region` subtags when omitted.
    pub(crate) fn maximized(&self) -> Self {
        let mut next = self.clone();
        if next.language == "und" {
            match (next.script.as_deref(), next.region.as_deref()) {
                (None, None) => {
                    next.language = "en".to_owned();
                    next.script = Some("Latn".to_owned());
                    next.region = Some("US".to_owned());
                    return next;
                }
                (Some("Thai"), None) => {
                    next.language = "th".to_owned();
                    next.region = Some("TH".to_owned());
                    return next;
                }
                (Some("Cyrl"), Some("RO")) => {
                    next.language = "bg".to_owned();
                    return next;
                }
                (None, Some("419")) => {
                    next.language = "es".to_owned();
                    next.script = Some("Latn".to_owned());
                    return next;
                }
                (None, Some("150")) => {
                    next.language = "en".to_owned();
                    next.script = Some("Latn".to_owned());
                    return next;
                }
                (None, Some("AT")) => {
                    next.language = "de".to_owned();
                    next.script = Some("Latn".to_owned());
                    return next;
                }
                (None, Some("AQ")) | (Some("Latn"), Some("AQ")) => {
                    next.language = "en".to_owned();
                    next.script = Some("Latn".to_owned());
                    return next;
                }
                (None, Some("CW")) => {
                    next.language = "pap".to_owned();
                    next.script = Some("Latn".to_owned());
                    return next;
                }
                (None, Some("US")) => {
                    next.language = "en".to_owned();
                    next.script = Some("Latn".to_owned());
                    return next;
                }
                _ => {}
            }
        }
        let (def_script, def_region) = likely_subtags(
            &next.language,
            next.script.as_deref(),
            next.region.as_deref(),
        );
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
        let mut next = max.clone();
        let (s0, r0) = likely_subtags(&max.language, None, None);
        if max.script.as_deref() == s0 && max.region.as_deref() == r0 {
            next.script = None;
            next.region = None;
            return next;
        }
        if max.region.is_some() {
            let (sr, _) = likely_subtags(&max.language, None, max.region.as_deref());
            if max.script.as_deref() == sr {
                next.script = None;
                return next;
            }
        }
        if max.script.is_some() {
            let (_, rs) = likely_subtags(&max.language, max.script.as_deref(), None);
            if max.region.as_deref() == rs {
                next.region = None;
                return next;
            }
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
    script: Option<&str>,
    region: Option<&str>,
) -> (Option<&'static str>, Option<&'static str>) {
    match lang {
        "en" => match script {
            Some("Shaw") => (Some("Shaw"), Some("GB")),
            _ => (Some("Latn"), Some("US")),
        },
        "zh" => match (script, region) {
            (_, Some("TW" | "HK" | "MO")) | (Some("Hant"), None) => (Some("Hant"), Some("TW")),
            (Some("Hani"), _) => (Some("Hani"), Some("CN")),
            _ => (Some("Hans"), Some("CN")),
        },
        "aae" => (Some("Latn"), Some("IT")),
        "pap" => (Some("Latn"), Some("CW")),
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
        "ro" => (Some("Latn"), Some("RO")),
        "bg" => (Some("Cyrl"), Some("BG")),
        "jbo" => (Some("Latn"), Some("001")),
        "hak" | "hsn" => (Some("Hans"), Some("CN")),
        "uk" => (Some("Cyrl"), Some("UA")),
        "cs" => (Some("Latn"), Some("CZ")),
        "ms" => (Some("Latn"), Some("MY")),
        "id" => (Some("Latn"), Some("ID")),
        "th" => (Some("Thai"), Some("TH")),
        "vi" => (Some("Latn"), Some("VN")),
        "tr" => (Some("Latn"), Some("TR")),
        "sv" => (Some("Latn"), Some("SE")),
        "fa" => (Some("Arab"), Some("IR")),
        "fil" => (Some("Latn"), Some("PH")),
        "aa" => (Some("Latn"), Some("ET")),
        "he" => (Some("Hebr"), Some("IL")),
        "hy" | "hyw" => (Some("Armn"), Some("AM")),
        "uz" => (Some("Latn"), Some("UZ")),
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

/// Parses and validates a BCP 47 locale tag string (RFC 5646 / ECMA-402 §6.2).
pub(crate) fn parse_bcp47(raw: &str) -> EcmaResult<ParsedLocale> {
    if raw.is_empty() || raw.contains('_') {
        return Err(EcmaError::RangeError(format!("Invalid locale tag '{raw}'")));
    }
    let parts: Vec<&str> = raw.split('-').collect();
    if parts.iter().any(|p| !is_valid_subtag(p)) {
        return Err(EcmaError::RangeError(format!("Invalid locale tag '{raw}'")));
    }
    // UTS 35 regular grandfathered tags valid in Unicode BCP 47 Locale Identifiers,
    // optionally followed by variants, extensions, or private-use subtags.
    let raw_lower = raw.to_ascii_lowercase();
    for (prefix, replacement) in [
        ("art-lojban", "jbo"),
        ("cel-gaulish", "xtg"),
        ("sgn-gr", "gss"),
        ("zh-guoyu", "zh"),
        ("zh-hakka", "hak"),
        ("zh-xiang", "hsn"),
    ] {
        if raw_lower == prefix {
            return parse_bcp47(replacement);
        }
        if let Some(rest) = raw_lower.strip_prefix(prefix)
            && rest.starts_with('-')
        {
            return parse_bcp47(&format!("{replacement}{rest}"));
        }
    }

    let raw_lang = parts[0].to_ascii_lowercase();
    if !is_valid_language_subtag(&raw_lang) {
        return Err(EcmaError::RangeError(format!(
            "Invalid language subtag in '{raw}'"
        )));
    }
    let mut default_script: Option<&'static str> = None;
    let mut default_region: Option<&'static str> = None;
    let mut lang = match raw_lang.as_str() {
        "aar" => "aa".to_owned(),
        "ces" => "cs".to_owned(),
        "cmn" => "zh".to_owned(),
        "cnr" => {
            default_region = Some("ME");
            "sr".to_owned()
        }
        "heb" => "he".to_owned(),
        "mo" => "ro".to_owned(),
        "in" => "id".to_owned(),
        "iw" => "he".to_owned(),
        "ji" => "yi".to_owned(),
        "sh" => {
            default_script = Some("Latn");
            "sr".to_owned()
        }
        _ => raw_lang,
    };

    let mut script = None;
    let mut region = None;
    let mut idx = 1usize;

    if let Some(&p) = parts.get(idx)
        && is_valid_script_subtag(p)
    {
        script = Some(title_case(p));
        idx += 1;
    }

    if let Some(&p) = parts.get(idx)
        && is_valid_region_subtag(p)
    {
        region = Some(canonicalize_region_with_context(
            p,
            &lang,
            script.as_deref(),
        ));
        idx += 1;
    }

    if script.is_none()
        && let Some(ds) = default_script
    {
        script = Some(ds.to_owned());
    }
    if region.is_none()
        && let Some(dr) = default_region
    {
        region = Some(dr.to_owned());
    }

    // Parse and validate optional variant subtags (must be unique, stored sorted).
    let mut seen_variants: Vec<String> = Vec::new();
    while let Some(&p) = parts.get(idx) {
        if p.len() == 1 {
            break;
        }
        if !is_valid_variant_subtag(p) {
            return Err(EcmaError::RangeError(format!(
                "Invalid variant subtag '{p}' in '{raw}'"
            )));
        }
        let lower = p.to_ascii_lowercase();
        if seen_variants.contains(&lower) {
            return Err(EcmaError::RangeError(format!(
                "Duplicate variant subtag '{p}' in '{raw}'"
            )));
        }
        seen_variants.push(lower);
        idx += 1;
    }
    if seen_variants.iter().any(|v| v == "hepburn") && seen_variants.iter().any(|v| v == "heploc") {
        seen_variants.retain(|v| v != "hepburn" && v != "heploc");
        if !seen_variants.iter().any(|v| v == "alalc97") {
            seen_variants.push("alalc97".to_owned());
        }
    }
    if lang == "hy" {
        if seen_variants.iter().any(|v| v == "arevela") {
            seen_variants.retain(|v| v != "arevela");
        }
        if seen_variants.iter().any(|v| v == "arevmda") {
            seen_variants.retain(|v| v != "arevmda");
            lang = "hyw".to_owned();
        }
    }
    seen_variants.sort();

    let mut locale = ParsedLocale {
        language: lang,
        script,
        region,
        variants: seen_variants,
        calendar: None,
        collation: None,
        first_day_of_week: None,
        hour_cycle: None,
        numbering_system: None,
        numeric: None,
        case_first: None,
        region_override: None,
        subdivision: None,
        u_attributes: Vec::new(),
        u_extra: Vec::new(),
        other_extensions: Vec::new(),
        private_use: None,
    };

    let mut seen_singletons: Vec<u8> = Vec::new();
    while idx < parts.len() {
        let singleton = parts[idx];
        if singleton.len() != 1 || !singleton.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return Err(EcmaError::RangeError(format!(
                "Invalid extension subtag '{singleton}' in '{raw}'"
            )));
        }
        let sb = singleton.as_bytes()[0].to_ascii_lowercase();
        if seen_singletons.contains(&sb) {
            return Err(EcmaError::RangeError(format!(
                "Duplicate extension singleton '{singleton}' in '{raw}'"
            )));
        }
        seen_singletons.push(sb);
        idx += 1;

        if sb == b'x' {
            let mut priv_parts = Vec::new();
            while let Some(&p) = parts.get(idx) {
                if !is_valid_subtag(p) {
                    return Err(EcmaError::RangeError(format!(
                        "Invalid private use subtag '{p}' in '{raw}'"
                    )));
                }
                priv_parts.push(p.to_ascii_lowercase());
                idx += 1;
            }
            if priv_parts.is_empty() {
                return Err(EcmaError::RangeError(format!(
                    "Empty private use extension in '{raw}'"
                )));
            }
            locale.private_use = Some(priv_parts.join("-"));
            break;
        }

        if sb == b'u' {
            let start = idx;
            let mut seen_u_keys: Vec<String> = Vec::new();
            while idx < parts.len() && parts[idx].len() != 1 {
                let sub = parts[idx];
                if sub.len() < 2 {
                    return Err(EcmaError::RangeError(format!(
                        "Invalid Unicode extension subtag '{sub}' in '{raw}'"
                    )));
                }
                if sub.len() == 2 {
                    let kb = sub.as_bytes();
                    if !kb[0].is_ascii_alphanumeric() || !kb[1].is_ascii_alphabetic() {
                        return Err(EcmaError::RangeError(format!(
                            "Invalid Unicode extension key '{sub}' in '{raw}'"
                        )));
                    }
                    let key = sub.to_ascii_lowercase();
                    let mut val_parts = Vec::new();
                    idx += 1;
                    while let Some(&next) = parts.get(idx)
                        && next.len() >= 3
                    {
                        val_parts.push(next.to_ascii_lowercase());
                        idx += 1;
                    }
                    if !seen_u_keys.contains(&key) {
                        seen_u_keys.push(key.clone());
                        let val = if val_parts.is_empty() {
                            None
                        } else {
                            Some(val_parts.join("-"))
                        };
                        apply_u_ext(&mut locale, &key, val.as_deref());
                    }
                } else {
                    let attr = sub.to_ascii_lowercase();
                    if !locale.u_attributes.contains(&attr) {
                        locale.u_attributes.push(attr);
                    }
                    idx += 1;
                }
            }
            locale.u_attributes.sort();
            if idx == start {
                return Err(EcmaError::RangeError(format!(
                    "Empty Unicode extension in '{raw}'"
                )));
            }
        } else {
            let start = idx;
            let mut ext_parts: Vec<String> = Vec::new();
            let mut t_lang_variants: Vec<String> = Vec::new();
            let mut t_lang_prefix: Vec<String> = Vec::new();
            let mut in_t_lang_variants = false;
            if sb == b't'
                && let Some(&first) = parts.get(idx)
                && !(first.len() == 2
                    && first.as_bytes()[0].is_ascii_alphabetic()
                    && first.as_bytes()[1].is_ascii_digit())
            {
                let t_lang = first.to_ascii_lowercase();
                if t_lang == "root" || !is_valid_language_subtag(&t_lang) {
                    return Err(EcmaError::RangeError(format!(
                        "Invalid transformed language subtag '{first}' in '{raw}'"
                    )));
                }
                let canon_t_lang = match t_lang.as_str() {
                    "in" => "id",
                    "iw" => "he",
                    "ji" => "yi",
                    "mo" => "ro",
                    other => other,
                };
                t_lang_prefix.push(canon_t_lang.to_owned());
                idx += 1;
                if let Some(&s) = parts.get(idx)
                    && is_valid_script_subtag(s)
                {
                    t_lang_prefix.push(s.to_ascii_lowercase());
                    idx += 1;
                }
                if let Some(&r) = parts.get(idx)
                    && is_valid_region_subtag(r)
                {
                    t_lang_prefix.push(r.to_ascii_lowercase());
                    idx += 1;
                }
                in_t_lang_variants = true;
            }
            let mut t_fields: Vec<(String, Vec<String>)> = Vec::new();
            let mut other_parts: Vec<String> = Vec::new();
            while idx < parts.len() && parts[idx].len() != 1 {
                let sub = parts[idx];
                if sub.len() < 2 {
                    return Err(EcmaError::RangeError(format!(
                        "Invalid extension subtag '{sub}' in '{raw}'"
                    )));
                }
                if sb == b't' {
                    if in_t_lang_variants && sub.len() != 2 {
                        if !is_valid_variant_subtag(sub) {
                            return Err(EcmaError::RangeError(format!(
                                "Invalid variant subtag '{sub}' in tlang of '{raw}'"
                            )));
                        }
                        let lower = sub.to_ascii_lowercase();
                        if t_lang_variants.contains(&lower) {
                            return Err(EcmaError::RangeError(format!(
                                "Duplicate variant subtag '{sub}' in tlang of '{raw}'"
                            )));
                        }
                        t_lang_variants.push(lower);
                        idx += 1;
                        continue;
                    }
                    in_t_lang_variants = false;
                    if sub.len() == 2 {
                        let kb = sub.as_bytes();
                        if !kb[0].is_ascii_alphabetic() || !kb[1].is_ascii_digit() {
                            return Err(EcmaError::RangeError(format!(
                                "Invalid transformed extension key '{sub}' in '{raw}'"
                            )));
                        }
                        let key = sub.to_ascii_lowercase();
                        let mut vals = Vec::new();
                        idx += 1;
                        while idx < parts.len() && parts[idx].len() >= 3 {
                            let v = parts[idx].to_ascii_lowercase();
                            let canon_v = if key == "m0" && v == "names" {
                                "prprname".to_owned()
                            } else {
                                v
                            };
                            vals.push(canon_v);
                            idx += 1;
                        }
                        if vals.is_empty() {
                            return Err(EcmaError::RangeError(format!(
                                "Missing value for transformed extension key '{sub}' in '{raw}'"
                            )));
                        }
                        t_fields.push((key, vals));
                        continue;
                    }
                }
                other_parts.push(sub.to_ascii_lowercase());
                idx += 1;
            }
            if idx == start {
                return Err(EcmaError::RangeError(format!(
                    "Empty extension '{singleton}' in '{raw}'"
                )));
            }
            if sb == b't' {
                t_lang_variants.sort();
                t_fields.sort_by(|a, b| a.0.cmp(&b.0));
                ext_parts.extend(t_lang_prefix);
                ext_parts.extend(t_lang_variants);
                for (k, vs) in t_fields {
                    ext_parts.push(k);
                    ext_parts.extend(vs);
                }
                ext_parts.extend(other_parts);
            } else {
                ext_parts = other_parts;
            }
            locale.other_extensions.push((sb, ext_parts.join("-")));
        }
    }

    Ok(locale)
}

fn apply_u_ext(locale: &mut ParsedLocale, key: &str, val: Option<&str>) {
    match key {
        "ca" => {
            locale.calendar = Some(match val {
                None | Some("true") => String::new(),
                Some(v) => canonicalize_calendar(v).to_owned(),
            });
        }
        "co" => {
            locale.collation = Some(match val {
                None | Some("true") => String::new(),
                Some(v) => v.to_owned(),
            });
        }
        "fw" => {
            locale.first_day_of_week = Some(match val {
                None | Some("true") => String::new(),
                Some(v) => v.to_owned(),
            });
        }
        "hc" => {
            locale.hour_cycle = Some(match val {
                None | Some("true") => String::new(),
                Some(v) => v.to_owned(),
            });
        }
        "nu" => {
            locale.numbering_system = Some(match val {
                None | Some("true") => String::new(),
                Some(v) => v.to_owned(),
            });
        }
        "kf" => {
            locale.case_first = Some(match val {
                None | Some("true") => String::new(),
                Some(v) => v.to_owned(),
            });
        }
        "kn" => {
            locale.numeric = match val {
                Some("false") => Some(false),
                _ => Some(true),
            };
        }
        "rg" => {
            locale.region_override = val
                .filter(|v| v.len() >= 2 && v.as_bytes()[..2].iter().all(u8::is_ascii_alphabetic))
                .map(|v| v[..2].to_ascii_uppercase());
            let canon = canonicalize_u_key_value("rg", val);
            locale.u_extra.push(("rg".to_owned(), canon));
        }
        "sd" => {
            locale.subdivision = val
                .filter(|v| v.len() >= 2 && v.as_bytes()[..2].iter().all(u8::is_ascii_alphabetic))
                .map(|v| v[..2].to_ascii_uppercase());
            let canon = canonicalize_u_key_value("sd", val);
            locale.u_extra.push(("sd".to_owned(), canon));
        }
        other => {
            let canon = canonicalize_u_key_value(other, val);
            locale.u_extra.push((other.to_owned(), canon));
        }
    }
}

/// Validates and canonicalizes a BCP 47 tag.
pub(crate) fn canonicalize_tag(raw: &str) -> EcmaResult<String> {
    Ok(parse_bcp47(raw)?.to_tag())
}

fn populate_locale_props(vm: &mut Vm, obj: Handle, loc: &ParsedLocale) -> EcmaResult<()> {
    vm.heap
        .set_host_data(obj, Box::new(LocaleData(loc.clone())))?;
    Ok(())
}

/// Installs `Intl.Locale` onto the `Intl` namespace object.
pub(crate) fn install(vm: &mut Vm, intl: Handle, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    create_intl_ctor(vm, intl, "Locale", proto, move |vm, this, args| {
        let obj = require_ctor_instance::<LocaleData>(vm, this, proto, "Locale")?;
        let tag_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
        let (mut parsed, is_legacy_no_tag) = if let Some(h) = tag_arg.as_handle()
            && let Some(existing) = vm.heap.host_data::<LocaleData>(h)
        {
            (existing.0.clone(), false)
        } else {
            let valid_type = tag_arg.as_handle().is_some_and(|h| {
                matches!(
                    h.kind(),
                    crate::value::HeapKind::String
                        | crate::value::HeapKind::Object
                        | crate::value::HeapKind::Array
                        | crate::value::HeapKind::Function
                        | crate::value::HeapKind::NativeFn
                )
            });
            if !valid_type {
                return Err(EcmaError::TypeError(
                    "Invalid language tag: expected string or object".into(),
                ));
            }
            let tag = if let Some(s) = vm.heap.as_str(tag_arg) {
                s.into_owned()
            } else {
                let prim = vm.to_primitive_hint(tag_arg, "string")?;
                if prim
                    .as_handle()
                    .is_some_and(|ph| ph.kind() == crate::value::HeapKind::Symbol)
                {
                    return Err(EcmaError::TypeError(
                        "Cannot convert a Symbol value to a string".into(),
                    ));
                }
                vm.format_value(prim)
            };
            let is_legacy =
                tag.eq_ignore_ascii_case("no-bok") || tag.eq_ignore_ascii_case("no-nyn");
            (parse_bcp47(&tag)?, is_legacy)
        };

        let opts = args.get(1).copied().unwrap_or_else(JsValue::undefined);
        let opt_lang = get_opt_str(vm, opts, "language")?;
        if let Some(lang) = opt_lang {
            if is_legacy_no_tag {
                return Err(EcmaError::RangeError(
                    "Cannot apply language option to grandfathered tag".into(),
                ));
            }
            if !is_valid_language_subtag(&lang) {
                return Err(EcmaError::RangeError(format!(
                    "Invalid language subtag '{lang}'"
                )));
            }
            parsed.language = match lang.to_ascii_lowercase().as_str() {
                "mo" => "ro".to_owned(),
                "in" => "id".to_owned(),
                "iw" => "he".to_owned(),
                "ji" => "yi".to_owned(),
                other => other.to_owned(),
            };
        }
        if let Some(script) = get_opt_str(vm, opts, "script")? {
            if is_legacy_no_tag {
                return Err(EcmaError::RangeError(
                    "Cannot apply script option to grandfathered tag".into(),
                ));
            }
            if !is_valid_script_subtag(&script) {
                return Err(EcmaError::RangeError(format!(
                    "Invalid script subtag '{script}'"
                )));
            }
            parsed.script = Some(title_case(&script));
        }
        if let Some(region) = get_opt_str(vm, opts, "region")? {
            if is_legacy_no_tag {
                return Err(EcmaError::RangeError(
                    "Cannot apply region option to grandfathered tag".into(),
                ));
            }
            if !is_valid_region_subtag(&region) {
                return Err(EcmaError::RangeError(format!(
                    "Invalid region subtag '{region}'"
                )));
            }
            parsed.region = Some(canonicalize_region(&region));
        }
        if let Some(variants_str) = get_opt_str(vm, opts, "variants")? {
            if variants_str.is_empty() {
                return Err(EcmaError::RangeError(
                    "Invalid empty variants option".into(),
                ));
            }
            let mut new_variants: Vec<String> = Vec::new();
            for v in variants_str.split('-') {
                if !is_valid_variant_subtag(v) {
                    return Err(EcmaError::RangeError(format!(
                        "Invalid variant subtag '{v}'"
                    )));
                }
                let lower = v.to_ascii_lowercase();
                if new_variants.contains(&lower) {
                    return Err(EcmaError::RangeError(format!(
                        "Duplicate variant subtag '{v}'"
                    )));
                }
                new_variants.push(lower);
            }
            new_variants.sort();
            parsed.variants = new_variants;
        }
        if let Some(cal) = get_opt_str(vm, opts, "calendar")? {
            if !is_valid_unicode_type(&cal) {
                return Err(EcmaError::RangeError(format!(
                    "Invalid calendar option '{cal}'"
                )));
            }
            let lower = cal.to_ascii_lowercase();
            parsed.calendar = Some(canonicalize_calendar(&lower).to_owned());
        }
        if let Some(col) = get_opt_str(vm, opts, "collation")? {
            if !is_valid_unicode_type(&col) {
                return Err(EcmaError::RangeError(format!(
                    "Invalid collation option '{col}'"
                )));
            }
            parsed.collation = Some(col.to_ascii_lowercase());
        }
        if let Some(hc) = get_opt_str(vm, opts, "hourCycle")? {
            if !matches!(hc.as_str(), "h11" | "h12" | "h23" | "h24") {
                return Err(EcmaError::RangeError(format!(
                    "Invalid hourCycle option '{hc}'"
                )));
            }
            parsed.hour_cycle = Some(hc);
        }
        if let Some(kf) = get_opt_str(vm, opts, "caseFirst")? {
            if !matches!(kf.as_str(), "upper" | "lower" | "false") {
                return Err(EcmaError::RangeError(format!(
                    "Invalid caseFirst option '{kf}'"
                )));
            }
            parsed.case_first = Some(kf);
        }
        if let Some(kn) = get_opt_bool(vm, opts, "numeric")? {
            parsed.numeric = Some(kn);
        }
        if let Some(nu) = get_opt_str(vm, opts, "numberingSystem")? {
            if !is_valid_unicode_type(&nu) {
                return Err(EcmaError::RangeError(format!(
                    "Invalid numberingSystem option '{nu}'"
                )));
            }
            parsed.numbering_system = Some(nu.to_ascii_lowercase());
        }
        if let Some(fw) = get_opt_str(vm, opts, "firstDayOfWeek")? {
            if fw.is_empty() {
                return Err(EcmaError::RangeError(
                    "Invalid empty firstDayOfWeek option".into(),
                ));
            }
            let mapped = weekday_to_u_value(&fw);
            if !mapped.is_empty() && !is_valid_unicode_type(&mapped) {
                return Err(EcmaError::RangeError(format!(
                    "Invalid firstDayOfWeek option '{fw}'"
                )));
            }
            parsed.first_day_of_week = Some(mapped);
        }

        if let Some(canon_lang) = match (parsed.language.as_str(), parsed.variants.as_slice()) {
            ("art", [v]) if v == "lojban" => Some("jbo"),
            ("cel", [v]) if v == "gaulish" => Some("xtg"),
            ("zh", [v]) if v == "guoyu" => Some("zh"),
            ("zh", [v]) if v == "hakka" => Some("hak"),
            ("zh", [v]) if v == "xiang" => Some("hsn"),
            _ => None,
        } {
            parsed.language = canon_lang.to_owned();
            parsed.variants.clear();
        }
        populate_locale_props(vm, obj, &parsed)?;
        Ok(JsValue::from_handle(obj))
    })?;

    let getter_attrs = PropertyAttributes::new(false, false, true);
    let getters: [(&str, crate::vm::BuiltinFn); 12] = [
        ("baseName", locale_get_base_name),
        ("calendar", locale_get_calendar),
        ("caseFirst", locale_get_case_first),
        ("collation", locale_get_collation),
        ("firstDayOfWeek", locale_get_first_day_of_week),
        ("hourCycle", locale_get_hour_cycle),
        ("language", locale_get_language),
        ("numberingSystem", locale_get_numbering_system),
        ("numeric", locale_get_numeric),
        ("region", locale_get_region),
        ("script", locale_get_script),
        ("variants", locale_get_variants),
    ];
    for (name, f) in getters {
        let getter = vm.alloc_builtin(f)?;
        set_fn_meta(vm, getter, &format!("get {name}"), 0)?;
        vm.define_accessor(proto, name, Some(getter), None, getter_attrs)?;
    }

    attach_methods_meta(
        vm,
        proto,
        &[
            ("toString", locale_to_string, 0),
            ("maximize", locale_maximize, 0),
            ("minimize", locale_minimize, 0),
            ("getCalendars", locale_get_calendars, 0),
            ("getCollations", locale_get_collations, 0),
            ("getHourCycles", locale_get_hour_cycles, 0),
            ("getNumberingSystems", locale_get_numbering_systems, 0),
            ("getTextInfo", locale_get_text_info, 0),
            ("getTimeZones", locale_get_time_zones, 0),
            ("getWeekInfo", locale_get_week_info, 0),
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

fn opt_str_to_js(vm: &mut Vm, opt: Option<String>) -> EcmaResult<JsValue> {
    match opt {
        Some(s) => vm.heap.alloc_string(s),
        None => Ok(JsValue::undefined()),
    }
}

fn locale_get_base_name(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let loc = extract_locale(vm, this)?;
    vm.heap.alloc_string(loc.base_name())
}

fn locale_get_calendar(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let loc = extract_locale(vm, this)?;
    opt_str_to_js(vm, loc.calendar)
}

fn locale_get_case_first(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let loc = extract_locale(vm, this)?;
    opt_str_to_js(vm, loc.case_first)
}

fn locale_get_collation(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let loc = extract_locale(vm, this)?;
    opt_str_to_js(vm, loc.collation)
}

fn locale_get_hour_cycle(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let loc = extract_locale(vm, this)?;
    opt_str_to_js(vm, loc.hour_cycle)
}

fn locale_get_language(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let loc = extract_locale(vm, this)?;
    vm.heap.alloc_string(loc.language)
}

fn locale_get_numbering_system(
    vm: &mut Vm,
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    let loc = extract_locale(vm, this)?;
    opt_str_to_js(vm, loc.numbering_system)
}

fn locale_get_numeric(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let loc = extract_locale(vm, this)?;
    Ok(JsValue::from_bool(loc.numeric.unwrap_or(false)))
}

fn locale_get_region(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let loc = extract_locale(vm, this)?;
    opt_str_to_js(vm, loc.region)
}

fn locale_get_script(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let loc = extract_locale(vm, this)?;
    opt_str_to_js(vm, loc.script)
}

fn locale_get_variants(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let loc = extract_locale(vm, this)?;
    if loc.variants.is_empty() {
        Ok(JsValue::undefined())
    } else {
        vm.heap.alloc_string(loc.variants.join("-"))
    }
}

fn string_array(vm: &mut Vm, items: &[&str]) -> EcmaResult<JsValue> {
    let mut vals = Vec::with_capacity(items.len());
    for item in items {
        vals.push(vm.heap.alloc_string(*item)?);
    }
    let arr = vm.heap.alloc_array(vals)?;
    Ok(JsValue::from_handle(arr))
}

fn locale_get_calendars(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let loc = extract_locale(vm, this)?;
    if let Some(cal) = loc.calendar.as_deref() {
        return string_array(vm, &[cal]);
    }
    let eff_region = loc
        .region_override
        .as_deref()
        .or(loc.region.as_deref())
        .or(loc.subdivision.as_deref())
        .or_else(|| likely_subtags(&loc.language, None, None).1);
    let list: &[&str] = match eff_region {
        Some("TH") => &["buddhist", "gregory"],
        Some("IR" | "AF") => &[
            "persian",
            "gregory",
            "islamic",
            "islamic-civil",
            "islamic-tbla",
        ],
        Some("JP") => &["gregory", "japanese"],
        Some("SA") => &["islamic-umalqura", "islamic-rgsa", "gregory"],
        Some("IL") => &["hebrew", "gregory"],
        _ => &["gregory"],
    };
    string_array(vm, list)
}

fn locale_get_collations(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let loc = extract_locale(vm, this)?;
    if let Some(col) = loc.collation.as_deref() {
        return string_array(vm, &[col]);
    }
    let list: &[&str] = match loc.language.as_str() {
        "zh" => &["pinyin"],
        "de" => &["emoji", "eor", "phonebk"],
        "si" | "th" => &["dict", "emoji", "eor"],
        _ => &["emoji", "eor"],
    };
    string_array(vm, list)
}

fn locale_get_hour_cycles(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let loc = extract_locale(vm, this)?;
    if let Some(hc) = loc.hour_cycle.as_deref() {
        return string_array(vm, &[hc]);
    }
    let eff_region = loc
        .region_override
        .as_deref()
        .or(loc.region.as_deref())
        .or(loc.subdivision.as_deref())
        .or_else(|| likely_subtags(&loc.language, None, None).1);
    let hc = match (loc.language.as_str(), eff_region) {
        ("fr", Some("CA")) | ("ku", Some("SY")) => "h23",
        ("en" | "ar", Some("001")) => "h12",
        (_, Some("US" | "CA" | "AU" | "NZ" | "PH" | "IN" | "EG")) => "h12",
        _ => "h23",
    };
    string_array(vm, &[hc])
}

fn locale_get_numbering_systems(
    vm: &mut Vm,
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    let loc = extract_locale(vm, this)?;
    if let Some(nu) = loc.numbering_system.as_deref() {
        return string_array(vm, &[nu]);
    }
    let list: &[&str] = match (loc.language.as_str(), loc.region.as_deref()) {
        ("ar", Some("SA")) => &["arab"],
        ("ar", _) => &["latn", "arab"],
        ("hi", _) => &["latn", "deva"],
        _ => &["latn"],
    };
    string_array(vm, list)
}

fn script_text_direction(script: &str) -> Option<&'static str> {
    match script {
        "Arab" | "Hebr" | "Syrc" | "Thaa" | "Nkoo" | "Adlm" | "Rohg" | "Samr" | "Mand" => {
            Some("rtl")
        }
        "Latn" | "Cyrl" | "Grek" | "Hans" | "Hant" | "Jpan" | "Kore" | "Thai" | "Deva" | "Beng"
        | "Guru" | "Gujr" | "Orya" | "Taml" | "Telu" | "Knda" | "Mlym" | "Sinh" | "Mymr"
        | "Khmr" | "Laoo" | "Tibt" | "Armn" | "Geor" | "Ethi" | "Copt" | "Cher" | "Cans" => {
            Some("ltr")
        }
        _ => None,
    }
}

fn locale_get_text_info(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let loc = extract_locale(vm, this)?;
    let script = loc.script.clone().or_else(|| loc.maximized().script);
    let direction = script.as_deref().and_then(script_text_direction);
    let obj = vm.heap.alloc_object(vm.object_proto)?;
    let dir_val = match direction {
        Some(d) => vm.heap.alloc_string(d)?,
        None => JsValue::undefined(),
    };
    let _ = vm
        .heap
        .set_property(obj, "direction", dir_val, &mut vm.shapes)?;
    Ok(JsValue::from_handle(obj))
}

fn locale_get_time_zones(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let loc = extract_locale(vm, this)?;
    let Some(region) = loc.region.as_deref() else {
        return Ok(JsValue::undefined());
    };
    let zones: &[&str] = match region {
        "US" => &[
            "America/Chicago",
            "America/Denver",
            "America/Los_Angeles",
            "America/New_York",
        ],
        "GB" => &["Europe/London"],
        "DE" => &["Europe/Berlin"],
        "FR" => &["Europe/Paris"],
        "JP" => &["Asia/Tokyo"],
        "CN" => &["Asia/Shanghai"],
        "SG" => &["Asia/Singapore"],
        "MY" => &["Asia/Kuala_Lumpur"],
        "ID" => &["Asia/Jakarta"],
        "KR" => &["Asia/Seoul"],
        "IN" => &["Asia/Kolkata"],
        "AU" => &["Australia/Sydney"],
        _ => return Ok(JsValue::undefined()),
    };
    string_array(vm, zones)
}

fn locale_get_first_day_of_week(
    vm: &mut Vm,
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    let loc = extract_locale(vm, this)?;
    opt_str_to_js(vm, loc.first_day_of_week)
}

fn locale_get_week_info(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let loc = extract_locale(vm, this)?;
    let region = loc
        .region_override
        .clone()
        .or_else(|| loc.region.clone())
        .or_else(|| loc.subdivision.clone())
        .or_else(|| loc.maximized().region);
    let fw_day: Option<i32> = match loc.first_day_of_week.as_deref() {
        Some("mon") => Some(1),
        Some("tue") => Some(2),
        Some("wed") => Some(3),
        Some("thu") => Some(4),
        Some("fri") => Some(5),
        Some("sat") => Some(6),
        Some("sun") => Some(7),
        _ => None,
    };
    let first_day: i32 = fw_day.unwrap_or(match region.as_deref() {
        Some("US" | "CA" | "JP" | "BR" | "IL" | "SA" | "EG" | "IN" | "PH") => 7,
        Some("AE" | "AF" | "BH" | "IQ" | "IR" | "KW" | "OM" | "QA") => 6,
        _ => 1,
    });
    let weekend_days: Vec<JsValue> = match region.as_deref() {
        Some(
            "AF" | "AE" | "BH" | "DZ" | "EG" | "IQ" | "JO" | "KW" | "LY" | "OM" | "QA" | "SA"
            | "SD" | "SY" | "YE",
        ) => {
            vec![JsValue::from_int(4), JsValue::from_int(5)]
        }
        Some("IR") => vec![JsValue::from_int(5)],
        Some("IN") => vec![JsValue::from_int(7)],
        _ => vec![JsValue::from_int(6), JsValue::from_int(7)],
    };
    let obj = vm.heap.alloc_object(vm.object_proto)?;
    let _ = vm.heap.set_property(
        obj,
        "firstDay",
        JsValue::from_int(first_day),
        &mut vm.shapes,
    )?;
    let weekend = vm.heap.alloc_array(weekend_days)?;
    let _ = vm.heap.set_property(
        obj,
        "weekend",
        JsValue::from_handle(weekend),
        &mut vm.shapes,
    )?;
    Ok(JsValue::from_handle(obj))
}
