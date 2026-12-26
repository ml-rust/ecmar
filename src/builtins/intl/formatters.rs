//! ECMA-402 formatting and collation built-ins:
//! `Intl.NumberFormat`, `Intl.DateTimeFormat`, `Intl.Collator`,
//! `Intl.PluralRules`, and `Intl.RelativeTimeFormat`.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::HashMap;

use crate::builtins::date::{DateData, decompose_utc, now_ms};
use crate::builtins::string::{NormForm, unicode_normalize};
use crate::builtins::temporal::{
    TemporalInstantData, TemporalPlainDateData, TemporalPlainDateTimeData,
    TemporalPlainMonthDayData, TemporalPlainTimeData, TemporalPlainYearMonthData,
    TemporalZonedDateTimeData, iso_to_cal_ymd,
};
use crate::error::{EcmaError, EcmaResult};
use crate::heap::HeapObject;
use crate::property::{HostData, PropertyAttributes, PropertyDescriptor};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::{NativeCallable, Vm};

use super::{
    attach_methods_meta, check_options_arg, create_intl_ctor, ctor_instance, get_opt_bool,
    get_opt_str, get_opt_usize, make_part, require_ctor_instance, resolve_locale, set_fn_meta,
};

/// Installs `NumberFormat`, `DateTimeFormat`, `Collator`, `PluralRules`, and `RelativeTimeFormat`.
pub(crate) fn install(vm: &mut Vm, intl: Handle, object_proto: Handle) -> EcmaResult<()> {
    install_number_format(vm, intl, object_proto)?;
    install_date_time_format(vm, intl, object_proto)?;
    install_collator(vm, intl, object_proto)?;
    install_plural_rules(vm, intl, object_proto)?;
    install_relative_time_format(vm, intl, object_proto)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Intl.NumberFormat
// ---------------------------------------------------------------------------

struct NumberFormatData {
    locale: String,
    lang: String,
    region: Option<String>,
    numbering_system: String,
    style: String,
    currency: Option<String>,
    currency_display: String,
    currency_sign: String,
    unit: Option<String>,
    unit_display: String,
    min_int: usize,
    min_frac: usize,
    max_frac: usize,
    min_sig: Option<usize>,
    max_sig: Option<usize>,
    rounding_increment: usize,
    rounding_priority: String,
    trailing_zero_display: String,
    use_grouping: Option<&'static str>,
    notation: String,
    compact_display: Option<String>,
    sign_display: String,
    rounding_mode: String,
    bound_format: Option<JsValue>,
}

impl HostData for NumberFormatData {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
    fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        if let Some(f) = self.bound_format {
            visitor(f);
        }
    }
}

fn number_separators(lang: &str, region: Option<&str>) -> (&'static str, &'static str) {
    match lang {
        "pt" if region == Some("PT") => ("\u{00a0}", ","),
        "de" | "es" | "it" | "nl" | "pt" | "tr" | "id" => (".", ","),
        "fr" | "ru" | "sv" | "pl" | "uk" | "cs" => ("\u{00a0}", ","),
        "ms" => (",", "."),
        "en" if matches!(region, Some("DE")) => (".", ","),
        _ => (",", "."),
    }
}

fn currency_info(code: &str) -> (&'static str, &'static str, usize) {
    match code {
        "USD" => ("$", "US dollars", 2),
        "EUR" => ("\u{20ac}", "euros", 2),
        "GBP" => ("\u{00a3}", "British pounds", 2),
        "JPY" => ("\u{00a5}", "Japanese yen", 0),
        "CNY" => ("CN\u{00a5}", "Chinese yuan", 2),
        "MYR" => ("RM", "Malaysian ringgits", 2),
        "SGD" => ("S$", "Singapore dollars", 2),
        "KRW" => ("\u{20a9}", "South Korean won", 0),
        "INR" => ("\u{20b9}", "Indian rupees", 2),
        "AUD" => ("A$", "Australian dollars", 2),
        "CAD" => ("CA$", "Canadian dollars", 2),
        "CHF" => ("CHF", "Swiss francs", 2),
        _ => ("", "", 2),
    }
}

fn group_int_digits(digits: &str, sep: &str) -> String {
    group_int_digits_region(digits, sep, None)
}

fn group_int_digits_region(digits: &str, sep: &str, region: Option<&str>) -> String {
    if digits.len() <= 3 {
        return digits.to_owned();
    }
    if region == Some("IN") {
        // Indian numbering: last 3 digits, then groups of 2.
        let rest_len = digits.len() - 3;
        let mut out = String::with_capacity(digits.len() + (rest_len / 2 + 1) * sep.len());
        let first = rest_len % 2;
        if first > 0 {
            out.push_str(&digits[..first]);
            out.push_str(sep);
        }
        let mut i = first;
        while i < rest_len {
            out.push_str(&digits[i..i + 2]);
            out.push_str(sep);
            i += 2;
        }
        out.push_str(&digits[rest_len..]);
        return out;
    }
    let mut out = String::with_capacity(digits.len() + digits.len() / 3 * sep.len());
    let first = digits.len() % 3;
    if first > 0 {
        out.push_str(&digits[..first]);
    }
    let mut i = first;
    while i < digits.len() {
        if i > 0 {
            out.push_str(sep);
        }
        out.push_str(&digits[i..i + 3]);
        i += 3;
    }
    out
}

fn transliterate_digits(s: &str, numbering_system: &str) -> String {
    let base: Option<u32> = match numbering_system {
        "adlm" => Some(0x1E950),
        "ahom" => Some(0x11730),
        "arab" => Some(0x0660),
        "arabext" => Some(0x06F0),
        "bali" => Some(0x1B50),
        "beng" => Some(0x09E6),
        "bhks" => Some(0x11C50),
        "brah" => Some(0x11066),
        "cakm" => Some(0x11136),
        "cham" => Some(0xAA50),
        "deva" => Some(0x0966),
        "diak" => Some(0x11950),
        "fullwide" => Some(0xFF10),
        "gara" => Some(0x10D40),
        "gong" => Some(0x11DA0),
        "gonm" => Some(0x11D50),
        "gujr" => Some(0x0AE6),
        "gukh" => Some(0x16130),
        "guru" => Some(0x0A66),
        "hmng" => Some(0x16B50),
        "hmnp" => Some(0x1E140),
        "java" => Some(0xA9D0),
        "kali" => Some(0xA900),
        "kawi" => Some(0x11F50),
        "khmr" => Some(0x17E0),
        "knda" => Some(0x0CE6),
        "krai" => Some(0x16D70),
        "lana" => Some(0x1A80),
        "lanatham" => Some(0x1A90),
        "laoo" => Some(0x0ED0),
        "lepc" => Some(0x1C40),
        "limb" => Some(0x1946),
        "mathbold" => Some(0x1D7CE),
        "mathdbl" => Some(0x1D7D8),
        "mathmono" => Some(0x1D7F6),
        "mathsanb" => Some(0x1D7EC),
        "mathsans" => Some(0x1D7E2),
        "mlym" => Some(0x0D66),
        "modi" => Some(0x11650),
        "mong" => Some(0x1810),
        "mroo" => Some(0x16A60),
        "mtei" => Some(0xABF0),
        "mymr" => Some(0x1040),
        "mymrepka" => Some(0x116DA),
        "mymrpao" => Some(0x116D0),
        "mymrshan" => Some(0x1090),
        "mymrtlng" => Some(0xA9F0),
        "nagm" => Some(0x1E4F0),
        "newa" => Some(0x11450),
        "nkoo" => Some(0x07C0),
        "olck" => Some(0x1C50),
        "onao" => Some(0x1E5F1),
        "orya" => Some(0x0B66),
        "osma" => Some(0x104A0),
        "outlined" => Some(0x1CCF0),
        "rohg" => Some(0x10D30),
        "saur" => Some(0xA8D0),
        "segment" => Some(0x1FBF0),
        "shrd" => Some(0x111D0),
        "sind" => Some(0x112F0),
        "sinh" => Some(0x0DE6),
        "sora" => Some(0x110F0),
        "sund" => Some(0x1BB0),
        "sunu" => Some(0x11BF0),
        "takr" => Some(0x116C0),
        "talu" => Some(0x19D0),
        "tamldec" => Some(0x0BE6),
        "telu" => Some(0x0C66),
        "thai" => Some(0x0E50),
        "tibt" => Some(0x0F20),
        "tirh" => Some(0x114D0),
        "tnsa" => Some(0x16AC0),
        "tols" => Some(0x11DE0),
        "vaii" => Some(0xA620),
        "wara" => Some(0x118E0),
        "wcho" => Some(0x1E2F0),
        "hanidec" => {
            const HANIDEC: [char; 10] = [
                '\u{3007}', '\u{4e00}', '\u{4e8c}', '\u{4e09}', '\u{56db}', '\u{4e94}', '\u{516d}',
                '\u{4e03}', '\u{516b}', '\u{4e5d}',
            ];
            let mut out = String::with_capacity(s.len() * 3);
            for c in s.chars() {
                if let Some(d) = c.to_digit(10) {
                    out.push(HANIDEC[d as usize]);
                } else {
                    out.push(c);
                }
            }
            return out;
        }
        _ => return s.to_owned(),
    };
    let Some(base) = base else {
        return s.to_owned();
    };
    let mut out = String::with_capacity(s.len() * 3);
    for c in s.chars() {
        if let Some(d) = c.to_digit(10) {
            if let Some(mapped) = char::from_u32(base + d) {
                out.push(mapped);
            } else {
                out.push(c);
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn is_sanctioned_simple_unit(u: &str) -> bool {
    matches!(
        u,
        "acre"
            | "bit"
            | "byte"
            | "celsius"
            | "centimeter"
            | "day"
            | "degree"
            | "fahrenheit"
            | "fluid-ounce"
            | "foot"
            | "gallon"
            | "gigabit"
            | "gigabyte"
            | "gram"
            | "hectare"
            | "hour"
            | "inch"
            | "kilobit"
            | "kilobyte"
            | "kilogram"
            | "kilometer"
            | "liter"
            | "megabit"
            | "megabyte"
            | "meter"
            | "microsecond"
            | "mile"
            | "mile-scandinavian"
            | "milliliter"
            | "millimeter"
            | "millisecond"
            | "minute"
            | "month"
            | "nanosecond"
            | "ounce"
            | "percent"
            | "petabyte"
            | "pound"
            | "second"
            | "stone"
            | "terabit"
            | "terabyte"
            | "week"
            | "yard"
            | "year"
    )
}

fn is_well_formed_unit_identifier(u: &str) -> bool {
    if is_sanctioned_simple_unit(u) {
        return true;
    }
    if let Some((num, den)) = u.split_once("-per-") {
        return is_sanctioned_simple_unit(num) && is_sanctioned_simple_unit(den);
    }
    false
}

/// Exact decimal representation: value = sum(digits[i] * 10^(exp - i)).
/// Invariant: if `digits` is non-empty, `digits[0] != 0`.
struct DecimalInput {
    negative: bool,
    digits: Vec<u8>,
    exp: i32,
    is_nan: bool,
    is_inf: bool,
}

impl DecimalInput {
    fn nan() -> Self {
        Self {
            negative: false,
            digits: Vec::new(),
            exp: 0,
            is_nan: true,
            is_inf: false,
        }
    }

    fn zero(negative: bool) -> Self {
        Self {
            negative,
            digits: Vec::new(),
            exp: 0,
            is_nan: false,
            is_inf: false,
        }
    }

    fn inf(negative: bool) -> Self {
        Self {
            negative,
            digits: Vec::new(),
            exp: 0,
            is_nan: false,
            is_inf: true,
        }
    }

    fn from_parts(negative: bool, mut digits: Vec<u8>, mut exp: i32) -> Self {
        let mut start = 0;
        while start < digits.len() && digits[start] == 0 {
            start += 1;
            exp -= 1;
        }
        if start == digits.len() {
            return Self::zero(negative);
        }
        digits.drain(0..start);
        while digits.last() == Some(&0) {
            digits.pop();
        }
        Self {
            negative,
            digits,
            exp,
            is_nan: false,
            is_inf: false,
        }
    }

    fn from_f64(raw: f64) -> Self {
        if raw.is_nan() {
            return Self::nan();
        }
        let negative = raw.is_sign_negative();
        let abs = raw.abs();
        if abs.is_infinite() {
            return Self::inf(negative);
        }
        if abs == 0.0 {
            return Self::zero(negative);
        }
        let s = abs.to_string();
        let mut dec = parse_decimal_unsigned(&s).unwrap_or_else(|| Self::zero(false));
        dec.negative = negative;
        dec
    }

    fn from_i128(n: i128) -> Self {
        if n == 0 {
            return Self::zero(false);
        }
        let s = n.unsigned_abs().to_string();
        let digits = s.bytes().map(|b| b - b'0').collect::<Vec<u8>>();
        let exp = (digits.len() as i32) - 1;
        Self::from_parts(n < 0, digits, exp)
    }

    fn from_js_str(raw: &str) -> Option<Self> {
        let s = raw.trim_matches(is_js_whitespace);
        if s.is_empty() {
            return Some(Self::zero(false));
        }
        let (has_sign, negative, rest) = if let Some(r) = s.strip_prefix('-') {
            (true, true, r)
        } else if let Some(r) = s.strip_prefix('+') {
            (true, false, r)
        } else {
            (false, false, s)
        };
        if rest == "Infinity" {
            return Some(Self::inf(negative));
        }
        let radix_str = if let Some(d) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X"))
        {
            Some((16u32, d))
        } else if let Some(d) = rest.strip_prefix("0o").or_else(|| rest.strip_prefix("0O")) {
            Some((8u32, d))
        } else {
            rest.strip_prefix("0b")
                .or_else(|| rest.strip_prefix("0B"))
                .map(|d| (2u32, d))
        };
        if let Some((radix, digits)) = radix_str {
            if !has_sign
                && !digits.is_empty()
                && let Ok(v) = u128::from_str_radix(digits, radix)
                && let Ok(iv) = i128::try_from(v)
            {
                return Some(Self::from_i128(iv));
            }
            return None;
        }
        let mut dec = parse_decimal_unsigned(rest)?;
        dec.negative = negative;
        Some(dec)
    }

    fn is_zero(&self) -> bool {
        self.digits.is_empty() && !self.is_nan && !self.is_inf
    }

    fn is_one(&self) -> bool {
        self.digits == [1] && self.exp == 0
    }
}

fn is_js_whitespace(c: char) -> bool {
    matches!(
        c,
        '\u{0009}'
            | '\u{000B}'
            | '\u{000C}'
            | '\u{0020}'
            | '\u{00A0}'
            | '\u{FEFF}'
            | '\u{1680}'
            | '\u{2000}'
            ..='\u{200A}'
                | '\u{202F}'
                | '\u{205F}'
                | '\u{3000}'
                | '\u{000A}'
                | '\u{000D}'
                | '\u{2028}'
                | '\u{2029}'
    )
}

fn parse_decimal_unsigned(s: &str) -> Option<DecimalInput> {
    if s.is_empty() {
        return None;
    }
    let (mant, exp_offset) = match s.find(['e', 'E']) {
        Some(idx) => {
            let e_str = &s[idx + 1..];
            let e = e_str.parse::<i32>().ok()?;
            (&s[..idx], e)
        }
        None => (s, 0),
    };
    let (int_s, frac_s) = match mant.split_once('.') {
        Some((i, f)) => {
            if f.contains('.') {
                return None;
            }
            (i, f)
        }
        None => (mant, ""),
    };
    if int_s.is_empty() && frac_s.is_empty() {
        return None;
    }
    if !int_s.bytes().all(|b| b.is_ascii_digit()) || !frac_s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let mut digits = Vec::with_capacity(int_s.len() + frac_s.len());
    for b in int_s.bytes() {
        digits.push(b - b'0');
    }
    for b in frac_s.bytes() {
        digits.push(b - b'0');
    }
    let exp = (int_s.len() as i32) - 1 + exp_offset;
    Some(DecimalInput::from_parts(false, digits, exp))
}

fn should_round_up(
    mode: &str,
    negative: bool,
    last_kept_odd: bool,
    has_rem: bool,
    cmp_half: Ordering,
) -> bool {
    if !has_rem {
        return false;
    }
    match mode {
        "trunc" => false,
        "expand" => true,
        "ceil" => !negative,
        "floor" => negative,
        "halfTrunc" => cmp_half == Ordering::Greater,
        "halfCeil" => cmp_half == Ordering::Greater || (cmp_half == Ordering::Equal && !negative),
        "halfFloor" => cmp_half == Ordering::Greater || (cmp_half == Ordering::Equal && negative),
        "halfEven" => {
            cmp_half == Ordering::Greater || (cmp_half == Ordering::Equal && last_kept_odd)
        }
        // "halfExpand" (ECMA-402 default)
        _ => cmp_half != Ordering::Less,
    }
}

fn add_one_digits(digits: &mut Vec<u8>) -> bool {
    let mut carry = true;
    for d in digits.iter_mut().rev() {
        if *d == 9 {
            *d = 0;
        } else {
            *d += 1;
            carry = false;
            break;
        }
    }
    if carry {
        digits.insert(0, 1);
    }
    carry
}

fn cmp_slice_to_half(rem: &[u8]) -> Ordering {
    if rem.is_empty() {
        return Ordering::Less;
    }
    match rem[0].cmp(&5) {
        Ordering::Less => Ordering::Less,
        Ordering::Greater => Ordering::Greater,
        Ordering::Equal => {
            if rem[1..].iter().any(|&d| d != 0) {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
    }
}

fn digits_to_string(digits: &[u8]) -> String {
    let mut s = String::with_capacity(digits.len());
    for &d in digits {
        s.push((b'0' + d) as char);
    }
    s
}

/// Rounds `dec` to fixed fractional digits with optional `rounding_increment` (>= 1).
/// Returns `(int_part, frac_part, rounding_magnitude)`.
fn round_fixed_dec(
    dec: &DecimalInput,
    min_int: usize,
    min_frac: usize,
    max_frac: usize,
    increment: usize,
    mode: &str,
    strip_if_integer: bool,
) -> (String, String, i32) {
    let r_mag = -(max_frac as i32);
    let mut scaled: Vec<u8> = if dec.is_zero() {
        vec![0]
    } else if increment <= 1 {
        let keep_len = dec.exp - r_mag + 1;
        if keep_len <= 0 {
            let cmp_half = if keep_len == 0 {
                cmp_slice_to_half(&dec.digits)
            } else {
                Ordering::Less
            };
            if should_round_up(mode, dec.negative, false, true, cmp_half) {
                vec![1]
            } else {
                vec![0]
            }
        } else if (keep_len as usize) >= dec.digits.len() {
            let mut v = dec.digits.clone();
            v.resize(keep_len as usize, 0);
            v
        } else {
            let kl = keep_len as usize;
            let mut kept = dec.digits[..kl].to_vec();
            let rem = &dec.digits[kl..];
            let has_rem = rem.iter().any(|&d| d != 0);
            let cmp_half = cmp_slice_to_half(rem);
            let last_odd = kept.last().copied().unwrap_or(0) % 2 == 1;
            if should_round_up(mode, dec.negative, last_odd, has_rem, cmp_half) {
                add_one_digits(&mut kept);
            }
            kept
        }
    } else {
        // Exact integer scaling by 10^max_frac, then divide by `increment`.
        let inc = increment as u64;
        let int_len = dec.exp - r_mag + 1;
        let (int_digits, rem_digits): (Vec<u8>, &[u8]) = if int_len <= 0 {
            (vec![0], &dec.digits[..])
        } else if (int_len as usize) >= dec.digits.len() {
            let mut v = dec.digits.clone();
            v.resize(int_len as usize, 0);
            (v, &[])
        } else {
            let il = int_len as usize;
            (dec.digits[..il].to_vec(), &dec.digits[il..])
        };
        let has_sub_frac = rem_digits.iter().any(|&d| d != 0);
        let mut q = Vec::with_capacity(int_digits.len());
        let mut rem: u64 = 0;
        for d in int_digits {
            let cur = rem * 10 + u64::from(d);
            q.push((cur / inc) as u8);
            rem = cur % inc;
        }
        let first_nz = q.iter().position(|&d| d != 0).unwrap_or(q.len());
        if first_nz == q.len() {
            q.clear();
            q.push(0);
        } else if first_nz > 0 {
            q.drain(0..first_nz);
        }
        let has_rem = rem > 0 || has_sub_frac;
        let cmp_half = match (2 * rem).cmp(&inc) {
            Ordering::Greater => Ordering::Greater,
            Ordering::Equal => {
                if has_sub_frac {
                    Ordering::Greater
                } else {
                    Ordering::Equal
                }
            }
            Ordering::Less if 2 * rem + 1 == inc => {
                if int_len < 0 {
                    Ordering::Less
                } else {
                    cmp_slice_to_half(rem_digits)
                }
            }
            Ordering::Less => Ordering::Less,
        };
        let last_odd = q.last().copied().unwrap_or(0) % 2 == 1;
        if should_round_up(mode, dec.negative, last_odd, has_rem, cmp_half) {
            add_one_digits(&mut q);
        }
        // Multiply q back by `inc`.
        let mut out = Vec::with_capacity(q.len() + 4);
        let mut carry: u64 = 0;
        for &d in q.iter().rev() {
            let prod = u64::from(d) * inc + carry;
            out.push((prod % 10) as u8);
            carry = prod / 10;
        }
        while carry > 0 {
            out.push((carry % 10) as u8);
            carry /= 10;
        }
        out.reverse();
        out
    };

    // Strip leading zeros.
    let first_nz = scaled.iter().position(|&d| d != 0).unwrap_or(scaled.len());
    if first_nz == scaled.len() {
        scaled.clear();
    } else if first_nz > 0 {
        scaled.drain(0..first_nz);
    }

    let (mut int_part, mut frac_part) = if scaled.len() <= max_frac {
        let mut f = String::with_capacity(max_frac);
        for _ in 0..(max_frac - scaled.len()) {
            f.push('0');
        }
        f.push_str(&digits_to_string(&scaled));
        ("0".to_owned(), f)
    } else {
        let split = scaled.len() - max_frac;
        (
            digits_to_string(&scaled[..split]),
            digits_to_string(&scaled[split..]),
        )
    };

    if strip_if_integer && frac_part.bytes().all(|b| b == b'0') {
        frac_part.clear();
    } else {
        while frac_part.len() > min_frac && frac_part.ends_with('0') {
            frac_part.pop();
        }
    }
    while int_part.len() < min_int {
        int_part.insert(0, '0');
    }
    (int_part, frac_part, r_mag)
}

/// Rounds `dec` to `min_sig..=max_sig` significant digits.
/// Returns `(int_part, frac_part, rounding_magnitude)`.
fn round_significant_dec(
    dec: &DecimalInput,
    min_int: usize,
    min_sig: usize,
    max_sig: usize,
    mode: &str,
    strip_if_integer: bool,
) -> (String, String, i32) {
    if dec.is_zero() {
        let mut int_part = "0".to_owned();
        while int_part.len() < min_int {
            int_part.insert(0, '0');
        }
        let frac_part = if strip_if_integer || min_sig <= 1 {
            String::new()
        } else {
            "0".repeat(min_sig - 1)
        };
        return (int_part, frac_part, -(min_sig as i32) + 1);
    }

    let mut exp = dec.exp;
    let mut kept = if dec.digits.len() <= max_sig {
        dec.digits.clone()
    } else {
        let mut k = dec.digits[..max_sig].to_vec();
        let rem = &dec.digits[max_sig..];
        let has_rem = rem.iter().any(|&d| d != 0);
        let cmp_half = cmp_slice_to_half(rem);
        let last_odd = k.last().copied().unwrap_or(0) % 2 == 1;
        if should_round_up(mode, dec.negative, last_odd, has_rem, cmp_half)
            && add_one_digits(&mut k)
        {
            exp += 1;
            k.truncate(max_sig);
        }
        k
    };
    while kept.len() > min_sig && kept.last() == Some(&0) {
        kept.pop();
    }
    while kept.len() < min_sig {
        kept.push(0);
    }
    let r_mag = exp - (max_sig as i32) + 1;

    let (mut int_part, mut frac_part) = if exp < 0 {
        let mut f = "0".repeat((-exp - 1) as usize);
        f.push_str(&digits_to_string(&kept));
        ("0".to_owned(), f)
    } else {
        let int_len = (exp + 1) as usize;
        if int_len >= kept.len() {
            let mut i = digits_to_string(&kept);
            i.push_str(&"0".repeat(int_len - kept.len()));
            (i, String::new())
        } else {
            (
                digits_to_string(&kept[..int_len]),
                digits_to_string(&kept[int_len..]),
            )
        }
    };

    if strip_if_integer && frac_part.bytes().all(|b| b == b'0') {
        frac_part.clear();
    }
    while int_part.len() < min_int {
        int_part.insert(0, '0');
    }
    (int_part, frac_part, r_mag)
}

fn format_number_parts(cfg: &NumberFormatData, raw: f64) -> Vec<(&'static str, String)> {
    format_number_parts_dec(cfg, DecimalInput::from_f64(raw))
}

fn format_number_parts_dec(
    cfg: &NumberFormatData,
    mut dec: DecimalInput,
) -> Vec<(&'static str, String)> {
    let mut parts = Vec::new();
    if dec.is_nan {
        if cfg.sign_display == "always" {
            parts.push(("plusSign", "+".to_owned()));
        }
        let nan_str = if cfg.lang == "zh" && cfg.region.as_deref() == Some("TW") {
            "\u{975e}\u{6578}\u{503c}"
        } else {
            "NaN"
        };
        parts.push(("nan", nan_str.to_owned()));
        return parts;
    }
    let negative = dec.negative;
    let is_input_zero = dec.is_zero();
    let is_input_one = dec.is_one();

    let show_plus = match cfg.sign_display.as_str() {
        "always" => !negative,
        "exceptZero" => !negative && !is_input_zero,
        _ => false,
    };
    let show_minus = match cfg.sign_display.as_str() {
        "never" => false,
        "negative" => negative && !is_input_zero,
        "exceptZero" => negative && !is_input_zero,
        _ => negative,
    };
    let accounting_wrap = show_minus
        && cfg.style == "currency"
        && cfg.currency_sign == "accounting"
        && cfg.lang != "de";

    if dec.is_inf {
        if accounting_wrap {
            parts.push(("literal", "(".to_owned()));
        } else if show_minus {
            parts.push(("minusSign", "-".to_owned()));
        } else if show_plus {
            parts.push(("plusSign", "+".to_owned()));
        }
        parts.push(("infinity", "\u{221e}".to_owned()));
        if accounting_wrap {
            parts.push(("literal", ")".to_owned()));
        }
        return parts;
    }

    let (group_sep, dec_sep) = number_separators(&cfg.lang, cfg.region.as_deref());
    if cfg.style == "percent" && !dec.is_zero() {
        dec.exp += 2;
    }

    let mut suffix_unit: Option<(&'static str, &'static str)> = None;
    let mut exp_val: Option<i32> = None;
    let is_compact_long = cfg.compact_display.as_deref() == Some("long");

    match cfg.notation.as_str() {
        "scientific" if !dec.is_zero() => {
            exp_val = Some(dec.exp);
            dec.exp = 0;
        }
        "engineering" if !dec.is_zero() => {
            let e = dec.exp.div_euclid(3) * 3;
            dec.exp -= e;
            exp_val = Some(e);
        }
        "compact" if !dec.is_zero() => {
            if cfg.lang == "ja" {
                if dec.exp >= 12 {
                    dec.exp -= 12;
                    suffix_unit = Some(("", "\u{5146}"));
                } else if dec.exp >= 8 {
                    dec.exp -= 8;
                    suffix_unit = Some(("", "\u{5104}"));
                } else if dec.exp >= 4 {
                    dec.exp -= 4;
                    suffix_unit = Some(("", "\u{4e07}"));
                }
            } else if cfg.lang == "zh" {
                let trad = matches!(cfg.region.as_deref(), Some("TW") | Some("HK") | Some("MO"));
                if dec.exp >= 12 {
                    dec.exp -= 12;
                    suffix_unit = Some(("", "\u{5146}"));
                } else if dec.exp >= 8 {
                    dec.exp -= 8;
                    suffix_unit = Some(("", if trad { "\u{5104}" } else { "\u{4ebf}" }));
                } else if dec.exp >= 4 {
                    dec.exp -= 4;
                    suffix_unit = Some(("", if trad { "\u{842c}" } else { "\u{4e07}" }));
                }
            } else if cfg.lang == "ko" {
                if dec.exp >= 12 {
                    dec.exp -= 12;
                    suffix_unit = Some(("", "\u{c870}"));
                } else if dec.exp >= 8 {
                    dec.exp -= 8;
                    suffix_unit = Some(("", "\u{c5b5}"));
                } else if dec.exp >= 4 {
                    dec.exp -= 4;
                    suffix_unit = Some(("", "\u{b9cc}"));
                } else if dec.exp >= 3 {
                    dec.exp -= 3;
                    suffix_unit = Some(("", "\u{cc9c}"));
                }
            } else if cfg.lang == "de" {
                if is_compact_long {
                    if dec.exp >= 12 {
                        dec.exp -= 12;
                        suffix_unit = Some((" ", "Billionen"));
                    } else if dec.exp >= 9 {
                        dec.exp -= 9;
                        suffix_unit = Some((" ", "Milliarden"));
                    } else if dec.exp >= 6 {
                        dec.exp -= 6;
                        suffix_unit = Some((" ", "Millionen"));
                    } else if dec.exp >= 3 {
                        dec.exp -= 3;
                        suffix_unit = Some((" ", "Tausend"));
                    }
                } else if dec.exp >= 12 {
                    dec.exp -= 12;
                    suffix_unit = Some(("\u{00a0}", "Bio."));
                } else if dec.exp >= 9 {
                    dec.exp -= 9;
                    suffix_unit = Some(("\u{00a0}", "Mrd."));
                } else if dec.exp >= 6 {
                    dec.exp -= 6;
                    suffix_unit = Some(("\u{00a0}", "Mio."));
                }
            } else if cfg.lang == "en" && cfg.region.as_deref() == Some("IN") {
                if is_compact_long {
                    if dec.exp >= 7 {
                        dec.exp -= 7;
                        suffix_unit = Some((" ", "crore"));
                    } else if dec.exp >= 5 {
                        dec.exp -= 5;
                        suffix_unit = Some((" ", "lakh"));
                    } else if dec.exp >= 3 {
                        dec.exp -= 3;
                        suffix_unit = Some((" ", "thousand"));
                    }
                } else if dec.exp >= 7 {
                    dec.exp -= 7;
                    suffix_unit = Some(("", "Cr"));
                } else if dec.exp >= 5 {
                    dec.exp -= 5;
                    suffix_unit = Some(("", "L"));
                } else if dec.exp >= 3 {
                    dec.exp -= 3;
                    suffix_unit = Some(("", "K"));
                }
            } else if is_compact_long {
                if dec.exp >= 12 {
                    dec.exp -= 12;
                    suffix_unit = Some((" ", "trillion"));
                } else if dec.exp >= 9 {
                    dec.exp -= 9;
                    suffix_unit = Some((" ", "billion"));
                } else if dec.exp >= 6 {
                    dec.exp -= 6;
                    suffix_unit = Some((" ", "million"));
                } else if dec.exp >= 3 {
                    dec.exp -= 3;
                    suffix_unit = Some((" ", "thousand"));
                }
            } else if dec.exp >= 12 {
                dec.exp -= 12;
                suffix_unit = Some(("", "T"));
            } else if dec.exp >= 9 {
                dec.exp -= 9;
                suffix_unit = Some(("", "B"));
            } else if dec.exp >= 6 {
                dec.exp -= 6;
                suffix_unit = Some(("", "M"));
            } else if dec.exp >= 3 {
                dec.exp -= 3;
                suffix_unit = Some(("", "K"));
            }
        }
        _ => {}
    }

    // Currency prefix (for symbol/code).
    let mut currency_suffix: Option<String> = None;
    if cfg.style == "currency"
        && let Some(code) = &cfg.currency
    {
        let (sym, name, _) = currency_info(code);
        match cfg.currency_display.as_str() {
            "code" => {
                parts.push(("currency", code.clone()));
                parts.push(("literal", "\u{00a0}".to_owned()));
            }
            "name" => {
                let label = if name.is_empty() { code.as_str() } else { name };
                currency_suffix = Some(label.to_owned());
            }
            _ => {
                let label = if code == "USD"
                    && (cfg.lang == "ko"
                        || (cfg.lang == "zh" && cfg.region.as_deref() == Some("TW")))
                {
                    "US$"
                } else if sym.is_empty() {
                    code.as_str()
                } else {
                    sym
                };
                if matches!(cfg.lang.as_str(), "de" | "fr" | "es")
                    || (cfg.lang == "pt" && cfg.region.as_deref() == Some("PT"))
                {
                    currency_suffix = Some(label.to_owned());
                } else {
                    parts.push(("currency", label.to_owned()));
                }
            }
        }
    }

    let strip_if_integer = cfg.trailing_zero_display == "stripIfInteger";
    let (int_part, frac_part) = match (cfg.min_sig, cfg.max_sig, cfg.rounding_priority.as_str()) {
        (Some(mn_s), Some(mx_s), "morePrecision") => {
            let r1 = round_significant_dec(
                &dec,
                cfg.min_int,
                mn_s,
                mx_s,
                &cfg.rounding_mode,
                strip_if_integer,
            );
            let r2 = round_fixed_dec(
                &dec,
                cfg.min_int,
                cfg.min_frac,
                cfg.max_frac,
                1,
                &cfg.rounding_mode,
                strip_if_integer,
            );
            if r1.2 <= r2.2 {
                (r1.0, r1.1)
            } else {
                (r2.0, r2.1)
            }
        }
        (Some(mn_s), Some(mx_s), "lessPrecision") => {
            let r1 = round_significant_dec(
                &dec,
                cfg.min_int,
                mn_s,
                mx_s,
                &cfg.rounding_mode,
                strip_if_integer,
            );
            let r2 = round_fixed_dec(
                &dec,
                cfg.min_int,
                cfg.min_frac,
                cfg.max_frac,
                1,
                &cfg.rounding_mode,
                strip_if_integer,
            );
            if r1.2 >= r2.2 {
                (r1.0, r1.1)
            } else {
                (r2.0, r2.1)
            }
        }
        (Some(mn_s), Some(mx_s), _) => {
            let r = round_significant_dec(
                &dec,
                cfg.min_int,
                mn_s,
                mx_s,
                &cfg.rounding_mode,
                strip_if_integer,
            );
            (r.0, r.1)
        }
        _ => {
            let eff_max_frac = if cfg.notation == "compact" && cfg.min_frac == 0 {
                if suffix_unit.is_none() && dec.exp >= 3 {
                    // Unscaled compact integer (e.g. de-DE 98765 -> 98.765, 9876 -> 9876).
                    0
                } else if dec.exp >= 1 {
                    0
                } else if dec.exp >= 0 || dec.is_zero() {
                    1
                } else {
                    ((-dec.exp) as usize + 1).min(15)
                }
            } else {
                cfg.max_frac
            };
            let r = round_fixed_dec(
                &dec,
                cfg.min_int,
                cfg.min_frac,
                eff_max_frac,
                cfg.rounding_increment,
                &cfg.rounding_mode,
                strip_if_integer,
            );
            (r.0, r.1)
        }
    };

    let is_rounded_zero =
        int_part.bytes().all(|b| b == b'0') && frac_part.bytes().all(|b| b == b'0');
    let emit_minus = match cfg.sign_display.as_str() {
        "negative" | "exceptZero" => negative && !is_rounded_zero,
        _ => show_minus,
    };
    let emit_plus = match cfg.sign_display.as_str() {
        "exceptZero" => !negative && !is_rounded_zero,
        _ => show_plus,
    };
    let accounting_wrap = emit_minus
        && cfg.style == "currency"
        && cfg.currency_sign == "accounting"
        && cfg.lang != "de";
    if accounting_wrap {
        parts.insert(0, ("literal", "(".to_owned()));
    } else if emit_minus {
        parts.insert(0, ("minusSign", "-".to_owned()));
    } else if emit_plus {
        parts.insert(0, ("plusSign", "+".to_owned()));
    }
    if cfg.style == "unit"
        && cfg.unit_display == "long"
        && cfg.unit.as_deref() == Some("kilometer-per-hour")
    {
        let prefix = match cfg.lang.as_str() {
            "ja" => Some(("時速", "")),
            "ko" => Some(("시속", " ")),
            "zh" => Some(("每小時", "")),
            _ => None,
        };
        if let Some((p, sep)) = prefix {
            if !sep.is_empty() {
                parts.insert(0, ("literal", sep.to_owned()));
            }
            parts.insert(0, ("unit", p.to_owned()));
        }
    }

    let should_group = match cfg.use_grouping {
        None => false,
        Some("min2") => {
            matches!(cfg.notation.as_str(), "standard" | "compact") && int_part.len() >= 5
        }
        Some("auto") | Some("always") => {
            matches!(cfg.notation.as_str(), "standard" | "compact")
        }
        Some(_) => cfg.notation == "standard",
    };
    if should_group && suffix_unit.is_none() {
        let grouped = group_int_digits_region(&int_part, group_sep, cfg.region.as_deref());
        let chunks: Vec<&str> = grouped.split(group_sep).collect();
        for (idx, chunk) in chunks.iter().enumerate() {
            if idx > 0 {
                parts.push(("group", group_sep.to_owned()));
            }
            parts.push((
                "integer",
                transliterate_digits(chunk, &cfg.numbering_system),
            ));
        }
    } else {
        parts.push((
            "integer",
            transliterate_digits(&int_part, &cfg.numbering_system),
        ));
    }

    if !frac_part.is_empty() {
        parts.push(("decimal", dec_sep.to_owned()));
        parts.push((
            "fraction",
            transliterate_digits(&frac_part, &cfg.numbering_system),
        ));
    }

    if let Some((sep, u)) = suffix_unit {
        if !sep.is_empty() {
            parts.push(("literal", sep.to_owned()));
        }
        parts.push(("compact", u.to_owned()));
    }
    if let Some(e) = exp_val {
        parts.push(("exponentSeparator", "E".to_owned()));
        if e < 0 {
            parts.push(("exponentMinusSign", "-".to_owned()));
            parts.push((
                "exponentInteger",
                transliterate_digits(&e.unsigned_abs().to_string(), &cfg.numbering_system),
            ));
        } else {
            parts.push((
                "exponentInteger",
                transliterate_digits(&e.to_string(), &cfg.numbering_system),
            ));
        }
    }
    if cfg.style == "percent" {
        if cfg.lang == "de" {
            parts.push(("literal", "\u{00a0}".to_owned()));
        }
        parts.push(("percentSign", "%".to_owned()));
    } else if cfg.style == "unit"
        && let Some(unit) = &cfg.unit
    {
        let (emit_space, label) =
            match (cfg.lang.as_str(), cfg.unit_display.as_str(), unit.as_str()) {
                ("ja", "long", "kilometer-per-hour") => (false, "キロメートル"),
                ("ko", "long", "kilometer-per-hour") => (false, "킬로미터"),
                ("zh", "long", "kilometer-per-hour") => (false, "公里"),
                ("zh", "short" | "narrow", "kilometer-per-hour") => {
                    (cfg.unit_display == "short", "公里/小時")
                }
                (_, "short" | "narrow", "percent") => (false, "%"),
                ("de", "narrow", _) => (
                    true,
                    unit_label(unit, &cfg.unit_display, &cfg.lang, is_input_one),
                ),
                ("ko" | "ja", "short" | "narrow", _) | (_, "narrow", _) => (
                    false,
                    unit_label(unit, &cfg.unit_display, &cfg.lang, is_input_one),
                ),
                _ => (
                    true,
                    unit_label(unit, &cfg.unit_display, &cfg.lang, is_input_one),
                ),
            };
        if emit_space {
            parts.push(("literal", " ".to_owned()));
        }
        parts.push(("unit", label.to_owned()));
    }
    if let Some(sfx) = currency_suffix {
        parts.push(("literal", "\u{00a0}".to_owned()));
        parts.push(("currency", sfx));
    }
    if accounting_wrap {
        parts.push(("literal", ")".to_owned()));
    }
    parts
}

fn unit_label<'a>(unit: &'a str, display: &str, lang: &str, singular: bool) -> &'a str {
    if display == "long" && lang == "de" && unit == "kilometer-per-hour" {
        return "Kilometer pro Stunde";
    }
    match display {
        "long" => match (unit, singular) {
            ("kilometer-per-hour", true) => "kilometer per hour",
            ("kilometer-per-hour", false) => "kilometers per hour",
            ("year", true) => "year",
            ("year", false) => "years",
            ("month", true) => "month",
            ("month", false) => "months",
            ("week", true) => "week",
            ("week", false) => "weeks",
            ("day", true) => "day",
            ("day", false) => "days",
            ("hour", true) => "hour",
            ("hour", false) => "hours",
            ("minute", true) => "minute",
            ("minute", false) => "minutes",
            ("second", true) => "second",
            ("second", false) => "seconds",
            ("millisecond", true) => "millisecond",
            ("millisecond", false) => "milliseconds",
            ("microsecond", true) => "microsecond",
            ("microsecond", false) => "microseconds",
            ("nanosecond", true) => "nanosecond",
            ("nanosecond", false) => "nanoseconds",
            _ => unit_short_label(unit),
        },
        "short" if unit == "day" => {
            if singular {
                "day"
            } else {
                "days"
            }
        }
        "narrow" => match unit {
            "year" => "y",
            "month" => "m",
            "week" => "w",
            "day" => "d",
            "hour" => "h",
            "minute" => "m",
            "second" => "s",
            "millisecond" => "ms",
            "microsecond" => "\u{03bc}s",
            "nanosecond" => "ns",
            _ => unit_short_label(unit),
        },
        _ => unit_short_label(unit),
    }
}

fn unit_short_label(unit: &str) -> &str {
    match unit {
        "kilometer" => "km",
        "kilometer-per-hour" => "km/h",
        "meter" => "m",
        "centimeter" => "cm",
        "millimeter" => "mm",
        "kilogram" => "kg",
        "gram" => "g",
        "celsius" => "\u{00b0}C",
        "fahrenheit" => "\u{00b0}F",
        "year" => "yr",
        "month" => "mo",
        "week" => "wk",
        "second" => "sec",
        "minute" => "min",
        "hour" => "hr",
        "day" => "day",
        "millisecond" => "ms",
        "microsecond" => "\u{03bc}s",
        "nanosecond" => "ns",
        "liter" => "L",
        "milliliter" => "mL",
        "percent" => "%",
        other => other,
    }
}

fn build_number_format_data(
    vm: &mut Vm,
    locales: JsValue,
    opts: JsValue,
) -> EcmaResult<NumberFormatData> {
    let mut loc = resolve_locale(vm, locales)?;
    if let Some(lm) = get_opt_str(vm, opts, "localeMatcher")?
        && !matches!(lm.as_str(), "lookup" | "best fit")
    {
        return Err(EcmaError::RangeError(format!(
            "Invalid localeMatcher value '{lm}'"
        )));
    }
    let nu_opt = get_opt_str(vm, opts, "numberingSystem")?;
    if let Some(nu) = &nu_opt
        && !super::locale::is_valid_unicode_type(nu)
    {
        return Err(EcmaError::RangeError(format!(
            "Invalid numberingSystem value '{nu}'"
        )));
    }
    loc.u_extra.clear();
    loc.u_attributes.clear();
    loc.calendar = None;
    loc.collation = None;
    loc.first_day_of_week = None;
    loc.hour_cycle = None;
    loc.numeric = None;
    loc.case_first = None;
    let loc_nu_valid = loc
        .numbering_system
        .as_deref()
        .filter(|nu| super::is_supported_numbering_system(nu))
        .map(str::to_owned);
    let opt_nu_valid = nu_opt
        .as_deref()
        .map(str::to_ascii_lowercase)
        .filter(|nu| super::is_supported_numbering_system(nu));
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
    let style = get_opt_str(vm, opts, "style")?.unwrap_or_else(|| "decimal".to_owned());
    if !matches!(style.as_str(), "decimal" | "currency" | "percent" | "unit") {
        return Err(EcmaError::RangeError(format!(
            "Invalid style value '{style}'"
        )));
    }
    let currency = get_opt_str(vm, opts, "currency")?.map(|c| c.to_ascii_uppercase());
    if let Some(c) = &currency
        && (c.len() != 3 || !c.bytes().all(|b| b.is_ascii_alphabetic()))
    {
        return Err(EcmaError::RangeError(format!(
            "Invalid currency code '{c}'"
        )));
    }
    if style == "currency" && currency.is_none() {
        return Err(EcmaError::TypeError(
            "Currency code is required with currency style".into(),
        ));
    }
    let currency = if style == "currency" { currency } else { None };
    let currency_display =
        get_opt_str(vm, opts, "currencyDisplay")?.unwrap_or_else(|| "symbol".to_owned());
    if !matches!(
        currency_display.as_str(),
        "code" | "symbol" | "narrowSymbol" | "name"
    ) {
        return Err(EcmaError::RangeError(format!(
            "Invalid currencyDisplay value '{currency_display}'"
        )));
    }
    let currency_sign =
        get_opt_str(vm, opts, "currencySign")?.unwrap_or_else(|| "standard".to_owned());
    if !matches!(currency_sign.as_str(), "standard" | "accounting") {
        return Err(EcmaError::RangeError(format!(
            "Invalid currencySign value '{currency_sign}'"
        )));
    }
    let unit = get_opt_str(vm, opts, "unit")?;
    if let Some(u) = &unit
        && !is_well_formed_unit_identifier(u)
    {
        return Err(EcmaError::RangeError(format!("Invalid unit '{u}'")));
    }
    if style == "unit" && unit.is_none() {
        return Err(EcmaError::TypeError(
            "Unit is required with unit style".into(),
        ));
    }
    let unit_display = get_opt_str(vm, opts, "unitDisplay")?.unwrap_or_else(|| "short".to_owned());
    if !matches!(unit_display.as_str(), "short" | "narrow" | "long") {
        return Err(EcmaError::RangeError(format!(
            "Invalid unitDisplay value '{unit_display}'"
        )));
    }
    let notation = get_opt_str(vm, opts, "notation")?.unwrap_or_else(|| "standard".to_owned());
    if !matches!(
        notation.as_str(),
        "standard" | "scientific" | "engineering" | "compact"
    ) {
        return Err(EcmaError::RangeError(format!(
            "Invalid notation value '{notation}'"
        )));
    }
    let min_int = get_opt_usize(vm, opts, "minimumIntegerDigits")?.unwrap_or(1);
    if !(1..=21).contains(&min_int) {
        return Err(EcmaError::RangeError(
            "minimumIntegerDigits is out of range".into(),
        ));
    }

    let min_frac_opt = get_opt_usize(vm, opts, "minimumFractionDigits")?;
    let max_frac_opt = get_opt_usize(vm, opts, "maximumFractionDigits")?;
    let min_sig_opt = get_opt_usize(vm, opts, "minimumSignificantDigits")?;
    let max_sig_opt = get_opt_usize(vm, opts, "maximumSignificantDigits")?;

    let rounding_increment = if super::check_options_arg(opts)? {
        let val = vm.get_prop_ic(opts, "roundingIncrement", u32::MAX, 0)?;
        if val.is_undefined() {
            1usize
        } else {
            let n = vm.to_number_checked(val)?;
            if !n.is_finite() || n.fract() != 0.0 || n < 1.0 || n > 5000.0 {
                return Err(EcmaError::RangeError(
                    "Invalid roundingIncrement value".into(),
                ));
            }
            let ri = n as usize;
            if !matches!(
                ri,
                1 | 2 | 5 | 10 | 20 | 25 | 50 | 100 | 200 | 250 | 500 | 1000 | 2000 | 2500 | 5000
            ) {
                return Err(EcmaError::RangeError(format!(
                    "Invalid roundingIncrement value '{ri}'"
                )));
            }
            ri
        }
    } else {
        1usize
    };
    let rounding_mode =
        get_opt_str(vm, opts, "roundingMode")?.unwrap_or_else(|| "halfExpand".to_owned());
    if !matches!(
        rounding_mode.as_str(),
        "ceil"
            | "floor"
            | "expand"
            | "trunc"
            | "halfCeil"
            | "halfFloor"
            | "halfExpand"
            | "halfTrunc"
            | "halfEven"
    ) {
        return Err(EcmaError::RangeError(format!(
            "Invalid roundingMode value '{rounding_mode}'"
        )));
    }
    let rounding_priority =
        get_opt_str(vm, opts, "roundingPriority")?.unwrap_or_else(|| "auto".to_owned());
    if !matches!(
        rounding_priority.as_str(),
        "auto" | "morePrecision" | "lessPrecision"
    ) {
        return Err(EcmaError::RangeError(format!(
            "Invalid roundingPriority value '{rounding_priority}'"
        )));
    }
    let trailing_zero_display =
        get_opt_str(vm, opts, "trailingZeroDisplay")?.unwrap_or_else(|| "auto".to_owned());
    if !matches!(trailing_zero_display.as_str(), "auto" | "stripIfInteger") {
        return Err(EcmaError::RangeError(format!(
            "Invalid trailingZeroDisplay value '{trailing_zero_display}'"
        )));
    }

    if let Some(mn) = min_frac_opt
        && mn > 100
    {
        return Err(EcmaError::RangeError(
            "minimumFractionDigits is out of range".into(),
        ));
    }
    if let Some(mx) = max_frac_opt
        && mx > 100
    {
        return Err(EcmaError::RangeError(
            "maximumFractionDigits is out of range".into(),
        ));
    }
    if let Some(mn_s) = min_sig_opt
        && !(1..=21).contains(&mn_s)
    {
        return Err(EcmaError::RangeError(
            "minimumSignificantDigits is out of range".into(),
        ));
    }
    if let Some(mx_s) = max_sig_opt
        && !(1..=21).contains(&mx_s)
    {
        return Err(EcmaError::RangeError(
            "maximumSignificantDigits is out of range".into(),
        ));
    }

    let has_sd = min_sig_opt.is_some() || max_sig_opt.is_some();
    let has_fd = min_frac_opt.is_some() || max_frac_opt.is_some();
    let is_sig_mode = has_sd || rounding_priority != "auto";

    if rounding_increment != 1 && (rounding_priority != "auto" || has_sd) {
        return Err(EcmaError::TypeError(
            "roundingIncrement cannot be used with significant digits or roundingPriority".into(),
        ));
    }

    let default_frac = if style == "currency" && notation == "standard" {
        currency.as_deref().map_or(2, |c| currency_info(c).2)
    } else {
        0
    };
    let default_max = if style == "currency" && notation == "standard" {
        default_frac
    } else if style == "percent" || (style == "currency" && notation == "compact") {
        0
    } else {
        3
    };
    let min_frac = match (min_frac_opt, max_frac_opt) {
        (Some(mn), _) => mn,
        (None, Some(mx)) => default_frac.min(mx),
        (None, None) => default_frac,
    };
    let max_frac = max_frac_opt.unwrap_or_else(|| {
        if rounding_increment != 1 {
            min_frac
        } else {
            default_max.max(min_frac)
        }
    });
    if min_frac > max_frac {
        return Err(EcmaError::RangeError(
            "minimumFractionDigits is out of range".into(),
        ));
    }
    if rounding_increment != 1 && min_frac != max_frac {
        return Err(EcmaError::RangeError(
                "maximumFractionDigits must equal minimumFractionDigits when roundingIncrement is not 1"
                    .into(),
            ));
    }
    let _ = has_fd;

    let (min_sig, max_sig) = if is_sig_mode {
        let mn = min_sig_opt.unwrap_or(1);
        let mx = max_sig_opt.unwrap_or(21);
        if mn > mx {
            return Err(EcmaError::RangeError(
                "minimumSignificantDigits is out of range".into(),
            ));
        }
        (Some(mn), Some(mx))
    } else {
        (None, None)
    };

    let compact_display_opt = get_opt_str(vm, opts, "compactDisplay")?;
    let compact_display = if notation == "compact" {
        let cd = compact_display_opt.unwrap_or_else(|| "short".to_owned());
        if !matches!(cd.as_str(), "short" | "long") {
            return Err(EcmaError::RangeError(format!(
                "Invalid compactDisplay value '{cd}'"
            )));
        }
        Some(cd)
    } else {
        None
    };

    let ug_fallback = if notation == "compact" {
        Some("min2")
    } else {
        Some("auto")
    };
    let use_grouping: Option<&'static str> = if check_options_arg(opts)? {
        let val = vm.get_prop_ic(opts, "useGrouping", u32::MAX, 0)?;
        if val.is_undefined() {
            ug_fallback
        } else if val.as_bool() == Some(true) {
            Some("always")
        } else if !vm.is_truthy(val) {
            None
        } else {
            let prim = if val.as_handle().is_some_and(|h| {
                matches!(
                    h.kind(),
                    HeapKind::Object | HeapKind::Array | HeapKind::Function | HeapKind::NativeFn
                )
            }) {
                vm.to_primitive_hint(val, "string")?
            } else {
                val
            };
            if prim
                .as_handle()
                .is_some_and(|h| h.kind() == HeapKind::Symbol)
            {
                return Err(EcmaError::TypeError(
                    "Cannot convert a Symbol value to a string".into(),
                ));
            }
            let s = vm.format_value(prim);
            match s.as_str() {
                "min2" => Some("min2"),
                "auto" => Some("auto"),
                "always" => Some("always"),
                "true" | "false" => ug_fallback,
                _ => {
                    return Err(EcmaError::RangeError(format!(
                        "Invalid useGrouping value '{s}'"
                    )));
                }
            }
        }
    } else {
        ug_fallback
    };

    let sign_display = get_opt_str(vm, opts, "signDisplay")?.unwrap_or_else(|| "auto".to_owned());
    if !matches!(
        sign_display.as_str(),
        "auto" | "never" | "always" | "exceptZero" | "negative"
    ) {
        return Err(EcmaError::RangeError(format!(
            "Invalid signDisplay value '{sign_display}'"
        )));
    }

    Ok(NumberFormatData {
        locale: loc.to_tag(),
        lang: loc.language,
        region: loc.region,
        numbering_system,
        style,
        currency,
        currency_display,
        currency_sign,
        unit,
        unit_display,
        min_int,
        min_frac,
        max_frac,
        min_sig,
        max_sig,
        rounding_increment,
        rounding_priority,
        trailing_zero_display,
        use_grouping,
        notation,
        compact_display,
        sign_display,
        rounding_mode,
        bound_format: None,
    })
}

pub(crate) fn format_bigint_locale(
    vm: &mut Vm,
    n: i128,
    locales: JsValue,
    options: JsValue,
) -> EcmaResult<JsValue> {
    let data = build_number_format_data(vm, locales, options)?;
    let parts = format_number_parts_dec(&data, DecimalInput::from_i128(n));
    let mut out = String::new();
    for (_, v) in parts {
        out.push_str(&v);
    }
    vm.heap.alloc_string(out)
}

pub(crate) fn format_number_locale(
    vm: &mut Vm,
    n: f64,
    locales: JsValue,
    options: JsValue,
) -> EcmaResult<JsValue> {
    let data = build_number_format_data(vm, locales, options)?;
    let parts = format_number_parts_dec(&data, DecimalInput::from_f64(n));
    let mut out = String::new();
    for (_, v) in parts {
        out.push_str(&v);
    }
    vm.heap.alloc_string(out)
}

fn install_number_format(vm: &mut Vm, intl: Handle, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    create_intl_ctor(vm, intl, "NumberFormat", proto, move |vm, this, args| {
        let locales = args.first().copied().unwrap_or_else(JsValue::undefined);
        let opts = args.get(1).copied().unwrap_or_else(JsValue::undefined);
        let data = build_number_format_data(vm, locales, opts)?;
        let should_chain = vm.active_new_target.is_none() && super::inherits_from(vm, this, proto);
        let is_already_initialized = this
            .as_handle()
            .is_some_and(|h| vm.heap.host_data::<NumberFormatData>(h).is_some());
        let obj = if should_chain || is_already_initialized {
            vm.heap.alloc_object(Some(proto))?
        } else {
            ctor_instance(vm, this, proto)?
        };
        vm.heap.set_host_data(obj, Box::new(data))?;
        if should_chain
            && let Some(th) = this.as_handle()
            && let Some(sym_key) = super::fallback_symbol_key(vm)
        {
            let desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, false));
            let _ = vm.heap.define_property(
                th,
                &sym_key,
                JsValue::from_handle(obj),
                desc,
                &mut vm.shapes,
            )?;
            return Ok(this);
        }
        Ok(JsValue::from_handle(obj))
    })?;

    let format_getter = vm.alloc_builtin(nf_format_getter)?;
    set_fn_meta(vm, format_getter, "get format", 0)?;
    let getter_attrs = PropertyAttributes::new(false, false, true);
    vm.define_accessor(proto, "format", Some(format_getter), None, getter_attrs)?;

    attach_methods_meta(
        vm,
        proto,
        &[
            ("formatToParts", nf_format_to_parts, 1),
            ("formatRange", nf_format_range, 2),
            ("formatRangeToParts", nf_format_range_to_parts, 2),
            ("resolvedOptions", nf_resolved_options, 0),
        ],
    )?;
    Ok(())
}

fn nf_format_getter(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = unwrap_nf(vm, this)?;
    let cached = vm
        .heap
        .host_data::<NumberFormatData>(h)
        .ok_or_else(|| EcmaError::TypeError("Expected Intl.NumberFormat receiver".into()))?
        .bound_format;
    if let Some(f) = cached {
        return Ok(f);
    }
    let target = vm.alloc_builtin(nf_format)?;
    let id = vm.alloc_native_id(NativeCallable::Bound {
        target,
        this_arg: this,
        bound_args: Vec::new(),
    });
    let bh = vm.heap.alloc(HeapObject::NativeFn(id))?;
    let bound = JsValue::from_handle(bh);
    set_fn_meta(vm, bound, "", 1)?;
    if let Some(data) = vm.heap.host_data_mut::<NumberFormatData>(h) {
        data.bound_format = Some(bound);
    }
    Ok(bound)
}

fn to_intl_numeric_f64(vm: &mut Vm, val: JsValue) -> EcmaResult<f64> {
    let str_info = vm.heap.as_str(val).map(|s| {
        let trimmed = s.trim_matches(|c: char| c.is_whitespace() || c == '\u{feff}');
        let non_dec = if let Some(rest) = trimmed
            .strip_prefix("0b")
            .or_else(|| trimmed.strip_prefix("0B"))
        {
            Some(
                u128::from_str_radix(rest, 2)
                    .map(|n| n as f64)
                    .unwrap_or(f64::NAN),
            )
        } else if let Some(rest) = trimmed
            .strip_prefix("0o")
            .or_else(|| trimmed.strip_prefix("0O"))
        {
            Some(
                u128::from_str_radix(rest, 8)
                    .map(|n| n as f64)
                    .unwrap_or(f64::NAN),
            )
        } else {
            trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
                .map(|rest| {
                    u128::from_str_radix(rest, 16)
                        .map(|n| n as f64)
                        .unwrap_or(f64::NAN)
                })
        };
        let owned = (non_dec.is_none() && trimmed.len() != s.len()).then(|| trimmed.to_owned());
        (non_dec, owned)
    });
    let val = match str_info {
        Some((Some(n), _)) => return Ok(n),
        Some((None, Some(t))) => vm.heap.alloc_string(t)?,
        _ => val,
    };
    let num = vm.to_numeric_checked(val)?;
    if let Some(bi) = vm.heap.as_bigint(num) {
        return Ok(bi as f64);
    }
    Ok(vm.to_number(num))
}

fn nf_format_range(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = unwrap_nf(vm, this)?;
    let start_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let end_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if start_arg.is_undefined() || end_arg.is_undefined() {
        return Err(EcmaError::TypeError(
            "formatRange requires start and end arguments".into(),
        ));
    }
    let start = to_intl_decimal_input(vm, start_arg)?;
    let end = to_intl_decimal_input(vm, end_arg)?;
    if start.is_nan || end.is_nan {
        return Err(EcmaError::RangeError(
            "Invalid number in formatRange".into(),
        ));
    }
    let cfg = nf_data(vm, JsValue::from_handle(h))?;
    let is_en = cfg.lang == "en";
    let is_pt_pt = cfg.lang == "pt" && cfg.region.as_deref() == Some("PT");
    let is_currency = cfg.style == "currency";
    let sign_always = cfg.sign_display == "always";
    let p1 = format_number_parts_dec(cfg, start);
    let p2 = format_number_parts_dec(cfg, end);
    let mut s1 = String::new();
    for (_, v) in &p1 {
        s1.push_str(v);
    }
    let mut s2 = String::new();
    for (_, v) in &p2 {
        s2.push_str(v);
    }
    if s1 == s2 {
        return vm.heap.alloc_string(format!("~{s1}"));
    }
    if is_pt_pt && is_currency && p1.len() >= 2 && p2.len() >= 2 {
        let p1_sfx = &p1[p1.len() - 2..];
        let p2_sfx = &p2[p2.len() - 2..];
        if p1_sfx == p2_sfx && p1_sfx[0].0 == "literal" && p1_sfx[1].0 == "currency" {
            let mut s1_trimmed = String::new();
            for (_, v) in &p1[..p1.len() - 2] {
                s1_trimmed.push_str(v);
            }
            let skip_p2 = if sign_always
                && p1
                    .first()
                    .is_some_and(|(k, v)| *k == "plusSign" && v == "+")
                && p2
                    .first()
                    .is_some_and(|(k, v)| *k == "plusSign" && v == "+")
            {
                1
            } else {
                0
            };
            let mut s2_trimmed = String::new();
            for (_, v) in p2.iter().skip(skip_p2) {
                s2_trimmed.push_str(v);
            }
            return vm.heap.alloc_string(format!("{s1_trimmed} - {s2_trimmed}"));
        }
    }
    if is_en
        && is_currency
        && sign_always
        && let Some((_k1, v1)) = p1.first()
        && let Some((_k2, v2)) = p2.first()
        && v1 == v2
        && p1.get(1).map(|(k, v)| (*k, v.as_str())) == p2.get(1).map(|(k, v)| (*k, v.as_str()))
        && p1.get(1).is_some_and(|(k, _)| *k == "currency")
    {
        let mut s2_trimmed = String::new();
        for (_, v) in p2.iter().skip(2) {
            s2_trimmed.push_str(v);
        }
        return vm.heap.alloc_string(format!("{s1}\u{2013}{s2_trimmed}"));
    }
    let sep = if is_pt_pt {
        " - "
    } else if is_en && !is_currency {
        "\u{2013}"
    } else {
        " \u{2013} "
    };
    vm.heap.alloc_string(format!("{s1}{sep}{s2}"))
}

fn nf_format_range_to_parts(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = unwrap_nf(vm, this)?;
    let start_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let end_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if start_arg.is_undefined() || end_arg.is_undefined() {
        return Err(EcmaError::TypeError(
            "formatRangeToParts requires start and end arguments".into(),
        ));
    }
    let start = to_intl_numeric_f64(vm, start_arg)?;
    let end = to_intl_numeric_f64(vm, end_arg)?;
    if start.is_nan() || end.is_nan() {
        return Err(EcmaError::RangeError(
            "Invalid number in formatRangeToParts".into(),
        ));
    }
    let cfg = nf_data(vm, JsValue::from_handle(h))?;
    let p1 = format_number_parts(cfg, start);
    let p2 = format_number_parts(cfg, end);
    let mut arr = Vec::new();
    if p1 == p2 {
        let approx = make_part(vm, "approximatelySign", "~")?;
        if let Some(ah) = approx.as_handle() {
            let src = vm.heap.alloc_string("shared")?;
            let _ = vm.heap.set_property(ah, "source", src, &mut vm.shapes)?;
        }
        arr.push(approx);
        for (k, v) in p1 {
            let part = make_part(vm, k, &v)?;
            if let Some(ph) = part.as_handle() {
                let src = vm.heap.alloc_string("shared")?;
                let _ = vm.heap.set_property(ph, "source", src, &mut vm.shapes)?;
            }
            arr.push(part);
        }
    } else {
        for (k, v) in p1 {
            let part = make_part(vm, k, &v)?;
            if let Some(ph) = part.as_handle() {
                let src = vm.heap.alloc_string("startRange")?;
                let _ = vm.heap.set_property(ph, "source", src, &mut vm.shapes)?;
            }
            arr.push(part);
        }
        let sep = make_part(vm, "literal", " \u{2013} ")?;
        if let Some(sh) = sep.as_handle() {
            let src = vm.heap.alloc_string("shared")?;
            let _ = vm.heap.set_property(sh, "source", src, &mut vm.shapes)?;
        }
        arr.push(sep);
        for (k, v) in p2 {
            let part = make_part(vm, k, &v)?;
            if let Some(ph) = part.as_handle() {
                let src = vm.heap.alloc_string("endRange")?;
                let _ = vm.heap.set_property(ph, "source", src, &mut vm.shapes)?;
            }
            arr.push(part);
        }
    }
    let h = vm.heap.alloc_array(arr)?;
    Ok(JsValue::from_handle(h))
}

fn unwrap_nf(vm: &mut Vm, this: JsValue) -> EcmaResult<Handle> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.NumberFormat receiver".into(),
        ));
    };
    if vm.heap.host_data::<NumberFormatData>(h).is_some() {
        return Ok(h);
    }
    if let Some(sym_val) = super::fallback_symbol(vm)
        && let Some(sym_h) = sym_val.as_handle()
    {
        let inner = if h.kind() == HeapKind::Proxy {
            crate::builtins::proxy_get_with_handle(vm, h, sym_h, this)?
        } else {
            let key = vm.to_property_key(sym_val).into_owned();
            vm.get_property(this, &key)?
        };
        if let Some(ih) = inner.as_handle()
            && vm.heap.host_data::<NumberFormatData>(ih).is_some()
        {
            return Ok(ih);
        }
    }
    Err(EcmaError::TypeError(
        "Expected Intl.NumberFormat receiver".into(),
    ))
}

fn nf_data(vm: &Vm, this: JsValue) -> EcmaResult<&NumberFormatData> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.NumberFormat receiver".into(),
        ));
    };
    vm.heap
        .host_data::<NumberFormatData>(h)
        .ok_or_else(|| EcmaError::TypeError("Expected Intl.NumberFormat receiver".into()))
}

fn to_intl_decimal_input(vm: &mut Vm, arg: JsValue) -> EcmaResult<DecimalInput> {
    if let Some(s) = vm.heap.as_str(arg)
        && let Some(dec) = DecimalInput::from_js_str(&s)
    {
        return Ok(dec);
    }
    if let Some(n) = vm.heap.as_bigint(arg) {
        return Ok(DecimalInput::from_i128(n));
    }
    let num = vm.to_numeric_checked(arg)?;
    if let Some(n) = vm.heap.as_bigint(num) {
        return Ok(DecimalInput::from_i128(n));
    }
    Ok(DecimalInput::from_f64(vm.to_number(num)))
}

fn nf_format(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = unwrap_nf(vm, this)?;
    let arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let dec = to_intl_decimal_input(vm, arg)?;
    let parts = format_number_parts_dec(nf_data(vm, JsValue::from_handle(h))?, dec);
    let mut out = String::new();
    for (_, v) in parts {
        out.push_str(&v);
    }
    vm.heap.alloc_string(out)
}

fn nf_format_to_parts(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = unwrap_nf(vm, this)?;
    let arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let dec = to_intl_decimal_input(vm, arg)?;
    let parts = format_number_parts_dec(nf_data(vm, JsValue::from_handle(h))?, dec);
    let mut arr = Vec::with_capacity(parts.len());
    for (k, v) in parts {
        arr.push(make_part(vm, k, &v)?);
    }
    let h = vm.heap.alloc_array(arr)?;
    Ok(JsValue::from_handle(h))
}

fn nf_resolved_options(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = unwrap_nf(vm, this)?;
    let d = nf_data(vm, JsValue::from_handle(h))?;
    let (
        locale,
        numbering_system,
        style,
        currency,
        currency_display,
        currency_sign,
        unit,
        unit_display,
        min_int,
        min_frac,
        max_frac,
        min_sig,
        max_sig,
        rounding_increment,
        rounding_priority,
        trailing_zero_display,
        use_grouping,
        notation,
        compact_display,
        sign_display,
        rounding_mode,
    ) = (
        d.locale.clone(),
        d.numbering_system.clone(),
        d.style.clone(),
        d.currency.clone(),
        d.currency_display.clone(),
        d.currency_sign.clone(),
        d.unit.clone(),
        d.unit_display.clone(),
        d.min_int,
        d.min_frac,
        d.max_frac,
        d.min_sig,
        d.max_sig,
        d.rounding_increment,
        d.rounding_priority.clone(),
        d.trailing_zero_display.clone(),
        d.use_grouping,
        d.notation.clone(),
        d.compact_display.clone(),
        d.sign_display.clone(),
        d.rounding_mode.clone(),
    );
    let obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    for (k, v) in [
        ("locale", locale),
        ("numberingSystem", numbering_system),
        ("style", style),
    ] {
        let s = vm.heap.alloc_string(v)?;
        let _ = vm.heap.set_property(obj, k, s, &mut vm.shapes)?;
    }
    if let Some(c) = currency {
        let s = vm.heap.alloc_string(c)?;
        let _ = vm.heap.set_property(obj, "currency", s, &mut vm.shapes)?;
        let cd = vm.heap.alloc_string(currency_display)?;
        let _ = vm
            .heap
            .set_property(obj, "currencyDisplay", cd, &mut vm.shapes)?;
        let cs = vm.heap.alloc_string(currency_sign)?;
        let _ = vm
            .heap
            .set_property(obj, "currencySign", cs, &mut vm.shapes)?;
    }
    if let Some(u) = unit {
        let s = vm.heap.alloc_string(u)?;
        let _ = vm.heap.set_property(obj, "unit", s, &mut vm.shapes)?;
        let ud = vm.heap.alloc_string(unit_display)?;
        let _ = vm
            .heap
            .set_property(obj, "unitDisplay", ud, &mut vm.shapes)?;
    }
    let _ = vm.heap.set_property(
        obj,
        "minimumIntegerDigits",
        JsValue::from_int(min_int as i32),
        &mut vm.shapes,
    )?;
    let _ = vm.heap.set_property(
        obj,
        "minimumFractionDigits",
        JsValue::from_int(min_frac as i32),
        &mut vm.shapes,
    )?;
    let _ = vm.heap.set_property(
        obj,
        "maximumFractionDigits",
        JsValue::from_int(max_frac as i32),
        &mut vm.shapes,
    )?;
    if let Some(mn_s) = min_sig {
        let _ = vm.heap.set_property(
            obj,
            "minimumSignificantDigits",
            JsValue::from_int(mn_s as i32),
            &mut vm.shapes,
        )?;
    }
    if let Some(mx_s) = max_sig {
        let _ = vm.heap.set_property(
            obj,
            "maximumSignificantDigits",
            JsValue::from_int(mx_s as i32),
            &mut vm.shapes,
        )?;
    }
    let ug_val = match use_grouping {
        Some(s) => vm.heap.alloc_string(s)?,
        None => JsValue::from_bool(false),
    };
    let _ = vm
        .heap
        .set_property(obj, "useGrouping", ug_val, &mut vm.shapes)?;
    let n_s = vm.heap.alloc_string(notation)?;
    let _ = vm.heap.set_property(obj, "notation", n_s, &mut vm.shapes)?;
    if let Some(cd) = compact_display {
        let cd_s = vm.heap.alloc_string(cd)?;
        let _ = vm
            .heap
            .set_property(obj, "compactDisplay", cd_s, &mut vm.shapes)?;
    }
    let sd_s = vm.heap.alloc_string(sign_display)?;
    let _ = vm
        .heap
        .set_property(obj, "signDisplay", sd_s, &mut vm.shapes)?;
    let _ = vm.heap.set_property(
        obj,
        "roundingIncrement",
        JsValue::from_int(rounding_increment as i32),
        &mut vm.shapes,
    )?;
    let rm_s = vm.heap.alloc_string(rounding_mode)?;
    let _ = vm
        .heap
        .set_property(obj, "roundingMode", rm_s, &mut vm.shapes)?;
    let rp_s = vm.heap.alloc_string(rounding_priority)?;
    let _ = vm
        .heap
        .set_property(obj, "roundingPriority", rp_s, &mut vm.shapes)?;
    let tzd_s = vm.heap.alloc_string(trailing_zero_display)?;
    let _ = vm
        .heap
        .set_property(obj, "trailingZeroDisplay", tzd_s, &mut vm.shapes)?;
    Ok(JsValue::from_handle(obj))
}

// ---------------------------------------------------------------------------
// Intl.DateTimeFormat
// ---------------------------------------------------------------------------

struct DateTimeFormatData {
    locale: String,
    calendar: String,
    numbering_system: String,
    time_zone: String,
    tz_offset_min: i64,
    time_zone_name: Option<String>,
    date_style: Option<String>,
    time_style: Option<String>,
    era: Option<String>,
    year: Option<String>,
    month: Option<String>,
    day: Option<String>,
    weekday: Option<String>,
    day_period: Option<String>,
    hour: Option<String>,
    minute: Option<String>,
    second: Option<String>,
    fractional_second_digits: Option<usize>,
    hour_cycle: Option<String>,
    hour12: bool,
    has_explicit_fields: bool,
    bound_format: Option<JsValue>,
}

fn canonicalize_calendar(cal: &str) -> &str {
    match cal {
        "islamic" => "islamic-tbla",
        "islamicc" => "islamic-civil",
        "ethiopic-amete-alem" => "ethioaa",
        _ => cal,
    }
}

fn canonicalize_tz_offset(tz: &str, offset_min: i64) -> String {
    if tz.starts_with('+') || tz.starts_with('-') {
        let sign = if offset_min < 0 { '-' } else { '+' };
        let abs = offset_min.unsigned_abs();
        return format!("{sign}{:02}:{:02}", abs / 60, abs % 60);
    }
    let lower = tz.to_ascii_lowercase();
    match lower.as_str() {
        "utc" => "UTC".to_owned(),
        "etc/utc" => "Etc/UTC".to_owned(),
        "etc/uct" => "Etc/UCT".to_owned(),
        "uct" => "UCT".to_owned(),
        "gmt" => "GMT".to_owned(),
        "gmt0" => "GMT0".to_owned(),
        "gmt+0" => "GMT+0".to_owned(),
        "gmt-0" => "GMT-0".to_owned(),
        "cet" => "CET".to_owned(),
        "cst6cdt" => "CST6CDT".to_owned(),
        "eet" => "EET".to_owned(),
        "est" => "EST".to_owned(),
        "est5edt" => "EST5EDT".to_owned(),
        "hst" => "HST".to_owned(),
        "met" => "MET".to_owned(),
        "mst" => "MST".to_owned(),
        "mst7mdt" => "MST7MDT".to_owned(),
        "pst8pdt" => "PST8PDT".to_owned(),
        "wet" => "WET".to_owned(),
        "gb" => "GB".to_owned(),
        "gb-eire" => "GB-Eire".to_owned(),
        "nz" => "NZ".to_owned(),
        "nz-chat" => "NZ-CHAT".to_owned(),
        "prc" => "PRC".to_owned(),
        "roc" => "ROC".to_owned(),
        "rok" => "ROK".to_owned(),
        "w-su" => "W-SU".to_owned(),
        "africa/dar_es_salaam" => "Africa/Dar_es_Salaam".to_owned(),
        "america/argentina/comodrivadavia" => "America/Argentina/ComodRivadavia".to_owned(),
        "america/knox_in" => "America/Knox_IN".to_owned(),
        "america/port-au-prince" => "America/Port-au-Prince".to_owned(),
        "america/port_of_spain" => "America/Port_of_Spain".to_owned(),
        "antarctica/dumontdurville" => "Antarctica/DumontDUrville".to_owned(),
        "antarctica/mcmurdo" => "Antarctica/McMurdo".to_owned(),
        "australia/act" => "Australia/ACT".to_owned(),
        "australia/lhi" => "Australia/LHI".to_owned(),
        "australia/nsw" => "Australia/NSW".to_owned(),
        "brazil/denoronha" => "Brazil/DeNoronha".to_owned(),
        "chile/easterisland" => "Chile/EasterIsland".to_owned(),
        "europe/isle_of_man" => "Europe/Isle_of_Man".to_owned(),
        "mexico/bajanorte" => "Mexico/BajaNorte".to_owned(),
        "mexico/bajasur" => "Mexico/BajaSur".to_owned(),
        _ => {
            if let Some(rest) = lower.strip_prefix("etc/gmt") {
                format!("Etc/GMT{rest}")
            } else if let Some(rest) = lower.strip_prefix("us/") {
                let mut out = String::with_capacity(tz.len());
                out.push_str("US/");
                push_title_segment(&mut out, rest);
                out
            } else {
                let mut out = String::with_capacity(tz.len());
                for (i, seg) in lower.split('/').enumerate() {
                    if i > 0 {
                        out.push('/');
                    }
                    push_title_segment(&mut out, seg);
                }
                out
            }
        }
    }
}

fn push_title_segment(out: &mut String, seg: &str) {
    for (i, part) in seg.split('_').enumerate() {
        if i > 0 {
            out.push('_');
        }
        for (j, word) in part.split('-').enumerate() {
            if j > 0 {
                out.push('-');
            }
            let mut chars = word.chars();
            if let Some(first) = chars.next() {
                out.push(first.to_ascii_uppercase());
                out.extend(chars);
            }
        }
    }
}

fn format_time_zone_name(tz: &str, offset_min: i64, style: &str) -> String {
    let sign = if offset_min < 0 { '-' } else { '+' };
    let abs = offset_min.unsigned_abs();
    let hh = abs / 60;
    let mm = abs % 60;
    match style {
        "longOffset" => {
            if offset_min == 0 {
                "GMT".to_owned()
            } else {
                format!("GMT{sign}{hh:02}:{mm:02}")
            }
        }
        "shortOffset" => {
            if offset_min == 0 {
                "GMT".to_owned()
            } else if mm == 0 {
                format!("GMT{sign}{hh}")
            } else {
                format!("GMT{sign}{hh}:{mm:02}")
            }
        }
        "long" | "longGeneric" => {
            if tz == "UTC" || tz == "Etc/UTC" || offset_min == 0 {
                "Coordinated Universal Time".to_owned()
            } else {
                format!("GMT{sign}{hh:02}:{mm:02}")
            }
        }
        _ => {
            if tz == "UTC" || tz == "Etc/UTC" || offset_min == 0 {
                "UTC".to_owned()
            } else if mm == 0 {
                format!("GMT{sign}{hh}")
            } else {
                format!("GMT{sign}{hh}:{mm:02}")
            }
        }
    }
}

fn english_day_period(h: u8, style: &str) -> &'static str {
    match h {
        6..=11 => "in the morning",
        12 => {
            if style == "narrow" {
                "n"
            } else {
                "noon"
            }
        }
        13..=17 => "in the afternoon",
        18..=20 => "in the evening",
        _ => "at night",
    }
}

impl HostData for DateTimeFormatData {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
    fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        if let Some(f) = self.bound_format {
            visitor(f);
        }
    }
}

fn parse_tz_offset_minutes(tz: &str) -> EcmaResult<i64> {
    if tz.is_empty() || !tz.is_ascii() || tz.bytes().any(|b| b.is_ascii_whitespace()) {
        return Err(EcmaError::RangeError(format!(
            "Invalid timeZone value '{tz}'"
        )));
    }
    let lower = tz.to_ascii_lowercase();
    match lower.as_str() {
        "utc" | "etc/utc" | "gmt" | "gmt0" | "gmt+0" | "gmt-0" | "greenwich" | "iceland"
        | "uct" | "universal" | "wet" | "zulu" | "eire" | "gb" | "gb-eire" | "portugal"
        | "europe/london" => Ok(0),
        "cet" | "met" | "poland" | "europe/berlin" | "europe/paris" => Ok(60),
        "eet" | "egypt" | "libya" => Ok(2 * 60),
        "turkey" => Ok(3 * 60),
        "iran" => Ok(3 * 60 + 30),
        "asia/kuala_lumpur" | "asia/singapore" | "asia/shanghai" | "singapore" | "hongkong"
        | "prc" | "roc" => Ok(8 * 60),
        "asia/tokyo" | "japan" | "rok" => Ok(9 * 60),
        "kwajalein" | "nz" => Ok(12 * 60),
        "nz-chat" => Ok(12 * 60 + 45),
        "israel" => Ok(2 * 60),
        "w-su" => Ok(3 * 60),
        "america/new_york" | "est" | "est5edt" | "cuba" | "jamaica" => Ok(-5 * 60),
        "cst6cdt" => Ok(-6 * 60),
        "america/vancouver" | "mst" | "mst7mdt" | "navajo" => Ok(-7 * 60),
        "america/los_angeles" | "pst8pdt" => Ok(-8 * 60),
        "hst" => Ok(-10 * 60),
        _ => {
            if let Some(rest) = lower.strip_prefix("etc/gmt") {
                if rest.is_empty() || rest == "0" || rest == "+0" || rest == "-0" {
                    return Ok(0);
                }
                // POSIX Etc/GMT sign is inverted relative to ISO 8601:
                // Etc/GMT-3 is UTC+3 (+180 min), Etc/GMT+7 is UTC-7 (-420 min).
                let (sign, num_str) = if let Some(n) = rest.strip_prefix('-') {
                    (1i64, n)
                } else if let Some(n) = rest.strip_prefix('+') {
                    (-1i64, n)
                } else {
                    return Err(EcmaError::RangeError(format!(
                        "Invalid timeZone value '{tz}'"
                    )));
                };
                if num_str.is_empty()
                    || !num_str.bytes().all(|b| b.is_ascii_digit())
                    || num_str.starts_with('0')
                {
                    return Err(EcmaError::RangeError(format!(
                        "Invalid timeZone value '{tz}'"
                    )));
                }
                let h = num_str.parse::<i64>().unwrap_or(99);
                if (sign == 1 && h > 14) || (sign == -1 && h > 12) {
                    return Err(EcmaError::RangeError(format!(
                        "Invalid timeZone value '{tz}'"
                    )));
                }
                return Ok(sign * h * 60);
            }
            if let Some(rest) = tz.strip_prefix('+').or_else(|| tz.strip_prefix('-')) {
                let sign = if tz.starts_with('-') { -1i64 } else { 1i64 };
                let (hh, mm) = if let Some((h, m)) = rest.split_once(':') {
                    if h.len() != 2
                        || m.len() != 2
                        || !h.bytes().all(|b| b.is_ascii_digit())
                        || !m.bytes().all(|b| b.is_ascii_digit())
                    {
                        return Err(EcmaError::RangeError(format!(
                            "Invalid timeZone value '{tz}'"
                        )));
                    }
                    let hh = h.parse::<i64>().unwrap_or(99);
                    let mm = m.parse::<i64>().unwrap_or(99);
                    (hh, mm)
                } else if rest.len() == 2 && rest.bytes().all(|b| b.is_ascii_digit()) {
                    (rest.parse::<i64>().unwrap_or(99), 0)
                } else if rest.len() == 4 && rest.bytes().all(|b| b.is_ascii_digit()) {
                    let hh = rest[..2].parse::<i64>().unwrap_or(99);
                    let mm = rest[2..4].parse::<i64>().unwrap_or(99);
                    (hh, mm)
                } else {
                    return Err(EcmaError::RangeError(format!(
                        "Invalid timeZone value '{tz}'"
                    )));
                };
                if hh > 23 || mm > 59 {
                    return Err(EcmaError::RangeError(format!(
                        "Invalid timeZone value '{tz}'"
                    )));
                }
                return Ok(sign * (hh * 60 + mm));
            }
            if let Some((area, loc)) = lower.split_once('/')
                && matches!(
                    area,
                    "africa"
                        | "america"
                        | "antarctica"
                        | "arctic"
                        | "asia"
                        | "atlantic"
                        | "australia"
                        | "brazil"
                        | "canada"
                        | "chile"
                        | "europe"
                        | "indian"
                        | "mexico"
                        | "pacific"
                        | "etc"
                        | "us"
                )
                && loc.split('/').all(|seg| {
                    !seg.is_empty()
                        && seg.bytes().all(|b| {
                            b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'+'
                        })
                })
            {
                return Ok(0);
            }
            Err(EcmaError::RangeError(format!(
                "Invalid timeZone value '{tz}'"
            )))
        }
    }
}

const MONTHS_LONG: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
const MONTHS_SHORT: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];
const ISLAMIC_MONTHS_LONG: [&str; 12] = [
    "Muharram",
    "Safar",
    "Rabi\u{2bb} I",
    "Rabi\u{2bb} II",
    "Jumada I",
    "Jumada II",
    "Rajab",
    "Sha\u{2bb}ban",
    "Ramadan",
    "Shawwal",
    "Dhu\u{2bb}l-Qi\u{2bb}dah",
    "Dhu\u{2bb}l-Hijjah",
];
const ISLAMIC_MONTHS_SHORT: [&str; 12] = [
    "Muh.",
    "Saf.",
    "Rab. I",
    "Rab. II",
    "Jum. I",
    "Jum. II",
    "Raj.",
    "Sha.",
    "Ram.",
    "Shaw.",
    "Dhu\u{2bb}l-Q.",
    "Dhu\u{2bb}l-H.",
];
const WEEKDAYS_LONG: [&str; 7] = [
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
];
const WEEKDAYS_SHORT: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

#[derive(Clone, Copy, PartialEq, Eq)]
enum DateTimeInputKind {
    Date,
    Instant,
    ZonedDateTime,
    PlainDateTime,
    PlainDate,
    PlainTime,
    PlainYearMonth,
    PlainMonthDay,
}

struct DateTimeInput {
    kind: DateTimeInputKind,
    ms: f64,
}

/// Converts a proleptic Gregorian calendar date `(y, m, d)` (1-based month/day)
/// to days since `1970-01-01`.
fn civil_days_from_ymd(y: i64, m: u32, d: u32) -> i64 {
    let y = y - i64::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400) as u64;
    let m = u64::from(m);
    let d = u64::from(d);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

fn plain_to_ms(y: i32, m: u8, d: u8, h: u8, min: u8, s: u8, ms: u16) -> f64 {
    let days = civil_days_from_ymd(i64::from(y), u32::from(m), u32::from(d));
    let total = days
        .saturating_mul(86_400_000)
        .saturating_add(i64::from(h) * 3_600_000)
        .saturating_add(i64::from(min) * 60_000)
        .saturating_add(i64::from(s) * 1_000)
        .saturating_add(i64::from(ms));
    total as f64
}

const LUNAR_EPOCH_NM: f64 = 2_451_550.097_66;
const LUNAR_SYNODIC_MONTH: f64 = 29.530_588_861;

fn new_moon_jde(k: i64) -> f64 {
    let kf = k as f64;
    let t = kf / 1236.85;
    let t2 = t * t;
    let t3 = t2 * t;
    let t4 = t3 * t;
    let mut jde = LUNAR_EPOCH_NM + LUNAR_SYNODIC_MONTH * kf + 0.000_154_37 * t2
        - 0.000_000_150 * t3
        + 0.000_000_000_73 * t4;
    let m = (2.5534 + 29.105_356_70 * kf - 0.000_001_4 * t2 - 0.000_000_11 * t3).to_radians();
    let mp = (201.5643 + 385.816_935_28 * kf + 0.010_758_2 * t2 + 0.000_012_38 * t3
        - 0.000_000_058 * t4)
        .to_radians();
    let f = (160.7108 + 390.670_502_84 * kf - 0.001_611_8 * t2 - 0.000_002_27 * t3
        + 0.000_000_011 * t4)
        .to_radians();
    let o = (124.7746 - 1.563_755_88 * kf + 0.002_067_2 * t2 + 0.000_002_15 * t3).to_radians();
    let e = 1.0 - 0.002_516 * t - 0.000_007_4 * t2;
    jde += -0.407_20 * mp.sin()
        + 0.172_41 * e * m.sin()
        + 0.016_08 * (2.0 * mp).sin()
        + 0.010_39 * (2.0 * f).sin()
        + 0.007_39 * e * (mp - m).sin()
        - 0.005_14 * e * (mp + m).sin()
        + 0.002_08 * e * e * (2.0 * m).sin()
        - 0.001_11 * (mp - 2.0 * f).sin()
        - 0.000_57 * (mp + 2.0 * f).sin()
        + 0.000_56 * e * (2.0 * mp + m).sin()
        - 0.000_42 * (3.0 * mp).sin()
        + 0.000_42 * e * (m + 2.0 * f).sin()
        + 0.000_38 * e * (m - 2.0 * f).sin()
        - 0.000_24 * e * (2.0 * mp - m).sin()
        - 0.000_17 * o.sin()
        - 0.000_07 * (mp + 2.0 * m).sin()
        + 0.000_04 * (2.0 * mp - 2.0 * f).sin()
        + 0.000_04 * (3.0 * m).sin()
        + 0.000_03 * (mp + m - 2.0 * f).sin()
        + 0.000_03 * (2.0 * mp + 2.0 * f).sin()
        - 0.000_03 * (mp + m + 2.0 * f).sin()
        + 0.000_03 * (mp - m + 2.0 * f).sin()
        - 0.000_02 * (mp - m - 2.0 * f).sin()
        - 0.000_02 * (3.0 * mp + m).sin()
        + 0.000_02 * (4.0 * mp).sin();
    jde
}

fn sun_longitude_deg(jde: f64) -> f64 {
    let t = (jde - 2_451_545.0) / 36_525.0;
    let t2 = t * t;
    let l0 = 280.466_46 + 36_000.769_83 * t + 0.000_303_2 * t2;
    let m = (357.529_11 + 35_999.050_29 * t - 0.000_153_7 * t2).to_radians();
    let c = (1.914_602 - 0.004_817 * t - 0.000_014 * t2) * m.sin()
        + (0.019_993 - 0.000_101 * t) * (2.0 * m).sin()
        + 0.000_289 * (3.0 * m).sin();
    let omega = (125.04 - 1934.136 * t).to_radians();
    let lam = l0 + c - 0.005_69 - 0.004_78 * omega.sin();
    lam.rem_euclid(360.0)
}

fn jd_from_gregorian(mut y: i64, mut m: i64, d: i64) -> f64 {
    if m <= 2 {
        y -= 1;
        m += 12;
    }
    let a = y.div_euclid(100);
    let b = 2 - a + a.div_euclid(4);
    (365.25 * (y + 4716) as f64).floor() + (30.6001 * (m + 1) as f64).floor() + d as f64 + b as f64
        - 1524.5
}

fn new_moon_day(k: i64, tz_hours: f64) -> i64 {
    (new_moon_jde(k) + 0.5 + tz_hours / 24.0).floor() as i64
}

fn sun_long_sector(jdn: i64, tz_hours: f64) -> i64 {
    (sun_longitude_deg(jdn as f64 - 0.5 - tz_hours / 24.0) / 30.0).floor() as i64
}

fn lunar_month_11(year: i64, tz_hours: f64) -> i64 {
    let dec31 = (jd_from_gregorian(year, 12, 31) + 0.5).floor() as i64;
    let off = jd_from_gregorian(year, 12, 31) + 0.5 - LUNAR_EPOCH_NM;
    let mut k = (off / LUNAR_SYNODIC_MONTH).floor() as i64;
    let mut nm = new_moon_day(k, tz_hours);
    while nm > dec31 {
        k -= 1;
        nm = new_moon_day(k, tz_hours);
    }
    if sun_long_sector(nm, tz_hours) >= 9 {
        nm = new_moon_day(k - 1, tz_hours);
    }
    nm
}

fn leap_month_offset(a11: i64, tz_hours: f64) -> i64 {
    let k = ((a11 as f64 - LUNAR_EPOCH_NM) / LUNAR_SYNODIC_MONTH + 0.5).floor() as i64;
    let mut i = 1i64;
    let mut arc = sun_long_sector(new_moon_day(k + i, tz_hours), tz_hours);
    loop {
        let last = arc;
        i += 1;
        arc = sun_long_sector(new_moon_day(k + i, tz_hours), tz_hours);
        if arc == last || i >= 14 {
            break;
        }
    }
    i - 1
}

/// Converts a proleptic Gregorian date `(y, m, d)` (1-based `m`) to a
/// Chinese (`tz_hours = 8.0`) or Dangi (`tz_hours = 9.0`) lunar date
/// `(related_year, month, day, is_leap_month)`.
fn gregorian_to_lunar(y: i64, m: i64, d: i64, tz_hours: f64) -> (i64, i64, i64, bool) {
    let day_num = (jd_from_gregorian(y, m, d) + 0.5).floor() as i64;
    let k = ((day_num as f64 - LUNAR_EPOCH_NM) / LUNAR_SYNODIC_MONTH).floor() as i64;
    let mut month_start = new_moon_day(k + 1, tz_hours);
    if month_start > day_num {
        month_start = new_moon_day(k, tz_hours);
    }
    if month_start > day_num {
        month_start = new_moon_day(k - 1, tz_hours);
    }
    let mut a11 = lunar_month_11(y, tz_hours);
    let mut b11 = a11;
    let mut lunar_year = if a11 >= month_start {
        a11 = lunar_month_11(y - 1, tz_hours);
        y
    } else {
        b11 = lunar_month_11(y + 1, tz_hours);
        y + 1
    };
    let lunar_day = day_num - month_start + 1;
    let diff = (month_start - a11) / 29;
    let mut lunar_leap = false;
    let mut lunar_month = diff + 11;
    if b11 - a11 > 365 {
        let leap_off = leap_month_offset(a11, tz_hours);
        if diff >= leap_off {
            lunar_month = diff + 10;
            if diff == leap_off {
                lunar_leap = true;
            }
        }
    }
    if lunar_month > 12 {
        lunar_month -= 12;
    }
    if lunar_month >= 11 && diff < 4 {
        lunar_year -= 1;
    }
    (lunar_year, lunar_month, lunar_day, lunar_leap)
}

fn sexagenary_year_name(related_year: i64) -> String {
    const STEMS: [&str; 10] = ["甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬", "癸"];
    const BRANCHES: [&str; 12] = [
        "子", "丑", "寅", "卯", "辰", "巳", "午", "未", "申", "酉", "戌", "亥",
    ];
    let idx = (related_year - 4).rem_euclid(60) as usize;
    format!("{}{}", STEMS[idx % 10], BRANCHES[idx % 12])
}

fn calendar_year_and_era(
    calendar: &str,
    y: i64,
    m0: i64,
    d: i64,
    era_style: &str,
) -> (i64, &'static str) {
    match calendar {
        "buddhist" => {
            let label = if era_style == "long" {
                "Buddhist Era"
            } else {
                "BE"
            };
            (y + 543, label)
        }
        "roc" => {
            if y >= 1912 {
                (y - 1911, "R.O.C.")
            } else {
                (1912 - y, "Before R.O.C.")
            }
        }
        "islamic" | "islamic-civil" | "islamic-tbla" | "islamic-umalqura" => {
            if (y, m0, d) >= (622, 6, 16) {
                let label = if era_style == "long" {
                    "Anno Hegirae"
                } else {
                    "AH"
                };
                let hy = ((y - 622) as f64 * 365.2425 / 354.367_07).floor() as i64 + 1;
                (hy.max(1), label)
            } else {
                let label = if era_style == "long" {
                    "Before Hijri"
                } else {
                    "BH"
                };
                let hy = ((622 - y) as f64 * 365.2425 / 354.367_07).floor() as i64 + 1;
                (hy.max(1), label)
            }
        }
        "japanese" => {
            let key = (y, m0, d);
            if key >= (2019, 4, 1) {
                (y - 2018, "Reiwa")
            } else if key >= (1989, 0, 8) {
                (y - 1988, "Heisei")
            } else if key >= (1926, 11, 25) {
                (y - 1925, "Showa")
            } else if key >= (1912, 6, 30) {
                (y - 1911, "Taisho")
            } else if key >= (1868, 8, 8) {
                (y - 1867, "Meiji")
            } else if y >= 1 {
                (
                    y,
                    if era_style == "long" {
                        "Anno Domini"
                    } else {
                        "AD"
                    },
                )
            } else {
                (
                    1 - y,
                    if era_style == "long" {
                        "Before Christ"
                    } else {
                        "BC"
                    },
                )
            }
        }
        "ethiopic" => {
            if (y, m0, d) >= (8, 8, 11) {
                let label = if era_style == "long" {
                    "Amete Mihret"
                } else {
                    "AM"
                };
                (y - 7, label)
            } else {
                let label = if era_style == "long" {
                    "Amete Alem"
                } else {
                    "AA"
                };
                (y + 5492, label)
            }
        }
        "ethioaa" => {
            let label = if era_style == "long" {
                "Amete Alem"
            } else {
                "AA"
            };
            (y + 5492, label)
        }
        "coptic" => (y - 283, "ERA0"),
        "hebrew" => (y + 3760, "AM"),
        "indian" => (y - 78, "Saka"),
        "persian" => (y - 621, "AP"),
        "chinese" | "dangi" => (y, ""),
        _ => {
            let (cal_y, is_ce) = if y >= 1 { (y, true) } else { (1 - y, false) };
            let label = match (is_ce, era_style) {
                (true, "narrow") => "A",
                (true, "long") => "Anno Domini",
                (true, _) => "AD",
                (false, "narrow") => "B",
                (false, "long") => "Before Christ",
                (false, _) => "BC",
            };
            (cal_y, label)
        }
    }
}

fn format_datetime_parts(
    cfg: &DateTimeFormatData,
    input: &DateTimeInput,
) -> EcmaResult<Vec<(&'static str, String)>> {
    let adjusted = match input.kind {
        DateTimeInputKind::ZonedDateTime => {
            return Err(EcmaError::TypeError(
                "Temporal.ZonedDateTime cannot be formatted with Intl.DateTimeFormat".into(),
            ));
        }
        DateTimeInputKind::Date | DateTimeInputKind::Instant => {
            if !input.ms.is_finite() || input.ms.abs() > 8.64e15 {
                return Err(EcmaError::RangeError("Invalid time value".into()));
            }
            let clipped = if input.ms == 0.0 {
                0.0
            } else {
                input.ms.trunc()
            };
            clipped + (cfg.tz_offset_min * 60_000) as f64
        }
        DateTimeInputKind::PlainDateTime
        | DateTimeInputKind::PlainDate
        | DateTimeInputKind::PlainTime
        | DateTimeInputKind::PlainYearMonth
        | DateTimeInputKind::PlainMonthDay => input.ms,
    };
    let Some((y, m0, d, wd, h, min, s, ms)) = decompose_utc(adjusted) else {
        return Err(EcmaError::RangeError("Invalid time value".into()));
    };
    let mut parts = Vec::new();
    let has_explicit_any = cfg.has_explicit_fields;

    let (raw_wd, raw_month, raw_day, raw_year) = match cfg.date_style.as_deref() {
        Some("full") => (Some("long"), Some("long"), Some("numeric"), Some("numeric")),
        Some("long") => (None, Some("long"), Some("numeric"), Some("numeric")),
        Some("medium") => (None, Some("short"), Some("numeric"), Some("numeric")),
        Some("short") => (None, Some("numeric"), Some("numeric"), Some("2-digit")),
        _ => (
            cfg.weekday.as_deref(),
            cfg.month.as_deref(),
            cfg.day.as_deref(),
            cfg.year.as_deref(),
        ),
    };

    let (raw_hour, raw_min, raw_sec) = match cfg.time_style.as_deref() {
        Some("full") | Some("long") | Some("medium") => {
            (Some("numeric"), Some("2-digit"), Some("2-digit"))
        }
        Some("short") => (Some("numeric"), Some("2-digit"), None),
        _ => (
            cfg.hour.as_deref(),
            cfg.minute.as_deref(),
            cfg.second.as_deref(),
        ),
    };

    let (allow_y, allow_m, allow_d, allow_wd, allow_time) = match input.kind {
        DateTimeInputKind::Date
        | DateTimeInputKind::Instant
        | DateTimeInputKind::ZonedDateTime
        | DateTimeInputKind::PlainDateTime => (true, true, true, true, true),
        DateTimeInputKind::PlainDate => (true, true, true, true, false),
        DateTimeInputKind::PlainTime => (false, false, false, false, true),
        DateTimeInputKind::PlainYearMonth => (true, true, false, false, false),
        DateTimeInputKind::PlainMonthDay => (false, true, true, false, false),
    };

    let (wd_style, m_style, d_style, y_style, eff_hour, eff_min, eff_sec) = if has_explicit_any {
        (
            if allow_wd { raw_wd } else { None },
            if allow_m { raw_month } else { None },
            if allow_d { raw_day } else { None },
            if allow_y { raw_year } else { None },
            if allow_time { raw_hour } else { None },
            if allow_time { raw_min } else { None },
            if allow_time { raw_sec } else { None },
        )
    } else {
        match input.kind {
            DateTimeInputKind::Date
            | DateTimeInputKind::ZonedDateTime
            | DateTimeInputKind::PlainDate => (
                None,
                Some("numeric"),
                Some("numeric"),
                Some("numeric"),
                None,
                None,
                None,
            ),
            DateTimeInputKind::Instant | DateTimeInputKind::PlainDateTime => (
                None,
                Some("numeric"),
                Some("numeric"),
                Some("numeric"),
                Some("numeric"),
                Some("2-digit"),
                Some("2-digit"),
            ),
            DateTimeInputKind::PlainYearMonth => (
                None,
                Some("numeric"),
                None,
                Some("numeric"),
                None,
                None,
                None,
            ),
            DateTimeInputKind::PlainMonthDay => (
                None,
                Some("numeric"),
                Some("numeric"),
                None,
                None,
                None,
                None,
            ),
            DateTimeInputKind::PlainTime => (
                None,
                None,
                None,
                None,
                Some("numeric"),
                Some("2-digit"),
                Some("2-digit"),
            ),
        }
    };

    let eff_day_period = if allow_time {
        cfg.day_period.as_deref()
    } else {
        None
    };
    let eff_fsd = if allow_time {
        cfg.fractional_second_digits
    } else {
        None
    };
    let has_date =
        wd_style.is_some() || m_style.is_some() || d_style.is_some() || y_style.is_some();
    let has_time = eff_hour.is_some()
        || eff_min.is_some()
        || eff_sec.is_some()
        || eff_day_period.is_some()
        || eff_fsd.is_some();

    if has_explicit_any && !has_date && !has_time {
        return Err(EcmaError::TypeError(
            "DateTimeFormat options do not overlap with Temporal object".into(),
        ));
    }

    if has_date {
        let is_lunisolar = matches!(cfg.calendar.as_str(), "chinese" | "dangi");
        let is_zh = cfg.locale.split('-').next() == Some("zh");
        if is_lunisolar {
            let tz_hours = if cfg.calendar == "dangi" { 9.0 } else { 8.0 };
            let (l_y, l_m, l_d, l_leap) = gregorian_to_lunar(y, m0 + 1, d, tz_hours);
            let long_month = matches!(m_style, Some("long" | "short" | "narrow"));
            let format_lunar_month = |ms_style: &str| {
                if matches!(ms_style, "long" | "short" | "narrow") {
                    if l_leap {
                        format!("bis-{l_m}")
                    } else {
                        MONTHS_LONG[(l_m - 1).rem_euclid(12) as usize].to_owned()
                    }
                } else if ms_style == "2-digit" {
                    format!("{l_m:02}")
                } else {
                    l_m.to_string()
                }
            };
            if let Some(ws) = wd_style {
                let label = match ws {
                    "long" => WEEKDAYS_LONG[wd as usize % 7],
                    "narrow" => &WEEKDAYS_SHORT[wd as usize % 7][..1],
                    _ => WEEKDAYS_SHORT[wd as usize % 7],
                };
                parts.push(("weekday", label.to_owned()));
                if m_style.is_some() || d_style.is_some() || y_style.is_some() {
                    parts.push(("literal", ", ".to_owned()));
                }
            }
            if m_style.is_none() && d_style.is_none() && y_style.is_some() {
                parts.push(("relatedYear", l_y.to_string()));
                parts.push(("yearName", sexagenary_year_name(l_y)));
                if is_zh {
                    parts.push(("literal", "\u{5e74}".to_owned()));
                }
            } else if long_month {
                if let Some(ms_style) = m_style {
                    parts.push(("month", format_lunar_month(ms_style)));
                }
                if let Some(ds) = d_style {
                    parts.push(("literal", " ".to_owned()));
                    let dv = if ds == "2-digit" {
                        format!("{l_d:02}")
                    } else {
                        l_d.to_string()
                    };
                    parts.push(("day", dv));
                }
                if y_style.is_some() {
                    let sep = if d_style.is_some() { ", " } else { " " };
                    parts.push(("literal", sep.to_owned()));
                    parts.push(("relatedYear", l_y.to_string()));
                }
            } else {
                let mut need_sep = false;
                if let Some(ms_style) = m_style {
                    parts.push(("month", format_lunar_month(ms_style)));
                    need_sep = true;
                }
                if let Some(ds) = d_style {
                    if need_sep {
                        parts.push(("literal", "/".to_owned()));
                    }
                    let dv = if ds == "2-digit" {
                        format!("{l_d:02}")
                    } else {
                        l_d.to_string()
                    };
                    parts.push(("day", dv));
                    need_sep = true;
                }
                if y_style.is_some() {
                    if need_sep {
                        parts.push(("literal", "/".to_owned()));
                    }
                    parts.push(("relatedYear", l_y.to_string()));
                }
            }
        } else {
            let (cal_y, era_label) = calendar_year_and_era(
                &cfg.calendar,
                y,
                m0,
                d,
                cfg.era.as_deref().unwrap_or("short"),
            );
            let show_era = cfg.era.is_some() && !era_label.is_empty();
            let is_cal_ymd = matches!(
                cfg.calendar.as_str(),
                "coptic"
                    | "ethioaa"
                    | "ethiopic"
                    | "indian"
                    | "islamic"
                    | "islamic-civil"
                    | "islamic-tbla"
                    | "islamic-umalqura"
                    | "persian"
                    | "hebrew"
            );
            let (disp_y, disp_m0, disp_d) = if is_cal_ymd {
                let cal_id = if cfg.calendar == "islamic" {
                    "islamic-civil"
                } else {
                    cfg.calendar.as_str()
                };
                let (cy, cm, cd) = iso_to_cal_ymd(cal_id, y as i32, (m0 + 1) as u8, d as u8);
                let ey = match cal_id {
                    "islamic-civil" | "islamic-tbla" | "islamic-umalqura" => {
                        if cy >= 1 {
                            cy
                        } else {
                            1 - cy
                        }
                    }
                    "ethiopic" => {
                        if cy >= 1 {
                            cy
                        } else {
                            cy + 5500
                        }
                    }
                    _ => cy,
                };
                (ey as i64, cm.saturating_sub(1) as i64, cd as i64)
            } else {
                (y, m0, d)
            };
            let display_y = if is_cal_ymd {
                disp_y
            } else if cfg.era.is_some()
                || matches!(cfg.calendar.as_str(), "buddhist" | "roc" | "japanese")
            {
                cal_y
            } else {
                y
            };
            let format_year = |ys: &str| {
                if ys == "2-digit" {
                    format!("{:02}", display_y.rem_euclid(100))
                } else if cfg.era.is_some()
                    || is_cal_ymd
                    || matches!(cfg.calendar.as_str(), "buddhist" | "roc" | "japanese")
                {
                    display_y.to_string()
                } else {
                    format!("{display_y:04}")
                }
            };
            if let Some(ws) = wd_style {
                const WEEKDAYS_SHORT_DE: [&str; 7] =
                    ["So.", "Mo.", "Di.", "Mi.", "Do.", "Fr.", "Sa."];
                let is_de = cfg.locale.split('-').next() == Some("de");
                let label = match ws {
                    "long" => WEEKDAYS_LONG[wd as usize % 7],
                    "narrow" => &WEEKDAYS_SHORT[wd as usize % 7][..1],
                    _ if is_de => WEEKDAYS_SHORT_DE[wd as usize % 7],
                    _ => WEEKDAYS_SHORT[wd as usize % 7],
                };
                parts.push(("weekday", label.to_owned()));
                if m_style.is_some() || d_style.is_some() || y_style.is_some() {
                    parts.push(("literal", ", ".to_owned()));
                }
            }
            let long_month = matches!(m_style, Some("long" | "short" | "narrow"));
            if long_month {
                if let Some(ms_style) = m_style {
                    let is_islamic = cfg.calendar.starts_with("islamic");
                    let mname = match (is_islamic, ms_style) {
                        (true, "long") => ISLAMIC_MONTHS_LONG[disp_m0 as usize % 12],
                        (true, "narrow") => &ISLAMIC_MONTHS_SHORT[disp_m0 as usize % 12][..1],
                        (true, _) => ISLAMIC_MONTHS_SHORT[disp_m0 as usize % 12],
                        (false, "long") => MONTHS_LONG[disp_m0 as usize % 12],
                        (false, "narrow") => &MONTHS_SHORT[disp_m0 as usize % 12][..1],
                        (false, _) => MONTHS_SHORT[disp_m0 as usize % 12],
                    };
                    parts.push(("month", mname.to_owned()));
                }
                if let Some(ds) = d_style {
                    parts.push(("literal", " ".to_owned()));
                    let dv = if ds == "2-digit" {
                        format!("{disp_d:02}")
                    } else {
                        disp_d.to_string()
                    };
                    parts.push(("day", dv));
                }
                if let Some(ys) = y_style {
                    let sep = if d_style.is_some() { ", " } else { " " };
                    parts.push(("literal", sep.to_owned()));
                    parts.push(("year", format_year(ys)));
                    if show_era {
                        parts.push(("literal", " ".to_owned()));
                        parts.push(("era", era_label.to_owned()));
                    }
                }
            } else {
                let mut need_sep = false;
                if let Some(ms_style) = m_style {
                    let mv = if ms_style == "2-digit" {
                        format!("{:02}", disp_m0 + 1)
                    } else {
                        (disp_m0 + 1).to_string()
                    };
                    parts.push(("month", mv));
                    need_sep = true;
                }
                if let Some(ds) = d_style {
                    if need_sep {
                        parts.push(("literal", "/".to_owned()));
                    }
                    let dv = if ds == "2-digit" {
                        format!("{disp_d:02}")
                    } else {
                        disp_d.to_string()
                    };
                    parts.push(("day", dv));
                    need_sep = true;
                }
                if let Some(ys) = y_style {
                    if need_sep {
                        parts.push(("literal", "/".to_owned()));
                    }
                    parts.push(("year", format_year(ys)));
                    if show_era {
                        parts.push(("literal", " ".to_owned()));
                        parts.push(("era", era_label.to_owned()));
                    }
                }
            }
        }
    }

    if has_time {
        if !parts.is_empty() {
            parts.push(("literal", ", ".to_owned()));
        }
        let is_pm = h >= 12;
        let display_h = match cfg.hour_cycle.as_deref() {
            Some("h11") => h % 12,
            Some("h12") => {
                let rem = h % 12;
                if rem == 0 { 12 } else { rem }
            }
            Some("h23") => h,
            Some("h24") => {
                if h == 0 {
                    24
                } else {
                    h
                }
            }
            _ if cfg.hour12 => {
                let rem = h % 12;
                if rem == 0 { 12 } else { rem }
            }
            _ => h,
        };
        let mut emitted_time_num = false;
        if let Some(hs) = eff_hour {
            let pad_hour =
                hs == "2-digit" || matches!(cfg.hour_cycle.as_deref(), Some("h23" | "h24"));
            let hv = if pad_hour {
                format!("{display_h:02}")
            } else {
                display_h.to_string()
            };
            parts.push(("hour", hv));
            emitted_time_num = true;
        }
        let pad_min = eff_min.is_some() && (eff_hour.is_some() || eff_sec.is_some());
        let pad_sec = eff_min.is_some() && eff_sec.is_some();
        if let Some(mins) = eff_min {
            if emitted_time_num {
                parts.push(("literal", ":".to_owned()));
            }
            let mv = if mins == "2-digit" || pad_min {
                format!("{min:02}")
            } else {
                min.to_string()
            };
            parts.push(("minute", mv));
            emitted_time_num = true;
        }
        if let Some(ss) = eff_sec {
            if emitted_time_num {
                parts.push(("literal", ":".to_owned()));
            }
            let sv = if ss == "2-digit" || pad_sec {
                format!("{s:02}")
            } else {
                s.to_string()
            };
            parts.push(("second", sv));
            emitted_time_num = true;
        }
        if let Some(fsd) = eff_fsd {
            let full = format!("{ms:03}");
            let frac = &full[..fsd.min(3)];
            if eff_sec.is_some() {
                let dec_sep = if cfg.numbering_system == "arab" {
                    "\u{066b}"
                } else {
                    "."
                };
                parts.push(("literal", dec_sep.to_owned()));
            }
            parts.push(("fractionalSecond", frac.to_owned()));
            emitted_time_num = true;
        }
        if let Some(dp_style) = eff_day_period {
            if emitted_time_num {
                parts.push(("literal", " ".to_owned()));
            }
            parts.push((
                "dayPeriod",
                english_day_period(h.rem_euclid(24) as u8, dp_style).to_owned(),
            ));
        } else if cfg.hour12 && eff_hour.is_some() {
            if emitted_time_num {
                parts.push(("literal", " ".to_owned()));
            }
            parts.push(("dayPeriod", if is_pm { "PM" } else { "AM" }.to_owned()));
        }
    }

    let eff_tzn = cfg
        .time_zone_name
        .as_deref()
        .or(match cfg.time_style.as_deref() {
            Some("full") => Some("long"),
            Some("long") => Some("short"),
            _ => None,
        });
    if matches!(
        input.kind,
        DateTimeInputKind::Date | DateTimeInputKind::Instant
    ) && let Some(tzn) = eff_tzn
    {
        if !parts.is_empty() {
            let sep = if has_time { " " } else { ", " };
            parts.push(("literal", sep.to_owned()));
        }
        parts.push((
            "timeZoneName",
            format_time_zone_name(&cfg.time_zone, cfg.tz_offset_min, tzn),
        ));
    }

    if cfg.numbering_system != "latn" {
        for (kind, value) in &mut parts {
            if matches!(
                *kind,
                "year"
                    | "relatedYear"
                    | "month"
                    | "day"
                    | "hour"
                    | "minute"
                    | "second"
                    | "fractionalSecond"
            ) {
                *value = transliterate_digits(value, &cfg.numbering_system);
            }
        }
    }

    Ok(parts)
}

fn extract_datetime_input(vm: &mut Vm, val: JsValue) -> EcmaResult<DateTimeInput> {
    if val.is_undefined() {
        return Ok(DateTimeInput {
            kind: DateTimeInputKind::Date,
            ms: now_ms(),
        });
    }
    if let Some(h) = val.as_handle() {
        if let Some(d) = vm.heap.host_data::<DateData>(h) {
            return Ok(DateTimeInput {
                kind: DateTimeInputKind::Date,
                ms: d.0,
            });
        }
        if let Some(zdt) = vm.heap.host_data::<TemporalZonedDateTimeData>(h) {
            return Ok(DateTimeInput {
                kind: DateTimeInputKind::ZonedDateTime,
                ms: zdt.epoch_ns.div_euclid(1_000_000) as f64,
            });
        }
        if let Some(inst) = vm.heap.host_data::<TemporalInstantData>(h) {
            return Ok(DateTimeInput {
                kind: DateTimeInputKind::Instant,
                ms: inst.epoch_ns.div_euclid(1_000_000) as f64,
            });
        }
        if let Some(pdt) = vm.heap.host_data::<TemporalPlainDateTimeData>(h) {
            return Ok(DateTimeInput {
                kind: DateTimeInputKind::PlainDateTime,
                ms: plain_to_ms(
                    pdt.date.year,
                    pdt.date.month,
                    pdt.date.day,
                    pdt.time.hour,
                    pdt.time.minute,
                    pdt.time.second,
                    pdt.time.millisecond,
                ),
            });
        }
        if let Some(pd) = vm.heap.host_data::<TemporalPlainDateData>(h) {
            return Ok(DateTimeInput {
                kind: DateTimeInputKind::PlainDate,
                ms: plain_to_ms(pd.year, pd.month, pd.day, 0, 0, 0, 0),
            });
        }
        if let Some(pt) = vm.heap.host_data::<TemporalPlainTimeData>(h) {
            return Ok(DateTimeInput {
                kind: DateTimeInputKind::PlainTime,
                ms: plain_to_ms(1970, 1, 1, pt.hour, pt.minute, pt.second, pt.millisecond),
            });
        }
        if let Some(pym) = vm.heap.host_data::<TemporalPlainYearMonthData>(h) {
            return Ok(DateTimeInput {
                kind: DateTimeInputKind::PlainYearMonth,
                ms: plain_to_ms(pym.year, pym.month, pym.ref_day, 0, 0, 0, 0),
            });
        }
        if let Some(pmd) = vm.heap.host_data::<TemporalPlainMonthDayData>(h) {
            return Ok(DateTimeInput {
                kind: DateTimeInputKind::PlainMonthDay,
                ms: plain_to_ms(pmd.ref_year, pmd.month, pmd.day, 0, 0, 0, 0),
            });
        }
    }
    Ok(DateTimeInput {
        kind: DateTimeInputKind::Date,
        ms: vm.to_number_checked(val)?,
    })
}

pub(crate) fn format_date_locale(
    vm: &mut Vm,
    ms: f64,
    locales: JsValue,
    options: JsValue,
) -> EcmaResult<JsValue> {
    let data = build_date_time_format_data(vm, locales, options)?;
    let input = DateTimeInput {
        kind: DateTimeInputKind::Date,
        ms,
    };
    let parts = format_datetime_parts(&data, &input)?;
    let mut out = String::new();
    for (_, v) in parts {
        out.push_str(&v);
    }
    vm.heap.alloc_string(out)
}

fn build_date_time_format_data(
    vm: &mut Vm,
    locales: JsValue,
    opts: JsValue,
) -> EcmaResult<DateTimeFormatData> {
    let mut loc = resolve_locale(vm, locales)?;
    if let Some(lm) = get_opt_str(vm, opts, "localeMatcher")?
        && !matches!(lm.as_str(), "lookup" | "best fit")
    {
        return Err(EcmaError::RangeError(format!(
            "Invalid localeMatcher value '{lm}'"
        )));
    }
    let opt_cal = get_opt_str(vm, opts, "calendar")?;
    if let Some(c) = &opt_cal
        && !super::locale::is_valid_unicode_type(c)
    {
        return Err(EcmaError::RangeError(format!(
            "Invalid calendar value '{c}'"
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
    let opt_hour12 = get_opt_bool(vm, opts, "hour12")?;
    let opt_hc = get_opt_str(vm, opts, "hourCycle")?;
    if let Some(hc) = &opt_hc
        && !matches!(hc.as_str(), "h11" | "h12" | "h23" | "h24")
    {
        return Err(EcmaError::RangeError(format!(
            "Invalid hourCycle value '{hc}'"
        )));
    }
    let raw_time_zone = get_opt_str(vm, opts, "timeZone")?.unwrap_or_else(|| "UTC".to_owned());
    let tz_offset_min = parse_tz_offset_minutes(&raw_time_zone)?;
    let time_zone = canonicalize_tz_offset(&raw_time_zone, tz_offset_min);
    let weekday = get_opt_str(vm, opts, "weekday")?;
    if let Some(w) = &weekday
        && !matches!(w.as_str(), "narrow" | "short" | "long")
    {
        return Err(EcmaError::RangeError(format!(
            "Invalid weekday value '{w}'"
        )));
    }
    let era = get_opt_str(vm, opts, "era")?;
    if let Some(e) = &era
        && !matches!(e.as_str(), "narrow" | "short" | "long")
    {
        return Err(EcmaError::RangeError(format!("Invalid era value '{e}'")));
    }
    let year = get_opt_str(vm, opts, "year")?;
    if let Some(y) = &year
        && !matches!(y.as_str(), "numeric" | "2-digit")
    {
        return Err(EcmaError::RangeError(format!("Invalid year value '{y}'")));
    }
    let month = get_opt_str(vm, opts, "month")?;
    if let Some(m) = &month
        && !matches!(
            m.as_str(),
            "numeric" | "2-digit" | "narrow" | "short" | "long"
        )
    {
        return Err(EcmaError::RangeError(format!("Invalid month value '{m}'")));
    }
    let day = get_opt_str(vm, opts, "day")?;
    if let Some(d) = &day
        && !matches!(d.as_str(), "numeric" | "2-digit")
    {
        return Err(EcmaError::RangeError(format!("Invalid day value '{d}'")));
    }
    let day_period = get_opt_str(vm, opts, "dayPeriod")?;
    if let Some(dp) = &day_period
        && !matches!(dp.as_str(), "narrow" | "short" | "long")
    {
        return Err(EcmaError::RangeError(format!(
            "Invalid dayPeriod value '{dp}'"
        )));
    }
    let hour = get_opt_str(vm, opts, "hour")?;
    if let Some(h) = &hour
        && !matches!(h.as_str(), "numeric" | "2-digit")
    {
        return Err(EcmaError::RangeError(format!("Invalid hour value '{h}'")));
    }
    let minute = get_opt_str(vm, opts, "minute")?;
    if let Some(m) = &minute
        && !matches!(m.as_str(), "numeric" | "2-digit")
    {
        return Err(EcmaError::RangeError(format!("Invalid minute value '{m}'")));
    }
    let second = get_opt_str(vm, opts, "second")?;
    if let Some(s) = &second
        && !matches!(s.as_str(), "numeric" | "2-digit")
    {
        return Err(EcmaError::RangeError(format!("Invalid second value '{s}'")));
    }
    let fractional_second_digits = if check_options_arg(opts)? {
        let val = vm.get_prop_ic(opts, "fractionalSecondDigits", u32::MAX, 0)?;
        if val.is_undefined() {
            None
        } else {
            let n = vm.to_number_checked(val)?;
            if !n.is_finite() || !(1.0..=3.0).contains(&n) {
                return Err(EcmaError::RangeError(
                    "fractionalSecondDigits must be between 1 and 3".into(),
                ));
            }
            Some(n.floor() as usize)
        }
    } else {
        None
    };
    let time_zone_name = get_opt_str(vm, opts, "timeZoneName")?;
    if let Some(tzn) = &time_zone_name
        && !matches!(
            tzn.as_str(),
            "long" | "short" | "shortOffset" | "longOffset" | "shortGeneric" | "longGeneric"
        )
    {
        return Err(EcmaError::RangeError(format!(
            "Invalid timeZoneName value '{tzn}'"
        )));
    }
    if let Some(fm) = get_opt_str(vm, opts, "formatMatcher")?
        && !matches!(fm.as_str(), "basic" | "best fit")
    {
        return Err(EcmaError::RangeError(format!(
            "Invalid formatMatcher value '{fm}'"
        )));
    }
    let date_style = get_opt_str(vm, opts, "dateStyle")?;
    if let Some(ds) = &date_style
        && !matches!(ds.as_str(), "full" | "long" | "medium" | "short")
    {
        return Err(EcmaError::RangeError(format!(
            "Invalid dateStyle value '{ds}'"
        )));
    }
    let time_style = get_opt_str(vm, opts, "timeStyle")?;
    if let Some(ts) = &time_style
        && !matches!(ts.as_str(), "full" | "long" | "medium" | "short")
    {
        return Err(EcmaError::RangeError(format!(
            "Invalid timeStyle value '{ts}'"
        )));
    }
    loc.u_extra.clear();
    loc.u_attributes.clear();
    loc.collation = None;
    loc.first_day_of_week = None;
    loc.numeric = None;
    loc.case_first = None;
    let is_supported_cal = |c: &str| {
        matches!(
            c,
            "buddhist"
                | "chinese"
                | "coptic"
                | "dangi"
                | "ethioaa"
                | "ethiopic"
                | "gregory"
                | "hebrew"
                | "indian"
                | "islamic"
                | "islamic-civil"
                | "islamic-tbla"
                | "islamic-umalqura"
                | "iso8601"
                | "japanese"
                | "persian"
                | "roc"
        )
    };
    let loc_cal_valid = loc
        .calendar
        .as_deref()
        .filter(|c| !c.is_empty())
        .map(canonicalize_calendar)
        .filter(|c| is_supported_cal(c))
        .map(str::to_owned);
    let opt_cal_valid = opt_cal
        .as_deref()
        .map(|c| {
            let low = c.to_ascii_lowercase();
            canonicalize_calendar(&low).to_owned()
        })
        .filter(|c| is_supported_cal(c));
    let calendar = match (opt_cal_valid, loc_cal_valid) {
        (Some(oc), Some(lc)) if oc == lc => oc,
        (Some(oc), _) => {
            loc.calendar = None;
            oc
        }
        (None, Some(lc)) => lc,
        (None, None) => {
            loc.calendar = None;
            "gregory".to_owned()
        }
    };
    let loc_nu_valid = loc
        .numbering_system
        .as_deref()
        .filter(|nu| super::is_supported_numbering_system(nu))
        .map(str::to_owned);
    let opt_nu_valid = opt_nu
        .as_deref()
        .map(str::to_ascii_lowercase)
        .filter(|nu| super::is_supported_numbering_system(nu));
    let numbering_system = match (opt_nu_valid, loc_nu_valid) {
        (Some(on), Some(ln)) if on == ln => on,
        (Some(on), _) => {
            loc.numbering_system = None;
            on
        }
        (None, Some(ln)) => ln,
        (None, None) => {
            loc.numbering_system = None;
            if loc.language == "ar" && loc.region.as_deref() == Some("EG") {
                "arab".to_owned()
            } else {
                "latn".to_owned()
            }
        }
    };
    let has_hour_component = time_style.is_some() || hour.is_some();
    let default_h24 = matches!(
        loc.language.as_str(),
        "de" | "fr"
            | "es"
            | "it"
            | "nl"
            | "pt"
            | "ru"
            | "pl"
            | "sv"
            | "da"
            | "fi"
            | "nb"
            | "nn"
            | "no"
            | "cs"
            | "hu"
            | "ro"
            | "tr"
            | "uk"
            | "el"
            | "bg"
            | "hr"
            | "sk"
            | "sl"
            | "et"
            | "lv"
            | "lt"
            | "ca"
            | "id"
            | "vi"
            | "th"
            | "he"
    );
    let default_h12 = if loc.language == "ja" { "h11" } else { "h12" };
    let default_hc = if default_h24 { "h23" } else { default_h12 };
    let (hour_cycle, hour12) = if has_hour_component {
        let loc_hc_valid = loc
            .hour_cycle
            .as_deref()
            .filter(|v| matches!(*v, "h11" | "h12" | "h23" | "h24"))
            .map(str::to_owned);
        let hc = match opt_hour12 {
            Some(true) => {
                loc.hour_cycle = None;
                default_h12.to_owned()
            }
            Some(false) => {
                loc.hour_cycle = None;
                "h23".to_owned()
            }
            None => match (opt_hc, loc_hc_valid) {
                (Some(ohc), Some(lhc)) if ohc == lhc => ohc,
                (Some(ohc), _) => {
                    loc.hour_cycle = None;
                    ohc
                }
                (None, Some(lhc)) => lhc,
                (None, None) => {
                    loc.hour_cycle = None;
                    default_hc.to_owned()
                }
            },
        };
        let h12 = matches!(hc.as_str(), "h11" | "h12");
        (Some(hc), h12)
    } else if date_style.is_some() {
        loc.hour_cycle = None;
        (None, false)
    } else {
        let loc_hc_valid = loc
            .hour_cycle
            .as_deref()
            .filter(|v| matches!(*v, "h11" | "h12" | "h23" | "h24"))
            .map(str::to_owned);
        let clear_hc = loc_hc_valid.is_none()
            || opt_hour12.is_some()
            || (opt_hc.is_some() && opt_hc.as_deref() != loc_hc_valid.as_deref());
        if clear_hc {
            loc.hour_cycle = None;
        }
        match opt_hour12 {
            Some(true) => (Some(default_h12.to_owned()), true),
            Some(false) => (Some("h23".to_owned()), false),
            None => {
                if let Some(ohc) = opt_hc {
                    let h12 = matches!(ohc.as_str(), "h11" | "h12");
                    (Some(ohc), h12)
                } else if let Some(lhc) = loc_hc_valid {
                    let h12 = matches!(lhc.as_str(), "h11" | "h12");
                    (Some(lhc), h12)
                } else {
                    (None, !default_h24)
                }
            }
        }
    };
    let has_date_time_components = weekday.is_some()
        || year.is_some()
        || month.is_some()
        || day.is_some()
        || day_period.is_some()
        || hour.is_some()
        || minute.is_some()
        || second.is_some()
        || fractional_second_digits.is_some();
    let has_explicit_components =
        has_date_time_components || era.is_some() || time_zone_name.is_some();
    if (date_style.is_some() || time_style.is_some()) && has_explicit_components {
        return Err(EcmaError::TypeError(
            "dateStyle and timeStyle cannot be used with explicit format components".into(),
        ));
    }
    let no_explicit_fields =
        date_style.is_none() && time_style.is_none() && !has_date_time_components;
    let (year, month, day) = if no_explicit_fields {
        (
            Some("numeric".to_owned()),
            Some("numeric".to_owned()),
            Some("numeric".to_owned()),
        )
    } else {
        (year, month, day)
    };
    Ok(DateTimeFormatData {
        locale: loc.to_tag(),
        calendar,
        numbering_system,
        time_zone,
        tz_offset_min,
        time_zone_name,
        date_style,
        time_style,
        era,
        year,
        month,
        day,
        weekday,
        day_period,
        hour,
        minute,
        second,
        fractional_second_digits,
        hour_cycle,
        hour12,
        has_explicit_fields: !no_explicit_fields,
        bound_format: None,
    })
}

fn install_date_time_format(vm: &mut Vm, intl: Handle, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    create_intl_ctor(vm, intl, "DateTimeFormat", proto, move |vm, this, args| {
        let locales = args.first().copied().unwrap_or_else(JsValue::undefined);
        let opts = args.get(1).copied().unwrap_or_else(JsValue::undefined);
        let data = build_date_time_format_data(vm, locales, opts)?;
        let should_chain = vm.active_new_target.is_none() && super::inherits_from(vm, this, proto);
        let is_already_initialized = this
            .as_handle()
            .is_some_and(|h| vm.heap.host_data::<DateTimeFormatData>(h).is_some());
        let obj = if should_chain || is_already_initialized {
            vm.heap.alloc_object(Some(proto))?
        } else {
            ctor_instance(vm, this, proto)?
        };
        vm.heap.set_host_data(obj, Box::new(data))?;
        if should_chain
            && let Some(th) = this.as_handle()
            && let Some(sym_key) = super::fallback_symbol_key(vm)
        {
            let desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, false));
            let _ = vm.heap.define_property(
                th,
                &sym_key,
                JsValue::from_handle(obj),
                desc,
                &mut vm.shapes,
            )?;
            return Ok(this);
        }
        Ok(JsValue::from_handle(obj))
    })?;

    let format_getter = vm.alloc_builtin(dtf_format_getter)?;
    set_fn_meta(vm, format_getter, "get format", 0)?;
    let getter_attrs = PropertyAttributes::new(false, false, true);
    vm.define_accessor(proto, "format", Some(format_getter), None, getter_attrs)?;

    attach_methods_meta(
        vm,
        proto,
        &[
            ("formatToParts", dtf_format_to_parts, 1),
            ("formatRange", dtf_format_range, 2),
            ("formatRangeToParts", dtf_format_range_to_parts, 2),
            ("resolvedOptions", dtf_resolved_options, 0),
        ],
    )?;
    Ok(())
}

fn dtf_format_getter(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = unwrap_dtf(vm, this)?;
    let cached = vm
        .heap
        .host_data::<DateTimeFormatData>(h)
        .ok_or_else(|| EcmaError::TypeError("Expected Intl.DateTimeFormat receiver".into()))?
        .bound_format;
    if let Some(f) = cached {
        return Ok(f);
    }
    let target = vm.alloc_builtin(dtf_format)?;
    let id = vm.alloc_native_id(NativeCallable::Bound {
        target,
        this_arg: this,
        bound_args: Vec::new(),
    });
    let bh = vm.heap.alloc(HeapObject::NativeFn(id))?;
    let bound = JsValue::from_handle(bh);
    set_fn_meta(vm, bound, "", 1)?;
    if let Some(data) = vm.heap.host_data_mut::<DateTimeFormatData>(h) {
        data.bound_format = Some(bound);
    }
    Ok(bound)
}

fn extract_temporal_calendar(vm: &Vm, val: JsValue) -> Option<String> {
    let h = val.as_handle()?;
    if let Some(pdt) = vm.heap.host_data::<TemporalPlainDateTimeData>(h) {
        return Some(pdt.date.calendar.clone());
    }
    if let Some(pd) = vm.heap.host_data::<TemporalPlainDateData>(h) {
        return Some(pd.calendar.clone());
    }
    if let Some(pym) = vm.heap.host_data::<TemporalPlainYearMonthData>(h) {
        return Some(pym.calendar.clone());
    }
    if let Some(pmd) = vm.heap.host_data::<TemporalPlainMonthDayData>(h) {
        return Some(pmd.calendar.clone());
    }
    None
}

fn format_datetime_range_parts(
    cfg: &DateTimeFormatData,
    in1: &DateTimeInput,
    in2: &DateTimeInput,
) -> EcmaResult<Vec<(&'static str, String, &'static str)>> {
    let p1 = format_datetime_parts(cfg, in1)?;
    let p2 = format_datetime_parts(cfg, in2)?;
    let mut out = Vec::new();
    if p1 == p2 {
        for (k, v) in p1 {
            out.push((k, v, "shared"));
        }
        return Ok(out);
    }
    // Collapse shared month/year for named-month date patterns: `[month, " ", day, ", ", year]`.
    if p1.len() == 5
        && p2.len() == 5
        && p1[0].0 == "month"
        && p2[0].0 == "month"
        && p1[1] == ("literal", " ".to_owned())
        && p2[1] == ("literal", " ".to_owned())
        && p1[2].0 == "day"
        && p2[2].0 == "day"
        && p1[3] == ("literal", ", ".to_owned())
        && p2[3] == ("literal", ", ".to_owned())
        && p1[4].0 == "year"
        && p2[4].0 == "year"
        && p1[4].1 == p2[4].1
    {
        if p1[0].1 == p2[0].1 {
            out.push((p1[0].0, p1[0].1.clone(), "shared"));
            out.push((p1[1].0, p1[1].1.clone(), "shared"));
            out.push((p1[2].0, p1[2].1.clone(), "startRange"));
            out.push(("literal", " \u{2013} ".to_owned(), "shared"));
            out.push((p2[2].0, p2[2].1.clone(), "endRange"));
            out.push((p1[3].0, p1[3].1.clone(), "shared"));
            out.push((p1[4].0, p1[4].1.clone(), "shared"));
        } else {
            out.push((p1[0].0, p1[0].1.clone(), "startRange"));
            out.push((p1[1].0, p1[1].1.clone(), "startRange"));
            out.push((p1[2].0, p1[2].1.clone(), "startRange"));
            out.push(("literal", " \u{2013} ".to_owned(), "shared"));
            out.push((p2[0].0, p2[0].1.clone(), "endRange"));
            out.push((p2[1].0, p2[1].1.clone(), "endRange"));
            out.push((p2[2].0, p2[2].1.clone(), "endRange"));
            out.push((p1[3].0, p1[3].1.clone(), "shared"));
            out.push((p1[4].0, p1[4].1.clone(), "shared"));
        }
        return Ok(out);
    }
    // Collapse shared date prefix before `", "` in combined date+time ranges.
    if let (Some(i1), Some(i2)) = (
        p1.iter().position(|(k, v)| *k == "literal" && v == ", "),
        p2.iter().position(|(k, v)| *k == "literal" && v == ", "),
    ) && i1 == i2
        && p1[..=i1] == p2[..=i2]
        && p1[i1 + 1..]
            .iter()
            .any(|(k, _)| matches!(*k, "hour" | "minute" | "second"))
    {
        for (k, v) in &p1[..=i1] {
            out.push((*k, v.clone(), "shared"));
        }
        for (k, v) in &p1[i1 + 1..] {
            out.push((*k, v.clone(), "startRange"));
        }
        out.push(("literal", " \u{2013} ".to_owned(), "shared"));
        for (k, v) in &p2[i2 + 1..] {
            out.push((*k, v.clone(), "endRange"));
        }
        return Ok(out);
    }
    for (k, v) in p1 {
        out.push((k, v, "startRange"));
    }
    out.push(("literal", " \u{2013} ".to_owned(), "shared"));
    for (k, v) in p2 {
        out.push((k, v, "endRange"));
    }
    Ok(out)
}

fn dtf_format_range(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = unwrap_dtf(vm, this)?;
    let start_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let end_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if start_arg.is_undefined() || end_arg.is_undefined() {
        return Err(EcmaError::TypeError(
            "formatRange requires start and end arguments".into(),
        ));
    }
    let in1 = extract_datetime_input(vm, start_arg)?;
    let in2 = extract_datetime_input(vm, end_arg)?;
    if in1.kind != in2.kind {
        return Err(EcmaError::TypeError(
            "formatRange arguments must have the same type".into(),
        ));
    }
    if let (Some(c1), Some(c2)) = (
        extract_temporal_calendar(vm, start_arg),
        extract_temporal_calendar(vm, end_arg),
    ) && c1 != c2
    {
        return Err(EcmaError::RangeError(
            "formatRange arguments must have the same calendar".into(),
        ));
    }
    let cfg = dtf_data(vm, JsValue::from_handle(h))?;
    let parts = format_datetime_range_parts(cfg, &in1, &in2)?;
    let mut s = String::new();
    for (_, v, _) in parts {
        s.push_str(&v);
    }
    vm.heap.alloc_string(s)
}

fn dtf_format_range_to_parts(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = unwrap_dtf(vm, this)?;
    let start_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let end_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if start_arg.is_undefined() || end_arg.is_undefined() {
        return Err(EcmaError::TypeError(
            "formatRangeToParts requires start and end arguments".into(),
        ));
    }
    let in1 = extract_datetime_input(vm, start_arg)?;
    let in2 = extract_datetime_input(vm, end_arg)?;
    if in1.kind != in2.kind {
        return Err(EcmaError::TypeError(
            "formatRangeToParts arguments must have the same type".into(),
        ));
    }
    if let (Some(c1), Some(c2)) = (
        extract_temporal_calendar(vm, start_arg),
        extract_temporal_calendar(vm, end_arg),
    ) && c1 != c2
    {
        return Err(EcmaError::RangeError(
            "formatRangeToParts arguments must have the same calendar".into(),
        ));
    }
    let cfg = dtf_data(vm, JsValue::from_handle(h))?;
    let parts = format_datetime_range_parts(cfg, &in1, &in2)?;
    let mut arr = Vec::with_capacity(parts.len());
    for (k, v, source) in parts {
        let part = make_part(vm, k, &v)?;
        if let Some(ph) = part.as_handle() {
            let src = vm.heap.alloc_string(source)?;
            let _ = vm.heap.set_property(ph, "source", src, &mut vm.shapes)?;
        }
        arr.push(part);
    }
    let h = vm.heap.alloc_array(arr)?;
    Ok(JsValue::from_handle(h))
}

fn unwrap_dtf(vm: &mut Vm, this: JsValue) -> EcmaResult<Handle> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.DateTimeFormat receiver".into(),
        ));
    };
    if vm.heap.host_data::<DateTimeFormatData>(h).is_some() {
        return Ok(h);
    }
    if let Some(sym_val) = super::fallback_symbol(vm)
        && let Some(sym_h) = sym_val.as_handle()
    {
        let inner = if h.kind() == HeapKind::Proxy {
            crate::builtins::proxy_get_with_handle(vm, h, sym_h, this)?
        } else {
            let key = vm.to_property_key(sym_val).into_owned();
            vm.get_property(this, &key)?
        };
        if let Some(ih) = inner.as_handle()
            && vm.heap.host_data::<DateTimeFormatData>(ih).is_some()
        {
            return Ok(ih);
        }
    }
    Err(EcmaError::TypeError(
        "Expected Intl.DateTimeFormat receiver".into(),
    ))
}

fn dtf_data(vm: &Vm, this: JsValue) -> EcmaResult<&DateTimeFormatData> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.DateTimeFormat receiver".into(),
        ));
    };
    vm.heap
        .host_data::<DateTimeFormatData>(h)
        .ok_or_else(|| EcmaError::TypeError("Expected Intl.DateTimeFormat receiver".into()))
}

fn dtf_format(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = unwrap_dtf(vm, this)?;
    let input =
        extract_datetime_input(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?;
    let parts = format_datetime_parts(dtf_data(vm, JsValue::from_handle(h))?, &input)?;
    let mut out = String::new();
    for (_, v) in parts {
        out.push_str(&v);
    }
    vm.heap.alloc_string(out)
}

fn dtf_format_to_parts(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = unwrap_dtf(vm, this)?;
    let input =
        extract_datetime_input(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?;
    let parts = format_datetime_parts(dtf_data(vm, JsValue::from_handle(h))?, &input)?;
    let mut arr = Vec::with_capacity(parts.len());
    for (k, v) in parts {
        arr.push(make_part(vm, k, &v)?);
    }
    let h = vm.heap.alloc_array(arr)?;
    Ok(JsValue::from_handle(h))
}

fn dtf_resolved_options(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = unwrap_dtf(vm, this)?;
    let d = dtf_data(vm, JsValue::from_handle(h))?;
    let (
        locale,
        calendar,
        numbering_system,
        time_zone,
        time_zone_name,
        hour_cycle,
        hour12,
        date_style,
        time_style,
        weekday,
        era,
        year,
        month,
        day,
        day_period,
        hour,
        minute,
        second,
        fractional_second_digits,
    ) = (
        d.locale.clone(),
        d.calendar.clone(),
        d.numbering_system.clone(),
        d.time_zone.clone(),
        d.time_zone_name.clone(),
        d.hour_cycle.clone(),
        d.hour12,
        d.date_style.clone(),
        d.time_style.clone(),
        d.weekday.clone(),
        d.era.clone(),
        d.year.clone(),
        d.month.clone(),
        d.day.clone(),
        d.day_period.clone(),
        d.hour.clone(),
        d.minute.clone(),
        d.second.clone(),
        d.fractional_second_digits,
    );
    let obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    let loc_s = vm.heap.alloc_string(locale)?;
    let cal_s = vm.heap.alloc_string(calendar)?;
    let nu_s = vm.heap.alloc_string(numbering_system)?;
    let tz_s = vm.heap.alloc_string(time_zone)?;
    let _ = vm.heap.set_property(obj, "locale", loc_s, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(obj, "calendar", cal_s, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(obj, "numberingSystem", nu_s, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(obj, "timeZone", tz_s, &mut vm.shapes)?;
    if (hour.is_some() || time_style.is_some())
        && let Some(hc) = hour_cycle
    {
        let s = vm.heap.alloc_string(hc)?;
        let _ = vm.heap.set_property(obj, "hourCycle", s, &mut vm.shapes)?;
        let _ = vm
            .heap
            .set_property(obj, "hour12", JsValue::from_bool(hour12), &mut vm.shapes)?;
    }
    if let Some(ds) = date_style {
        let s = vm.heap.alloc_string(ds)?;
        let _ = vm.heap.set_property(obj, "dateStyle", s, &mut vm.shapes)?;
    }
    if let Some(ts) = time_style {
        let s = vm.heap.alloc_string(ts)?;
        let _ = vm.heap.set_property(obj, "timeStyle", s, &mut vm.shapes)?;
    }
    if let Some(wd) = weekday {
        let s = vm.heap.alloc_string(wd)?;
        let _ = vm.heap.set_property(obj, "weekday", s, &mut vm.shapes)?;
    }
    if let Some(e) = era {
        let s = vm.heap.alloc_string(e)?;
        let _ = vm.heap.set_property(obj, "era", s, &mut vm.shapes)?;
    }
    if let Some(y) = year {
        let s = vm.heap.alloc_string(y)?;
        let _ = vm.heap.set_property(obj, "year", s, &mut vm.shapes)?;
    }
    if let Some(mo) = month {
        let s = vm.heap.alloc_string(mo)?;
        let _ = vm.heap.set_property(obj, "month", s, &mut vm.shapes)?;
    }
    if let Some(dy) = day {
        let s = vm.heap.alloc_string(dy)?;
        let _ = vm.heap.set_property(obj, "day", s, &mut vm.shapes)?;
    }
    if let Some(dp) = day_period {
        let s = vm.heap.alloc_string(dp)?;
        let _ = vm.heap.set_property(obj, "dayPeriod", s, &mut vm.shapes)?;
    }
    if let Some(h) = hour {
        let s = vm.heap.alloc_string(h)?;
        let _ = vm.heap.set_property(obj, "hour", s, &mut vm.shapes)?;
    }
    if let Some(m) = minute {
        let s = vm.heap.alloc_string(m)?;
        let _ = vm.heap.set_property(obj, "minute", s, &mut vm.shapes)?;
    }
    if let Some(sec) = second {
        let s = vm.heap.alloc_string(sec)?;
        let _ = vm.heap.set_property(obj, "second", s, &mut vm.shapes)?;
    }
    if let Some(fsd) = fractional_second_digits {
        let _ = vm.heap.set_property(
            obj,
            "fractionalSecondDigits",
            JsValue::from_int(fsd as i32),
            &mut vm.shapes,
        )?;
    }
    if let Some(tzn) = time_zone_name {
        let s = vm.heap.alloc_string(tzn)?;
        let _ = vm
            .heap
            .set_property(obj, "timeZoneName", s, &mut vm.shapes)?;
    }
    Ok(JsValue::from_handle(obj))
}

// ---------------------------------------------------------------------------
// Intl.Collator
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Sensitivity {
    Base,
    Accent,
    Case,
    Variant,
}

impl Sensitivity {
    fn from_str(s: &str) -> Self {
        match s {
            "base" => Self::Base,
            "accent" => Self::Accent,
            "case" => Self::Case,
            _ => Self::Variant,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct CollatorKey {
    sensitivity: Sensitivity,
    case_first_upper: bool,
    numeric: bool,
    ignore_punctuation: bool,
    de_phonebook: bool,
}

const DEFAULT_COLLATOR_KEY: CollatorKey = CollatorKey {
    sensitivity: Sensitivity::Variant,
    case_first_upper: false,
    numeric: false,
    ignore_punctuation: false,
    de_phonebook: false,
};

const MAX_COLLATOR_CACHE: usize = 64;

thread_local! {
    static COLLATOR_LOCALE_CACHE: RefCell<HashMap<String, CollatorKey>> =
        RefCell::new(HashMap::new());
}

struct CollatorData {
    locale: String,
    usage: String,
    sensitivity: String,
    numeric: bool,
    ignore_punctuation: bool,
    collation: String,
    case_first: String,
    bound_compare: Option<JsValue>,
}

impl CollatorData {
    fn key(&self) -> CollatorKey {
        let is_de = self.locale == "de" || self.locale.starts_with("de-");
        let de_phonebook = self.collation == "phonebk" || (is_de && self.usage == "search");
        CollatorKey {
            sensitivity: Sensitivity::from_str(&self.sensitivity),
            case_first_upper: self.case_first == "upper",
            numeric: self.numeric,
            ignore_punctuation: self.ignore_punctuation,
            de_phonebook,
        }
    }
}

impl HostData for CollatorData {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
    fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        if let Some(f) = self.bound_compare {
            visitor(f);
        }
    }
}

fn strip_accent(c: char) -> char {
    match c {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => 'a',
        'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' => 'A',
        'è' | 'é' | 'ê' | 'ë' => 'e',
        'È' | 'É' | 'Ê' | 'Ë' => 'E',
        'ì' | 'í' | 'î' | 'ï' => 'i',
        'Ì' | 'Í' | 'Î' | 'Ï' => 'I',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' => 'o',
        'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' => 'O',
        'ù' | 'ú' | 'û' | 'ü' => 'u',
        'Ù' | 'Ú' | 'Û' | 'Ü' => 'U',
        'ñ' => 'n',
        'Ñ' => 'N',
        'ç' => 'c',
        'Ç' => 'C',
        other => other,
    }
}

fn is_punct_or_ws(c: char) -> bool {
    c.is_ascii_punctuation() || c.is_whitespace()
}

fn is_combining_mark(c: char) -> bool {
    matches!(
        c,
        '\u{0300}'..='\u{036F}'
            | '\u{1AB0}'..='\u{1AFF}'
            | '\u{1DC0}'..='\u{1DFF}'
            | '\u{20D0}'..='\u{20FF}'
            | '\u{FE20}'..='\u{FE2F}'
    )
}

fn collation_primary(nfd: &str, ignore_punct: bool, de_phonebook: bool) -> String {
    let mut out = String::with_capacity(nfd.len());
    let mut chars = nfd.chars().peekable();
    while let Some(c) = chars.next() {
        if ignore_punct && is_punct_or_ws(c) {
            continue;
        }
        if de_phonebook {
            if c == 'ß' {
                out.push_str("ss");
                continue;
            }
            if matches!(c, 'a' | 'A' | 'o' | 'O' | 'u' | 'U') && chars.peek() == Some(&'\u{0308}') {
                let _ = chars.next();
                for lc in c.to_lowercase() {
                    out.push(lc);
                }
                out.push('e');
                continue;
            }
        }
        if is_combining_mark(c) {
            continue;
        }
        for lc in strip_accent(c).to_lowercase() {
            out.push(lc);
        }
    }
    out
}

fn collation_secondary(nfd: &str, ignore_punct: bool) -> String {
    let mut out = String::with_capacity(nfd.len());
    for c in nfd.chars() {
        if ignore_punct && is_punct_or_ws(c) {
            continue;
        }
        for lc in c.to_lowercase() {
            out.push(lc);
        }
    }
    out
}

fn collation_case_cmp(a: &str, b: &str, case_first: &str, ignore_punct: bool) -> Ordering {
    let ia = a
        .chars()
        .filter(|&c| !is_combining_mark(c) && !(ignore_punct && is_punct_or_ws(c)));
    let ib = b
        .chars()
        .filter(|&c| !is_combining_mark(c) && !(ignore_punct && is_punct_or_ws(c)));
    for (ca, cb) in ia.zip(ib) {
        if ca != cb {
            let a_upper = ca.is_uppercase();
            let b_upper = cb.is_uppercase();
            if a_upper != b_upper && ca.to_lowercase().eq(cb.to_lowercase()) {
                return if case_first == "upper" {
                    if a_upper {
                        Ordering::Less
                    } else {
                        Ordering::Greater
                    }
                } else if a_upper {
                    Ordering::Greater
                } else {
                    Ordering::Less
                };
            }
            return ca.cmp(&cb);
        }
    }
    Ordering::Equal
}

fn compare_numeric(a: &str, b: &str) -> Ordering {
    let mut ia = a.chars().peekable();
    let mut ib = b.chars().peekable();
    loop {
        match (ia.peek().copied(), ib.peek().copied()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(ca), Some(cb)) if ca.is_ascii_digit() && cb.is_ascii_digit() => {
                let mut na = String::new();
                while let Some(c) = ia.peek().copied() {
                    if c.is_ascii_digit() {
                        na.push(c);
                        ia.next();
                    } else {
                        break;
                    }
                }
                let mut nb = String::new();
                while let Some(c) = ib.peek().copied() {
                    if c.is_ascii_digit() {
                        nb.push(c);
                        ib.next();
                    } else {
                        break;
                    }
                }
                let va = na.trim_start_matches('0');
                let vb = nb.trim_start_matches('0');
                let cmp = va.len().cmp(&vb.len()).then_with(|| va.cmp(vb));
                if cmp != Ordering::Equal {
                    return cmp;
                }
            }
            (Some(ca), Some(cb)) => {
                ia.next();
                ib.next();
                if ca != cb {
                    return ca.cmp(&cb);
                }
            }
        }
    }
}

#[inline]
fn is_ascii_punct_or_ws(b: u8) -> bool {
    b.is_ascii_punctuation() || b.is_ascii_whitespace()
}

#[inline]
fn skip_ascii_ignored(bytes: &[u8], mut i: usize, ignore_punct: bool) -> usize {
    if ignore_punct {
        while i < bytes.len() && is_ascii_punct_or_ws(bytes[i]) {
            i += 1;
        }
    }
    i
}

#[inline]
fn compare_ascii_plain(a: &[u8], b: &[u8], key: &CollatorKey) -> Ordering {
    let min_len = a.len().min(b.len());
    let mut case_diff = Ordering::Equal;
    let check_case = matches!(key.sensitivity, Sensitivity::Case | Sensitivity::Variant);
    for i in 0..min_len {
        let ba = a[i];
        let bb = b[i];
        if ba == bb {
            continue;
        }
        let la = ba.to_ascii_lowercase();
        let lb = bb.to_ascii_lowercase();
        if la != lb {
            return la.cmp(&lb);
        }
        if check_case && case_diff == Ordering::Equal {
            let a_upper = ba.is_ascii_uppercase();
            case_diff = if key.case_first_upper {
                if a_upper {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }
            } else if a_upper {
                Ordering::Greater
            } else {
                Ordering::Less
            };
        }
    }
    match a.len().cmp(&b.len()) {
        Ordering::Equal => case_diff,
        other => other,
    }
}

fn compare_ascii_ignore_punct(a: &[u8], b: &[u8], key: &CollatorKey) -> Ordering {
    let mut ia = skip_ascii_ignored(a, 0, true);
    let mut ib = skip_ascii_ignored(b, 0, true);
    let mut case_diff = Ordering::Equal;
    let check_case = matches!(key.sensitivity, Sensitivity::Case | Sensitivity::Variant);
    while ia < a.len() && ib < b.len() {
        let ba = a[ia];
        let bb = b[ib];
        if ba != bb {
            let la = ba.to_ascii_lowercase();
            let lb = bb.to_ascii_lowercase();
            if la != lb {
                return la.cmp(&lb);
            }
            if check_case && case_diff == Ordering::Equal {
                let a_upper = ba.is_ascii_uppercase();
                case_diff = if key.case_first_upper {
                    if a_upper {
                        Ordering::Less
                    } else {
                        Ordering::Greater
                    }
                } else if a_upper {
                    Ordering::Greater
                } else {
                    Ordering::Less
                };
            }
        }
        ia = skip_ascii_ignored(a, ia + 1, true);
        ib = skip_ascii_ignored(b, ib + 1, true);
    }
    match (ia < a.len(), ib < b.len()) {
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        _ => case_diff,
    }
}

fn compare_ascii_numeric_primary(a: &[u8], b: &[u8], ignore_punct: bool) -> Ordering {
    let mut ia = skip_ascii_ignored(a, 0, ignore_punct);
    let mut ib = skip_ascii_ignored(b, 0, ignore_punct);
    loop {
        if ia >= a.len() {
            return if ib >= b.len() {
                Ordering::Equal
            } else {
                Ordering::Less
            };
        }
        if ib >= b.len() {
            return Ordering::Greater;
        }
        let ba = a[ia];
        let bb = b[ib];
        if ba.is_ascii_digit() && bb.is_ascii_digit() {
            let mut sa = ia;
            while sa < a.len() && a[sa] == b'0' {
                sa = skip_ascii_ignored(a, sa + 1, ignore_punct);
            }
            let mut sb = ib;
            while sb < b.len() && b[sb] == b'0' {
                sb = skip_ascii_ignored(b, sb + 1, ignore_punct);
            }
            let mut first_diff = Ordering::Equal;
            loop {
                let da = sa < a.len() && a[sa].is_ascii_digit();
                let db = sb < b.len() && b[sb].is_ascii_digit();
                match (da, db) {
                    (true, true) => {
                        if first_diff == Ordering::Equal && a[sa] != b[sb] {
                            first_diff = a[sa].cmp(&b[sb]);
                        }
                        sa = skip_ascii_ignored(a, sa + 1, ignore_punct);
                        sb = skip_ascii_ignored(b, sb + 1, ignore_punct);
                    }
                    (true, false) => return Ordering::Greater,
                    (false, true) => return Ordering::Less,
                    (false, false) => {
                        if first_diff != Ordering::Equal {
                            return first_diff;
                        }
                        ia = sa;
                        ib = sb;
                        break;
                    }
                }
            }
        } else {
            let la = ba.to_ascii_lowercase();
            let lb = bb.to_ascii_lowercase();
            if la != lb {
                return la.cmp(&lb);
            }
            ia = skip_ascii_ignored(a, ia + 1, ignore_punct);
            ib = skip_ascii_ignored(b, ib + 1, ignore_punct);
        }
    }
}

fn compare_ascii_secondary(a: &[u8], b: &[u8], ignore_punct: bool) -> Ordering {
    let mut ia = skip_ascii_ignored(a, 0, ignore_punct);
    let mut ib = skip_ascii_ignored(b, 0, ignore_punct);
    while ia < a.len() && ib < b.len() {
        let la = a[ia].to_ascii_lowercase();
        let lb = b[ib].to_ascii_lowercase();
        if la != lb {
            return la.cmp(&lb);
        }
        ia = skip_ascii_ignored(a, ia + 1, ignore_punct);
        ib = skip_ascii_ignored(b, ib + 1, ignore_punct);
    }
    match (ia < a.len(), ib < b.len()) {
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        _ => Ordering::Equal,
    }
}

fn compare_ascii_case(a: &[u8], b: &[u8], case_first_upper: bool, ignore_punct: bool) -> Ordering {
    let mut ia = skip_ascii_ignored(a, 0, ignore_punct);
    let mut ib = skip_ascii_ignored(b, 0, ignore_punct);
    while ia < a.len() && ib < b.len() {
        let ba = a[ia];
        let bb = b[ib];
        if ba != bb {
            let a_upper = ba.is_ascii_uppercase();
            let b_upper = bb.is_ascii_uppercase();
            if a_upper != b_upper && ba.eq_ignore_ascii_case(&bb) {
                return if case_first_upper {
                    if a_upper {
                        Ordering::Less
                    } else {
                        Ordering::Greater
                    }
                } else if a_upper {
                    Ordering::Greater
                } else {
                    Ordering::Less
                };
            }
            return ba.cmp(&bb);
        }
        ia = skip_ascii_ignored(a, ia + 1, ignore_punct);
        ib = skip_ascii_ignored(b, ib + 1, ignore_punct);
    }
    Ordering::Equal
}

fn compare_ascii_with_key(key: &CollatorKey, a: &[u8], b: &[u8]) -> i32 {
    if a == b {
        return 0;
    }
    let ord = if !key.numeric && !key.ignore_punctuation {
        compare_ascii_plain(a, b, key)
    } else if !key.numeric {
        compare_ascii_ignore_punct(a, b, key)
    } else {
        let mut ord = compare_ascii_numeric_primary(a, b, key.ignore_punctuation);
        if ord == Ordering::Equal
            && matches!(key.sensitivity, Sensitivity::Accent | Sensitivity::Variant)
        {
            ord = compare_ascii_secondary(a, b, key.ignore_punctuation);
        }
        if ord == Ordering::Equal
            && matches!(key.sensitivity, Sensitivity::Case | Sensitivity::Variant)
        {
            ord = compare_ascii_case(a, b, key.case_first_upper, key.ignore_punctuation);
        }
        ord
    };
    match ord {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    }
}

fn compare_strings_with_key(key: &CollatorKey, a: &str, b: &str) -> i32 {
    if a.is_ascii() && b.is_ascii() {
        return compare_ascii_with_key(key, a.as_bytes(), b.as_bytes());
    }
    let a_nfd = unicode_normalize(a, NormForm::Nfd);
    let b_nfd = unicode_normalize(b, NormForm::Nfd);
    if a_nfd == b_nfd {
        return 0;
    }
    let pa = collation_primary(&a_nfd, key.ignore_punctuation, key.de_phonebook);
    let pb = collation_primary(&b_nfd, key.ignore_punctuation, key.de_phonebook);
    let mut ord = if key.numeric {
        compare_numeric(&pa, &pb)
    } else {
        pa.cmp(&pb)
    };
    if ord == Ordering::Equal
        && matches!(key.sensitivity, Sensitivity::Accent | Sensitivity::Variant)
    {
        let sa = collation_secondary(&a_nfd, key.ignore_punctuation);
        let sb = collation_secondary(&b_nfd, key.ignore_punctuation);
        ord = sa.cmp(&sb);
    }
    if ord == Ordering::Equal && matches!(key.sensitivity, Sensitivity::Case | Sensitivity::Variant)
    {
        let case_first = if key.case_first_upper {
            "upper"
        } else {
            "false"
        };
        ord = collation_case_cmp(&a_nfd, &b_nfd, case_first, key.ignore_punctuation);
    }
    match ord {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    }
}

fn compare_strings(cfg: &CollatorData, a: &str, b: &str) -> i32 {
    let key = cfg.key();
    compare_strings_with_key(&key, a, b)
}

#[inline]
pub(crate) fn compare_default_strings(a: &str, a_ascii: bool, b: &str, b_ascii: bool) -> i32 {
    if a_ascii && b_ascii {
        return compare_ascii_with_key(&DEFAULT_COLLATOR_KEY, a.as_bytes(), b.as_bytes());
    }
    compare_strings_with_key(&DEFAULT_COLLATOR_KEY, a, b)
}

pub(crate) fn compare_locale(
    vm: &mut Vm,
    a: &str,
    b: &str,
    locales: JsValue,
    options: JsValue,
) -> EcmaResult<JsValue> {
    if options.is_undefined() {
        if locales.is_undefined() {
            return Ok(JsValue::from_int(compare_strings_with_key(
                &DEFAULT_COLLATOR_KEY,
                a,
                b,
            )));
        }
        if let Some(loc_h) = locales.as_handle()
            && loc_h.kind() == HeapKind::String
            && let Some((loc_str, _)) = vm.heap.get_string_info(loc_h)
        {
            let cached =
                COLLATOR_LOCALE_CACHE.with(|cache| cache.borrow().get(loc_str.as_ref()).copied());
            if let Some(key) = cached {
                return Ok(JsValue::from_int(compare_strings_with_key(&key, a, b)));
            }
            let loc_owned = loc_str.into_owned();
            let data = build_collator_data(vm, locales, options)?;
            let key = data.key();
            COLLATOR_LOCALE_CACHE.with(|cache| {
                let mut map = cache.borrow_mut();
                if map.len() >= MAX_COLLATOR_CACHE {
                    map.clear();
                }
                map.insert(loc_owned, key);
            });
            return Ok(JsValue::from_int(compare_strings_with_key(&key, a, b)));
        }
    }
    let data = build_collator_data(vm, locales, options)?;
    Ok(JsValue::from_int(compare_strings(&data, a, b)))
}

fn build_collator_data(vm: &mut Vm, locales: JsValue, opts: JsValue) -> EcmaResult<CollatorData> {
    let mut loc = resolve_locale(vm, locales)?;
    if let Some(lm) = get_opt_str(vm, opts, "localeMatcher")?
        && !matches!(lm.as_str(), "lookup" | "best fit")
    {
        return Err(EcmaError::RangeError(format!(
            "Invalid localeMatcher value '{lm}'"
        )));
    }
    let usage = get_opt_str(vm, opts, "usage")?.unwrap_or_else(|| "sort".to_owned());
    if !matches!(usage.as_str(), "sort" | "search") {
        return Err(EcmaError::RangeError(format!(
            "Invalid usage value '{usage}'"
        )));
    }
    loc.u_attributes.clear();
    loc.u_extra.clear();
    loc.calendar = None;
    loc.first_day_of_week = None;
    loc.hour_cycle = None;
    loc.numbering_system = None;
    let col_opt = get_opt_str(vm, opts, "collation")?;
    let is_supported_col = |s: &str| {
        matches!(
            (loc.language.as_str(), s),
            (_, "eor" | "emoji") | ("de", "phonebk") | ("zh", "pinyin") | ("si" | "th", "dict")
        )
    };
    let loc_col_valid = loc
        .collation
        .as_deref()
        .filter(|c| is_supported_col(c))
        .map(str::to_owned);
    let opt_col_valid = col_opt
        .as_deref()
        .filter(|c| is_supported_col(c))
        .map(str::to_owned);
    let collation = match (opt_col_valid, loc_col_valid) {
        (Some(oc), Some(lc)) if oc == lc => oc,
        (Some(oc), _) => {
            loc.collation = None;
            oc
        }
        (None, Some(lc)) => lc,
        (None, None) => {
            loc.collation = None;
            "default".to_owned()
        }
    };
    let sensitivity = get_opt_str(vm, opts, "sensitivity")?.unwrap_or_else(|| "variant".to_owned());
    if !matches!(sensitivity.as_str(), "base" | "accent" | "case" | "variant") {
        return Err(EcmaError::RangeError(format!(
            "Invalid sensitivity value '{sensitivity}'"
        )));
    }
    let opt_numeric = get_opt_bool(vm, opts, "numeric")?;
    let numeric = match (opt_numeric, loc.numeric) {
        (Some(on), Some(ln)) if on == ln => on,
        (Some(on), _) => {
            loc.numeric = None;
            on
        }
        (None, Some(ln)) => ln,
        (None, None) => false,
    };
    let default_ignore_punct = loc.language == "th";
    let ignore_punctuation =
        get_opt_bool(vm, opts, "ignorePunctuation")?.unwrap_or(default_ignore_punct);
    let opt_kf = get_opt_str(vm, opts, "caseFirst")?;
    if let Some(kf) = &opt_kf
        && !matches!(kf.as_str(), "upper" | "lower" | "false")
    {
        return Err(EcmaError::RangeError(format!(
            "Invalid caseFirst value '{kf}'"
        )));
    }
    let loc_kf_valid = loc
        .case_first
        .as_deref()
        .filter(|kf| matches!(*kf, "upper" | "lower" | "false"))
        .map(str::to_owned);
    let case_first = match (opt_kf, loc_kf_valid) {
        (Some(okf), Some(lkf)) if okf == lkf => okf,
        (Some(okf), _) => {
            loc.case_first = None;
            okf
        }
        (None, Some(lkf)) => lkf,
        (None, None) => {
            loc.case_first = None;
            "false".to_owned()
        }
    };
    Ok(CollatorData {
        locale: loc.to_tag(),
        usage,
        sensitivity,
        numeric,
        ignore_punctuation,
        collation,
        case_first,
        bound_compare: None,
    })
}

fn install_collator(vm: &mut Vm, intl: Handle, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    create_intl_ctor(vm, intl, "Collator", proto, move |vm, this, args| {
        let locales = args.first().copied().unwrap_or_else(JsValue::undefined);
        let opts = args.get(1).copied().unwrap_or_else(JsValue::undefined);
        let data = build_collator_data(vm, locales, opts)?;
        let obj = match this.as_handle() {
            Some(h) if vm.heap.host_data::<CollatorData>(h).is_none() => {
                ctor_instance(vm, this, proto)?
            }
            _ => vm.heap.alloc_object(Some(proto))?,
        };
        vm.heap.set_host_data(obj, Box::new(data))?;
        Ok(JsValue::from_handle(obj))
    })?;

    let compare_getter = vm.alloc_builtin(collator_compare_getter)?;
    set_fn_meta(vm, compare_getter, "get compare", 0)?;
    let getter_attrs = PropertyAttributes::new(false, false, true);
    vm.define_accessor(proto, "compare", Some(compare_getter), None, getter_attrs)?;

    attach_methods_meta(
        vm,
        proto,
        &[("resolvedOptions", collator_resolved_options, 0)],
    )?;
    Ok(())
}

fn collator_compare_getter(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.Collator receiver".into(),
        ));
    };
    let cached = vm
        .heap
        .host_data::<CollatorData>(h)
        .ok_or_else(|| EcmaError::TypeError("Expected Intl.Collator receiver".into()))?
        .bound_compare;
    if let Some(f) = cached {
        return Ok(f);
    }
    let target = vm.alloc_builtin(collator_compare)?;
    let id = vm.alloc_native_id(NativeCallable::Bound {
        target,
        this_arg: this,
        bound_args: Vec::new(),
    });
    let bh = vm.heap.alloc(HeapObject::NativeFn(id))?;
    let bound = JsValue::from_handle(bh);
    set_fn_meta(vm, bound, "", 2)?;
    if let Some(data) = vm.heap.host_data_mut::<CollatorData>(h) {
        data.bound_compare = Some(bound);
    }
    Ok(bound)
}

fn collator_compare(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.Collator receiver".into(),
        ));
    };
    if vm.heap.host_data::<CollatorData>(h).is_none() {
        return Err(EcmaError::TypeError(
            "Expected Intl.Collator receiver".into(),
        ));
    }
    let a = vm.format_value(args.first().copied().unwrap_or_else(JsValue::undefined));
    let b = vm.format_value(args.get(1).copied().unwrap_or_else(JsValue::undefined));
    let Some(cfg) = vm.heap.host_data::<CollatorData>(h) else {
        return Err(EcmaError::TypeError(
            "Expected Intl.Collator receiver".into(),
        ));
    };
    Ok(JsValue::from_int(compare_strings(cfg, &a, &b)))
}

fn collator_resolved_options(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.Collator receiver".into(),
        ));
    };
    let Some(d) = vm.heap.host_data::<CollatorData>(h) else {
        return Err(EcmaError::TypeError(
            "Expected Intl.Collator receiver".into(),
        ));
    };
    let (locale, usage, sensitivity, numeric, ignore_punct, collation, case_first) = (
        d.locale.clone(),
        d.usage.clone(),
        d.sensitivity.clone(),
        d.numeric,
        d.ignore_punctuation,
        d.collation.clone(),
        d.case_first.clone(),
    );
    let obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    for (k, v) in [
        ("locale", locale),
        ("usage", usage),
        ("sensitivity", sensitivity),
    ] {
        let s = vm.heap.alloc_string(v)?;
        let _ = vm.heap.set_property(obj, k, s, &mut vm.shapes)?;
    }
    let _ = vm.heap.set_property(
        obj,
        "ignorePunctuation",
        JsValue::from_bool(ignore_punct),
        &mut vm.shapes,
    )?;
    let col_s = vm.heap.alloc_string(collation)?;
    let _ = vm
        .heap
        .set_property(obj, "collation", col_s, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(obj, "numeric", JsValue::from_bool(numeric), &mut vm.shapes)?;
    let cf_s = vm.heap.alloc_string(case_first)?;
    let _ = vm
        .heap
        .set_property(obj, "caseFirst", cf_s, &mut vm.shapes)?;
    Ok(JsValue::from_handle(obj))
}

// ---------------------------------------------------------------------------
// Intl.PluralRules
// ---------------------------------------------------------------------------

struct PluralRulesData {
    locale: String,
    lang: String,
    kind: String,
    notation: String,
    compact_display: Option<String>,
    min_int: usize,
    min_frac: Option<usize>,
    max_frac: Option<usize>,
    min_sig: Option<usize>,
    max_sig: Option<usize>,
    rounding_mode: String,
}

fn round_plural_dec(d: &PluralRulesData, dec: &DecimalInput) -> f64 {
    if dec.is_nan {
        return f64::NAN;
    }
    if dec.is_inf {
        return if dec.negative {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    let (int_part, frac_part) = if let (Some(mn_s), Some(mx_s)) = (d.min_sig, d.max_sig) {
        let r = round_significant_dec(dec, d.min_int, mn_s, mx_s, &d.rounding_mode, false);
        (r.0, r.1)
    } else {
        let mn = d.min_frac.unwrap_or(0);
        let mx = d.max_frac.unwrap_or_else(|| 3.max(mn));
        let r = round_fixed_dec(dec, d.min_int, mn, mx, 1, &d.rounding_mode, false);
        (r.0, r.1)
    };
    let s = if frac_part.is_empty() {
        int_part
    } else {
        format!("{int_part}.{frac_part}")
    };
    let n = s.parse::<f64>().unwrap_or(0.0);
    if dec.negative { -n } else { n }
}

impl HostData for PluralRulesData {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn select_plural(lang: &str, kind: &str, notation: &str, raw: f64) -> &'static str {
    let n = raw.abs();
    let is_int = n.fract() == 0.0;
    let i = n as u64;
    if kind == "ordinal" {
        if lang == "en" && is_int {
            let m10 = i % 10;
            let m100 = i % 100;
            if m10 == 1 && m100 != 11 {
                return "one";
            }
            if m10 == 2 && m100 != 12 {
                return "two";
            }
            if m10 == 3 && m100 != 13 {
                return "few";
            }
        }
        return "other";
    }
    match lang {
        "ms" | "id" | "ja" | "zh" | "ko" | "th" | "vi" => "other",
        "ar" if is_int => {
            if i == 0 {
                "zero"
            } else if i == 1 {
                "one"
            } else if i == 2 {
                "two"
            } else if (3..=10).contains(&(i % 100)) {
                "few"
            } else if (11..=99).contains(&(i % 100)) {
                "many"
            } else {
                "other"
            }
        }
        "ru" | "uk" | "pl" | "cs" if is_int => {
            let m10 = i % 10;
            let m100 = i % 100;
            if m10 == 1 && m100 != 11 {
                "one"
            } else if (2..=4).contains(&m10) && !(12..=14).contains(&m100) {
                "few"
            } else {
                "many"
            }
        }
        "fr" => {
            if n < 2.0 {
                "one"
            } else if (notation == "compact" && n >= 1_000_000.0)
                || (is_int && i != 0 && i.is_multiple_of(1_000_000))
            {
                "many"
            } else {
                "other"
            }
        }
        _ => {
            if n == 1.0 && is_int {
                "one"
            } else {
                "other"
            }
        }
    }
}

fn install_plural_rules(vm: &mut Vm, intl: Handle, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    create_intl_ctor(vm, intl, "PluralRules", proto, move |vm, this, args| {
        let obj = require_ctor_instance::<PluralRulesData>(vm, this, proto, "PluralRules")?;
        let loc = resolve_locale(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?;
        let opts = args.get(1).copied().unwrap_or_else(JsValue::undefined);
        if let Some(lm) = get_opt_str(vm, opts, "localeMatcher")?
            && !matches!(lm.as_str(), "lookup" | "best fit")
        {
            return Err(EcmaError::RangeError(format!(
                "Invalid localeMatcher value '{lm}'"
            )));
        }
        let kind = get_opt_str(vm, opts, "type")?.unwrap_or_else(|| "cardinal".to_owned());
        if !matches!(kind.as_str(), "cardinal" | "ordinal") {
            return Err(EcmaError::RangeError(format!(
                "Invalid type value '{kind}' for PluralRules"
            )));
        }
        let notation = get_opt_str(vm, opts, "notation")?.unwrap_or_else(|| "standard".to_owned());
        if !matches!(
            notation.as_str(),
            "standard" | "scientific" | "engineering" | "compact"
        ) {
            return Err(EcmaError::RangeError(format!(
                "Invalid notation value '{notation}'"
            )));
        }
        let compact_display_opt = get_opt_str(vm, opts, "compactDisplay")?;
        let compact_display = if notation == "compact" {
            let cd = compact_display_opt.unwrap_or_else(|| "short".to_owned());
            if !matches!(cd.as_str(), "short" | "long") {
                return Err(EcmaError::RangeError(format!(
                    "Invalid compactDisplay value '{cd}'"
                )));
            }
            Some(cd)
        } else {
            None
        };
        let min_int = get_opt_usize(vm, opts, "minimumIntegerDigits")?.unwrap_or(1);
        let min_frac_opt = get_opt_usize(vm, opts, "minimumFractionDigits")?;
        let max_frac_opt = get_opt_usize(vm, opts, "maximumFractionDigits")?;
        let min_sig = get_opt_usize(vm, opts, "minimumSignificantDigits")?;
        let max_sig = get_opt_usize(vm, opts, "maximumSignificantDigits")?;
        let (min_frac, max_frac, min_sig, max_sig) = if min_sig.is_some() || max_sig.is_some() {
            (
                None,
                None,
                Some(min_sig.unwrap_or(1)),
                Some(max_sig.unwrap_or(21)),
            )
        } else {
            let mn = min_frac_opt.unwrap_or(0);
            let mx = max_frac_opt.unwrap_or_else(|| 3.max(mn));
            (Some(mn), Some(mx), None, None)
        };
        let _ = get_opt_usize(vm, opts, "roundingIncrement")?;
        let rounding_mode =
            get_opt_str(vm, opts, "roundingMode")?.unwrap_or_else(|| "halfExpand".to_owned());
        if !matches!(
            rounding_mode.as_str(),
            "ceil"
                | "floor"
                | "expand"
                | "trunc"
                | "halfCeil"
                | "halfFloor"
                | "halfExpand"
                | "halfTrunc"
                | "halfEven"
        ) {
            return Err(EcmaError::RangeError(format!(
                "Invalid roundingMode value '{rounding_mode}'"
            )));
        }
        let _ = get_opt_str(vm, opts, "roundingPriority")?;
        let _ = get_opt_str(vm, opts, "trailingZeroDisplay")?;
        vm.heap.set_host_data(
            obj,
            Box::new(PluralRulesData {
                locale: loc.to_tag(),
                lang: loc.language,
                kind,
                notation,
                compact_display,
                min_int,
                min_frac,
                max_frac,
                min_sig,
                max_sig,
                rounding_mode,
            }),
        )?;
        Ok(JsValue::from_handle(obj))
    })?;

    attach_methods_meta(
        vm,
        proto,
        &[
            ("select", pr_select, 1),
            ("selectRange", pr_select_range, 2),
            ("resolvedOptions", pr_resolved_options, 0),
        ],
    )?;
    Ok(())
}

fn pr_select_range(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.PluralRules receiver".into(),
        ));
    };
    if vm.heap.host_data::<PluralRulesData>(h).is_none() {
        return Err(EcmaError::TypeError(
            "Expected Intl.PluralRules receiver".into(),
        ));
    }
    let start_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let end_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if start_arg.is_undefined() || end_arg.is_undefined() {
        return Err(EcmaError::TypeError(
            "selectRange requires start and end arguments".into(),
        ));
    }
    let start = to_intl_numeric_f64(vm, start_arg)?;
    let end = to_intl_numeric_f64(vm, end_arg)?;
    if start.is_nan() || end.is_nan() {
        return Err(EcmaError::RangeError(
            "Invalid number in selectRange".into(),
        ));
    }
    let Some(d) = vm.heap.host_data::<PluralRulesData>(h) else {
        return Err(EcmaError::TypeError(
            "Expected Intl.PluralRules receiver".into(),
        ));
    };
    let c2 = select_plural(&d.lang, &d.kind, &d.notation, end);
    vm.heap.alloc_string(c2)
}

fn pr_select(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.PluralRules receiver".into(),
        ));
    };
    if vm.heap.host_data::<PluralRulesData>(h).is_none() {
        return Err(EcmaError::TypeError(
            "Expected Intl.PluralRules receiver".into(),
        ));
    }
    let dec = to_intl_decimal_input(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?;
    let Some(d) = vm.heap.host_data::<PluralRulesData>(h) else {
        return Err(EcmaError::TypeError(
            "Expected Intl.PluralRules receiver".into(),
        ));
    };
    let n = round_plural_dec(d, &dec);
    let cat = select_plural(&d.lang, &d.kind, &d.notation, n);
    vm.heap.alloc_string(cat)
}

fn pr_resolved_options(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.PluralRules receiver".into(),
        ));
    };
    let Some(d) = vm.heap.host_data::<PluralRulesData>(h) else {
        return Err(EcmaError::TypeError(
            "Expected Intl.PluralRules receiver".into(),
        ));
    };
    let (
        locale,
        lang,
        kind,
        notation,
        compact_display,
        min_int,
        min_frac,
        max_frac,
        min_sig,
        max_sig,
    ) = (
        d.locale.clone(),
        d.lang.clone(),
        d.kind.clone(),
        d.notation.clone(),
        d.compact_display.clone(),
        d.min_int,
        d.min_frac,
        d.max_frac,
        d.min_sig,
        d.max_sig,
    );
    let obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    let ls = vm.heap.alloc_string(locale)?;
    let ts = vm.heap.alloc_string(kind.clone())?;
    let ns = vm.heap.alloc_string(notation)?;
    let _ = vm.heap.set_property(obj, "locale", ls, &mut vm.shapes)?;
    let _ = vm.heap.set_property(obj, "type", ts, &mut vm.shapes)?;
    let _ = vm.heap.set_property(obj, "notation", ns, &mut vm.shapes)?;
    if let Some(cd) = compact_display {
        let cds = vm.heap.alloc_string(cd)?;
        let _ = vm
            .heap
            .set_property(obj, "compactDisplay", cds, &mut vm.shapes)?;
    }
    let _ = vm.heap.set_property(
        obj,
        "minimumIntegerDigits",
        JsValue::from_int(min_int as i32),
        &mut vm.shapes,
    )?;
    if let (Some(mn), Some(mx)) = (min_sig, max_sig) {
        let _ = vm.heap.set_property(
            obj,
            "minimumSignificantDigits",
            JsValue::from_int(mn as i32),
            &mut vm.shapes,
        )?;
        let _ = vm.heap.set_property(
            obj,
            "maximumSignificantDigits",
            JsValue::from_int(mx as i32),
            &mut vm.shapes,
        )?;
    } else if let (Some(mn), Some(mx)) = (min_frac, max_frac) {
        let _ = vm.heap.set_property(
            obj,
            "minimumFractionDigits",
            JsValue::from_int(mn as i32),
            &mut vm.shapes,
        )?;
        let _ = vm.heap.set_property(
            obj,
            "maximumFractionDigits",
            JsValue::from_int(mx as i32),
            &mut vm.shapes,
        )?;
    }
    let cats: &[&str] = match (kind.as_str(), lang.as_str()) {
        ("ordinal", "en") => &["one", "two", "few", "other"],
        ("ordinal", _) => &["other"],
        ("cardinal", "ar") => &["zero", "one", "two", "few", "many", "other"],
        ("cardinal", "fr") => &["one", "many", "other"],
        ("cardinal", "ja" | "zh" | "ko" | "th" | "vi" | "id" | "ms") => &["other"],
        ("cardinal", "gv") => &["one", "two", "few", "many", "other"],
        ("cardinal", "sl") => &["one", "two", "few", "other"],
        ("cardinal", "ru" | "uk" | "pl") => &["one", "few", "many", "other"],
        ("cardinal", _) => &["one", "other"],
        _ => &["other"],
    };
    let mut arr = Vec::with_capacity(cats.len());
    for c in cats {
        arr.push(vm.heap.alloc_string(*c)?);
    }
    let cats_arr = vm.heap.alloc_array(arr)?;
    let _ = vm.heap.set_property(
        obj,
        "pluralCategories",
        JsValue::from_handle(cats_arr),
        &mut vm.shapes,
    )?;
    Ok(JsValue::from_handle(obj))
}

// ---------------------------------------------------------------------------
// Intl.RelativeTimeFormat
// ---------------------------------------------------------------------------

struct RelativeTimeFormatData {
    locale: String,
    numbering_system: String,
    numeric: String,
    style: String,
}

impl HostData for RelativeTimeFormatData {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn normalize_time_unit(unit: &str) -> Option<&'static str> {
    match unit {
        "year" | "years" => Some("year"),
        "quarter" | "quarters" => Some("quarter"),
        "month" | "months" => Some("month"),
        "week" | "weeks" => Some("week"),
        "day" | "days" => Some("day"),
        "hour" | "hours" => Some("hour"),
        "minute" | "minutes" => Some("minute"),
        "second" | "seconds" => Some("second"),
        _ => None,
    }
}

fn rtf_auto_phrase(unit: &str, value: i64) -> Option<&'static str> {
    match (unit, value) {
        ("year", -1) => Some("last year"),
        ("year", 0) => Some("this year"),
        ("year", 1) => Some("next year"),
        ("quarter", -1) => Some("last quarter"),
        ("quarter", 0) => Some("this quarter"),
        ("quarter", 1) => Some("next quarter"),
        ("month", -1) => Some("last month"),
        ("month", 0) => Some("this month"),
        ("month", 1) => Some("next month"),
        ("week", -1) => Some("last week"),
        ("week", 0) => Some("this week"),
        ("week", 1) => Some("next week"),
        ("day", -1) => Some("yesterday"),
        ("day", 0) => Some("today"),
        ("day", 1) => Some("tomorrow"),
        ("hour", 0) => Some("this hour"),
        ("minute", 0) => Some("this minute"),
        ("second", 0) => Some("now"),
        _ => None,
    }
}

fn rtf_unit_label(unit: &str, style: &str, singular: bool) -> &'static str {
    match (style, unit, singular) {
        ("short", "year", _) => "yr.",
        ("narrow", "year", _) => "y",
        ("short", "quarter", true) => "qtr.",
        ("short", "quarter", false) => "qtrs.",
        ("narrow", "quarter", _) => "q",
        ("short", "month", _) => "mo.",
        ("narrow", "month", _) => "m",
        ("short", "week", _) => "wk.",
        ("narrow", "week", _) => "w",
        ("short", "day", true) => "day",
        ("short", "day", false) => "days",
        ("narrow", "day", _) => "d",
        ("short", "hour", _) => "hr.",
        ("narrow", "hour", _) => "h",
        ("short", "minute", _) => "min.",
        ("narrow", "minute", _) => "m",
        ("short", "second", _) => "sec.",
        ("narrow", "second", _) => "s",
        (_, "year", true) => "year",
        (_, "year", false) => "years",
        (_, "quarter", true) => "quarter",
        (_, "quarter", false) => "quarters",
        (_, "month", true) => "month",
        (_, "month", false) => "months",
        (_, "week", true) => "week",
        (_, "week", false) => "weeks",
        (_, "day", true) => "day",
        (_, "day", false) => "days",
        (_, "hour", true) => "hour",
        (_, "hour", false) => "hours",
        (_, "minute", true) => "minute",
        (_, "minute", false) => "minutes",
        (_, "second", true) => "second",
        _ => "seconds",
    }
}

fn pl_plural_category(abs: f64) -> &'static str {
    if abs.fract() != 0.0 {
        return "other";
    }
    let n = abs as u64;
    if n == 1 {
        return "one";
    }
    let mod10 = n % 10;
    let mod100 = n % 100;
    if (2..=4).contains(&mod10) && !(12..=14).contains(&mod100) {
        "few"
    } else {
        "many"
    }
}

fn rtf_unit_label_pl(unit: &str, style: &str, cat: &str) -> &'static str {
    match (style, unit, cat) {
        ("long", "second", "one") => "sekundę",
        ("long", "second", "few" | "other") => "sekundy",
        ("long", "second", _) => "sekund",
        ("long", "minute", "one") => "minutę",
        ("long", "minute", "few" | "other") => "minuty",
        ("long", "minute", _) => "minut",
        ("long", "hour", "one") => "godzinę",
        ("long", "hour", "few" | "other") => "godziny",
        ("long", "hour", _) => "godzin",
        ("long", "day", "one") => "dzień",
        ("long", "day", "other") => "dnia",
        ("long", "day", _) => "dni",
        ("long", "week", "one") => "tydzień",
        ("long", "week", "few") => "tygodnie",
        ("long", "week", "other") => "tygodnia",
        ("long", "week", _) => "tygodni",
        ("long", "month", "one") => "miesiąc",
        ("long", "month", "few") => "miesiące",
        ("long", "month", "other") => "miesiąca",
        ("long", "month", _) => "miesięcy",
        ("long", "quarter", "one") => "kwartał",
        ("long", "quarter", "few") => "kwartały",
        ("long", "quarter", "other") => "kwartału",
        ("long", "quarter", _) => "kwartałów",
        ("long", "year", "one") => "rok",
        ("long", "year", "few") => "lata",
        ("long", "year", "other") => "roku",
        ("long", "year", _) => "lat",
        ("short", "second", _) => "sek.",
        ("short", "minute", _) => "min",
        ("short", "hour", _) => "godz.",
        ("narrow", "second", _) => "s",
        ("narrow", "minute", _) => "min",
        ("narrow", "hour", _) => "g.",
        (_, "day", "one") => "dzień",
        (_, "day", "other") => "dnia",
        (_, "day", _) => "dni",
        (_, "week", "one") => "tydz.",
        (_, "week", _) => "tyg.",
        (_, "month", _) => "mies.",
        (_, "quarter", _) => "kw.",
        (_, "year", "one") => "rok",
        (_, "year", "few") => "lata",
        (_, "year", "other") => "roku",
        (_, "year", _) => "lat",
        _ => "sek.",
    }
}

fn format_rtf_parts(
    cfg: &RelativeTimeFormatData,
    value: f64,
    unit_raw: &str,
) -> EcmaResult<Vec<(&'static str, String)>> {
    let unit = normalize_time_unit(unit_raw).ok_or_else(|| {
        EcmaError::RangeError(format!(
            "Invalid unit argument '{unit_raw}' for RelativeTimeFormat"
        ))
    })?;
    let lang = cfg.locale.split('-').next().unwrap_or("en");
    if cfg.numeric == "auto"
        && lang != "pl"
        && value.fract() == 0.0
        && let Some(phrase) = rtf_auto_phrase(unit, value as i64)
    {
        return Ok(vec![("literal", phrase.to_owned())]);
    }
    let abs = value.abs();
    let raw_num = if abs.fract() == 0.0 {
        format!("{}", abs as i64)
    } else {
        format!("{abs}")
    };
    let (int_digits, frac_digits) = match raw_num.split_once('.') {
        Some((i, f)) => (i, Some(f)),
        None => (raw_num.as_str(), None),
    };
    let (group_sep, dec_sep) = number_separators(lang, None);
    let (prefix, label, suffix) = if lang == "pl" {
        let cat = pl_plural_category(abs);
        let lbl = rtf_unit_label_pl(unit, &cfg.style, cat);
        if value.is_sign_negative() {
            ("", lbl, " temu")
        } else {
            ("za ", lbl, "")
        }
    } else {
        let lbl = rtf_unit_label(unit, &cfg.style, abs == 1.0);
        if value.is_sign_negative() {
            ("", lbl, " ago")
        } else {
            ("in ", lbl, "")
        }
    };
    let mut parts = Vec::new();
    if !prefix.is_empty() {
        parts.push(("literal", prefix.to_owned()));
    }
    if lang == "pl" && int_digits.len() <= 4 {
        parts.push((
            "integer",
            transliterate_digits(int_digits, &cfg.numbering_system),
        ));
    } else {
        let grouped = group_int_digits(int_digits, group_sep);
        let chunks: Vec<&str> = grouped.split(group_sep).collect();
        for (idx, chunk) in chunks.iter().enumerate() {
            if idx > 0 {
                parts.push(("group", group_sep.to_owned()));
            }
            parts.push((
                "integer",
                transliterate_digits(chunk, &cfg.numbering_system),
            ));
        }
    }
    if let Some(frac) = frac_digits {
        parts.push(("decimal", dec_sep.to_owned()));
        parts.push((
            "fraction",
            transliterate_digits(frac, &cfg.numbering_system),
        ));
    }
    parts.push(("literal", format!(" {label}{suffix}")));
    Ok(parts)
}

fn install_relative_time_format(vm: &mut Vm, intl: Handle, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    create_intl_ctor(
        vm,
        intl,
        "RelativeTimeFormat",
        proto,
        move |vm, this, args| {
            let obj = require_ctor_instance::<RelativeTimeFormatData>(
                vm,
                this,
                proto,
                "RelativeTimeFormat",
            )?;
            let mut loc =
                resolve_locale(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?;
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
                .filter(|nu| super::is_supported_numbering_system(nu))
                .map(str::to_owned);
            let opt_nu_valid = opt_nu
                .as_deref()
                .map(str::to_ascii_lowercase)
                .filter(|nu| super::is_supported_numbering_system(nu));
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
            let style = get_opt_str(vm, opts, "style")?.unwrap_or_else(|| "long".to_owned());
            if !matches!(style.as_str(), "long" | "short" | "narrow") {
                return Err(EcmaError::RangeError(format!(
                    "Invalid style value '{style}' for RelativeTimeFormat"
                )));
            }
            let numeric = get_opt_str(vm, opts, "numeric")?.unwrap_or_else(|| "always".to_owned());
            if !matches!(numeric.as_str(), "always" | "auto") {
                return Err(EcmaError::RangeError(format!(
                    "Invalid numeric value '{numeric}' for RelativeTimeFormat"
                )));
            }
            vm.heap.set_host_data(
                obj,
                Box::new(RelativeTimeFormatData {
                    locale: loc.to_tag(),
                    numbering_system,
                    numeric,
                    style,
                }),
            )?;
            Ok(JsValue::from_handle(obj))
        },
    )?;

    attach_methods_meta(
        vm,
        proto,
        &[
            ("format", rtf_format, 2),
            ("formatToParts", rtf_format_to_parts, 2),
            ("resolvedOptions", rtf_resolved_options, 0),
        ],
    )?;
    Ok(())
}

fn rtf_to_string(vm: &mut Vm, val: JsValue) -> EcmaResult<String> {
    let prim = if val.as_handle().is_some_and(|h| {
        matches!(
            h.kind(),
            crate::value::HeapKind::Object
                | crate::value::HeapKind::Array
                | crate::value::HeapKind::Function
                | crate::value::HeapKind::NativeFn
        )
    }) {
        vm.to_primitive_hint(val, "string")?
    } else {
        val
    };
    if prim
        .as_handle()
        .is_some_and(|h| h.kind() == crate::value::HeapKind::Symbol)
    {
        return Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a string".into(),
        ));
    }
    Ok(vm.format_value(prim))
}

fn rtf_format(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.RelativeTimeFormat receiver".into(),
        ));
    };
    if vm.heap.host_data::<RelativeTimeFormatData>(h).is_none() {
        return Err(EcmaError::TypeError(
            "Expected Intl.RelativeTimeFormat receiver".into(),
        ));
    }
    let val = vm.to_number_checked(args.first().copied().unwrap_or_else(JsValue::undefined))?;
    let unit = rtf_to_string(vm, args.get(1).copied().unwrap_or_else(JsValue::undefined))?;
    if !val.is_finite() {
        return Err(EcmaError::RangeError(
            "Value need to be finite number for Intl.RelativeTimeFormat.prototype.format()".into(),
        ));
    }
    let Some(d) = vm.heap.host_data::<RelativeTimeFormatData>(h) else {
        return Err(EcmaError::TypeError(
            "Expected Intl.RelativeTimeFormat receiver".into(),
        ));
    };
    let parts = format_rtf_parts(d, val, &unit)?;
    let mut out = String::new();
    for (_, v) in parts {
        out.push_str(&v);
    }
    vm.heap.alloc_string(out)
}

fn rtf_format_to_parts(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.RelativeTimeFormat receiver".into(),
        ));
    };
    if vm.heap.host_data::<RelativeTimeFormatData>(h).is_none() {
        return Err(EcmaError::TypeError(
            "Expected Intl.RelativeTimeFormat receiver".into(),
        ));
    }
    let val = vm.to_number_checked(args.first().copied().unwrap_or_else(JsValue::undefined))?;
    let unit = rtf_to_string(vm, args.get(1).copied().unwrap_or_else(JsValue::undefined))?;
    if !val.is_finite() {
        return Err(EcmaError::RangeError(
            "Value need to be finite number for Intl.RelativeTimeFormat.prototype.formatToParts()"
                .into(),
        ));
    }
    let singular_unit = normalize_time_unit(&unit).ok_or_else(|| {
        EcmaError::RangeError(format!(
            "Invalid unit argument '{unit}' for RelativeTimeFormat"
        ))
    })?;
    let Some(d) = vm.heap.host_data::<RelativeTimeFormatData>(h) else {
        return Err(EcmaError::TypeError(
            "Expected Intl.RelativeTimeFormat receiver".into(),
        ));
    };
    let parts = format_rtf_parts(d, val, singular_unit)?;
    let mut arr = Vec::with_capacity(parts.len());
    for (k, v) in parts {
        let part = make_part(vm, k, &v)?;
        if k != "literal"
            && let Some(ph) = part.as_handle()
        {
            let u = vm.heap.alloc_string(singular_unit)?;
            let _ = vm.heap.set_property(ph, "unit", u, &mut vm.shapes)?;
        }
        arr.push(part);
    }
    let ah = vm.heap.alloc_array(arr)?;
    Ok(JsValue::from_handle(ah))
}

fn rtf_resolved_options(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected Intl.RelativeTimeFormat receiver".into(),
        ));
    };
    let Some(d) = vm.heap.host_data::<RelativeTimeFormatData>(h) else {
        return Err(EcmaError::TypeError(
            "Expected Intl.RelativeTimeFormat receiver".into(),
        ));
    };
    let (locale, style, numeric, numbering_system) = (
        d.locale.clone(),
        d.style.clone(),
        d.numeric.clone(),
        d.numbering_system.clone(),
    );
    let obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    for (k, v) in [
        ("locale", locale),
        ("style", style),
        ("numeric", numeric),
        ("numberingSystem", numbering_system),
    ] {
        let s = vm.heap.alloc_string(v)?;
        let _ = vm.heap.set_property(obj, k, s, &mut vm.shapes)?;
    }
    Ok(JsValue::from_handle(obj))
}
