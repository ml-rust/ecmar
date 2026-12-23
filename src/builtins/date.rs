//! Full ECMAScript `Date` constructor, static methods, and UTC/local accessors.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{EcmaError, EcmaResult};
use crate::heap::HeapObject;
use crate::property::HostData;
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

/// Milliseconds per calendar day.
const MS_PER_DAY: i64 = 86_400_000;
/// Milliseconds per hour.
const MS_PER_HOUR: i64 = 3_600_000;
/// Milliseconds per minute.
const MS_PER_MINUTE: i64 = 60_000;
/// Milliseconds per second.
const MS_PER_SECOND: i64 = 1_000;
/// Maximum valid ECMAScript time value magnitude (ES2024 §21.4.1.15).
const MAX_TIME_MS: f64 = 8.64e15;
/// Short English weekday names indexed by weekday `0=Sun..=6`.
const DAY_NAMES: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
/// Short English month names indexed by month `0=Jan..=11`.
const MONTH_NAMES: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

/// Clips a timestamp to the valid ECMAScript range `[-8.64e15, 8.64e15]` (ES2024 §21.4.1.15).
/// Converts `-0.0` to `+0.0`.
fn time_clip(time: f64) -> f64 {
    if !time.is_finite() || time.abs() > MAX_TIME_MS {
        return f64::NAN;
    }
    let t = time.trunc();
    if t == 0.0 { 0.0 } else { t }
}

/// Formats a year as at least 4 zero-padded digits with a leading `-` for negative years.
fn format_year(y: i64) -> String {
    if y < 0 {
        format!("-{:04}", y.unsigned_abs())
    } else {
        format!("{y:04}")
    }
}

/// Returns `true` if `val` is a JS primitive value (not an Object).
fn is_primitive_val(val: JsValue) -> bool {
    match val.as_handle() {
        None => true,
        Some(h) => matches!(
            h.kind(),
            crate::value::HeapKind::String
                | crate::value::HeapKind::Symbol
                | crate::value::HeapKind::BigInt
        ),
    }
}

/// Internal timestamp slot attached to `Date` instances via [`HostData`].
pub(crate) struct DateData(pub(crate) f64);

impl HostData for DateData {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// Converts a civil Gregorian date `(year, month 1..=12, day 1..=31)` to days since 1970-01-01.
/// Uses Howard Hinnant's exact civil-to-days algorithm.
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = y - i64::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400; // [0, 399]
    let mp = m + if m > 2 { -3 } else { 9 }; // [0, 11]
    let doy = (153 * mp + 2) / 5 + d - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146_097 + doe - 719_468
}

/// Converts days since 1970-01-01 to `(year, month 0..=11, day 1..=31, weekday 0=Sun..=6)`.
/// Uses Howard Hinnant's exact days-to-civil algorithm.
fn civil_from_days(days: i64) -> (i64, i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = mp + if mp < 10 { 3 } else { -9 }; // [1, 12]
    let year = y + i64::from(m <= 2);
    let weekday = (days + 4).rem_euclid(7); // 1970-01-01 was Thursday (4)
    (year, m - 1, d, weekday)
}

/// Decomposed UTC date/time fields `(year, month0, day, weekday, hour, min, sec, ms)`.
pub(crate) type UtcParts = (i64, i64, i64, i64, i64, i64, i64, i64);

/// Decomposes a finite UTC timestamp in ms into `(year, month0, day, weekday, hour, min, sec, ms)`.
pub(crate) fn decompose_utc(ms: f64) -> Option<UtcParts> {
    if !ms.is_finite() {
        return None;
    }
    let total = ms.trunc() as i64;
    let days = total.div_euclid(MS_PER_DAY);
    let tod = total.rem_euclid(MS_PER_DAY);
    let (year, month, day, weekday) = civil_from_days(days);
    let hour = tod / MS_PER_HOUR;
    let min = (tod % MS_PER_HOUR) / MS_PER_MINUTE;
    let sec = (tod % MS_PER_MINUTE) / MS_PER_SECOND;
    let millis = tod % MS_PER_SECOND;
    Some((year, month, day, weekday, hour, min, sec, millis))
}

/// Truncates a finite number toward zero and normalizes `-0.0` to `+0.0`.
fn to_int_trunc(n: f64) -> f64 {
    let t = n.trunc();
    if t == 0.0 { 0.0 } else { t }
}

/// Implements ES2024 `MakeTime(hour, min, sec, ms)` using IEEE 754 arithmetic.
fn make_time(hour: f64, min: f64, sec: f64, ms: f64) -> f64 {
    if !hour.is_finite() || !min.is_finite() || !sec.is_finite() || !ms.is_finite() {
        return f64::NAN;
    }
    let h = to_int_trunc(hour);
    let m = to_int_trunc(min);
    let s = to_int_trunc(sec);
    let milli = to_int_trunc(ms);
    ((h * MS_PER_HOUR as f64 + m * MS_PER_MINUTE as f64) + s * MS_PER_SECOND as f64) + milli
}

/// Implements ES2024 `MakeDay(year, month, date)` using IEEE 754 arithmetic.
fn make_day(year: f64, month: f64, date: f64) -> f64 {
    if !year.is_finite() || !month.is_finite() || !date.is_finite() {
        return f64::NAN;
    }
    let y = to_int_trunc(year);
    let m = to_int_trunc(month);
    let dt = to_int_trunc(date);
    let ym = y + (m / 12.0).floor();
    if !ym.is_finite() || ym.abs() > 1e12 {
        return f64::NAN;
    }
    let mn = m.rem_euclid(12.0);
    let days_month = days_from_civil(ym as i64, mn as i64 + 1, 1) as f64;
    days_month + dt - 1.0
}

/// Implements ES2024 `MakeDate(day, time)` using IEEE 754 arithmetic.
fn make_date(day: f64, time: f64) -> f64 {
    if !day.is_finite() || !time.is_finite() {
        return f64::NAN;
    }
    let tv = day * MS_PER_DAY as f64 + time;
    if !tv.is_finite() { f64::NAN } else { tv }
}

#[allow(clippy::too_many_arguments)]
fn make_utc_ms(y: i64, m0: i64, d: i64, h: i64, min: i64, s: i64, ms: i64) -> f64 {
    time_clip(make_date(
        make_day(y as f64, m0 as f64, d as f64),
        make_time(h as f64, min as f64, s as f64, ms as f64),
    ))
}

fn format_iso(ms: f64) -> Option<String> {
    if !ms.is_finite() || ms.abs() > MAX_TIME_MS {
        return None;
    }
    let (y, m0, d, _, h, min, s, millis) = decompose_utc(ms)?;
    if (0..=9999).contains(&y) {
        Some(format!(
            "{y:04}-{:02}-{d:02}T{h:02}:{min:02}:{s:02}.{millis:03}Z",
            m0 + 1
        ))
    } else if y < 0 {
        Some(format!(
            "-{:06}-{:02}-{d:02}T{h:02}:{min:02}:{s:02}.{millis:03}Z",
            y.unsigned_abs(),
            m0 + 1
        ))
    } else {
        Some(format!(
            "+{y:06}-{:02}-{d:02}T{h:02}:{min:02}:{s:02}.{millis:03}Z",
            m0 + 1
        ))
    }
}

/// Parses a 3-letter English month abbreviation (case-insensitive) to `1..=12`.
fn parse_month_name(s: &str) -> Option<i64> {
    MONTH_NAMES
        .iter()
        .position(|m| m.eq_ignore_ascii_case(s))
        .map(|i| i as i64 + 1)
}

/// Parses a clock string `HH[:MM[:SS[.fff]]]` into `(hour, min, sec, ms)`.
fn parse_clock(clock: &str) -> Option<(i64, i64, i64, i64)> {
    let mut parts = clock.split(':');
    let hour = parts.next()?.parse::<i64>().ok()?;
    let min = match parts.next() {
        Some(m) => m.parse::<i64>().ok()?,
        None => 0,
    };
    let mut sec = 0i64;
    let mut ms = 0i64;
    if let Some(sec_str) = parts.next() {
        let mut sp = sec_str.split('.');
        sec = sp.next()?.parse::<i64>().ok()?;
        if let Some(frac) = sp.next() {
            let digits: String = frac.chars().take(3).collect();
            let padded = format!("{digits:0<3}");
            ms = padded.parse::<i64>().ok().unwrap_or(0);
        }
    }
    if parts.next().is_some() {
        return None;
    }
    Some((hour, min, sec, ms))
}

/// Parses a timezone offset suffix like `+05:30`, `-0400`, `GMT+0000`, `GMT`, `UTC`, or `Z`.
fn parse_tz_offset_ms(tz: &str) -> Option<i64> {
    let t = tz.trim();
    if t.is_empty()
        || t.eq_ignore_ascii_case("Z")
        || t.eq_ignore_ascii_case("GMT")
        || t.eq_ignore_ascii_case("UTC")
    {
        return Some(0);
    }
    let body = t
        .strip_prefix("GMT")
        .or_else(|| t.strip_prefix("UTC"))
        .unwrap_or(t);
    let (sign, rest) = if let Some(r) = body.strip_prefix('-') {
        (-1i64, r)
    } else {
        let r = body.strip_prefix('+')?;
        (1i64, r)
    };
    let (th, tm) = if let Some((h, m)) = rest.split_once(':') {
        (h.parse::<i64>().ok()?, m.parse::<i64>().ok()?)
    } else if rest.len() == 4 && rest.bytes().all(|b| b.is_ascii_digit()) {
        (
            rest[..2].parse::<i64>().ok()?,
            rest[2..4].parse::<i64>().ok()?,
        )
    } else if rest.len() == 2 && rest.bytes().all(|b| b.is_ascii_digit()) {
        (rest.parse::<i64>().ok()?, 0)
    } else {
        return None;
    };
    Some(sign * (th * MS_PER_HOUR + tm * MS_PER_MINUTE))
}

/// Parses `Date.prototype.toString()` / `toUTCString()` / `toDateString()` formats.
fn parse_named_date_str(s: &str) -> f64 {
    let stripped = match s.find('(') {
        Some(idx) => s[..idx].trim(),
        None => s,
    };
    let tokens: Vec<&str> = stripped
        .split_whitespace()
        .map(|tok| tok.trim_end_matches(','))
        .filter(|tok| !tok.is_empty())
        .collect();
    if tokens.is_empty() {
        return f64::NAN;
    }
    let start = usize::from(DAY_NAMES.iter().any(|d| d.eq_ignore_ascii_case(tokens[0])));
    let rest = &tokens[start..];
    if rest.len() < 3 {
        return f64::NAN;
    }
    let (month1, day, year) = if let Some(m) = parse_month_name(rest[0]) {
        let (Ok(d), Ok(y)) = (rest[1].parse::<i64>(), rest[2].parse::<i64>()) else {
            return f64::NAN;
        };
        (m, d, y)
    } else if let Some(m) = parse_month_name(rest[1]) {
        let (Ok(d), Ok(y)) = (rest[0].parse::<i64>(), rest[2].parse::<i64>()) else {
            return f64::NAN;
        };
        (m, d, y)
    } else {
        return f64::NAN;
    };
    if !(1..=31).contains(&day) {
        return f64::NAN;
    }
    let (hour, min, sec, ms) = match rest.get(3) {
        Some(clock) => match parse_clock(clock) {
            Some(c) => c,
            None => return f64::NAN,
        },
        None => (0, 0, 0, 0),
    };
    let offset_ms = match rest.get(4) {
        Some(tz) => match parse_tz_offset_ms(tz) {
            Some(o) => o,
            None => return f64::NAN,
        },
        None => 0,
    };
    time_clip(make_utc_ms(year, month1 - 1, day, hour, min, sec, ms) - offset_ms as f64)
}

/// Parses an ISO-8601 or `toString`/`toUTCString` date string into UTC epoch milliseconds (or `NaN`).
pub(crate) fn parse_date_str(raw: &str) -> f64 {
    let s = raw.trim();
    if s.is_empty() {
        return f64::NAN;
    }
    let (date_part, time_part) = match s.find(['T', 't', ' ']) {
        Some(idx) => (&s[..idx], Some(&s[idx + 1..])),
        None => (s, None),
    };
    let (year_sign, rest_date) = if let Some(r) = date_part.strip_prefix('-') {
        (-1i64, r)
    } else if let Some(r) = date_part.strip_prefix('+') {
        (1i64, r)
    } else {
        (1i64, date_part)
    };
    let date_fields: Vec<&str> = rest_date.split('-').collect();
    let Ok(year_abs) = date_fields[0].parse::<i64>() else {
        return parse_named_date_str(s);
    };
    if year_sign < 0 && year_abs == 0 {
        return f64::NAN;
    }
    let year = year_sign * year_abs;
    let month1 = match date_fields.get(1) {
        Some(m) => match m.parse::<i64>() {
            Ok(v) if (1..=12).contains(&v) => v,
            _ => return f64::NAN,
        },
        None => 1,
    };
    let day = match date_fields.get(2) {
        Some(d) => match d.parse::<i64>() {
            Ok(v) if (1..=31).contains(&v) => v,
            _ => return f64::NAN,
        },
        None => 1,
    };

    let mut hour = 0i64;
    let mut min = 0i64;
    let mut sec = 0i64;
    let mut ms = 0i64;
    let mut offset_ms = 0i64;

    if let Some(tp) = time_part {
        let (clock, tz) =
            if let Some(stripped) = tp.strip_suffix('Z').or_else(|| tp.strip_suffix('z')) {
                (stripped, None)
            } else if let Some(idx) = tp.rfind(['+', '-']) {
                (&tp[..idx], Some(&tp[idx..]))
            } else {
                (tp, None)
            };
        match parse_clock(clock) {
            Some((h, m, sc, ml)) => {
                hour = h;
                min = m;
                sec = sc;
                ms = ml;
            }
            None => return parse_named_date_str(s),
        }
        if let Some(tz_s) = tz {
            match parse_tz_offset_ms(tz_s) {
                Some(o) => offset_ms = o,
                None => return f64::NAN,
            }
        }
    }
    time_clip(make_utc_ms(year, month1 - 1, day, hour, min, sec, ms) - offset_ms as f64)
}

pub(crate) fn now_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| (d.as_secs_f64() * 1000.0).trunc())
        .unwrap_or(0.0)
}

/// Installs the global `Date` constructor, statics, and `Date.prototype`.
pub(crate) fn install(vm: &mut Vm, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    vm.date_proto = Some(proto);

    let method_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let meta_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(false, false, true),
    );
    let methods: [(&str, i32, crate::vm::BuiltinFn); 46] = [
        ("getTime", 0, date_get_time),
        ("valueOf", 0, date_get_time),
        ("setTime", 1, date_set_time),
        ("getTimezoneOffset", 0, date_get_tz_offset),
        ("toISOString", 0, date_to_iso_string),
        ("toJSON", 1, date_to_json),
        ("toTemporalInstant", 0, date_to_temporal_instant),
        ("toString", 0, date_to_string),
        ("toUTCString", 0, date_to_utc_string),
        ("toDateString", 0, date_to_date_string),
        ("toTimeString", 0, date_to_time_string),
        ("toLocaleString", 0, date_to_locale_string),
        ("toLocaleDateString", 0, date_to_locale_date_string),
        ("toLocaleTimeString", 0, date_to_locale_time_string),
        ("getUTCFullYear", 0, |vm, t, _| get_part(vm, t, 0)),
        ("getUTCMonth", 0, |vm, t, _| get_part(vm, t, 1)),
        ("getUTCDate", 0, |vm, t, _| get_part(vm, t, 2)),
        ("getUTCDay", 0, |vm, t, _| get_part(vm, t, 3)),
        ("getUTCHours", 0, |vm, t, _| get_part(vm, t, 4)),
        ("getUTCMinutes", 0, |vm, t, _| get_part(vm, t, 5)),
        ("getUTCSeconds", 0, |vm, t, _| get_part(vm, t, 6)),
        ("getUTCMilliseconds", 0, |vm, t, _| get_part(vm, t, 7)),
        ("getFullYear", 0, |vm, t, _| get_part(vm, t, 0)),
        ("getMonth", 0, |vm, t, _| get_part(vm, t, 1)),
        ("getDate", 0, |vm, t, _| get_part(vm, t, 2)),
        ("getDay", 0, |vm, t, _| get_part(vm, t, 3)),
        ("getHours", 0, |vm, t, _| get_part(vm, t, 4)),
        ("getMinutes", 0, |vm, t, _| get_part(vm, t, 5)),
        ("getSeconds", 0, |vm, t, _| get_part(vm, t, 6)),
        ("getMilliseconds", 0, |vm, t, _| get_part(vm, t, 7)),
        ("setUTCFullYear", 3, |vm, t, a| set_part(vm, t, a, 0)),
        ("setUTCMonth", 2, |vm, t, a| set_part(vm, t, a, 1)),
        ("setUTCDate", 1, |vm, t, a| set_part(vm, t, a, 2)),
        ("setUTCHours", 4, |vm, t, a| set_part(vm, t, a, 4)),
        ("setUTCMinutes", 3, |vm, t, a| set_part(vm, t, a, 5)),
        ("setUTCSeconds", 2, |vm, t, a| set_part(vm, t, a, 6)),
        ("setUTCMilliseconds", 1, |vm, t, a| set_part(vm, t, a, 7)),
        ("setFullYear", 3, |vm, t, a| set_part(vm, t, a, 0)),
        ("setMonth", 2, |vm, t, a| set_part(vm, t, a, 1)),
        ("setDate", 1, |vm, t, a| set_part(vm, t, a, 2)),
        ("setHours", 4, |vm, t, a| set_part(vm, t, a, 4)),
        ("setMinutes", 3, |vm, t, a| set_part(vm, t, a, 5)),
        ("setSeconds", 2, |vm, t, a| set_part(vm, t, a, 6)),
        ("setMilliseconds", 1, |vm, t, a| set_part(vm, t, a, 7)),
        ("getYear", 0, date_get_year),
        ("setYear", 1, date_set_year),
    ];
    for (name, len, f) in methods {
        let fn_val = vm.alloc_builtin(f)?;
        if let Some(fh) = fn_val.as_handle() {
            let bag = vm.resolve_prop_target(fh)?;
            let name_val = vm.heap.alloc_string(name)?;
            let _ = vm
                .heap
                .define_property(bag, "name", name_val, meta_desc, &mut vm.shapes)?;
            let _ = vm.heap.define_property(
                bag,
                "length",
                JsValue::from_int(len),
                meta_desc,
                &mut vm.shapes,
            )?;
        }
        let _ = vm
            .heap
            .define_property(proto, name, fn_val, method_desc, &mut vm.shapes)?;
        if name == "toUTCString" {
            let _ = vm.heap.define_property(
                proto,
                "toGMTString",
                fn_val,
                method_desc,
                &mut vm.shapes,
            )?;
        }
    }

    let id = crate::heap::NativeFnId(vm.natives.len() as u32);
    vm.natives.push(crate::vm::NativeCallable::BuiltinCtor {
        ctor: date_ctor,
        prototype: proto,
    });
    let ctor_handle = vm.heap.alloc(HeapObject::NativeFn(id))?;
    let statics: [(&str, i32, crate::vm::BuiltinFn); 3] = [
        ("now", 0, |_vm, _, _| Ok(JsValue::from_f64(now_ms()))),
        ("parse", 1, date_parse),
        ("UTC", 7, date_utc),
    ];
    for (name, len, f) in statics {
        let fn_val = vm.alloc_builtin(f)?;
        if let Some(fh) = fn_val.as_handle() {
            let bag = vm.resolve_prop_target(fh)?;
            let name_val = vm.heap.alloc_string(name)?;
            let _ = vm
                .heap
                .define_property(bag, "name", name_val, meta_desc, &mut vm.shapes)?;
            let _ = vm.heap.define_property(
                bag,
                "length",
                JsValue::from_int(len),
                meta_desc,
                &mut vm.shapes,
            )?;
        }
        vm.set_native_prop(id.0, name, fn_val)?;
    }
    let fixed_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(false, false, false),
    );
    let ctor_bag = vm.resolve_prop_target(ctor_handle)?;
    let _ = vm.heap.define_property(
        ctor_bag,
        "prototype",
        JsValue::from_handle(proto),
        fixed_desc,
        &mut vm.shapes,
    )?;
    let non_enum = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let _ = vm.heap.define_property(
        proto,
        "constructor",
        JsValue::from_handle(ctor_handle),
        non_enum,
        &mut vm.shapes,
    )?;
    if let Some(sym_ctor) = vm.globals.get("Symbol").copied()
        && let Ok(to_prim_sym) = vm.get_property(sym_ctor, "toPrimitive")
    {
        let to_prim_key = vm.to_property_key(to_prim_sym).into_owned();
        let to_prim_fn = vm.alloc_builtin(date_to_primitive)?;
        if let Some(fh) = to_prim_fn.as_handle() {
            let bag = vm.resolve_prop_target(fh)?;
            let name_val = vm.heap.alloc_string("[Symbol.toPrimitive]")?;
            let _ = vm
                .heap
                .define_property(bag, "name", name_val, meta_desc, &mut vm.shapes)?;
            let _ = vm.heap.define_property(
                bag,
                "length",
                JsValue::from_int(1),
                meta_desc,
                &mut vm.shapes,
            )?;
        }
        let _ =
            vm.heap
                .define_property(proto, &to_prim_key, to_prim_fn, meta_desc, &mut vm.shapes)?;
    }
    vm.globals
        .insert("Date".into(), JsValue::from_handle(ctor_handle));
    Ok(())
}

/// Implements `Date.prototype[Symbol.toPrimitive](hint)` (ES2024 §21.4.4.45).
fn date_to_primitive(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let is_obj = this.as_handle().is_some_and(|h| {
        !matches!(
            h.kind(),
            crate::value::HeapKind::String
                | crate::value::HeapKind::Symbol
                | crate::value::HeapKind::BigInt
        )
    });
    if !is_obj {
        return Err(EcmaError::TypeError(
            "Date.prototype[Symbol.toPrimitive] requires that 'this' be an Object".into(),
        ));
    }
    let hint_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let hint = vm
        .heap
        .as_str(hint_val)
        .map(std::borrow::Cow::into_owned)
        .ok_or_else(|| EcmaError::TypeError("Invalid hint for Date[Symbol.toPrimitive]".into()))?;
    let method_names: [&str; 2] = match hint.as_str() {
        "string" | "default" => ["toString", "valueOf"],
        "number" => ["valueOf", "toString"],
        _ => {
            return Err(EcmaError::TypeError(
                "Invalid hint for Date[Symbol.toPrimitive]".into(),
            ));
        }
    };
    for method_name in method_names {
        let method = vm.get_property(this, method_name)?;
        if Vm::is_callable_value(method) {
            let res = vm.call_value(method, this, &[])?;
            if is_primitive_val(res) {
                return Ok(res);
            }
        }
    }
    Err(EcmaError::TypeError(
        "Cannot convert object to primitive value".into(),
    ))
}

/// Converts `val` to a primitive value using the given hint (`"default"`, `"string"`, `"number"`).
fn to_primitive_checked(vm: &mut Vm, val: JsValue, hint: &str) -> EcmaResult<JsValue> {
    if is_primitive_val(val) {
        return Ok(val);
    }
    if let Some(sym_ctor) = vm.globals.get("Symbol").copied()
        && let Ok(to_prim_sym) = vm.get_property(sym_ctor, "toPrimitive")
    {
        let key = vm.to_property_key(to_prim_sym).into_owned();
        let exotic = vm.get_property(val, &key)?;
        if !exotic.is_nullish() {
            if !Vm::is_callable_value(exotic) {
                return Err(EcmaError::TypeError(
                    "Symbol.toPrimitive is not a function".into(),
                ));
            }
            let hint_val = vm.heap.alloc_string(hint)?;
            let res = vm.call_value(exotic, val, &[hint_val])?;
            if is_primitive_val(res) {
                return Ok(res);
            }
            return Err(EcmaError::TypeError(
                "Cannot convert object to primitive value".into(),
            ));
        }
    }
    let method_names: [&str; 2] = if hint == "string" {
        ["toString", "valueOf"]
    } else {
        ["valueOf", "toString"]
    };
    for method_name in method_names {
        let method = vm.get_property(val, method_name)?;
        if Vm::is_callable_value(method) {
            let res = vm.call_value(method, val, &[])?;
            if is_primitive_val(res) {
                return Ok(res);
            }
        }
    }
    Err(EcmaError::TypeError(
        "Cannot convert object to primitive value".into(),
    ))
}

fn date_ctor(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle().filter(|_| !is_primitive_val(this)) else {
        let now = now_ms();
        let text = match (format_date_part(now), format_time_part(now)) {
            (Some(dp), Some(tp)) => format!("{dp} {tp}"),
            _ => "Invalid Date".to_string(),
        };
        return vm.heap.alloc_string(text);
    };
    let ms = match args.len() {
        0 => now_ms(),
        1 => {
            let v = args[0];
            if let Some(vh) = v.as_handle()
                && let Some(d) = vm.heap.host_data::<DateData>(vh)
            {
                time_clip(d.0)
            } else {
                let tv = to_primitive_checked(vm, v, "default")?;
                if let Some(s) = vm.heap.as_str(tv) {
                    parse_date_str(&s)
                } else {
                    time_clip(to_number_checked(vm, tv)?)
                }
            }
        }
        _ => compute_utc_from_args(vm, args)?,
    };
    vm.heap.set_host_data(h, Box::new(DateData(ms)))?;
    Ok(JsValue::from_handle(h))
}

fn compute_utc_from_args(vm: &mut Vm, args: &[JsValue]) -> EcmaResult<f64> {
    let y = to_number_checked(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?;
    let m0 = if let Some(v) = args.get(1) {
        to_number_checked(vm, *v)?
    } else {
        0.0
    };
    let d = if let Some(v) = args.get(2) {
        to_number_checked(vm, *v)?
    } else {
        1.0
    };
    let h = if let Some(v) = args.get(3) {
        to_number_checked(vm, *v)?
    } else {
        0.0
    };
    let min = if let Some(v) = args.get(4) {
        to_number_checked(vm, *v)?
    } else {
        0.0
    };
    let s = if let Some(v) = args.get(5) {
        to_number_checked(vm, *v)?
    } else {
        0.0
    };
    let ms = if let Some(v) = args.get(6) {
        to_number_checked(vm, *v)?
    } else {
        0.0
    };
    if !y.is_finite()
        || !m0.is_finite()
        || !d.is_finite()
        || !h.is_finite()
        || !min.is_finite()
        || !s.is_finite()
        || !ms.is_finite()
    {
        return Ok(f64::NAN);
    }
    let yi = to_int_trunc(y);
    let yr = if (0.0..=99.0).contains(&yi) {
        yi + 1900.0
    } else {
        yi
    };
    Ok(time_clip(make_date(
        make_day(yr, m0, d),
        make_time(h, min, s, ms),
    )))
}

fn date_parse(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let raw = args.first().copied().unwrap_or_else(JsValue::undefined);
    let prim = to_primitive_checked(vm, raw, "string")?;
    if prim
        .as_handle()
        .is_some_and(|h| h.kind() == crate::value::HeapKind::Symbol)
    {
        return Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a string".into(),
        ));
    }
    let s = vm.format_value(prim);
    Ok(JsValue::from_f64(parse_date_str(&s)))
}

fn date_utc(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if args.is_empty() {
        return Ok(JsValue::from_f64(f64::NAN));
    }
    let ms = compute_utc_from_args(vm, args)?;
    Ok(JsValue::from_f64(ms))
}

fn get_ms(vm: &Vm, this: JsValue) -> EcmaResult<(Handle, f64)> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Date receiver".into()));
    };
    let Some(d) = vm.heap.host_data::<DateData>(h) else {
        return Err(EcmaError::TypeError("Expected Date receiver".into()));
    };
    Ok((h, d.0))
}

fn date_get_time(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, ms) = get_ms(vm, this)?;
    Ok(JsValue::from_f64(ms))
}

fn date_set_time(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, _) = get_ms(vm, this)?;
    let ms = time_clip(to_number_checked(
        vm,
        args.first().copied().unwrap_or_else(JsValue::undefined),
    )?);
    if let Some(d) = vm.heap.host_data_mut::<DateData>(h) {
        d.0 = ms;
    }
    Ok(JsValue::from_f64(ms))
}

fn date_get_tz_offset(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, ms) = get_ms(vm, this)?;
    if ms.is_nan() {
        return Ok(JsValue::from_f64(f64::NAN));
    }
    Ok(JsValue::from_int(0))
}

fn date_to_iso_string(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, ms) = get_ms(vm, this)?;
    let text = format_iso(ms).ok_or_else(|| EcmaError::RangeError("Invalid time value".into()))?;
    vm.heap.alloc_string(text)
}

/// Implements `Date.prototype.toTemporalInstant()` (ES2026 / Temporal proposal).
fn date_to_temporal_instant(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, ms) = get_ms(vm, this)?;
    let t = time_clip(ms);
    if !t.is_finite() {
        return Err(EcmaError::RangeError("Invalid time value".into()));
    }
    let epoch_ns = (t as i128) * 1_000_000;
    let instant_proto = vm
        .globals
        .get("Temporal")
        .copied()
        .and_then(|obj| vm.get_property(obj, "Instant").ok())
        .and_then(|ctor| vm.get_property(ctor, "prototype").ok())
        .and_then(|proto| proto.as_handle())
        .or(vm.object_proto);
    let h = vm.heap.alloc_object(instant_proto)?;
    vm.heap.set_host_data(
        h,
        Box::new(crate::builtins::temporal::TemporalInstantData { epoch_ns }),
    )?;
    Ok(JsValue::from_handle(h))
}

/// Implements `Date.prototype.toJSON(key)` (ES2024 §21.4.4.37).
fn date_to_json(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if this.is_nullish() {
        return Err(EcmaError::TypeError(
            "Date.prototype.toJSON called on null or undefined".into(),
        ));
    }
    let tv = to_primitive_checked(vm, this, "number")?;
    if tv.as_number().is_some_and(|n| !n.is_finite()) {
        return Ok(JsValue::null());
    }
    let method = vm.get_property(this, "toISOString")?;
    if !Vm::is_callable_value(method) {
        return Err(EcmaError::TypeError("toISOString is not a function".into()));
    }
    vm.call_value(method, this, &[])
}

fn format_date_part(ms: f64) -> Option<String> {
    let (y, m0, d, wd, _, _, _, _) = decompose_utc(ms)?;
    let dow = DAY_NAMES.get(wd as usize).copied().unwrap_or("");
    let mon = MONTH_NAMES.get(m0 as usize).copied().unwrap_or("");
    Some(format!("{dow} {mon} {d:02} {}", format_year(y)))
}

fn format_time_part(ms: f64) -> Option<String> {
    let (_, _, _, _, h, min, s, _) = decompose_utc(ms)?;
    Some(format!(
        "{h:02}:{min:02}:{s:02} GMT+0000 (Coordinated Universal Time)"
    ))
}

fn date_to_string(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, ms) = get_ms(vm, this)?;
    let text = match (format_date_part(ms), format_time_part(ms)) {
        (Some(dp), Some(tp)) => format!("{dp} {tp}"),
        _ => "Invalid Date".to_string(),
    };
    vm.heap.alloc_string(text)
}

fn date_to_date_string(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, ms) = get_ms(vm, this)?;
    let text = format_date_part(ms).unwrap_or_else(|| "Invalid Date".to_string());
    vm.heap.alloc_string(text)
}

fn date_to_time_string(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, ms) = get_ms(vm, this)?;
    let text = format_time_part(ms).unwrap_or_else(|| "Invalid Date".to_string());
    vm.heap.alloc_string(text)
}

fn date_to_locale_string(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    date_to_locale_string_impl(vm, this, args, "all")
}

fn date_to_locale_date_string(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    date_to_locale_string_impl(vm, this, args, "date")
}

fn date_to_locale_time_string(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    date_to_locale_string_impl(vm, this, args, "time")
}

fn date_to_locale_string_impl(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
    default_kind: &str,
) -> EcmaResult<JsValue> {
    let (_, ms) = get_ms(vm, this)?;
    if ms.is_nan() {
        return vm.heap.alloc_string("Invalid Date".to_string());
    }
    let Some(intl) = vm.globals.get("Intl").copied() else {
        return match default_kind {
            "date" => date_to_date_string(vm, this, args),
            "time" => date_to_time_string(vm, this, args),
            _ => date_to_string(vm, this, args),
        };
    };
    let locales = args.first().copied().unwrap_or(JsValue::undefined());
    let options = args.get(1).copied().unwrap_or(JsValue::undefined());
    let options = to_date_time_options(vm, options, default_kind)?;
    let dtf_ctor = vm.get_property(intl, "DateTimeFormat")?;
    let dtf = vm.exec_new_with_target(dtf_ctor, &[locales, options], None)?;
    let format_fn = vm.get_property(dtf, "format")?;
    vm.call_value(format_fn, dtf, &[this])
}

/// Implements ECMA-402 `ToDateTimeOptions(options, required, defaults)`.
/// `default_kind`: `"all"` = any/all, `"date"` = date/date, `"time"` = time/time.
fn to_date_time_options(vm: &mut Vm, options: JsValue, default_kind: &str) -> EcmaResult<JsValue> {
    if options.is_null() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let (opts_handle, check_existing) = if options.is_undefined() {
        (vm.heap.alloc_object(None)?, false)
    } else {
        let proto = options.as_handle().filter(|h| {
            !matches!(
                h.kind(),
                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
            )
        });
        (vm.heap.alloc_object(proto)?, proto.is_some())
    };
    let opts_val = JsValue::from_handle(opts_handle);
    let (required_date, required_time, default_date, default_time) = match default_kind {
        "date" => (true, false, true, false),
        "time" => (false, true, false, true),
        _ => (true, true, true, true),
    };
    let mut need_defaults = true;
    if check_existing {
        if required_date {
            for prop in ["weekday", "year", "month", "day"] {
                if !vm.get_property(opts_val, prop)?.is_undefined() {
                    need_defaults = false;
                }
            }
        }
        if required_time {
            for prop in [
                "dayPeriod",
                "hour",
                "minute",
                "second",
                "fractionalSecondDigits",
            ] {
                if !vm.get_property(opts_val, prop)?.is_undefined() {
                    need_defaults = false;
                }
            }
        }
        let date_style = vm.get_property(opts_val, "dateStyle")?;
        let time_style = vm.get_property(opts_val, "timeStyle")?;
        if !date_style.is_undefined() || !time_style.is_undefined() {
            need_defaults = false;
        }
    }
    if need_defaults {
        let numeric = vm.heap.alloc_string("numeric")?;
        let data_desc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(true, true, true),
        );
        if default_date {
            for prop in ["year", "month", "day"] {
                let _ = vm.heap.define_property(
                    opts_handle,
                    prop,
                    numeric,
                    data_desc,
                    &mut vm.shapes,
                )?;
            }
        }
        if default_time {
            for prop in ["hour", "minute", "second"] {
                let _ = vm.heap.define_property(
                    opts_handle,
                    prop,
                    numeric,
                    data_desc,
                    &mut vm.shapes,
                )?;
            }
        }
    }
    Ok(opts_val)
}

fn date_to_utc_string(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, ms) = get_ms(vm, this)?;
    let text = match decompose_utc(ms) {
        Some((y, m0, d, wd, h, min, s, _)) => {
            let dow = DAY_NAMES.get(wd as usize).copied().unwrap_or("");
            let mon = MONTH_NAMES.get(m0 as usize).copied().unwrap_or("");
            format!(
                "{dow}, {d:02} {mon} {} {h:02}:{min:02}:{s:02} GMT",
                format_year(y)
            )
        }
        None => "Invalid Date".to_string(),
    };
    vm.heap.alloc_string(text)
}

fn get_part(vm: &mut Vm, this: JsValue, field: u8) -> EcmaResult<JsValue> {
    let (_, ms) = get_ms(vm, this)?;
    let Some((y, m0, d, wd, h, min, s, millis)) = decompose_utc(ms) else {
        return Ok(JsValue::from_f64(f64::NAN));
    };
    let val = match field {
        0 => y,
        1 => m0,
        2 => d,
        3 => wd,
        4 => h,
        5 => min,
        6 => s,
        _ => millis,
    };
    Ok(Vm::number_to_value(val as f64))
}

fn set_part(vm: &mut Vm, this: JsValue, args: &[JsValue], field: u8) -> EcmaResult<JsValue> {
    let (handle, ms) = get_ms(vm, this)?;
    let v = to_number_checked(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?;
    let max_args: usize = match field {
        0 | 5 => 3,
        1 | 6 => 2,
        4 => 4,
        _ => 1,
    };
    let mut extra = [f64::NAN; 3];
    let extra_count = args.len().min(max_args).saturating_sub(1);
    for (i, slot) in extra.iter_mut().take(extra_count).enumerate() {
        *slot = to_number_checked(vm, args[i + 1])?;
    }
    if ms.is_nan() && field != 0 {
        return Ok(JsValue::from_f64(f64::NAN));
    }
    if !v.is_finite() || extra.iter().take(extra_count).any(|x| !x.is_finite()) {
        if let Some(d) = vm.heap.host_data_mut::<DateData>(handle) {
            d.0 = f64::NAN;
        }
        return Ok(JsValue::from_f64(f64::NAN));
    }
    let (mut y, mut m0, mut d, _, mut h, mut min, mut s, mut millis) =
        decompose_utc(ms).unwrap_or((1970, 0, 1, 4, 0, 0, 0, 0));
    let iv = v as i64;
    match field {
        0 => {
            y = iv;
            if extra_count >= 1 {
                m0 = extra[0] as i64;
            }
            if extra_count >= 2 {
                d = extra[1] as i64;
            }
        }
        1 => {
            m0 = iv;
            if extra_count >= 1 {
                d = extra[0] as i64;
            }
        }
        2 => d = iv,
        4 => {
            h = iv;
            if extra_count >= 1 {
                min = extra[0] as i64;
            }
            if extra_count >= 2 {
                s = extra[1] as i64;
            }
            if extra_count >= 3 {
                millis = extra[2] as i64;
            }
        }
        5 => {
            min = iv;
            if extra_count >= 1 {
                s = extra[0] as i64;
            }
            if extra_count >= 2 {
                millis = extra[1] as i64;
            }
        }
        6 => {
            s = iv;
            if extra_count >= 1 {
                millis = extra[0] as i64;
            }
        }
        _ => millis = iv,
    }
    let next = make_utc_ms(y, m0, d, h, min, s, millis);
    if let Some(dd) = vm.heap.host_data_mut::<DateData>(handle) {
        dd.0 = next;
    }
    Ok(JsValue::from_f64(next))
}

fn to_number_checked(vm: &mut Vm, val: JsValue) -> EcmaResult<f64> {
    let prim = to_primitive_checked(vm, val, "number")?;
    let Some(h) = prim.as_handle() else {
        return Ok(vm.to_number(prim));
    };
    match h.kind() {
        crate::value::HeapKind::Symbol => Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a number".into(),
        )),
        crate::value::HeapKind::BigInt => Err(EcmaError::TypeError(
            "Cannot convert a BigInt value to a number".into(),
        )),
        _ => Ok(vm.to_number(prim)),
    }
}

fn date_get_year(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, ms) = get_ms(vm, this)?;
    let Some((y, ..)) = decompose_utc(ms) else {
        return Ok(JsValue::from_f64(f64::NAN));
    };
    Ok(Vm::number_to_value((y - 1900) as f64))
}

fn date_set_year(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (handle, ms) = get_ms(vm, this)?;
    let y = to_number_checked(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?;
    if y.is_nan() {
        if let Some(d) = vm.heap.host_data_mut::<DateData>(handle) {
            d.0 = f64::NAN;
        }
        return Ok(JsValue::from_f64(f64::NAN));
    }
    let yi = y.trunc();
    let yyyy = if (0.0..=99.0).contains(&yi) {
        yi + 1900.0
    } else {
        yi
    };
    if !yyyy.is_finite() {
        if let Some(d) = vm.heap.host_data_mut::<DateData>(handle) {
            d.0 = f64::NAN;
        }
        return Ok(JsValue::from_f64(f64::NAN));
    }
    let (_, m0, d, _, h, min, s, millis) = decompose_utc(ms).unwrap_or((1970, 0, 1, 4, 0, 0, 0, 0));
    let next = make_utc_ms(yyyy as i64, m0, d, h, min, s, millis);
    if let Some(dd) = vm.heap.host_data_mut::<DateData>(handle) {
        dd.0 = next;
    }
    Ok(JsValue::from_f64(next))
}
