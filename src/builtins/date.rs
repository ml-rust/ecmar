//! Full ECMAScript `Date` constructor, static methods, and UTC/local accessors.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{EcmaError, EcmaResult};
use crate::heap::HeapObject;
use crate::property::HostData;
use crate::value::{Handle, JsValue};
use crate::vm::Vm;

/// Milliseconds per calendar day.
const MS_PER_DAY: i64 = 86_400_000;
/// Milliseconds per hour.
const MS_PER_HOUR: i64 = 3_600_000;
/// Milliseconds per minute.
const MS_PER_MINUTE: i64 = 60_000;
/// Milliseconds per second.
const MS_PER_SECOND: i64 = 1_000;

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

#[allow(clippy::too_many_arguments)]
fn make_utc_ms(y: i64, m0: i64, d: i64, h: i64, min: i64, s: i64, ms: i64) -> f64 {
    let year = if (0..=99).contains(&y) { y + 1900 } else { y };
    let adj_year = year + m0.div_euclid(12);
    let adj_month = m0.rem_euclid(12) + 1;
    let days = days_from_civil(adj_year, adj_month, 1) + (d - 1);
    let total = days
        .saturating_mul(MS_PER_DAY)
        .saturating_add(h.saturating_mul(MS_PER_HOUR))
        .saturating_add(min.saturating_mul(MS_PER_MINUTE))
        .saturating_add(s.saturating_mul(MS_PER_SECOND))
        .saturating_add(ms);
    total as f64
}

fn format_iso(ms: f64) -> Option<String> {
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

/// Parses an ISO-8601 date/time string into UTC epoch milliseconds (or `NaN` on invalid input).
pub(crate) fn parse_date_str(raw: &str) -> f64 {
    let s = raw.trim();
    if s.is_empty() {
        return f64::NAN;
    }
    let (date_part, time_part) = match s.find(['T', 't', ' ']) {
        Some(idx) => (&s[..idx], Some(&s[idx + 1..])),
        None => (s, None),
    };
    let date_fields: Vec<&str> = date_part.split('-').collect();
    let Ok(year) = date_fields[0].parse::<i64>() else {
        return f64::NAN;
    };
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
        let parts: Vec<&str> = clock.split(':').collect();
        if let Some(h) = parts.first() {
            match h.parse::<i64>() {
                Ok(v) => hour = v,
                Err(_) => return f64::NAN,
            }
        }
        if let Some(m) = parts.get(1) {
            match m.parse::<i64>() {
                Ok(v) => min = v,
                Err(_) => return f64::NAN,
            }
        }
        if let Some(sec_str) = parts.get(2) {
            let mut sp = sec_str.split('.');
            if let Some(si) = sp.next() {
                match si.parse::<i64>() {
                    Ok(v) => sec = v,
                    Err(_) => return f64::NAN,
                }
            }
            if let Some(frac) = sp.next() {
                let padded = format!("{frac:0<3}");
                if let Ok(v) = padded[..3].parse::<i64>() {
                    ms = v;
                }
            }
        }
        if let Some(tz_s) = tz {
            let sign = if tz_s.starts_with('-') { -1i64 } else { 1i64 };
            let body = &tz_s[1..];
            let tp_parts: Vec<&str> = body.split(':').collect();
            let th = tp_parts
                .first()
                .and_then(|v| v.parse::<i64>().ok())
                .unwrap_or(0);
            let tm = tp_parts
                .get(1)
                .and_then(|v| v.parse::<i64>().ok())
                .unwrap_or(0);
            offset_ms = sign * (th * MS_PER_HOUR + tm * MS_PER_MINUTE);
        }
    }
    make_utc_ms(year, month1 - 1, day, hour, min, sec, ms) - offset_ms as f64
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

    let methods: [(&str, crate::vm::BuiltinFn); 34] = [
        ("getTime", date_get_time),
        ("valueOf", date_get_time),
        ("setTime", date_set_time),
        ("getTimezoneOffset", date_get_tz_offset),
        ("toISOString", date_to_iso_string),
        ("toJSON", date_to_iso_string),
        ("toString", date_to_iso_string),
        ("getUTCFullYear", |vm, t, _| get_part(vm, t, 0)),
        ("getUTCMonth", |vm, t, _| get_part(vm, t, 1)),
        ("getUTCDate", |vm, t, _| get_part(vm, t, 2)),
        ("getUTCDay", |vm, t, _| get_part(vm, t, 3)),
        ("getUTCHours", |vm, t, _| get_part(vm, t, 4)),
        ("getUTCMinutes", |vm, t, _| get_part(vm, t, 5)),
        ("getUTCSeconds", |vm, t, _| get_part(vm, t, 6)),
        ("getUTCMilliseconds", |vm, t, _| get_part(vm, t, 7)),
        ("getFullYear", |vm, t, _| get_part(vm, t, 0)),
        ("getMonth", |vm, t, _| get_part(vm, t, 1)),
        ("getDate", |vm, t, _| get_part(vm, t, 2)),
        ("getDay", |vm, t, _| get_part(vm, t, 3)),
        ("getHours", |vm, t, _| get_part(vm, t, 4)),
        ("getMinutes", |vm, t, _| get_part(vm, t, 5)),
        ("getSeconds", |vm, t, _| get_part(vm, t, 6)),
        ("getMilliseconds", |vm, t, _| get_part(vm, t, 7)),
        ("setUTCFullYear", |vm, t, a| set_part(vm, t, a, 0)),
        ("setUTCMonth", |vm, t, a| set_part(vm, t, a, 1)),
        ("setUTCDate", |vm, t, a| set_part(vm, t, a, 2)),
        ("setUTCHours", |vm, t, a| set_part(vm, t, a, 4)),
        ("setUTCMinutes", |vm, t, a| set_part(vm, t, a, 5)),
        ("setUTCSeconds", |vm, t, a| set_part(vm, t, a, 6)),
        ("setUTCMilliseconds", |vm, t, a| set_part(vm, t, a, 7)),
        ("setFullYear", |vm, t, a| set_part(vm, t, a, 0)),
        ("setMonth", |vm, t, a| set_part(vm, t, a, 1)),
        ("setDate", |vm, t, a| set_part(vm, t, a, 2)),
        ("setHours", |vm, t, a| set_part(vm, t, a, 4)),
    ];
    for (name, f) in methods {
        let val = vm.alloc_builtin(f)?;
        let _ = vm.heap.set_property(proto, name, val, &mut vm.shapes)?;
    }
    let set_min = vm.alloc_builtin(|vm, t, a| set_part(vm, t, a, 5))?;
    let set_sec = vm.alloc_builtin(|vm, t, a| set_part(vm, t, a, 6))?;
    let set_ms = vm.alloc_builtin(|vm, t, a| set_part(vm, t, a, 7))?;
    let _ = vm
        .heap
        .set_property(proto, "setMinutes", set_min, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(proto, "setSeconds", set_sec, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(proto, "setMilliseconds", set_ms, &mut vm.shapes)?;

    let id = crate::heap::NativeFnId(vm.natives.len() as u32);
    vm.natives.push(crate::vm::NativeCallable::HostCtor {
        ctor: Box::new(date_ctor),
        prototype: proto,
    });
    let ctor_handle = vm.heap.alloc(HeapObject::NativeFn(id))?;
    let now_fn = vm.alloc_builtin(|_vm, _, _| Ok(JsValue::from_f64(now_ms())))?;
    let parse_fn = vm.alloc_builtin(date_parse)?;
    let utc_fn = vm.alloc_builtin(date_utc)?;
    vm.set_native_prop(id.0, "now", now_fn)?;
    vm.set_native_prop(id.0, "parse", parse_fn)?;
    vm.set_native_prop(id.0, "UTC", utc_fn)?;
    vm.set_native_prop(id.0, "prototype", JsValue::from_handle(proto))?;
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
    vm.globals
        .insert("Date".into(), JsValue::from_handle(ctor_handle));
    Ok(())
}

fn date_ctor(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let ms = match args.len() {
        0 => now_ms(),
        1 => {
            let v = args[0];
            if let Some(s) = vm.heap.as_str(v) {
                parse_date_str(&s)
            } else {
                vm.to_number(v).trunc()
            }
        }
        _ => compute_utc_from_args(vm, args),
    };
    let h = if let Some(th) = this.as_handle() {
        th
    } else {
        vm.heap.alloc_object(vm.date_proto)?
    };
    vm.heap.set_host_data(h, Box::new(DateData(ms)))?;
    Ok(JsValue::from_handle(h))
}

fn compute_utc_from_args(vm: &Vm, args: &[JsValue]) -> f64 {
    let y = vm.to_number(args.first().copied().unwrap_or_else(JsValue::undefined));
    let m0 = vm.to_number(args.get(1).copied().unwrap_or_else(JsValue::undefined));
    if !y.is_finite() || !m0.is_finite() {
        return f64::NAN;
    }
    let d = args.get(2).map(|v| vm.to_number(*v)).unwrap_or(1.0);
    let h = args.get(3).map(|v| vm.to_number(*v)).unwrap_or(0.0);
    let min = args.get(4).map(|v| vm.to_number(*v)).unwrap_or(0.0);
    let s = args.get(5).map(|v| vm.to_number(*v)).unwrap_or(0.0);
    let ms = args.get(6).map(|v| vm.to_number(*v)).unwrap_or(0.0);
    if !d.is_finite() || !h.is_finite() || !min.is_finite() || !s.is_finite() || !ms.is_finite() {
        return f64::NAN;
    }
    make_utc_ms(
        y as i64, m0 as i64, d as i64, h as i64, min as i64, s as i64, ms as i64,
    )
}

fn date_parse(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let s = vm.format_value(args.first().copied().unwrap_or_else(JsValue::undefined));
    Ok(JsValue::from_f64(parse_date_str(&s)))
}

fn date_utc(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if args.is_empty() {
        return Ok(JsValue::from_f64(f64::NAN));
    }
    Ok(JsValue::from_f64(compute_utc_from_args(vm, args)))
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
    let ms = vm
        .to_number(args.first().copied().unwrap_or_else(JsValue::undefined))
        .trunc();
    if let Some(d) = vm.heap.host_data_mut::<DateData>(h) {
        d.0 = ms;
    }
    Ok(JsValue::from_f64(ms))
}

fn date_get_tz_offset(_vm: &mut Vm, _this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    Ok(JsValue::from_int(0))
}

fn date_to_iso_string(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, ms) = get_ms(vm, this)?;
    let text = format_iso(ms).ok_or_else(|| EcmaError::RangeError("Invalid time value".into()))?;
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
    let v = vm.to_number(args.first().copied().unwrap_or_else(JsValue::undefined));
    if !v.is_finite() {
        if let Some(d) = vm.heap.host_data_mut::<DateData>(handle) {
            d.0 = f64::NAN;
        }
        return Ok(JsValue::from_f64(f64::NAN));
    }
    let (mut y, mut m0, mut d, _, mut h, mut min, mut s, mut millis) =
        decompose_utc(ms).unwrap_or((1970, 0, 1, 4, 0, 0, 0, 0));
    let iv = v as i64;
    match field {
        0 => y = iv,
        1 => m0 = iv,
        2 => d = iv,
        4 => h = iv,
        5 => min = iv,
        6 => s = iv,
        _ => millis = iv,
    }
    let next = make_utc_ms(y, m0, d, h, min, s, millis);
    if let Some(dd) = vm.heap.host_data_mut::<DateData>(handle) {
        dd.0 = next;
    }
    Ok(JsValue::from_f64(next))
}
