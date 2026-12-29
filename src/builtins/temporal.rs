//! TC39 `Temporal` namespace object and Phase 1 built-in types.
//!
//! Provides pure-Rust ISO 8601 proleptic Gregorian calendar math and installs:
//! - `Temporal.Now`
//! - `Temporal.Instant`
//! - `Temporal.Duration`
//! - `Temporal.PlainDate`
//! - `Temporal.PlainTime`
//! - `Temporal.PlainDateTime`
//! - `Temporal.PlainYearMonth`
//! - `Temporal.PlainMonthDay`
//! - `Temporal.ZonedDateTime`

use std::any::Any;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{EcmaError, EcmaResult};
use crate::heap::HeapObject;
use crate::property::{HostData, PropertyAttributes, PropertyDescriptor};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::{BuiltinFn, NativeCallable, Vm};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Nanoseconds per microsecond.
const NS_PER_US: i128 = 1_000;
/// Nanoseconds per millisecond.
const NS_PER_MS: i128 = 1_000_000;
/// Nanoseconds per second.
const NS_PER_SEC: i128 = 1_000_000_000;
/// Nanoseconds per minute.
const NS_PER_MIN: i128 = 60 * NS_PER_SEC;
/// Nanoseconds per hour.
const NS_PER_HOUR: i128 = 3_600 * NS_PER_SEC;
/// Nanoseconds per standard 24-hour day.
const NS_PER_DAY: i128 = 86_400 * NS_PER_SEC;
/// Maximum valid `Temporal.Instant` epochNanoseconds magnitude (`±8.64e21`).
const MAX_INSTANT_NS: i128 = 8_640_000_000_000_000_000_000;
/// Minimum valid ISO epoch day (`-271821-04-19`).
const MIN_EPOCH_DAY: i64 = -100_000_001;
/// Maximum valid ISO epoch day (`+275760-09-13`).
const MAX_EPOCH_DAY: i64 = 100_000_000;
/// Default calendar identifier.
const ISO_CALENDAR: &str = "iso8601";
/// Default time zone identifier (UTC).
const UTC_TZ: &str = "UTC";

// ---------------------------------------------------------------------------
// HostData types
// ---------------------------------------------------------------------------

/// Internal slot data for `Temporal.Instant`.
pub(crate) struct TemporalInstantData {
    /// Nanoseconds since Unix epoch (`1970-01-01T00:00:00Z`).
    pub(crate) epoch_ns: i128,
}

impl HostData for TemporalInstantData {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Internal slot data for `Temporal.Duration`.
#[derive(Clone, Copy, Default)]
pub(crate) struct TemporalDurationData {
    /// Years component.
    pub(crate) years: f64,
    /// Months component.
    pub(crate) months: f64,
    /// Weeks component.
    pub(crate) weeks: f64,
    /// Days component.
    pub(crate) days: f64,
    /// Hours component.
    pub(crate) hours: f64,
    /// Minutes component.
    pub(crate) minutes: f64,
    /// Seconds component.
    pub(crate) seconds: f64,
    /// Milliseconds component.
    pub(crate) milliseconds: f64,
    /// Microseconds component.
    pub(crate) microseconds: f64,
    /// Nanoseconds component.
    pub(crate) nanoseconds: f64,
}

impl HostData for TemporalDurationData {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Internal slot data for `Temporal.PlainDate`.
#[derive(Clone)]
pub(crate) struct TemporalPlainDateData {
    /// ISO year.
    pub(crate) year: i32,
    /// ISO month (`1..=12`).
    pub(crate) month: u8,
    /// ISO day (`1..=31`).
    pub(crate) day: u8,
    /// Calendar identifier (e.g. `"iso8601"`).
    pub(crate) calendar: String,
}

impl HostData for TemporalPlainDateData {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Internal slot data for `Temporal.PlainTime`.
#[derive(Clone, Copy, Default)]
pub(crate) struct TemporalPlainTimeData {
    /// Hour (`0..=23`).
    pub(crate) hour: u8,
    /// Minute (`0..=59`).
    pub(crate) minute: u8,
    /// Second (`0..=59`).
    pub(crate) second: u8,
    /// Millisecond (`0..=999`).
    pub(crate) millisecond: u16,
    /// Microsecond (`0..=999`).
    pub(crate) microsecond: u16,
    /// Nanosecond (`0..=999`).
    pub(crate) nanosecond: u16,
}

impl HostData for TemporalPlainTimeData {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Internal slot data for `Temporal.PlainDateTime`.
#[derive(Clone)]
pub(crate) struct TemporalPlainDateTimeData {
    /// Date component.
    pub(crate) date: TemporalPlainDateData,
    /// Time component.
    pub(crate) time: TemporalPlainTimeData,
}

impl HostData for TemporalPlainDateTimeData {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Internal slot data for `Temporal.PlainYearMonth`.
#[derive(Clone)]
pub(crate) struct TemporalPlainYearMonthData {
    /// ISO year.
    pub(crate) year: i32,
    /// ISO month (`1..=12`).
    pub(crate) month: u8,
    /// Reference ISO day (`1..=31`).
    #[allow(dead_code)]
    pub(crate) ref_day: u8,
    /// Calendar identifier.
    pub(crate) calendar: String,
}

impl HostData for TemporalPlainYearMonthData {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Internal slot data for `Temporal.PlainMonthDay`.
#[derive(Clone)]
pub(crate) struct TemporalPlainMonthDayData {
    /// ISO month (`1..=12`).
    pub(crate) month: u8,
    /// ISO day (`1..=31`).
    pub(crate) day: u8,
    /// Reference ISO year.
    pub(crate) ref_year: i32,
    /// Calendar identifier.
    pub(crate) calendar: String,
}

impl HostData for TemporalPlainMonthDayData {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Internal slot data for `Temporal.ZonedDateTime`.
#[derive(Clone)]
pub(crate) struct TemporalZonedDateTimeData {
    /// Nanoseconds since Unix epoch (`1970-01-01T00:00:00Z`).
    pub(crate) epoch_ns: i128,
    /// Time zone identifier (e.g. `"UTC"` or `"+05:30"`).
    pub(crate) time_zone: String,
    /// Calendar identifier.
    pub(crate) calendar: String,
}

impl HostData for TemporalZonedDateTimeData {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust ISO 8601 proleptic Gregorian calendar math
// ---------------------------------------------------------------------------

/// Returns `true` if `year` is a leap year in the proleptic Gregorian calendar.
fn is_leap_year(year: i32) -> bool {
    let y = i64::from(year);
    (y.rem_euclid(4) == 0 && y.rem_euclid(100) != 0) || y.rem_euclid(400) == 0
}

/// Returns the number of days in `month` (`1..=12`) for `year`.
fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Returns the number of days in `year` (`365` or `366`).
fn days_in_year(year: i32) -> u16 {
    if is_leap_year(year) { 366 } else { 365 }
}

/// Converts `(year, month 1..=12, day 1..=31)` to days since `1970-01-01`.
/// Uses Howard Hinnant's exact civil-to-days algorithm (O(1), handles negative years).
fn epoch_days_from_ymd(year: i32, month: u8, day: u8) -> i64 {
    let y = i64::from(year) - i64::from(month <= 2);
    let m = i64::from(month);
    let d = i64::from(day);
    let era = y.div_euclid(400);
    let yoe = y - era * 400; // [0, 399]
    let mp = m + if m > 2 { -3 } else { 9 }; // [0, 11]
    let doy = (153 * mp + 2) / 5 + d - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146_097 + doe - 719_468
}

/// Converts days since `1970-01-01` to `(year, month 1..=12, day 1..=31)`.
/// Uses Howard Hinnant's exact days-to-civil algorithm (O(1), handles negative years).
fn ymd_from_epoch_days(days: i64) -> (i32, u8, u8) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = mp + if mp < 10 { 3 } else { -9 }; // [1, 12]
    let year = y + i64::from(m <= 2);
    (year as i32, m as u8, d as u8)
}

/// Returns the ISO 8601 day of week (`1 = Monday ..= 7 = Sunday`).
fn day_of_week(year: i32, month: u8, day: u8) -> u8 {
    let days = epoch_days_from_ymd(year, month, day);
    // 1970-01-01 was Thursday (4).
    ((days + 3).rem_euclid(7) + 1) as u8
}

/// Returns the 1-based ordinal day of the year (`1..=366`).
fn day_of_year(year: i32, month: u8, day: u8) -> u16 {
    let mut sum = u16::from(day);
    for m in 1..month {
        sum += u16::from(days_in_month(year, m));
    }
    sum
}

/// Returns the ISO 8601 week-based `(week_of_year 1..=53, year_of_week)`.
fn iso_week_of_year(year: i32, month: u8, day: u8) -> (u8, i32) {
    let doy = i32::from(day_of_year(year, month, day));
    let dow = i32::from(day_of_week(year, month, day));
    let mut w = (doy - dow + 10) / 7;
    if w < 1 {
        let prev_year = year - 1;
        let dec31_dow = i32::from(day_of_week(prev_year, 12, 31));
        let prev_weeks = if dec31_dow == 4 || (is_leap_year(prev_year) && dec31_dow == 5) {
            53
        } else {
            52
        };
        (prev_weeks, prev_year)
    } else if w == 53 {
        let dec31_dow = i32::from(day_of_week(year, 12, 31));
        if dec31_dow == 4 || (is_leap_year(year) && dec31_dow == 5) {
            (53, year)
        } else {
            w = 1;
            (w as u8, year + 1)
        }
    } else {
        (w as u8, year)
    }
}

/// Validates calendar month/day fields without checking `MIN_EPOCH_DAY..=MAX_EPOCH_DAY`.
fn validate_iso_date_fields(year: i32, month: u8, day: u8) -> EcmaResult<()> {
    if !(1..=12).contains(&month) {
        return Err(EcmaError::RangeError(format!("Invalid month: {month}")));
    }
    let max_d = days_in_month(year, month);
    if day < 1 || day > max_d {
        return Err(EcmaError::RangeError(format!(
            "Invalid day {day} for {year}-{month:02}"
        )));
    }
    Ok(())
}

/// Returns `Ok(())` if `(year, month, day)` is a valid ISO calendar date within Temporal bounds.
fn validate_iso_date(year: i32, month: u8, day: u8) -> EcmaResult<()> {
    validate_iso_date_fields(year, month, day)?;
    let ep = epoch_days_from_ymd(year, month, day);
    if !(MIN_EPOCH_DAY..=MAX_EPOCH_DAY).contains(&ep) {
        return Err(EcmaError::RangeError("ISO date out of range".into()));
    }
    Ok(())
}

/// Returns `Ok(())` if `(year, month, ref_day)` is valid per `ISOYearMonthWithinLimits`.
fn validate_iso_year_month(year: i32, month: u8, ref_day: u8) -> EcmaResult<()> {
    validate_iso_date_fields(year, month, ref_day)?;
    if (year, month) < (-271821, 4) || (year, month) > (275760, 9) {
        return Err(EcmaError::RangeError(
            "PlainYearMonth out of representable range".into(),
        ));
    }
    Ok(())
}

/// Validates ISO time fields.
fn validate_iso_time(t: &TemporalPlainTimeData) -> EcmaResult<()> {
    if t.hour > 23 {
        return Err(EcmaError::RangeError(format!("Invalid hour: {}", t.hour)));
    }
    if t.minute > 59 {
        return Err(EcmaError::RangeError(format!(
            "Invalid minute: {}",
            t.minute
        )));
    }
    if t.second > 59 {
        return Err(EcmaError::RangeError(format!(
            "Invalid second: {}",
            t.second
        )));
    }
    if t.millisecond > 999 {
        return Err(EcmaError::RangeError(format!(
            "Invalid millisecond: {}",
            t.millisecond
        )));
    }
    if t.microsecond > 999 {
        return Err(EcmaError::RangeError(format!(
            "Invalid microsecond: {}",
            t.microsecond
        )));
    }
    if t.nanosecond > 999 {
        return Err(EcmaError::RangeError(format!(
            "Invalid nanosecond: {}",
            t.nanosecond
        )));
    }
    Ok(())
}

/// Converts a `TemporalPlainTimeData` to nanoseconds since midnight (`0..NS_PER_DAY`).
fn time_to_ns(t: &TemporalPlainTimeData) -> i128 {
    i128::from(t.hour) * NS_PER_HOUR
        + i128::from(t.minute) * NS_PER_MIN
        + i128::from(t.second) * NS_PER_SEC
        + i128::from(t.millisecond) * NS_PER_MS
        + i128::from(t.microsecond) * NS_PER_US
        + i128::from(t.nanosecond)
}

/// Converts nanoseconds since midnight (wrapped modulo `NS_PER_DAY`) into `TemporalPlainTimeData`.
fn ns_to_time(ns: i128) -> TemporalPlainTimeData {
    let mut rem = ns.rem_euclid(NS_PER_DAY);
    let hour = (rem / NS_PER_HOUR) as u8;
    rem %= NS_PER_HOUR;
    let minute = (rem / NS_PER_MIN) as u8;
    rem %= NS_PER_MIN;
    let second = (rem / NS_PER_SEC) as u8;
    rem %= NS_PER_SEC;
    let millisecond = (rem / NS_PER_MS) as u16;
    rem %= NS_PER_MS;
    let microsecond = (rem / NS_PER_US) as u16;
    let nanosecond = (rem % NS_PER_US) as u16;
    TemporalPlainTimeData {
        hour,
        minute,
        second,
        millisecond,
        microsecond,
        nanosecond,
    }
}

/// Combines date and time into epoch nanoseconds without clamping to Instant bounds.
fn ymd_time_to_ns_unchecked(
    date: &TemporalPlainDateData,
    time: &TemporalPlainTimeData,
) -> EcmaResult<i128> {
    let days = i128::from(epoch_days_from_ymd(date.year, date.month, date.day));
    days.checked_mul(NS_PER_DAY)
        .and_then(|d| d.checked_add(time_to_ns(time)))
        .ok_or_else(|| EcmaError::RangeError("DateTime nanoseconds overflow".into()))
}

/// Validates that a `PlainDateTime` epoch-nanosecond value is within `ISODateTimeWithinLimits`.
fn validate_iso_datetime_ns(ns: i128) -> EcmaResult<()> {
    let limit = MAX_INSTANT_NS + NS_PER_DAY;
    if ns <= -limit || ns >= limit {
        return Err(EcmaError::RangeError(
            "PlainDateTime is outside the representable range".into(),
        ));
    }
    Ok(())
}

/// Combines date, time, and UTC offset nanoseconds into epoch nanoseconds.
fn ymd_time_to_epoch_ns(
    date: &TemporalPlainDateData,
    time: &TemporalPlainTimeData,
    offset_ns: i128,
) -> EcmaResult<i128> {
    let days = i128::from(epoch_days_from_ymd(date.year, date.month, date.day));
    let total = days
        .checked_mul(NS_PER_DAY)
        .and_then(|d| d.checked_add(time_to_ns(time)))
        .and_then(|t| t.checked_sub(offset_ns))
        .ok_or_else(|| EcmaError::RangeError("Epoch nanoseconds overflow".into()))?;
    if total.abs() > MAX_INSTANT_NS {
        return Err(EcmaError::RangeError(
            "Instant is outside the representable range".into(),
        ));
    }
    Ok(total)
}

/// Splits epoch nanoseconds (adjusted by `offset_ns`) into `(PlainDate, PlainTime)`.
fn epoch_ns_to_date_time(
    epoch_ns: i128,
    offset_ns: i128,
    calendar: &str,
) -> (TemporalPlainDateData, TemporalPlainTimeData) {
    let local = epoch_ns.saturating_add(offset_ns);
    let days = local.div_euclid(NS_PER_DAY) as i64;
    let tod = local.rem_euclid(NS_PER_DAY);
    let (year, month, day) = ymd_from_epoch_days(days);
    (
        TemporalPlainDateData {
            year,
            month,
            day,
            calendar: calendar.to_string(),
        },
        ns_to_time(tod),
    )
}

/// Returns the current system time in nanoseconds since the Unix epoch.
fn system_now_ns() -> i128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as i128)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Minimal TZif v1/v2/v3 reader for DST-aware IANA time zone offsets
// ---------------------------------------------------------------------------

struct TzData {
    transitions: Vec<i64>,
    type_indices: Vec<u8>,
    offsets_ns: Vec<i128>,
    default_offset_ns: i128,
}

impl TzData {
    fn offset_ns_at(&self, epoch_ns: i128) -> i128 {
        let sec_i128 = epoch_ns.div_euclid(NS_PER_SEC);
        let sec = if sec_i128 < i128::from(i64::MIN) {
            i64::MIN
        } else if sec_i128 > i128::from(i64::MAX) {
            i64::MAX
        } else {
            sec_i128 as i64
        };
        let idx = self.transitions.partition_point(|&t| t <= sec);
        if idx == 0 {
            return self.default_offset_ns;
        }
        self.offset_for_type_idx(idx - 1)
    }

    fn offset_for_type_idx(&self, idx: usize) -> i128 {
        self.type_indices
            .get(idx)
            .and_then(|&ti| self.offsets_ns.get(usize::from(ti)))
            .copied()
            .unwrap_or(self.default_offset_ns)
    }

    fn next_transition(&self, epoch_ns: i128) -> Option<i128> {
        let sec_i128 = epoch_ns.div_euclid(NS_PER_SEC);
        let start = if sec_i128 < i128::from(i64::MIN) {
            0
        } else if sec_i128 >= i128::from(i64::MAX) {
            return None;
        } else {
            let sec = sec_i128 as i64;
            self.transitions.partition_point(|&t| t <= sec)
        };
        for i in start..self.transitions.len() {
            let prev_off = if i == 0 {
                self.default_offset_ns
            } else {
                self.offset_for_type_idx(i - 1)
            };
            let cur_off = self.offset_for_type_idx(i);
            if prev_off == cur_off {
                continue;
            }
            let t_ns = i128::from(self.transitions[i]) * NS_PER_SEC;
            if t_ns > epoch_ns && t_ns.abs() <= MAX_INSTANT_NS {
                return Some(t_ns);
            }
        }
        None
    }

    fn previous_transition(&self, epoch_ns: i128) -> Option<i128> {
        let sec_i128 = epoch_ns.div_euclid(NS_PER_SEC);
        let rem = epoch_ns.rem_euclid(NS_PER_SEC);
        let end = if sec_i128 < i128::from(i64::MIN) {
            return None;
        } else if sec_i128 > i128::from(i64::MAX) {
            self.transitions.len()
        } else {
            let sec = sec_i128 as i64;
            if rem > 0 {
                self.transitions.partition_point(|&t| t <= sec)
            } else {
                self.transitions.partition_point(|&t| t < sec)
            }
        };
        for i in (0..end).rev() {
            let prev_off = if i == 0 {
                self.default_offset_ns
            } else {
                self.offset_for_type_idx(i - 1)
            };
            let cur_off = self.offset_for_type_idx(i);
            if prev_off == cur_off {
                continue;
            }
            let t_ns = i128::from(self.transitions[i]) * NS_PER_SEC;
            if t_ns < epoch_ns && t_ns.abs() <= MAX_INSTANT_NS {
                return Some(t_ns);
            }
        }
        None
    }

    fn possible_epoch_ns(
        &self,
        date: &TemporalPlainDateData,
        time: &TemporalPlainTimeData,
    ) -> EcmaResult<Vec<i128>> {
        let local_ns = ymd_time_to_ns_unchecked(date, time)?;
        let before_off = self.offset_ns_at(local_ns.saturating_sub(NS_PER_DAY));
        let mid_off = self.offset_ns_at(local_ns);
        let after_off = self.offset_ns_at(local_ns.saturating_add(NS_PER_DAY));
        let candidates = [before_off, mid_off, after_off];
        let mut matches: Vec<i128> = Vec::with_capacity(2);
        for i in 0..candidates.len() {
            let off = candidates[i];
            if candidates[..i].contains(&off) {
                continue;
            }
            if let Some(cand_ns) = local_ns.checked_sub(off)
                && self.offset_ns_at(cand_ns) == off
            {
                matches.push(cand_ns);
            }
        }
        matches.sort_unstable();
        Ok(matches)
    }

    fn local_to_epoch_ns(
        &self,
        date: &TemporalPlainDateData,
        time: &TemporalPlainTimeData,
        disambiguation: &str,
    ) -> EcmaResult<i128> {
        let local_ns = ymd_time_to_ns_unchecked(date, time)?;
        let before_off = self.offset_ns_at(local_ns.saturating_sub(NS_PER_DAY));
        let after_off = self.offset_ns_at(local_ns.saturating_add(NS_PER_DAY));
        let matches = self.possible_epoch_ns(date, time)?;
        let chosen = match matches.as_slice() {
            [one] => *one,
            [first, second, ..] => match disambiguation {
                "earlier" | "compatible" => *first,
                "later" => *second,
                _ => {
                    return Err(EcmaError::RangeError(
                        "Ambiguous local date-time in time zone".into(),
                    ));
                }
            },
            [] => match disambiguation {
                "earlier" => local_ns.saturating_sub(after_off),
                "later" | "compatible" => local_ns.saturating_sub(before_off),
                _ => {
                    return Err(EcmaError::RangeError(
                        "Skipped local date-time in time zone".into(),
                    ));
                }
            },
        };
        if chosen.abs() > MAX_INSTANT_NS {
            return Err(EcmaError::RangeError(
                "Instant is outside the representable range".into(),
            ));
        }
        Ok(chosen)
    }
}

fn read_be_u32(data: &[u8], off: usize) -> Option<u32> {
    let b = data.get(off..off + 4)?;
    Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_be_i32(data: &[u8], off: usize) -> Option<i32> {
    let b = data.get(off..off + 4)?;
    Some(i32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_be_i64(data: &[u8], off: usize) -> Option<i64> {
    let b = data.get(off..off + 8)?;
    Some(i64::from_be_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

fn parse_tzif_block(data: &[u8], start: usize, v2: bool) -> Option<(TzData, usize)> {
    if data.get(start..start + 4)? != b"TZif" {
        return None;
    }
    let isutcnt = read_be_u32(data, start + 20)? as usize;
    let isstdcnt = read_be_u32(data, start + 24)? as usize;
    let leapcnt = read_be_u32(data, start + 28)? as usize;
    let timecnt = read_be_u32(data, start + 32)? as usize;
    let typecnt = read_be_u32(data, start + 36)? as usize;
    let charcnt = read_be_u32(data, start + 40)? as usize;
    if typecnt == 0 {
        return None;
    }
    let time_size = if v2 { 8usize } else { 4usize };
    let mut pos = start.checked_add(44)?;
    let trans_start = pos;
    pos = pos.checked_add(timecnt.checked_mul(time_size)?)?;
    let idx_start = pos;
    pos = pos.checked_add(timecnt)?;
    let ttinfo_start = pos;
    pos = pos.checked_add(typecnt.checked_mul(6)?)?;
    pos = pos.checked_add(charcnt)?;
    pos = pos.checked_add(leapcnt.checked_mul(time_size + 4)?)?;
    pos = pos.checked_add(isstdcnt)?;
    pos = pos.checked_add(isutcnt)?;
    if pos > data.len() {
        return None;
    }
    let mut transitions = Vec::with_capacity(timecnt);
    for i in 0..timecnt {
        let t_off = trans_start + i * time_size;
        let t = if v2 {
            read_be_i64(data, t_off)?
        } else {
            i64::from(read_be_i32(data, t_off)?)
        };
        transitions.push(t);
    }
    let type_indices = data.get(idx_start..idx_start + timecnt)?.to_vec();
    let mut offsets_ns = Vec::with_capacity(typecnt);
    let mut default_offset_ns: Option<i128> = None;
    for i in 0..typecnt {
        let entry = ttinfo_start + i * 6;
        let utoff = i128::from(read_be_i32(data, entry)?) * NS_PER_SEC;
        let isdst = *data.get(entry + 4)?;
        if default_offset_ns.is_none() && isdst == 0 {
            default_offset_ns = Some(utoff);
        }
        offsets_ns.push(utoff);
    }
    let default_offset_ns = default_offset_ns.or_else(|| offsets_ns.first().copied())?;
    Some((
        TzData {
            transitions,
            type_indices,
            offsets_ns,
            default_offset_ns,
        },
        pos,
    ))
}

fn parse_tzif(data: &[u8]) -> Option<TzData> {
    if data.len() < 44 || data.get(..4)? != b"TZif" {
        return None;
    }
    let version = *data.get(4)?;
    let (v1, next) = parse_tzif_block(data, 0, false)?;
    if (version == b'2' || version == b'3')
        && let Some((v2, _)) = parse_tzif_block(data, next, true)
    {
        return Some(v2);
    }
    Some(v1)
}

fn load_tz_data(tz_id: &str) -> Option<Arc<TzData>> {
    if tz_id.is_empty()
        || tz_id.starts_with('/')
        || tz_id.contains("..")
        || tz_id.starts_with(['+', '-'])
        || tz_id.eq_ignore_ascii_case("UTC")
        || tz_id.eq_ignore_ascii_case("Etc/UTC")
        || tz_id.eq_ignore_ascii_case("GMT")
        || tz_id.eq_ignore_ascii_case("Z")
    {
        return None;
    }
    if tz_id.len() >= 7 && tz_id[..7].eq_ignore_ascii_case("Etc/GMT") {
        return None;
    }
    static TZ_CACHE: LazyLock<Mutex<HashMap<String, Option<Arc<TzData>>>>> =
        LazyLock::new(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = TZ_CACHE.lock()
        && let Some(entry) = guard.get(tz_id)
    {
        return entry.clone();
    }
    let read_tz = |id: &str| {
        let path = format!("/usr/share/zoneinfo/{id}");
        std::fs::read(path)
            .ok()
            .and_then(|bytes| parse_tzif(&bytes))
            .map(Arc::new)
    };
    let parsed = read_tz(tz_id).or_else(|| {
        let canon = canonical_iana_tz(tz_id);
        if canon != tz_id {
            read_tz(&canon)
        } else {
            None
        }
    });
    if let Ok(mut guard) = TZ_CACHE.lock() {
        guard.insert(tz_id.to_string(), parsed.clone());
    }
    parsed
}

fn tz_offset_ns_at(tz_id: &str, epoch_ns: i128) -> EcmaResult<i128> {
    if let Some(tz) = load_tz_data(tz_id) {
        return Ok(tz.offset_ns_at(epoch_ns));
    }
    parse_tz_offset_ns(tz_id)
}

fn zdt_local_to_epoch_ns(
    tz_id: &str,
    tz_off: i128,
    date: &TemporalPlainDateData,
    time: &TemporalPlainTimeData,
    disambiguation: &str,
) -> EcmaResult<i128> {
    if let Some(tz) = load_tz_data(tz_id) {
        return tz.local_to_epoch_ns(date, time, disambiguation);
    }
    ymd_time_to_epoch_ns(date, time, tz_off)
}

fn round_offset_ns_to_minute(off_ns: i128) -> i128 {
    let sign = if off_ns < 0 { -1 } else { 1 };
    let mag = off_ns.unsigned_abs();
    let min_u = NS_PER_MIN as u128;
    let rounded = ((mag + min_u / 2) / min_u) * min_u;
    sign * (rounded as i128)
}

/// Correctly-rounded IEEE-754 `f64` quotient `num / den` with no double rounding.
fn div_i128_exact(num: i128, den: i128) -> f64 {
    if den == 0 {
        return f64::NAN;
    }
    let neg = (num < 0) ^ (den < 0);
    let n = num.unsigned_abs();
    let d = den.unsigned_abs();
    if n == 0 {
        return if neg { -0.0 } else { 0.0 };
    }
    let q = n / d;
    let r = n % d;
    if r == 0 {
        let v = q as f64;
        return if neg { -v } else { v };
    }
    let (mut exp, mut sig): (i32, u64) = if q > 0 {
        let q_bits = 128 - q.leading_zeros();
        let exp = (q_bits - 1) as i32;
        if q_bits >= 53 {
            let shift = q_bits - 53;
            let mut s = (q >> shift) as u64;
            let round_up = if shift == 0 {
                r > d - r || (r == d - r && (s & 1) == 1)
            } else {
                let low = q & ((1u128 << shift) - 1);
                let half = 1u128 << (shift - 1);
                low > half || (low == half && (r != 0 || (s & 1) == 1))
            };
            if round_up {
                s += 1;
            }
            (exp, s)
        } else {
            let k = 53 - q_bits;
            let mut s = (q as u64) << k;
            let mut rem = r;
            for i in (0..k).rev() {
                if rem >= d - rem {
                    rem -= d - rem;
                    s |= 1u64 << i;
                } else {
                    rem += rem;
                }
            }
            if rem > d - rem || (rem == d - rem && (s & 1) == 1) {
                s += 1;
            }
            (exp, s)
        }
    } else {
        let mut exp: i32 = -1;
        let mut rem = r;
        while rem < d - rem {
            rem += rem;
            exp -= 1;
            if exp < -1022 {
                let v = (n as f64) / (d as f64);
                return if neg { -v } else { v };
            }
        }
        rem -= d - rem;
        let mut s: u64 = 1u64 << 52;
        for i in (0..52).rev() {
            if rem >= d - rem {
                rem -= d - rem;
                s |= 1u64 << i;
            } else {
                rem += rem;
            }
        }
        if rem > d - rem || (rem == d - rem && (s & 1) == 1) {
            s += 1;
        }
        (exp, s)
    };
    if sig == (1u64 << 53) {
        sig >>= 1;
        exp += 1;
    }
    if exp > 1023 {
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    let sign_bit: u64 = if neg { 1 } else { 0 };
    let bits = (sign_bit << 63) | (((exp + 1023) as u64) << 52) | (sig & 0x000f_ffff_ffff_ffff);
    f64::from_bits(bits)
}

/// Returns `true` if a raw ISO UTC offset string specifies seconds (or fractional seconds).
fn offset_str_has_seconds(off_s: &str) -> bool {
    let rest = off_s
        .strip_prefix('+')
        .or_else(|| off_s.strip_prefix('-'))
        .unwrap_or(off_s);
    if rest.contains('.') || rest.contains(',') {
        return true;
    }
    if rest.contains(':') {
        rest.split(':').count() >= 3
    } else {
        rest.len() >= 6
    }
}

/// Extracts the raw offset substring (e.g. `"-00:45"`, `"-00:44:30"`) from an ISO date-time string.
fn extract_raw_offset_str(raw: &str) -> Option<&str> {
    let (core, _, _) = strip_annotations(raw.trim()).ok()?;
    let idx = core.find(['T', 't', ' '])?;
    let to = &core[idx + 1..];
    if to.ends_with(['Z', 'z']) {
        return None;
    }
    let off_idx = to.rfind(['+', '-'])?;
    Some(&to[off_idx..])
}

#[allow(clippy::too_many_arguments)]
fn zdt_local_with_offset_opt_inner(
    tz_id: &str,
    tz_off: i128,
    date: &TemporalPlainDateData,
    time: &TemporalPlainTimeData,
    parsed_offset: Option<(i128, &str)>,
    offset_opt: &str,
    disambiguation: &str,
    match_minutes: bool,
) -> EcmaResult<i128> {
    if let Some((poff, off_s)) = parsed_offset {
        match offset_opt {
            "use" => return ymd_time_to_epoch_ns(date, time, poff),
            "ignore" => {
                return zdt_local_to_epoch_ns(tz_id, tz_off, date, time, disambiguation);
            }
            "prefer" | "reject" => {
                if let Some(tz) = load_tz_data(tz_id) {
                    if match_minutes {
                        for cand in tz.possible_epoch_ns(date, time)? {
                            if round_offset_ns_to_minute(tz.offset_ns_at(cand)) == poff
                                && cand.abs() <= MAX_INSTANT_NS
                            {
                                return Ok(cand);
                            }
                        }
                    } else {
                        let cand = ymd_time_to_epoch_ns(date, time, poff)?;
                        if tz.offset_ns_at(cand) == poff {
                            return Ok(cand);
                        }
                    }
                    if offset_opt == "reject" {
                        return Err(EcmaError::RangeError(format!(
                            "Offset {off_s} does not match time zone {tz_id}"
                        )));
                    }
                    return tz.local_to_epoch_ns(date, time, disambiguation);
                }
                if offset_opt == "reject" && poff != tz_off {
                    return Err(EcmaError::RangeError(format!(
                        "Offset {off_s} does not match time zone {tz_id}"
                    )));
                }
                return ymd_time_to_epoch_ns(date, time, tz_off);
            }
            _ => {}
        }
    }
    zdt_local_to_epoch_ns(tz_id, tz_off, date, time, disambiguation)
}

fn zdt_local_with_offset_opt(
    tz_id: &str,
    tz_off: i128,
    date: &TemporalPlainDateData,
    time: &TemporalPlainTimeData,
    parsed_offset: Option<(i128, &str)>,
    offset_opt: &str,
    disambiguation: &str,
) -> EcmaResult<i128> {
    zdt_local_with_offset_opt_inner(
        tz_id,
        tz_off,
        date,
        time,
        parsed_offset,
        offset_opt,
        disambiguation,
        false,
    )
}

fn zdt_start_of_day_ns(tz_id: &str, date: &TemporalPlainDateData) -> EcmaResult<i128> {
    let midnight = TemporalPlainTimeData::default();
    if let Some(tz) = load_tz_data(tz_id) {
        let local_ns = ymd_time_to_ns_unchecked(date, &midnight)?;
        let before_off = tz.offset_ns_at(local_ns.saturating_sub(NS_PER_DAY));
        let mid_off = tz.offset_ns_at(local_ns);
        let after_off = tz.offset_ns_at(local_ns.saturating_add(NS_PER_DAY));
        let candidates = [before_off, mid_off, after_off];
        let mut matches: Vec<i128> = Vec::with_capacity(2);
        for i in 0..candidates.len() {
            let off = candidates[i];
            if candidates[..i].contains(&off) {
                continue;
            }
            if let Some(cand_ns) = local_ns.checked_sub(off)
                && tz.offset_ns_at(cand_ns) == off
            {
                matches.push(cand_ns);
            }
        }
        if !matches.is_empty() {
            matches.sort_unstable();
            let chosen = matches[0];
            if chosen.abs() > MAX_INSTANT_NS {
                return Err(EcmaError::RangeError(
                    "Instant is outside the representable range".into(),
                ));
            }
            return Ok(chosen);
        }
        let probe = local_ns.saturating_sub(before_off.max(after_off));
        if let Some(trans_ns) = tz.next_transition(probe) {
            if trans_ns.abs() > MAX_INSTANT_NS {
                return Err(EcmaError::RangeError(
                    "Instant is outside the representable range".into(),
                ));
            }
            return Ok(trans_ns);
        }
        return tz.local_to_epoch_ns(date, &midnight, "later");
    }
    let off = parse_tz_offset_ns(tz_id)?;
    ymd_time_to_epoch_ns(date, &midnight, off)
}

fn duration_ns_relative_to_zdt(
    z: &TemporalZonedDateTimeData,
    d: &TemporalDurationData,
) -> EcmaResult<i128> {
    let time_ns = duration_time_ns(d, false);
    if let Some(tz) = load_tz_data(&z.time_zone) {
        let start_ns = z.epoch_ns;
        let has_date = d.years != 0.0 || d.months != 0.0 || d.weeks != 0.0 || d.days != 0.0;
        let end_ns = if has_date {
            let start_off = tz.offset_ns_at(start_ns);
            let (start_date, start_time) = epoch_ns_to_date_time(start_ns, start_off, &z.calendar);
            let end_date = add_date_duration(&start_date, d, "constrain")?;
            let mid_ns = tz.local_to_epoch_ns(&end_date, &start_time, "compatible")?;
            mid_ns
                .checked_add(time_ns)
                .ok_or_else(|| EcmaError::RangeError("Duration out of range".into()))?
        } else {
            start_ns
                .checked_add(time_ns)
                .ok_or_else(|| EcmaError::RangeError("Duration out of range".into()))?
        };
        if end_ns.abs() > MAX_INSTANT_NS {
            return Err(EcmaError::RangeError(
                "Duration out of range for relativeTo".into(),
            ));
        }
        return Ok(end_ns - start_ns);
    }
    let off = parse_tz_offset_ns(&z.time_zone)?;
    let (base, _) = epoch_ns_to_date_time(z.epoch_ns, off, &z.calendar);
    let base_days = epoch_days_from_ymd(base.year, base.month, base.day);
    let end = add_date_duration(&base, d, "constrain")?;
    let days = epoch_days_from_ymd(end.year, end.month, end.day) - base_days;
    Ok(i128::from(days) * NS_PER_DAY + time_ns)
}

// ---------------------------------------------------------------------------
// Time zone offset helpers (UTC & fixed ±HH:MM[:SS])
// ---------------------------------------------------------------------------

/// Parses a time zone offset string (allows sub-minute offsets for ISO date-time offset parts).
fn parse_tz_offset_ns(tz: &str) -> EcmaResult<i128> {
    parse_tz_offset_ns_inner(tz, true)
}

/// Parses a time zone identifier into a fixed UTC offset in nanoseconds.
/// Rejects sub-minute offset identifiers per TC39 Temporal spec.
fn parse_tz_id_offset_ns(tz: &str) -> EcmaResult<i128> {
    parse_tz_offset_ns_inner(tz, false)
}

/// Resolves an IANA time zone identifier to its canonical casing from `/usr/share/zoneinfo`.
fn canonicalize_iana_case(t: &str) -> Option<String> {
    static TZ_CANONICAL_CASE: LazyLock<HashMap<String, String>> = LazyLock::new(|| {
        fn walk(root: &std::path::Path, dir: &std::path::Path, map: &mut HashMap<String, String>) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                let Ok(file_type) = entry.file_type() else {
                    continue;
                };
                if file_type.is_dir() {
                    let name = entry.file_name();
                    if dir == root && matches!(name.to_str(), Some("posix" | "right" | "SystemV")) {
                        continue;
                    }
                    walk(root, &path, map);
                } else if file_type.is_file() || file_type.is_symlink() {
                    let Ok(rel) = path.strip_prefix(root) else {
                        continue;
                    };
                    let Some(id) = rel.to_str() else {
                        continue;
                    };
                    if dir == root
                        && matches!(
                            id,
                            "iso3166.tab"
                                | "zone.tab"
                                | "zone1970.tab"
                                | "tzdata.zi"
                                | "leap-seconds.list"
                                | "leapseconds"
                                | "localtime"
                                | "posixrules"
                                | "SECURITY"
                                | "VERSION"
                                | "README"
                                | "+VERSION"
                        )
                    {
                        continue;
                    }
                    map.insert(id.to_ascii_lowercase(), id.to_string());
                }
            }
        }
        let mut map = HashMap::new();
        let root = std::path::Path::new("/usr/share/zoneinfo");
        walk(root, root, &mut map);
        map
    });
    let lower = t.to_ascii_lowercase();
    if let Some(id) = TZ_CANONICAL_CASE.get(&lower) {
        return Some(id.clone());
    }
    if let Some((link_id, target)) = iana_legacy_link(&lower)
        && (target == "UTC" || TZ_CANONICAL_CASE.contains_key(&target.to_ascii_lowercase()))
    {
        return Some(link_id.to_string());
    }
    None
}

/// Validates and canonicalizes a bare time zone identifier (no ISO date-time wrapper).
fn canonicalize_bare_tz_id(t: &str) -> EcmaResult<(String, i128)> {
    if t.eq_ignore_ascii_case("UTC") {
        return Ok(("UTC".to_string(), 0));
    }
    if t.eq_ignore_ascii_case("Etc/UTC") {
        return Ok(("Etc/UTC".to_string(), 0));
    }
    if t.eq_ignore_ascii_case("GMT") {
        return Ok(("GMT".to_string(), 0));
    }
    if t.eq_ignore_ascii_case("Z") {
        return Ok(("UTC".to_string(), 0));
    }
    if t.starts_with(['+', '-']) {
        let off = parse_tz_offset_ns_inner(t, false)?;
        return Ok((format_offset_ns(off), off));
    }
    let off = parse_tz_offset_ns_simple(t)?;
    let canon = canonicalize_iana_case(t).unwrap_or_else(|| t.to_string());
    Ok((canon, off))
}

/// Validates and canonicalizes a time zone identifier or ISO date-time string into `(id, offset_ns)`.
fn canonicalize_tz_id(tz: &str) -> EcmaResult<(String, i128)> {
    let t = tz.trim();
    let looks_like_iso = (t.starts_with(|c: char| c.is_ascii_digit() || c == '+' || c == '-')
        && (t.contains(['T', 't', ' ']) || t.contains('[')))
        || t.contains('[');
    if looks_like_iso {
        let (core, tz_ann, _cal_ann) = strip_annotations(t)?;
        let (date_str, time_and_off) = match core.find(['T', 't', ' ']) {
            Some(idx) => (&core[..idx], Some(&core[idx + 1..])),
            None => (core, None),
        };
        let _ = parse_iso_date_core_inner(date_str, false)?;
        let Some(to) = time_and_off else {
            if let Some(ann) = tz_ann {
                return canonicalize_bare_tz_id(&ann);
            }
            return Err(EcmaError::RangeError(format!("Invalid time zone: {tz}")));
        };
        let (time_str, raw_off) =
            if let Some(stripped) = to.strip_suffix('Z').or_else(|| to.strip_suffix('z')) {
                (stripped, Some("Z"))
            } else if let Some(idx) = to.rfind(['+', '-']) {
                (&to[..idx], Some(&to[idx..]))
            } else {
                (to, None)
            };
        let _ = parse_iso_time_core(time_str)?;
        if let Some(ann) = tz_ann {
            if let Some(off_s) = raw_off
                && off_s != "Z"
            {
                let _ = parse_tz_offset_ns_inner(off_s, true)?;
            }
            return canonicalize_bare_tz_id(&ann);
        }
        if let Some(off_s) = raw_off {
            if off_s == "Z" {
                return Ok(("UTC".to_string(), 0));
            }
            let off = parse_tz_offset_ns_inner(off_s, false)?;
            return Ok((format_offset_ns(off), off));
        }
        return Err(EcmaError::RangeError(format!("Invalid time zone: {tz}")));
    }
    canonicalize_bare_tz_id(t)
}

/// Parses a time zone identifier or offset into nanoseconds.
/// Supports `"UTC"`, `"Z"`, `"z"`, `"Etc/UTC"`, `"GMT"`, and `"±HH:MM[:SS]"` / `"±HHMM"`.
fn parse_tz_offset_ns_inner(tz: &str, allow_sub_minute: bool) -> EcmaResult<i128> {
    let t = tz.trim();
    if t.eq_ignore_ascii_case("UTC")
        || t.eq_ignore_ascii_case("Z")
        || t.eq_ignore_ascii_case("Etc/UTC")
        || t.eq_ignore_ascii_case("GMT")
        || t.eq_ignore_ascii_case("GMT+0")
        || t.eq_ignore_ascii_case("GMT-0")
        || t.eq_ignore_ascii_case("GMT0")
    {
        return Ok(0);
    }
    // Handle ISO date-time strings (e.g. "2021-08-19T17:30Z", "2021-08-19T17:30-07:00[UTC]",
    // "2016-12-31T23:59:60+00:00[UTC]"). Only treat as ISO when starting with a digit or sign
    // (or containing '[') so IANA names containing 't'/'T' like "Etc/GMT-0" or "Asia/Tokyo"
    // are not misparsed as ISO dates.
    let looks_like_iso = (t.starts_with(|c: char| c.is_ascii_digit() || c == '+' || c == '-')
        && (t.contains(['T', 't', ' ']) || t.contains('[')))
        || t.contains('[');
    if looks_like_iso {
        let (core, tz_ann, _cal_ann) = strip_annotations(t)?;
        let (date_str, time_and_off) = match core.find(['T', 't', ' ']) {
            Some(idx) => (&core[..idx], Some(&core[idx + 1..])),
            None => (core, None),
        };
        let _ = parse_iso_date_core_inner(date_str, false)?;
        let Some(to) = time_and_off else {
            if let Some(ann) = tz_ann {
                return parse_tz_offset_ns_simple(&ann);
            }
            return Err(EcmaError::RangeError(format!("Invalid time zone: {tz}")));
        };
        let (time_str, raw_off) =
            if let Some(stripped) = to.strip_suffix('Z').or_else(|| to.strip_suffix('z')) {
                (stripped, Some("Z"))
            } else if let Some(idx) = to.rfind(['+', '-']) {
                (&to[..idx], Some(&to[idx..]))
            } else {
                (to, None)
            };
        let _ = parse_iso_time_core(time_str)?;
        if let Some(ann) = tz_ann {
            if let Some(off_s) = raw_off
                && off_s != "Z"
            {
                let _ = parse_tz_offset_ns_inner(off_s, true)?;
            }
            return parse_tz_offset_ns_simple(&ann);
        }
        if let Some(off_s) = raw_off {
            if off_s == "Z" {
                return Ok(0);
            }
            // Bare ISO date-time + offset (no bracket annotation) must not have sub-minute offset.
            return parse_tz_offset_ns_inner(off_s, false);
        }
        return Err(EcmaError::RangeError(format!("Invalid time zone: {tz}")));
    }
    if t.starts_with(['+', '-']) {
        return parse_numeric_utc_offset_ns(t, allow_sub_minute);
    }
    parse_tz_offset_ns_simple(t)
}

/// Strictly parses a signed numeric UTC offset string (`±HH`, `±HHMM`, `±HH:MM`, `±HHMMSS[.frac]`, `±HH:MM:SS[.frac]`).
fn parse_numeric_utc_offset_ns(t: &str, allow_sub_minute: bool) -> EcmaResult<i128> {
    let Some(rest) = t.strip_prefix('+').or_else(|| t.strip_prefix('-')) else {
        return Err(EcmaError::RangeError(format!(
            "Invalid UTC offset string: {t}"
        )));
    };
    let sign: i128 = if t.starts_with('-') { -1 } else { 1 };
    let (hms_part, frac_part) = match rest.split_once(['.', ',']) {
        Some((a, b)) => (a, Some(b)),
        None => (rest, None),
    };
    let (h, m, s, has_seconds) = match hms_part.as_bytes() {
        [h1, h2] if h1.is_ascii_digit() && h2.is_ascii_digit() => {
            (parse_digits(hms_part)?, 0u64, 0u64, false)
        }
        [h1, h2, m1, m2]
            if h1.is_ascii_digit()
                && h2.is_ascii_digit()
                && m1.is_ascii_digit()
                && m2.is_ascii_digit() =>
        {
            (
                parse_digits(&hms_part[0..2])?,
                parse_digits(&hms_part[2..4])?,
                0u64,
                false,
            )
        }
        [h1, h2, b':', m1, m2]
            if h1.is_ascii_digit()
                && h2.is_ascii_digit()
                && m1.is_ascii_digit()
                && m2.is_ascii_digit() =>
        {
            (
                parse_digits(&hms_part[0..2])?,
                parse_digits(&hms_part[3..5])?,
                0u64,
                false,
            )
        }
        [h1, h2, m1, m2, s1, s2]
            if h1.is_ascii_digit()
                && h2.is_ascii_digit()
                && m1.is_ascii_digit()
                && m2.is_ascii_digit()
                && s1.is_ascii_digit()
                && s2.is_ascii_digit() =>
        {
            (
                parse_digits(&hms_part[0..2])?,
                parse_digits(&hms_part[2..4])?,
                parse_digits(&hms_part[4..6])?,
                true,
            )
        }
        [h1, h2, b':', m1, m2, b':', s1, s2]
            if h1.is_ascii_digit()
                && h2.is_ascii_digit()
                && m1.is_ascii_digit()
                && m2.is_ascii_digit()
                && s1.is_ascii_digit()
                && s2.is_ascii_digit() =>
        {
            (
                parse_digits(&hms_part[0..2])?,
                parse_digits(&hms_part[3..5])?,
                parse_digits(&hms_part[6..8])?,
                true,
            )
        }
        _ => {
            return Err(EcmaError::RangeError(format!(
                "Invalid time zone offset: {t}"
            )));
        }
    };
    if !allow_sub_minute && (has_seconds || frac_part.is_some()) {
        return Err(EcmaError::RangeError(format!(
            "Sub-minute offset not allowed in time zone identifier: {t}"
        )));
    }
    if h > 23 || m > 59 || s > 59 {
        return Err(EcmaError::RangeError(format!(
            "Time zone offset out of range: {t}"
        )));
    }
    let sub_ns: i128 = if let Some(f) = frac_part {
        if !has_seconds || f.is_empty() || f.len() > 9 || !f.bytes().all(|b| b.is_ascii_digit()) {
            return Err(EcmaError::RangeError(format!(
                "Invalid time zone offset fraction: {t}"
            )));
        }
        let mut padded = f.to_string();
        while padded.len() < 9 {
            padded.push('0');
        }
        i128::from(parse_digits(&padded)?)
    } else {
        0
    };
    let mag = i128::from(h) * NS_PER_HOUR
        + i128::from(m) * NS_PER_MIN
        + i128::from(s) * NS_PER_SEC
        + sub_ns;
    Ok(sign * mag)
}

/// Parses a bare time zone identifier or offset string (without ISO date-time wrapper).
fn parse_tz_offset_ns_simple(t: &str) -> EcmaResult<i128> {
    if t.eq_ignore_ascii_case("UTC")
        || t.eq_ignore_ascii_case("Z")
        || t.eq_ignore_ascii_case("Etc/UTC")
        || t.eq_ignore_ascii_case("GMT")
        || t.eq_ignore_ascii_case("GMT+0")
        || t.eq_ignore_ascii_case("GMT-0")
        || t.eq_ignore_ascii_case("GMT0")
    {
        return Ok(0);
    }
    if t.starts_with(['+', '-']) {
        return parse_tz_offset_ns_inner(t, false);
    }
    // Validate IANA Etc/GMT{+/-}N zones (POSIX sign is inverted from ISO offset).
    if t.len() >= 7 && t[..7].eq_ignore_ascii_case("Etc/GMT") {
        let rest = &t[7..];
        if rest.is_empty() {
            return Ok(0);
        }
        if let Some((is_neg, n_str)) = rest
            .strip_prefix('-')
            .map(|s| (true, s))
            .or_else(|| rest.strip_prefix('+').map(|s| (false, s)))
        {
            if n_str.is_empty()
                || !n_str.bytes().all(|b| b.is_ascii_digit())
                || (n_str.len() > 1 && n_str.starts_with('0'))
            {
                return Err(EcmaError::RangeError(format!("Invalid time zone: {t}")));
            }
            let n: i128 = n_str
                .parse()
                .map_err(|_| EcmaError::RangeError(format!("Invalid time zone: {t}")))?;
            if is_neg && (0..=14).contains(&n) {
                return Ok(n * NS_PER_HOUR);
            }
            if !is_neg && (0..=12).contains(&n) {
                return Ok(-n * NS_PER_HOUR);
            }
            return Err(EcmaError::RangeError(format!("Invalid time zone: {t}")));
        }
    }
    if is_valid_iana_tz_name(t) && canonicalize_iana_case(t).is_some() {
        return Ok(0);
    }
    Err(EcmaError::RangeError(format!("Invalid time zone: {t}")))
}

/// Validates syntactic RFC 9557 / Temporal `TimeZoneIANAName` grammar.
fn is_valid_iana_tz_name(t: &str) -> bool {
    if t.is_empty() {
        return false;
    }
    for comp in t.split('/') {
        if comp.is_empty() || comp == "." || comp == ".." {
            return false;
        }
        let mut bytes = comp.bytes();
        let Some(first) = bytes.next() else {
            return false;
        };
        if !(first.is_ascii_alphabetic() || first == b'.' || first == b'_') {
            return false;
        }
        if !bytes
            .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-' || b == b'+')
        {
            return false;
        }
    }
    true
}

/// Formats an offset in nanoseconds as `±HH:MM` (or `±HH:MM:SS` if seconds are non-zero).
fn format_offset_ns(offset_ns: i128) -> String {
    let sign = if offset_ns < 0 { '-' } else { '+' };
    let abs = offset_ns.unsigned_abs();
    let h = abs / (NS_PER_HOUR as u128);
    let m = (abs % (NS_PER_HOUR as u128)) / (NS_PER_MIN as u128);
    let s = (abs % (NS_PER_MIN as u128)) / (NS_PER_SEC as u128);
    if s == 0 {
        format!("{sign}{h:02}:{m:02}")
    } else {
        format!("{sign}{h:02}:{m:02}:{s:02}")
    }
}

// Unix epoch day offsets for O(1) arithmetic calendars (verified against R.D.).
const UNIX_EPOCH_RD: i64 = 719_163; // 1970-01-01 Gregorian R.D.
const COPTIC_EPOCH_DAY: i64 = -615_558; // 284-08-29 Julian (R.D. 103605)
const ETHIOPIC_EPOCH_DAY: i64 = -716_367; // 8-08-29 Julian (R.D. 2796)
const ETHIOAA_EPOCH_DAY: i64 = -2_725_242; // -5492-08-29 Julian
const ISLAMIC_CIVIL_EPOCH_DAY: i64 = -492_148; // 622-07-16 Julian (R.D. 227015)
const ISLAMIC_TBLA_EPOCH_DAY: i64 = -492_149; // 622-07-15 Julian (R.D. 227014)
const HEBREW_EPOCH_RD: i64 = -1_373_427; // -3760-09-07 Julian
const PERSIAN_475_RD: i64 = 400_021; // 475-01-01 Persian (Birashk 2820-year cycle anchor)

fn is_arithmetic_calendar(calendar: &str) -> bool {
    matches!(
        calendar,
        "coptic"
            | "ethiopic"
            | "ethioaa"
            | "islamic-civil"
            | "islamic-tbla"
            | "islamic-umalqura"
            | "indian"
            | "hebrew"
            | "persian"
            | "chinese"
            | "dangi"
    )
}

fn eth_epoch_day(calendar: &str) -> Option<i64> {
    match calendar {
        "coptic" => Some(COPTIC_EPOCH_DAY),
        "ethiopic" => Some(ETHIOPIC_EPOCH_DAY),
        "ethioaa" => Some(ETHIOAA_EPOCH_DAY),
        _ => None,
    }
}

fn isl_epoch_day(calendar: &str) -> Option<i64> {
    match calendar {
        "islamic-civil" | "islamic-umalqura" => Some(ISLAMIC_CIVIL_EPOCH_DAY),
        "islamic-tbla" => Some(ISLAMIC_TBLA_EPOCH_DAY),
        _ => None,
    }
}

fn eth_to_epoch_days(year: i32, month: u8, day: u8, epoch: i64) -> i64 {
    let y = i64::from(year);
    epoch + (y - 1) * 365 + y.div_euclid(4) + 30 * i64::from(month - 1) + i64::from(day - 1)
}

fn epoch_days_to_eth(days: i64, epoch: i64) -> (i32, u8, u8) {
    let rel = days - epoch;
    let y = (4 * rel + 1463).div_euclid(1461);
    let start = (y - 1) * 365 + y.div_euclid(4);
    let doy = rel - start;
    let m = doy.div_euclid(30) + 1;
    let d = doy.rem_euclid(30) + 1;
    (y as i32, m as u8, d as u8)
}

fn isl_is_leap_year(year: i32) -> bool {
    (11 * i64::from(year) + 14).rem_euclid(30) < 11
}

/// Epoch day (relative to 1970-01-01) of Umm al-Qura 1300-01-01 (1882-11-12 CE).
const UMALQURA_EPOCH_DAY: i64 = -31_826;
const UMALQURA_YEAR_START: i32 = 1300;
const UMALQURA_YEAR_END: i32 = 1600;

/// 12-bit month-length bitmasks for Umm al-Qura years 1300..=1600 (bit `12 - month`: 1 = 30, 0 = 29).
/// Matches ICU4J `UMALQURA_MONTHLENGTH` / CLDR.
const UMALQURA_MONTH_LENGTHS: [u16; 301] = [
    0x0aaa, 0x0d54, 0x0ec9, 0x06d4, 0x06ea, 0x036c, 0x0aad, 0x0555, 0x06a9, 0x0792, 0x0ba9, 0x05d4,
    0x0ada, 0x055c, 0x0d2d, 0x0695, 0x074a, 0x0b54, 0x0b6a, 0x05ad, 0x04ae, 0x0a4f, 0x0517, 0x068b,
    0x06a5, 0x0ad5, 0x02d6, 0x095b, 0x049d, 0x0a4d, 0x0d26, 0x0d95, 0x05ac, 0x09b6, 0x02ba, 0x0a5b,
    0x052b, 0x0a95, 0x06ca, 0x0ae9, 0x02f4, 0x0976, 0x02b6, 0x0956, 0x0aca, 0x0ba4, 0x0bd2, 0x05d9,
    0x02dc, 0x096d, 0x054d, 0x0aa5, 0x0b52, 0x0ba5, 0x05b4, 0x09b6, 0x0557, 0x0297, 0x054b, 0x06a3,
    0x0752, 0x0b65, 0x056a, 0x0aab, 0x052b, 0x0c95, 0x0d4a, 0x0da5, 0x05ca, 0x0ad6, 0x0957, 0x04ab,
    0x094b, 0x0aa5, 0x0b52, 0x0b6a, 0x0575, 0x0276, 0x08b7, 0x045b, 0x0555, 0x05a9, 0x05b4, 0x09da,
    0x04dd, 0x026e, 0x0936, 0x0aaa, 0x0d54, 0x0db2, 0x05d5, 0x02da, 0x095b, 0x04ab, 0x0a55, 0x0b49,
    0x0b64, 0x0b71, 0x05b4, 0x0ab5, 0x0a55, 0x0d25, 0x0e92, 0x0ec9, 0x06d4, 0x0ae9, 0x096b, 0x04ab,
    0x0a93, 0x0d49, 0x0da4, 0x0db2, 0x0ab9, 0x04ba, 0x0a5b, 0x052b, 0x0a95, 0x0b2a, 0x0b55, 0x055c,
    0x04bd, 0x023d, 0x091d, 0x0a95, 0x0b4a, 0x0b5a, 0x056d, 0x02b6, 0x093b, 0x049b, 0x0655, 0x06a9,
    0x0754, 0x0b6a, 0x056c, 0x0aad, 0x0555, 0x0b29, 0x0b92, 0x0ba9, 0x05d4, 0x0ada, 0x055a, 0x0aab,
    0x0595, 0x0749, 0x0764, 0x0baa, 0x05b5, 0x02b6, 0x0a56, 0x0e4d, 0x0b25, 0x0b52, 0x0b6a, 0x05ad,
    0x02ae, 0x092f, 0x0497, 0x064b, 0x06a5, 0x06ac, 0x0ad6, 0x055d, 0x049d, 0x0a4d, 0x0d16, 0x0d95,
    0x05aa, 0x05b5, 0x02da, 0x095b, 0x04ad, 0x0595, 0x06ca, 0x06e4, 0x0aea, 0x04f5, 0x02b6, 0x0956,
    0x0aaa, 0x0b54, 0x0bd2, 0x05d9, 0x02ea, 0x096d, 0x04ad, 0x0a95, 0x0b4a, 0x0ba5, 0x05b2, 0x09b5,
    0x04d6, 0x0a97, 0x0547, 0x0693, 0x0749, 0x0b55, 0x056a, 0x0a6b, 0x052b, 0x0a8b, 0x0d46, 0x0da3,
    0x05ca, 0x0ad6, 0x04db, 0x026b, 0x094b, 0x0aa5, 0x0b52, 0x0b69, 0x0575, 0x0176, 0x08b7, 0x025b,
    0x052b, 0x0565, 0x05b4, 0x09da, 0x04ed, 0x016d, 0x08b6, 0x0aa6, 0x0d52, 0x0da9, 0x05d4, 0x0ada,
    0x095b, 0x04ab, 0x0653, 0x0729, 0x0762, 0x0ba9, 0x05b2, 0x0ab5, 0x0555, 0x0b25, 0x0d92, 0x0ec9,
    0x06d2, 0x0ae9, 0x056b, 0x04ab, 0x0a55, 0x0d29, 0x0d54, 0x0daa, 0x09b5, 0x04ba, 0x0a3b, 0x049b,
    0x0a4d, 0x0aaa, 0x0ad5, 0x02da, 0x095d, 0x045e, 0x0a2e, 0x0c9a, 0x0d55, 0x06b2, 0x06b9, 0x04ba,
    0x0a5d, 0x052d, 0x0a95, 0x0b52, 0x0ba8, 0x0bb4, 0x05b9, 0x02da, 0x095a, 0x0b4a, 0x0da4, 0x0ed1,
    0x06e8, 0x0b6a, 0x056d, 0x0535, 0x0695, 0x0d4a, 0x0da8, 0x0dd4, 0x06da, 0x055b, 0x029d, 0x062b,
    0x0b15, 0x0b4a, 0x0b95, 0x05aa, 0x0aae, 0x092e, 0x0c8f, 0x0527, 0x0695, 0x06aa, 0x0ad6, 0x055d,
    0x029d,
];

fn isl_umalqura_month_len(year: i32, month: u8) -> u8 {
    if (UMALQURA_YEAR_START..=UMALQURA_YEAR_END).contains(&year) && (1..=12).contains(&month) {
        let mask = UMALQURA_MONTH_LENGTHS[(year - UMALQURA_YEAR_START) as usize];
        if (mask & (1u16 << (12 - month))) != 0 {
            30
        } else {
            29
        }
    } else if month == 12 {
        if isl_is_leap_year(year) { 30 } else { 29 }
    } else if month % 2 == 1 {
        30
    } else {
        29
    }
}

fn isl_umalqura_days_in_year(year: i32) -> u16 {
    if (UMALQURA_YEAR_START..=UMALQURA_YEAR_END).contains(&year) {
        let mask = UMALQURA_MONTH_LENGTHS[(year - UMALQURA_YEAR_START) as usize];
        348 + mask.count_ones() as u16
    } else if isl_is_leap_year(year) {
        355
    } else {
        354
    }
}

fn isl_umalqura_is_leap_year(year: i32) -> bool {
    isl_umalqura_days_in_year(year) == 355
}

fn isl_umalqura_year_start_epoch_day(year: i32) -> i64 {
    if (UMALQURA_YEAR_START..=UMALQURA_YEAR_END).contains(&year) {
        let mut days = UMALQURA_EPOCH_DAY;
        for y in UMALQURA_YEAR_START..year {
            days += i64::from(isl_umalqura_days_in_year(y));
        }
        days
    } else if year > UMALQURA_YEAR_END {
        let mut days = isl_umalqura_year_start_epoch_day(UMALQURA_YEAR_END)
            + i64::from(isl_umalqura_days_in_year(UMALQURA_YEAR_END));
        days += isl_days_before_year(i64::from(year))
            - isl_days_before_year(i64::from(UMALQURA_YEAR_END + 1));
        days
    } else {
        ISLAMIC_CIVIL_EPOCH_DAY + isl_days_before_year(i64::from(year))
    }
}

fn isl_umalqura_to_epoch_days(year: i32, month: u8, day: u8) -> i64 {
    let mut days = isl_umalqura_year_start_epoch_day(year);
    for m in 1..month {
        days += i64::from(isl_umalqura_month_len(year, m));
    }
    days + i64::from(day - 1)
}

fn epoch_days_to_isl_umalqura(days: i64) -> (i32, u8, u8) {
    let table_end = isl_umalqura_year_start_epoch_day(UMALQURA_YEAR_END)
        + i64::from(isl_umalqura_days_in_year(UMALQURA_YEAR_END));
    if days >= UMALQURA_EPOCH_DAY && days < table_end {
        let mut rem = days - UMALQURA_EPOCH_DAY;
        for (i, &mask) in UMALQURA_MONTH_LENGTHS.iter().enumerate() {
            let ylen = 348 + mask.count_ones() as i64;
            if rem < ylen {
                let year = UMALQURA_YEAR_START + i as i32;
                for m in 1..=12u8 {
                    let mlen = if (mask & (1u16 << (12 - m))) != 0 {
                        30i64
                    } else {
                        29i64
                    };
                    if rem < mlen {
                        return (year, m, (rem + 1) as u8);
                    }
                    rem -= mlen;
                }
            }
            rem -= ylen;
        }
    }
    epoch_days_to_isl(days, ISLAMIC_CIVIL_EPOCH_DAY)
}

fn isl_days_before_year(year: i64) -> i64 {
    (year - 1) * 354 + (3 + 11 * year).div_euclid(30)
}

fn isl_days_before_month(month: u8) -> i64 {
    29 * i64::from(month - 1) + i64::from(month / 2)
}

fn isl_to_epoch_days(year: i32, month: u8, day: u8, epoch: i64) -> i64 {
    epoch
        + isl_days_before_year(i64::from(year))
        + isl_days_before_month(month)
        + i64::from(day - 1)
}

fn epoch_days_to_isl(days: i64, epoch: i64) -> (i32, u8, u8) {
    let rel = days - epoch;
    let y = (30 * rel + 10_646).div_euclid(10_631);
    let doy = rel - isl_days_before_year(y);
    let mut m = ((doy * 11 + 330).div_euclid(325)).clamp(1, 12) as u8;
    while m > 1 && isl_days_before_month(m) > doy {
        m -= 1;
    }
    while m < 12 && isl_days_before_month(m + 1) <= doy {
        m += 1;
    }
    let d = doy - isl_days_before_month(m) + 1;
    (y as i32, m, d as u8)
}

// --- Indian National (Saka) calendar ---

fn indian_start_epoch_day(cal_y: i32) -> i64 {
    let iso_y = cal_y + 78;
    epoch_days_from_ymd(iso_y, 3, if is_leap_year(iso_y) { 21 } else { 22 })
}

fn indian_days_in_month(cal_y: i32, cal_m: u8) -> u8 {
    match cal_m {
        1 => {
            if is_leap_year(cal_y + 78) {
                31
            } else {
                30
            }
        }
        2..=6 => 31,
        _ => 30,
    }
}

fn indian_to_epoch_days(cal_y: i32, cal_m: u8, cal_d: u8) -> i64 {
    let mut doy = i64::from(cal_d - 1);
    for m in 1..cal_m {
        doy += i64::from(indian_days_in_month(cal_y, m));
    }
    indian_start_epoch_day(cal_y) + doy
}

fn epoch_days_to_indian(days: i64) -> (i32, u8, u8) {
    let (iso_y, _, _) = ymd_from_epoch_days(days);
    let mut cy = iso_y - 78;
    let mut start = indian_start_epoch_day(cy);
    if days < start {
        cy -= 1;
        start = indian_start_epoch_day(cy);
    }
    let mut doy = days - start;
    let mut cm = 1u8;
    for m in 1..=12u8 {
        let dim = i64::from(indian_days_in_month(cy, m));
        if doy < dim {
            cm = m;
            break;
        }
        doy -= dim;
    }
    (cy, cm, (doy + 1) as u8)
}

// --- Persian (Solar Hijri / Jalali: Iranian authority table 1206-1498 AP, Birashk elsewhere) ---

const PERSIAN_AUTH_START_YEAR: i32 = 1206;
const PERSIAN_AUTH_END_YEAR: i32 = 1498;
const PERSIAN_AUTH_START_RD: i64 = 667_013; // 1206-01-01 AP = 1827-03-22 CE
const PERSIAN_AUTH_END_RD: i64 = 774_029; // 1499-01-01 AP = 2120-03-21 CE
// Iranian calendar authority leap years for 1206..=1498 AP (bit i = year 1206 + i).
// Joins seamlessly with the Birashk 2820-year cycle at both 1206 and 1499 (diff = 0).
const PERSIAN_AUTH_LEAP_BITS: [u64; 5] = [
    0x2222_2221_1111_1110,
    0x8888_8884_4444_4442,
    0x2222_2211_1111_1108,
    0x8888_8844_4444_4422,
    0x0000_0011_1111_1088,
];

fn persian_auth_leap_before(offset: usize) -> i64 {
    let mut count = 0u32;
    let full = offset / 64;
    let rem = offset % 64;
    for &word in &PERSIAN_AUTH_LEAP_BITS[..full] {
        count += word.count_ones();
    }
    if rem > 0 {
        count += (PERSIAN_AUTH_LEAP_BITS[full] & ((1u64 << rem) - 1)).count_ones();
    }
    i64::from(count)
}

fn persian_is_leap_year(cal_y: i32) -> bool {
    if (PERSIAN_AUTH_START_YEAR..=PERSIAN_AUTH_END_YEAR).contains(&cal_y) {
        let idx = (cal_y - PERSIAN_AUTH_START_YEAR) as usize;
        return (PERSIAN_AUTH_LEAP_BITS[idx / 64] >> (idx % 64)) & 1 != 0;
    }
    let epbase = i64::from(cal_y) - 474;
    let y_mod = 474 + epbase.rem_euclid(2820);
    ((y_mod + 38) * 682).rem_euclid(2816) < 682
}

fn persian_to_rd(cal_y: i32, cal_m: u8, cal_d: u8) -> i64 {
    let mdays = if cal_m <= 7 {
        i64::from(cal_m - 1) * 31
    } else {
        i64::from(cal_m - 1) * 30 + 6
    };
    if (PERSIAN_AUTH_START_YEAR..=PERSIAN_AUTH_END_YEAR).contains(&cal_y) {
        let off = (cal_y - PERSIAN_AUTH_START_YEAR) as usize;
        return PERSIAN_AUTH_START_RD
            + (off as i64) * 365
            + persian_auth_leap_before(off)
            + mdays
            + i64::from(cal_d - 1);
    }
    let epbase = i64::from(cal_y) - 474;
    let epyear = 474 + epbase.rem_euclid(2820);
    226_895
        + i64::from(cal_d)
        + mdays
        + (epyear * 682 - 110).div_euclid(2816)
        + (epyear - 1) * 365
        + epbase.div_euclid(2820) * 1_029_983
}

fn persian_to_epoch_days(cal_y: i32, cal_m: u8, cal_d: u8) -> i64 {
    persian_to_rd(cal_y, cal_m, cal_d) - UNIX_EPOCH_RD
}

fn epoch_days_to_persian(days: i64) -> (i32, u8, u8) {
    let rd = days + UNIX_EPOCH_RD;
    let cy = if (PERSIAN_AUTH_START_RD..PERSIAN_AUTH_END_RD).contains(&rd) {
        let mut lo = PERSIAN_AUTH_START_YEAR;
        let mut hi = PERSIAN_AUTH_END_YEAR;
        while lo < hi {
            let mid = lo + (hi - lo + 1) / 2;
            if persian_to_rd(mid, 1, 1) <= rd {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo
    } else {
        let d0 = rd - PERSIAN_475_RD;
        let n2820 = d0.div_euclid(1_029_983);
        let d1 = d0.rem_euclid(1_029_983);
        let ycycle = if d1 == 1_029_982 {
            2820
        } else {
            let aux1 = d1.div_euclid(366);
            let aux2 = d1.rem_euclid(366);
            (2134 * aux1 + 2816 * aux2 + 2815).div_euclid(1_028_522) + aux1 + 1
        };
        (ycycle + 2820 * n2820 + 474) as i32
    };
    let yday = rd - persian_to_rd(cy, 1, 1);
    let (cm, cd) = if yday < 186 {
        (
            (yday.div_euclid(31) + 1) as u8,
            (yday.rem_euclid(31) + 1) as u8,
        )
    } else {
        (
            ((yday - 186).div_euclid(30) + 7) as u8,
            ((yday - 186).rem_euclid(30) + 1) as u8,
        )
    };
    (cy, cm, cd)
}

fn persian_days_in_month(cal_y: i32, cal_m: u8) -> u8 {
    match cal_m {
        1..=6 => 31,
        7..=11 => 30,
        _ => {
            if persian_is_leap_year(cal_y) {
                30
            } else {
                29
            }
        }
    }
}

// --- Hebrew (Dershowitz-Reingold exact arithmetic, Temporal/CLDR Tishri=1 month numbering) ---

fn hebrew_is_leap_year(cal_y: i32) -> bool {
    (7 * i64::from(cal_y) + 1).rem_euclid(19) < 7
}

fn hebrew_calendar_elapsed_days(cal_y: i64) -> i64 {
    let months_elapsed = (235 * cal_y - 234).div_euclid(19);
    let parts_elapsed = 12_084 + 13_753 * months_elapsed;
    let mut days = months_elapsed * 29 + parts_elapsed.div_euclid(25_920);
    if (3 * (days + 1)).rem_euclid(7) < 3 {
        days += 1;
    }
    days
}

fn hebrew_year_length_correction(cal_y: i64) -> i64 {
    let ny0 = hebrew_calendar_elapsed_days(cal_y - 1);
    let ny1 = hebrew_calendar_elapsed_days(cal_y);
    let ny2 = hebrew_calendar_elapsed_days(cal_y + 1);
    if ny2 - ny1 == 356 {
        2
    } else if ny1 - ny0 == 382 {
        1
    } else {
        0
    }
}

fn hebrew_new_year_rd(cal_y: i32) -> i64 {
    let y = i64::from(cal_y);
    HEBREW_EPOCH_RD + hebrew_calendar_elapsed_days(y) + hebrew_year_length_correction(y)
}

fn hebrew_days_in_year(cal_y: i32) -> u16 {
    (hebrew_new_year_rd(cal_y + 1) - hebrew_new_year_rd(cal_y)) as u16
}

fn hebrew_months_in_year(cal_y: i32) -> u8 {
    if hebrew_is_leap_year(cal_y) { 13 } else { 12 }
}

fn hebrew_month_len(cal_y: i32, cal_m: u8) -> u8 {
    let diy = hebrew_days_in_year(cal_y);
    let long_heshvan = diy % 10 == 5;
    let short_kislev = diy % 10 == 3;
    let leap = hebrew_is_leap_year(cal_y);
    match cal_m {
        1 | 5 => 30,
        2 => {
            if long_heshvan {
                30
            } else {
                29
            }
        }
        3 => {
            if short_kislev {
                29
            } else {
                30
            }
        }
        4 => 29,
        6 => {
            if leap {
                30
            } else {
                29
            }
        }
        7 => {
            if leap {
                29
            } else {
                30
            }
        }
        8 => {
            if leap {
                30
            } else {
                29
            }
        }
        9 => {
            if leap {
                29
            } else {
                30
            }
        }
        10 => {
            if leap {
                30
            } else {
                29
            }
        }
        11 => {
            if leap {
                29
            } else {
                30
            }
        }
        12 => {
            if leap {
                30
            } else {
                29
            }
        }
        13 => 29,
        _ => 29,
    }
}

fn hebrew_to_epoch_days(cal_y: i32, cal_m: u8, cal_d: u8) -> i64 {
    let mut doy = i64::from(cal_d - 1);
    for m in 1..cal_m {
        doy += i64::from(hebrew_month_len(cal_y, m));
    }
    hebrew_new_year_rd(cal_y) + doy - UNIX_EPOCH_RD
}

fn epoch_days_to_hebrew(days: i64) -> (i32, u8, u8) {
    let rd = days + UNIX_EPOCH_RD;
    let mut cy = (((rd - HEBREW_EPOCH_RD) * 98_496).div_euclid(35_975_351)) as i32;
    while hebrew_new_year_rd(cy + 1) <= rd {
        cy += 1;
    }
    while hebrew_new_year_rd(cy) > rd {
        cy -= 1;
    }
    let mut doy = rd - hebrew_new_year_rd(cy);
    let max_m = hebrew_months_in_year(cy);
    let mut cm = 1u8;
    for m in 1..=max_m {
        let dim = i64::from(hebrew_month_len(cy, m));
        if doy < dim {
            cm = m;
            break;
        }
        doy -= dim;
    }
    (cy, cm, (doy + 1) as u8)
}

// --- Chinese / Dangi lunisolar calendars (Meeus Ch. 25 & Ch. 49) ---

fn lunisolar_tz_hours(calendar: &str) -> Option<f64> {
    match calendar {
        "chinese" => Some(8.0),
        "dangi" => Some(9.0),
        _ => None,
    }
}

fn new_moon_jde(k: i64) -> f64 {
    let kf = k as f64;
    let t = kf / 1236.85;
    let t2 = t * t;
    let t3 = t2 * t;
    let t4 = t3 * t;
    let jde = 2_451_550.097_66 + 29.530_588_861 * kf + 0.000_154_37 * t2 - 0.000_000_150 * t3
        + 0.000_000_000_73 * t4;
    let m = (2.5534 + 29.105_356_70 * kf - 0.000_001_4 * t2 - 0.000_000_11 * t3)
        .rem_euclid(360.0)
        .to_radians();
    let mp = (201.5643 + 385.816_935_28 * kf + 0.010_758_2 * t2 + 0.000_012_38 * t3
        - 0.000_000_058 * t4)
        .rem_euclid(360.0)
        .to_radians();
    let f = (160.7108 + 390.670_502_84 * kf - 0.001_611_8 * t2 - 0.000_002_27 * t3
        + 0.000_000_011 * t4)
        .rem_euclid(360.0)
        .to_radians();
    let om = (125.044_52 - 1_934.136_261 * t + 0.002_070_8 * t2 + t3 / 450_000.0)
        .rem_euclid(360.0)
        .to_radians();
    let e = 1.0 - 0.002_516 * t - 0.000_007_4 * t2;
    let corr = -0.407_20 * mp.sin()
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
        - 0.000_17 * om.sin()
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
    jde + corr
}

fn sun_apparent_lon(jde: f64) -> f64 {
    let t = (jde - 2_451_545.0) / 36_525.0;
    let t2 = t * t;
    let l0 = (280.466_46 + 36_000.769_83 * t + 0.000_303_2 * t2).rem_euclid(360.0);
    let m = (357.529_11 + 35_999.050_29 * t - 0.000_153_7 * t2)
        .rem_euclid(360.0)
        .to_radians();
    let c = (1.914_602 - 0.004_817 * t - 0.000_014 * t2) * m.sin()
        + (0.019_993 - 0.000_101 * t) * (2.0 * m).sin()
        + 0.000_289 * (3.0 * m).sin();
    let om = (125.04 - 1934.136 * t).to_radians();
    (l0 + c - 0.005_69 - 0.004_78 * om.sin()).rem_euclid(360.0)
}

fn major_solar_term_index(jde: f64) -> u8 {
    ((sun_apparent_lon(jde) / 30.0).floor() as i32).rem_euclid(12) as u8
}

fn jde_to_local_day(jde: f64, tz_hours: f64) -> i64 {
    let year = 2000.0 + (jde - 2_451_545.0) / 365.25;
    let dt_sec = if (1900.0..=2100.0).contains(&year) {
        let t = year - 2000.0;
        62.92 + 0.322_17 * t + 0.005_589 * t * t
    } else {
        65.0
    };
    let jd_local = jde - dt_sec / 86_400.0 + tz_hours / 24.0;
    (jd_local + 0.5).floor() as i64 - 2_440_588
}

fn jde_local_midnight(epoch_day: i64, tz_hours: f64) -> f64 {
    epoch_day as f64 + 2_440_588.0 - 0.5 - tz_hours / 24.0 + 65.0 / 86_400.0
}

fn new_moon_k_at_or_before(epoch_day: i64, tz_hours: f64) -> i64 {
    let jd_est = epoch_day as f64 + 2_440_588.0 - 0.5 - tz_hours / 24.0;
    let mut k = ((jd_est - 2_451_550.097_66) / 29.530_588_861).floor() as i64;
    while jde_to_local_day(new_moon_jde(k), tz_hours) > epoch_day {
        k -= 1;
    }
    while jde_to_local_day(new_moon_jde(k + 1), tz_hours) <= epoch_day {
        k += 1;
    }
    k
}

fn winter_solstice_day(iso_year: i32, tz_hours: f64) -> i64 {
    let mut jde = 2_451_545.0 + 365.242_19 * f64::from(iso_year - 2000) + 355.0;
    for _ in 0..5 {
        let lon = sun_apparent_lon(jde);
        let diff = (270.0 - lon + 180.0).rem_euclid(360.0) - 180.0;
        jde += diff / 0.985_647_36;
    }
    jde_to_local_day(jde, tz_hours)
}

fn lunisolar_month_has_major_term(k: i64, tz_hours: f64) -> bool {
    let d0 = jde_to_local_day(new_moon_jde(k), tz_hours);
    let d1 = jde_to_local_day(new_moon_jde(k + 1), tz_hours);
    major_solar_term_index(jde_local_midnight(d0, tz_hours))
        != major_solar_term_index(jde_local_midnight(d1, tz_hours))
}

fn lunisolar_year_start_k(cal_y: i32, tz_hours: f64) -> i64 {
    let ws_prev = winter_solstice_day(cal_y - 1, tz_hours);
    let ws_curr = winter_solstice_day(cal_y, tz_hours);
    let k_m11_prev = new_moon_k_at_or_before(ws_prev, tz_hours);
    let k_m11_curr = new_moon_k_at_or_before(ws_curr, tz_hours);
    let mut leap_pos = 0u8;
    if k_m11_curr - k_m11_prev == 13 {
        for i in 1..=12u8 {
            if !lunisolar_month_has_major_term(k_m11_prev + i64::from(i), tz_hours) {
                leap_pos = i;
                break;
            }
        }
    }
    if leap_pos == 1 || leap_pos == 2 {
        k_m11_prev + 3
    } else {
        k_m11_prev + 2
    }
}

/// Returns `(start_epoch_day, n_months, leap_month, month_lens)`.
/// `leap_month` is 0 if non-leap, or the 1-based ordinal number of the repeated regular month.
fn lunisolar_year_info(cal_y: i32, tz_hours: f64) -> (i64, u8, u8, [u8; 13]) {
    let k0 = lunisolar_year_start_k(cal_y, tz_hours);
    let k1 = lunisolar_year_start_k(cal_y + 1, tz_hours);
    let n_months = (k1 - k0).clamp(12, 13) as u8;
    let mut starts = [0i64; 14];
    for (i, slot) in starts
        .iter_mut()
        .take(usize::from(n_months) + 1)
        .enumerate()
    {
        *slot = jde_to_local_day(new_moon_jde(k0 + i as i64), tz_hours);
    }
    let mut lens = [0u8; 13];
    for i in 0..usize::from(n_months) {
        lens[i] = (starts[i + 1] - starts[i]) as u8;
    }
    let mut leap_month = 0u8;
    if n_months == 13 {
        // Per the Chinese calendar rule (including the 2033 case), a leap month only
        // exists in a winter-solstice-to-winter-solstice cycle (sui) with 13 months,
        // and is the first month lacking a major solar term in that cycle.
        let k_m11_prev =
            new_moon_k_at_or_before(winter_solstice_day(cal_y - 1, tz_hours), tz_hours);
        let k_m11_curr = new_moon_k_at_or_before(winter_solstice_day(cal_y, tz_hours), tz_hours);
        let k_m11_next =
            new_moon_k_at_or_before(winter_solstice_day(cal_y + 1, tz_hours), tz_hours);
        let find_leap_in_sui = |k_start: i64, k_end: i64| -> Option<i64> {
            if k_end - k_start != 13 {
                return None;
            }
            for i in 1..=12i64 {
                let k = k_start + i;
                if !lunisolar_month_has_major_term(k, tz_hours) {
                    return Some(k);
                }
            }
            None
        };
        let k_leap = find_leap_in_sui(k_m11_prev, k_m11_curr)
            .filter(|&k| k >= k0 && k < k1)
            .or_else(|| find_leap_in_sui(k_m11_curr, k_m11_next).filter(|&k| k >= k0 && k < k1));
        if let Some(k) = k_leap {
            leap_month = (k - k0) as u8;
        }
    }
    (starts[0], n_months, leap_month, lens)
}

fn lunisolar_month_code(cal_y: i32, cal_m: u8, tz_hours: f64) -> String {
    let (_, _, leap, _) = lunisolar_year_info(cal_y, tz_hours);
    if leap == 0 || cal_m <= leap {
        format!("M{cal_m:02}")
    } else if cal_m == leap + 1 {
        format!("M{leap:02}L")
    } else {
        format!("M{:02}", cal_m - 1)
    }
}

fn lunisolar_month_code_key(cal_y: i32, cal_m: u8, tz_hours: f64) -> (u8, bool) {
    let (_, _, leap, _) = lunisolar_year_info(cal_y, tz_hours);
    if leap == 0 || cal_m <= leap {
        (cal_m, false)
    } else if cal_m == leap + 1 {
        (leap, true)
    } else {
        (cal_m - 1, false)
    }
}

fn lunisolar_to_epoch_days(cal_y: i32, cal_m: u8, cal_d: u8, tz_hours: f64) -> i64 {
    let (start, n_months, _, lens) = lunisolar_year_info(cal_y, tz_hours);
    let m_idx = usize::from(cal_m.saturating_sub(1)).min(usize::from(n_months) - 1);
    let mut doy = i64::from(cal_d) - 1;
    for &l in lens.iter().take(m_idx) {
        doy += i64::from(l);
    }
    start + doy
}

fn epoch_days_to_lunisolar(days: i64, tz_hours: f64) -> (i32, u8, u8) {
    let (approx_y, _, _) = ymd_from_epoch_days(days);
    for cy in (approx_y - 1)..=(approx_y + 1) {
        let (start, n_months, _, lens) = lunisolar_year_info(cy, tz_hours);
        let mut doy = days - start;
        if doy < 0 {
            continue;
        }
        let total: i64 = lens
            .iter()
            .take(usize::from(n_months))
            .map(|&l| i64::from(l))
            .sum();
        if doy >= total {
            continue;
        }
        for (i, &l) in lens.iter().take(usize::from(n_months)).enumerate() {
            let li = i64::from(l);
            if doy < li {
                return (cy, (i + 1) as u8, (doy + 1) as u8);
            }
            doy -= li;
        }
    }
    (approx_y, 1, 1)
}

fn hebrew_month_code_key(cal_y: i32, cal_m: u8) -> (u8, bool) {
    if hebrew_is_leap_year(cal_y) {
        if cal_m <= 5 {
            (cal_m, false)
        } else if cal_m == 6 {
            (5, true)
        } else {
            (cal_m - 1, false)
        }
    } else {
        (cal_m, false)
    }
}

fn cal_month_code(calendar: &str, cal_y: i32, cal_m: u8) -> String {
    if calendar == "hebrew" && hebrew_is_leap_year(cal_y) {
        if cal_m <= 5 {
            format!("M{cal_m:02}")
        } else if cal_m == 6 {
            "M05L".to_string()
        } else {
            format!("M{:02}", cal_m - 1)
        }
    } else if let Some(tz) = lunisolar_tz_hours(calendar) {
        lunisolar_month_code(cal_y, cal_m, tz)
    } else {
        format!("M{cal_m:02}")
    }
}

fn cal_is_leap_year(calendar: &str, cal_y: i32) -> bool {
    if eth_epoch_day(calendar).is_some() {
        cal_y.rem_euclid(4) == 3
    } else if isl_epoch_day(calendar).is_some() {
        if calendar == "islamic-umalqura" {
            isl_umalqura_is_leap_year(cal_y)
        } else {
            isl_is_leap_year(cal_y)
        }
    } else if calendar == "indian" {
        is_leap_year(cal_y + 78)
    } else if calendar == "persian" {
        persian_is_leap_year(cal_y)
    } else if calendar == "hebrew" {
        hebrew_is_leap_year(cal_y)
    } else if let Some(tz) = lunisolar_tz_hours(calendar) {
        lunisolar_year_info(cal_y, tz).1 == 13
    } else {
        is_leap_year(iso_year_from_calendar_year(calendar, cal_y))
    }
}

fn cal_months_in_year(calendar: &str, cal_y: i32) -> u8 {
    if eth_epoch_day(calendar).is_some() {
        13
    } else if calendar == "hebrew" {
        hebrew_months_in_year(cal_y)
    } else if let Some(tz) = lunisolar_tz_hours(calendar) {
        lunisolar_year_info(cal_y, tz).1
    } else {
        12
    }
}

fn cal_days_in_month(calendar: &str, cal_y: i32, cal_m: u8) -> u8 {
    if eth_epoch_day(calendar).is_some() {
        if cal_m == 13 {
            if cal_y.rem_euclid(4) == 3 { 6 } else { 5 }
        } else {
            30
        }
    } else if calendar == "islamic-umalqura" {
        isl_umalqura_month_len(cal_y, cal_m)
    } else if isl_epoch_day(calendar).is_some() {
        if cal_m == 12 {
            if isl_is_leap_year(cal_y) { 30 } else { 29 }
        } else if cal_m % 2 == 1 {
            30
        } else {
            29
        }
    } else if calendar == "indian" {
        indian_days_in_month(cal_y, cal_m)
    } else if calendar == "persian" {
        persian_days_in_month(cal_y, cal_m)
    } else if calendar == "hebrew" {
        hebrew_month_len(cal_y, cal_m)
    } else if let Some(tz) = lunisolar_tz_hours(calendar) {
        let (_, n_months, _, lens) = lunisolar_year_info(cal_y, tz);
        if cal_m >= 1 && cal_m <= n_months {
            lens[usize::from(cal_m - 1)]
        } else {
            29
        }
    } else {
        days_in_month(iso_year_from_calendar_year(calendar, cal_y), cal_m)
    }
}

fn cal_days_in_year(calendar: &str, cal_y: i32) -> u16 {
    if eth_epoch_day(calendar).is_some() {
        if cal_y.rem_euclid(4) == 3 { 366 } else { 365 }
    } else if calendar == "islamic-umalqura" {
        isl_umalqura_days_in_year(cal_y)
    } else if isl_epoch_day(calendar).is_some() {
        if isl_is_leap_year(cal_y) { 355 } else { 354 }
    } else if calendar == "indian" {
        if is_leap_year(cal_y + 78) { 366 } else { 365 }
    } else if calendar == "persian" {
        if persian_is_leap_year(cal_y) {
            366
        } else {
            365
        }
    } else if calendar == "hebrew" {
        hebrew_days_in_year(cal_y)
    } else if let Some(tz) = lunisolar_tz_hours(calendar) {
        let (_, n_months, _, lens) = lunisolar_year_info(cal_y, tz);
        lens.iter()
            .take(usize::from(n_months))
            .map(|&l| u16::from(l))
            .sum()
    } else {
        days_in_year(iso_year_from_calendar_year(calendar, cal_y))
    }
}

fn cal_day_of_year(calendar: &str, cal_y: i32, cal_m: u8, cal_d: u8) -> u16 {
    if eth_epoch_day(calendar).is_some() {
        30 * u16::from(cal_m - 1) + u16::from(cal_d)
    } else if calendar == "islamic-umalqura" {
        let mut doy = u16::from(cal_d);
        for m in 1..cal_m {
            doy += u16::from(isl_umalqura_month_len(cal_y, m));
        }
        doy
    } else if isl_epoch_day(calendar).is_some() {
        isl_days_before_month(cal_m) as u16 + u16::from(cal_d)
    } else if calendar == "indian" {
        let mut doy = u16::from(cal_d);
        for m in 1..cal_m {
            doy += u16::from(indian_days_in_month(cal_y, m));
        }
        doy
    } else if calendar == "persian" {
        if cal_m <= 7 {
            31 * u16::from(cal_m - 1) + u16::from(cal_d)
        } else {
            186 + 30 * u16::from(cal_m - 7) + u16::from(cal_d)
        }
    } else if calendar == "hebrew" {
        let mut doy = u16::from(cal_d);
        for m in 1..cal_m {
            doy += u16::from(hebrew_month_len(cal_y, m));
        }
        doy
    } else if let Some(tz) = lunisolar_tz_hours(calendar) {
        let (_, n_months, _, lens) = lunisolar_year_info(cal_y, tz);
        let mut doy = u16::from(cal_d);
        for &l in lens
            .iter()
            .take(usize::from(cal_m.saturating_sub(1)).min(usize::from(n_months)))
        {
            doy += u16::from(l);
        }
        doy
    } else {
        let iso_y = iso_year_from_calendar_year(calendar, cal_y);
        day_of_year(iso_y, cal_m, cal_d)
    }
}

pub(crate) fn iso_to_cal_ymd(
    calendar: &str,
    iso_year: i32,
    iso_month: u8,
    iso_day: u8,
) -> (i32, u8, u8) {
    if let Some(epoch) = eth_epoch_day(calendar) {
        return epoch_days_to_eth(epoch_days_from_ymd(iso_year, iso_month, iso_day), epoch);
    }
    if calendar == "islamic-umalqura" {
        return epoch_days_to_isl_umalqura(epoch_days_from_ymd(iso_year, iso_month, iso_day));
    }
    if let Some(epoch) = isl_epoch_day(calendar) {
        return epoch_days_to_isl(epoch_days_from_ymd(iso_year, iso_month, iso_day), epoch);
    }
    if calendar == "indian" {
        return epoch_days_to_indian(epoch_days_from_ymd(iso_year, iso_month, iso_day));
    }
    if calendar == "persian" {
        return epoch_days_to_persian(epoch_days_from_ymd(iso_year, iso_month, iso_day));
    }
    if calendar == "hebrew" {
        return epoch_days_to_hebrew(epoch_days_from_ymd(iso_year, iso_month, iso_day));
    }
    if let Some(tz) = lunisolar_tz_hours(calendar) {
        return epoch_days_to_lunisolar(epoch_days_from_ymd(iso_year, iso_month, iso_day), tz);
    }
    (
        calendar_display_year(calendar, iso_year),
        iso_month,
        iso_day,
    )
}

fn cal_to_iso_ymd(calendar: &str, cal_y: i32, cal_m: u8, cal_d: u8) -> (i32, u8, u8) {
    if let Some(epoch) = eth_epoch_day(calendar) {
        return ymd_from_epoch_days(eth_to_epoch_days(cal_y, cal_m, cal_d, epoch));
    }
    if calendar == "islamic-umalqura" {
        return ymd_from_epoch_days(isl_umalqura_to_epoch_days(cal_y, cal_m, cal_d));
    }
    if let Some(epoch) = isl_epoch_day(calendar) {
        return ymd_from_epoch_days(isl_to_epoch_days(cal_y, cal_m, cal_d, epoch));
    }
    if calendar == "indian" {
        return ymd_from_epoch_days(indian_to_epoch_days(cal_y, cal_m, cal_d));
    }
    if calendar == "persian" {
        return ymd_from_epoch_days(persian_to_epoch_days(cal_y, cal_m, cal_d));
    }
    if calendar == "hebrew" {
        return ymd_from_epoch_days(hebrew_to_epoch_days(cal_y, cal_m, cal_d));
    }
    if let Some(tz) = lunisolar_tz_hours(calendar) {
        return ymd_from_epoch_days(lunisolar_to_epoch_days(cal_y, cal_m, cal_d, tz));
    }
    (iso_year_from_calendar_year(calendar, cal_y), cal_m, cal_d)
}

/// Normalizes a calendar identifier.
fn normalize_calendar(raw: Option<&str>) -> EcmaResult<String> {
    match raw {
        None => Ok(ISO_CALENDAR.to_string()),
        Some(s) if s.eq_ignore_ascii_case(ISO_CALENDAR) => Ok(ISO_CALENDAR.to_string()),
        Some(s) if s.eq_ignore_ascii_case("gregory") => Ok("gregory".to_string()),
        Some(s) if s.eq_ignore_ascii_case("buddhist") => Ok("buddhist".to_string()),
        Some(s) if s.eq_ignore_ascii_case("roc") => Ok("roc".to_string()),
        Some(s) if s.eq_ignore_ascii_case("japanese") => Ok("japanese".to_string()),
        Some(s) if s.eq_ignore_ascii_case("coptic") => Ok("coptic".to_string()),
        Some(s) if s.eq_ignore_ascii_case("ethiopic") => Ok("ethiopic".to_string()),
        Some(s) if s.eq_ignore_ascii_case("ethioaa") => Ok("ethioaa".to_string()),
        Some(s) if s.eq_ignore_ascii_case("ethiopic-amete-alem") => Ok("ethioaa".to_string()),
        Some(s) if s.eq_ignore_ascii_case("islamic-civil") => Ok("islamic-civil".to_string()),
        Some(s) if s.eq_ignore_ascii_case("islamicc") => Ok("islamic-civil".to_string()),
        Some(s) if s.eq_ignore_ascii_case("islamic-tbla") => Ok("islamic-tbla".to_string()),
        Some(s) if s.eq_ignore_ascii_case("islamic-umalqura") => Ok("islamic-umalqura".to_string()),
        Some(s) if s.eq_ignore_ascii_case("indian") => Ok("indian".to_string()),
        Some(s) if s.eq_ignore_ascii_case("hebrew") => Ok("hebrew".to_string()),
        Some(s) if s.eq_ignore_ascii_case("persian") => Ok("persian".to_string()),
        Some(s) if s.eq_ignore_ascii_case("chinese") => Ok("chinese".to_string()),
        Some(s) if s.eq_ignore_ascii_case("dangi") => Ok("dangi".to_string()),
        Some(s) => Err(EcmaError::RangeError(format!(
            "Unsupported calendar identifier: {s}"
        ))),
    }
}

/// Converts an ISO year to the display year in the given Gregorian-derived calendar.
fn calendar_display_year(calendar: &str, iso_year: i32) -> i32 {
    match calendar {
        "buddhist" => iso_year + 543,
        "roc" => iso_year - 1911,
        _ => iso_year,
    }
}

/// Converts a calendar year to the corresponding ISO year for Gregorian-derived calendars.
fn iso_year_from_calendar_year(calendar: &str, cal_year: i32) -> i32 {
    match calendar {
        "buddhist" => cal_year - 543,
        "roc" => cal_year + 1911,
        _ => cal_year,
    }
}

/// Returns `(era, eraYear)` for supported calendars, or `None` for `"iso8601"`.
fn calendar_era_and_year(
    calendar: &str,
    year: i32,
    month: u8,
    day: u8,
) -> Option<(&'static str, i32)> {
    match calendar {
        "gregory" => {
            if year >= 1 {
                Some(("ce", year))
            } else {
                Some(("bce", 1 - year))
            }
        }
        "buddhist" => Some(("be", year + 543)),
        "roc" => {
            if year >= 1912 {
                Some(("roc", year - 1911))
            } else {
                Some(("broc", 1912 - year))
            }
        }
        "japanese" => {
            let ymd = (year, month, day);
            if ymd >= (2019, 5, 1) {
                Some(("reiwa", year - 2018))
            } else if ymd >= (1989, 1, 8) {
                Some(("heisei", year - 1988))
            } else if ymd >= (1926, 12, 25) {
                Some(("showa", year - 1925))
            } else if ymd >= (1912, 7, 30) {
                Some(("taisho", year - 1911))
            } else if ymd >= (1873, 1, 1) {
                Some(("meiji", year - 1867))
            } else if year >= 1 {
                Some(("ce", year))
            } else {
                Some(("bce", 1 - year))
            }
        }
        "coptic" => {
            let (cy, _, _) = iso_to_cal_ymd(calendar, year, month, day);
            Some(("am", cy))
        }
        "ethiopic" => {
            let (cy, _, _) = iso_to_cal_ymd(calendar, year, month, day);
            if cy >= 1 {
                Some(("am", cy))
            } else {
                Some(("aa", cy + 5500))
            }
        }
        "ethioaa" => {
            let (cy, _, _) = iso_to_cal_ymd(calendar, year, month, day);
            Some(("aa", cy))
        }
        "islamic-civil" | "islamic-tbla" | "islamic-umalqura" => {
            let (cy, _, _) = iso_to_cal_ymd(calendar, year, month, day);
            if cy >= 1 {
                Some(("ah", cy))
            } else {
                Some(("bh", 1 - cy))
            }
        }
        "indian" => {
            let (cy, _, _) = iso_to_cal_ymd(calendar, year, month, day);
            Some(("shaka", cy))
        }
        "hebrew" => {
            let (cy, _, _) = iso_to_cal_ymd(calendar, year, month, day);
            Some(("am", cy))
        }
        "persian" => {
            let (cy, _, _) = iso_to_cal_ymd(calendar, year, month, day);
            Some(("ap", cy))
        }
        _ => None,
    }
}

/// Converts `(calendar, era, eraYear)` to a calendar year for arithmetic calendars.
fn cal_year_from_era(calendar: &str, era: &str, era_year: i32) -> EcmaResult<i32> {
    match (calendar, era) {
        ("coptic", "am") => Ok(era_year),
        ("ethiopic", "am") => Ok(era_year),
        ("ethiopic", "aa") => Ok(era_year - 5500),
        ("ethioaa", "aa") => Ok(era_year),
        ("islamic-civil" | "islamic-tbla" | "islamic-umalqura", "ah") => Ok(era_year),
        ("islamic-civil" | "islamic-tbla" | "islamic-umalqura", "bh") => Ok(1 - era_year),
        ("indian", "shaka") => Ok(era_year),
        ("hebrew", "am") => Ok(era_year),
        ("persian", "ap") => Ok(era_year),
        _ => Err(EcmaError::RangeError(format!(
            "Invalid era '{era}' for calendar '{calendar}'"
        ))),
    }
}

/// Converts `(calendar, era, eraYear)` to an ISO year. Era matching is case-sensitive.
fn iso_year_from_era(calendar: &str, era: &str, era_year: i32) -> EcmaResult<i32> {
    match (calendar, era) {
        ("gregory", "ce" | "ad") => Ok(era_year),
        ("gregory", "bce" | "bc") => Ok(1 - era_year),
        ("buddhist", "be") => Ok(era_year - 543),
        ("roc", "roc" | "minguo") => Ok(era_year + 1911),
        ("roc", "broc" | "before-roc") => Ok(1912 - era_year),
        ("japanese", "reiwa") => Ok(era_year + 2018),
        ("japanese", "heisei") => Ok(era_year + 1988),
        ("japanese", "showa") => Ok(era_year + 1925),
        ("japanese", "taisho") => Ok(era_year + 1911),
        ("japanese", "meiji") => Ok(era_year + 1867),
        ("japanese", "ce" | "ad") => Ok(era_year),
        ("japanese", "bce" | "bc") => Ok(1 - era_year),
        _ => Err(EcmaError::RangeError(format!(
            "Invalid era '{era}' for calendar '{calendar}'"
        ))),
    }
}

/// Resolves a calendar year (for arithmetic calendars) or ISO year (for ISO/Gregorian-derived)
/// from a property bag supporting `year` and/or `era` + `eraYear`.
fn resolve_year_from_bag(vm: &mut Vm, val: JsValue, calendar: &str) -> EcmaResult<i32> {
    let yv = vm.get_property(val, "year")?;
    if calendar == ISO_CALENDAR || lunisolar_tz_hours(calendar).is_some() {
        if yv.is_undefined() {
            return Err(EcmaError::TypeError("Missing year property".into()));
        }
        return req_i32(vm, yv);
    }
    let era_opt = opt_prop_str(vm, val, "era")?;
    let era_year_val = vm.get_property(val, "eraYear")?;
    let is_arith = is_arithmetic_calendar(calendar);
    let era_resolved = match (era_opt, era_year_val.is_undefined()) {
        (Some(era), false) => {
            let ey = req_i32(vm, era_year_val)?;
            let y = if is_arith {
                cal_year_from_era(calendar, &era, ey)?
            } else {
                iso_year_from_era(calendar, &era, ey)?
            };
            Some(y)
        }
        (Some(_), true) | (None, false) => {
            return Err(EcmaError::TypeError(
                "era and eraYear must both be provided".into(),
            ));
        }
        (None, true) => None,
    };
    if !yv.is_undefined() {
        let cal_y = req_i32(vm, yv)?;
        let y_out = if is_arith {
            cal_y
        } else {
            iso_year_from_calendar_year(calendar, cal_y)
        };
        if let Some(ey) = era_resolved
            && ey != y_out
        {
            return Err(EcmaError::RangeError(format!(
                "year ({cal_y}) does not match era/eraYear"
            )));
        }
        return Ok(y_out);
    }
    if let Some(ey) = era_resolved {
        return Ok(ey);
    }
    Err(EcmaError::TypeError(
        "Missing year or era/eraYear property".into(),
    ))
}

/// Validates and resolves optional `era` + `eraYear` fields for `.prototype.with()`.
/// Returns `Ok(Some(resolved_year))` if both are present, `Ok(None)` if neither is present,
/// or `Err(TypeError)` if only one is present.
fn resolve_with_era_year(
    vm: &mut Vm,
    like: JsValue,
    calendar: &str,
    is_arith: bool,
) -> EcmaResult<Option<i32>> {
    if calendar == ISO_CALENDAR || lunisolar_tz_hours(calendar).is_some() {
        return Ok(None);
    }
    let era_opt = opt_prop_str(vm, like, "era")?;
    let era_year_val = vm.get_property(like, "eraYear")?;
    match (era_opt, era_year_val.is_undefined()) {
        (Some(era), false) => {
            let ey = req_i32(vm, era_year_val)?;
            let y = if is_arith {
                cal_year_from_era(calendar, &era, ey)?
            } else {
                iso_year_from_era(calendar, &era, ey)?
            };
            Ok(Some(y))
        }
        (Some(_), true) | (None, false) => Err(EcmaError::TypeError(
            "era and eraYear must both be provided".into(),
        )),
        (None, true) => Ok(None),
    }
}

/// Checks if `core` is a valid ISO YearMonth (`YYYY-MM`) or MonthDay (`MM-DD` / `--MM-DD`) string.
fn is_iso_year_month_or_month_day(core: &str) -> bool {
    let trimmed = core.strip_prefix("--").unwrap_or(core);
    if core.starts_with("--") {
        let parts: Vec<&str> = trimmed.split('-').collect();
        if parts.len() != 2 || parts[0].len() != 2 || parts[1].len() != 2 {
            return false;
        }
        if let (Ok(m), Ok(d)) = (parse_digits(parts[0]), parse_digits(parts[1])) {
            return (1..=12).contains(&m) && d >= 1 && d <= u64::from(days_in_month(1972, m as u8));
        }
        return false;
    }
    if let Some(rest) = core.strip_prefix(['+', '-']) {
        let parts: Vec<&str> = rest.split('-').collect();
        if parts.len() == 2
            && parts[0].len() == 6
            && parts[1].len() == 2
            && let (Ok(y), Ok(m)) = (parse_digits(parts[0]), parse_digits(parts[1]))
        {
            if core.starts_with('-') && y == 0 {
                return false;
            }
            return (1..=12).contains(&m);
        }
        return false;
    }
    let parts: Vec<&str> = core.split('-').collect();
    if parts.len() != 2 || parts[1].len() != 2 {
        return false;
    }
    if parts[0].len() == 4 {
        if let (Ok(_), Ok(m)) = (parse_digits(parts[0]), parse_digits(parts[1])) {
            return (1..=12).contains(&m);
        }
    } else if parts[0].len() == 2
        && let (Ok(m), Ok(d)) = (parse_digits(parts[0]), parse_digits(parts[1]))
    {
        return (1..=12).contains(&m) && d >= 1 && d <= u64::from(days_in_month(1972, m as u8));
    }
    false
}

fn is_iso_time_str(core: &str) -> bool {
    let time_part = core.strip_prefix(['T', 't']).unwrap_or(core);
    if time_part.ends_with(['Z', 'z']) {
        return false;
    }
    let time_str = if let Some(idx) = time_part.rfind(['+', '-']) {
        if parse_tz_offset_ns(&time_part[idx..]).is_err() {
            return false;
        }
        &time_part[..idx]
    } else {
        time_part
    };
    parse_iso_time_core(time_str).is_ok()
}

/// Normalizes a calendar property value, accepting supported calendar IDs
/// or an ISO date/time/year-month/month-day string carrying an optional `[u-ca=...]` annotation.
fn normalize_calendar_or_iso(raw: Option<&str>) -> EcmaResult<String> {
    match raw {
        None => Ok(ISO_CALENDAR.to_string()),
        Some(s) => {
            if let Ok(cal) = normalize_calendar(Some(s)) {
                return Ok(cal);
            }
            let trimmed = s.trim();
            if trimmed.contains('[') {
                let (core, _, cal_ann) = strip_annotations(trimmed)?;
                if parse_iso_datetime_full_inner(core, true).is_ok()
                    || parse_iso_date_core_inner(core, true).is_ok()
                    || is_iso_year_month_or_month_day(core)
                    || is_iso_time_str(core)
                {
                    return normalize_calendar(cal_ann.as_deref());
                }
            }
            if parse_iso_datetime_full_inner(trimmed, true).is_ok()
                || parse_iso_date_core_inner(trimmed, true).is_ok()
                || is_iso_year_month_or_month_day(trimmed)
                || is_iso_time_str(trimmed)
            {
                return Ok(ISO_CALENDAR.to_string());
            }
            Err(EcmaError::RangeError(format!(
                "Unsupported calendar identifier: {s}"
            )))
        }
    }
}

// ---------------------------------------------------------------------------
// ISO 8601 string parsing & formatting
// ---------------------------------------------------------------------------

fn parse_digits(s: &str) -> EcmaResult<u64> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(EcmaError::RangeError(format!("Invalid numeric field: {s}")));
    }
    s.parse::<u64>()
        .map_err(|_| EcmaError::RangeError(format!("Numeric field overflow: {s}")))
}

/// Returns `true` if `key` matches the RFC 9557 / Temporal annotation key grammar `^[a-z_][a-z0-9_-]*$`.
fn is_valid_annotation_key(key: &str) -> bool {
    let mut bytes = key.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !(first.is_ascii_lowercase() || first == b'_') {
        return false;
    }
    bytes.all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

/// Strips trailing `[...]` bracket annotations, returning `(core, tz_annotation, calendar_annotation)`.
fn strip_annotations(input: &str) -> EcmaResult<(&str, Option<String>, Option<String>)> {
    let mut rest = input;
    let mut tz = None;
    let mut cal = None;
    let mut cal_count = 0usize;
    let mut has_critical_cal = false;
    while rest.ends_with(']') {
        let Some(open) = rest.rfind('[') else {
            break;
        };
        let raw_inner = &rest[open + 1..rest.len() - 1];
        let (is_critical, inner) = match raw_inner.strip_prefix('!') {
            Some(s) => (true, s),
            None => (false, raw_inner),
        };
        if let Some((key, val)) = inner.split_once('=') {
            if !is_valid_annotation_key(key) {
                return Err(EcmaError::RangeError(format!(
                    "Invalid annotation key: {key}"
                )));
            }
            if key == "u-ca" {
                cal_count += 1;
                if is_critical {
                    has_critical_cal = true;
                }
                // Scanning right-to-left: overwrite so the leftmost calendar annotation wins.
                cal = Some(val.to_string());
            } else if is_critical {
                return Err(EcmaError::RangeError(format!(
                    "Unknown critical annotation key: {key}"
                )));
            }
        } else if tz.is_some() {
            return Err(EcmaError::RangeError(
                "Multiple time zone annotations are not allowed".into(),
            ));
        } else {
            tz = Some(inner.to_string());
        }
        rest = &rest[..open];
    }
    if cal_count > 1 && has_critical_cal {
        return Err(EcmaError::RangeError(
            "Multiple calendar annotations with critical flag are not allowed".into(),
        ));
    }
    Ok((rest, tz, cal))
}

/// Formats an ISO year with 4 digits for `0..=9999`, or `±YYYYYY` outside that range.
fn format_iso_year(year: i32) -> String {
    if (0..=9999).contains(&year) {
        format!("{year:04}")
    } else if year < 0 {
        format!("-{:06}", year.unsigned_abs())
    } else {
        format!("+{year:06}")
    }
}

/// Formats a `TemporalPlainDateData` as `YYYY-MM-DD`.
fn format_iso_date(d: &TemporalPlainDateData) -> String {
    format!("{}-{:02}-{:02}", format_iso_year(d.year), d.month, d.day)
}

/// Precision mode for Temporal `toString` formatting.
#[derive(Clone, Copy)]
enum ToStringPrecision {
    /// Minimal fractional digits (default `"auto"`).
    Auto,
    /// Omit seconds (`smallestUnit: "minute"`).
    Minute,
    /// Fixed number of fractional second digits (`0..=9`).
    Digits(u8),
}

/// Validated options for Temporal `toString`.
#[derive(Clone, Copy)]
struct ToStringOptions {
    precision: ToStringPrecision,
    rounding_increment_ns: i128,
    rounding_mode: &'static str,
}

impl Default for ToStringOptions {
    fn default() -> Self {
        Self {
            precision: ToStringPrecision::Auto,
            rounding_increment_ns: 1,
            rounding_mode: "trunc",
        }
    }
}

/// Parses and validates `fractionalSecondDigits`, `smallestUnit`, and `roundingMode` for `toString`.
fn parse_to_string_options(vm: &mut Vm, opt: JsValue) -> EcmaResult<ToStringOptions> {
    ensure_options_object(opt)?;
    if opt.is_undefined() {
        return Ok(ToStringOptions::default());
    }
    let mut precision = ToStringPrecision::Auto;
    let fsd_val = vm.get_property(opt, "fractionalSecondDigits")?;
    if !fsd_val.is_undefined() {
        if let Some(n) = fsd_val.as_number() {
            let floored = n.floor();
            if !floored.is_finite() || !(0.0..=9.0).contains(&floored) {
                return Err(EcmaError::RangeError(
                    "fractionalSecondDigits must be between 0 and 9".into(),
                ));
            }
            precision = ToStringPrecision::Digits(floored as u8);
        } else if fsd_val
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
        {
            return Err(EcmaError::TypeError(
                "Cannot convert a Symbol value to a string".into(),
            ));
        } else {
            let s = vm.to_js_string(fsd_val)?;
            if s != "auto" {
                return Err(EcmaError::RangeError(format!(
                    "Invalid fractionalSecondDigits: {s}"
                )));
            }
        }
    }
    let rounding_mode = parse_rounding_mode_default(vm, opt, "trunc")?;
    let rounding_increment_ns = if let Some(su) = opt_prop_str(vm, opt, "smallestUnit")? {
        match su.as_str() {
            "minute" | "minutes" => {
                precision = ToStringPrecision::Minute;
                NS_PER_MIN
            }
            "second" | "seconds" => {
                precision = ToStringPrecision::Digits(0);
                NS_PER_SEC
            }
            "millisecond" | "milliseconds" => {
                precision = ToStringPrecision::Digits(3);
                NS_PER_MS
            }
            "microsecond" | "microseconds" => {
                precision = ToStringPrecision::Digits(6);
                NS_PER_US
            }
            "nanosecond" | "nanoseconds" => {
                precision = ToStringPrecision::Digits(9);
                1
            }
            _ => {
                return Err(EcmaError::RangeError(format!(
                    "Invalid smallestUnit for toString: {su}"
                )));
            }
        }
    } else {
        match precision {
            ToStringPrecision::Auto => 1,
            ToStringPrecision::Minute => NS_PER_MIN,
            ToStringPrecision::Digits(d) => 10i128.pow(9 - u32::from(d)),
        }
    };
    Ok(ToStringOptions {
        precision,
        rounding_increment_ns,
        rounding_mode,
    })
}

/// Formats a `TemporalPlainTimeData` according to `ToStringPrecision`.
fn format_iso_time_with_precision(
    t: &TemporalPlainTimeData,
    precision: ToStringPrecision,
) -> String {
    match precision {
        ToStringPrecision::Minute => format!("{:02}:{:02}", t.hour, t.minute),
        ToStringPrecision::Digits(0) => format!("{:02}:{:02}:{:02}", t.hour, t.minute, t.second),
        ToStringPrecision::Digits(d) => {
            let frac = format!(
                "{:03}{:03}{:03}",
                t.millisecond, t.microsecond, t.nanosecond
            );
            format!(
                "{:02}:{:02}:{:02}.{}",
                t.hour,
                t.minute,
                t.second,
                &frac[..usize::from(d)]
            )
        }
        ToStringPrecision::Auto => format_iso_time(t),
    }
}

/// Formats a `TemporalPlainTimeData` as `HH:MM:SS` with minimal fractional digits.
fn format_iso_time(t: &TemporalPlainTimeData) -> String {
    let frac = format!(
        "{:03}{:03}{:03}",
        t.millisecond, t.microsecond, t.nanosecond
    );
    let trimmed = frac.trim_end_matches('0');
    if trimmed.is_empty() {
        format!("{:02}:{:02}:{:02}", t.hour, t.minute, t.second)
    } else {
        format!("{:02}:{:02}:{:02}.{trimmed}", t.hour, t.minute, t.second)
    }
}

/// Formats a `TemporalPlainDateTimeData` as `YYYY-MM-DDTHH:MM:SS[.frac]`.
fn format_iso_date_time(dt: &TemporalPlainDateTimeData) -> String {
    format!(
        "{}T{}",
        format_iso_date(&dt.date),
        format_iso_time(&dt.time)
    )
}

/// Parses an ISO date string `YYYY-MM-DD` (or `±YYYYYY-MM-DD`), validating calendar fields only.
fn parse_iso_date_core_raw(s: &str) -> EcmaResult<(i32, u8, u8)> {
    let (has_sign, sign, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, -1i32, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (true, 1i32, r)
    } else {
        (false, 1i32, s)
    };
    let (y_str, m_str, d_str) = if rest.contains('-') {
        let parts: Vec<&str> = rest.split('-').collect();
        if parts.len() != 3 {
            return Err(EcmaError::RangeError(format!("Invalid ISO date: {s}")));
        }
        let year_len = parts[0].len();
        if (has_sign && year_len != 6)
            || (!has_sign && year_len != 4)
            || parts[1].len() != 2
            || parts[2].len() != 2
        {
            return Err(EcmaError::RangeError(format!("Invalid ISO date: {s}")));
        }
        (parts[0], parts[1], parts[2])
    } else if has_sign && rest.len() == 10 {
        (&rest[0..6], &rest[6..8], &rest[8..10])
    } else if !has_sign && rest.len() == 8 {
        (&rest[0..4], &rest[4..6], &rest[6..8])
    } else {
        return Err(EcmaError::RangeError(format!("Invalid ISO date: {s}")));
    };
    let y_mag = parse_digits(y_str)?;
    if sign < 0 && y_mag == 0 {
        return Err(EcmaError::RangeError(
            "Negative zero extended year is invalid".into(),
        ));
    }
    if y_mag > i32::MAX as u64 {
        return Err(EcmaError::RangeError("Year out of range".into()));
    }
    let year = sign * (y_mag as i32);
    let month = parse_digits(m_str)? as u8;
    let day = parse_digits(d_str)? as u8;
    validate_iso_date_fields(year, month, day)?;
    Ok((year, month, day))
}

/// Parses an ISO date string `YYYY-MM-DD` (or `±YYYYYY-MM-DD`).
fn parse_iso_date_core_inner(s: &str, check_date_bounds: bool) -> EcmaResult<(i32, u8, u8)> {
    let (year, month, day) = parse_iso_date_core_raw(s)?;
    if check_date_bounds {
        validate_iso_date(year, month, day)?;
    } else {
        let ep = epoch_days_from_ymd(year, month, day);
        if !((MIN_EPOCH_DAY - 1)..=(MAX_EPOCH_DAY + 1)).contains(&ep) {
            return Err(EcmaError::RangeError("ISO date out of range".into()));
        }
    }
    Ok((year, month, day))
}

/// Parses an ISO date string `YYYY-MM-DD` (or `±YYYYYY-MM-DD`) within `MIN_EPOCH_DAY..=MAX_EPOCH_DAY`.
#[allow(dead_code)]
fn parse_iso_date_core(s: &str) -> EcmaResult<(i32, u8, u8)> {
    parse_iso_date_core_inner(s, true)
}

/// Parses an ISO time string `HH:MM[:SS[.nnnnnnnnn]]` or compact `HH[MM[SS[.nnnnnnnnn]]]`.
fn parse_iso_time_core(s: &str) -> EcmaResult<TemporalPlainTimeData> {
    let (hms, frac) = match s.split_once(['.', ',']) {
        Some((a, b)) => (a, Some(b)),
        None => (s, None),
    };
    let parts: Vec<&str> = hms.split(':').collect();
    let (hour, minute, mut second) = if parts.len() == 1 {
        let p = parts[0];
        if !p.bytes().all(|b| b.is_ascii_digit()) {
            return Err(EcmaError::RangeError(format!("Invalid ISO time: {s}")));
        }
        match p.len() {
            2 => {
                if frac.is_some() {
                    return Err(EcmaError::RangeError(format!(
                        "Fractional hours are not allowed in ISO time: {s}"
                    )));
                }
                (parse_digits(p)? as u8, 0, 0)
            }
            4 => {
                if frac.is_some() {
                    return Err(EcmaError::RangeError(format!(
                        "Fractional minutes are not allowed in ISO time: {s}"
                    )));
                }
                (
                    parse_digits(&p[0..2])? as u8,
                    parse_digits(&p[2..4])? as u8,
                    0,
                )
            }
            6 => (
                parse_digits(&p[0..2])? as u8,
                parse_digits(&p[2..4])? as u8,
                parse_digits(&p[4..6])? as u8,
            ),
            _ => {
                return Err(EcmaError::RangeError(format!("Invalid ISO time: {s}")));
            }
        }
    } else if (2..=3).contains(&parts.len()) {
        if parts.iter().any(|p| p.len() != 2) {
            return Err(EcmaError::RangeError(format!("Invalid ISO time: {s}")));
        }
        if frac.is_some() && parts.len() != 3 {
            return Err(EcmaError::RangeError(format!(
                "Fractional hours or minutes are not allowed in ISO time: {s}"
            )));
        }
        let h = parse_digits(parts[0])? as u8;
        let m = parse_digits(parts[1])? as u8;
        let sec = if parts.len() == 3 {
            parse_digits(parts[2])? as u8
        } else {
            0
        };
        (h, m, sec)
    } else {
        return Err(EcmaError::RangeError(format!("Invalid ISO time: {s}")));
    };
    // Per TC39 Temporal spec, leap second `:60` in ISO strings clamps to `:59`.
    if second == 60 {
        second = 59;
    }
    let (millisecond, microsecond, nanosecond) = if let Some(f) = frac {
        if f.is_empty() || f.len() > 9 || !f.bytes().all(|b| b.is_ascii_digit()) {
            return Err(EcmaError::RangeError(format!(
                "Invalid fractional seconds: {f}"
            )));
        }
        let mut padded = f.to_string();
        while padded.len() < 9 {
            padded.push('0');
        }
        let ms = parse_digits(&padded[0..3])? as u16;
        let us = parse_digits(&padded[3..6])? as u16;
        let ns = parse_digits(&padded[6..9])? as u16;
        (ms, us, ns)
    } else {
        (0, 0, 0)
    };
    let t = TemporalPlainTimeData {
        hour,
        minute,
        second,
        millisecond,
        microsecond,
        nanosecond,
    };
    validate_iso_time(&t)?;
    Ok(t)
}

/// Validates the syntactic grammar of a bracketed time zone annotation
/// without requiring the IANA identifier to exist in the local tz database.
/// Rejects malformed names (e.g. `[?]`, `[Bad/IANA/00]`) and sub-minute offsets.
fn validate_tz_annotation_syntax(ann: &str) -> EcmaResult<()> {
    if ann.starts_with(['+', '-']) {
        let _ = parse_numeric_utc_offset_ns(ann, false)?;
        return Ok(());
    }
    if is_valid_iana_tz_name(ann) {
        return Ok(());
    }
    Err(EcmaError::RangeError(format!(
        "Invalid time zone annotation: {ann}"
    )))
}

/// Parses a full ISO date-time string with optional offset, time zone, and calendar annotations.
fn parse_iso_datetime_full_opts(
    raw: &str,
    check_date_bounds: bool,
    validate_calendar: bool,
    validate_tz_annotation: bool,
) -> EcmaResult<(
    TemporalPlainDateData,
    TemporalPlainTimeData,
    Option<i128>,
    Option<String>,
)> {
    let (core, tz_ann, cal_ann) = strip_annotations(raw.trim())?;
    if let Some(ann) = &tz_ann {
        if validate_tz_annotation {
            let _ = parse_tz_id_offset_ns(ann)?;
        } else {
            validate_tz_annotation_syntax(ann)?;
        }
    }
    let calendar = if validate_calendar {
        normalize_calendar(cal_ann.as_deref())?
    } else {
        ISO_CALENDAR.to_string()
    };
    let (date_str, time_and_off) = match core.find(['T', 't', ' ']) {
        Some(idx) => (&core[..idx], Some(&core[idx + 1..])),
        None => (core, None),
    };
    let (year, month, day) = parse_iso_date_core_inner(date_str, check_date_bounds)?;
    let date = TemporalPlainDateData {
        year,
        month,
        day,
        calendar,
    };
    let Some(to) = time_and_off else {
        return Ok((date, TemporalPlainTimeData::default(), None, tz_ann));
    };
    let (time_str, offset_ns) =
        if let Some(stripped) = to.strip_suffix('Z').or_else(|| to.strip_suffix('z')) {
            (stripped, Some(0i128))
        } else if let Some(idx) = to.rfind(['+', '-']) {
            let off = parse_tz_offset_ns(&to[idx..])?;
            (&to[..idx], Some(off))
        } else {
            (to, None)
        };
    let time = parse_iso_time_core(time_str)?;
    Ok((date, time, offset_ns, tz_ann))
}

/// Parses a full ISO date-time string with optional offset, time zone, and calendar annotations.
fn parse_iso_datetime_full_inner(
    raw: &str,
    check_date_bounds: bool,
) -> EcmaResult<(
    TemporalPlainDateData,
    TemporalPlainTimeData,
    Option<i128>,
    Option<String>,
)> {
    parse_iso_datetime_full_opts(raw, check_date_bounds, true, true)
}

/// Parses a full ISO date-time string with standard PlainDate bounds checking.
fn parse_iso_datetime_full(
    raw: &str,
) -> EcmaResult<(
    TemporalPlainDateData,
    TemporalPlainTimeData,
    Option<i128>,
    Option<String>,
)> {
    parse_iso_datetime_full_opts(raw, true, true, true)
}

/// Parses an ISO 8601 duration string `±PnYnMnWnDTnHnMnSn`.
fn parse_iso_duration(raw: &str) -> EcmaResult<TemporalDurationData> {
    let s = raw.trim();
    let (sign, rest) = if let Some(r) = s.strip_prefix('-') {
        (-1.0, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (1.0, r)
    } else {
        (1.0, s)
    };
    let rest = rest
        .strip_prefix('P')
        .or_else(|| rest.strip_prefix('p'))
        .ok_or_else(|| EcmaError::RangeError(format!("Invalid ISO duration: {raw}")))?;
    if rest.is_empty() {
        return Err(EcmaError::RangeError(format!(
            "Invalid ISO duration: {raw}"
        )));
    }
    let (date_part, time_part) = match rest.split_once(['T', 't']) {
        Some((d, t)) => (d, Some(t)),
        None => (rest, None),
    };
    let mut dur = TemporalDurationData::default();
    let mut num_buf = String::new();
    let mut saw_any = false;
    let mut last_date_unit: i8 = -1;
    for ch in date_part.chars() {
        if ch.is_ascii_digit() {
            num_buf.push(ch);
        } else {
            let val = num_buf
                .parse::<f64>()
                .map_err(|_| EcmaError::RangeError(format!("Invalid ISO duration: {raw}")))?;
            num_buf.clear();
            saw_any = true;
            let unit_rank = match ch {
                'Y' | 'y' => {
                    dur.years = val * sign;
                    0
                }
                'M' | 'm' => {
                    dur.months = val * sign;
                    1
                }
                'W' | 'w' => {
                    dur.weeks = val * sign;
                    2
                }
                'D' | 'd' => {
                    dur.days = val * sign;
                    3
                }
                _ => {
                    return Err(EcmaError::RangeError(format!(
                        "Invalid duration designator '{ch}'"
                    )));
                }
            };
            if unit_rank <= last_date_unit {
                return Err(EcmaError::RangeError(format!(
                    "Duplicate or out-of-order duration unit '{ch}': {raw}"
                )));
            }
            last_date_unit = unit_rank;
        }
    }
    if !num_buf.is_empty() {
        return Err(EcmaError::RangeError(format!(
            "Invalid ISO duration: {raw}"
        )));
    }
    if let Some(tp) = time_part {
        if tp.is_empty() {
            return Err(EcmaError::RangeError(format!(
                "Invalid ISO duration: {raw}"
            )));
        }
        let apply_sign = |v: i128| -> f64 { if v == 0 { 0.0 } else { (v as f64) * sign } };
        let mut saw_fraction = false;
        let mut last_time_unit: i8 = -1;
        for ch in tp.chars() {
            if ch.is_ascii_digit() || ch == '.' || ch == ',' {
                num_buf.push(if ch == ',' { '.' } else { ch });
            } else {
                if saw_fraction {
                    return Err(EcmaError::RangeError(format!(
                        "Invalid ISO duration: {raw}"
                    )));
                }
                let unit_rank = match ch {
                    'H' | 'h' => 0,
                    'M' | 'm' => 1,
                    'S' | 's' => 2,
                    _ => {
                        return Err(EcmaError::RangeError(format!(
                            "Invalid duration designator '{ch}'"
                        )));
                    }
                };
                if unit_rank <= last_time_unit {
                    return Err(EcmaError::RangeError(format!(
                        "Duplicate or out-of-order duration unit '{ch}': {raw}"
                    )));
                }
                last_time_unit = unit_rank;
                let (int_str, frac_str) = match num_buf.split_once('.') {
                    Some((i, f)) => {
                        if i.is_empty()
                            || f.is_empty()
                            || f.len() > 9
                            || !f.bytes().all(|b| b.is_ascii_digit())
                        {
                            return Err(EcmaError::RangeError(format!(
                                "Invalid ISO duration: {raw}"
                            )));
                        }
                        saw_fraction = true;
                        (i, Some(f))
                    }
                    None => (num_buf.as_str(), None),
                };
                if int_str.is_empty() || !int_str.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(EcmaError::RangeError(format!(
                        "Invalid ISO duration: {raw}"
                    )));
                }
                let whole = int_str
                    .parse::<i128>()
                    .map_err(|_| EcmaError::RangeError(format!("Invalid ISO duration: {raw}")))?;
                let frac_scaled: i128 = if let Some(f) = frac_str {
                    let mut padded = f.to_string();
                    while padded.len() < 9 {
                        padded.push('0');
                    }
                    padded.parse::<i128>().map_err(|_| {
                        EcmaError::RangeError(format!("Invalid ISO duration: {raw}"))
                    })?
                } else {
                    0
                };
                num_buf.clear();
                saw_any = true;
                match ch {
                    'H' | 'h' => {
                        dur.hours = apply_sign(whole);
                        if frac_scaled != 0 {
                            let rem_ns = frac_scaled * 3_600;
                            let mins = rem_ns / NS_PER_MIN;
                            let rem_ns = rem_ns % NS_PER_MIN;
                            let secs = rem_ns / NS_PER_SEC;
                            let rem_ns = rem_ns % NS_PER_SEC;
                            let ms = rem_ns / NS_PER_MS;
                            let rem_ns = rem_ns % NS_PER_MS;
                            let us = rem_ns / NS_PER_US;
                            let ns = rem_ns % NS_PER_US;
                            dur.minutes = apply_sign(mins);
                            dur.seconds = apply_sign(secs);
                            dur.milliseconds = apply_sign(ms);
                            dur.microseconds = apply_sign(us);
                            dur.nanoseconds = apply_sign(ns);
                        }
                    }
                    'M' | 'm' => {
                        dur.minutes = apply_sign(whole);
                        if frac_scaled != 0 {
                            let rem_ns = frac_scaled * 60;
                            let secs = rem_ns / NS_PER_SEC;
                            let rem_ns = rem_ns % NS_PER_SEC;
                            let ms = rem_ns / NS_PER_MS;
                            let rem_ns = rem_ns % NS_PER_MS;
                            let us = rem_ns / NS_PER_US;
                            let ns = rem_ns % NS_PER_US;
                            dur.seconds = apply_sign(secs);
                            dur.milliseconds = apply_sign(ms);
                            dur.microseconds = apply_sign(us);
                            dur.nanoseconds = apply_sign(ns);
                        }
                    }
                    'S' | 's' => {
                        let ms = frac_scaled / NS_PER_MS;
                        let rem_ns = frac_scaled % NS_PER_MS;
                        let us = rem_ns / NS_PER_US;
                        let ns = rem_ns % NS_PER_US;
                        dur.seconds = apply_sign(whole);
                        dur.milliseconds = apply_sign(ms);
                        dur.microseconds = apply_sign(us);
                        dur.nanoseconds = apply_sign(ns);
                    }
                    _ => {
                        return Err(EcmaError::RangeError(format!(
                            "Invalid duration designator '{ch}'"
                        )));
                    }
                }
            }
        }
        if !num_buf.is_empty() {
            return Err(EcmaError::RangeError(format!(
                "Invalid ISO duration: {raw}"
            )));
        }
    }
    if !saw_any {
        return Err(EcmaError::RangeError(format!(
            "Invalid ISO duration: {raw}"
        )));
    }
    normalize_duration(&mut dur)?;
    Ok(dur)
}

/// Validates that all duration fields are finite integers and share a consistent sign.
fn normalize_duration(d: &mut TemporalDurationData) -> EcmaResult<()> {
    let fields = [
        &mut d.years,
        &mut d.months,
        &mut d.weeks,
        &mut d.days,
        &mut d.hours,
        &mut d.minutes,
        &mut d.seconds,
        &mut d.milliseconds,
        &mut d.microseconds,
        &mut d.nanoseconds,
    ];
    let mut sign = 0i32;
    for f in fields {
        if !f.is_finite() || f.fract() != 0.0 {
            return Err(EcmaError::RangeError(
                "Duration fields must be finite integers".into(),
            ));
        }
        if *f == 0.0 {
            *f = 0.0;
        } else {
            let s = if *f < 0.0 { -1 } else { 1 };
            if sign == 0 {
                sign = s;
            } else if sign != s {
                return Err(EcmaError::RangeError(
                    "Duration fields must not have mixed signs".into(),
                ));
            }
        }
    }
    // TC39 Temporal IsValidDuration bounds:
    // years, months, weeks must satisfy |v| < 2^32.
    const MAX_DATE_FIELD: f64 = 4_294_967_296.0;
    if d.years.abs() >= MAX_DATE_FIELD
        || d.months.abs() >= MAX_DATE_FIELD
        || d.weeks.abs() >= MAX_DATE_FIELD
    {
        return Err(EcmaError::RangeError(
            "Duration date field out of range".into(),
        ));
    }
    // Normalized time duration must satisfy |seconds| < 2^53 (exact check in u128 nanoseconds).
    const MAX_NORM_SEC_F64: f64 = 9_007_199_254_740_992.0;
    const MAX_TIME_NS: u128 = (1u128 << 53) * (NS_PER_SEC as u128);
    if d.days.abs() * 86_400.0 >= MAX_NORM_SEC_F64
        || d.hours.abs() * 3_600.0 >= MAX_NORM_SEC_F64
        || d.minutes.abs() * 60.0 >= MAX_NORM_SEC_F64
        || d.seconds.abs() >= MAX_NORM_SEC_F64
        || d.milliseconds.abs() >= MAX_NORM_SEC_F64 * 1_000.0
        || d.microseconds.abs() >= MAX_NORM_SEC_F64 * 1_000_000.0
        || d.nanoseconds.abs() >= MAX_NORM_SEC_F64 * 1_000_000_000.0
    {
        return Err(EcmaError::RangeError(
            "Duration time fields out of range".into(),
        ));
    }
    let total_ns = (d.days.abs() as u128)
        .saturating_mul(NS_PER_DAY as u128)
        .saturating_add((d.hours.abs() as u128).saturating_mul(NS_PER_HOUR as u128))
        .saturating_add((d.minutes.abs() as u128).saturating_mul(NS_PER_MIN as u128))
        .saturating_add((d.seconds.abs() as u128).saturating_mul(NS_PER_SEC as u128))
        .saturating_add((d.milliseconds.abs() as u128).saturating_mul(NS_PER_MS as u128))
        .saturating_add((d.microseconds.abs() as u128).saturating_mul(NS_PER_US as u128))
        .saturating_add(d.nanoseconds.abs() as u128);
    if total_ns >= MAX_TIME_NS {
        return Err(EcmaError::RangeError(
            "Duration time fields out of range".into(),
        ));
    }
    Ok(())
}

/// Returns the overall sign of a duration (`-1`, `0`, or `1`).
fn duration_sign(d: &TemporalDurationData) -> i32 {
    for v in [
        d.years,
        d.months,
        d.weeks,
        d.days,
        d.hours,
        d.minutes,
        d.seconds,
        d.milliseconds,
        d.microseconds,
        d.nanoseconds,
    ] {
        if v < 0.0 {
            return -1;
        }
        if v > 0.0 {
            return 1;
        }
    }
    0
}

/// Converts a duration's time (and optional days) fields to total nanoseconds.
fn duration_time_ns(d: &TemporalDurationData, include_days: bool) -> i128 {
    let days = if include_days { d.days as i128 } else { 0 };
    days * NS_PER_DAY
        + (d.hours as i128) * NS_PER_HOUR
        + (d.minutes as i128) * NS_PER_MIN
        + (d.seconds as i128) * NS_PER_SEC
        + (d.milliseconds as i128) * NS_PER_MS
        + (d.microseconds as i128) * NS_PER_US
        + (d.nanoseconds as i128)
}

/// Formats a `TemporalDurationData` using validated `ToStringOptions`.
fn format_iso_duration_with_options(
    d: &TemporalDurationData,
    opts: &ToStringOptions,
) -> EcmaResult<String> {
    let s = duration_sign(d);
    let y = d.years.abs() as u128;
    let mo = d.months.abs() as u128;
    let w = d.weeks.abs() as u128;
    let mut dy = d.days.abs() as u128;
    let raw_sub_min_ns = (d.seconds.abs() as i128) * NS_PER_SEC
        + (d.milliseconds.abs() as i128) * NS_PER_MS
        + (d.microseconds.abs() as i128) * NS_PER_US
        + (d.nanoseconds.abs() as i128);
    let raw_time_ns = (d.hours.abs() as i128) * NS_PER_HOUR
        + (d.minutes.abs() as i128) * NS_PER_MIN
        + raw_sub_min_ns;
    let signed_ns = if s < 0 { -raw_time_ns } else { raw_time_ns };
    let (h, mi, sec_ns, check_ns) = if opts.rounding_increment_ns < NS_PER_MIN {
        let signed_sub = if s < 0 {
            -raw_sub_min_ns
        } else {
            raw_sub_min_ns
        };
        let mut rounded_sub =
            round_i128_mode(signed_sub, opts.rounding_increment_ns, opts.rounding_mode)
                .unsigned_abs();
        let mut h_u = d.hours.abs() as u128;
        let mut mi_u = d.minutes.abs() as u128;
        let total = h_u
            .saturating_mul(NS_PER_HOUR as u128)
            .saturating_add(mi_u.saturating_mul(NS_PER_MIN as u128))
            .saturating_add(rounded_sub);
        let has_days_or_larger = y != 0 || mo != 0 || w != 0 || dy != 0;
        let has_hours = h_u != 0 || has_days_or_larger;
        let has_minutes = mi_u != 0 || has_hours;
        if has_minutes {
            let carry_m = rounded_sub / (NS_PER_MIN as u128);
            rounded_sub %= NS_PER_MIN as u128;
            mi_u = mi_u.saturating_add(carry_m);
        }
        if has_hours {
            let carry_h = mi_u / 60;
            mi_u %= 60;
            h_u = h_u.saturating_add(carry_h);
        }
        if has_days_or_larger {
            let carry_d = h_u / 24;
            h_u %= 24;
            dy = dy.saturating_add(carry_d);
        }
        (h_u, mi_u, rounded_sub, total)
    } else {
        let rounded_ns = round_i128_mode(signed_ns, opts.rounding_increment_ns, opts.rounding_mode)
            .unsigned_abs();
        let h_u = rounded_ns / (NS_PER_HOUR as u128);
        let rem_h = rounded_ns % (NS_PER_HOUR as u128);
        let mi_u = rem_h / (NS_PER_MIN as u128);
        let sec_u = rem_h % (NS_PER_MIN as u128);
        (h_u, mi_u, sec_u, rounded_ns)
    };
    const MAX_TIME_NS: u128 = (1u128 << 53) * (NS_PER_SEC as u128);
    let total_ns = dy
        .checked_mul(NS_PER_DAY as u128)
        .and_then(|d_ns| d_ns.checked_add(check_ns));
    if total_ns.is_none_or(|t| t >= MAX_TIME_NS) {
        return Err(EcmaError::RangeError(
            "Rounded duration time fields out of range".into(),
        ));
    }
    let zero_precision = matches!(opts.precision, ToStringPrecision::Digits(_));
    if s == 0 && !zero_precision {
        return Ok("PT0S".to_string());
    }
    let mut out = String::new();
    if s < 0 && (y != 0 || mo != 0 || w != 0 || dy != 0 || h != 0 || mi != 0 || sec_ns != 0) {
        out.push('-');
    }
    out.push('P');
    if y != 0 {
        out.push_str(&format!("{y}Y"));
    }
    if mo != 0 {
        out.push_str(&format!("{mo}M"));
    }
    if w != 0 {
        out.push_str(&format!("{w}W"));
    }
    if dy != 0 {
        out.push_str(&format!("{dy}D"));
    }
    if h != 0
        || mi != 0
        || sec_ns != 0
        || (y == 0 && mo == 0 && w == 0 && dy == 0)
        || !matches!(opts.precision, ToStringPrecision::Auto)
    {
        out.push('T');
        if h != 0 {
            out.push_str(&format!("{h}H"));
        }
        if mi != 0 {
            out.push_str(&format!("{mi}M"));
        }
        let whole = sec_ns / (NS_PER_SEC as u128);
        let frac = sec_ns % (NS_PER_SEC as u128);
        match opts.precision {
            ToStringPrecision::Minute => {
                if h == 0 && mi == 0 {
                    out.push_str("0S");
                }
            }
            ToStringPrecision::Digits(0) => {
                out.push_str(&format!("{whole}S"));
            }
            ToStringPrecision::Digits(dig) => {
                let frac_s = format!("{frac:09}");
                out.push_str(&format!("{whole}.{}S", &frac_s[..usize::from(dig)]));
            }
            ToStringPrecision::Auto => {
                if sec_ns != 0 || (h == 0 && mi == 0) {
                    if frac == 0 {
                        out.push_str(&format!("{whole}S"));
                    } else {
                        let frac_s = format!("{frac:09}");
                        let trimmed = frac_s.trim_end_matches('0');
                        out.push_str(&format!("{whole}.{trimmed}S"));
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Formats a `TemporalDurationData` as an ISO 8601 duration string.
fn format_iso_duration(d: &TemporalDurationData) -> String {
    let s = duration_sign(d);
    if s == 0 {
        return "PT0S".to_string();
    }
    let mut out = String::new();
    if s < 0 {
        out.push('-');
    }
    out.push('P');
    let y = d.years.abs() as u128;
    let mo = d.months.abs() as u128;
    let w = d.weeks.abs() as u128;
    let dy = d.days.abs() as u128;
    if y != 0 {
        out.push_str(&format!("{y}Y"));
    }
    if mo != 0 {
        out.push_str(&format!("{mo}M"));
    }
    if w != 0 {
        out.push_str(&format!("{w}W"));
    }
    if dy != 0 {
        out.push_str(&format!("{dy}D"));
    }
    let h = d.hours.abs() as u128;
    let mi = d.minutes.abs() as u128;
    let sec_ns = (d.seconds.abs() as u128) * (NS_PER_SEC as u128)
        + (d.milliseconds.abs() as u128) * (NS_PER_MS as u128)
        + (d.microseconds.abs() as u128) * (NS_PER_US as u128)
        + (d.nanoseconds.abs() as u128);
    if h != 0 || mi != 0 || sec_ns != 0 {
        out.push('T');
        if h != 0 {
            out.push_str(&format!("{h}H"));
        }
        if mi != 0 {
            out.push_str(&format!("{mi}M"));
        }
        if sec_ns != 0 {
            let whole = sec_ns / (NS_PER_SEC as u128);
            let frac = sec_ns % (NS_PER_SEC as u128);
            if frac == 0 {
                out.push_str(&format!("{whole}S"));
            } else {
                let frac_s = format!("{frac:09}");
                let trimmed = frac_s.trim_end_matches('0');
                out.push_str(&format!("{whole}.{trimmed}S"));
            }
        }
    }
    out
}

/// Adds years, months, weeks, and days to a date (calendar-aware for lunisolar calendars).
fn add_date_duration(
    date: &TemporalPlainDateData,
    d: &TemporalDurationData,
    overflow: &str,
) -> EcmaResult<TemporalPlainDateData> {
    if let Some(tz) = lunisolar_tz_hours(&date.calendar) {
        let (mut cy, mut cm, cd) = iso_to_cal_ymd(&date.calendar, date.year, date.month, date.day);
        if d.years != 0.0 {
            let mc = lunisolar_month_code(cy, cm, tz);
            cy += d.years as i32;
            cm = parse_month_code_for_calendar(mc, &date.calendar, Some(cy), overflow)?;
        }
        let mut m_delta = d.months as i64;
        if m_delta > 0 {
            while m_delta > 0 {
                let n = i64::from(lunisolar_year_info(cy, tz).1);
                let rem = n - i64::from(cm);
                if m_delta <= rem {
                    cm = (i64::from(cm) + m_delta) as u8;
                    m_delta = 0;
                } else {
                    m_delta -= rem + 1;
                    cy += 1;
                    cm = 1;
                }
            }
        } else if m_delta < 0 {
            let mut back = -m_delta;
            while back > 0 {
                if back < i64::from(cm) {
                    cm = (i64::from(cm) - back) as u8;
                    back = 0;
                } else {
                    back -= i64::from(cm);
                    cy -= 1;
                    cm = lunisolar_year_info(cy, tz).1;
                }
            }
        }
        let max_d = cal_days_in_month(&date.calendar, cy, cm);
        let day = if cd > max_d {
            if overflow == "reject" {
                return Err(EcmaError::RangeError(format!(
                    "Day {cd} out of range for {cy}-{cm:02} (max {max_d})"
                )));
            }
            max_d
        } else {
            cd
        };
        let days =
            lunisolar_to_epoch_days(cy, cm, day, tz) + (d.weeks as i64) * 7 + (d.days as i64);
        if !(MIN_EPOCH_DAY..=MAX_EPOCH_DAY).contains(&days) {
            return Err(EcmaError::RangeError("Resulting date out of range".into()));
        }
        let (year, month, day) = ymd_from_epoch_days(days);
        return Ok(TemporalPlainDateData {
            year,
            month,
            day,
            calendar: date.calendar.clone(),
        });
    }
    if date.calendar != ISO_CALENDAR
        && !matches!(
            date.calendar.as_str(),
            "gregory" | "buddhist" | "roc" | "japanese"
        )
    {
        let (mut cy, mut cm, cd) = iso_to_cal_ymd(&date.calendar, date.year, date.month, date.day);
        if d.years != 0.0 {
            if date.calendar == "hebrew" {
                let mc = cal_month_code(&date.calendar, cy, cm);
                cy += d.years as i32;
                cm = parse_month_code_for_calendar(mc, &date.calendar, Some(cy), overflow)?;
            } else {
                cy += d.years as i32;
                let max_m = cal_months_in_year(&date.calendar, cy);
                if cm > max_m {
                    if overflow == "reject" {
                        return Err(EcmaError::RangeError(format!(
                            "Month {cm} out of range for {cy} (max {max_m})"
                        )));
                    }
                    cm = max_m;
                }
            }
        }
        let mut m_delta = d.months as i64;
        if m_delta > 0 {
            while m_delta > 0 {
                let n = i64::from(cal_months_in_year(&date.calendar, cy));
                let rem = n - i64::from(cm);
                if m_delta <= rem {
                    cm = (i64::from(cm) + m_delta) as u8;
                    m_delta = 0;
                } else {
                    m_delta -= rem + 1;
                    cy += 1;
                    cm = 1;
                }
            }
        } else if m_delta < 0 {
            let mut back = -m_delta;
            while back > 0 {
                if back < i64::from(cm) {
                    cm = (i64::from(cm) - back) as u8;
                    back = 0;
                } else {
                    back -= i64::from(cm);
                    cy -= 1;
                    cm = cal_months_in_year(&date.calendar, cy);
                }
            }
        }
        let max_d = cal_days_in_month(&date.calendar, cy, cm);
        let day = if cd > max_d {
            if overflow == "reject" {
                return Err(EcmaError::RangeError(format!(
                    "Day {cd} out of range for {cy}-{cm:02} (max {max_d})"
                )));
            }
            max_d
        } else {
            cd
        };
        let (iy, im, id) = cal_to_iso_ymd(&date.calendar, cy, cm, day);
        let days = epoch_days_from_ymd(iy, im, id) + (d.weeks as i64) * 7 + (d.days as i64);
        if !(MIN_EPOCH_DAY..=MAX_EPOCH_DAY).contains(&days) {
            return Err(EcmaError::RangeError("Resulting date out of range".into()));
        }
        let (year, month, day) = ymd_from_epoch_days(days);
        return Ok(TemporalPlainDateData {
            year,
            month,
            day,
            calendar: date.calendar.clone(),
        });
    }
    let total_months = i64::from(date.year) * 12
        + i64::from(date.month - 1)
        + (d.years as i64) * 12
        + (d.months as i64);
    let new_year = total_months.div_euclid(12) as i32;
    let new_month = (total_months.rem_euclid(12) + 1) as u8;
    let max_day = days_in_month(new_year, new_month);
    let day = if date.day > max_day {
        if overflow == "reject" {
            return Err(EcmaError::RangeError(format!(
                "Day {} out of range for {new_year}-{new_month:02} (max {max_day})",
                date.day
            )));
        }
        max_day
    } else {
        date.day
    };
    let days =
        epoch_days_from_ymd(new_year, new_month, day) + (d.weeks as i64) * 7 + (d.days as i64);
    if !(MIN_EPOCH_DAY..=MAX_EPOCH_DAY).contains(&days) {
        return Err(EcmaError::RangeError("Resulting date out of range".into()));
    }
    let (year, month, day) = ymd_from_epoch_days(days);
    Ok(TemporalPlainDateData {
        year,
        month,
        day,
        calendar: date.calendar.clone(),
    })
}

/// Normalizes `-0.0` to `0.0` when converting integer calendar differences to `f64`.
#[inline]
fn signed_f64(v: i64) -> f64 {
    if v == 0 { 0.0 } else { v as f64 }
}

/// Maximum representable time duration magnitude in nanoseconds (`2^53 * 10^9 - 1`).
const MAX_TIME_DURATION_NS: u128 = 9_007_199_254_740_991_999_999_999;

/// Computes the calendar-aware difference from `a` to `b` up to `largest_unit`
/// (`"year"`, `"month"`, `"week"`, or `"day"`).
fn difference_calendar_date(
    a: &TemporalPlainDateData,
    b: &TemporalPlainDateData,
    largest_unit: &str,
) -> EcmaResult<TemporalDurationData> {
    let a_days = epoch_days_from_ymd(a.year, a.month, a.day);
    let b_days = epoch_days_from_ymd(b.year, b.month, b.day);
    let diff_days = b_days - a_days;
    if diff_days == 0 {
        return Ok(TemporalDurationData::default());
    }
    match largest_unit {
        "day" => Ok(TemporalDurationData {
            days: signed_f64(diff_days),
            ..Default::default()
        }),
        "week" => Ok(TemporalDurationData {
            weeks: signed_f64(diff_days / 7),
            days: signed_f64(diff_days % 7),
            ..Default::default()
        }),
        "year" | "month" => {
            let sign: i64 = if diff_days > 0 { 1 } else { -1 };
            let (ay, am, ad) = iso_to_cal_ymd(&a.calendar, a.year, a.month, a.day);
            let (by, bm, bd) = iso_to_cal_ymd(&a.calendar, b.year, b.month, b.day);
            // Per TC39 CalendarDateUntil, a clamped year/month-end probe whose day matches `b`
            // still overshoots if `b.day` did not reach `a.day` in direction `sign`
            // (e.g. Jan 29 -> Feb 28 is 30 days, not 1 month; leap M13-06 -> common M13-05 < 1y).
            let day_diff = (i64::from(bd) - i64::from(ad)) * sign;
            let overshoots = |pd: i64| (b_days - pd) * sign < 0 || (pd == b_days && day_diff < 0);
            let mut years: i64 = 0;
            if largest_unit == "year" {
                years = i64::from(by - ay);
                // For lunisolar and Hebrew calendars, compare (monthCode, day) directly so e.g.
                // M04L -> M04 (+1y) or M05L -> M06 (-1y) is 0y 12mo rather than 1y 0mo via constrain.
                if years != 0 {
                    let keys = if let Some(tz) = lunisolar_tz_hours(&a.calendar) {
                        Some((
                            lunisolar_month_code_key(ay, am, tz),
                            lunisolar_month_code_key(by, bm, tz),
                        ))
                    } else if a.calendar == "hebrew" {
                        Some((hebrew_month_code_key(ay, am), hebrew_month_code_key(by, bm)))
                    } else {
                        None
                    };
                    if let Some((a_key, b_key)) = keys
                        && ((sign > 0 && (b_key, bd) < (a_key, ad))
                            || (sign < 0 && (b_key, bd) > (a_key, ad)))
                    {
                        years -= sign;
                    }
                }
                // Adjust if adding `years` overshoots `b` in direction `sign`.
                while years != 0 {
                    let probe = match add_date_duration(
                        a,
                        &TemporalDurationData {
                            years: years as f64,
                            ..Default::default()
                        },
                        "constrain",
                    ) {
                        Ok(p) => p,
                        Err(_) => {
                            years -= sign;
                            continue;
                        }
                    };
                    let pd = epoch_days_from_ymd(probe.year, probe.month, probe.day);
                    if overshoots(pd) {
                        years -= sign;
                    } else {
                        break;
                    }
                }
            }
            let mid_y = if years == 0 {
                a.clone()
            } else {
                add_date_duration(
                    a,
                    &TemporalDurationData {
                        years: years as f64,
                        ..Default::default()
                    },
                    "constrain",
                )?
            };
            let (my, mm, _) = iso_to_cal_ymd(&a.calendar, mid_y.year, mid_y.month, mid_y.day);
            let mut months: i64 = if matches!(
                a.calendar.as_str(),
                ISO_CALENDAR | "gregory" | "buddhist" | "roc" | "japanese"
            ) {
                (i64::from(by) - i64::from(my)) * 12 + (i64::from(bm) - i64::from(mm))
            } else {
                // Estimate for variable-length-year calendars.
                let md = epoch_days_from_ymd(mid_y.year, mid_y.month, mid_y.day);
                ((b_days - md) as f64 / 29.530588).trunc() as i64
            };
            // Ensure `months` has the right sign or is zero.
            if months * sign < 0 {
                months = 0;
            }
            // Pull back if overshooting `b`.
            while months != 0 {
                let probe = match add_date_duration(
                    a,
                    &TemporalDurationData {
                        years: years as f64,
                        months: months as f64,
                        ..Default::default()
                    },
                    "constrain",
                ) {
                    Ok(p) => p,
                    Err(_) => {
                        months -= sign;
                        continue;
                    }
                };
                let pd = epoch_days_from_ymd(probe.year, probe.month, probe.day);
                if overshoots(pd) {
                    months -= sign;
                } else {
                    break;
                }
            }
            // Step forward if we stopped early (e.g. non-Gregorian estimate).
            loop {
                let next_m = months + sign;
                let probe = match add_date_duration(
                    a,
                    &TemporalDurationData {
                        years: years as f64,
                        months: next_m as f64,
                        ..Default::default()
                    },
                    "constrain",
                ) {
                    Ok(p) => p,
                    Err(_) => break,
                };
                let pd = epoch_days_from_ymd(probe.year, probe.month, probe.day);
                if !overshoots(pd) {
                    months = next_m;
                } else {
                    break;
                }
            }
            let mid_m = if years == 0 && months == 0 {
                a.clone()
            } else {
                add_date_duration(
                    a,
                    &TemporalDurationData {
                        years: years as f64,
                        months: months as f64,
                        ..Default::default()
                    },
                    "constrain",
                )?
            };
            let rem_days = b_days - epoch_days_from_ymd(mid_m.year, mid_m.month, mid_m.day);
            Ok(TemporalDurationData {
                years: signed_f64(years),
                months: signed_f64(months),
                days: signed_f64(rem_days),
                ..Default::default()
            })
        }
        _ => Ok(TemporalDurationData {
            days: signed_f64(diff_days),
            ..Default::default()
        }),
    }
}

/// Returns whether a fractional remainder `rem / den` (`0 < rem < den`) rounds away from zero
/// under the given TC39 rounding mode.
fn round_progress_up(neg: bool, rem: u128, den: u128, is_even_quot: bool, mode: &str) -> bool {
    let two_rem = rem.saturating_mul(2);
    match mode {
        "trunc" => false,
        "expand" => true,
        "ceil" => !neg,
        "floor" => neg,
        "halfTrunc" => two_rem > den,
        "halfExpand" => two_rem >= den,
        "halfCeil" => {
            if two_rem == den {
                !neg
            } else {
                two_rem > den
            }
        }
        "halfFloor" => {
            if two_rem == den {
                neg
            } else {
                two_rem > den
            }
        }
        "halfEven" => {
            if two_rem == den {
                !is_even_quot
            } else {
                two_rem > den
            }
        }
        _ => two_rem >= den,
    }
}

/// Computes and rounds a calendar date difference for `PlainDate.prototype.until`/`since`.
fn difference_plain_date_rounded(
    a: &TemporalPlainDateData,
    b: &TemporalPlainDateData,
    opts: &DiffOptions,
    is_since: bool,
) -> EcmaResult<TemporalDurationData> {
    if a.calendar != b.calendar {
        return Err(EcmaError::RangeError(format!(
            "Cannot compute difference between calendars {} and {}",
            a.calendar, b.calendar
        )));
    }
    let neg_val = |v: f64| if v == 0.0 { 0.0 } else { -v };
    let a_days = epoch_days_from_ymd(a.year, a.month, a.day);
    let b_days = epoch_days_from_ymd(b.year, b.month, b.day);
    if !matches!(opts.largest_unit, "year" | "month") {
        let diff = if is_since {
            a_days - b_days
        } else {
            b_days - a_days
        };
        let rounded_days = if opts.smallest_unit == "week" {
            let inc = 7 * opts.rounding_increment;
            round_i128_mode(i128::from(diff), inc, opts.rounding_mode) as i64
        } else if opts.smallest_unit == "day" && opts.rounding_increment > 1 {
            round_i128_mode(
                i128::from(diff),
                opts.rounding_increment,
                opts.rounding_mode,
            ) as i64
        } else {
            diff
        };
        let (weeks, days) = if opts.largest_unit == "week" {
            (rounded_days / 7, rounded_days % 7)
        } else {
            (0, rounded_days)
        };
        return Ok(TemporalDurationData {
            weeks: signed_f64(weeks),
            days: signed_f64(days),
            ..Default::default()
        });
    }
    let mut d = difference_calendar_date(a, b, opts.largest_unit)?;
    let diff_days = b_days - a_days;
    if diff_days != 0 {
        let dir: i64 = if diff_days > 0 { 1 } else { -1 };
        let result_neg = if is_since {
            diff_days > 0
        } else {
            diff_days < 0
        };
        let inc = opts.rounding_increment as i64;
        match opts.smallest_unit {
            "year" => {
                let total = d.years as i64;
                let r1 = (total / inc) * inc;
                let r2 = r1 + dir * inc;
                let start = add_date_duration(
                    a,
                    &TemporalDurationData {
                        years: r1 as f64,
                        ..Default::default()
                    },
                    "constrain",
                )?;
                let end = add_date_duration(
                    a,
                    &TemporalDurationData {
                        years: r2 as f64,
                        ..Default::default()
                    },
                    "constrain",
                )?;
                let start_d = epoch_days_from_ymd(start.year, start.month, start.day);
                let end_d = epoch_days_from_ymd(end.year, end.month, end.day);
                let den = (end_d - start_d).unsigned_abs() as u128;
                let rem = (b_days - start_d).unsigned_abs() as u128;
                let rounded = if rem > 0 && den > 0 {
                    let quot = (r1.unsigned_abs() / inc.unsigned_abs()) as u128;
                    if round_progress_up(
                        result_neg,
                        rem.min(den),
                        den,
                        quot.is_multiple_of(2),
                        opts.rounding_mode,
                    ) {
                        r2
                    } else {
                        r1
                    }
                } else {
                    r1
                };
                d = TemporalDurationData {
                    years: signed_f64(rounded),
                    ..Default::default()
                };
            }
            "month" => {
                let base_years = if opts.largest_unit == "year" {
                    d.years as i64
                } else {
                    0
                };
                let total = d.months as i64;
                let r1 = (total / inc) * inc;
                let r2 = r1 + dir * inc;
                let start = add_date_duration(
                    a,
                    &TemporalDurationData {
                        years: base_years as f64,
                        months: r1 as f64,
                        ..Default::default()
                    },
                    "constrain",
                )?;
                let end = add_date_duration(
                    a,
                    &TemporalDurationData {
                        years: base_years as f64,
                        months: r2 as f64,
                        ..Default::default()
                    },
                    "constrain",
                )?;
                let start_d = epoch_days_from_ymd(start.year, start.month, start.day);
                let end_d = epoch_days_from_ymd(end.year, end.month, end.day);
                let den = (end_d - start_d).unsigned_abs() as u128;
                let rem = (b_days - start_d).unsigned_abs() as u128;
                let mut rounded = if rem > 0 && den > 0 {
                    let quot = (r1.unsigned_abs() / inc.unsigned_abs()) as u128;
                    if round_progress_up(
                        result_neg,
                        rem.min(den),
                        den,
                        quot.is_multiple_of(2),
                        opts.rounding_mode,
                    ) {
                        r2
                    } else {
                        r1
                    }
                } else {
                    r1
                };
                let mut out_years = base_years;
                if opts.largest_unit == "year"
                    && rounded.unsigned_abs() == 12
                    && matches!(
                        a.calendar.as_str(),
                        ISO_CALENDAR | "gregory" | "buddhist" | "roc" | "japanese"
                    )
                {
                    out_years += dir;
                    rounded = 0;
                }
                d = TemporalDurationData {
                    years: signed_f64(out_years),
                    months: signed_f64(rounded),
                    ..Default::default()
                };
            }
            "week" => {
                let rem_days = d.days as i64;
                let inc_days = 7 * opts.rounding_increment;
                let signed_rem = if is_since { -rem_days } else { rem_days };
                let rounded_days =
                    round_i128_mode(i128::from(signed_rem), inc_days, opts.rounding_mode) as i64;
                d.weeks = signed_f64(rounded_days / 7);
                d.days = 0.0;
                if is_since {
                    d.years = neg_val(d.years);
                    d.months = neg_val(d.months);
                }
                return Ok(d);
            }
            _ => {}
        }
    }
    if is_since {
        d.years = neg_val(d.years);
        d.months = neg_val(d.months);
        d.weeks = neg_val(d.weeks);
        d.days = neg_val(d.days);
    }
    Ok(d)
}

/// Computes the rounded calendar difference between two date-times when `largest_unit`
/// is `"year"`, `"month"`, or `"week"`.
fn difference_date_time_rounded(
    a_date: &TemporalPlainDateData,
    a_time: &TemporalPlainTimeData,
    b_date: &TemporalPlainDateData,
    b_time: &TemporalPlainTimeData,
    opts: &DiffOptions,
    is_since: bool,
) -> EcmaResult<TemporalDurationData> {
    let a_ns = ymd_time_to_ns_unchecked(a_date, a_time)?;
    let b_ns = ymd_time_to_ns_unchecked(b_date, b_time)?;
    let diff_ns = b_ns - a_ns;
    if diff_ns == 0 {
        return Ok(TemporalDurationData::default());
    }
    let dir: i64 = if diff_ns > 0 { 1 } else { -1 };
    let result_neg = if is_since { diff_ns > 0 } else { diff_ns < 0 };
    let mut end_date = b_date.clone();
    let t_diff = time_to_ns(b_time) - time_to_ns(a_time);
    let mut rem_time = t_diff;
    if diff_ns > 0 && t_diff < 0 {
        let prev = epoch_days_from_ymd(end_date.year, end_date.month, end_date.day) - 1;
        let (y, m, d) = ymd_from_epoch_days(prev);
        end_date.year = y;
        end_date.month = m;
        end_date.day = d;
        rem_time += NS_PER_DAY;
    } else if diff_ns < 0 && t_diff > 0 {
        let next = epoch_days_from_ymd(end_date.year, end_date.month, end_date.day) + 1;
        let (y, m, d) = ymd_from_epoch_days(next);
        end_date.year = y;
        end_date.month = m;
        end_date.day = d;
        rem_time -= NS_PER_DAY;
    }
    let mut out = difference_calendar_date(a_date, &end_date, opts.largest_unit)?;
    let inc = opts.rounding_increment as i64;
    match opts.smallest_unit {
        "year" => {
            let total = out.years as i64;
            let r1 = (total / inc) * inc;
            let r2 = r1 + dir * inc;
            let start = add_date_duration(
                a_date,
                &TemporalDurationData {
                    years: r1 as f64,
                    ..Default::default()
                },
                "constrain",
            )?;
            let end = add_date_duration(
                a_date,
                &TemporalDurationData {
                    years: r2 as f64,
                    ..Default::default()
                },
                "constrain",
            )?;
            let start_ns = ymd_time_to_ns_unchecked(&start, a_time)?;
            let end_ns = ymd_time_to_ns_unchecked(&end, a_time)?;
            let den = (end_ns - start_ns).unsigned_abs();
            let rem = (b_ns - start_ns).unsigned_abs();
            let rounded = if rem > 0 && den > 0 {
                let quot = (r1.unsigned_abs() / inc.unsigned_abs()) as u128;
                if round_progress_up(
                    result_neg,
                    rem.min(den),
                    den,
                    quot.is_multiple_of(2),
                    opts.rounding_mode,
                ) {
                    r2
                } else {
                    r1
                }
            } else {
                r1
            };
            out = TemporalDurationData {
                years: signed_f64(rounded),
                ..Default::default()
            };
        }
        "month" => {
            let base_years = if opts.largest_unit == "year" {
                out.years as i64
            } else {
                0
            };
            let total = out.months as i64;
            let r1 = (total / inc) * inc;
            let r2 = r1 + dir * inc;
            let start = add_date_duration(
                a_date,
                &TemporalDurationData {
                    years: base_years as f64,
                    months: r1 as f64,
                    ..Default::default()
                },
                "constrain",
            )?;
            let end = add_date_duration(
                a_date,
                &TemporalDurationData {
                    years: base_years as f64,
                    months: r2 as f64,
                    ..Default::default()
                },
                "constrain",
            )?;
            let start_ns = ymd_time_to_ns_unchecked(&start, a_time)?;
            let end_ns = ymd_time_to_ns_unchecked(&end, a_time)?;
            let den = (end_ns - start_ns).unsigned_abs();
            let rem = (b_ns - start_ns).unsigned_abs();
            let mut rounded = if rem > 0 && den > 0 {
                let quot = (r1.unsigned_abs() / inc.unsigned_abs()) as u128;
                if round_progress_up(
                    result_neg,
                    rem.min(den),
                    den,
                    quot.is_multiple_of(2),
                    opts.rounding_mode,
                ) {
                    r2
                } else {
                    r1
                }
            } else {
                r1
            };
            let mut out_years = base_years;
            if opts.largest_unit == "year"
                && rounded.unsigned_abs() == 12
                && matches!(
                    a_date.calendar.as_str(),
                    ISO_CALENDAR | "gregory" | "buddhist" | "roc" | "japanese"
                )
            {
                out_years += dir;
                rounded = 0;
            }
            out = TemporalDurationData {
                years: signed_f64(out_years),
                months: signed_f64(rounded),
                ..Default::default()
            };
        }
        "week" => {
            let base_years = if opts.largest_unit == "year" {
                out.years as i64
            } else {
                0
            };
            let base_months = if matches!(opts.largest_unit, "year" | "month") {
                out.months as i64
            } else {
                0
            };
            let start = add_date_duration(
                a_date,
                &TemporalDurationData {
                    years: base_years as f64,
                    months: base_months as f64,
                    ..Default::default()
                },
                "constrain",
            )?;
            let start_ns = ymd_time_to_ns_unchecked(&start, a_time)?;
            let rem_ns = b_ns - start_ns;
            let inc_ns = 7 * NS_PER_DAY * opts.rounding_increment;
            let signed_rem = if is_since { -rem_ns } else { rem_ns };
            let rounded_ns = round_i128_mode(signed_rem, inc_ns, opts.rounding_mode);
            let rounded_weeks = (rounded_ns / (7 * NS_PER_DAY)) as i64;
            let mut d = TemporalDurationData {
                years: signed_f64(base_years),
                months: signed_f64(base_months),
                weeks: signed_f64(rounded_weeks),
                ..Default::default()
            };
            if is_since {
                d.years = neg_val(d.years);
                d.months = neg_val(d.months);
            }
            return Ok(d);
        }
        _ => {
            let tb = balance_duration_from_ns(rem_time, NS_PER_HOUR);
            out.hours = tb.hours;
            out.minutes = tb.minutes;
            out.seconds = tb.seconds;
            out.milliseconds = tb.milliseconds;
            out.microseconds = tb.microseconds;
            out.nanoseconds = tb.nanoseconds;
        }
    }
    if is_since {
        out.years = neg_val(out.years);
        out.months = neg_val(out.months);
        out.weeks = neg_val(out.weeks);
        out.days = neg_val(out.days);
        out.hours = neg_val(out.hours);
        out.minutes = neg_val(out.minutes);
        out.seconds = neg_val(out.seconds);
        out.milliseconds = neg_val(out.milliseconds);
        out.microseconds = neg_val(out.microseconds);
        out.nanoseconds = neg_val(out.nanoseconds);
    }
    Ok(out)
}

fn neg_val(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { -v }
}

/// Computes a DST-aware difference between two `ZonedDateTime` values in the same time zone
/// and calendar for `largest_unit` in `"year" | "month" | "week" | "day"`.
fn difference_zdt_with_tz(
    az: &TemporalZonedDateTimeData,
    bz: &TemporalZonedDateTimeData,
    opts: &DiffOptions,
    is_since: bool,
) -> EcmaResult<TemporalDurationData> {
    let epoch_diff = bz.epoch_ns - az.epoch_ns;
    if epoch_diff == 0 {
        return Ok(TemporalDurationData::default());
    }
    let sign: i128 = if epoch_diff > 0 { 1 } else { -1 };
    let sign_f = sign as f64;
    let result_neg = if is_since {
        epoch_diff > 0
    } else {
        epoch_diff < 0
    };
    let (ad, at, tz_off) = zdt_parts(az)?;
    let (bd, _, _) = zdt_parts(bz)?;
    let add_date_ns = |dur: &TemporalDurationData| -> EcmaResult<i128> {
        let target = add_date_duration(&ad, dur, "constrain")?;
        zdt_local_to_epoch_ns(&az.time_zone, tz_off, &target, &at, "compatible")
    };
    let sub_day_smallest = matches!(
        opts.smallest_unit,
        "hour" | "minute" | "second" | "millisecond" | "microsecond" | "nanosecond"
    );
    let round_rem_ns = |rem_ns: i128| -> EcmaResult<i128> {
        if let Some(smallest_ns) = unit_to_ns(opts.smallest_unit)
            && sub_day_smallest
        {
            let inc = smallest_ns
                .checked_mul(opts.rounding_increment)
                .ok_or_else(|| EcmaError::RangeError("roundingIncrement overflow".into()))?;
            let signed = if is_since { -rem_ns } else { rem_ns };
            let r = round_i128_mode(signed, inc, opts.rounding_mode);
            Ok(if is_since { -r } else { r })
        } else {
            Ok(rem_ns)
        }
    };
    let apply_since = |mut d: TemporalDurationData| -> TemporalDurationData {
        if is_since {
            d.years = neg_val(d.years);
            d.months = neg_val(d.months);
            d.weeks = neg_val(d.weeks);
            d.days = neg_val(d.days);
            d.hours = neg_val(d.hours);
            d.minutes = neg_val(d.minutes);
            d.seconds = neg_val(d.seconds);
            d.milliseconds = neg_val(d.milliseconds);
            d.microseconds = neg_val(d.microseconds);
            d.nanoseconds = neg_val(d.nanoseconds);
        }
        d
    };
    let same_date = ad.year == bd.year && ad.month == bd.month && ad.day == bd.day;
    if same_date
        && opts.smallest_unit != "day"
        && !matches!(opts.smallest_unit, "year" | "month" | "week")
    {
        let rounded = round_rem_ns(epoch_diff)?;
        let mut out = balance_duration_from_ns(rounded, NS_PER_HOUR);
        if rounded != 0 && (rounded.unsigned_abs() >= NS_PER_DAY as u128) {
            let next_ns = add_date_ns(&TemporalDurationData {
                days: sign_f,
                ..Default::default()
            })?;
            if (az.epoch_ns + rounded - next_ns) * sign >= 0 {
                out = balance_duration_from_ns(az.epoch_ns + rounded - next_ns, NS_PER_HOUR);
                out.days = sign_f;
            }
        }
        return Ok(apply_since(out));
    }
    if opts.largest_unit == "day" {
        let mut days = (epoch_days_from_ymd(bd.year, bd.month, bd.day)
            - epoch_days_from_ymd(ad.year, ad.month, ad.day)) as i128;
        let mut probe_ns = add_date_ns(&TemporalDurationData {
            days: days as f64,
            ..Default::default()
        })?;
        while days != 0 && (bz.epoch_ns - probe_ns) * sign < 0 {
            days -= sign;
            probe_ns = add_date_ns(&TemporalDurationData {
                days: days as f64,
                ..Default::default()
            })?;
        }
        loop {
            let next_ns = add_date_ns(&TemporalDurationData {
                days: (days + sign) as f64,
                ..Default::default()
            })?;
            if (bz.epoch_ns - next_ns) * sign >= 0 && next_ns != probe_ns {
                days += sign;
                probe_ns = next_ns;
            } else {
                break;
            }
        }
        if opts.smallest_unit == "day" {
            let inc = opts.rounding_increment;
            let r1 = (days / inc) * inc;
            let r2 = r1 + sign * inc;
            let ns1 = add_date_ns(&TemporalDurationData {
                days: r1 as f64,
                ..Default::default()
            })?;
            let ns2 = add_date_ns(&TemporalDurationData {
                days: r2 as f64,
                ..Default::default()
            })?;
            let den = (ns2 - ns1).unsigned_abs();
            let rem = (bz.epoch_ns - ns1).unsigned_abs();
            let quot = r1.unsigned_abs() / inc.unsigned_abs();
            let rounded_days = if rem > 0
                && den > 0
                && round_progress_up(
                    result_neg,
                    rem.min(den),
                    den,
                    quot.is_multiple_of(2),
                    opts.rounding_mode,
                ) {
                r2
            } else {
                r1
            };
            return Ok(apply_since(TemporalDurationData {
                days: if rounded_days == 0 {
                    0.0
                } else {
                    rounded_days as f64
                },
                ..Default::default()
            }));
        }
        let mut rem_ns = round_rem_ns(bz.epoch_ns - probe_ns)?;
        let next_ns = add_date_ns(&TemporalDurationData {
            days: (days + sign) as f64,
            ..Default::default()
        })?;
        if next_ns != probe_ns && (probe_ns + rem_ns - next_ns) * sign >= 0 {
            days += sign;
            rem_ns = (probe_ns + rem_ns) - next_ns;
        }
        let mut out = balance_duration_from_ns(rem_ns, NS_PER_HOUR);
        out.days = if days == 0 { 0.0 } else { days as f64 };
        return Ok(apply_since(out));
    }
    // largest_unit in "year" | "month" | "week"
    if matches!(opts.smallest_unit, "year" | "month" | "week") {
        let (_, bt, _) = zdt_parts(bz)?;
        return difference_date_time_rounded(&ad, &at, &bd, &bt, opts, is_since);
    }
    let mut cal_dur = difference_calendar_date(&ad, &bd, opts.largest_unit)?;
    let mut probe_ns = add_date_ns(&cal_dur)?;
    while (bz.epoch_ns - probe_ns) * sign < 0 {
        if cal_dur.days != 0.0 {
            cal_dur.days -= sign_f;
        } else if cal_dur.weeks != 0.0 {
            cal_dur.weeks -= sign_f;
        } else if cal_dur.months != 0.0 {
            cal_dur.months -= sign_f;
        } else if cal_dur.years != 0.0 {
            cal_dur.years -= sign_f;
        } else {
            break;
        }
        probe_ns = add_date_ns(&cal_dur)?;
    }
    // Advance days while doing so does not overshoot bz.epoch_ns (DST-aware balancing).
    loop {
        let mut next_dur = cal_dur;
        next_dur.days += sign_f;
        let next_ns = add_date_ns(&next_dur)?;
        if (bz.epoch_ns - next_ns) * sign >= 0 && next_ns != probe_ns {
            cal_dur = next_dur;
            probe_ns = next_ns;
        } else {
            break;
        }
    }
    let mut rem_ns = round_rem_ns(bz.epoch_ns - probe_ns)?;
    let mut next_dur = cal_dur;
    next_dur.days += sign_f;
    let next_ns = add_date_ns(&next_dur)?;
    if next_ns != probe_ns && (probe_ns + rem_ns - next_ns) * sign >= 0 {
        cal_dur = next_dur;
        rem_ns = (probe_ns + rem_ns) - next_ns;
    }
    if opts.smallest_unit == "day" {
        let inc = opts.rounding_increment;
        let cur_days = cal_dur.days as i128;
        let r1 = (cur_days / inc) * inc;
        let r2 = r1 + sign * inc;
        let mut d1 = cal_dur;
        d1.days = r1 as f64;
        let mut d2 = cal_dur;
        d2.days = r2 as f64;
        let ns1 = add_date_ns(&d1)?;
        let ns2 = add_date_ns(&d2)?;
        let den = (ns2 - ns1).unsigned_abs();
        let rem = (bz.epoch_ns - ns1).unsigned_abs();
        let quot = (r1.unsigned_abs() / inc.unsigned_abs()) as u128;
        let rounded_days = if rem > 0
            && den > 0
            && round_progress_up(
                result_neg,
                rem.min(den),
                den,
                quot.is_multiple_of(2),
                opts.rounding_mode,
            ) {
            r2
        } else {
            r1
        };
        cal_dur.days = if rounded_days == 0 {
            0.0
        } else {
            rounded_days as f64
        };
        return Ok(apply_since(cal_dur));
    }
    let tb = balance_duration_from_ns(rem_ns, NS_PER_HOUR);
    cal_dur.hours = tb.hours;
    cal_dur.minutes = tb.minutes;
    cal_dur.seconds = tb.seconds;
    cal_dur.milliseconds = tb.milliseconds;
    cal_dur.microseconds = tb.microseconds;
    cal_dur.nanoseconds = tb.nanoseconds;
    Ok(apply_since(cal_dur))
}

/// Rounds `ns` to the nearest multiple of `increment` using the given TC39 rounding mode.
fn round_i128_mode(ns: i128, increment: i128, mode: &str) -> i128 {
    if increment <= 1 {
        return ns;
    }
    let neg = ns < 0;
    let abs = ns.unsigned_abs();
    let inc = increment as u128;
    let quot = abs / inc;
    let rem = abs % inc;
    if rem == 0 {
        return ns;
    }
    let round_up_mag = round_progress_up(neg, rem, inc, quot.is_multiple_of(2), mode);
    let rounded_quot = if round_up_mag { quot + 1 } else { quot };
    let mag = (rounded_quot * inc) as i128;
    if neg { -mag } else { mag }
}

/// Rounds `ns` to a multiple of `increment` using TC39 `RoundNumberToIncrementAsIfPositive`
/// (rounds toward/away from negative infinity rather than zero).
fn round_i128_as_if_positive(ns: i128, increment: i128, mode: &str) -> i128 {
    if increment <= 1 {
        return ns;
    }
    let quot = ns.div_euclid(increment);
    let rem = ns.rem_euclid(increment);
    if rem == 0 {
        return ns;
    }
    let is_even = quot.rem_euclid(2) == 0;
    let round_up = round_progress_up(false, rem as u128, increment as u128, is_even, mode);
    let rounded_quot = if round_up { quot + 1 } else { quot };
    rounded_quot * increment
}

/// Validates and returns a Temporal `roundingMode` option string with the given default.
fn parse_rounding_mode_default(
    vm: &mut Vm,
    opt: JsValue,
    default: &'static str,
) -> EcmaResult<&'static str> {
    if opt.is_undefined() || vm.heap.as_str(opt).is_some() {
        return Ok(default);
    }
    let Some(raw) = opt_prop_str(vm, opt, "roundingMode")? else {
        return Ok(default);
    };
    match raw.as_str() {
        "ceil" => Ok("ceil"),
        "floor" => Ok("floor"),
        "expand" => Ok("expand"),
        "trunc" => Ok("trunc"),
        "halfCeil" => Ok("halfCeil"),
        "halfFloor" => Ok("halfFloor"),
        "halfExpand" => Ok("halfExpand"),
        "halfTrunc" => Ok("halfTrunc"),
        "halfEven" => Ok("halfEven"),
        _ => Err(EcmaError::RangeError(format!(
            "Invalid roundingMode: {raw}"
        ))),
    }
}

/// Validates and returns a Temporal `roundingMode` option string (defaults to `"halfExpand"`).
fn parse_rounding_mode(vm: &mut Vm, opt: JsValue) -> EcmaResult<&'static str> {
    parse_rounding_mode_default(vm, opt, "halfExpand")
}

/// Validates and returns a Temporal `roundingIncrement` option value (`1..=1_000_000_000`).
fn parse_rounding_increment(vm: &mut Vm, opt: JsValue) -> EcmaResult<i128> {
    if opt.is_undefined() || vm.heap.as_str(opt).is_some() {
        return Ok(1);
    }
    let v = vm.get_property(opt, "roundingIncrement")?;
    if v.is_undefined() {
        return Ok(1);
    }
    let n = vm.to_number_checked(v)?;
    if !n.is_finite() {
        return Err(EcmaError::RangeError(
            "roundingIncrement must be a finite number".into(),
        ));
    }
    let inc = n.trunc();
    if !(1.0..=1_000_000_000.0).contains(&inc) {
        return Err(EcmaError::RangeError(
            "roundingIncrement must be between 1 and 1e9".into(),
        ));
    }
    Ok(inc as i128)
}

/// Validates `roundingIncrement` against `MaximumTemporalDurationRoundingIncrement(smallest_unit)`
/// (exclusive, must divide evenly).
fn validate_duration_rounding_increment(inc: i128, smallest_unit: &str) -> EcmaResult<()> {
    let max = match smallest_unit {
        "hour" => 24,
        "minute" | "second" => 60,
        "millisecond" | "microsecond" | "nanosecond" => 1000,
        _ => return Ok(()),
    };
    if inc >= max || max % inc != 0 {
        return Err(EcmaError::RangeError(format!(
            "roundingIncrement {inc} is invalid for smallestUnit {smallest_unit}"
        )));
    }
    Ok(())
}

/// Returns `true` if `val` is an ECMAScript Object (not a primitive string, symbol, or bigint).
fn is_js_object(val: JsValue) -> bool {
    val.as_handle().is_some_and(|h| {
        !matches!(
            h.kind(),
            HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
        )
    })
}

/// Ensures `options` is either `undefined` or an Object per ES2024 `GetOptionsObject`.
fn ensure_options_object(opt: JsValue) -> EcmaResult<()> {
    if opt.is_undefined() || is_js_object(opt) {
        return Ok(());
    }
    Err(EcmaError::TypeError(
        "Options must be an object or undefined".into(),
    ))
}

/// Validates and returns the Temporal `overflow` option (`"constrain"` or `"reject"`).
fn parse_overflow(vm: &mut Vm, opt: JsValue) -> EcmaResult<&'static str> {
    if opt.is_undefined() {
        return Ok("constrain");
    }
    ensure_options_object(opt)?;
    let v = vm.get_property(opt, "overflow")?;
    if v.is_undefined() {
        return Ok("constrain");
    }
    if v.as_handle().is_some_and(|h| h.kind() == HeapKind::Symbol) {
        return Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a string".into(),
        ));
    }
    let raw = vm.to_js_string(v)?;
    match raw.as_str() {
        "constrain" => Ok("constrain"),
        "reject" => Ok("reject"),
        _ => Err(EcmaError::RangeError(format!(
            "Invalid overflow option: {raw}"
        ))),
    }
}

/// Validates and returns the Temporal `disambiguation` option.
fn parse_disambiguation(vm: &mut Vm, opt: JsValue) -> EcmaResult<&'static str> {
    if opt.is_undefined() {
        return Ok("compatible");
    }
    ensure_options_object(opt)?;
    let v = vm.get_property(opt, "disambiguation")?;
    if v.is_undefined() {
        return Ok("compatible");
    }
    if v.as_handle().is_some_and(|h| h.kind() == HeapKind::Symbol) {
        return Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a string".into(),
        ));
    }
    let raw = vm.to_js_string(v)?;
    match raw.as_str() {
        "compatible" => Ok("compatible"),
        "earlier" => Ok("earlier"),
        "later" => Ok("later"),
        "reject" => Ok("reject"),
        _ => Err(EcmaError::RangeError(format!(
            "Invalid disambiguation: {raw}"
        ))),
    }
}

/// Validates and returns the Temporal `offset` option (`"prefer"`, `"use"`, `"ignore"`, `"reject"`).
fn parse_offset_option(vm: &mut Vm, opt: JsValue) -> EcmaResult<&'static str> {
    if opt.is_undefined() {
        return Ok("reject");
    }
    ensure_options_object(opt)?;
    let v = vm.get_property(opt, "offset")?;
    if v.is_undefined() {
        return Ok("reject");
    }
    if v.as_handle().is_some_and(|h| h.kind() == HeapKind::Symbol) {
        return Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a string".into(),
        ));
    }
    let raw = vm.to_js_string(v)?;
    match raw.as_str() {
        "prefer" => Ok("prefer"),
        "use" => Ok("use"),
        "ignore" => Ok("ignore"),
        "reject" => Ok("reject"),
        _ => Err(EcmaError::RangeError(format!(
            "Invalid offset option: {raw}"
        ))),
    }
}

/// Validates and returns the Temporal `toString` `offset` option (`"auto"` or `"never"`).
fn parse_show_offset(vm: &mut Vm, opt: JsValue) -> EcmaResult<&'static str> {
    if opt.is_undefined() {
        return Ok("auto");
    }
    ensure_options_object(opt)?;
    let v = vm.get_property(opt, "offset")?;
    if v.is_undefined() {
        return Ok("auto");
    }
    if v.as_handle().is_some_and(|h| h.kind() == HeapKind::Symbol) {
        return Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a string".into(),
        ));
    }
    let raw = vm.to_js_string(v)?;
    match raw.as_str() {
        "auto" => Ok("auto"),
        "never" => Ok("never"),
        _ => Err(EcmaError::RangeError(format!(
            "Invalid offset option: {raw}"
        ))),
    }
}

/// Validates and returns the Temporal `toString` `timeZoneName` option (`"auto"`, `"never"`, or `"critical"`).
fn parse_time_zone_name(vm: &mut Vm, opt: JsValue) -> EcmaResult<&'static str> {
    if opt.is_undefined() {
        return Ok("auto");
    }
    ensure_options_object(opt)?;
    let v = vm.get_property(opt, "timeZoneName")?;
    if v.is_undefined() {
        return Ok("auto");
    }
    if v.as_handle().is_some_and(|h| h.kind() == HeapKind::Symbol) {
        return Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a string".into(),
        ));
    }
    let raw = vm.to_js_string(v)?;
    match raw.as_str() {
        "auto" => Ok("auto"),
        "never" => Ok("never"),
        "critical" => Ok("critical"),
        _ => Err(EcmaError::RangeError(format!(
            "Invalid timeZoneName option: {raw}"
        ))),
    }
}

/// Maps a lowercased legacy/alias IANA time zone name to `(proper_case_id, canonical_target)`.
fn iana_legacy_link(lower: &str) -> Option<(&'static str, &'static str)> {
    let entry = match lower {
        "utc" => ("UTC", "UTC"),
        "etc/utc" => ("Etc/UTC", "UTC"),
        "etc/uct" => ("Etc/UCT", "UTC"),
        "uct" => ("UCT", "UTC"),
        "z" => ("UTC", "UTC"),
        "gmt" => ("GMT", "UTC"),
        "etc/gmt" => ("Etc/GMT", "UTC"),
        "etc/gmt+0" => ("Etc/GMT+0", "UTC"),
        "etc/gmt-0" => ("Etc/GMT-0", "UTC"),
        "etc/gmt0" => ("Etc/GMT0", "UTC"),
        "gmt+0" => ("GMT+0", "UTC"),
        "gmt-0" => ("GMT-0", "UTC"),
        "gmt0" => ("GMT0", "UTC"),
        "greenwich" => ("Greenwich", "UTC"),
        "etc/greenwich" => ("Etc/Greenwich", "UTC"),
        "universal" => ("Universal", "UTC"),
        "etc/universal" => ("Etc/Universal", "UTC"),
        "zulu" => ("Zulu", "UTC"),
        "etc/zulu" => ("Etc/Zulu", "UTC"),
        "asia/calcutta" => ("Asia/Calcutta", "Asia/Kolkata"),
        "asia/choibalsan" => ("Asia/Choibalsan", "Asia/Ulaanbaatar"),
        "asia/ulan_bator" => ("Asia/Ulan_Bator", "Asia/Ulaanbaatar"),
        "asia/istanbul" => ("Asia/Istanbul", "Europe/Istanbul"),
        "asia/saigon" => ("Asia/Saigon", "Asia/Ho_Chi_Minh"),
        "asia/katmandu" => ("Asia/Katmandu", "Asia/Kathmandu"),
        "asia/rangoon" => ("Asia/Rangoon", "Asia/Yangon"),
        "asia/dacca" => ("Asia/Dacca", "Asia/Dhaka"),
        "asia/thimbu" => ("Asia/Thimbu", "Asia/Thimphu"),
        "asia/ujung_pandang" => ("Asia/Ujung_Pandang", "Asia/Makassar"),
        "asia/ashkhabad" => ("Asia/Ashkhabad", "Asia/Ashgabat"),
        "asia/macao" => ("Asia/Macao", "Asia/Macau"),
        "asia/chungking" => ("Asia/Chungking", "Asia/Shanghai"),
        "asia/chongqing" => ("Asia/Chongqing", "Asia/Shanghai"),
        "asia/harbin" => ("Asia/Harbin", "Asia/Shanghai"),
        "asia/kashgar" => ("Asia/Kashgar", "Asia/Urumqi"),
        "asia/tel_aviv" => ("Asia/Tel_Aviv", "Asia/Jerusalem"),
        "australia/canberra" => ("Australia/Canberra", "Australia/Sydney"),
        "australia/act" => ("Australia/ACT", "Australia/Sydney"),
        "australia/nsw" => ("Australia/NSW", "Australia/Sydney"),
        "australia/victoria" => ("Australia/Victoria", "Australia/Melbourne"),
        "australia/queensland" => ("Australia/Queensland", "Australia/Brisbane"),
        "australia/south" => ("Australia/South", "Australia/Adelaide"),
        "australia/west" => ("Australia/West", "Australia/Perth"),
        "australia/north" => ("Australia/North", "Australia/Darwin"),
        "australia/tasmania" => ("Australia/Tasmania", "Australia/Hobart"),
        "australia/lhi" => ("Australia/LHI", "Australia/Lord_Howe"),
        "australia/yancowinna" => ("Australia/Yancowinna", "Australia/Broken_Hill"),
        "america/atka" => ("America/Atka", "America/Adak"),
        "america/buenos_aires" => ("America/Buenos_Aires", "America/Argentina/Buenos_Aires"),
        "america/catamarca" => ("America/Catamarca", "America/Argentina/Catamarca"),
        "america/comodrivadavia" => ("America/ComodRivadavia", "America/Argentina/Catamarca"),
        "america/argentina/comodrivadavia" => (
            "America/Argentina/ComodRivadavia",
            "America/Argentina/Catamarca",
        ),
        "america/cordoba" => ("America/Cordoba", "America/Argentina/Cordoba"),
        "america/rosario" => ("America/Rosario", "America/Argentina/Cordoba"),
        "america/jujuy" => ("America/Jujuy", "America/Argentina/Jujuy"),
        "america/mendoza" => ("America/Mendoza", "America/Argentina/Mendoza"),
        "america/indianapolis" => ("America/Indianapolis", "America/Indiana/Indianapolis"),
        "america/fort_wayne" => ("America/Fort_Wayne", "America/Indiana/Indianapolis"),
        "us/east-indiana" => ("US/East-Indiana", "America/Indiana/Indianapolis"),
        "america/knox_in" => ("America/Knox_IN", "America/Indiana/Knox"),
        "us/indiana-starke" => ("US/Indiana-Starke", "America/Indiana/Knox"),
        "america/kralendijk" => ("America/Kralendijk", "America/Curacao"),
        "america/lower_princes" => ("America/Lower_Princes", "America/Curacao"),
        "america/louisville" => ("America/Louisville", "America/Kentucky/Louisville"),
        "america/marigot" => ("America/Marigot", "America/Port_of_Spain"),
        "america/porto_acre" => ("America/Porto_Acre", "America/Rio_Branco"),
        "america/st_barthelemy" => ("America/St_Barthelemy", "America/Port_of_Spain"),
        "america/virgin" => ("America/Virgin", "America/Puerto_Rico"),
        "america/montreal" => ("America/Montreal", "America/Toronto"),
        "america/nipigon" => ("America/Nipigon", "America/Toronto"),
        "america/pangnirtung" => ("America/Pangnirtung", "America/Toronto"),
        "america/rainy_river" => ("America/Rainy_River", "America/Toronto"),
        "america/thunder_bay" => ("America/Thunder_Bay", "America/Toronto"),
        "america/yellowknife" => ("America/Yellowknife", "America/Edmonton"),
        "america/santa_isabel" => ("America/Santa_Isabel", "America/Tijuana"),
        "america/godthab" => ("America/Godthab", "America/Nuuk"),
        "america/coral_harbour" => ("America/Coral_Harbour", "America/Atikokan"),
        "america/shiprock" => ("America/Shiprock", "America/Denver"),
        "us/mountain" => ("US/Mountain", "America/Denver"),
        "america/ensanada" => ("America/Ensenada", "America/Tijuana"),
        "america/ensenada" => ("America/Ensenada", "America/Tijuana"),
        "antarctica/south_pole" => ("Antarctica/South_Pole", "Antarctica/McMurdo"),
        "atlantic/faeroe" => ("Atlantic/Faeroe", "Atlantic/Faroe"),
        "atlantic/jan_mayen" => ("Atlantic/Jan_Mayen", "Arctic/Longyearbyen"),
        "australia/currie" => ("Australia/Currie", "Australia/Hobart"),
        "brazil/acre" => ("Brazil/Acre", "America/Rio_Branco"),
        "brazil/denoronha" => ("Brazil/DeNoronha", "America/Noronha"),
        "brazil/east" => ("Brazil/East", "America/Sao_Paulo"),
        "brazil/west" => ("Brazil/West", "America/Manaus"),
        "cet" => ("CET", "Europe/Brussels"),
        "met" => ("MET", "Europe/Brussels"),
        "chile/continental" => ("Chile/Continental", "America/Santiago"),
        "chile/easterisland" => ("Chile/EasterIsland", "Pacific/Easter"),
        "eet" => ("EET", "Europe/Athens"),
        "est" => ("EST", "America/Panama"),
        "hst" => ("HST", "Pacific/Honolulu"),
        "iran" => ("Iran", "Asia/Tehran"),
        "kwajalein" => ("Kwajalein", "Pacific/Majuro"),
        "libya" => ("Libya", "Africa/Tripoli"),
        "mst" => ("MST", "America/Phoenix"),
        "mexico/bajanorte" => ("Mexico/BajaNorte", "America/Tijuana"),
        "mexico/bajasur" => ("Mexico/BajaSur", "America/Mazatlan"),
        "mexico/general" => ("Mexico/General", "America/Mexico_City"),
        "navajo" => ("Navajo", "America/Denver"),
        "w-su" => ("W-SU", "Europe/Moscow"),
        "wet" => ("WET", "Europe/Lisbon"),
        "us/aleutian" => ("US/Aleutian", "America/Adak"),
        "us/michigan" => ("US/Michigan", "America/Detroit"),
        "us/samoa" => ("US/Samoa", "Pacific/Pago_Pago"),
        "canada/saskatchewan" => ("Canada/Saskatchewan", "America/Regina"),
        "canada/yukon" => ("Canada/Yukon", "America/Whitehorse"),
        "europe/kiev" => ("Europe/Kiev", "Europe/Kyiv"),
        "europe/uzhgorod" => ("Europe/Uzhgorod", "Europe/Kyiv"),
        "europe/zaporozhye" => ("Europe/Zaporozhye", "Europe/Kyiv"),
        "europe/belfast" => ("Europe/Belfast", "Europe/London"),
        "europe/tiraspol" => ("Europe/Tiraspol", "Europe/Chisinau"),
        "europe/nicosia" => ("Europe/Nicosia", "Asia/Nicosia"),
        "africa/asmera" => ("Africa/Asmera", "Africa/Nairobi"),
        "africa/timbuktu" => ("Africa/Timbuktu", "Africa/Abidjan"),
        "pacific/samoa" => ("Pacific/Samoa", "Pacific/Pago_Pago"),
        "pacific/ponape" => ("Pacific/Ponape", "Pacific/Pohnpei"),
        "pacific/truk" => ("Pacific/Truk", "Pacific/Chuuk"),
        "pacific/yap" => ("Pacific/Yap", "Pacific/Chuuk"),
        "pacific/enderbury" => ("Pacific/Enderbury", "Pacific/Kanton"),
        "pacific/johnston" => ("Pacific/Johnston", "Pacific/Honolulu"),
        "pacific/kwajalein" => ("Pacific/Kwajalein", "Pacific/Majuro"),
        "us/eastern" => ("US/Eastern", "America/New_York"),
        "us/central" => ("US/Central", "America/Chicago"),
        "us/pacific" => ("US/Pacific", "America/Los_Angeles"),
        "us/alaska" => ("US/Alaska", "America/Anchorage"),
        "us/hawaii" => ("US/Hawaii", "Pacific/Honolulu"),
        "us/arizona" => ("US/Arizona", "America/Phoenix"),
        "canada/eastern" => ("Canada/Eastern", "America/Toronto"),
        "canada/central" => ("Canada/Central", "America/Winnipeg"),
        "canada/mountain" => ("Canada/Mountain", "America/Edmonton"),
        "canada/pacific" => ("Canada/Pacific", "America/Vancouver"),
        "canada/atlantic" => ("Canada/Atlantic", "America/Halifax"),
        "canada/newfoundland" => ("Canada/Newfoundland", "America/St_Johns"),
        "japan" => ("Japan", "Asia/Tokyo"),
        "rok" => ("ROK", "Asia/Seoul"),
        "prc" => ("PRC", "Asia/Shanghai"),
        "roc" => ("ROC", "Asia/Taipei"),
        "hongkong" => ("Hongkong", "Asia/Hong_Kong"),
        "singapore" => ("Singapore", "Asia/Singapore"),
        "israel" => ("Israel", "Asia/Jerusalem"),
        "turkey" => ("Turkey", "Europe/Istanbul"),
        "egypt" => ("Egypt", "Africa/Cairo"),
        "poland" => ("Poland", "Europe/Warsaw"),
        "portugal" => ("Portugal", "Europe/Lisbon"),
        "eire" => ("Eire", "Europe/Dublin"),
        "gb" => ("GB", "Europe/London"),
        "gb-eire" => ("GB-Eire", "Europe/London"),
        "iceland" => ("Iceland", "Atlantic/Reykjavik"),
        "cuba" => ("Cuba", "America/Havana"),
        "jamaica" => ("Jamaica", "America/Jamaica"),
        "nz" => ("NZ", "Pacific/Auckland"),
        "nz-chat" => ("NZ-CHAT", "Pacific/Chatham"),
        _ => return None,
    };
    Some(entry)
}

/// Maps legacy/alias IANA time zone names (case-insensitively) to their canonical identifier.
fn canonical_iana_tz(tz: &str) -> String {
    let lower = tz.to_ascii_lowercase();
    if let Some((_, target)) = iana_legacy_link(&lower) {
        return target.to_string();
    }
    if tz.starts_with(['+', '-']) {
        return tz.to_string();
    }
    // Title-case each '/'-delimited segment for case-insensitive IANA names (e.g. Africa/CAIRO -> Africa/Cairo)
    tz.split('/')
        .map(|seg| {
            let mut out = String::with_capacity(seg.len());
            let mut cap_next = true;
            for ch in seg.chars() {
                if ch == '_' || ch == '-' {
                    out.push(ch);
                    cap_next = true;
                } else if cap_next {
                    out.extend(ch.to_uppercase());
                    cap_next = false;
                } else {
                    out.extend(ch.to_lowercase());
                }
            }
            out
        })
        .collect::<Vec<_>>()
        .join("/")
}

/// Checks `Temporal` calendar equality against an `Intl.DateTimeFormat` instance's resolved calendar.
fn check_dtf_calendar(vm: &mut Vm, dtf: JsValue, cal: &str, allow_iso: bool) -> EcmaResult<()> {
    if allow_iso && cal == "iso8601" {
        return Ok(());
    }
    let resolved_fn = vm.get_property(dtf, "resolvedOptions")?;
    let resolved = vm.call_value(resolved_fn, dtf, &[])?;
    let dtf_cal = vm.get_property(resolved, "calendar")?;
    let dtf_cal_s = vm.to_js_string(dtf_cal)?;
    if dtf_cal_s != cal {
        return Err(EcmaError::RangeError(format!(
            "Temporal calendar '{cal}' does not match Intl.DateTimeFormat calendar '{dtf_cal_s}'"
        )));
    }
    Ok(())
}

/// Delegates `toLocaleString(locales, options)` on non-ZonedDateTime Temporal types to `Intl.DateTimeFormat`.
fn temporal_to_locale_string<F>(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
    calendar: Option<&str>,
    allow_iso: bool,
    forbidden_style: Option<&str>,
    fallback: F,
) -> EcmaResult<JsValue>
where
    F: FnOnce() -> EcmaResult<String>,
{
    let Some(intl) = vm.cur_realm.globals.get("Intl").copied() else {
        return vm.heap.alloc_string(fallback()?);
    };
    let locales = arg(args, 0);
    let options = arg(args, 1);
    if let Some(style_key) = forbidden_style
        && is_js_object(options)
        && !vm.get_property(options, style_key)?.is_undefined()
    {
        return Err(EcmaError::TypeError(format!(
            "{style_key} option is not allowed for this Temporal type"
        )));
    }
    let dtf_ctor = vm.get_property(intl, "DateTimeFormat")?;
    let dtf = vm.exec_new_with_target(dtf_ctor, &[locales, options], None)?;
    vm.push_root(dtf);
    if let Some(cal) = calendar {
        check_dtf_calendar(vm, dtf, cal, allow_iso)?;
    }
    let format_fn = vm.get_property(dtf, "format")?;
    vm.call_value(format_fn, dtf, &[this])
}

/// Delegates `Temporal.Instant.prototype.toLocaleString(locales, options)` to `Intl.DateTimeFormat`
/// with ECMA-402 `ToDateTimeOptions(options, "any", "all")` defaults.
fn instant_to_locale_string(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let ns = get_host::<TemporalInstantData>(vm, this, "Temporal.Instant")?.epoch_ns;
    let Some(intl) = vm.cur_realm.globals.get("Intl").copied() else {
        return vm.heap.alloc_string(format_instant_iso(ns, 0));
    };
    let locales = arg(args, 0);
    let raw_opts = arg(args, 1);
    if raw_opts.is_null() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let (opts_h, check_existing) = if raw_opts.is_undefined() {
        (vm.heap.alloc_object(None)?, false)
    } else {
        let proto = raw_opts.as_handle().filter(|h| {
            !matches!(
                h.kind(),
                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
            )
        });
        (vm.heap.alloc_object(proto)?, proto.is_some())
    };
    let opts_val = JsValue::from_handle(opts_h);
    vm.push_root(opts_val);
    let mut need_defaults = true;
    if check_existing {
        for prop in [
            "weekday",
            "year",
            "month",
            "day",
            "dayPeriod",
            "hour",
            "minute",
            "second",
            "fractionalSecondDigits",
            "dateStyle",
            "timeStyle",
        ] {
            if !vm.get_property(opts_val, prop)?.is_undefined() {
                need_defaults = false;
                break;
            }
        }
    }
    if need_defaults {
        let numeric = vm.heap.alloc_string("numeric")?;
        let data_desc = PropertyDescriptor::data(PropertyAttributes::new(true, true, true));
        for prop in ["year", "month", "day", "hour", "minute", "second"] {
            let _ = vm
                .heap
                .define_property(opts_h, prop, numeric, data_desc, &mut vm.shapes)?;
        }
    }
    let dtf_ctor = vm.get_property(intl, "DateTimeFormat")?;
    let dtf = vm.exec_new_with_target(dtf_ctor, &[locales, opts_val], None)?;
    vm.push_root(dtf);
    let format_fn = vm.get_property(dtf, "format")?;
    vm.call_value(format_fn, dtf, &[this])
}

/// Delegates `Temporal.Duration.prototype.toLocaleString(locales, options)` to `Intl.DurationFormat`.
fn duration_to_locale_string(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let d = *get_host::<TemporalDurationData>(vm, this, "Temporal.Duration")?;
    let Some(intl) = vm.cur_realm.globals.get("Intl").copied() else {
        return vm.heap.alloc_string(format_iso_duration(&d));
    };
    let locales = arg(args, 0);
    let options = arg(args, 1);
    let df_ctor = vm.get_property(intl, "DurationFormat")?;
    let df = vm.exec_new_with_target(df_ctor, &[locales, options], None)?;
    vm.push_root(df);
    let format_fn = vm.get_property(df, "format")?;
    vm.call_value(format_fn, df, &[this])
}

/// Delegates `Temporal.ZonedDateTime.prototype.toLocaleString(locales, options)` to `Intl.DateTimeFormat`.
fn zdt_to_locale_string(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let z = get_host::<TemporalZonedDateTimeData>(vm, this, "Temporal.ZonedDateTime")?.clone();
    let Some(intl) = vm.cur_realm.globals.get("Intl").copied() else {
        return vm.heap.alloc_string(format_zdt_iso(&z)?);
    };
    let locales = arg(args, 0);
    let raw_opts = arg(args, 1);
    let data_desc = PropertyDescriptor::data(PropertyAttributes::new(true, true, true));

    let (opts_h, need_defaults, need_tz_name) = if raw_opts.is_undefined() {
        (vm.heap.alloc_object(None)?, true, true)
    } else {
        if !is_js_object(raw_opts) {
            return Err(EcmaError::TypeError(
                "Options must be an object or undefined".into(),
            ));
        }
        if !vm.get_property(raw_opts, "timeZone")?.is_undefined() {
            return Err(EcmaError::TypeError(
                "timeZone option is not allowed for Temporal.ZonedDateTime.prototype.toLocaleString"
                    .into(),
            ));
        }
        let has_style = !vm.get_property(raw_opts, "dateStyle")?.is_undefined()
            || !vm.get_property(raw_opts, "timeStyle")?.is_undefined();
        let has_component = if has_style {
            true
        } else {
            let mut found = false;
            for key in [
                "weekday",
                "era",
                "year",
                "month",
                "day",
                "dayPeriod",
                "hour",
                "minute",
                "second",
                "fractionalSecondDigits",
            ] {
                if !vm.get_property(raw_opts, key)?.is_undefined() {
                    found = true;
                    break;
                }
            }
            found
        };
        let has_tz_name = !vm.get_property(raw_opts, "timeZoneName")?.is_undefined();
        let h = vm.heap.alloc_object(raw_opts.as_handle())?;
        (h, !has_style && !has_component, !has_style && !has_tz_name)
    };
    vm.push_root(JsValue::from_handle(opts_h));

    if need_defaults {
        for (k, v) in [
            ("year", "numeric"),
            ("month", "numeric"),
            ("day", "numeric"),
            ("hour", "numeric"),
            ("minute", "2-digit"),
            ("second", "2-digit"),
        ] {
            let val = vm.heap.alloc_string(v.to_string())?;
            let _ = vm
                .heap
                .define_property(opts_h, k, val, data_desc, &mut vm.shapes)?;
        }
    }
    if need_tz_name && need_defaults {
        let val = vm.heap.alloc_string("short".to_string())?;
        let _ = vm
            .heap
            .define_property(opts_h, "timeZoneName", val, data_desc, &mut vm.shapes)?;
    }

    let canon_tz = canonical_iana_tz(&z.time_zone);
    let tz_val = vm.heap.alloc_string(canon_tz)?;
    let _ = vm
        .heap
        .define_property(opts_h, "timeZone", tz_val, data_desc, &mut vm.shapes)?;

    let dtf_ctor = vm.get_property(intl, "DateTimeFormat")?;
    let dtf = vm.exec_new_with_target(dtf_ctor, &[locales, JsValue::from_handle(opts_h)], None)?;
    vm.push_root(dtf);
    check_dtf_calendar(vm, dtf, &z.calendar, true)?;
    let format_fn = vm.get_property(dtf, "format")?;
    let epoch_ms = z.epoch_ns.div_euclid(1_000_000) as f64;
    vm.call_value(format_fn, dtf, &[JsValue::from_f64(epoch_ms)])
}

/// Parses a `monthCode` (`"M01"`..`"M12"`, `"M13"`, `"M05L"` for Hebrew, or `"M01L"`..`"M12L"` for lunisolar calendars).
fn parse_month_code_for_calendar(
    mc: impl AsRef<str>,
    calendar: &str,
    cal_y: Option<i32>,
    overflow: &str,
) -> EcmaResult<u8> {
    let mc = mc.as_ref();
    if let Some(tz) = lunisolar_tz_hours(calendar) {
        let bytes = mc.as_bytes();
        let (month, is_leap_code) = match bytes {
            [b'M', d1, d2] if d1.is_ascii_digit() && d2.is_ascii_digit() => {
                ((d1 - b'0') * 10 + (d2 - b'0'), false)
            }
            [b'M', d1, d2, b'L'] if d1.is_ascii_digit() && d2.is_ascii_digit() => {
                ((d1 - b'0') * 10 + (d2 - b'0'), true)
            }
            _ => {
                return Err(EcmaError::RangeError(format!("Invalid monthCode: {mc}")));
            }
        };
        if !(1..=12).contains(&month) {
            return Err(EcmaError::RangeError(format!("Invalid monthCode: {mc}")));
        }
        let leap = cal_y.map_or(0, |y| lunisolar_year_info(y, tz).2);
        if is_leap_code {
            if leap == month {
                return Ok(month + 1);
            }
            if overflow == "reject" {
                return Err(EcmaError::RangeError(format!("Invalid monthCode: {mc}")));
            }
            return Ok(if leap != 0 && month > leap {
                month + 1
            } else {
                month
            });
        }
        return Ok(if leap != 0 && month > leap {
            month + 1
        } else {
            month
        });
    }
    if calendar == "hebrew" {
        let is_leap = cal_y.is_some_and(hebrew_is_leap_year);
        if mc == "M05L" {
            if is_leap {
                return Ok(6);
            }
            if overflow == "reject" {
                return Err(EcmaError::RangeError(format!("Invalid monthCode: {mc}")));
            }
            return Ok(6);
        }
        let bytes = mc.as_bytes();
        if bytes.len() != 3
            || bytes[0] != b'M'
            || !bytes[1].is_ascii_digit()
            || !bytes[2].is_ascii_digit()
        {
            return Err(EcmaError::RangeError(format!("Invalid monthCode: {mc}")));
        }
        let month = (bytes[1] - b'0') * 10 + (bytes[2] - b'0');
        if !(1..=12).contains(&month) {
            return Err(EcmaError::RangeError(format!("Invalid monthCode: {mc}")));
        }
        return Ok(if is_leap && month >= 6 {
            month + 1
        } else {
            month
        });
    }
    let bytes = mc.as_bytes();
    if bytes.len() != 3
        || bytes[0] != b'M'
        || !bytes[1].is_ascii_digit()
        || !bytes[2].is_ascii_digit()
    {
        return Err(EcmaError::RangeError(format!("Invalid monthCode: {mc}")));
    }
    let month = (bytes[1] - b'0') * 10 + (bytes[2] - b'0');
    let max_m = cal_months_in_year(calendar, cal_y.unwrap_or(1972));
    if !(1..=max_m).contains(&month) {
        return Err(EcmaError::RangeError(format!("Invalid monthCode: {mc}")));
    }
    Ok(month)
}

/// Validates TC39 `monthCode` syntax (`M` followed by 2 ASCII digits and optional `L`).
fn validate_month_code_syntax(mc: &str) -> EcmaResult<()> {
    let valid = matches!(
        mc.as_bytes(),
        [b'M', d1, d2] | [b'M', d1, d2, b'L'] if d1.is_ascii_digit() && d2.is_ascii_digit()
    );
    if !valid {
        return Err(EcmaError::RangeError(format!("Invalid monthCode: {mc}")));
    }
    Ok(())
}

/// Resolves `month` from a Temporal property bag supporting `month` and/or `monthCode`.
fn resolve_month_from_bag_for_calendar(
    vm: &mut Vm,
    val: JsValue,
    calendar: &str,
    cal_y: Option<i32>,
    overflow: &str,
    pre_mc: Option<String>,
) -> EcmaResult<u8> {
    let max_m = cal_months_in_year(calendar, cal_y.unwrap_or(1972));
    let mv = vm.get_property(val, "month")?;
    let month_opt = if mv.is_undefined() {
        None
    } else {
        let m = req_i32(vm, mv)?;
        if m < 1 {
            return Err(EcmaError::RangeError(format!("Invalid month: {m}")));
        }
        if m > i32::from(max_m) {
            if overflow == "reject" {
                return Err(EcmaError::RangeError(format!("Invalid month: {m}")));
            }
            Some(max_m)
        } else {
            Some(m as u8)
        }
    };
    let mc_opt = match pre_mc {
        Some(mc) => Some(mc),
        None => opt_prop_month_code(vm, val)?,
    };
    match (month_opt, mc_opt) {
        (None, None) => Err(EcmaError::TypeError(
            "Missing month or monthCode property".into(),
        )),
        (Some(m), None) => Ok(m),
        (None, Some(mc)) => parse_month_code_for_calendar(mc, calendar, cal_y, overflow),
        (Some(m), Some(mc)) => {
            let mc_m = parse_month_code_for_calendar(&mc, calendar, cal_y, overflow)?;
            if m != mc_m {
                return Err(EcmaError::RangeError(format!(
                    "month ({m}) and monthCode ({mc}) do not match"
                )));
            }
            Ok(m)
        }
    }
}

/// Parses `(smallest_unit_ns, largest_unit_opt, rounding_increment, rounding_mode)` from round options.
fn parse_round_options(
    vm: &mut Vm,
    opt: JsValue,
) -> EcmaResult<(Option<String>, Option<String>, i128, &'static str)> {
    if opt.is_undefined() {
        return Err(EcmaError::TypeError(
            "Options argument is required for round".into(),
        ));
    }
    if let Some(s) = vm.heap.as_str(opt) {
        return Ok((Some(s.into_owned()), None, 1, "halfExpand"));
    }
    ensure_options_object(opt)?;
    let inc = parse_rounding_increment(vm, opt)?;
    let mode = parse_rounding_mode(vm, opt)?;
    let smallest = opt_prop_str(vm, opt, "smallestUnit")?;
    Ok((smallest, None, inc, mode))
}

/// Returns the default largest unit in nanoseconds for a time/day duration.
fn default_largest_unit_ns(d: &TemporalDurationData) -> i128 {
    if d.days != 0.0 {
        NS_PER_DAY
    } else if d.hours != 0.0 {
        NS_PER_HOUR
    } else if d.minutes != 0.0 {
        NS_PER_MIN
    } else if d.seconds != 0.0 {
        NS_PER_SEC
    } else if d.milliseconds != 0.0 {
        NS_PER_MS
    } else if d.microseconds != 0.0 {
        NS_PER_US
    } else {
        1
    }
}

/// Balances a signed nanosecond duration up to `largest_ns` (no `-0.0` fields).
fn balance_duration_from_ns(ns: i128, largest_ns: i128) -> TemporalDurationData {
    let signed = |v: u128, neg: bool| -> f64 {
        if v == 0 {
            0.0
        } else if neg {
            -(v as f64)
        } else {
            v as f64
        }
    };
    let neg = ns < 0;
    let mut rem = ns.unsigned_abs();
    let days = if largest_ns >= NS_PER_DAY {
        let v = rem / (NS_PER_DAY as u128);
        rem %= NS_PER_DAY as u128;
        v
    } else {
        0
    };
    let hours = if largest_ns >= NS_PER_HOUR {
        let v = rem / (NS_PER_HOUR as u128);
        rem %= NS_PER_HOUR as u128;
        v
    } else {
        0
    };
    let minutes = if largest_ns >= NS_PER_MIN {
        let v = rem / (NS_PER_MIN as u128);
        rem %= NS_PER_MIN as u128;
        v
    } else {
        0
    };
    let seconds = if largest_ns >= NS_PER_SEC {
        let v = rem / (NS_PER_SEC as u128);
        rem %= NS_PER_SEC as u128;
        v
    } else {
        0
    };
    let milliseconds = if largest_ns >= NS_PER_MS {
        let v = rem / (NS_PER_MS as u128);
        rem %= NS_PER_MS as u128;
        v
    } else {
        0
    };
    let microseconds = if largest_ns >= NS_PER_US {
        let v = rem / (NS_PER_US as u128);
        rem %= NS_PER_US as u128;
        v
    } else {
        0
    };
    let nanoseconds = rem;
    TemporalDurationData {
        years: 0.0,
        months: 0.0,
        weeks: 0.0,
        days: signed(days, neg),
        hours: signed(hours, neg),
        minutes: signed(minutes, neg),
        seconds: signed(seconds, neg),
        milliseconds: signed(milliseconds, neg),
        microseconds: signed(microseconds, neg),
        nanoseconds: signed(nanoseconds, neg),
    }
}

/// Returns the nanosecond size of a unit name (case-sensitive TC39 singular/plural names).
fn unit_to_ns(unit: &str) -> Option<i128> {
    match unit {
        "nanosecond" | "nanoseconds" => Some(1),
        "microsecond" | "microseconds" => Some(NS_PER_US),
        "millisecond" | "milliseconds" => Some(NS_PER_MS),
        "second" | "seconds" => Some(NS_PER_SEC),
        "minute" | "minutes" => Some(NS_PER_MIN),
        "hour" | "hours" => Some(NS_PER_HOUR),
        "day" | "days" => Some(NS_PER_DAY),
        _ => None,
    }
}

/// Canonicalizes a Temporal unit name to singular form with an ordering rank (0 = ns .. 9 = year).
fn unit_rank(unit: &str) -> Option<(&'static str, u8)> {
    match unit {
        "nanosecond" | "nanoseconds" => Some(("nanosecond", 0)),
        "microsecond" | "microseconds" => Some(("microsecond", 1)),
        "millisecond" | "milliseconds" => Some(("millisecond", 2)),
        "second" | "seconds" => Some(("second", 3)),
        "minute" | "minutes" => Some(("minute", 4)),
        "hour" | "hours" => Some(("hour", 5)),
        "day" | "days" => Some(("day", 6)),
        "week" | "weeks" => Some(("week", 7)),
        "month" | "months" => Some(("month", 8)),
        "year" | "years" => Some(("year", 9)),
        _ => None,
    }
}

/// Parsed difference options for `since` / `until`.
struct DiffOptions {
    largest_unit: &'static str,
    smallest_unit: &'static str,
    rounding_increment: i128,
    rounding_mode: &'static str,
}

/// Parses and validates `GetTemporalDifferenceSettings` options in spec alphabetical order.
fn parse_diff_options(
    vm: &mut Vm,
    opt: JsValue,
    default_largest: &'static str,
    default_smallest: &'static str,
    min_rank: u8,
    max_rank: u8,
) -> EcmaResult<DiffOptions> {
    if opt.is_undefined() {
        return Ok(DiffOptions {
            largest_unit: default_largest,
            smallest_unit: default_smallest,
            rounding_increment: 1,
            rounding_mode: "trunc",
        });
    }
    ensure_options_object(opt)?;
    let largest_raw = opt_prop_str(vm, opt, "largestUnit")?;
    let r_inc = parse_rounding_increment(vm, opt)?;
    let r_mode = parse_rounding_mode_default(vm, opt, "trunc")?;
    let smallest_raw = opt_prop_str(vm, opt, "smallestUnit")?;

    let (smallest_unit, smallest_rank) = match smallest_raw.as_deref() {
        None => unit_rank(default_smallest)
            .ok_or_else(|| EcmaError::RangeError("Invalid default smallestUnit".into()))?,
        Some(u) => {
            let pair = unit_rank(u)
                .ok_or_else(|| EcmaError::RangeError(format!("Invalid smallestUnit: {u}")))?;
            if pair.1 < min_rank || pair.1 > max_rank {
                return Err(EcmaError::RangeError(format!(
                    "smallestUnit '{u}' is not allowed"
                )));
            }
            pair
        }
    };

    let (default_largest_unit, default_largest_rank) = unit_rank(default_largest)
        .ok_or_else(|| EcmaError::RangeError("Invalid default largestUnit".into()))?;

    let (largest_unit, largest_rank) = match largest_raw.as_deref() {
        None | Some("auto") => {
            if smallest_rank >= default_largest_rank {
                (smallest_unit, smallest_rank)
            } else {
                (default_largest_unit, default_largest_rank)
            }
        }
        Some(u) => {
            let pair = unit_rank(u)
                .ok_or_else(|| EcmaError::RangeError(format!("Invalid largestUnit: {u}")))?;
            if pair.1 < min_rank || pair.1 > max_rank {
                return Err(EcmaError::RangeError(format!(
                    "largestUnit '{u}' is not allowed"
                )));
            }
            pair
        }
    };

    if largest_rank < smallest_rank {
        return Err(EcmaError::RangeError(
            "largestUnit cannot be smaller than smallestUnit".into(),
        ));
    }
    validate_duration_rounding_increment(r_inc, smallest_unit)?;

    Ok(DiffOptions {
        largest_unit,
        smallest_unit,
        rounding_increment: r_inc,
        rounding_mode: r_mode,
    })
}

/// Parses and validates the `calendarName` option for `toString`.
fn parse_calendar_name(vm: &mut Vm, opt: JsValue) -> EcmaResult<&'static str> {
    if opt.is_undefined() {
        return Ok("auto");
    }
    ensure_options_object(opt)?;
    match opt_prop_str(vm, opt, "calendarName")?.as_deref() {
        None | Some("auto") => Ok("auto"),
        Some("always") => Ok("always"),
        Some("never") => Ok("never"),
        Some("critical") => Ok("critical"),
        Some(other) => Err(EcmaError::RangeError(format!(
            "Invalid calendarName: {other}"
        ))),
    }
}

/// Appends the `[u-ca=...]` or `[!u-ca=...]` calendar annotation per `calendarName`.
fn append_calendar_annotation(mut base: String, calendar: &str, calendar_name: &str) -> String {
    match calendar_name {
        "always" => {
            base.push_str("[u-ca=");
            base.push_str(calendar);
            base.push(']');
        }
        "critical" => {
            base.push_str("[!u-ca=");
            base.push_str(calendar);
            base.push(']');
        }
        "auto" if calendar != ISO_CALENDAR => {
            base.push_str("[u-ca=");
            base.push_str(calendar);
            base.push(']');
        }
        _ => {}
    }
    base
}

// ---------------------------------------------------------------------------
// VM & descriptor helpers
// ---------------------------------------------------------------------------

fn set_meta(vm: &mut Vm, fn_val: JsValue, name: &str, len: i32) -> EcmaResult<()> {
    let meta_desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, true));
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
    Ok(())
}

fn set_to_string_tag(vm: &mut Vm, obj: Handle, tag: &str) -> EcmaResult<()> {
    if let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied()
        && let Ok(tag_sym) = vm.get_property(sym_ctor, "toStringTag")
        && tag_sym
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        let key = vm.to_property_key(tag_sym).into_owned();
        let val = vm.heap.alloc_string(tag)?;
        let desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, true));
        let _ = vm
            .heap
            .define_property(obj, &key, val, desc, &mut vm.shapes)?;
    }
    Ok(())
}

fn define_method(
    vm: &mut Vm,
    target: Handle,
    name: &str,
    len: i32,
    f: BuiltinFn,
) -> EcmaResult<()> {
    let fn_val = vm.alloc_builtin(f)?;
    set_meta(vm, fn_val, name, len)?;
    let desc = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    let _ = vm
        .heap
        .define_property(target, name, fn_val, desc, &mut vm.shapes)?;
    Ok(())
}

fn define_getter(vm: &mut Vm, proto: Handle, name: &str, f: BuiltinFn) -> EcmaResult<()> {
    let getter = vm.alloc_builtin(f)?;
    set_meta(vm, getter, &format!("get {name}"), 0)?;
    let attrs = PropertyAttributes::new(false, false, true);
    vm.define_accessor(proto, name, Some(getter), None, attrs)
}

fn lookup_proto(vm: &mut Vm, type_name: &str) -> EcmaResult<Handle> {
    let temporal = vm
        .cur_realm
        .globals
        .get("Temporal")
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Temporal namespace not installed".into()))?;
    let ctor = vm.get_property(temporal, type_name)?;
    let proto = vm.get_property(ctor, "prototype")?;
    proto
        .as_handle()
        .ok_or_else(|| EcmaError::TypeError(format!("Temporal.{type_name}.prototype missing")))
}

fn alloc_with_data<T: HostData>(vm: &mut Vm, type_name: &str, data: T) -> EcmaResult<JsValue> {
    let proto = lookup_proto(vm, type_name)?;
    let h = vm.heap.alloc_object(Some(proto))?;
    vm.set_host_data(h, Box::new(data))?;
    Ok(JsValue::from_handle(h))
}

/// Returns the fresh instance to initialize, or throws if the constructor was not called
/// with `new`. The instance may inherit from the prototype of another realm.
fn ctor_target<T: HostData>(vm: &Vm, this: JsValue, type_name: &str) -> EcmaResult<Handle> {
    this.as_handle()
        .filter(|&h| {
            vm.active_new_target.is_some_and(|nt| !nt.is_undefined())
                && vm.heap.obj(h).is_some()
                && vm.host_data::<T>(h).is_none()
        })
        .ok_or_else(|| {
            EcmaError::TypeError(format!("Temporal.{type_name} constructor requires 'new'"))
        })
}

fn get_host<'a, T: HostData>(vm: &'a Vm, val: JsValue, expected: &str) -> EcmaResult<&'a T> {
    let h = val
        .as_handle()
        .ok_or_else(|| EcmaError::TypeError(format!("Expected {expected} object")))?;
    vm.host_data::<T>(h)
        .ok_or_else(|| EcmaError::TypeError(format!("Expected {expected} object")))
}

fn value_of_throws(_vm: &mut Vm, _this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    Err(EcmaError::TypeError(
        "Use compare() or equals() to compare Temporal objects".into(),
    ))
}

fn arg(args: &[JsValue], idx: usize) -> JsValue {
    args.get(idx).copied().unwrap_or_else(JsValue::undefined)
}

fn opt_num(vm: &mut Vm, val: JsValue) -> EcmaResult<Option<f64>> {
    if val.is_undefined() {
        return Ok(None);
    }
    let n = vm.to_number_checked(val)?;
    if !n.is_finite() {
        return Err(EcmaError::RangeError("Expected finite integer".into()));
    }
    Ok(Some(n))
}

fn to_integer_with_truncation_i32(vm: &mut Vm, val: JsValue) -> EcmaResult<i32> {
    let n = vm.to_number_checked(val)?;
    if !n.is_finite() {
        return Err(EcmaError::RangeError("Expected finite integer".into()));
    }
    Ok(n.trunc() as i32)
}

fn req_i32(vm: &mut Vm, val: JsValue) -> EcmaResult<i32> {
    if val.is_undefined() {
        return Err(EcmaError::TypeError(
            "Missing required numeric field".into(),
        ));
    }
    to_integer_with_truncation_i32(vm, val)
}

fn opt_i32(vm: &mut Vm, val: JsValue, default: i32) -> EcmaResult<i32> {
    if val.is_undefined() {
        return Ok(default);
    }
    req_i32(vm, val)
}

fn opt_prop_f64(vm: &mut Vm, obj: JsValue, key: &str) -> EcmaResult<Option<f64>> {
    let v = vm.get_property(obj, key)?;
    opt_num(vm, v)
}

fn opt_prop_str(vm: &mut Vm, obj: JsValue, key: &str) -> EcmaResult<Option<String>> {
    if obj.is_undefined() || obj.is_null() {
        return Ok(None);
    }
    let v = vm.get_property(obj, key)?;
    if v.is_undefined() {
        return Ok(None);
    }
    if v.as_handle().is_some_and(|h| h.kind() == HeapKind::Symbol) {
        return Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a string".into(),
        ));
    }
    Ok(Some(vm.to_js_string(v)?))
}

fn opt_prop_month_code(vm: &mut Vm, obj: JsValue) -> EcmaResult<Option<String>> {
    if obj.is_undefined() || obj.is_null() {
        return Ok(None);
    }
    let v = vm.get_property(obj, "monthCode")?;
    if v.is_undefined() {
        return Ok(None);
    }
    if let Some(s) = vm.heap.as_str(v) {
        let s = s.into_owned();
        validate_month_code_syntax(&s)?;
        return Ok(Some(s));
    }
    if v.as_handle().is_some_and(|h| {
        !matches!(
            h.kind(),
            HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
        )
    }) {
        let prim = vm.to_primitive_hint(v, "string")?;
        if let Some(s) = vm.heap.as_str(prim) {
            let s = s.into_owned();
            validate_month_code_syntax(&s)?;
            return Ok(Some(s));
        }
    }
    Err(EcmaError::TypeError("monthCode must be a string".into()))
}

fn opt_prop_strict_offset_str(vm: &mut Vm, obj: JsValue) -> EcmaResult<Option<String>> {
    if obj.is_undefined() || obj.is_null() {
        return Ok(None);
    }
    let v = vm.get_property(obj, "offset")?;
    if v.is_undefined() {
        return Ok(None);
    }
    if let Some(s) = vm.heap.as_str(v) {
        return Ok(Some(s.into_owned()));
    }
    if v.as_handle().is_some_and(|h| {
        !matches!(
            h.kind(),
            HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
        )
    }) {
        let prim = vm.to_primitive_hint(v, "string")?;
        if let Some(s) = vm.heap.as_str(prim) {
            return Ok(Some(s.into_owned()));
        }
    }
    Err(EcmaError::TypeError("offset must be a string".into()))
}

fn to_tz_id_arg(vm: &mut Vm, val: JsValue) -> EcmaResult<String> {
    if let Some(s) = vm.heap.as_str(val) {
        return Ok(s.into_owned());
    }
    if let Ok(z) = get_host::<TemporalZonedDateTimeData>(vm, val, "Temporal.ZonedDateTime") {
        return Ok(z.time_zone.clone());
    }
    Err(EcmaError::TypeError(
        "timeZone must be a string or Temporal.ZonedDateTime".into(),
    ))
}

fn opt_prop_tz_str(vm: &mut Vm, obj: JsValue, key: &str) -> EcmaResult<Option<String>> {
    if obj.is_undefined() || obj.is_null() {
        return Ok(None);
    }
    let v = vm.get_property(obj, key)?;
    if v.is_undefined() {
        return Ok(None);
    }
    Ok(Some(to_tz_id_arg(vm, v)?))
}

/// Rejects Temporal instances or objects with non-`undefined` `calendar` or `timeZone`
/// properties per `RejectTemporalLikeObject`.
fn reject_temporal_like_calendar_tz(vm: &mut Vm, like: JsValue) -> EcmaResult<()> {
    let is_temporal_obj = like.as_handle().is_some_and(|h| {
        vm.host_data::<TemporalPlainDateData>(h).is_some()
            || vm.host_data::<TemporalPlainDateTimeData>(h).is_some()
            || vm.host_data::<TemporalPlainTimeData>(h).is_some()
            || vm.host_data::<TemporalPlainYearMonthData>(h).is_some()
            || vm.host_data::<TemporalPlainMonthDayData>(h).is_some()
            || vm.host_data::<TemporalZonedDateTimeData>(h).is_some()
            || vm.host_data::<TemporalInstantData>(h).is_some()
    });
    if is_temporal_obj {
        return Err(EcmaError::TypeError(
            "Argument cannot be a Temporal object".into(),
        ));
    }
    if !vm.get_property(like, "calendar")?.is_undefined() {
        return Err(EcmaError::TypeError(
            "Argument cannot have a calendar property".into(),
        ));
    }
    if !vm.get_property(like, "timeZone")?.is_undefined() {
        return Err(EcmaError::TypeError(
            "Argument cannot have a timeZone property".into(),
        ));
    }
    Ok(())
}

fn to_calendar_id_arg(vm: &Vm, val: JsValue) -> EcmaResult<String> {
    if val.is_undefined() {
        return Ok(ISO_CALENDAR.to_string());
    }
    let Some(s) = vm.heap.as_str(val) else {
        return Err(EcmaError::TypeError(
            "Calendar identifier must be a string".into(),
        ));
    };
    normalize_calendar(Some(&s))
}

fn to_calendar_arg(vm: &Vm, val: JsValue) -> EcmaResult<String> {
    if let Some(h) = val.as_handle() {
        if let Some(d) = vm.host_data::<TemporalPlainDateData>(h) {
            return Ok(d.calendar.clone());
        }
        if let Some(dt) = vm.host_data::<TemporalPlainDateTimeData>(h) {
            return Ok(dt.date.calendar.clone());
        }
        if let Some(ym) = vm.host_data::<TemporalPlainYearMonthData>(h) {
            return Ok(ym.calendar.clone());
        }
        if let Some(md) = vm.host_data::<TemporalPlainMonthDayData>(h) {
            return Ok(md.calendar.clone());
        }
        if let Some(z) = vm.host_data::<TemporalZonedDateTimeData>(h) {
            return Ok(z.calendar.clone());
        }
    }
    let Some(s) = vm.heap.as_str(val) else {
        return Err(EcmaError::TypeError(
            "Calendar identifier must be a string".into(),
        ));
    };
    normalize_calendar_or_iso(Some(&s))
}

/// Implements `GetTemporalCalendarWithISODefault(item)` for property bags.
fn resolve_calendar_property(vm: &mut Vm, val: JsValue) -> EcmaResult<String> {
    let cal_val = vm.get_property(val, "calendar")?;
    if cal_val.is_undefined() {
        return Ok(ISO_CALENDAR.to_string());
    }
    if let Some(h) = cal_val.as_handle() {
        if let Some(d) = vm.host_data::<TemporalPlainDateData>(h) {
            return Ok(d.calendar.clone());
        }
        if let Some(dt) = vm.host_data::<TemporalPlainDateTimeData>(h) {
            return Ok(dt.date.calendar.clone());
        }
        if let Some(ym) = vm.host_data::<TemporalPlainYearMonthData>(h) {
            return Ok(ym.calendar.clone());
        }
        if let Some(md) = vm.host_data::<TemporalPlainMonthDayData>(h) {
            return Ok(md.calendar.clone());
        }
        if let Some(z) = vm.host_data::<TemporalZonedDateTimeData>(h) {
            return Ok(z.calendar.clone());
        }
    }
    if let Some(s) = vm.heap.as_str(cal_val) {
        return normalize_calendar_or_iso(Some(&s));
    }
    Err(EcmaError::TypeError("Invalid calendar value".into()))
}

/// Converts a JS value to `TemporalDurationData` (accepts Duration, string, or object).
fn to_duration_data(vm: &mut Vm, val: JsValue) -> EcmaResult<TemporalDurationData> {
    if let Some(h) = val.as_handle()
        && let Some(d) = vm.host_data::<TemporalDurationData>(h)
    {
        return Ok(*d);
    }
    if let Some(s) = vm.heap.as_str(val) {
        return parse_iso_duration(&s);
    }
    if !is_js_object(val) {
        return Err(EcmaError::TypeError("Invalid duration value".into()));
    }
    let mut any_defined = false;
    let mut read_unit = |vm: &mut Vm, key: &str| -> EcmaResult<f64> {
        match opt_prop_f64(vm, val, key)? {
            Some(v) => {
                any_defined = true;
                Ok(v)
            }
            None => Ok(0.0),
        }
    };
    let mut d = TemporalDurationData {
        days: read_unit(vm, "days")?,
        hours: read_unit(vm, "hours")?,
        microseconds: read_unit(vm, "microseconds")?,
        milliseconds: read_unit(vm, "milliseconds")?,
        minutes: read_unit(vm, "minutes")?,
        months: read_unit(vm, "months")?,
        nanoseconds: read_unit(vm, "nanoseconds")?,
        seconds: read_unit(vm, "seconds")?,
        weeks: read_unit(vm, "weeks")?,
        years: read_unit(vm, "years")?,
    };
    if !any_defined {
        return Err(EcmaError::TypeError(
            "Duration object must specify at least one duration unit".into(),
        ));
    }
    normalize_duration(&mut d)?;
    Ok(d)
}

/// Converts a JS value to `TemporalInstantData`.
fn to_instant_data(vm: &mut Vm, val: JsValue) -> EcmaResult<TemporalInstantData> {
    if let Some(h) = val.as_handle() {
        if let Some(d) = vm.host_data::<TemporalInstantData>(h) {
            return Ok(TemporalInstantData {
                epoch_ns: d.epoch_ns,
            });
        }
        if let Some(z) = vm.host_data::<TemporalZonedDateTimeData>(h) {
            return Ok(TemporalInstantData {
                epoch_ns: z.epoch_ns,
            });
        }
    }
    let raw = if let Some(s) = vm.heap.as_str(val) {
        s.into_owned()
    } else if val.as_handle().is_some_and(|h| {
        !matches!(
            h.kind(),
            HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
        )
    }) {
        let prim = vm.to_primitive_hint(val, "string")?;
        if let Some(s) = vm.heap.as_str(prim) {
            s.into_owned()
        } else {
            return Err(EcmaError::TypeError(
                "Instant argument must convert to a string".into(),
            ));
        }
    } else {
        return Err(EcmaError::TypeError(
            "Instant argument must be an Instant, ZonedDateTime, string, or object".into(),
        ));
    };
    let (date, time, offset_ns, _) = parse_iso_datetime_full_opts(&raw, false, false, false)?;
    let off = offset_ns
        .ok_or_else(|| EcmaError::RangeError("Instant string must include UTC offset".into()))?;
    let epoch_ns = ymd_time_to_epoch_ns(&date, &time, off)?;
    Ok(TemporalInstantData { epoch_ns })
}

/// Returns `true` if the core ISO date-time string carries a `Z`/`z` UTC designator.
fn has_utc_designator(core: &str) -> bool {
    core.find(['T', 't', ' '])
        .is_some_and(|i| core[i + 1..].ends_with(['Z', 'z']))
}

struct RawDateFields {
    calendar: String,
    year: i32,
    month: Option<i32>,
    month_code: Option<String>,
    day: Option<i32>,
}

fn read_plain_date_fields(vm: &mut Vm, val: JsValue) -> EcmaResult<RawDateFields> {
    let calendar = resolve_calendar_property(vm, val)?;
    let dv = vm.get_property(val, "day")?;
    let day = if dv.is_undefined() {
        None
    } else {
        Some(req_i32(vm, dv)?)
    };
    let mv = vm.get_property(val, "month")?;
    let month = if mv.is_undefined() {
        None
    } else {
        Some(req_i32(vm, mv)?)
    };
    let month_code = opt_prop_month_code(vm, val)?;
    let year = resolve_year_from_bag(vm, val, &calendar)?;
    Ok(RawDateFields {
        calendar,
        year,
        month,
        month_code,
        day,
    })
}

fn finalize_plain_date_fields(
    fields: RawDateFields,
    overflow: &str,
) -> EcmaResult<TemporalPlainDateData> {
    let cal_year = fields.year;
    let calendar = fields.calendar;
    if fields.month.is_none() && fields.month_code.is_none() {
        return Err(EcmaError::TypeError(
            "Missing month or monthCode property".into(),
        ));
    }
    let raw_day = fields
        .day
        .ok_or_else(|| EcmaError::TypeError("Missing day property".into()))?;
    let max_m = cal_months_in_year(&calendar, cal_year);
    let month_opt = match fields.month {
        None => None,
        Some(m) => {
            if m < 1 {
                return Err(EcmaError::RangeError(format!("Invalid month: {m}")));
            }
            if m > i32::from(max_m) {
                if overflow == "reject" {
                    return Err(EcmaError::RangeError(format!("Invalid month: {m}")));
                }
                Some(max_m)
            } else {
                Some(m as u8)
            }
        }
    };
    let cal_month = match (month_opt, fields.month_code) {
        (None, None) => {
            return Err(EcmaError::TypeError(
                "Missing month or monthCode property".into(),
            ));
        }
        (Some(m), None) => m,
        (None, Some(mc)) => parse_month_code_for_calendar(mc, &calendar, Some(cal_year), overflow)?,
        (Some(m), Some(mc)) => {
            let mc_m = parse_month_code_for_calendar(&mc, &calendar, Some(cal_year), overflow)?;
            if m != mc_m {
                return Err(EcmaError::RangeError(format!(
                    "month ({m}) and monthCode ({mc}) do not match"
                )));
            }
            m
        }
    };
    if raw_day < 1 {
        return Err(EcmaError::RangeError(format!("Invalid day: {raw_day}")));
    }
    let max_d = if is_arithmetic_calendar(&calendar) {
        cal_days_in_month(&calendar, cal_year, cal_month)
    } else {
        days_in_month(cal_year, cal_month)
    };
    let cal_day = if raw_day > i32::from(max_d) {
        if overflow == "reject" {
            return Err(EcmaError::RangeError(format!("Invalid day: {raw_day}")));
        }
        max_d
    } else {
        raw_day as u8
    };
    let (year, month, day) = if is_arithmetic_calendar(&calendar) {
        cal_to_iso_ymd(&calendar, cal_year, cal_month, cal_day)
    } else {
        (cal_year, cal_month, cal_day)
    };
    validate_iso_date(year, month, day)?;
    Ok(TemporalPlainDateData {
        year,
        month,
        day,
        calendar,
    })
}

/// Converts a JS value to `TemporalPlainDateData` with `overflow` handling.
fn to_plain_date_data_with_overflow(
    vm: &mut Vm,
    val: JsValue,
    overflow: &str,
) -> EcmaResult<TemporalPlainDateData> {
    if let Some(h) = val.as_handle() {
        if let Some(d) = vm.host_data::<TemporalPlainDateData>(h) {
            return Ok(d.clone());
        }
        if let Some(dt) = vm.host_data::<TemporalPlainDateTimeData>(h) {
            return Ok(dt.date.clone());
        }
        if let Some(z) = vm.host_data::<TemporalZonedDateTimeData>(h) {
            let off = tz_offset_ns_at(&z.time_zone, z.epoch_ns)?;
            let (d, _) = epoch_ns_to_date_time(z.epoch_ns, off, &z.calendar);
            return Ok(d);
        }
    }
    if let Some(s) = vm.heap.as_str(val) {
        let (core, _, _) = strip_annotations(s.trim())?;
        if has_utc_designator(core) {
            return Err(EcmaError::RangeError(format!(
                "UTC designator Z is invalid for PlainDate: {s}"
            )));
        }
        let (d, _, _, _) = parse_iso_datetime_full_opts(&s, true, true, false)?;
        return Ok(d);
    }
    if !is_js_object(val) {
        return Err(EcmaError::TypeError("Invalid PlainDate value".into()));
    }
    let fields = read_plain_date_fields(vm, val)?;
    finalize_plain_date_fields(fields, overflow)
}

/// Converts a JS value to `TemporalPlainDateData` (default `"constrain"` overflow).
fn to_plain_date_data(vm: &mut Vm, val: JsValue) -> EcmaResult<TemporalPlainDateData> {
    to_plain_date_data_with_overflow(vm, val, "constrain")
}

/// Validates that a numeric UTC offset in an ISO string matches a bracketed
/// time zone annotation when `offset` is `"reject"` (default).
fn validate_offset_matches_tz_annotation(s: &str) -> EcmaResult<()> {
    let (core, tz_ann, _) = strip_annotations(s.trim())?;
    let Some(ann) = tz_ann else {
        return Ok(());
    };
    let Some(idx) = core.find(['T', 't', ' ']) else {
        return Ok(());
    };
    let to = &core[idx + 1..];
    // `Z` / `z` has offsetBehaviour = "exact" and is not checked against [TimeZone].
    if to.ends_with(['Z', 'z']) {
        return Ok(());
    }
    let Some(off_idx) = to.rfind(['+', '-']) else {
        return Ok(());
    };
    let off_ns = parse_tz_offset_ns(&to[off_idx..])?;
    let expected = if ann.eq_ignore_ascii_case("UTC")
        || ann.eq_ignore_ascii_case("Etc/UTC")
        || ann.eq_ignore_ascii_case("GMT")
        || ann.eq_ignore_ascii_case("Z")
        || ann.starts_with(['+', '-'])
    {
        parse_tz_offset_ns_simple(&ann)?
    } else {
        return Ok(());
    };
    if off_ns != expected {
        return Err(EcmaError::RangeError(format!(
            "Offset does not match time zone annotation: {s}"
        )));
    }
    Ok(())
}

/// Converts a `relativeTo` JS value to `(PlainDate, Option<ZonedDateTime>)`,
/// rejecting mismatched numeric UTC offsets against bracketed time zone annotations.
fn to_relative_to_full(
    vm: &mut Vm,
    val: JsValue,
) -> EcmaResult<(TemporalPlainDateData, Option<TemporalZonedDateTimeData>)> {
    if let Some(s) = vm.heap.as_str(val) {
        let (core, tz_ann, _) = strip_annotations(s.trim())?;
        if tz_ann.is_some() {
            validate_offset_matches_tz_annotation(&s)?;
            let (date, time, offset_ns, raw_tz) = parse_iso_datetime_full(&s)?;
            let raw_tz = raw_tz.ok_or_else(|| {
                EcmaError::RangeError("Invalid time zone annotation in relativeTo".into())
            })?;
            let (tz_id, tz_off) = canonicalize_bare_tz_id(&raw_tz)?;
            if !has_utc_designator(core) {
                let ep = epoch_days_from_ymd(date.year, date.month, date.day);
                if !(-100_000_000..=100_000_000).contains(&ep) {
                    return Err(EcmaError::RangeError(
                        "ZonedDateTime wall-clock time is outside the representable range".into(),
                    ));
                }
            }
            let epoch_ns = if has_utc_designator(core) {
                ymd_time_to_epoch_ns(&date, &time, 0)?
            } else {
                let raw_off_s = extract_raw_offset_str(&s);
                let match_minutes = raw_off_s.is_some_and(|r| !offset_str_has_seconds(r));
                let off_str = offset_ns.map(format_offset_ns);
                let parsed_off = offset_ns.zip(off_str.as_deref());
                zdt_local_with_offset_opt_inner(
                    &tz_id,
                    tz_off,
                    &date,
                    &time,
                    parsed_off,
                    "reject",
                    "compatible",
                    match_minutes,
                )?
            };
            let zdt = TemporalZonedDateTimeData {
                epoch_ns,
                time_zone: tz_id,
                calendar: date.calendar.clone(),
            };
            return Ok((date, Some(zdt)));
        }
        if has_utc_designator(core) {
            return Err(EcmaError::RangeError(format!(
                "UTC designator Z is invalid for PlainDate: {s}"
            )));
        }
        let (date, time, _, _) = parse_iso_datetime_full(&s)?;
        if core.contains(['T', 't', ' ']) {
            validate_iso_datetime_ns(ymd_time_to_ns_unchecked(&date, &time)?)?;
        } else {
            validate_iso_date(date.year, date.month, date.day)?;
        }
        return Ok((date, None));
    }
    let zdt_obj = val
        .as_handle()
        .and_then(|h| vm.host_data::<TemporalZonedDateTimeData>(h).cloned());
    let is_temporal_obj = val.as_handle().is_some_and(|h| {
        vm.host_data::<TemporalPlainDateData>(h).is_some()
            || vm.host_data::<TemporalPlainDateTimeData>(h).is_some()
            || vm.host_data::<TemporalZonedDateTimeData>(h).is_some()
    });
    if !is_temporal_obj && is_js_object(val) {
        let calendar = resolve_calendar_property(vm, val)?;
        let dv = vm.get_property(val, "day")?;
        let day = if dv.is_undefined() {
            None
        } else {
            Some(req_i32(vm, dv)?)
        };
        let hv = vm.get_property(val, "hour")?;
        let hour = if hv.is_undefined() {
            0u8
        } else {
            to_integer_with_truncation_i32(vm, hv)?.clamp(0, 23) as u8
        };
        let usv = vm.get_property(val, "microsecond")?;
        let microsecond = if usv.is_undefined() {
            0u16
        } else {
            to_integer_with_truncation_i32(vm, usv)?.clamp(0, 999) as u16
        };
        let msv = vm.get_property(val, "millisecond")?;
        let millisecond = if msv.is_undefined() {
            0u16
        } else {
            to_integer_with_truncation_i32(vm, msv)?.clamp(0, 999) as u16
        };
        let minv = vm.get_property(val, "minute")?;
        let minute = if minv.is_undefined() {
            0u8
        } else {
            to_integer_with_truncation_i32(vm, minv)?.clamp(0, 59) as u8
        };
        let mv = vm.get_property(val, "month")?;
        let month = if mv.is_undefined() {
            None
        } else {
            Some(req_i32(vm, mv)?)
        };
        let month_code = opt_prop_month_code(vm, val)?;
        let nsv = vm.get_property(val, "nanosecond")?;
        let nanosecond = if nsv.is_undefined() {
            0u16
        } else {
            to_integer_with_truncation_i32(vm, nsv)?.clamp(0, 999) as u16
        };
        let pre_offset_ns = if let Some(off_s) = opt_prop_strict_offset_str(vm, val)? {
            Some(parse_numeric_utc_offset_ns(&off_s, true)?)
        } else {
            None
        };
        let sv = vm.get_property(val, "second")?;
        let second = if sv.is_undefined() {
            0u8
        } else {
            to_integer_with_truncation_i32(vm, sv)?.clamp(0, 59) as u8
        };
        let tz_opt = opt_prop_tz_str(vm, val, "timeZone")?;
        let year = resolve_year_from_bag(vm, val, &calendar)?;
        let date = finalize_plain_date_fields(
            RawDateFields {
                calendar: calendar.clone(),
                year,
                month,
                month_code,
                day,
            },
            "constrain",
        )?;
        let zdt = if let Some(tz) = tz_opt {
            let (tz_id, tz_off) = canonicalize_tz_id(&tz)?;
            let time = TemporalPlainTimeData {
                hour,
                minute,
                second,
                millisecond,
                microsecond,
                nanosecond,
            };
            let tz_data = load_tz_data(&tz_id);
            if let Some(off_ns) = pre_offset_ns {
                if let Some(td) = &tz_data {
                    let cand = ymd_time_to_epoch_ns(&date, &time, off_ns)?;
                    if td.offset_ns_at(cand) != off_ns {
                        return Err(EcmaError::RangeError(format!(
                            "Offset does not match time zone {tz}"
                        )));
                    }
                } else if off_ns != tz_off {
                    return Err(EcmaError::RangeError(format!(
                        "Offset does not match time zone {tz}"
                    )));
                }
            }
            let epoch_ns = if let Some(off_ns) = pre_offset_ns {
                ymd_time_to_epoch_ns(&date, &time, off_ns)?
            } else if let Some(td) = tz_data {
                td.local_to_epoch_ns(&date, &time, "compatible")?
            } else {
                ymd_time_to_epoch_ns(&date, &time, tz_off)?
            };
            Some(TemporalZonedDateTimeData {
                epoch_ns,
                time_zone: tz_id,
                calendar,
            })
        } else {
            zdt_obj
        };
        return Ok((date, zdt));
    }
    let date = to_plain_date_data(vm, val)?;
    Ok((date, zdt_obj))
}

/// Converts a `relativeTo` JS value to `TemporalPlainDateData`, rejecting
/// mismatched numeric UTC offsets against bracketed time zone annotations.
fn to_relative_to_date_and_zdt_ns(
    vm: &mut Vm,
    val: JsValue,
) -> EcmaResult<(TemporalPlainDateData, Option<i128>)> {
    let (d, z) = to_relative_to_full(vm, val)?;
    Ok((d, z.map(|zdt| zdt.epoch_ns)))
}

/// Returns `true` if `s` (without leading `T`/`t` or date separator) is ambiguous
/// between a `PlainTime` and a `PlainYearMonth` (`YYYY-MM`/`YYYYMM`) or
/// `PlainMonthDay` (`MM-DD`/`MMDD`).
fn is_ambiguous_plain_time_string(s: &str) -> bool {
    let b = s.as_bytes();
    match b.len() {
        4 if b.iter().all(u8::is_ascii_digit) => {
            let m = (b[0] - b'0') * 10 + (b[1] - b'0');
            let d = (b[2] - b'0') * 10 + (b[3] - b'0');
            (1..=12).contains(&m) && (1..=days_in_month(1972, m)).contains(&d)
        }
        5 if b[2] == b'-'
            && b[0..2].iter().all(u8::is_ascii_digit)
            && b[3..5].iter().all(u8::is_ascii_digit) =>
        {
            let m = (b[0] - b'0') * 10 + (b[1] - b'0');
            let d = (b[3] - b'0') * 10 + (b[4] - b'0');
            (1..=12).contains(&m) && (1..=days_in_month(1972, m)).contains(&d)
        }
        6 if b.iter().all(u8::is_ascii_digit) => {
            let m = (b[4] - b'0') * 10 + (b[5] - b'0');
            (1..=12).contains(&m)
        }
        7 if b[4] == b'-'
            && b[0..4].iter().all(u8::is_ascii_digit)
            && b[5..7].iter().all(u8::is_ascii_digit) =>
        {
            let m = (b[5] - b'0') * 10 + (b[6] - b'0');
            (1..=12).contains(&m)
        }
        _ => false,
    }
}

/// Converts a JS value to `TemporalPlainTimeData`.
fn to_plain_time_data(vm: &mut Vm, val: JsValue) -> EcmaResult<TemporalPlainTimeData> {
    to_plain_time_data_with_overflow(vm, val, Some("constrain"))
}

fn regulate_time_field(name: &str, v: f64, max: i32, overflow: &str) -> EcmaResult<u16> {
    let n = v.trunc();
    if n < 0.0 || !n.is_finite() {
        return Err(EcmaError::RangeError(format!("Invalid {name}: {v}")));
    }
    if n > f64::from(max) {
        if overflow == "reject" {
            return Err(EcmaError::RangeError(format!("Invalid {name}: {v}")));
        }
        return Ok(max as u16);
    }
    Ok(n as u16)
}

fn to_plain_time_data_with_overflow(
    vm: &mut Vm,
    val: JsValue,
    overflow_opt: Option<&str>,
) -> EcmaResult<TemporalPlainTimeData> {
    if let Some(h) = val.as_handle() {
        if let Some(t) = vm.host_data::<TemporalPlainTimeData>(h) {
            return Ok(*t);
        }
        if let Some(dt) = vm.host_data::<TemporalPlainDateTimeData>(h) {
            return Ok(dt.time);
        }
        if let Some(z) = vm.host_data::<TemporalZonedDateTimeData>(h) {
            let off = tz_offset_ns_at(&z.time_zone, z.epoch_ns)?;
            let (_, t) = epoch_ns_to_date_time(z.epoch_ns, off, &z.calendar);
            return Ok(t);
        }
    }
    if let Some(s) = vm.heap.as_str(val) {
        let s = s.trim();
        let (core, tz_ann, _) = strip_annotations(s)?;
        if let Some(ann) = &tz_ann {
            validate_tz_annotation_syntax(ann)?;
        }
        let time_part = if let Some(rest) = core.strip_prefix(['T', 't']) {
            rest
        } else if let Some(idx) = core.find(['T', 't', ' ']) {
            let _ = parse_iso_date_core_inner(&core[..idx], true)?;
            &core[idx + 1..]
        } else {
            if is_ambiguous_plain_time_string(core) {
                return Err(EcmaError::RangeError(format!(
                    "Ambiguous time string requires 'T' prefix: {s}"
                )));
            }
            core
        };
        if time_part.ends_with(['Z', 'z']) {
            return Err(EcmaError::RangeError(
                "UTC designator is not valid in a PlainTime string".into(),
            ));
        }
        let time_str = if let Some(idx) = time_part.rfind(['+', '-']) {
            let _ = parse_tz_offset_ns(&time_part[idx..])?;
            &time_part[..idx]
        } else {
            time_part
        };
        return parse_iso_time_core(time_str);
    }
    if !is_js_object(val) {
        return Err(EcmaError::TypeError("Invalid PlainTime value".into()));
    }
    let hour_opt = opt_prop_f64(vm, val, "hour")?;
    let minute_opt = opt_prop_f64(vm, val, "minute")?;
    let second_opt = opt_prop_f64(vm, val, "second")?;
    let ms_opt = opt_prop_f64(vm, val, "millisecond")?;
    let us_opt = opt_prop_f64(vm, val, "microsecond")?;
    let ns_opt = opt_prop_f64(vm, val, "nanosecond")?;
    if hour_opt.is_none()
        && minute_opt.is_none()
        && second_opt.is_none()
        && ms_opt.is_none()
        && us_opt.is_none()
        && ns_opt.is_none()
    {
        return Err(EcmaError::TypeError(
            "Time property bag must define at least one time field".into(),
        ));
    }
    let overflow = overflow_opt.unwrap_or("constrain");
    let t = TemporalPlainTimeData {
        hour: regulate_time_field("hour", hour_opt.unwrap_or(0.0), 23, overflow)? as u8,
        minute: regulate_time_field("minute", minute_opt.unwrap_or(0.0), 59, overflow)? as u8,
        second: regulate_time_field("second", second_opt.unwrap_or(0.0), 59, overflow)? as u8,
        millisecond: regulate_time_field("millisecond", ms_opt.unwrap_or(0.0), 999, overflow)?,
        microsecond: regulate_time_field("microsecond", us_opt.unwrap_or(0.0), 999, overflow)?,
        nanosecond: regulate_time_field("nanosecond", ns_opt.unwrap_or(0.0), 999, overflow)?,
    };
    validate_iso_time(&t)?;
    Ok(t)
}

struct RawDateTimeFields {
    date: RawDateFields,
    hour: u8,
    minute: u8,
    second: u8,
    millisecond: u16,
    microsecond: u16,
    nanosecond: u16,
}

fn read_plain_date_time_fields(vm: &mut Vm, val: JsValue) -> EcmaResult<RawDateTimeFields> {
    let calendar = resolve_calendar_property(vm, val)?;
    let dv = vm.get_property(val, "day")?;
    let day = if dv.is_undefined() {
        None
    } else {
        Some(req_i32(vm, dv)?)
    };
    let hour = opt_prop_f64(vm, val, "hour")?.unwrap_or(0.0).trunc() as u8;
    let microsecond = opt_prop_f64(vm, val, "microsecond")?.unwrap_or(0.0).trunc() as u16;
    let millisecond = opt_prop_f64(vm, val, "millisecond")?.unwrap_or(0.0).trunc() as u16;
    let minute = opt_prop_f64(vm, val, "minute")?.unwrap_or(0.0).trunc() as u8;
    let mv = vm.get_property(val, "month")?;
    let month = if mv.is_undefined() {
        None
    } else {
        Some(req_i32(vm, mv)?)
    };
    let month_code = opt_prop_month_code(vm, val)?;
    let nanosecond = opt_prop_f64(vm, val, "nanosecond")?.unwrap_or(0.0).trunc() as u16;
    let second = opt_prop_f64(vm, val, "second")?.unwrap_or(0.0).trunc() as u8;
    let year = resolve_year_from_bag(vm, val, &calendar)?;
    Ok(RawDateTimeFields {
        date: RawDateFields {
            calendar,
            year,
            month,
            month_code,
            day,
        },
        hour,
        minute,
        second,
        millisecond,
        microsecond,
        nanosecond,
    })
}

fn finalize_plain_date_time_fields(
    fields: RawDateTimeFields,
    overflow: &str,
) -> EcmaResult<TemporalPlainDateTimeData> {
    let date = finalize_plain_date_fields(fields.date, overflow)?;
    let second = if fields.second == 60 && overflow != "reject" {
        59
    } else {
        fields.second
    };
    let time = TemporalPlainTimeData {
        hour: fields.hour,
        minute: fields.minute,
        second,
        millisecond: fields.millisecond,
        microsecond: fields.microsecond,
        nanosecond: fields.nanosecond,
    };
    validate_iso_time(&time)?;
    validate_iso_datetime_ns(ymd_time_to_ns_unchecked(&date, &time)?)?;
    Ok(TemporalPlainDateTimeData { date, time })
}

/// Converts a JS value to `TemporalPlainDateTimeData` with `overflow` handling.
fn to_plain_date_time_data_with_overflow(
    vm: &mut Vm,
    val: JsValue,
    overflow: &str,
) -> EcmaResult<TemporalPlainDateTimeData> {
    if let Some(h) = val.as_handle() {
        if let Some(dt) = vm.host_data::<TemporalPlainDateTimeData>(h) {
            return Ok(dt.clone());
        }
        if let Some(d) = vm.host_data::<TemporalPlainDateData>(h) {
            let date = d.clone();
            let time = TemporalPlainTimeData::default();
            validate_iso_datetime_ns(ymd_time_to_ns_unchecked(&date, &time)?)?;
            return Ok(TemporalPlainDateTimeData { date, time });
        }
        if let Some(z) = vm.host_data::<TemporalZonedDateTimeData>(h) {
            let off = tz_offset_ns_at(&z.time_zone, z.epoch_ns)?;
            let (date, time) = epoch_ns_to_date_time(z.epoch_ns, off, &z.calendar);
            return Ok(TemporalPlainDateTimeData { date, time });
        }
    }
    if let Some(s) = vm.heap.as_str(val) {
        let (core, _, _) = strip_annotations(s.trim())?;
        if has_utc_designator(core) {
            return Err(EcmaError::RangeError(format!(
                "UTC designator Z is invalid for PlainDateTime: {s}"
            )));
        }
        let (date, time, _, _) = parse_iso_datetime_full_opts(&s, true, true, false)?;
        validate_iso_datetime_ns(ymd_time_to_ns_unchecked(&date, &time)?)?;
        return Ok(TemporalPlainDateTimeData { date, time });
    }
    if !is_js_object(val) {
        return Err(EcmaError::TypeError("Invalid PlainDateTime value".into()));
    }
    let fields = read_plain_date_time_fields(vm, val)?;
    finalize_plain_date_time_fields(fields, overflow)
}

/// Converts a JS value to `TemporalPlainDateTimeData`.
fn to_plain_date_time_data(vm: &mut Vm, val: JsValue) -> EcmaResult<TemporalPlainDateTimeData> {
    to_plain_date_time_data_with_overflow(vm, val, "constrain")
}

/// Converts a JS value to `TemporalPlainYearMonthData` with `overflow` handling.
fn to_plain_year_month_data_with_overflow(
    vm: &mut Vm,
    val: JsValue,
    overflow: &str,
) -> EcmaResult<TemporalPlainYearMonthData> {
    if let Some(h) = val.as_handle()
        && let Some(ym) = vm.host_data::<TemporalPlainYearMonthData>(h)
    {
        return Ok(ym.clone());
    }
    if let Some(s) = vm.heap.as_str(val) {
        let (core, tz_ann, cal_ann) = strip_annotations(s.trim())?;
        if has_utc_designator(core) {
            return Err(EcmaError::RangeError(format!(
                "UTC designator Z is invalid for PlainYearMonth: {s}"
            )));
        }
        let calendar = normalize_calendar(cal_ann.as_deref())?;
        if let Some(ann) = &tz_ann {
            validate_tz_annotation_syntax(ann)?;
        }
        let mut has_day = false;
        let mut parsed_day = 1u8;
        let (year, month) = if let Some(idx) = core.find(['T', 't', ' ']) {
            has_day = true;
            let (date_str, to) = (&core[..idx], &core[idx + 1..]);
            let (y, m, d) = parse_iso_date_core_raw(date_str)?;
            parsed_day = d;
            let time_str =
                if let Some(stripped) = to.strip_suffix('Z').or_else(|| to.strip_suffix('z')) {
                    stripped
                } else if let Some(oidx) = to.rfind(['+', '-']) {
                    let _ = parse_tz_offset_ns(&to[oidx..])?;
                    &to[..oidx]
                } else {
                    to
                };
            let _ = parse_iso_time_core(time_str)?;
            (y, m)
        } else {
            let (sign, y_str, m_str) =
                if let Some(rest) = core.strip_prefix('+').or_else(|| core.strip_prefix('-')) {
                    let sign = if core.starts_with('-') { -1i32 } else { 1i32 };
                    if let Some((y_part, after_y)) = rest.split_once('-') {
                        let m_part = if let Some((m_p, _)) = after_y.split_once('-') {
                            has_day = true;
                            let (_, _, d) = parse_iso_date_core_raw(core)?;
                            parsed_day = d;
                            m_p
                        } else {
                            after_y
                        };
                        (sign, y_part, m_part)
                    } else if rest.len() == 8 && rest.bytes().all(|b| b.is_ascii_digit()) {
                        (sign, &rest[..6], &rest[6..8])
                    } else if rest.len() == 10 && rest.bytes().all(|b| b.is_ascii_digit()) {
                        let (_, m, d) = parse_iso_date_core_raw(core)?;
                        let y_mag = parse_digits(&rest[..6])?;
                        if sign < 0 && y_mag == 0 {
                            return Err(EcmaError::RangeError(
                                "Negative zero extended year is invalid".into(),
                            ));
                        }
                        let y = sign * (y_mag as i32);
                        if (y, m) < (-271821, 4) || (y, m) > (275760, 9) {
                            return Err(EcmaError::RangeError(
                                "PlainYearMonth out of representable range".into(),
                            ));
                        }
                        return Ok(TemporalPlainYearMonthData {
                            year: y,
                            month: m,
                            ref_day: if calendar != ISO_CALENDAR { d } else { 1 },
                            calendar,
                        });
                    } else {
                        return Err(EcmaError::RangeError(format!(
                            "Invalid PlainYearMonth string: {s}"
                        )));
                    }
                } else if let Some((y_part, after_y)) = core.split_once('-') {
                    let m_part = if let Some((m_p, _)) = after_y.split_once('-') {
                        has_day = true;
                        let (_, _, d) = parse_iso_date_core_raw(core)?;
                        parsed_day = d;
                        m_p
                    } else {
                        after_y
                    };
                    (1i32, y_part, m_part)
                } else if core.len() == 6 && core.bytes().all(|b| b.is_ascii_digit()) {
                    (1i32, &core[..4], &core[4..6])
                } else if core.len() == 8 && core.bytes().all(|b| b.is_ascii_digit()) {
                    let (y, m, d) = parse_iso_date_core_raw(core)?;
                    if (y, m) < (-271821, 4) || (y, m) > (275760, 9) {
                        return Err(EcmaError::RangeError(
                            "PlainYearMonth out of representable range".into(),
                        ));
                    }
                    return Ok(TemporalPlainYearMonthData {
                        year: y,
                        month: m,
                        ref_day: if calendar != ISO_CALENDAR { d } else { 1 },
                        calendar,
                    });
                } else {
                    return Err(EcmaError::RangeError(format!(
                        "Invalid PlainYearMonth string: {s}"
                    )));
                };
            let y_mag = parse_digits(y_str)?;
            if sign < 0 && y_mag == 0 {
                return Err(EcmaError::RangeError(
                    "Negative zero extended year is invalid".into(),
                ));
            }
            (sign * (y_mag as i32), parse_digits(m_str)? as u8)
        };
        if !has_day && calendar != ISO_CALENDAR {
            return Err(EcmaError::RangeError(format!(
                "Non-ISO calendar requires a day component in PlainYearMonth string: {s}"
            )));
        }
        if !(1..=12).contains(&month) {
            return Err(EcmaError::RangeError(format!("Invalid month: {month}")));
        }
        if (year, month) < (-271821, 4) || (year, month) > (275760, 9) {
            return Err(EcmaError::RangeError(
                "PlainYearMonth out of representable range".into(),
            ));
        }
        return Ok(TemporalPlainYearMonthData {
            year,
            month,
            ref_day: if has_day && calendar != ISO_CALENDAR {
                parsed_day
            } else {
                1
            },
            calendar,
        });
    }
    if !is_js_object(val) {
        return Err(EcmaError::TypeError("Invalid PlainYearMonth value".into()));
    }
    to_plain_year_month_object_with_overflow(vm, val, Some(overflow), None)
}

/// Converts a property-bag object to `TemporalPlainYearMonthData`, reading `opts` after fields.
fn to_plain_year_month_data_with_opts(
    vm: &mut Vm,
    val: JsValue,
    opts: JsValue,
) -> EcmaResult<TemporalPlainYearMonthData> {
    to_plain_year_month_object_with_overflow(vm, val, None, Some(opts))
}

fn to_plain_year_month_object_with_overflow(
    vm: &mut Vm,
    val: JsValue,
    overflow_arg: Option<&str>,
    opts_arg: Option<JsValue>,
) -> EcmaResult<TemporalPlainYearMonthData> {
    let calendar = resolve_calendar_property(vm, val)?;
    let mv = vm.get_property(val, "month")?;
    let raw_month = if mv.is_undefined() {
        None
    } else {
        Some(req_i32(vm, mv)?)
    };
    let month_code = opt_prop_month_code(vm, val)?;
    let cal_year = resolve_year_from_bag(vm, val, &calendar)?;
    let overflow = match (overflow_arg, opts_arg) {
        (Some(o), _) => o,
        (None, Some(opts)) => parse_overflow(vm, opts)?,
        (None, None) => "constrain",
    };
    let max_m = cal_months_in_year(&calendar, cal_year);
    let month_opt = match raw_month {
        None => None,
        Some(m) => {
            if m < 1 {
                return Err(EcmaError::RangeError(format!("Invalid month: {m}")));
            }
            if m > i32::from(max_m) {
                if overflow == "reject" {
                    return Err(EcmaError::RangeError(format!("Invalid month: {m}")));
                }
                Some(max_m)
            } else {
                Some(m as u8)
            }
        }
    };
    let cal_month = match (month_opt, month_code) {
        (None, None) => {
            return Err(EcmaError::TypeError(
                "Missing month or monthCode property".into(),
            ));
        }
        (Some(m), None) => m,
        (None, Some(mc)) => parse_month_code_for_calendar(mc, &calendar, Some(cal_year), overflow)?,
        (Some(m), Some(mc)) => {
            let mc_m = parse_month_code_for_calendar(&mc, &calendar, Some(cal_year), overflow)?;
            if m != mc_m {
                return Err(EcmaError::RangeError(format!(
                    "month ({m}) and monthCode ({mc}) do not match"
                )));
            }
            m
        }
    };
    let (year, month, ref_day) = if is_arithmetic_calendar(&calendar) {
        cal_to_iso_ymd(&calendar, cal_year, cal_month, 1)
    } else {
        (cal_year, cal_month, 1)
    };
    validate_iso_year_month(year, month, ref_day)?;
    Ok(TemporalPlainYearMonthData {
        year,
        month,
        ref_day,
        calendar,
    })
}

/// Converts a JS value to `TemporalPlainYearMonthData`.
fn to_plain_year_month_data(vm: &mut Vm, val: JsValue) -> EcmaResult<TemporalPlainYearMonthData> {
    to_plain_year_month_data_with_overflow(vm, val, "constrain")
}

fn lunisolar_month_day_to_ref_data(
    calendar: &str,
    tz: f64,
    target_mc: &str,
    day: u8,
    overflow: &str,
) -> EcmaResult<TemporalPlainMonthDayData> {
    let find_ref = |mc: &str| -> Option<TemporalPlainMonthDayData> {
        for y in (1873..=1972).rev() {
            let (_, n_months, _, lens) = lunisolar_year_info(y, tz);
            for m in 1..=n_months {
                if lunisolar_month_code(y, m, tz) == mc && day <= lens[usize::from(m - 1)] {
                    let ep = lunisolar_to_epoch_days(y, m, day, tz);
                    let (iso_y, iso_m, iso_d) = ymd_from_epoch_days(ep);
                    if iso_y <= 1972 {
                        return Some(TemporalPlainMonthDayData {
                            month: iso_m,
                            day: iso_d,
                            ref_year: iso_y,
                            calendar: calendar.to_owned(),
                        });
                    }
                }
            }
        }
        // Rare leap months (M09L, M10L, M11L) did not occur in 1873..=1972;
        // search forward for the earliest occurrence after 1972.
        for y in 1973..=2035 {
            let (_, n_months, _, lens) = lunisolar_year_info(y, tz);
            for m in 1..=n_months {
                if lunisolar_month_code(y, m, tz) == mc && day <= lens[usize::from(m - 1)] {
                    let ep = lunisolar_to_epoch_days(y, m, day, tz);
                    let (iso_y, iso_m, iso_d) = ymd_from_epoch_days(ep);
                    if iso_y >= 1973 {
                        return Some(TemporalPlainMonthDayData {
                            month: iso_m,
                            day: iso_d,
                            ref_year: iso_y,
                            calendar: calendar.to_owned(),
                        });
                    }
                }
            }
        }
        None
    };
    // Per TC39 Temporal NonISOMonthDayToISOReferenceDate (Table 6):
    // M01L/M12L never occur in the reference table; M02L/M08L/M09L/M10L/M11L
    // never have day 30 in the reference table.
    let missing_ref = matches!(target_mc, "M01L" | "M12L")
        || (day == 30 && matches!(target_mc, "M02L" | "M08L" | "M09L" | "M10L" | "M11L"));
    if missing_ref {
        if overflow == "reject" {
            return Err(EcmaError::RangeError(format!(
                "Invalid monthCode/day for {calendar}: {target_mc}-{day:02}"
            )));
        }
        if let Some(non_leap_mc) = target_mc.strip_suffix('L')
            && let Some(found) = find_ref(non_leap_mc)
        {
            return Ok(found);
        }
    }
    if let Some(found) = find_ref(target_mc) {
        return Ok(found);
    }
    if overflow == "constrain"
        && let Some(non_leap_mc) = target_mc.strip_suffix('L')
        && let Some(found) = find_ref(non_leap_mc)
    {
        return Ok(found);
    }
    Err(EcmaError::RangeError(format!(
        "Invalid monthCode/day for {calendar}: {target_mc}-{day:02}"
    )))
}

/// Converts a JS value to `TemporalPlainMonthDayData` with `overflow` handling.
fn to_plain_month_day_data_with_overflow(
    vm: &mut Vm,
    val: JsValue,
    overflow: &str,
) -> EcmaResult<TemporalPlainMonthDayData> {
    if let Some(h) = val.as_handle()
        && let Some(md) = vm.host_data::<TemporalPlainMonthDayData>(h)
    {
        return Ok(md.clone());
    }
    if let Some(s) = vm.heap.as_str(val) {
        let raw = s.trim();
        let (core, tz_ann, cal_ann) = strip_annotations(raw)?;
        if let Some(tz) = tz_ann {
            canonicalize_bare_tz_id(&tz)?;
        }
        if has_utc_designator(core) {
            return Err(EcmaError::RangeError(format!(
                "UTC designator Z is invalid for PlainMonthDay: {s}"
            )));
        }
        let calendar = normalize_calendar(cal_ann.as_deref())?;
        let is_extended_or_dt = core.contains(['T', 't', ' '])
            || (core.starts_with(['+', '-']) && !core.starts_with("--"));
        let trimmed = core.strip_prefix("--").unwrap_or(core);
        let parts: Vec<&str> = trimmed.split('-').collect();
        let (month, day, parsed_year) = if is_extended_or_dt || parts.len() >= 3 {
            let check_bounds = calendar != ISO_CALENDAR;
            let (date, _, _, _) = parse_iso_datetime_full_opts(raw, check_bounds, true, false)?;
            (date.month, date.day, Some(date.year))
        } else if parts.len() == 2 {
            if calendar != ISO_CALENDAR {
                return Err(EcmaError::RangeError(format!(
                    "Non-ISO calendar requires a year component in PlainMonthDay string: {s}"
                )));
            }
            (
                parse_digits(parts[0])? as u8,
                parse_digits(parts[1])? as u8,
                None,
            )
        } else if trimmed.len() == 4 && trimmed.bytes().all(|b| b.is_ascii_digit()) {
            if calendar != ISO_CALENDAR {
                return Err(EcmaError::RangeError(format!(
                    "Non-ISO calendar requires a year component in PlainMonthDay string: {s}"
                )));
            }
            (
                parse_digits(&trimmed[..2])? as u8,
                parse_digits(&trimmed[2..4])? as u8,
                None,
            )
        } else {
            return Err(EcmaError::RangeError(format!(
                "Invalid PlainMonthDay string: {s}"
            )));
        };
        let ref_year = if calendar != ISO_CALENDAR {
            parsed_year.unwrap_or(1972)
        } else {
            1972
        };
        validate_iso_date(ref_year, month, day)?;
        return Ok(TemporalPlainMonthDayData {
            month,
            day,
            ref_year,
            calendar,
        });
    }
    if !is_js_object(val) {
        return Err(EcmaError::TypeError("Invalid PlainMonthDay value".into()));
    }
    let calendar = resolve_calendar_property(vm, val)?;
    let mv = vm.get_property(val, "month")?;
    let mv_present = !mv.is_undefined();
    let cal_year = if calendar != ISO_CALENDAR && mv_present {
        Some(resolve_year_from_bag(vm, val, &calendar)?)
    } else if calendar != ISO_CALENDAR {
        match resolve_year_from_bag(vm, val, &calendar) {
            Ok(y) => {
                if !(-271821..=275760).contains(&y) && !is_arithmetic_calendar(&calendar) {
                    return Err(EcmaError::RangeError("ISO date out of range".into()));
                }
                Some(y)
            }
            Err(EcmaError::TypeError(msg))
                if msg == "Missing year or era/eraYear property"
                    || msg == "Missing year property" =>
            {
                None
            }
            Err(e) => return Err(e),
        }
    } else {
        None
    };
    if let Some(tz) = lunisolar_tz_hours(&calendar) {
        let month_opt = if mv.is_undefined() {
            None
        } else {
            let m = req_i32(vm, mv)?;
            if m < 1 {
                return Err(EcmaError::RangeError(format!("Invalid month: {m}")));
            }
            let max_m = cal_months_in_year(&calendar, cal_year.unwrap_or(1972));
            if m > i32::from(max_m) {
                if overflow == "reject" {
                    return Err(EcmaError::RangeError(format!("Invalid month: {m}")));
                }
                Some(max_m)
            } else {
                Some(m as u8)
            }
        };
        let mc_opt = opt_prop_month_code(vm, val)?;
        let dv = vm.get_property(val, "day")?;
        if dv.is_undefined() {
            return Err(EcmaError::TypeError("Missing day property".into()));
        }
        let target_mc = match (month_opt, mc_opt) {
            (None, None) => {
                return Err(EcmaError::TypeError(
                    "Missing month or monthCode property".into(),
                ));
            }
            (Some(m), None) => lunisolar_month_code(cal_year.unwrap_or(1972), m, tz),
            (None, Some(mc)) => {
                let m_num = match mc.as_bytes() {
                    [b'M', d1, d2] | [b'M', d1, d2, b'L']
                        if d1.is_ascii_digit() && d2.is_ascii_digit() =>
                    {
                        (d1 - b'0') * 10 + (d2 - b'0')
                    }
                    _ => return Err(EcmaError::RangeError(format!("Invalid monthCode: {mc}"))),
                };
                if !(1..=12).contains(&m_num) {
                    return Err(EcmaError::RangeError(format!("Invalid monthCode: {mc}")));
                }
                mc
            }
            (Some(m), Some(mc)) => {
                let cy = cal_year.unwrap_or(1972);
                let mc_m = parse_month_code_for_calendar(&mc, &calendar, Some(cy), overflow)?;
                if m != mc_m {
                    return Err(EcmaError::RangeError(format!(
                        "month ({m}) and monthCode ({mc}) do not match"
                    )));
                }
                mc
            }
        };
        let raw_day = req_i32(vm, dv)?;
        if raw_day < 1 {
            return Err(EcmaError::RangeError(format!("Invalid day: {raw_day}")));
        }
        let day = if raw_day > 30 {
            if overflow == "reject" {
                return Err(EcmaError::RangeError(format!("Invalid day: {raw_day}")));
            }
            30u8
        } else {
            raw_day as u8
        };
        return lunisolar_month_day_to_ref_data(&calendar, tz, &target_mc, day, overflow);
    }
    if calendar == "hebrew" {
        let month_opt = if mv.is_undefined() {
            None
        } else {
            let m = req_i32(vm, mv)?;
            if m < 1 {
                return Err(EcmaError::RangeError(format!("Invalid month: {m}")));
            }
            let max_m = cal_months_in_year(&calendar, cal_year.unwrap_or(5732));
            if m > i32::from(max_m) {
                if overflow == "reject" {
                    return Err(EcmaError::RangeError(format!("Invalid month: {m}")));
                }
                Some(max_m)
            } else {
                Some(m as u8)
            }
        };
        let mc_opt = opt_prop_month_code(vm, val)?;
        let dv = vm.get_property(val, "day")?;
        if dv.is_undefined() {
            return Err(EcmaError::TypeError("Missing day property".into()));
        }
        let target_mc = match (month_opt, mc_opt) {
            (None, None) => {
                return Err(EcmaError::TypeError(
                    "Missing month or monthCode property".into(),
                ));
            }
            (Some(m), None) => cal_month_code(&calendar, cal_year.unwrap_or(5732), m),
            (None, Some(mc)) => {
                if mc == "M05L" {
                    mc
                } else {
                    let bytes = mc.as_bytes();
                    if bytes.len() != 3
                        || bytes[0] != b'M'
                        || !bytes[1].is_ascii_digit()
                        || !bytes[2].is_ascii_digit()
                    {
                        return Err(EcmaError::RangeError(format!("Invalid monthCode: {mc}")));
                    }
                    let m_num = (bytes[1] - b'0') * 10 + (bytes[2] - b'0');
                    if !(1..=12).contains(&m_num) {
                        return Err(EcmaError::RangeError(format!("Invalid monthCode: {mc}")));
                    }
                    mc
                }
            }
            (Some(m), Some(mc)) => {
                let cy = cal_year.unwrap_or(5732);
                let mc_m = parse_month_code_for_calendar(&mc, &calendar, Some(cy), overflow)?;
                if m != mc_m {
                    return Err(EcmaError::RangeError(format!(
                        "month ({m}) and monthCode ({mc}) do not match"
                    )));
                }
                mc
            }
        };
        let raw_day = req_i32(vm, dv)?;
        if raw_day < 1 {
            return Err(EcmaError::RangeError(format!("Invalid day: {raw_day}")));
        }
        let max_d = if let Some(cy) = cal_year {
            let n_months = hebrew_months_in_year(cy);
            let mut found = None;
            for hm in 1..=n_months {
                if cal_month_code("hebrew", cy, hm) == target_mc {
                    found = Some(hebrew_month_len(cy, hm));
                    break;
                }
            }
            found.ok_or_else(|| {
                EcmaError::RangeError(format!(
                    "Invalid monthCode {target_mc} for hebrew year {cy}"
                ))
            })?
        } else {
            match target_mc.as_str() {
                "M01" | "M02" | "M03" | "M05" | "M05L" | "M07" | "M09" | "M11" => 30u8,
                _ => 29u8,
            }
        };
        let day = if raw_day > i32::from(max_d) {
            if overflow == "reject" {
                return Err(EcmaError::RangeError(format!("Invalid day: {raw_day}")));
            }
            max_d
        } else {
            raw_day as u8
        };
        for hy in (5720..=5735).rev() {
            let n_months = hebrew_months_in_year(hy);
            for hm in 1..=n_months {
                if cal_month_code("hebrew", hy, hm) == target_mc && day <= hebrew_month_len(hy, hm)
                {
                    let ep = hebrew_to_epoch_days(hy, hm, day);
                    let (iso_y, iso_m, iso_d) = ymd_from_epoch_days(ep);
                    if iso_y <= 1972 {
                        return Ok(TemporalPlainMonthDayData {
                            month: iso_m,
                            day: iso_d,
                            ref_year: iso_y,
                            calendar,
                        });
                    }
                }
            }
        }
        return Err(EcmaError::RangeError(format!(
            "Invalid monthCode/day for hebrew: {target_mc}-{day:02}"
        )));
    }
    let month_res =
        resolve_month_from_bag_for_calendar(vm, val, &calendar, cal_year, overflow, None);
    if let Err(e @ EcmaError::TypeError(_)) = month_res {
        return Err(e);
    }
    let dv = vm.get_property(val, "day")?;
    if dv.is_undefined() {
        return Err(EcmaError::TypeError("Missing day property".into()));
    }
    let iso_year = if calendar == ISO_CALENDAR {
        let yv = vm.get_property(val, "year")?;
        if yv.is_undefined() {
            None
        } else {
            Some(to_integer_with_truncation_i32(vm, yv)?)
        }
    } else {
        cal_year
    };
    let month = month_res?;
    let raw_day = req_i32(vm, dv)?;
    if raw_day < 1 {
        return Err(EcmaError::RangeError(format!("Invalid day: {raw_day}")));
    }
    let max_d = if eth_epoch_day(&calendar).is_some() {
        if month == 13 { 6 } else { 30 }
    } else if calendar == "islamic-umalqura" {
        30
    } else if isl_epoch_day(&calendar).is_some() {
        if month == 12 || month % 2 == 1 {
            30
        } else {
            29
        }
    } else if calendar == "persian" || calendar == "indian" {
        if month <= 6 { 31 } else { 30 }
    } else if is_arithmetic_calendar(&calendar) {
        cal_days_in_month(&calendar, cal_year.unwrap_or(1972), month)
    } else {
        days_in_month(iso_year.unwrap_or(1972), month)
    };
    let day = if raw_day > i32::from(max_d) {
        if overflow == "reject" {
            return Err(EcmaError::RangeError(format!("Invalid day: {raw_day}")));
        }
        max_d
    } else {
        raw_day as u8
    };
    let ref_year = if (eth_epoch_day(&calendar).is_some() && month == 13 && day == 6)
        || (matches!(calendar.as_str(), "islamic-civil" | "islamic-tbla")
            && month == 12
            && day == 30)
    {
        1971
    } else if calendar == "islamic-umalqura" && day == 30 {
        let mut found = 1972;
        for iy in (1380..=1400).rev() {
            if isl_umalqura_month_len(iy, month) >= 30 {
                let ep = isl_umalqura_to_epoch_days(iy, month, day);
                let (iso_y, _, _) = ymd_from_epoch_days(ep);
                if iso_y <= 1972 {
                    found = iso_y;
                    break;
                }
            }
        }
        found
    } else {
        1972
    };
    if !is_arithmetic_calendar(&calendar) {
        validate_iso_date(ref_year, month, day)?;
    }
    Ok(TemporalPlainMonthDayData {
        month,
        day,
        ref_year,
        calendar,
    })
}

/// Converts a JS value to `TemporalPlainMonthDayData`.
fn to_plain_month_day_data(vm: &mut Vm, val: JsValue) -> EcmaResult<TemporalPlainMonthDayData> {
    to_plain_month_day_data_with_overflow(vm, val, "constrain")
}

/// Converts a JS value to `TemporalZonedDateTimeData`, reading `options` after item fields.
fn to_zoned_date_time_data_with_opts(
    vm: &mut Vm,
    val: JsValue,
    opts: Option<JsValue>,
) -> EcmaResult<TemporalZonedDateTimeData> {
    if let Some(h) = val.as_handle()
        && let Some(z) = vm.host_data::<TemporalZonedDateTimeData>(h).cloned()
    {
        if let Some(o) = opts {
            let _ = parse_disambiguation(vm, o)?;
            let _ = parse_offset_option(vm, o)?;
            let _ = parse_overflow(vm, o)?;
        }
        return Ok(z);
    }
    if let Some(s) = vm.heap.as_str(val).as_deref().map(str::to_owned) {
        let (core, _, _) = strip_annotations(s.trim())?;
        let has_z = core.ends_with(['Z', 'z']);
        let (date, time, offset_ns, tz_ann) = parse_iso_datetime_full(&s)?;
        let raw_tz = tz_ann.ok_or_else(|| {
            EcmaError::RangeError("ZonedDateTime string must include [TimeZone]".into())
        })?;
        let (time_zone, tz_off) = canonicalize_bare_tz_id(&raw_tz)?;
        let (disambiguation, offset_opt, _overflow) = if let Some(o) = opts {
            let d = parse_disambiguation(vm, o)?;
            let off = parse_offset_option(vm, o)?;
            let ov = parse_overflow(vm, o)?;
            (d, off, ov)
        } else {
            ("compatible", "reject", "constrain")
        };
        if matches!(offset_opt, "prefer" | "reject") {
            let ep = epoch_days_from_ymd(date.year, date.month, date.day);
            if !(-100_000_000..=100_000_000).contains(&ep) {
                return Err(EcmaError::RangeError(
                    "ZonedDateTime wall-clock time is outside the representable range".into(),
                ));
            }
        }
        if offset_opt == "reject" {
            validate_offset_matches_tz_annotation(&s)?;
        }
        let epoch_ns = if has_z {
            ymd_time_to_epoch_ns(&date, &time, 0)?
        } else {
            let raw_off_s = extract_raw_offset_str(&s);
            let match_minutes = raw_off_s.is_some_and(|r| !offset_str_has_seconds(r));
            let off_str = offset_ns.map(format_offset_ns);
            let parsed_off = offset_ns.zip(off_str.as_deref());
            zdt_local_with_offset_opt_inner(
                &time_zone,
                tz_off,
                &date,
                &time,
                parsed_off,
                offset_opt,
                disambiguation,
                match_minutes,
            )?
        };
        return Ok(TemporalZonedDateTimeData {
            epoch_ns,
            time_zone,
            calendar: date.calendar,
        });
    }
    if !is_js_object(val) {
        return Err(EcmaError::TypeError("Invalid ZonedDateTime value".into()));
    }
    let calendar = resolve_calendar_property(vm, val)?;
    let dv = vm.get_property(val, "day")?;
    let day = if dv.is_undefined() {
        None
    } else {
        Some(req_i32(vm, dv)?)
    };
    let hour = opt_prop_f64(vm, val, "hour")?.unwrap_or(0.0).trunc() as u8;
    let microsecond = opt_prop_f64(vm, val, "microsecond")?.unwrap_or(0.0).trunc() as u16;
    let millisecond = opt_prop_f64(vm, val, "millisecond")?.unwrap_or(0.0).trunc() as u16;
    let minute = opt_prop_f64(vm, val, "minute")?.unwrap_or(0.0).trunc() as u8;
    let mv = vm.get_property(val, "month")?;
    let month = if mv.is_undefined() {
        None
    } else {
        Some(req_i32(vm, mv)?)
    };
    let month_code = opt_prop_month_code(vm, val)?;
    let nanosecond = opt_prop_f64(vm, val, "nanosecond")?.unwrap_or(0.0).trunc() as u16;
    let pre_offset = if let Some(off_s) = opt_prop_strict_offset_str(vm, val)? {
        Some((parse_numeric_utc_offset_ns(&off_s, true)?, off_s))
    } else {
        None
    };
    let mut second = opt_prop_f64(vm, val, "second")?.unwrap_or(0.0).trunc() as u8;
    let raw_tz = opt_prop_tz_str(vm, val, "timeZone")?
        .ok_or_else(|| EcmaError::TypeError("Missing timeZone property".into()))?;
    let year = resolve_year_from_bag(vm, val, &calendar)?;
    let (disambiguation, offset_opt, overflow) = if let Some(o) = opts {
        let d = parse_disambiguation(vm, o)?;
        let off = parse_offset_option(vm, o)?;
        let ov = parse_overflow(vm, o)?;
        (d, off, ov)
    } else {
        ("compatible", "reject", "constrain")
    };
    if second == 60 && overflow != "reject" {
        second = 59;
    }
    let date = finalize_plain_date_fields(
        RawDateFields {
            calendar,
            year,
            month,
            month_code,
            day,
        },
        overflow,
    )?;
    let time = TemporalPlainTimeData {
        hour,
        minute,
        second,
        millisecond,
        microsecond,
        nanosecond,
    };
    let (time_zone, tz_off) = canonicalize_tz_id(&raw_tz)?;
    let parsed_off = pre_offset.as_ref().map(|(o, s)| (*o, s.as_str()));
    let epoch_ns = zdt_local_with_offset_opt(
        &time_zone,
        tz_off,
        &date,
        &time,
        parsed_off,
        offset_opt,
        disambiguation,
    )?;
    Ok(TemporalZonedDateTimeData {
        epoch_ns,
        time_zone,
        calendar: date.calendar,
    })
}

/// Converts a JS value to `TemporalZonedDateTimeData`.
fn to_zoned_date_time_data(vm: &mut Vm, val: JsValue) -> EcmaResult<TemporalZonedDateTimeData> {
    to_zoned_date_time_data_with_opts(vm, val, None)
}

fn register_temporal_ctor(
    vm: &mut Vm,
    temporal: Handle,
    name: &str,
    ctor_len: i32,
    proto: Handle,
    ctor_fn: BuiltinFn,
) -> EcmaResult<u32> {
    let id = vm.alloc_native_id(NativeCallable::BuiltinCtor {
        ctor: ctor_fn,
        prototype: proto,
    });
    vm.cur_realm
        .named_protos
        .insert(format!("Temporal.{name}"), proto);
    let ctor_h = vm.heap.alloc(HeapObject::NativeFn(id))?;
    let ctor_val = JsValue::from_handle(ctor_h);
    set_meta(vm, ctor_val, name, ctor_len)?;
    vm.set_native_prop(id.0, "prototype", JsValue::from_handle(proto))?;
    if let Some(bag) = vm.native_props.get(&id.0).copied() {
        let _ = vm.heap.define_property(
            bag,
            "prototype",
            JsValue::from_handle(proto),
            PropertyDescriptor::data(PropertyAttributes::new(false, false, false)),
            &mut vm.shapes,
        )?;
    }
    let non_enum = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    let _ = vm
        .heap
        .define_property(proto, "constructor", ctor_val, non_enum, &mut vm.shapes)?;
    set_to_string_tag(vm, proto, &format!("Temporal.{name}"))?;
    let _ = vm
        .heap
        .define_property(temporal, name, ctor_val, non_enum, &mut vm.shapes)?;
    Ok(id.0)
}

fn define_static(vm: &mut Vm, ctor_id: u32, name: &str, len: i32, f: BuiltinFn) -> EcmaResult<()> {
    let fn_val = vm.alloc_builtin(f)?;
    set_meta(vm, fn_val, name, len)?;
    vm.set_native_prop(ctor_id, name, fn_val)
}

// ---------------------------------------------------------------------------
// Public installer
// ---------------------------------------------------------------------------

/// Installs the global `Temporal` namespace object and all Phase 1 constructors.
pub(crate) fn install(vm: &mut Vm) -> EcmaResult<()> {
    let object_proto = vm
        .cur_realm
        .object_proto
        .ok_or_else(|| EcmaError::TypeError("Object.prototype not initialized".into()))?;
    let temporal = vm.heap.alloc_object(Some(object_proto))?;
    set_to_string_tag(vm, temporal, "Temporal")?;
    vm.cur_realm
        .globals
        .insert("Temporal".into(), JsValue::from_handle(temporal));

    install_now(vm, temporal, object_proto)?;
    install_instant(vm, temporal, object_proto)?;
    install_duration(vm, temporal, object_proto)?;
    install_plain_date(vm, temporal, object_proto)?;
    install_plain_time(vm, temporal, object_proto)?;
    install_plain_date_time(vm, temporal, object_proto)?;
    install_plain_year_month(vm, temporal, object_proto)?;
    install_plain_month_day(vm, temporal, object_proto)?;
    install_zoned_date_time(vm, temporal, object_proto)?;

    Ok(())
}

// ---------------------------------------------------------------------------
// Temporal.Now
// ---------------------------------------------------------------------------

fn install_now(vm: &mut Vm, temporal: Handle, object_proto: Handle) -> EcmaResult<()> {
    let now = vm.heap.alloc_object(Some(object_proto))?;
    set_to_string_tag(vm, now, "Temporal.Now")?;
    define_method(vm, now, "instant", 0, |vm, _, _| {
        alloc_with_data(
            vm,
            "Instant",
            TemporalInstantData {
                epoch_ns: system_now_ns(),
            },
        )
    })?;
    define_method(vm, now, "timeZoneId", 0, |vm, _, _| {
        vm.heap.alloc_string(UTC_TZ)
    })?;
    define_method(vm, now, "plainDateISO", 0, |vm, _, args| {
        let tz = if args.is_empty() || arg(args, 0).is_undefined() {
            UTC_TZ.to_string()
        } else {
            to_tz_id_arg(vm, arg(args, 0))?
        };
        let off = parse_tz_id_offset_ns(&tz)?;
        let (date, _) = epoch_ns_to_date_time(system_now_ns(), off, ISO_CALENDAR);
        alloc_with_data(vm, "PlainDate", date)
    })?;
    define_method(vm, now, "plainTimeISO", 0, |vm, _, args| {
        let tz = if args.is_empty() || arg(args, 0).is_undefined() {
            UTC_TZ.to_string()
        } else {
            to_tz_id_arg(vm, arg(args, 0))?
        };
        let off = parse_tz_id_offset_ns(&tz)?;
        let (_, time) = epoch_ns_to_date_time(system_now_ns(), off, ISO_CALENDAR);
        alloc_with_data(vm, "PlainTime", time)
    })?;
    define_method(vm, now, "plainDateTimeISO", 0, |vm, _, args| {
        let tz = if args.is_empty() || arg(args, 0).is_undefined() {
            UTC_TZ.to_string()
        } else {
            to_tz_id_arg(vm, arg(args, 0))?
        };
        let off = parse_tz_id_offset_ns(&tz)?;
        let (date, time) = epoch_ns_to_date_time(system_now_ns(), off, ISO_CALENDAR);
        alloc_with_data(
            vm,
            "PlainDateTime",
            TemporalPlainDateTimeData { date, time },
        )
    })?;
    define_method(vm, now, "zonedDateTimeISO", 0, |vm, _, args| {
        let tz = if args.is_empty() || arg(args, 0).is_undefined() {
            UTC_TZ.to_string()
        } else {
            let raw_tz = to_tz_id_arg(vm, arg(args, 0))?;
            canonicalize_tz_id(&raw_tz)?.0
        };
        alloc_with_data(
            vm,
            "ZonedDateTime",
            TemporalZonedDateTimeData {
                epoch_ns: system_now_ns(),
                time_zone: tz,
                calendar: ISO_CALENDAR.to_string(),
            },
        )
    })?;
    let desc = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    let _ = vm.heap.define_property(
        temporal,
        "Now",
        JsValue::from_handle(now),
        desc,
        &mut vm.shapes,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Temporal.Instant
// ---------------------------------------------------------------------------

fn instant_ctor(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = arg(args, 0);
    let epoch_ns = match vm.heap.as_bigint(val) {
        Some(n) => n,
        None if vm.heap.as_js_bigint(val).is_some() => {
            return Err(EcmaError::RangeError(
                "Instant epochNanoseconds out of range".into(),
            ));
        }
        None => {
            return Err(EcmaError::TypeError(
                "Temporal.Instant expects a BigInt".into(),
            ));
        }
    };
    if epoch_ns.abs() > MAX_INSTANT_NS {
        return Err(EcmaError::RangeError(
            "Instant epochNanoseconds out of range".into(),
        ));
    }
    let h = ctor_target::<TemporalInstantData>(vm, this, "Instant")?;
    vm.set_host_data(h, Box::new(TemporalInstantData { epoch_ns }))?;
    Ok(JsValue::from_handle(h))
}

fn format_instant_iso(epoch_ns: i128, offset_ns: i128) -> String {
    let (date, time) = epoch_ns_to_date_time(epoch_ns, offset_ns, ISO_CALENDAR);
    let suffix = if offset_ns == 0 {
        "Z".to_string()
    } else {
        format_offset_ns(offset_ns)
    };
    format!(
        "{}T{}{suffix}",
        format_iso_date(&date),
        format_iso_time(&time)
    )
}

fn install_instant(vm: &mut Vm, temporal: Handle, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    let cid = register_temporal_ctor(vm, temporal, "Instant", 1, proto, instant_ctor)?;

    define_static(vm, cid, "from", 1, |vm, _, args| {
        let d = to_instant_data(vm, arg(args, 0))?;
        alloc_with_data(vm, "Instant", d)
    })?;
    define_static(vm, cid, "fromEpochMilliseconds", 1, |vm, _, args| {
        let ms = vm.to_number_checked(arg(args, 0))?;
        if !ms.is_finite() || ms.fract() != 0.0 {
            return Err(EcmaError::RangeError("Expected finite integer ms".into()));
        }
        let epoch_ns = (ms as i128)
            .checked_mul(NS_PER_MS)
            .ok_or_else(|| EcmaError::RangeError("Instant out of range".into()))?;
        if epoch_ns.abs() > MAX_INSTANT_NS {
            return Err(EcmaError::RangeError("Instant out of range".into()));
        }
        alloc_with_data(vm, "Instant", TemporalInstantData { epoch_ns })
    })?;
    define_static(vm, cid, "fromEpochNanoseconds", 1, |vm, _, args| {
        let val = arg(args, 0);
        let epoch_ns = match vm.heap.as_bigint(val) {
            Some(n) => n,
            None if vm.heap.as_js_bigint(val).is_some() => {
                return Err(EcmaError::RangeError("Instant out of range".into()));
            }
            None => return Err(EcmaError::TypeError("Expected BigInt".into())),
        };
        if epoch_ns.abs() > MAX_INSTANT_NS {
            return Err(EcmaError::RangeError("Instant out of range".into()));
        }
        alloc_with_data(vm, "Instant", TemporalInstantData { epoch_ns })
    })?;
    define_static(vm, cid, "compare", 2, |vm, _, args| {
        let a = to_instant_data(vm, arg(args, 0))?;
        let b = to_instant_data(vm, arg(args, 1))?;
        Ok(JsValue::from_int(a.epoch_ns.cmp(&b.epoch_ns) as i32))
    })?;

    define_getter(vm, proto, "epochMilliseconds", |vm, this, _| {
        let d = get_host::<TemporalInstantData>(vm, this, "Temporal.Instant")?;
        Ok(Vm::number_to_value(d.epoch_ns.div_euclid(NS_PER_MS) as f64))
    })?;
    define_getter(vm, proto, "epochNanoseconds", |vm, this, _| {
        let ns = get_host::<TemporalInstantData>(vm, this, "Temporal.Instant")?.epoch_ns;
        vm.heap.alloc_bigint(ns)
    })?;

    define_method(vm, proto, "add", 1, |vm, this, args| {
        let ns = get_host::<TemporalInstantData>(vm, this, "Temporal.Instant")?.epoch_ns;
        let dur = to_duration_data(vm, arg(args, 0))?;
        if dur.years != 0.0 || dur.months != 0.0 || dur.weeks != 0.0 || dur.days != 0.0 {
            return Err(EcmaError::RangeError(
                "Instant.add does not accept years, months, weeks, or days".into(),
            ));
        }
        let next = ns
            .checked_add(duration_time_ns(&dur, false))
            .ok_or_else(|| EcmaError::RangeError("Instant out of range".into()))?;
        if next.abs() > MAX_INSTANT_NS {
            return Err(EcmaError::RangeError("Instant out of range".into()));
        }
        alloc_with_data(vm, "Instant", TemporalInstantData { epoch_ns: next })
    })?;
    define_method(vm, proto, "subtract", 1, |vm, this, args| {
        let ns = get_host::<TemporalInstantData>(vm, this, "Temporal.Instant")?.epoch_ns;
        let dur = to_duration_data(vm, arg(args, 0))?;
        if dur.years != 0.0 || dur.months != 0.0 || dur.weeks != 0.0 || dur.days != 0.0 {
            return Err(EcmaError::RangeError(
                "Instant.subtract does not accept years, months, weeks, or days".into(),
            ));
        }
        let next = ns
            .checked_sub(duration_time_ns(&dur, false))
            .ok_or_else(|| EcmaError::RangeError("Instant out of range".into()))?;
        if next.abs() > MAX_INSTANT_NS {
            return Err(EcmaError::RangeError("Instant out of range".into()));
        }
        alloc_with_data(vm, "Instant", TemporalInstantData { epoch_ns: next })
    })?;
    define_method(vm, proto, "until", 1, |vm, this, args| {
        let a = get_host::<TemporalInstantData>(vm, this, "Temporal.Instant")?.epoch_ns;
        let b = to_instant_data(vm, arg(args, 0))?.epoch_ns;
        let opts = parse_diff_options(vm, arg(args, 1), "second", "nanosecond", 0, 5)?;
        let smallest_ns = unit_to_ns(opts.smallest_unit)
            .ok_or_else(|| EcmaError::RangeError("Invalid smallestUnit".into()))?;
        let largest_ns = unit_to_ns(opts.largest_unit)
            .ok_or_else(|| EcmaError::RangeError("Invalid largestUnit".into()))?;
        let inc = smallest_ns
            .checked_mul(opts.rounding_increment)
            .ok_or_else(|| EcmaError::RangeError("roundingIncrement overflow".into()))?;
        let diff = round_i128_mode(b - a, inc, opts.rounding_mode);
        alloc_with_data(vm, "Duration", balance_duration_from_ns(diff, largest_ns))
    })?;
    define_method(vm, proto, "since", 1, |vm, this, args| {
        let a = get_host::<TemporalInstantData>(vm, this, "Temporal.Instant")?.epoch_ns;
        let b = to_instant_data(vm, arg(args, 0))?.epoch_ns;
        let opts = parse_diff_options(vm, arg(args, 1), "second", "nanosecond", 0, 5)?;
        let smallest_ns = unit_to_ns(opts.smallest_unit)
            .ok_or_else(|| EcmaError::RangeError("Invalid smallestUnit".into()))?;
        let largest_ns = unit_to_ns(opts.largest_unit)
            .ok_or_else(|| EcmaError::RangeError("Invalid largestUnit".into()))?;
        let inc = smallest_ns
            .checked_mul(opts.rounding_increment)
            .ok_or_else(|| EcmaError::RangeError("roundingIncrement overflow".into()))?;
        let diff = round_i128_mode(a - b, inc, opts.rounding_mode);
        alloc_with_data(vm, "Duration", balance_duration_from_ns(diff, largest_ns))
    })?;
    define_method(vm, proto, "round", 1, |vm, this, args| {
        let ns = get_host::<TemporalInstantData>(vm, this, "Temporal.Instant")?.epoch_ns;
        let (smallest, _, r_inc, r_mode) = parse_round_options(vm, arg(args, 0))?;
        let unit =
            smallest.ok_or_else(|| EcmaError::RangeError("smallestUnit is required".into()))?;
        let unit_ns = unit_to_ns(&unit)
            .ok_or_else(|| EcmaError::RangeError(format!("Invalid unit: {unit}")))?;
        if unit_ns >= NS_PER_DAY {
            return Err(EcmaError::RangeError(
                "Invalid unit for Instant.round".into(),
            ));
        }
        let max_inc = NS_PER_DAY / unit_ns;
        if r_inc > max_inc || max_inc % r_inc != 0 {
            return Err(EcmaError::RangeError(format!(
                "roundingIncrement {r_inc} is invalid for smallestUnit {unit}"
            )));
        }
        let inc = unit_ns
            .checked_mul(r_inc)
            .ok_or_else(|| EcmaError::RangeError("roundingIncrement overflow".into()))?;
        let rounded = round_i128_as_if_positive(ns, inc, r_mode);
        alloc_with_data(vm, "Instant", TemporalInstantData { epoch_ns: rounded })
    })?;
    define_method(vm, proto, "equals", 1, |vm, this, args| {
        let a = get_host::<TemporalInstantData>(vm, this, "Temporal.Instant")?.epoch_ns;
        let b = to_instant_data(vm, arg(args, 0))?.epoch_ns;
        Ok(JsValue::from_bool(a == b))
    })?;
    define_method(vm, proto, "toString", 0, |vm, this, args| {
        let ns = get_host::<TemporalInstantData>(vm, this, "Temporal.Instant")?.epoch_ns;
        let opt = arg(args, 0);
        let opts = parse_to_string_options(vm, opt)?;
        let tz = opt_prop_tz_str(vm, opt, "timeZone")?;
        let off = match tz.as_deref() {
            Some(t) => parse_tz_id_offset_ns(t)?,
            None => 0,
        };
        let rounded = round_i128_as_if_positive(ns, opts.rounding_increment_ns, opts.rounding_mode);
        let (date, time) = epoch_ns_to_date_time(rounded, off, ISO_CALENDAR);
        let suffix = if tz.is_some() {
            format_offset_ns(off)
        } else {
            "Z".to_string()
        };
        vm.heap.alloc_string(format!(
            "{}T{}{suffix}",
            format_iso_date(&date),
            format_iso_time_with_precision(&time, opts.precision)
        ))
    })?;
    define_method(vm, proto, "toJSON", 0, |vm, this, _| {
        let ns = get_host::<TemporalInstantData>(vm, this, "Temporal.Instant")?.epoch_ns;
        vm.heap.alloc_string(format_instant_iso(ns, 0))
    })?;
    define_method(vm, proto, "toLocaleString", 0, instant_to_locale_string)?;
    define_method(vm, proto, "toZonedDateTimeISO", 1, |vm, this, args| {
        let ns = get_host::<TemporalInstantData>(vm, this, "Temporal.Instant")?.epoch_ns;
        let raw_tz = if args.is_empty() || arg(args, 0).is_undefined() {
            return Err(EcmaError::TypeError("timeZone is required".into()));
        } else {
            to_tz_id_arg(vm, arg(args, 0))?
        };
        let (tz, _) = canonicalize_tz_id(&raw_tz)?;
        alloc_with_data(
            vm,
            "ZonedDateTime",
            TemporalZonedDateTimeData {
                epoch_ns: ns,
                time_zone: tz,
                calendar: ISO_CALENDAR.to_string(),
            },
        )
    })?;
    define_method(vm, proto, "valueOf", 0, value_of_throws)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Temporal.Duration
// ---------------------------------------------------------------------------

fn duration_ctor(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let mut d = TemporalDurationData {
        years: opt_num(vm, arg(args, 0))?.unwrap_or(0.0),
        months: opt_num(vm, arg(args, 1))?.unwrap_or(0.0),
        weeks: opt_num(vm, arg(args, 2))?.unwrap_or(0.0),
        days: opt_num(vm, arg(args, 3))?.unwrap_or(0.0),
        hours: opt_num(vm, arg(args, 4))?.unwrap_or(0.0),
        minutes: opt_num(vm, arg(args, 5))?.unwrap_or(0.0),
        seconds: opt_num(vm, arg(args, 6))?.unwrap_or(0.0),
        milliseconds: opt_num(vm, arg(args, 7))?.unwrap_or(0.0),
        microseconds: opt_num(vm, arg(args, 8))?.unwrap_or(0.0),
        nanoseconds: opt_num(vm, arg(args, 9))?.unwrap_or(0.0),
    };
    normalize_duration(&mut d)?;
    let h = ctor_target::<TemporalDurationData>(vm, this, "Duration")?;
    vm.set_host_data(h, Box::new(d))?;
    Ok(JsValue::from_handle(h))
}

fn install_duration(vm: &mut Vm, temporal: Handle, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    let cid = register_temporal_ctor(vm, temporal, "Duration", 0, proto, duration_ctor)?;

    define_static(vm, cid, "from", 1, |vm, _, args| {
        let d = to_duration_data(vm, arg(args, 0))?;
        alloc_with_data(vm, "Duration", d)
    })?;
    define_static(vm, cid, "compare", 2, |vm, _, args| {
        let a = to_duration_data(vm, arg(args, 0))?;
        let b = to_duration_data(vm, arg(args, 1))?;
        let opts = arg(args, 2);
        ensure_options_object(opts)?;
        let rel_val = if opts.is_undefined() {
            JsValue::undefined()
        } else {
            vm.get_property(opts, "relativeTo")?
        };
        let has_calendar = a.years != 0.0
            || b.years != 0.0
            || a.months != 0.0
            || b.months != 0.0
            || a.weeks != 0.0
            || b.weeks != 0.0;
        let identical = a.years == b.years
            && a.months == b.months
            && a.weeks == b.weeks
            && a.days == b.days
            && a.hours == b.hours
            && a.minutes == b.minutes
            && a.seconds == b.seconds
            && a.milliseconds == b.milliseconds
            && a.microseconds == b.microseconds
            && a.nanoseconds == b.nanoseconds;
        if rel_val.is_undefined() {
            if identical {
                return Ok(JsValue::from_int(0));
            }
            if has_calendar {
                return Err(EcmaError::RangeError(
                    "relativeTo is required to compare calendar durations".into(),
                ));
            }
            let na = duration_time_ns(&a, true);
            let nb = duration_time_ns(&b, true);
            return Ok(JsValue::from_int(na.cmp(&nb) as i32));
        }
        let (base, rel_zdt) = to_relative_to_full(vm, rel_val)?;
        let time_ns_a = duration_time_ns(&a, false);
        let time_ns_b = duration_time_ns(&b, false);
        if time_ns_a.unsigned_abs() > MAX_INSTANT_NS as u128
            || time_ns_b.unsigned_abs() > MAX_INSTANT_NS as u128
        {
            return Err(EcmaError::RangeError(
                "Duration out of range for relativeTo".into(),
            ));
        }
        if let Some(z) = rel_zdt
            && load_tz_data(&z.time_zone).is_some()
        {
            let na = duration_ns_relative_to_zdt(&z, &a)?;
            let nb = duration_ns_relative_to_zdt(&z, &b)?;
            return Ok(JsValue::from_int(na.cmp(&nb) as i32));
        }
        let base_days = epoch_days_from_ymd(base.year, base.month, base.day);
        let end_a = add_date_duration(&base, &a, "constrain")?;
        let end_b = add_date_duration(&base, &b, "constrain")?;
        let days_a = epoch_days_from_ymd(end_a.year, end_a.month, end_a.day) - base_days;
        let days_b = epoch_days_from_ymd(end_b.year, end_b.month, end_b.day) - base_days;
        let na = i128::from(days_a) * NS_PER_DAY + time_ns_a;
        let nb = i128::from(days_b) * NS_PER_DAY + time_ns_b;
        let end_days_a = i128::from(base_days) + na.div_euclid(NS_PER_DAY);
        let end_days_b = i128::from(base_days) + nb.div_euclid(NS_PER_DAY);
        if !(i128::from(MIN_EPOCH_DAY)..=i128::from(MAX_EPOCH_DAY)).contains(&end_days_a)
            || !(i128::from(MIN_EPOCH_DAY)..=i128::from(MAX_EPOCH_DAY)).contains(&end_days_b)
        {
            return Err(EcmaError::RangeError(
                "Duration out of range for relativeTo".into(),
            ));
        }
        Ok(JsValue::from_int(na.cmp(&nb) as i32))
    })?;

    define_getter(vm, proto, "years", |vm, t, _| {
        Ok(Vm::number_to_value(
            get_host::<TemporalDurationData>(vm, t, "Temporal.Duration")?.years,
        ))
    })?;
    define_getter(vm, proto, "months", |vm, t, _| {
        Ok(Vm::number_to_value(
            get_host::<TemporalDurationData>(vm, t, "Temporal.Duration")?.months,
        ))
    })?;
    define_getter(vm, proto, "weeks", |vm, t, _| {
        Ok(Vm::number_to_value(
            get_host::<TemporalDurationData>(vm, t, "Temporal.Duration")?.weeks,
        ))
    })?;
    define_getter(vm, proto, "days", |vm, t, _| {
        Ok(Vm::number_to_value(
            get_host::<TemporalDurationData>(vm, t, "Temporal.Duration")?.days,
        ))
    })?;
    define_getter(vm, proto, "hours", |vm, t, _| {
        Ok(Vm::number_to_value(
            get_host::<TemporalDurationData>(vm, t, "Temporal.Duration")?.hours,
        ))
    })?;
    define_getter(vm, proto, "minutes", |vm, t, _| {
        Ok(Vm::number_to_value(
            get_host::<TemporalDurationData>(vm, t, "Temporal.Duration")?.minutes,
        ))
    })?;
    define_getter(vm, proto, "seconds", |vm, t, _| {
        Ok(Vm::number_to_value(
            get_host::<TemporalDurationData>(vm, t, "Temporal.Duration")?.seconds,
        ))
    })?;
    define_getter(vm, proto, "milliseconds", |vm, t, _| {
        Ok(Vm::number_to_value(
            get_host::<TemporalDurationData>(vm, t, "Temporal.Duration")?.milliseconds,
        ))
    })?;
    define_getter(vm, proto, "microseconds", |vm, t, _| {
        Ok(Vm::number_to_value(
            get_host::<TemporalDurationData>(vm, t, "Temporal.Duration")?.microseconds,
        ))
    })?;
    define_getter(vm, proto, "nanoseconds", |vm, t, _| {
        Ok(Vm::number_to_value(
            get_host::<TemporalDurationData>(vm, t, "Temporal.Duration")?.nanoseconds,
        ))
    })?;
    define_getter(vm, proto, "sign", |vm, t, _| {
        let d = get_host::<TemporalDurationData>(vm, t, "Temporal.Duration")?;
        Ok(JsValue::from_int(duration_sign(d)))
    })?;
    define_getter(vm, proto, "blank", |vm, t, _| {
        let d = get_host::<TemporalDurationData>(vm, t, "Temporal.Duration")?;
        Ok(JsValue::from_bool(duration_sign(d) == 0))
    })?;

    define_method(vm, proto, "with", 1, |vm, this, args| {
        let mut d = *get_host::<TemporalDurationData>(vm, this, "Temporal.Duration")?;
        let like = arg(args, 0);
        if !is_js_object(like) {
            return Err(EcmaError::TypeError(
                "Duration.prototype.with argument must be an object".into(),
            ));
        }
        let mut any = false;
        if let Some(v) = opt_prop_f64(vm, like, "years")? {
            d.years = v;
            any = true;
        }
        if let Some(v) = opt_prop_f64(vm, like, "months")? {
            d.months = v;
            any = true;
        }
        if let Some(v) = opt_prop_f64(vm, like, "weeks")? {
            d.weeks = v;
            any = true;
        }
        if let Some(v) = opt_prop_f64(vm, like, "days")? {
            d.days = v;
            any = true;
        }
        if let Some(v) = opt_prop_f64(vm, like, "hours")? {
            d.hours = v;
            any = true;
        }
        if let Some(v) = opt_prop_f64(vm, like, "minutes")? {
            d.minutes = v;
            any = true;
        }
        if let Some(v) = opt_prop_f64(vm, like, "seconds")? {
            d.seconds = v;
            any = true;
        }
        if let Some(v) = opt_prop_f64(vm, like, "milliseconds")? {
            d.milliseconds = v;
            any = true;
        }
        if let Some(v) = opt_prop_f64(vm, like, "microseconds")? {
            d.microseconds = v;
            any = true;
        }
        if let Some(v) = opt_prop_f64(vm, like, "nanoseconds")? {
            d.nanoseconds = v;
            any = true;
        }
        if !any {
            return Err(EcmaError::TypeError(
                "Duration.prototype.with requires at least one duration property".into(),
            ));
        }
        normalize_duration(&mut d)?;
        alloc_with_data(vm, "Duration", d)
    })?;
    define_method(vm, proto, "negated", 0, |vm, this, _| {
        let d = *get_host::<TemporalDurationData>(vm, this, "Temporal.Duration")?;
        let neg = |v: f64| if v == 0.0 { 0.0 } else { -v };
        alloc_with_data(
            vm,
            "Duration",
            TemporalDurationData {
                years: neg(d.years),
                months: neg(d.months),
                weeks: neg(d.weeks),
                days: neg(d.days),
                hours: neg(d.hours),
                minutes: neg(d.minutes),
                seconds: neg(d.seconds),
                milliseconds: neg(d.milliseconds),
                microseconds: neg(d.microseconds),
                nanoseconds: neg(d.nanoseconds),
            },
        )
    })?;
    define_method(vm, proto, "abs", 0, |vm, this, _| {
        let d = *get_host::<TemporalDurationData>(vm, this, "Temporal.Duration")?;
        alloc_with_data(
            vm,
            "Duration",
            TemporalDurationData {
                years: d.years.abs(),
                months: d.months.abs(),
                weeks: d.weeks.abs(),
                days: d.days.abs(),
                hours: d.hours.abs(),
                minutes: d.minutes.abs(),
                seconds: d.seconds.abs(),
                milliseconds: d.milliseconds.abs(),
                microseconds: d.microseconds.abs(),
                nanoseconds: d.nanoseconds.abs(),
            },
        )
    })?;
    define_method(vm, proto, "add", 1, |vm, this, args| {
        let a = *get_host::<TemporalDurationData>(vm, this, "Temporal.Duration")?;
        let b = to_duration_data(vm, arg(args, 0))?;
        if a.years != 0.0
            || a.months != 0.0
            || a.weeks != 0.0
            || b.years != 0.0
            || b.months != 0.0
            || b.weeks != 0.0
        {
            return Err(EcmaError::RangeError(
                "Duration with calendar units cannot be added".into(),
            ));
        }
        let total = duration_time_ns(&a, true)
            .checked_add(duration_time_ns(&b, true))
            .ok_or_else(|| EcmaError::RangeError("Duration out of range".into()))?;
        if total.unsigned_abs() > MAX_TIME_DURATION_NS {
            return Err(EcmaError::RangeError("Duration out of range".into()));
        }
        let largest_ns = default_largest_unit_ns(&a).max(default_largest_unit_ns(&b));
        let mut out = balance_duration_from_ns(total, largest_ns);
        normalize_duration(&mut out)?;
        alloc_with_data(vm, "Duration", out)
    })?;
    define_method(vm, proto, "subtract", 1, |vm, this, args| {
        let a = *get_host::<TemporalDurationData>(vm, this, "Temporal.Duration")?;
        let b = to_duration_data(vm, arg(args, 0))?;
        if a.years != 0.0
            || a.months != 0.0
            || a.weeks != 0.0
            || b.years != 0.0
            || b.months != 0.0
            || b.weeks != 0.0
        {
            return Err(EcmaError::RangeError(
                "Duration with calendar units cannot be subtracted".into(),
            ));
        }
        let total = duration_time_ns(&a, true)
            .checked_sub(duration_time_ns(&b, true))
            .ok_or_else(|| EcmaError::RangeError("Duration out of range".into()))?;
        if total.unsigned_abs() > MAX_TIME_DURATION_NS {
            return Err(EcmaError::RangeError("Duration out of range".into()));
        }
        let largest_ns = default_largest_unit_ns(&a).max(default_largest_unit_ns(&b));
        let mut out = balance_duration_from_ns(total, largest_ns);
        normalize_duration(&mut out)?;
        alloc_with_data(vm, "Duration", out)
    })?;
    define_method(vm, proto, "round", 1, |vm, this, args| {
        let d = *get_host::<TemporalDurationData>(vm, this, "Temporal.Duration")?;
        let opt = arg(args, 0);
        let (smallest, largest, r_inc, r_mode, rel_date, rel_zdt_ns) = if opt.is_undefined() {
            return Err(EcmaError::TypeError(
                "Options argument is required for round".into(),
            ));
        } else if let Some(s) = vm.heap.as_str(opt) {
            (Some(s.into_owned()), None, 1, "halfExpand", None, None)
        } else {
            ensure_options_object(opt)?;
            let largest = opt_prop_str(vm, opt, "largestUnit")?;
            let rel_v = vm.get_property(opt, "relativeTo")?;
            let (rel_date, rel_zdt_ns) = if rel_v.is_undefined() {
                (None, None)
            } else {
                let (d, z) = to_relative_to_date_and_zdt_ns(vm, rel_v)?;
                (Some(d), z)
            };
            let inc = parse_rounding_increment(vm, opt)?;
            let mode = parse_rounding_mode(vm, opt)?;
            let smallest = opt_prop_str(vm, opt, "smallestUnit")?;
            (smallest, largest, inc, mode, rel_date, rel_zdt_ns)
        };
        if smallest.is_none() && largest.is_none() {
            return Err(EcmaError::RangeError(
                "smallestUnit or largestUnit is required".into(),
            ));
        }
        let (smallest_unit, smallest_rank) = match smallest.as_deref() {
            Some(u) => unit_rank(u)
                .ok_or_else(|| EcmaError::RangeError(format!("Invalid smallestUnit: {u}")))?,
            None => ("nanosecond", 0),
        };
        let default_largest = if d.years != 0.0 {
            ("year", 9u8)
        } else if d.months != 0.0 {
            ("month", 8u8)
        } else if d.weeks != 0.0 {
            ("week", 7u8)
        } else {
            let ns = default_largest_unit_ns(&d);
            if ns >= NS_PER_DAY {
                ("day", 6u8)
            } else if ns >= NS_PER_HOUR {
                ("hour", 5u8)
            } else if ns >= NS_PER_MIN {
                ("minute", 4u8)
            } else if ns >= NS_PER_SEC {
                ("second", 3u8)
            } else if ns >= NS_PER_MS {
                ("millisecond", 2u8)
            } else if ns >= NS_PER_US {
                ("microsecond", 1u8)
            } else {
                ("nanosecond", 0u8)
            }
        };
        let (largest_unit, largest_rank) = match largest.as_deref() {
            Some("auto") | None => {
                if smallest_rank >= default_largest.1 {
                    (smallest_unit, smallest_rank)
                } else {
                    default_largest
                }
            }
            Some(u) => unit_rank(u)
                .ok_or_else(|| EcmaError::RangeError(format!("Invalid largestUnit: {u}")))?,
        };
        if smallest_rank > largest_rank {
            return Err(EcmaError::RangeError(
                "smallestUnit cannot be larger than largestUnit".into(),
            ));
        }
        validate_duration_rounding_increment(r_inc, smallest_unit)?;
        let is_blank = d.years == 0.0
            && d.months == 0.0
            && d.weeks == 0.0
            && d.days == 0.0
            && d.hours == 0.0
            && d.minutes == 0.0
            && d.seconds == 0.0
            && d.milliseconds == 0.0
            && d.microseconds == 0.0
            && d.nanoseconds == 0.0;
        let needs_rel = largest_rank >= 7
            || smallest_rank >= 7
            || d.years != 0.0
            || d.months != 0.0
            || d.weeks != 0.0;
        if needs_rel && rel_date.is_none() {
            return Err(EcmaError::RangeError(
                "relativeTo is required for calendar units".into(),
            ));
        }
        if is_blank {
            if let Some(z_ns) = rel_zdt_ns
                && (largest_rank >= 6 || smallest_rank >= 6)
            {
                let next_day_ns = z_ns.checked_add(NS_PER_DAY).ok_or_else(|| {
                    EcmaError::RangeError(
                        "Next day boundary is outside the representable range".into(),
                    )
                })?;
                if !(-MAX_INSTANT_NS..=MAX_INSTANT_NS).contains(&next_day_ns) {
                    return Err(EcmaError::RangeError(
                        "Next day boundary is outside the representable range".into(),
                    ));
                }
            }
            return alloc_with_data(vm, "Duration", TemporalDurationData::default());
        }
        if let Some(rel) = &rel_date
            && (largest_rank >= 7 || smallest_rank >= 7)
        {
            let time_ns = duration_time_ns(&d, false);
            let extra_days = time_ns.div_euclid(NS_PER_DAY);
            let mut rem_ns = time_ns - extra_days * NS_PER_DAY;
            if time_ns < 0 && rem_ns != 0 {
                rem_ns -= NS_PER_DAY;
            }
            let day_shift = if time_ns < 0 && rem_ns != 0 {
                extra_days + 1
            } else {
                extra_days
            };
            let date_part = TemporalDurationData {
                years: d.years,
                months: d.months,
                weeks: d.weeks,
                days: d.days + (day_shift as f64),
                ..Default::default()
            };
            if smallest_rank >= 6 && r_inc != 1 && largest_rank != smallest_rank {
                return Err(EcmaError::RangeError(
                    "largestUnit must equal smallestUnit when roundingIncrement is not 1 for calendar units".into(),
                ));
            }
            let end = add_date_duration(rel, &date_part, "constrain")?;
            let mut out = difference_calendar_date(rel, &end, largest_unit)?;
            if largest_unit == "week" && smallest_unit == "week" && r_inc != 1 {
                let total_days = epoch_days_from_ymd(end.year, end.month, end.day)
                    - epoch_days_from_ymd(rel.year, rel.month, rel.day);
                let total_ns = i128::from(total_days) * NS_PER_DAY + rem_ns;
                let inc_ns = (7 * NS_PER_DAY)
                    .checked_mul(r_inc)
                    .ok_or_else(|| EcmaError::RangeError("roundingIncrement overflow".into()))?;
                let rounded_weeks = round_i128_mode(total_ns, inc_ns, r_mode) / (7 * NS_PER_DAY);
                out = TemporalDurationData {
                    weeks: if rounded_weeks == 0 {
                        0.0
                    } else {
                        rounded_weeks as f64
                    },
                    ..Default::default()
                };
            } else if smallest_rank >= 7 {
                let rel_days = epoch_days_from_ymd(rel.year, rel.month, rel.day);
                let actual_ns =
                    i128::from(epoch_days_from_ymd(end.year, end.month, end.day) - rel_days)
                        * NS_PER_DAY
                        + rem_ns;
                let neg = actual_ns < 0;
                let sign: i128 = if neg { -1 } else { 1 };
                let mut base = TemporalDurationData {
                    years: out.years,
                    months: if smallest_rank <= 8 { out.months } else { 0.0 },
                    weeks: if smallest_rank == 7 {
                        if largest_unit == "week" {
                            out.weeks
                        } else {
                            ((out.days as i128) / 7) as f64
                        }
                    } else {
                        0.0
                    },
                    ..Default::default()
                };
                let cur = match smallest_unit {
                    "year" => base.years as i128,
                    "month" => base.months as i128,
                    "week" => base.weeks as i128,
                    _ => 0,
                };
                let mut quot = cur / r_inc;
                let set_field = |dur: &mut TemporalDurationData, v: i128| {
                    let f = if v == 0 { 0.0 } else { v as f64 };
                    match smallest_unit {
                        "year" => dur.years = f,
                        "month" => dur.months = f,
                        "week" => dur.weeks = f,
                        _ => {}
                    }
                };
                let mut r1 = quot * r_inc;
                let mut r2 = r1 + r_inc * sign;
                set_field(&mut base, r1);
                let mut d1 = add_date_duration(rel, &base, "constrain")?;
                let mut ns1 = i128::from(epoch_days_from_ymd(d1.year, d1.month, d1.day) - rel_days)
                    * NS_PER_DAY;
                let mut next = base;
                set_field(&mut next, r2);
                let mut d2 = add_date_duration(rel, &next, "constrain")?;
                let mut ns2 = i128::from(epoch_days_from_ymd(d2.year, d2.month, d2.day) - rel_days)
                    * NS_PER_DAY;
                while (actual_ns - ns2) * sign >= 0 && ns2 != ns1 {
                    quot += sign;
                    r1 = r2;
                    r2 = r1 + r_inc * sign;
                    base = next;
                    d1 = d2;
                    ns1 = ns2;
                    set_field(&mut next, r2);
                    d2 = add_date_duration(rel, &next, "constrain")?;
                    ns2 = i128::from(epoch_days_from_ymd(d2.year, d2.month, d2.day) - rel_days)
                        * NS_PER_DAY;
                }
                let rem = (actual_ns - ns1).unsigned_abs();
                let den = (ns2 - ns1).unsigned_abs();
                let round_up =
                    rem != 0 && den != 0 && round_progress_up(neg, rem, den, quot % 2 == 0, r_mode);
                let (chosen, chosen_date) = if round_up { (next, d2) } else { (base, d1) };
                out = if largest_rank > smallest_rank {
                    let mut bal = difference_calendar_date(rel, &chosen_date, largest_unit)?;
                    if smallest_unit == "week" && bal.days != 0.0 {
                        let w = (bal.days as i128) / 7;
                        bal.weeks = if w == 0 { 0.0 } else { w as f64 };
                        bal.days = 0.0;
                    }
                    bal
                } else {
                    chosen
                };
            } else if smallest_rank <= 6 && rem_ns != 0 {
                let s_ns = unit_to_ns(smallest_unit).unwrap_or(1);
                let inc = s_ns
                    .checked_mul(r_inc)
                    .ok_or_else(|| EcmaError::RangeError("roundingIncrement overflow".into()))?;
                let rounded_time = round_i128_mode(rem_ns, inc, r_mode);
                if smallest_unit == "day" {
                    let d_delta = rounded_time / NS_PER_DAY;
                    if d_delta != 0 {
                        let new_days = out.days + d_delta as f64;
                        out.days = if new_days == 0.0 { 0.0 } else { new_days };
                        let new_end = add_date_duration(rel, &out, "constrain")?;
                        out = difference_calendar_date(rel, &new_end, largest_unit)?;
                    }
                } else {
                    let extra_d = rounded_time / NS_PER_DAY;
                    let rem_t = rounded_time - extra_d * NS_PER_DAY;
                    if extra_d != 0 {
                        let mut carry_dur = out;
                        carry_dur.days += extra_d as f64;
                        let new_end = add_date_duration(rel, &carry_dur, "constrain")?;
                        out = difference_calendar_date(rel, &new_end, largest_unit)?;
                    }
                    let tb = balance_duration_from_ns(rem_t, NS_PER_HOUR);
                    out.hours = tb.hours;
                    out.minutes = tb.minutes;
                    out.seconds = tb.seconds;
                    out.milliseconds = tb.milliseconds;
                    out.microseconds = tb.microseconds;
                    out.nanoseconds = tb.nanoseconds;
                }
            }
            return alloc_with_data(vm, "Duration", out);
        }
        let smallest_ns = unit_to_ns(smallest_unit).ok_or_else(|| {
            EcmaError::RangeError(format!("Invalid smallestUnit: {smallest_unit}"))
        })?;
        let largest_ns = unit_to_ns(largest_unit)
            .ok_or_else(|| EcmaError::RangeError(format!("Invalid largestUnit: {largest_unit}")))?;
        let inc = smallest_ns
            .checked_mul(r_inc)
            .ok_or_else(|| EcmaError::RangeError("roundingIncrement overflow".into()))?;
        let total_raw = if let Some(rel) = &rel_date
            && (d.years != 0.0 || d.months != 0.0 || d.weeks != 0.0)
        {
            let date_part = TemporalDurationData {
                years: d.years,
                months: d.months,
                weeks: d.weeks,
                days: d.days,
                ..Default::default()
            };
            let end = add_date_duration(rel, &date_part, "constrain")?;
            let diff_days = epoch_days_from_ymd(end.year, end.month, end.day)
                - epoch_days_from_ymd(rel.year, rel.month, rel.day);
            i128::from(diff_days) * NS_PER_DAY + duration_time_ns(&d, false)
        } else {
            duration_time_ns(&d, true)
        };
        if let Some(rel) = rel_date {
            if let Some(zdt_ns) = rel_zdt_ns {
                if zdt_ns.saturating_add(total_raw).abs() > MAX_INSTANT_NS {
                    return Err(EcmaError::RangeError(
                        "relativeTo is outside the representable range".into(),
                    ));
                }
            } else {
                let rel_ns =
                    i128::from(epoch_days_from_ymd(rel.year, rel.month, rel.day)) * NS_PER_DAY;
                validate_iso_datetime_ns(rel_ns)?;
                let end_ns = rel_ns.saturating_add(total_raw);
                validate_iso_datetime_ns(end_ns)?;
            }
        }
        if rel_zdt_ns.is_some()
            && largest_rank == 6
            && smallest_rank <= 5
            && d.years == 0.0
            && d.months == 0.0
            && d.weeks == 0.0
        {
            let time_ns = duration_time_ns(&d, false);
            let rounded_time = round_i128_mode(time_ns, inc, r_mode);
            let extra_days = rounded_time / NS_PER_DAY;
            let rem_time = rounded_time - extra_days * NS_PER_DAY;
            let mut out = balance_duration_from_ns(rem_time, NS_PER_HOUR);
            let days = d.days as i128 + extra_days;
            out.days = if days == 0 { 0.0 } else { days as f64 };
            return alloc_with_data(vm, "Duration", out);
        }
        let total = round_i128_mode(total_raw, inc, r_mode);
        let mut out = balance_duration_from_ns(total, largest_ns);
        normalize_duration(&mut out)?;
        alloc_with_data(vm, "Duration", out)
    })?;
    define_method(vm, proto, "total", 1, |vm, this, args| {
        let d = *get_host::<TemporalDurationData>(vm, this, "Temporal.Duration")?;
        let opt = arg(args, 0);
        let (unit, rel_date, rel_zdt) = if let Some(s) = vm.heap.as_str(opt) {
            (s.into_owned(), None, None)
        } else {
            ensure_options_object(opt)?;
            let rel_v = vm.get_property(opt, "relativeTo")?;
            let (rel, zdt) = if !rel_v.is_undefined() {
                let (d, zdt) = to_relative_to_full(vm, rel_v)?;
                (Some(d), zdt)
            } else {
                (None, None)
            };
            let u = opt_prop_str(vm, opt, "unit")?
                .ok_or_else(|| EcmaError::RangeError("unit is required".into()))?;
            (u, rel, zdt)
        };
        let (canon_unit, rank) = unit_rank(&unit)
            .ok_or_else(|| EcmaError::RangeError(format!("Invalid unit: {unit}")))?;
        let has_calendar = d.years != 0.0 || d.months != 0.0 || d.weeks != 0.0;
        let has_date = has_calendar || d.days != 0.0;
        if let Some(ref zdt) = rel_zdt
            && (rank >= 6 || has_date)
        {
            let tz_off = tz_offset_ns_at(&zdt.time_zone, zdt.epoch_ns)?;
            let (start_date, start_time) =
                epoch_ns_to_date_time(zdt.epoch_ns, tz_off, &zdt.calendar);
            let start_ns = zdt.epoch_ns;
            let time_ns = duration_time_ns(&d, false);
            let end_ns = if has_date {
                let target_date = add_date_duration(&start_date, &d, "constrain")?;
                zdt_local_to_epoch_ns(
                    &zdt.time_zone,
                    tz_off,
                    &target_date,
                    &start_time,
                    "compatible",
                )?
                .checked_add(time_ns)
                .ok_or_else(|| EcmaError::RangeError("Resulting date-time out of range".into()))?
            } else {
                start_ns.checked_add(time_ns).ok_or_else(|| {
                    EcmaError::RangeError("Resulting date-time out of range".into())
                })?
            };
            if end_ns.abs() > MAX_INSTANT_NS {
                return Err(EcmaError::RangeError(
                    "Resulting date-time is outside the representable range".into(),
                ));
            }
            let total_ns = end_ns - start_ns;
            if rank <= 5 {
                let div = unit_to_ns(canon_unit)
                    .ok_or_else(|| EcmaError::RangeError(format!("Invalid unit: {unit}")))?;
                return Ok(Vm::number_to_value(div_i128_exact(total_ns, div)));
            }
            if total_ns == 0 {
                if rank >= 6 {
                    let next_date = add_date_duration(
                        &start_date,
                        &TemporalDurationData {
                            days: 1.0,
                            ..Default::default()
                        },
                        "constrain",
                    )?;
                    let _ = zdt_local_to_epoch_ns(
                        &zdt.time_zone,
                        tz_off,
                        &next_date,
                        &start_time,
                        "compatible",
                    )?;
                }
                return Ok(Vm::number_to_value(0.0));
            }
            let dir: i128 = if total_ns < 0 { -1 } else { 1 };
            let step_ns = |unit: &str, count: i128| -> EcmaResult<i128> {
                let step = match unit {
                    "year" => TemporalDurationData {
                        years: count as f64,
                        ..Default::default()
                    },
                    "month" => TemporalDurationData {
                        months: count as f64,
                        ..Default::default()
                    },
                    "week" => TemporalDurationData {
                        weeks: count as f64,
                        ..Default::default()
                    },
                    _ => TemporalDurationData {
                        days: count as f64,
                        ..Default::default()
                    },
                };
                let step_date = add_date_duration(&start_date, &step, "constrain")?;
                zdt_local_to_epoch_ns(
                    &zdt.time_zone,
                    tz_off,
                    &step_date,
                    &start_time,
                    "compatible",
                )
            };
            let mut count: i128 = if canon_unit == "day" {
                let est = total_ns / NS_PER_DAY;
                let mut k = est;
                loop {
                    let k_ns = step_ns("day", k)?;
                    if dir > 0 && k_ns > end_ns {
                        k -= 1;
                    } else if dir < 0 && k_ns < end_ns {
                        k += 1;
                    } else {
                        break k;
                    }
                }
            } else {
                0
            };
            loop {
                let next_ns = step_ns(canon_unit, count + dir)?;
                if (dir > 0 && next_ns > end_ns) || (dir < 0 && next_ns < end_ns) {
                    let cur_ns = step_ns(canon_unit, count)?;
                    let denom = next_ns - cur_ns;
                    let rem = end_ns - cur_ns;
                    let frac = if denom != 0 {
                        (rem as f64) / (denom as f64)
                    } else {
                        0.0
                    };
                    return Ok(Vm::number_to_value(count as f64 + frac * (dir as f64)));
                }
                count += dir;
                if next_ns == end_ns {
                    return Ok(Vm::number_to_value(count as f64));
                }
            }
        }
        if rank >= 7 || has_calendar {
            let start_date = rel_date.ok_or_else(|| {
                EcmaError::RangeError(
                    "relativeTo is required for calendar units or durations".into(),
                )
            })?;
            let zero_time = TemporalPlainTimeData::default();
            let start_ns = ymd_time_to_epoch_ns(&start_date, &zero_time, 0)?;
            let end_date = add_date_duration(&start_date, &d, "constrain")?;
            let end_ns = ymd_time_to_epoch_ns(&end_date, &zero_time, 0)?
                .checked_add(duration_time_ns(&d, false))
                .ok_or_else(|| EcmaError::RangeError("Resulting date-time out of range".into()))?;
            if end_ns.abs() > MAX_INSTANT_NS {
                return Err(EcmaError::RangeError(
                    "Resulting date-time is outside the representable range".into(),
                ));
            }
            let total_ns = end_ns - start_ns;
            if let Some(div) = unit_to_ns(canon_unit) {
                return Ok(Vm::number_to_value(div_i128_exact(total_ns, div)));
            }
            if canon_unit == "week" {
                return Ok(Vm::number_to_value(div_i128_exact(
                    total_ns,
                    7 * NS_PER_DAY,
                )));
            }
            // year or month: step from start_date toward end_ns
            if total_ns == 0 {
                return Ok(Vm::number_to_value(0.0));
            }
            let dir: i128 = if total_ns < 0 { -1 } else { 1 };
            let mut count: i128 = 0;
            loop {
                let next_step = if canon_unit == "year" {
                    TemporalDurationData {
                        years: (count + dir) as f64,
                        ..Default::default()
                    }
                } else {
                    TemporalDurationData {
                        months: (count + dir) as f64,
                        ..Default::default()
                    }
                };
                let cur_step = if canon_unit == "year" {
                    TemporalDurationData {
                        years: count as f64,
                        ..Default::default()
                    }
                } else {
                    TemporalDurationData {
                        months: count as f64,
                        ..Default::default()
                    }
                };
                let next_date = add_date_duration(&start_date, &next_step, "constrain")?;
                let next_ns = ymd_time_to_epoch_ns(&next_date, &zero_time, 0)?;
                if (dir > 0 && next_ns > end_ns) || (dir < 0 && next_ns < end_ns) {
                    let cur_date = add_date_duration(&start_date, &cur_step, "constrain")?;
                    let cur_ns = ymd_time_to_epoch_ns(&cur_date, &zero_time, 0)?;
                    let denom = next_ns - cur_ns;
                    let rem = end_ns - cur_ns;
                    let val = if denom != 0 {
                        let d_abs = denom.unsigned_abs() as i128;
                        let total_num = count.abs() * d_abs + rem.abs();
                        div_i128_exact(total_num * dir, d_abs)
                    } else {
                        count as f64
                    };
                    return Ok(Vm::number_to_value(val));
                }
                count += dir;
                if next_ns == end_ns {
                    return Ok(Vm::number_to_value(count as f64));
                }
            }
        }
        let div = unit_to_ns(canon_unit)
            .ok_or_else(|| EcmaError::RangeError(format!("Invalid unit: {unit}")))?;
        let total = duration_time_ns(&d, true);
        if let Some(zdt) = rel_zdt {
            let target_ns = zdt
                .epoch_ns
                .checked_add(total)
                .ok_or_else(|| EcmaError::RangeError("Resulting instant out of range".into()))?;
            if target_ns.abs() > MAX_INSTANT_NS {
                return Err(EcmaError::RangeError(
                    "Resulting instant is outside the representable range".into(),
                ));
            }
        } else if total != 0
            && let Some(rd) = &rel_date
        {
            validate_iso_datetime_ns(ymd_time_to_ns_unchecked(
                rd,
                &TemporalPlainTimeData::default(),
            )?)?;
        }
        Ok(Vm::number_to_value(div_i128_exact(total, div)))
    })?;
    define_method(vm, proto, "toString", 0, |vm, this, args| {
        let d = *get_host::<TemporalDurationData>(vm, this, "Temporal.Duration")?;
        let opts = parse_to_string_options(vm, arg(args, 0))?;
        if matches!(opts.precision, ToStringPrecision::Minute) {
            return Err(EcmaError::RangeError(
                "minute is not a valid smallestUnit for Duration.prototype.toString".into(),
            ));
        }
        let s = format_iso_duration_with_options(&d, &opts)?;
        vm.heap.alloc_string(s)
    })?;
    define_method(vm, proto, "toJSON", 0, |vm, this, _| {
        let d = get_host::<TemporalDurationData>(vm, this, "Temporal.Duration")?;
        vm.heap.alloc_string(format_iso_duration(d))
    })?;
    define_method(vm, proto, "toLocaleString", 0, duration_to_locale_string)?;
    define_method(vm, proto, "valueOf", 0, value_of_throws)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Temporal.PlainDate
// ---------------------------------------------------------------------------

fn plain_date_ctor(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let year = to_integer_with_truncation_i32(vm, arg(args, 0))?;
    let month = to_integer_with_truncation_i32(vm, arg(args, 1))? as u8;
    let day = to_integer_with_truncation_i32(vm, arg(args, 2))? as u8;
    let calendar = to_calendar_id_arg(vm, arg(args, 3))?;
    validate_iso_date(year, month, day)?;
    let h = ctor_target::<TemporalPlainDateData>(vm, this, "PlainDate")?;
    vm.set_host_data(
        h,
        Box::new(TemporalPlainDateData {
            year,
            month,
            day,
            calendar,
        }),
    )?;
    Ok(JsValue::from_handle(h))
}

fn install_plain_date(vm: &mut Vm, temporal: Handle, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    let cid = register_temporal_ctor(vm, temporal, "PlainDate", 3, proto, plain_date_ctor)?;

    define_static(vm, cid, "from", 1, |vm, _, args| {
        let opts = arg(args, 1);
        let item = arg(args, 0);
        let d = if vm.heap.as_str(item).is_some() {
            let parsed = to_plain_date_data_with_overflow(vm, item, "constrain")?;
            let _ = parse_overflow(vm, opts)?;
            parsed
        } else if !is_js_object(item) {
            return Err(EcmaError::TypeError("Invalid PlainDate value".into()));
        } else {
            let is_slot = item.as_handle().is_some_and(|h| {
                vm.host_data::<TemporalPlainDateData>(h).is_some()
                    || vm.host_data::<TemporalPlainDateTimeData>(h).is_some()
                    || vm.host_data::<TemporalZonedDateTimeData>(h).is_some()
            });
            if is_slot {
                let _ = parse_overflow(vm, opts)?;
                to_plain_date_data(vm, item)?
            } else {
                let fields = read_plain_date_fields(vm, item)?;
                let overflow = parse_overflow(vm, opts)?;
                finalize_plain_date_fields(fields, overflow)?
            }
        };
        alloc_with_data(vm, "PlainDate", d)
    })?;
    define_static(vm, cid, "compare", 2, |vm, _, args| {
        let a = to_plain_date_data(vm, arg(args, 0))?;
        let b = to_plain_date_data(vm, arg(args, 1))?;
        let da = epoch_days_from_ymd(a.year, a.month, a.day);
        let db = epoch_days_from_ymd(b.year, b.month, b.day);
        Ok(JsValue::from_int(da.cmp(&db) as i32))
    })?;

    define_getter(vm, proto, "calendarId", |vm, t, _| {
        let c = get_host::<TemporalPlainDateData>(vm, t, "Temporal.PlainDate")?
            .calendar
            .clone();
        vm.heap.alloc_string(c)
    })?;
    define_getter(vm, proto, "era", |vm, t, _| {
        let d = get_host::<TemporalPlainDateData>(vm, t, "Temporal.PlainDate")?;
        match calendar_era_and_year(&d.calendar, d.year, d.month, d.day) {
            Some((era, _)) => vm.heap.alloc_string(era),
            None => Ok(JsValue::undefined()),
        }
    })?;
    define_getter(vm, proto, "eraYear", |vm, t, _| {
        let d = get_host::<TemporalPlainDateData>(vm, t, "Temporal.PlainDate")?;
        match calendar_era_and_year(&d.calendar, d.year, d.month, d.day) {
            Some((_, ey)) => Ok(JsValue::from_int(ey)),
            None => Ok(JsValue::undefined()),
        }
    })?;
    define_getter(vm, proto, "year", |vm, t, _| {
        let d = get_host::<TemporalPlainDateData>(vm, t, "Temporal.PlainDate")?;
        let (cy, _, _) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_int(cy))
    })?;
    define_getter(vm, proto, "month", |vm, t, _| {
        let d = get_host::<TemporalPlainDateData>(vm, t, "Temporal.PlainDate")?;
        let (_, cm, _) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_int(i32::from(cm)))
    })?;
    define_getter(vm, proto, "monthCode", |vm, t, _| {
        let d = get_host::<TemporalPlainDateData>(vm, t, "Temporal.PlainDate")?;
        let (cy, cm, _) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        vm.heap.alloc_string(cal_month_code(&d.calendar, cy, cm))
    })?;
    define_getter(vm, proto, "day", |vm, t, _| {
        let d = get_host::<TemporalPlainDateData>(vm, t, "Temporal.PlainDate")?;
        let (_, _, cd) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_int(i32::from(cd)))
    })?;
    define_getter(vm, proto, "dayOfWeek", |vm, t, _| {
        let d = get_host::<TemporalPlainDateData>(vm, t, "Temporal.PlainDate")?;
        Ok(JsValue::from_int(i32::from(day_of_week(
            d.year, d.month, d.day,
        ))))
    })?;
    define_getter(vm, proto, "dayOfYear", |vm, t, _| {
        let d = get_host::<TemporalPlainDateData>(vm, t, "Temporal.PlainDate")?;
        let (cy, cm, cd) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_int(i32::from(cal_day_of_year(
            &d.calendar,
            cy,
            cm,
            cd,
        ))))
    })?;
    define_getter(vm, proto, "weekOfYear", |vm, t, _| {
        let d = get_host::<TemporalPlainDateData>(vm, t, "Temporal.PlainDate")?;
        if d.calendar != ISO_CALENDAR {
            return Ok(JsValue::undefined());
        }
        Ok(JsValue::from_int(i32::from(
            iso_week_of_year(d.year, d.month, d.day).0,
        )))
    })?;
    define_getter(vm, proto, "yearOfWeek", |vm, t, _| {
        let d = get_host::<TemporalPlainDateData>(vm, t, "Temporal.PlainDate")?;
        if d.calendar != ISO_CALENDAR {
            return Ok(JsValue::undefined());
        }
        Ok(JsValue::from_int(
            iso_week_of_year(d.year, d.month, d.day).1,
        ))
    })?;
    define_getter(vm, proto, "daysInWeek", |vm, t, _| {
        let _ = get_host::<TemporalPlainDateData>(vm, t, "Temporal.PlainDate")?;
        Ok(JsValue::from_int(7))
    })?;
    define_getter(vm, proto, "daysInMonth", |vm, t, _| {
        let d = get_host::<TemporalPlainDateData>(vm, t, "Temporal.PlainDate")?;
        let (cy, cm, _) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_int(i32::from(cal_days_in_month(
            &d.calendar,
            cy,
            cm,
        ))))
    })?;
    define_getter(vm, proto, "daysInYear", |vm, t, _| {
        let d = get_host::<TemporalPlainDateData>(vm, t, "Temporal.PlainDate")?;
        let (cy, _, _) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_int(i32::from(cal_days_in_year(
            &d.calendar,
            cy,
        ))))
    })?;
    define_getter(vm, proto, "monthsInYear", |vm, t, _| {
        let d = get_host::<TemporalPlainDateData>(vm, t, "Temporal.PlainDate")?;
        let (cy, _, _) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_int(i32::from(cal_months_in_year(
            &d.calendar,
            cy,
        ))))
    })?;
    define_getter(vm, proto, "inLeapYear", |vm, t, _| {
        let d = get_host::<TemporalPlainDateData>(vm, t, "Temporal.PlainDate")?;
        let (cy, _, _) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_bool(cal_is_leap_year(&d.calendar, cy)))
    })?;

    define_method(vm, proto, "with", 1, |vm, this, args| {
        let mut d = get_host::<TemporalPlainDateData>(vm, this, "Temporal.PlainDate")?.clone();
        let like = arg(args, 0);
        let opts = arg(args, 1);
        let bad_opts = !opts.is_undefined() && !is_js_object(opts);
        let overflow = if bad_opts {
            "constrain"
        } else {
            parse_overflow(vm, opts)?
        };
        if is_arithmetic_calendar(&d.calendar) {
            let (mut cy, mut cm, mut cd) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
            let orig_cy = cy;
            let year_opt = opt_prop_f64(vm, like, "year")?;
            let mut era_year_resolved: Option<i32> = None;
            let mut invalid_lunisolar_era = false;
            if lunisolar_tz_hours(&d.calendar).is_none() {
                let era_opt = opt_prop_str(vm, like, "era")?;
                let era_year_val = vm.get_property(like, "eraYear")?;
                match (era_opt, era_year_val.is_undefined()) {
                    (Some(era), false) => {
                        let ey = req_i32(vm, era_year_val)?;
                        era_year_resolved = Some(cal_year_from_era(&d.calendar, &era, ey)?);
                    }
                    (Some(_), true) | (None, false) => {
                        return Err(EcmaError::TypeError(
                            "era and eraYear must both be provided".into(),
                        ));
                    }
                    (None, true) => {}
                }
            } else {
                let era_opt = opt_prop_str(vm, like, "era")?;
                let era_year_val = vm.get_property(like, "eraYear")?;
                if era_opt.is_some() || !era_year_val.is_undefined() {
                    invalid_lunisolar_era = true;
                }
            }
            if let Some(y) = year_opt {
                let yi = y.trunc() as i32;
                if let Some(ey) = era_year_resolved
                    && ey != yi
                {
                    return Err(EcmaError::RangeError(format!(
                        "year ({yi}) does not match era/eraYear"
                    )));
                }
                cy = yi;
            } else if let Some(ey) = era_year_resolved {
                cy = ey;
            }
            let month_opt = opt_prop_f64(vm, like, "month")?;
            let mc_opt = opt_prop_month_code(vm, like)?;
            match (month_opt, mc_opt.as_deref()) {
                (Some(m), Some(mc)) => {
                    let mi = m.trunc() as i32;
                    let max_m = i32::from(cal_months_in_year(&d.calendar, cy));
                    if mi < 1 || (mi > max_m && overflow == "reject") {
                        return Err(EcmaError::RangeError(format!("Invalid month: {mi}")));
                    }
                    let mc_m = parse_month_code_for_calendar(mc, &d.calendar, Some(cy), overflow)?;
                    if mi as u8 != mc_m {
                        return Err(EcmaError::RangeError(format!(
                            "month ({mi}) and monthCode ({mc}) do not match"
                        )));
                    }
                    cm = mi.min(max_m) as u8;
                }
                (Some(m), None) => {
                    let mi = m.trunc() as i32;
                    let max_m = i32::from(cal_months_in_year(&d.calendar, cy));
                    if mi < 1 || (mi > max_m && overflow == "reject") {
                        return Err(EcmaError::RangeError(format!("Invalid month: {mi}")));
                    }
                    cm = mi.min(max_m) as u8;
                }
                (None, Some(mc)) => {
                    cm = parse_month_code_for_calendar(mc, &d.calendar, Some(cy), overflow)?;
                }
                (None, None) => {
                    if cy != orig_cy {
                        let orig_mc = cal_month_code(&d.calendar, orig_cy, cm);
                        cm = parse_month_code_for_calendar(
                            &orig_mc,
                            &d.calendar,
                            Some(cy),
                            overflow,
                        )?;
                    }
                }
            }
            let day_opt = opt_prop_f64(vm, like, "day")?;
            if invalid_lunisolar_era
                && year_opt.is_none()
                && month_opt.is_none()
                && mc_opt.is_none()
                && day_opt.is_none()
            {
                return Err(EcmaError::TypeError(
                    "era and eraYear are invalid for this calendar".into(),
                ));
            }
            if let Some(day) = day_opt {
                let di = day.trunc() as i32;
                if di < 1 {
                    return Err(EcmaError::RangeError(format!("Invalid day: {di}")));
                }
                cd = di.min(255) as u8;
            }
            let max_d = cal_days_in_month(&d.calendar, cy, cm);
            if cd > max_d {
                if overflow == "reject" {
                    return Err(EcmaError::RangeError(format!("Invalid day: {cd}")));
                }
                cd = max_d;
            }
            let (y, m, day) = cal_to_iso_ymd(&d.calendar, cy, cm, cd);
            validate_iso_date(y, m, day)?;
            d.year = y;
            d.month = m;
            d.day = day;
            if bad_opts {
                ensure_options_object(opts)?;
            }
            return alloc_with_data(vm, "PlainDate", d);
        }
        let year_opt = opt_prop_f64(vm, like, "year")?;
        if d.calendar != ISO_CALENDAR {
            let era_opt = opt_prop_str(vm, like, "era")?;
            let era_year_val = vm.get_property(like, "eraYear")?;
            let era_resolved = match (era_opt, era_year_val.is_undefined()) {
                (Some(era), false) => {
                    let ey = req_i32(vm, era_year_val)?;
                    Some(iso_year_from_era(&d.calendar, &era, ey)?)
                }
                (Some(_), true) | (None, false) => {
                    return Err(EcmaError::TypeError(
                        "era and eraYear must both be provided".into(),
                    ));
                }
                (None, true) => None,
            };
            if let Some(y) = year_opt {
                let yi = iso_year_from_calendar_year(&d.calendar, y.trunc() as i32);
                if let Some(ey) = era_resolved
                    && ey != yi
                {
                    return Err(EcmaError::RangeError(format!(
                        "year ({}) does not match era/eraYear",
                        y.trunc() as i32
                    )));
                }
                d.year = yi;
            } else if let Some(ey) = era_resolved {
                d.year = ey;
            }
        } else if let Some(y) = year_opt {
            d.year = y.trunc() as i32;
        }
        let month_opt = opt_prop_f64(vm, like, "month")?;
        let mc_opt = opt_prop_month_code(vm, like)?;
        let max_m = i32::from(cal_months_in_year(&d.calendar, d.year));
        match (month_opt, mc_opt) {
            (Some(m), Some(mc)) => {
                let mi = m.trunc() as i32;
                if mi < 1 || (mi > max_m && overflow == "reject") {
                    return Err(EcmaError::RangeError(format!("Invalid month: {mi}")));
                }
                let mc_m = parse_month_code_for_calendar(&mc, &d.calendar, Some(d.year), overflow)?;
                if mi as u8 != mc_m {
                    return Err(EcmaError::RangeError(format!(
                        "month ({mi}) and monthCode ({mc}) do not match"
                    )));
                }
                d.month = mi.min(max_m) as u8;
            }
            (Some(m), None) => {
                let mi = m.trunc() as i32;
                if mi < 1 || (mi > max_m && overflow == "reject") {
                    return Err(EcmaError::RangeError(format!("Invalid month: {mi}")));
                }
                d.month = mi.min(max_m) as u8;
            }
            (None, Some(mc)) => {
                d.month = parse_month_code_for_calendar(mc, &d.calendar, Some(d.year), overflow)?;
            }
            (None, None) => {}
        }
        if let Some(day) = opt_prop_f64(vm, like, "day")? {
            let di = day.trunc() as i32;
            if di < 1 {
                return Err(EcmaError::RangeError(format!("Invalid day: {di}")));
            }
            d.day = di.min(255) as u8;
        }
        let max_d = days_in_month(d.year, d.month);
        if d.day > max_d && max_d > 0 {
            if overflow == "reject" {
                return Err(EcmaError::RangeError(format!("Invalid day: {}", d.day)));
            }
            d.day = max_d;
        }
        validate_iso_date(d.year, d.month, d.day)?;
        if bad_opts {
            ensure_options_object(opts)?;
        }
        alloc_with_data(vm, "PlainDate", d)
    })?;
    define_method(vm, proto, "withCalendar", 1, |vm, this, args| {
        let mut d = get_host::<TemporalPlainDateData>(vm, this, "Temporal.PlainDate")?.clone();
        d.calendar = to_calendar_arg(vm, arg(args, 0))?;
        alloc_with_data(vm, "PlainDate", d)
    })?;
    define_method(vm, proto, "add", 1, |vm, this, args| {
        let d = get_host::<TemporalPlainDateData>(vm, this, "Temporal.PlainDate")?.clone();
        let dur = to_duration_data(vm, arg(args, 0))?;
        let overflow = parse_overflow(vm, arg(args, 1))?;
        let extra_days = (duration_time_ns(&dur, false) / NS_PER_DAY) as f64;
        let date_dur = TemporalDurationData {
            years: dur.years,
            months: dur.months,
            weeks: dur.weeks,
            days: dur.days + extra_days,
            ..Default::default()
        };
        let next = add_date_duration(&d, &date_dur, overflow)?;
        alloc_with_data(vm, "PlainDate", next)
    })?;
    define_method(vm, proto, "subtract", 1, |vm, this, args| {
        let d = get_host::<TemporalPlainDateData>(vm, this, "Temporal.PlainDate")?.clone();
        let dur = to_duration_data(vm, arg(args, 0))?;
        let overflow = parse_overflow(vm, arg(args, 1))?;
        let extra_days = (duration_time_ns(&dur, false) / NS_PER_DAY) as f64;
        let neg = TemporalDurationData {
            years: -dur.years,
            months: -dur.months,
            weeks: -dur.weeks,
            days: -dur.days - extra_days,
            ..Default::default()
        };
        let next = add_date_duration(&d, &neg, overflow)?;
        alloc_with_data(vm, "PlainDate", next)
    })?;
    define_method(vm, proto, "until", 1, |vm, this, args| {
        let a = get_host::<TemporalPlainDateData>(vm, this, "Temporal.PlainDate")?.clone();
        let b = to_plain_date_data(vm, arg(args, 0))?;
        let opts = parse_diff_options(vm, arg(args, 1), "day", "day", 6, 9)?;
        let out = difference_plain_date_rounded(&a, &b, &opts, false)?;
        alloc_with_data(vm, "Duration", out)
    })?;
    define_method(vm, proto, "since", 1, |vm, this, args| {
        let a = get_host::<TemporalPlainDateData>(vm, this, "Temporal.PlainDate")?.clone();
        let b = to_plain_date_data(vm, arg(args, 0))?;
        let opts = parse_diff_options(vm, arg(args, 1), "day", "day", 6, 9)?;
        let out = difference_plain_date_rounded(&a, &b, &opts, true)?;
        alloc_with_data(vm, "Duration", out)
    })?;
    define_method(vm, proto, "equals", 1, |vm, this, args| {
        let a = get_host::<TemporalPlainDateData>(vm, this, "Temporal.PlainDate")?.clone();
        let b = to_plain_date_data(vm, arg(args, 0))?;
        Ok(JsValue::from_bool(
            a.year == b.year && a.month == b.month && a.day == b.day && a.calendar == b.calendar,
        ))
    })?;
    define_method(vm, proto, "toPlainDateTime", 0, |vm, this, args| {
        let date = get_host::<TemporalPlainDateData>(vm, this, "Temporal.PlainDate")?.clone();
        let time = if args.is_empty() || arg(args, 0).is_undefined() {
            TemporalPlainTimeData::default()
        } else {
            to_plain_time_data(vm, arg(args, 0))?
        };
        validate_iso_datetime_ns(ymd_time_to_ns_unchecked(&date, &time)?)?;
        alloc_with_data(
            vm,
            "PlainDateTime",
            TemporalPlainDateTimeData { date, time },
        )
    })?;
    define_method(vm, proto, "toPlainYearMonth", 0, |vm, this, _| {
        let d = get_host::<TemporalPlainDateData>(vm, this, "Temporal.PlainDate")?.clone();
        alloc_with_data(
            vm,
            "PlainYearMonth",
            TemporalPlainYearMonthData {
                year: d.year,
                month: d.month,
                ref_day: 1,
                calendar: d.calendar,
            },
        )
    })?;
    define_method(vm, proto, "toPlainMonthDay", 0, |vm, this, _| {
        let d = get_host::<TemporalPlainDateData>(vm, this, "Temporal.PlainDate")?.clone();
        let md = if let Some(tz) = lunisolar_tz_hours(&d.calendar) {
            let ep = epoch_days_from_ymd(d.year, d.month, d.day);
            let (cal_y, cal_m, cal_d) = epoch_days_to_lunisolar(ep, tz);
            let mc = lunisolar_month_code(cal_y, cal_m, tz);
            lunisolar_month_day_to_ref_data(&d.calendar, tz, &mc, cal_d, "constrain")?
        } else {
            TemporalPlainMonthDayData {
                month: d.month,
                day: d.day,
                ref_year: 1972,
                calendar: d.calendar,
            }
        };
        alloc_with_data(vm, "PlainMonthDay", md)
    })?;
    define_method(vm, proto, "toZonedDateTime", 1, |vm, this, args| {
        let date = get_host::<TemporalPlainDateData>(vm, this, "Temporal.PlainDate")?.clone();
        let a = arg(args, 0);
        let (raw_tz, time) = if let Some(s) = vm.heap.as_str(a) {
            (s.into_owned(), TemporalPlainTimeData::default())
        } else {
            let tz = opt_prop_tz_str(vm, a, "timeZone")?
                .ok_or_else(|| EcmaError::TypeError("timeZone is required".into()))?;
            let pt = vm.get_property(a, "plainTime")?;
            let time = if pt.is_undefined() {
                TemporalPlainTimeData::default()
            } else {
                to_plain_time_data(vm, pt)?
            };
            (tz, time)
        };
        let (tz, off) = canonicalize_tz_id(&raw_tz)?;
        let epoch_ns = ymd_time_to_epoch_ns(&date, &time, off)?;
        alloc_with_data(
            vm,
            "ZonedDateTime",
            TemporalZonedDateTimeData {
                epoch_ns,
                time_zone: tz,
                calendar: date.calendar,
            },
        )
    })?;
    define_method(vm, proto, "toString", 0, |vm, this, args| {
        let d = get_host::<TemporalPlainDateData>(vm, this, "Temporal.PlainDate")?.clone();
        let calendar_name = parse_calendar_name(vm, arg(args, 0))?;
        let out = append_calendar_annotation(format_iso_date(&d), &d.calendar, calendar_name);
        vm.heap.alloc_string(out)
    })?;
    define_method(vm, proto, "toJSON", 0, |vm, this, _| {
        let d = get_host::<TemporalPlainDateData>(vm, this, "Temporal.PlainDate")?;
        let out = append_calendar_annotation(format_iso_date(d), &d.calendar, "auto");
        vm.heap.alloc_string(out)
    })?;
    define_method(vm, proto, "toLocaleString", 0, |vm, this, args| {
        let d = get_host::<TemporalPlainDateData>(vm, this, "Temporal.PlainDate")?.clone();
        temporal_to_locale_string(
            vm,
            this,
            args,
            Some(&d.calendar),
            true,
            Some("timeStyle"),
            || Ok(format_iso_date(&d)),
        )
    })?;
    define_method(vm, proto, "valueOf", 0, value_of_throws)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Temporal.PlainTime
// ---------------------------------------------------------------------------

fn plain_time_ctor(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let t = TemporalPlainTimeData {
        hour: opt_i32(vm, arg(args, 0), 0)? as u8,
        minute: opt_i32(vm, arg(args, 1), 0)? as u8,
        second: opt_i32(vm, arg(args, 2), 0)? as u8,
        millisecond: opt_i32(vm, arg(args, 3), 0)? as u16,
        microsecond: opt_i32(vm, arg(args, 4), 0)? as u16,
        nanosecond: opt_i32(vm, arg(args, 5), 0)? as u16,
    };
    validate_iso_time(&t)?;
    let h = ctor_target::<TemporalPlainTimeData>(vm, this, "PlainTime")?;
    vm.set_host_data(h, Box::new(t))?;
    Ok(JsValue::from_handle(h))
}

fn install_plain_time(vm: &mut Vm, temporal: Handle, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    let cid = register_temporal_ctor(vm, temporal, "PlainTime", 0, proto, plain_time_ctor)?;

    define_static(vm, cid, "from", 1, |vm, _, args| {
        let item = arg(args, 0);
        let opts = arg(args, 1);
        if item
            .as_handle()
            .and_then(|h| vm.host_data::<TemporalPlainTimeData>(h))
            .is_some()
            || vm.heap.as_str(item).is_some()
        {
            let t = to_plain_time_data_with_overflow(vm, item, None)?;
            let _ = parse_overflow(vm, opts)?;
            return alloc_with_data(vm, "PlainTime", t);
        }
        let overflow = parse_overflow(vm, opts)?;
        let t = to_plain_time_data_with_overflow(vm, item, Some(overflow))?;
        alloc_with_data(vm, "PlainTime", t)
    })?;
    define_static(vm, cid, "compare", 2, |vm, _, args| {
        let a = time_to_ns(&to_plain_time_data(vm, arg(args, 0))?);
        let b = time_to_ns(&to_plain_time_data(vm, arg(args, 1))?);
        Ok(JsValue::from_int(a.cmp(&b) as i32))
    })?;

    define_getter(vm, proto, "hour", |vm, t, _| {
        Ok(JsValue::from_int(i32::from(
            get_host::<TemporalPlainTimeData>(vm, t, "Temporal.PlainTime")?.hour,
        )))
    })?;
    define_getter(vm, proto, "minute", |vm, t, _| {
        Ok(JsValue::from_int(i32::from(
            get_host::<TemporalPlainTimeData>(vm, t, "Temporal.PlainTime")?.minute,
        )))
    })?;
    define_getter(vm, proto, "second", |vm, t, _| {
        Ok(JsValue::from_int(i32::from(
            get_host::<TemporalPlainTimeData>(vm, t, "Temporal.PlainTime")?.second,
        )))
    })?;
    define_getter(vm, proto, "millisecond", |vm, t, _| {
        Ok(JsValue::from_int(i32::from(
            get_host::<TemporalPlainTimeData>(vm, t, "Temporal.PlainTime")?.millisecond,
        )))
    })?;
    define_getter(vm, proto, "microsecond", |vm, t, _| {
        Ok(JsValue::from_int(i32::from(
            get_host::<TemporalPlainTimeData>(vm, t, "Temporal.PlainTime")?.microsecond,
        )))
    })?;
    define_getter(vm, proto, "nanosecond", |vm, t, _| {
        Ok(JsValue::from_int(i32::from(
            get_host::<TemporalPlainTimeData>(vm, t, "Temporal.PlainTime")?.nanosecond,
        )))
    })?;

    define_method(vm, proto, "with", 1, |vm, this, args| {
        let t = *get_host::<TemporalPlainTimeData>(vm, this, "Temporal.PlainTime")?;
        let like = arg(args, 0);
        if !is_js_object(like) {
            return Err(EcmaError::TypeError(
                "PlainTime.with argument must be an object".into(),
            ));
        }
        reject_temporal_like_calendar_tz(vm, like)?;
        let h_opt = opt_prop_f64(vm, like, "hour")?;
        let us_opt = opt_prop_f64(vm, like, "microsecond")?;
        let ms_opt = opt_prop_f64(vm, like, "millisecond")?;
        let min_opt = opt_prop_f64(vm, like, "minute")?;
        let ns_opt = opt_prop_f64(vm, like, "nanosecond")?;
        let sec_opt = opt_prop_f64(vm, like, "second")?;
        if h_opt.is_none()
            && min_opt.is_none()
            && sec_opt.is_none()
            && ms_opt.is_none()
            && us_opt.is_none()
            && ns_opt.is_none()
        {
            return Err(EcmaError::TypeError(
                "PlainTime.with requires at least one time property".into(),
            ));
        }
        let overflow = parse_overflow(vm, arg(args, 1))?;
        let hour = h_opt.map_or(i64::from(t.hour), |v| v.trunc() as i64);
        let minute = min_opt.map_or(i64::from(t.minute), |v| v.trunc() as i64);
        let second = sec_opt.map_or(i64::from(t.second), |v| v.trunc() as i64);
        let millisecond = ms_opt.map_or(i64::from(t.millisecond), |v| v.trunc() as i64);
        let microsecond = us_opt.map_or(i64::from(t.microsecond), |v| v.trunc() as i64);
        let nanosecond = ns_opt.map_or(i64::from(t.nanosecond), |v| v.trunc() as i64);
        let next = if overflow == "reject" {
            if !(0..=23).contains(&hour)
                || !(0..=59).contains(&minute)
                || !(0..=59).contains(&second)
                || !(0..=999).contains(&millisecond)
                || !(0..=999).contains(&microsecond)
                || !(0..=999).contains(&nanosecond)
            {
                return Err(EcmaError::RangeError("Time field out of range".into()));
            }
            TemporalPlainTimeData {
                hour: hour as u8,
                minute: minute as u8,
                second: second as u8,
                millisecond: millisecond as u16,
                microsecond: microsecond as u16,
                nanosecond: nanosecond as u16,
            }
        } else {
            TemporalPlainTimeData {
                hour: hour.clamp(0, 23) as u8,
                minute: minute.clamp(0, 59) as u8,
                second: second.clamp(0, 59) as u8,
                millisecond: millisecond.clamp(0, 999) as u16,
                microsecond: microsecond.clamp(0, 999) as u16,
                nanosecond: nanosecond.clamp(0, 999) as u16,
            }
        };
        alloc_with_data(vm, "PlainTime", next)
    })?;
    define_method(vm, proto, "add", 1, |vm, this, args| {
        let t = *get_host::<TemporalPlainTimeData>(vm, this, "Temporal.PlainTime")?;
        let dur = to_duration_data(vm, arg(args, 0))?;
        let next = ns_to_time(time_to_ns(&t) + duration_time_ns(&dur, false));
        alloc_with_data(vm, "PlainTime", next)
    })?;
    define_method(vm, proto, "subtract", 1, |vm, this, args| {
        let t = *get_host::<TemporalPlainTimeData>(vm, this, "Temporal.PlainTime")?;
        let dur = to_duration_data(vm, arg(args, 0))?;
        let next = ns_to_time(time_to_ns(&t) - duration_time_ns(&dur, false));
        alloc_with_data(vm, "PlainTime", next)
    })?;
    define_method(vm, proto, "until", 1, |vm, this, args| {
        let a = time_to_ns(get_host::<TemporalPlainTimeData>(
            vm,
            this,
            "Temporal.PlainTime",
        )?);
        let b = time_to_ns(&to_plain_time_data(vm, arg(args, 0))?);
        let opts = parse_diff_options(vm, arg(args, 1), "hour", "nanosecond", 0, 5)?;
        let smallest_ns = unit_to_ns(opts.smallest_unit)
            .ok_or_else(|| EcmaError::RangeError("Invalid smallestUnit".into()))?;
        let largest_ns = unit_to_ns(opts.largest_unit)
            .ok_or_else(|| EcmaError::RangeError("Invalid largestUnit".into()))?;
        let inc = smallest_ns
            .checked_mul(opts.rounding_increment)
            .ok_or_else(|| EcmaError::RangeError("roundingIncrement overflow".into()))?;
        let diff = round_i128_mode(b - a, inc, opts.rounding_mode);
        alloc_with_data(vm, "Duration", balance_duration_from_ns(diff, largest_ns))
    })?;
    define_method(vm, proto, "since", 1, |vm, this, args| {
        let a = time_to_ns(get_host::<TemporalPlainTimeData>(
            vm,
            this,
            "Temporal.PlainTime",
        )?);
        let b = time_to_ns(&to_plain_time_data(vm, arg(args, 0))?);
        let opts = parse_diff_options(vm, arg(args, 1), "hour", "nanosecond", 0, 5)?;
        let smallest_ns = unit_to_ns(opts.smallest_unit)
            .ok_or_else(|| EcmaError::RangeError("Invalid smallestUnit".into()))?;
        let largest_ns = unit_to_ns(opts.largest_unit)
            .ok_or_else(|| EcmaError::RangeError("Invalid largestUnit".into()))?;
        let inc = smallest_ns
            .checked_mul(opts.rounding_increment)
            .ok_or_else(|| EcmaError::RangeError("roundingIncrement overflow".into()))?;
        let diff = round_i128_mode(a - b, inc, opts.rounding_mode);
        alloc_with_data(vm, "Duration", balance_duration_from_ns(diff, largest_ns))
    })?;
    define_method(vm, proto, "round", 1, |vm, this, args| {
        let t = *get_host::<TemporalPlainTimeData>(vm, this, "Temporal.PlainTime")?;
        let (smallest, _, r_inc, r_mode) = parse_round_options(vm, arg(args, 0))?;
        let unit =
            smallest.ok_or_else(|| EcmaError::RangeError("smallestUnit is required".into()))?;
        let unit_ns = unit_to_ns(&unit)
            .ok_or_else(|| EcmaError::RangeError(format!("Invalid unit: {unit}")))?;
        if unit_ns >= NS_PER_DAY {
            return Err(EcmaError::RangeError(
                "Invalid unit for PlainTime.round".into(),
            ));
        }
        if let Some((canon_unit, _)) = unit_rank(&unit) {
            validate_duration_rounding_increment(r_inc, canon_unit)?;
        }
        let inc = unit_ns
            .checked_mul(r_inc)
            .ok_or_else(|| EcmaError::RangeError("roundingIncrement overflow".into()))?;
        alloc_with_data(
            vm,
            "PlainTime",
            ns_to_time(round_i128_mode(time_to_ns(&t), inc, r_mode)),
        )
    })?;
    define_method(vm, proto, "equals", 1, |vm, this, args| {
        let a = time_to_ns(get_host::<TemporalPlainTimeData>(
            vm,
            this,
            "Temporal.PlainTime",
        )?);
        let b = time_to_ns(&to_plain_time_data(vm, arg(args, 0))?);
        Ok(JsValue::from_bool(a == b))
    })?;
    define_method(vm, proto, "toString", 0, |vm, this, args| {
        let t = *get_host::<TemporalPlainTimeData>(vm, this, "Temporal.PlainTime")?;
        let opts = parse_to_string_options(vm, arg(args, 0))?;
        let rounded = round_i128_mode(
            time_to_ns(&t),
            opts.rounding_increment_ns,
            opts.rounding_mode,
        );
        let rt = ns_to_time(rounded);
        vm.heap
            .alloc_string(format_iso_time_with_precision(&rt, opts.precision))
    })?;
    define_method(vm, proto, "toJSON", 0, |vm, this, _| {
        let t = get_host::<TemporalPlainTimeData>(vm, this, "Temporal.PlainTime")?;
        vm.heap.alloc_string(format_iso_time(t))
    })?;
    define_method(vm, proto, "toLocaleString", 0, |vm, this, args| {
        let t = *get_host::<TemporalPlainTimeData>(vm, this, "Temporal.PlainTime")?;
        temporal_to_locale_string(vm, this, args, None, true, Some("dateStyle"), || {
            Ok(format_iso_time(&t))
        })
    })?;
    define_method(vm, proto, "valueOf", 0, value_of_throws)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Temporal.PlainDateTime
// ---------------------------------------------------------------------------

fn plain_date_time_ctor(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let year = to_integer_with_truncation_i32(vm, arg(args, 0))?;
    let month = to_integer_with_truncation_i32(vm, arg(args, 1))? as u8;
    let day = to_integer_with_truncation_i32(vm, arg(args, 2))? as u8;
    let time = TemporalPlainTimeData {
        hour: opt_i32(vm, arg(args, 3), 0)? as u8,
        minute: opt_i32(vm, arg(args, 4), 0)? as u8,
        second: opt_i32(vm, arg(args, 5), 0)? as u8,
        millisecond: opt_i32(vm, arg(args, 6), 0)? as u16,
        microsecond: opt_i32(vm, arg(args, 7), 0)? as u16,
        nanosecond: opt_i32(vm, arg(args, 8), 0)? as u16,
    };
    let calendar = to_calendar_id_arg(vm, arg(args, 9))?;
    validate_iso_date(year, month, day)?;
    validate_iso_time(&time)?;
    let date = TemporalPlainDateData {
        year,
        month,
        day,
        calendar,
    };
    validate_iso_datetime_ns(ymd_time_to_ns_unchecked(&date, &time)?)?;
    let h = ctor_target::<TemporalPlainDateTimeData>(vm, this, "PlainDateTime")?;
    vm.set_host_data(h, Box::new(TemporalPlainDateTimeData { date, time }))?;
    Ok(JsValue::from_handle(h))
}

fn install_plain_date_time(vm: &mut Vm, temporal: Handle, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    let cid = register_temporal_ctor(
        vm,
        temporal,
        "PlainDateTime",
        3,
        proto,
        plain_date_time_ctor,
    )?;

    define_static(vm, cid, "from", 1, |vm, _, args| {
        let opts = arg(args, 1);
        let item = arg(args, 0);
        let dt = if vm.heap.as_str(item).is_some() {
            let parsed = to_plain_date_time_data_with_overflow(vm, item, "constrain")?;
            let _ = parse_overflow(vm, opts)?;
            parsed
        } else if !is_js_object(item) {
            return Err(EcmaError::TypeError("Invalid PlainDateTime value".into()));
        } else {
            let is_slot = item.as_handle().is_some_and(|h| {
                vm.host_data::<TemporalPlainDateTimeData>(h).is_some()
                    || vm.host_data::<TemporalPlainDateData>(h).is_some()
                    || vm.host_data::<TemporalZonedDateTimeData>(h).is_some()
            });
            if is_slot {
                let _ = parse_overflow(vm, opts)?;
                to_plain_date_time_data(vm, item)?
            } else {
                let fields = read_plain_date_time_fields(vm, item)?;
                let overflow = parse_overflow(vm, opts)?;
                finalize_plain_date_time_fields(fields, overflow)?
            }
        };
        alloc_with_data(vm, "PlainDateTime", dt)
    })?;
    define_static(vm, cid, "compare", 2, |vm, _, args| {
        let a = to_plain_date_time_data(vm, arg(args, 0))?;
        let b = to_plain_date_time_data(vm, arg(args, 1))?;
        let da = epoch_days_from_ymd(a.date.year, a.date.month, a.date.day);
        let db = epoch_days_from_ymd(b.date.year, b.date.month, b.date.day);
        let ord = da
            .cmp(&db)
            .then_with(|| time_to_ns(&a.time).cmp(&time_to_ns(&b.time)));
        Ok(JsValue::from_int(ord as i32))
    })?;

    define_getter(vm, proto, "calendarId", |vm, t, _| {
        let c = get_host::<TemporalPlainDateTimeData>(vm, t, "Temporal.PlainDateTime")?
            .date
            .calendar
            .clone();
        vm.heap.alloc_string(c)
    })?;
    define_getter(vm, proto, "era", |vm, t, _| {
        let d = &get_host::<TemporalPlainDateTimeData>(vm, t, "Temporal.PlainDateTime")?.date;
        match calendar_era_and_year(&d.calendar, d.year, d.month, d.day) {
            Some((era, _)) => vm.heap.alloc_string(era),
            None => Ok(JsValue::undefined()),
        }
    })?;
    define_getter(vm, proto, "eraYear", |vm, t, _| {
        let d = &get_host::<TemporalPlainDateTimeData>(vm, t, "Temporal.PlainDateTime")?.date;
        match calendar_era_and_year(&d.calendar, d.year, d.month, d.day) {
            Some((_, ey)) => Ok(JsValue::from_int(ey)),
            None => Ok(JsValue::undefined()),
        }
    })?;
    define_getter(vm, proto, "year", |vm, t, _| {
        let d = &get_host::<TemporalPlainDateTimeData>(vm, t, "Temporal.PlainDateTime")?.date;
        let (cy, _, _) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_int(cy))
    })?;
    define_getter(vm, proto, "month", |vm, t, _| {
        let d = &get_host::<TemporalPlainDateTimeData>(vm, t, "Temporal.PlainDateTime")?.date;
        let (_, cm, _) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_int(i32::from(cm)))
    })?;
    define_getter(vm, proto, "monthCode", |vm, t, _| {
        let d = &get_host::<TemporalPlainDateTimeData>(vm, t, "Temporal.PlainDateTime")?.date;
        let (cy, cm, _) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        vm.heap.alloc_string(cal_month_code(&d.calendar, cy, cm))
    })?;
    define_getter(vm, proto, "day", |vm, t, _| {
        let d = &get_host::<TemporalPlainDateTimeData>(vm, t, "Temporal.PlainDateTime")?.date;
        let (_, _, cd) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_int(i32::from(cd)))
    })?;
    define_getter(vm, proto, "hour", |vm, t, _| {
        Ok(JsValue::from_int(i32::from(
            get_host::<TemporalPlainDateTimeData>(vm, t, "Temporal.PlainDateTime")?
                .time
                .hour,
        )))
    })?;
    define_getter(vm, proto, "minute", |vm, t, _| {
        Ok(JsValue::from_int(i32::from(
            get_host::<TemporalPlainDateTimeData>(vm, t, "Temporal.PlainDateTime")?
                .time
                .minute,
        )))
    })?;
    define_getter(vm, proto, "second", |vm, t, _| {
        Ok(JsValue::from_int(i32::from(
            get_host::<TemporalPlainDateTimeData>(vm, t, "Temporal.PlainDateTime")?
                .time
                .second,
        )))
    })?;
    define_getter(vm, proto, "millisecond", |vm, t, _| {
        Ok(JsValue::from_int(i32::from(
            get_host::<TemporalPlainDateTimeData>(vm, t, "Temporal.PlainDateTime")?
                .time
                .millisecond,
        )))
    })?;
    define_getter(vm, proto, "microsecond", |vm, t, _| {
        Ok(JsValue::from_int(i32::from(
            get_host::<TemporalPlainDateTimeData>(vm, t, "Temporal.PlainDateTime")?
                .time
                .microsecond,
        )))
    })?;
    define_getter(vm, proto, "nanosecond", |vm, t, _| {
        Ok(JsValue::from_int(i32::from(
            get_host::<TemporalPlainDateTimeData>(vm, t, "Temporal.PlainDateTime")?
                .time
                .nanosecond,
        )))
    })?;
    define_getter(vm, proto, "dayOfWeek", |vm, t, _| {
        let d = &get_host::<TemporalPlainDateTimeData>(vm, t, "Temporal.PlainDateTime")?.date;
        Ok(JsValue::from_int(i32::from(day_of_week(
            d.year, d.month, d.day,
        ))))
    })?;
    define_getter(vm, proto, "dayOfYear", |vm, t, _| {
        let d = &get_host::<TemporalPlainDateTimeData>(vm, t, "Temporal.PlainDateTime")?.date;
        let (cy, cm, cd) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_int(i32::from(cal_day_of_year(
            &d.calendar,
            cy,
            cm,
            cd,
        ))))
    })?;
    define_getter(vm, proto, "weekOfYear", |vm, t, _| {
        let d = &get_host::<TemporalPlainDateTimeData>(vm, t, "Temporal.PlainDateTime")?.date;
        if d.calendar != ISO_CALENDAR {
            return Ok(JsValue::undefined());
        }
        Ok(JsValue::from_int(i32::from(
            iso_week_of_year(d.year, d.month, d.day).0,
        )))
    })?;
    define_getter(vm, proto, "yearOfWeek", |vm, t, _| {
        let d = &get_host::<TemporalPlainDateTimeData>(vm, t, "Temporal.PlainDateTime")?.date;
        if d.calendar != ISO_CALENDAR {
            return Ok(JsValue::undefined());
        }
        Ok(JsValue::from_int(
            iso_week_of_year(d.year, d.month, d.day).1,
        ))
    })?;
    define_getter(vm, proto, "daysInWeek", |vm, t, _| {
        let _ = get_host::<TemporalPlainDateTimeData>(vm, t, "Temporal.PlainDateTime")?;
        Ok(JsValue::from_int(7))
    })?;
    define_getter(vm, proto, "daysInMonth", |vm, t, _| {
        let d = &get_host::<TemporalPlainDateTimeData>(vm, t, "Temporal.PlainDateTime")?.date;
        let (cy, cm, _) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_int(i32::from(cal_days_in_month(
            &d.calendar,
            cy,
            cm,
        ))))
    })?;
    define_getter(vm, proto, "daysInYear", |vm, t, _| {
        let d = &get_host::<TemporalPlainDateTimeData>(vm, t, "Temporal.PlainDateTime")?.date;
        let (cy, _, _) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_int(i32::from(cal_days_in_year(
            &d.calendar,
            cy,
        ))))
    })?;
    define_getter(vm, proto, "monthsInYear", |vm, t, _| {
        let d = &get_host::<TemporalPlainDateTimeData>(vm, t, "Temporal.PlainDateTime")?.date;
        let (cy, _, _) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_int(i32::from(cal_months_in_year(
            &d.calendar,
            cy,
        ))))
    })?;
    define_getter(vm, proto, "inLeapYear", |vm, t, _| {
        let d = &get_host::<TemporalPlainDateTimeData>(vm, t, "Temporal.PlainDateTime")?.date;
        let (cy, _, _) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_bool(cal_is_leap_year(&d.calendar, cy)))
    })?;

    define_method(vm, proto, "with", 1, |vm, this, args| {
        let mut dt =
            get_host::<TemporalPlainDateTimeData>(vm, this, "Temporal.PlainDateTime")?.clone();
        let like = arg(args, 0);
        if !is_js_object(like) {
            return Err(EcmaError::TypeError(
                "PlainDateTime.prototype.with requires an object argument".into(),
            ));
        }
        reject_temporal_like_calendar_tz(vm, like)?;
        let opts = arg(args, 1);
        let bad_opts = !opts.is_undefined() && !is_js_object(opts);
        let overflow = if bad_opts {
            "constrain"
        } else {
            parse_overflow(vm, opts)?
        };
        let mut any_defined = false;
        if is_arithmetic_calendar(&dt.date.calendar) {
            let (mut cy, mut cm, mut cd) =
                iso_to_cal_ymd(&dt.date.calendar, dt.date.year, dt.date.month, dt.date.day);
            let orig_cy = cy;
            let year_opt = opt_prop_f64(vm, like, "year")?;
            if year_opt.is_some() {
                any_defined = true;
            }
            let mut era_year_resolved: Option<i32> = None;
            let mut invalid_lunisolar_era = false;
            if lunisolar_tz_hours(&dt.date.calendar).is_none() {
                let era_opt = opt_prop_str(vm, like, "era")?;
                let era_year_val = vm.get_property(like, "eraYear")?;
                match (era_opt, era_year_val.is_undefined()) {
                    (Some(era), false) => {
                        let ey = req_i32(vm, era_year_val)?;
                        era_year_resolved = Some(cal_year_from_era(&dt.date.calendar, &era, ey)?);
                    }
                    (Some(_), true) | (None, false) => {
                        return Err(EcmaError::TypeError(
                            "era and eraYear must both be provided".into(),
                        ));
                    }
                    (None, true) => {}
                }
            } else {
                let era_opt = opt_prop_str(vm, like, "era")?;
                let era_year_val = vm.get_property(like, "eraYear")?;
                if era_opt.is_some() || !era_year_val.is_undefined() {
                    invalid_lunisolar_era = true;
                }
            }
            if let Some(v) = year_opt {
                let yi = v.trunc() as i32;
                if let Some(ey) = era_year_resolved
                    && ey != yi
                {
                    return Err(EcmaError::RangeError(format!(
                        "year ({yi}) does not match era/eraYear"
                    )));
                }
                cy = yi;
            } else if let Some(ey) = era_year_resolved {
                cy = ey;
            }
            let month_opt = opt_prop_f64(vm, like, "month")?;
            let mc_opt = opt_prop_month_code(vm, like)?;
            if invalid_lunisolar_era
                && year_opt.is_none()
                && month_opt.is_none()
                && mc_opt.is_none()
            {
                let day_present = opt_prop_f64(vm, like, "day")?.is_some();
                if !day_present {
                    return Err(EcmaError::TypeError(
                        "era and eraYear are invalid for this calendar".into(),
                    ));
                }
            }
            let max_m = i32::from(cal_months_in_year(&dt.date.calendar, cy));
            match (month_opt, mc_opt.as_deref()) {
                (Some(v), Some(mc)) => {
                    let mi = v.trunc() as i32;
                    if mi < 1 || (mi > max_m && overflow == "reject") {
                        return Err(EcmaError::RangeError(format!("Invalid month: {mi}")));
                    }
                    let mc_m =
                        parse_month_code_for_calendar(mc, &dt.date.calendar, Some(cy), overflow)?;
                    if mi as u8 != mc_m {
                        return Err(EcmaError::RangeError(format!(
                            "month ({mi}) and monthCode ({mc}) do not match"
                        )));
                    }
                    cm = mi.min(max_m) as u8;
                }
                (Some(v), None) => {
                    let mi = v.trunc() as i32;
                    if mi < 1 || (mi > max_m && overflow == "reject") {
                        return Err(EcmaError::RangeError(format!("Invalid month: {mi}")));
                    }
                    cm = mi.min(max_m) as u8;
                }
                (None, Some(mc)) => {
                    cm = parse_month_code_for_calendar(mc, &dt.date.calendar, Some(cy), overflow)?;
                }
                (None, None) => {
                    if cy != orig_cy {
                        let orig_mc = cal_month_code(&dt.date.calendar, orig_cy, cm);
                        cm = parse_month_code_for_calendar(
                            &orig_mc,
                            &dt.date.calendar,
                            Some(cy),
                            overflow,
                        )?;
                    }
                }
            }
            if let Some(ey) = era_year_resolved {
                let _ = ey;
                any_defined = true;
            }
            if month_opt.is_some() || mc_opt.is_some() {
                any_defined = true;
            }
            if let Some(v) = opt_prop_f64(vm, like, "day")? {
                any_defined = true;
                let di = v.trunc() as i32;
                if di < 1 {
                    return Err(EcmaError::RangeError(format!("Invalid day: {di}")));
                }
                cd = di.min(255) as u8;
            }
            let max_d = cal_days_in_month(&dt.date.calendar, cy, cm);
            if cd > max_d {
                if overflow == "reject" {
                    return Err(EcmaError::RangeError(format!("Invalid day: {cd}")));
                }
                cd = max_d;
            }
            let (y, m, day) = cal_to_iso_ymd(&dt.date.calendar, cy, cm, cd);
            validate_iso_date(y, m, day)?;
            dt.date.year = y;
            dt.date.month = m;
            dt.date.day = day;
        } else {
            let year_opt = opt_prop_f64(vm, like, "year")?;
            if year_opt.is_some() {
                any_defined = true;
            }
            if dt.date.calendar != ISO_CALENDAR {
                let era_opt = opt_prop_str(vm, like, "era")?;
                let era_year_val = vm.get_property(like, "eraYear")?;
                let era_resolved = match (era_opt, era_year_val.is_undefined()) {
                    (Some(era), false) => {
                        any_defined = true;
                        let ey = req_i32(vm, era_year_val)?;
                        Some(iso_year_from_era(&dt.date.calendar, &era, ey)?)
                    }
                    (Some(_), true) | (None, false) => {
                        return Err(EcmaError::TypeError(
                            "era and eraYear must both be provided".into(),
                        ));
                    }
                    (None, true) => None,
                };
                if let Some(v) = year_opt {
                    let yi = iso_year_from_calendar_year(&dt.date.calendar, v.trunc() as i32);
                    if let Some(ey) = era_resolved
                        && ey != yi
                    {
                        return Err(EcmaError::RangeError(format!(
                            "year ({}) does not match era/eraYear",
                            v.trunc() as i32
                        )));
                    }
                    dt.date.year = yi;
                } else if let Some(ey) = era_resolved {
                    dt.date.year = ey;
                }
            } else if let Some(v) = year_opt {
                dt.date.year = v.trunc() as i32;
            }
            let month_opt = opt_prop_f64(vm, like, "month")?;
            let mc_opt = opt_prop_month_code(vm, like)?;
            let max_m = i32::from(cal_months_in_year(&dt.date.calendar, dt.date.year));
            match (month_opt, mc_opt.as_deref()) {
                (Some(v), Some(mc)) => {
                    let mi = v.trunc() as i32;
                    if mi < 1 || (mi > max_m && overflow == "reject") {
                        return Err(EcmaError::RangeError(format!("Invalid month: {mi}")));
                    }
                    let mc_m = parse_month_code_for_calendar(
                        mc,
                        &dt.date.calendar,
                        Some(dt.date.year),
                        overflow,
                    )?;
                    if mi as u8 != mc_m {
                        return Err(EcmaError::RangeError(format!(
                            "month ({mi}) and monthCode ({mc}) do not match"
                        )));
                    }
                    dt.date.month = mi.min(max_m) as u8;
                }
                (Some(v), None) => {
                    let mi = v.trunc() as i32;
                    if mi < 1 || (mi > max_m && overflow == "reject") {
                        return Err(EcmaError::RangeError(format!("Invalid month: {mi}")));
                    }
                    dt.date.month = mi.min(max_m) as u8;
                }
                (None, Some(mc)) => {
                    dt.date.month = parse_month_code_for_calendar(
                        mc,
                        &dt.date.calendar,
                        Some(dt.date.year),
                        overflow,
                    )?;
                }
                (None, None) => {}
            }
            if month_opt.is_some() || mc_opt.is_some() {
                any_defined = true;
            }
            if let Some(v) = opt_prop_f64(vm, like, "day")? {
                any_defined = true;
                let di = v.trunc() as i32;
                if di < 1 {
                    return Err(EcmaError::RangeError(format!("Invalid day: {di}")));
                }
                dt.date.day = di.min(255) as u8;
            }
            let max_d = days_in_month(dt.date.year, dt.date.month);
            if dt.date.day > max_d {
                if overflow == "reject" {
                    return Err(EcmaError::RangeError(format!(
                        "Invalid day: {}",
                        dt.date.day
                    )));
                }
                dt.date.day = max_d;
            }
        }
        let clamp_time = |name: &str, v: f64, max: i32| -> EcmaResult<i32> {
            let i = v.trunc() as i32;
            if i < 0 {
                return Err(EcmaError::RangeError(format!("Invalid {name}: {i}")));
            }
            if i > max {
                if overflow == "reject" {
                    return Err(EcmaError::RangeError(format!("Invalid {name}: {i}")));
                }
                return Ok(max);
            }
            Ok(i)
        };
        if let Some(v) = opt_prop_f64(vm, like, "hour")? {
            any_defined = true;
            dt.time.hour = clamp_time("hour", v, 23)? as u8;
        }
        if let Some(v) = opt_prop_f64(vm, like, "minute")? {
            any_defined = true;
            dt.time.minute = clamp_time("minute", v, 59)? as u8;
        }
        if let Some(v) = opt_prop_f64(vm, like, "second")? {
            any_defined = true;
            dt.time.second = clamp_time("second", v, 59)? as u8;
        }
        if let Some(v) = opt_prop_f64(vm, like, "millisecond")? {
            any_defined = true;
            dt.time.millisecond = clamp_time("millisecond", v, 999)? as u16;
        }
        if let Some(v) = opt_prop_f64(vm, like, "microsecond")? {
            any_defined = true;
            dt.time.microsecond = clamp_time("microsecond", v, 999)? as u16;
        }
        if let Some(v) = opt_prop_f64(vm, like, "nanosecond")? {
            any_defined = true;
            dt.time.nanosecond = clamp_time("nanosecond", v, 999)? as u16;
        }
        if !any_defined {
            return Err(EcmaError::TypeError(
                "PlainDateTime.prototype.with requires at least one recognized property".into(),
            ));
        }
        validate_iso_date(dt.date.year, dt.date.month, dt.date.day)?;
        validate_iso_time(&dt.time)?;
        validate_iso_datetime_ns(ymd_time_to_ns_unchecked(&dt.date, &dt.time)?)?;
        if bad_opts {
            ensure_options_object(opts)?;
        }
        alloc_with_data(vm, "PlainDateTime", dt)
    })?;
    define_method(vm, proto, "withPlainTime", 0, |vm, this, args| {
        let mut dt =
            get_host::<TemporalPlainDateTimeData>(vm, this, "Temporal.PlainDateTime")?.clone();
        dt.time = if args.is_empty() || arg(args, 0).is_undefined() {
            TemporalPlainTimeData::default()
        } else {
            to_plain_time_data(vm, arg(args, 0))?
        };
        validate_iso_datetime_ns(ymd_time_to_ns_unchecked(&dt.date, &dt.time)?)?;
        alloc_with_data(vm, "PlainDateTime", dt)
    })?;
    define_method(vm, proto, "withCalendar", 1, |vm, this, args| {
        let mut dt =
            get_host::<TemporalPlainDateTimeData>(vm, this, "Temporal.PlainDateTime")?.clone();
        dt.date.calendar = to_calendar_arg(vm, arg(args, 0))?;
        alloc_with_data(vm, "PlainDateTime", dt)
    })?;
    define_method(vm, proto, "add", 1, |vm, this, args| {
        let dt = get_host::<TemporalPlainDateTimeData>(vm, this, "Temporal.PlainDateTime")?.clone();
        let dur = to_duration_data(vm, arg(args, 0))?;
        let overflow = parse_overflow(vm, arg(args, 1))?;
        let d_added = add_date_duration(&dt.date, &dur, overflow)?;
        let ns = ymd_time_to_ns_unchecked(&d_added, &dt.time)?
            .checked_add(duration_time_ns(&dur, false))
            .ok_or_else(|| EcmaError::RangeError("DateTime nanoseconds overflow".into()))?;
        validate_iso_datetime_ns(ns)?;
        let (date, time) = epoch_ns_to_date_time(ns, 0, &dt.date.calendar);
        alloc_with_data(
            vm,
            "PlainDateTime",
            TemporalPlainDateTimeData { date, time },
        )
    })?;
    define_method(vm, proto, "subtract", 1, |vm, this, args| {
        let dt = get_host::<TemporalPlainDateTimeData>(vm, this, "Temporal.PlainDateTime")?.clone();
        let dur = to_duration_data(vm, arg(args, 0))?;
        let overflow = parse_overflow(vm, arg(args, 1))?;
        let neg = TemporalDurationData {
            years: -dur.years,
            months: -dur.months,
            weeks: -dur.weeks,
            days: -dur.days,
            ..Default::default()
        };
        let d_sub = add_date_duration(&dt.date, &neg, overflow)?;
        let ns = ymd_time_to_ns_unchecked(&d_sub, &dt.time)?
            .checked_sub(duration_time_ns(&dur, false))
            .ok_or_else(|| EcmaError::RangeError("DateTime nanoseconds overflow".into()))?;
        validate_iso_datetime_ns(ns)?;
        let (date, time) = epoch_ns_to_date_time(ns, 0, &dt.date.calendar);
        alloc_with_data(
            vm,
            "PlainDateTime",
            TemporalPlainDateTimeData { date, time },
        )
    })?;
    define_method(vm, proto, "until", 1, |vm, this, args| {
        let a = get_host::<TemporalPlainDateTimeData>(vm, this, "Temporal.PlainDateTime")?.clone();
        let b = to_plain_date_time_data(vm, arg(args, 0))?;
        if a.date.calendar != b.date.calendar {
            return Err(EcmaError::RangeError(format!(
                "Cannot compute difference between calendars {} and {}",
                a.date.calendar, b.date.calendar
            )));
        }
        let opts = parse_diff_options(vm, arg(args, 1), "day", "nanosecond", 0, 9)?;
        let mut diff = ymd_time_to_ns_unchecked(&b.date, &b.time)?
            - ymd_time_to_ns_unchecked(&a.date, &a.time)?;
        if let Some(smallest_ns) = unit_to_ns(opts.smallest_unit) {
            let inc = smallest_ns
                .checked_mul(opts.rounding_increment)
                .ok_or_else(|| EcmaError::RangeError("roundingIncrement overflow".into()))?;
            diff = round_i128_mode(diff, inc, opts.rounding_mode);
        }
        if matches!(opts.largest_unit, "year" | "month" | "week") {
            let (eff_b_date, eff_b_time) = if unit_to_ns(opts.smallest_unit).is_some() {
                let eff_ns = ymd_time_to_ns_unchecked(&a.date, &a.time)? + diff;
                let (d, t) = epoch_ns_to_date_time(eff_ns, 0, &b.date.calendar);
                (d, t)
            } else {
                (b.date, b.time)
            };
            let out = difference_date_time_rounded(
                &a.date,
                &a.time,
                &eff_b_date,
                &eff_b_time,
                &opts,
                false,
            )?;
            return alloc_with_data(vm, "Duration", out);
        }
        let largest_ns = unit_to_ns(opts.largest_unit).unwrap_or(NS_PER_DAY);
        alloc_with_data(vm, "Duration", balance_duration_from_ns(diff, largest_ns))
    })?;
    define_method(vm, proto, "since", 1, |vm, this, args| {
        let a = get_host::<TemporalPlainDateTimeData>(vm, this, "Temporal.PlainDateTime")?.clone();
        let b = to_plain_date_time_data(vm, arg(args, 0))?;
        if a.date.calendar != b.date.calendar {
            return Err(EcmaError::RangeError(format!(
                "Cannot compute difference between calendars {} and {}",
                a.date.calendar, b.date.calendar
            )));
        }
        let opts = parse_diff_options(vm, arg(args, 1), "day", "nanosecond", 0, 9)?;
        let mut diff = ymd_time_to_ns_unchecked(&a.date, &a.time)?
            - ymd_time_to_ns_unchecked(&b.date, &b.time)?;
        if let Some(smallest_ns) = unit_to_ns(opts.smallest_unit) {
            let inc = smallest_ns
                .checked_mul(opts.rounding_increment)
                .ok_or_else(|| EcmaError::RangeError("roundingIncrement overflow".into()))?;
            diff = round_i128_mode(diff, inc, opts.rounding_mode);
        }
        if matches!(opts.largest_unit, "year" | "month" | "week") {
            let (eff_b_date, eff_b_time) = if unit_to_ns(opts.smallest_unit).is_some() {
                let eff_ns = ymd_time_to_ns_unchecked(&a.date, &a.time)? - diff;
                let (d, t) = epoch_ns_to_date_time(eff_ns, 0, &b.date.calendar);
                (d, t)
            } else {
                (b.date, b.time)
            };
            let out = difference_date_time_rounded(
                &a.date,
                &a.time,
                &eff_b_date,
                &eff_b_time,
                &opts,
                true,
            )?;
            return alloc_with_data(vm, "Duration", out);
        }
        let largest_ns = unit_to_ns(opts.largest_unit).unwrap_or(NS_PER_DAY);
        alloc_with_data(vm, "Duration", balance_duration_from_ns(diff, largest_ns))
    })?;
    define_method(vm, proto, "round", 1, |vm, this, args| {
        let dt = get_host::<TemporalPlainDateTimeData>(vm, this, "Temporal.PlainDateTime")?.clone();
        let (smallest, _, r_inc, r_mode) = parse_round_options(vm, arg(args, 0))?;
        let unit =
            smallest.ok_or_else(|| EcmaError::RangeError("smallestUnit is required".into()))?;
        let unit_ns = unit_to_ns(&unit)
            .ok_or_else(|| EcmaError::RangeError(format!("Invalid unit: {unit}")))?;
        if let Some((canon_unit, _)) = unit_rank(&unit) {
            if canon_unit == "day" && r_inc != 1 {
                return Err(EcmaError::RangeError(format!(
                    "roundingIncrement {r_inc} is invalid for smallestUnit day"
                )));
            }
            validate_duration_rounding_increment(r_inc, canon_unit)?;
        }
        let inc = unit_ns
            .checked_mul(r_inc)
            .ok_or_else(|| EcmaError::RangeError("roundingIncrement overflow".into()))?;
        let tod = time_to_ns(&dt.time);
        let rounded_tod = round_i128_mode(tod, inc, r_mode);
        let extra_days = (rounded_tod / NS_PER_DAY) as i64;
        let new_tod = rounded_tod % NS_PER_DAY;
        let days = epoch_days_from_ymd(dt.date.year, dt.date.month, dt.date.day) + extra_days;
        let ns = i128::from(days) * NS_PER_DAY + new_tod;
        validate_iso_datetime_ns(ns)?;
        let (date, time) = epoch_ns_to_date_time(ns, 0, &dt.date.calendar);
        alloc_with_data(
            vm,
            "PlainDateTime",
            TemporalPlainDateTimeData { date, time },
        )
    })?;
    define_method(vm, proto, "equals", 1, |vm, this, args| {
        let a = get_host::<TemporalPlainDateTimeData>(vm, this, "Temporal.PlainDateTime")?.clone();
        let b = to_plain_date_time_data(vm, arg(args, 0))?;
        Ok(JsValue::from_bool(
            a.date.year == b.date.year
                && a.date.month == b.date.month
                && a.date.day == b.date.day
                && a.date.calendar == b.date.calendar
                && time_to_ns(&a.time) == time_to_ns(&b.time),
        ))
    })?;
    define_method(vm, proto, "toPlainDate", 0, |vm, this, _| {
        let date = get_host::<TemporalPlainDateTimeData>(vm, this, "Temporal.PlainDateTime")?
            .date
            .clone();
        alloc_with_data(vm, "PlainDate", date)
    })?;
    define_method(vm, proto, "toPlainTime", 0, |vm, this, _| {
        let time = get_host::<TemporalPlainDateTimeData>(vm, this, "Temporal.PlainDateTime")?.time;
        alloc_with_data(vm, "PlainTime", time)
    })?;
    define_method(vm, proto, "toZonedDateTime", 1, |vm, this, args| {
        let dt = get_host::<TemporalPlainDateTimeData>(vm, this, "Temporal.PlainDateTime")?.clone();
        let raw_tz = if args.is_empty() || arg(args, 0).is_undefined() {
            return Err(EcmaError::TypeError("timeZone is required".into()));
        } else {
            to_tz_id_arg(vm, arg(args, 0))?
        };
        let disambiguation = parse_disambiguation(vm, arg(args, 1))?;
        let (tz, off) = canonicalize_tz_id(&raw_tz)?;
        let epoch_ns = zdt_local_to_epoch_ns(&tz, off, &dt.date, &dt.time, disambiguation)?;
        alloc_with_data(
            vm,
            "ZonedDateTime",
            TemporalZonedDateTimeData {
                epoch_ns,
                time_zone: tz,
                calendar: dt.date.calendar,
            },
        )
    })?;
    define_method(vm, proto, "toString", 0, |vm, this, args| {
        let dt = get_host::<TemporalPlainDateTimeData>(vm, this, "Temporal.PlainDateTime")?.clone();
        let calendar_name = parse_calendar_name(vm, arg(args, 0))?;
        let opts = parse_to_string_options(vm, arg(args, 0))?;
        let rounded_t = round_i128_mode(
            time_to_ns(&dt.time),
            opts.rounding_increment_ns,
            opts.rounding_mode,
        );
        let day_carry = rounded_t.div_euclid(NS_PER_DAY) as i64;
        let time_ns = rounded_t.rem_euclid(NS_PER_DAY);
        let (year, month, day) = if day_carry != 0 {
            ymd_from_epoch_days(
                epoch_days_from_ymd(dt.date.year, dt.date.month, dt.date.day) + day_carry,
            )
        } else {
            (dt.date.year, dt.date.month, dt.date.day)
        };
        let rdate = TemporalPlainDateData {
            year,
            month,
            day,
            calendar: dt.date.calendar,
        };
        let rtime = ns_to_time(time_ns);
        validate_iso_datetime_ns(ymd_time_to_ns_unchecked(&rdate, &rtime)?)?;
        let base = format!(
            "{}T{}",
            format_iso_date(&rdate),
            format_iso_time_with_precision(&rtime, opts.precision)
        );
        let out = append_calendar_annotation(base, &rdate.calendar, calendar_name);
        vm.heap.alloc_string(out)
    })?;
    define_method(vm, proto, "toJSON", 0, |vm, this, _| {
        let dt = get_host::<TemporalPlainDateTimeData>(vm, this, "Temporal.PlainDateTime")?;
        let out = append_calendar_annotation(format_iso_date_time(dt), &dt.date.calendar, "auto");
        vm.heap.alloc_string(out)
    })?;
    define_method(vm, proto, "toLocaleString", 0, |vm, this, args| {
        let dt = get_host::<TemporalPlainDateTimeData>(vm, this, "Temporal.PlainDateTime")?.clone();
        temporal_to_locale_string(vm, this, args, Some(&dt.date.calendar), true, None, || {
            Ok(format_iso_date_time(&dt))
        })
    })?;
    define_method(vm, proto, "valueOf", 0, value_of_throws)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Temporal.PlainYearMonth
// ---------------------------------------------------------------------------

fn plain_year_month_ctor(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let year = to_integer_with_truncation_i32(vm, arg(args, 0))?;
    let month = to_integer_with_truncation_i32(vm, arg(args, 1))? as u8;
    let calendar = to_calendar_id_arg(vm, arg(args, 2))?;
    let ref_day = opt_i32(vm, arg(args, 3), 1)? as u8;
    validate_iso_year_month(year, month, ref_day)?;
    let h = ctor_target::<TemporalPlainYearMonthData>(vm, this, "PlainYearMonth")?;
    vm.set_host_data(
        h,
        Box::new(TemporalPlainYearMonthData {
            year,
            month,
            ref_day,
            calendar,
        }),
    )?;
    Ok(JsValue::from_handle(h))
}

fn format_ym(ym: &TemporalPlainYearMonthData) -> String {
    format!("{}-{:02}", format_iso_year(ym.year), ym.month)
}

fn install_plain_year_month(vm: &mut Vm, temporal: Handle, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    let cid = register_temporal_ctor(
        vm,
        temporal,
        "PlainYearMonth",
        2,
        proto,
        plain_year_month_ctor,
    )?;

    define_static(vm, cid, "from", 1, |vm, _, args| {
        let item = arg(args, 0);
        let opts = arg(args, 1);
        let ym = if let Some(h) = item.as_handle()
            && let Some(existing) = vm.host_data::<TemporalPlainYearMonthData>(h)
        {
            let ym = existing.clone();
            let _ = parse_overflow(vm, opts)?;
            ym
        } else if vm.heap.as_str(item).is_some() {
            let ym = to_plain_year_month_data_with_overflow(vm, item, "constrain")?;
            let _ = parse_overflow(vm, opts)?;
            ym
        } else if !is_js_object(item) {
            return Err(EcmaError::TypeError("Invalid PlainYearMonth value".into()));
        } else {
            to_plain_year_month_data_with_opts(vm, item, opts)?
        };
        alloc_with_data(vm, "PlainYearMonth", ym)
    })?;
    define_static(vm, cid, "compare", 2, |vm, _, args| {
        let a = to_plain_year_month_data(vm, arg(args, 0))?;
        let b = to_plain_year_month_data(vm, arg(args, 1))?;
        let ord = a
            .year
            .cmp(&b.year)
            .then_with(|| a.month.cmp(&b.month))
            .then_with(|| a.ref_day.cmp(&b.ref_day));
        Ok(JsValue::from_int(ord as i32))
    })?;

    define_getter(vm, proto, "calendarId", |vm, t, _| {
        let c = get_host::<TemporalPlainYearMonthData>(vm, t, "Temporal.PlainYearMonth")?
            .calendar
            .clone();
        vm.heap.alloc_string(c)
    })?;
    define_getter(vm, proto, "era", |vm, t, _| {
        let ym = get_host::<TemporalPlainYearMonthData>(vm, t, "Temporal.PlainYearMonth")?;
        match calendar_era_and_year(&ym.calendar, ym.year, ym.month, ym.ref_day) {
            Some((era, _)) => vm.heap.alloc_string(era),
            None => Ok(JsValue::undefined()),
        }
    })?;
    define_getter(vm, proto, "eraYear", |vm, t, _| {
        let ym = get_host::<TemporalPlainYearMonthData>(vm, t, "Temporal.PlainYearMonth")?;
        match calendar_era_and_year(&ym.calendar, ym.year, ym.month, ym.ref_day) {
            Some((_, ey)) => Ok(JsValue::from_int(ey)),
            None => Ok(JsValue::undefined()),
        }
    })?;
    define_getter(vm, proto, "year", |vm, t, _| {
        let ym = get_host::<TemporalPlainYearMonthData>(vm, t, "Temporal.PlainYearMonth")?;
        let (cy, _, _) = iso_to_cal_ymd(&ym.calendar, ym.year, ym.month, ym.ref_day);
        Ok(JsValue::from_int(cy))
    })?;
    define_getter(vm, proto, "month", |vm, t, _| {
        let ym = get_host::<TemporalPlainYearMonthData>(vm, t, "Temporal.PlainYearMonth")?;
        let (_, cm, _) = iso_to_cal_ymd(&ym.calendar, ym.year, ym.month, ym.ref_day);
        Ok(JsValue::from_int(i32::from(cm)))
    })?;
    define_getter(vm, proto, "monthCode", |vm, t, _| {
        let ym = get_host::<TemporalPlainYearMonthData>(vm, t, "Temporal.PlainYearMonth")?;
        let (cy, cm, _) = iso_to_cal_ymd(&ym.calendar, ym.year, ym.month, ym.ref_day);
        vm.heap.alloc_string(cal_month_code(&ym.calendar, cy, cm))
    })?;
    define_getter(vm, proto, "daysInMonth", |vm, t, _| {
        let ym = get_host::<TemporalPlainYearMonthData>(vm, t, "Temporal.PlainYearMonth")?;
        let (cy, cm, _) = iso_to_cal_ymd(&ym.calendar, ym.year, ym.month, ym.ref_day);
        Ok(JsValue::from_int(i32::from(cal_days_in_month(
            &ym.calendar,
            cy,
            cm,
        ))))
    })?;
    define_getter(vm, proto, "daysInYear", |vm, t, _| {
        let ym = get_host::<TemporalPlainYearMonthData>(vm, t, "Temporal.PlainYearMonth")?;
        let (cy, _, _) = iso_to_cal_ymd(&ym.calendar, ym.year, ym.month, ym.ref_day);
        Ok(JsValue::from_int(i32::from(cal_days_in_year(
            &ym.calendar,
            cy,
        ))))
    })?;
    define_getter(vm, proto, "monthsInYear", |vm, t, _| {
        let ym = get_host::<TemporalPlainYearMonthData>(vm, t, "Temporal.PlainYearMonth")?;
        let (cy, _, _) = iso_to_cal_ymd(&ym.calendar, ym.year, ym.month, ym.ref_day);
        Ok(JsValue::from_int(i32::from(cal_months_in_year(
            &ym.calendar,
            cy,
        ))))
    })?;
    define_getter(vm, proto, "inLeapYear", |vm, t, _| {
        let ym = get_host::<TemporalPlainYearMonthData>(vm, t, "Temporal.PlainYearMonth")?;
        let (cy, _, _) = iso_to_cal_ymd(&ym.calendar, ym.year, ym.month, ym.ref_day);
        Ok(JsValue::from_bool(cal_is_leap_year(&ym.calendar, cy)))
    })?;

    define_method(vm, proto, "with", 1, |vm, this, args| {
        let mut ym =
            get_host::<TemporalPlainYearMonthData>(vm, this, "Temporal.PlainYearMonth")?.clone();
        let like = arg(args, 0);
        if !is_js_object(like) {
            return Err(EcmaError::TypeError(
                "PlainYearMonth.prototype.with requires an object argument".into(),
            ));
        }
        reject_temporal_like_calendar_tz(vm, like)?;
        let opts = arg(args, 1);
        let bad_opts = !opts.is_undefined() && !is_js_object(opts);
        let overflow = if bad_opts {
            "constrain"
        } else {
            parse_overflow(vm, opts)?
        };
        if is_arithmetic_calendar(&ym.calendar) {
            let (mut cy, mut cm, _) = iso_to_cal_ymd(&ym.calendar, ym.year, ym.month, ym.ref_day);
            let orig_cy = cy;
            let year_opt = opt_prop_f64(vm, like, "year")?;
            let mut era_year_resolved: Option<i32> = None;
            let mut invalid_lunisolar_era = false;
            if lunisolar_tz_hours(&ym.calendar).is_none() {
                let era_opt = opt_prop_str(vm, like, "era")?;
                let era_year_val = vm.get_property(like, "eraYear")?;
                match (era_opt, era_year_val.is_undefined()) {
                    (Some(era), false) => {
                        let ey = req_i32(vm, era_year_val)?;
                        era_year_resolved = Some(cal_year_from_era(&ym.calendar, &era, ey)?);
                    }
                    (Some(_), true) | (None, false) => {
                        return Err(EcmaError::TypeError(
                            "era and eraYear must both be provided".into(),
                        ));
                    }
                    (None, true) => {}
                }
            } else {
                let era_opt = opt_prop_str(vm, like, "era")?;
                let era_year_val = vm.get_property(like, "eraYear")?;
                if era_opt.is_some() || !era_year_val.is_undefined() {
                    invalid_lunisolar_era = true;
                }
            }
            if let Some(y) = year_opt {
                let yi = y.trunc() as i32;
                if let Some(ey) = era_year_resolved
                    && ey != yi
                {
                    return Err(EcmaError::RangeError(format!(
                        "year ({yi}) does not match era/eraYear"
                    )));
                }
                cy = yi;
            } else if let Some(ey) = era_year_resolved {
                cy = ey;
            }
            let month_opt = opt_prop_f64(vm, like, "month")?;
            let mc_opt = opt_prop_month_code(vm, like)?;
            if invalid_lunisolar_era
                && year_opt.is_none()
                && month_opt.is_none()
                && mc_opt.is_none()
            {
                return Err(EcmaError::TypeError(
                    "era and eraYear are invalid for this calendar".into(),
                ));
            }
            if year_opt.is_none()
                && era_year_resolved.is_none()
                && month_opt.is_none()
                && mc_opt.is_none()
            {
                return Err(EcmaError::TypeError(
                    "PlainYearMonth.prototype.with requires at least one recognized property"
                        .into(),
                ));
            }
            let max_m = i32::from(cal_months_in_year(&ym.calendar, cy));
            match (month_opt, mc_opt.as_deref()) {
                (Some(m), Some(mc)) => {
                    let mi = m.trunc() as i32;
                    if mi < 1 || (mi > max_m && overflow == "reject") {
                        return Err(EcmaError::RangeError(format!("Invalid month: {mi}")));
                    }
                    let mc_m = parse_month_code_for_calendar(mc, &ym.calendar, Some(cy), overflow)?;
                    if mi as u8 != mc_m {
                        return Err(EcmaError::RangeError(format!(
                            "month ({mi}) and monthCode ({mc}) do not match"
                        )));
                    }
                    cm = mi.min(max_m) as u8;
                }
                (Some(m), None) => {
                    let mi = m.trunc() as i32;
                    if mi < 1 || (mi > max_m && overflow == "reject") {
                        return Err(EcmaError::RangeError(format!("Invalid month: {mi}")));
                    }
                    cm = mi.min(max_m) as u8;
                }
                (None, Some(mc)) => {
                    cm = parse_month_code_for_calendar(mc, &ym.calendar, Some(cy), overflow)?;
                }
                (None, None) => {
                    if cy != orig_cy {
                        let orig_mc = cal_month_code(&ym.calendar, orig_cy, cm);
                        cm = parse_month_code_for_calendar(
                            &orig_mc,
                            &ym.calendar,
                            Some(cy),
                            overflow,
                        )?;
                    }
                }
            }
            let (y, m, d) = cal_to_iso_ymd(&ym.calendar, cy, cm, 1);
            ym.year = y;
            ym.month = m;
            ym.ref_day = d;
            validate_iso_year_month(ym.year, ym.month, ym.ref_day)?;
            if bad_opts {
                ensure_options_object(opts)?;
            }
            return alloc_with_data(vm, "PlainYearMonth", ym);
        }
        let era_year = resolve_with_era_year(vm, like, &ym.calendar, false)?;
        let year_opt = opt_prop_f64(vm, like, "year")?;
        if let Some(y) = year_opt {
            let yi = iso_year_from_calendar_year(&ym.calendar, y.trunc() as i32);
            if let Some(ey) = era_year
                && ey != yi
            {
                return Err(EcmaError::RangeError(format!(
                    "year ({yi}) does not match era/eraYear"
                )));
            }
            ym.year = yi;
        } else if let Some(ey) = era_year {
            ym.year = ey;
        }
        let month_opt = opt_prop_f64(vm, like, "month")?;
        let mc_opt = opt_prop_month_code(vm, like)?;
        if year_opt.is_none() && era_year.is_none() && month_opt.is_none() && mc_opt.is_none() {
            return Err(EcmaError::TypeError(
                "PlainYearMonth.prototype.with requires at least one recognized property".into(),
            ));
        }
        let max_m = i32::from(cal_months_in_year(&ym.calendar, ym.year));
        match (month_opt, mc_opt) {
            (Some(m), Some(mc)) => {
                let mi = m.trunc() as i32;
                if mi < 1 || (mi > max_m && overflow == "reject") {
                    return Err(EcmaError::RangeError(format!("Invalid month: {mi}")));
                }
                let mc_m =
                    parse_month_code_for_calendar(&mc, &ym.calendar, Some(ym.year), overflow)?;
                if mi as u8 != mc_m {
                    return Err(EcmaError::RangeError(format!(
                        "month ({mi}) and monthCode ({mc}) do not match"
                    )));
                }
                ym.month = mi.min(max_m) as u8;
            }
            (Some(m), None) => {
                let mi = m.trunc() as i32;
                if mi < 1 || (mi > max_m && overflow == "reject") {
                    return Err(EcmaError::RangeError(format!("Invalid month: {mi}")));
                }
                ym.month = mi.min(max_m) as u8;
            }
            (None, Some(mc)) => {
                ym.month =
                    parse_month_code_for_calendar(mc, &ym.calendar, Some(ym.year), overflow)?;
            }
            (None, None) => {}
        }
        validate_iso_year_month(ym.year, ym.month, ym.ref_day)?;
        if bad_opts {
            ensure_options_object(opts)?;
        }
        alloc_with_data(vm, "PlainYearMonth", ym)
    })?;
    define_method(vm, proto, "add", 1, |vm, this, args| {
        let ym =
            get_host::<TemporalPlainYearMonthData>(vm, this, "Temporal.PlainYearMonth")?.clone();
        let dur = to_duration_data(vm, arg(args, 0))?;
        let overflow = parse_overflow(vm, arg(args, 1))?;
        if dur.weeks != 0.0
            || dur.days != 0.0
            || dur.hours != 0.0
            || dur.minutes != 0.0
            || dur.seconds != 0.0
            || dur.milliseconds != 0.0
            || dur.microseconds != 0.0
            || dur.nanoseconds != 0.0
        {
            return Err(EcmaError::RangeError(
                "PlainYearMonth.prototype.add does not support weeks, days, or time units".into(),
            ));
        }
        let (cy, cm, _) = iso_to_cal_ymd(&ym.calendar, ym.year, ym.month, ym.ref_day);
        let (iy, im, id) = cal_to_iso_ymd(&ym.calendar, cy, cm, 1);
        validate_iso_date(iy, im, id)?;
        let first_of_month = TemporalPlainDateData {
            year: iy,
            month: im,
            day: id,
            calendar: ym.calendar.clone(),
        };
        let is_solar_12 = matches!(
            ym.calendar.as_str(),
            ISO_CALENDAR | "gregory" | "buddhist" | "roc" | "japanese"
        );
        if duration_sign(&dur) < 0 && !is_solar_12 {
            let one_month = TemporalDurationData {
                months: 1.0,
                ..Default::default()
            };
            let next_month = add_date_duration(&first_of_month, &one_month, "constrain")?;
            let end_of_month_days =
                epoch_days_from_ymd(next_month.year, next_month.month, next_month.day) - 1;
            if !(MIN_EPOCH_DAY..=MAX_EPOCH_DAY).contains(&end_of_month_days) {
                return Err(EcmaError::RangeError("Resulting date out of range".into()));
            }
        }
        let end = add_date_duration(&first_of_month, &dur, overflow)?;
        let (ry, rm, _) = iso_to_cal_ymd(&ym.calendar, end.year, end.month, end.day);
        let (year, month, ref_day) = cal_to_iso_ymd(&ym.calendar, ry, rm, 1);
        validate_iso_year_month(year, month, ref_day)?;
        alloc_with_data(
            vm,
            "PlainYearMonth",
            TemporalPlainYearMonthData {
                year,
                month,
                ref_day,
                calendar: ym.calendar,
            },
        )
    })?;
    define_method(vm, proto, "subtract", 1, |vm, this, args| {
        let ym =
            get_host::<TemporalPlainYearMonthData>(vm, this, "Temporal.PlainYearMonth")?.clone();
        let mut dur = to_duration_data(vm, arg(args, 0))?;
        dur.years = -dur.years;
        dur.months = -dur.months;
        dur.weeks = -dur.weeks;
        dur.days = -dur.days;
        dur.hours = -dur.hours;
        dur.minutes = -dur.minutes;
        dur.seconds = -dur.seconds;
        dur.milliseconds = -dur.milliseconds;
        dur.microseconds = -dur.microseconds;
        dur.nanoseconds = -dur.nanoseconds;
        let overflow = parse_overflow(vm, arg(args, 1))?;
        if dur.weeks != 0.0
            || dur.days != 0.0
            || dur.hours != 0.0
            || dur.minutes != 0.0
            || dur.seconds != 0.0
            || dur.milliseconds != 0.0
            || dur.microseconds != 0.0
            || dur.nanoseconds != 0.0
        {
            return Err(EcmaError::RangeError(
                "PlainYearMonth.prototype.subtract does not support weeks, days, or time units"
                    .into(),
            ));
        }
        let (cy, cm, _) = iso_to_cal_ymd(&ym.calendar, ym.year, ym.month, ym.ref_day);
        let (iy, im, id) = cal_to_iso_ymd(&ym.calendar, cy, cm, 1);
        validate_iso_date(iy, im, id)?;
        let first_of_month = TemporalPlainDateData {
            year: iy,
            month: im,
            day: id,
            calendar: ym.calendar.clone(),
        };
        let is_solar_12 = matches!(
            ym.calendar.as_str(),
            ISO_CALENDAR | "gregory" | "buddhist" | "roc" | "japanese"
        );
        if duration_sign(&dur) < 0 && !is_solar_12 {
            let one_month = TemporalDurationData {
                months: 1.0,
                ..Default::default()
            };
            let next_month = add_date_duration(&first_of_month, &one_month, "constrain")?;
            let end_of_month_days =
                epoch_days_from_ymd(next_month.year, next_month.month, next_month.day) - 1;
            if !(MIN_EPOCH_DAY..=MAX_EPOCH_DAY).contains(&end_of_month_days) {
                return Err(EcmaError::RangeError("Resulting date out of range".into()));
            }
        }
        let end = add_date_duration(&first_of_month, &dur, overflow)?;
        let (ry, rm, _) = iso_to_cal_ymd(&ym.calendar, end.year, end.month, end.day);
        let (year, month, ref_day) = cal_to_iso_ymd(&ym.calendar, ry, rm, 1);
        validate_iso_year_month(year, month, ref_day)?;
        alloc_with_data(
            vm,
            "PlainYearMonth",
            TemporalPlainYearMonthData {
                year,
                month,
                ref_day,
                calendar: ym.calendar,
            },
        )
    })?;
    define_method(vm, proto, "until", 1, |vm, this, args| {
        let a =
            get_host::<TemporalPlainYearMonthData>(vm, this, "Temporal.PlainYearMonth")?.clone();
        let b = to_plain_year_month_data(vm, arg(args, 0))?;
        if a.calendar != b.calendar {
            return Err(EcmaError::RangeError(
                "Calendars must match for PlainYearMonth.until".into(),
            ));
        }
        let opts = parse_diff_options(vm, arg(args, 1), "year", "month", 8, 9)?;
        if a.year == b.year && a.month == b.month && a.ref_day == b.ref_day {
            return alloc_with_data(vm, "Duration", TemporalDurationData::default());
        }
        let (acy, acm, _) = iso_to_cal_ymd(&a.calendar, a.year, a.month, a.ref_day);
        let (bcy, bcm, _) = iso_to_cal_ymd(&b.calendar, b.year, b.month, b.ref_day);
        let (ay, am, ad) = cal_to_iso_ymd(&a.calendar, acy, acm, 1);
        let (by, bm, bd) = cal_to_iso_ymd(&b.calendar, bcy, bcm, 1);
        validate_iso_date(ay, am, ad)?;
        validate_iso_date(by, bm, bd)?;
        let (years, months) = if eth_epoch_day(&a.calendar).is_some() {
            let diff =
                (i64::from(bcy) * 13 + i64::from(bcm)) - (i64::from(acy) * 13 + i64::from(acm));
            if opts.largest_unit == "month" {
                let m = round_i128_mode(
                    i128::from(diff),
                    opts.rounding_increment,
                    opts.rounding_mode,
                );
                (0.0, m as f64)
            } else if opts.smallest_unit == "year" {
                let inc = 13 * opts.rounding_increment;
                let y = round_i128_mode(i128::from(diff), inc, opts.rounding_mode) / 13;
                (y as f64, 0.0)
            } else {
                let m = round_i128_mode(
                    i128::from(diff),
                    opts.rounding_increment,
                    opts.rounding_mode,
                );
                ((m / 13) as f64, (m % 13) as f64)
            }
        } else if is_arithmetic_calendar(&a.calendar) {
            let ad_data = TemporalPlainDateData {
                year: ay,
                month: am,
                day: ad,
                calendar: a.calendar.clone(),
            };
            let bd_data = TemporalPlainDateData {
                year: by,
                month: bm,
                day: bd,
                calendar: b.calendar.clone(),
            };
            let d = if opts.smallest_unit == "month" && opts.rounding_increment == 1 {
                difference_calendar_date(&ad_data, &bd_data, opts.largest_unit)?
            } else {
                difference_plain_date_rounded(&ad_data, &bd_data, &opts, false)?
            };
            (d.years, d.months)
        } else {
            let diff = (i64::from(b.year) * 12 + i64::from(b.month))
                - (i64::from(a.year) * 12 + i64::from(a.month));
            if opts.largest_unit == "month" {
                let m = round_i128_mode(
                    i128::from(diff),
                    opts.rounding_increment,
                    opts.rounding_mode,
                );
                (0.0, m as f64)
            } else if opts.smallest_unit == "year" {
                let inc = 12 * opts.rounding_increment;
                let y = round_i128_mode(i128::from(diff), inc, opts.rounding_mode) / 12;
                (y as f64, 0.0)
            } else {
                let m = round_i128_mode(
                    i128::from(diff),
                    opts.rounding_increment,
                    opts.rounding_mode,
                );
                ((m / 12) as f64, (m % 12) as f64)
            }
        };
        alloc_with_data(
            vm,
            "Duration",
            TemporalDurationData {
                years: if years == 0.0 { 0.0 } else { years },
                months: if months == 0.0 { 0.0 } else { months },
                ..Default::default()
            },
        )
    })?;
    define_method(vm, proto, "since", 1, |vm, this, args| {
        let a =
            get_host::<TemporalPlainYearMonthData>(vm, this, "Temporal.PlainYearMonth")?.clone();
        let b = to_plain_year_month_data(vm, arg(args, 0))?;
        if a.calendar != b.calendar {
            return Err(EcmaError::RangeError(
                "Calendars must match for PlainYearMonth.since".into(),
            ));
        }
        let opts = parse_diff_options(vm, arg(args, 1), "year", "month", 8, 9)?;
        if a.year == b.year && a.month == b.month && a.ref_day == b.ref_day {
            return alloc_with_data(vm, "Duration", TemporalDurationData::default());
        }
        let (acy, acm, _) = iso_to_cal_ymd(&a.calendar, a.year, a.month, a.ref_day);
        let (bcy, bcm, _) = iso_to_cal_ymd(&b.calendar, b.year, b.month, b.ref_day);
        let (ay, am, ad) = cal_to_iso_ymd(&a.calendar, acy, acm, 1);
        let (by, bm, bd) = cal_to_iso_ymd(&b.calendar, bcy, bcm, 1);
        validate_iso_date(ay, am, ad)?;
        validate_iso_date(by, bm, bd)?;
        let (years, months) = if eth_epoch_day(&a.calendar).is_some() {
            let diff =
                (i64::from(acy) * 13 + i64::from(acm)) - (i64::from(bcy) * 13 + i64::from(bcm));
            if opts.largest_unit == "month" {
                let m = round_i128_mode(
                    i128::from(diff),
                    opts.rounding_increment,
                    opts.rounding_mode,
                );
                (0.0, m as f64)
            } else if opts.smallest_unit == "year" {
                let inc = 13 * opts.rounding_increment;
                let y = round_i128_mode(i128::from(diff), inc, opts.rounding_mode) / 13;
                (y as f64, 0.0)
            } else {
                let m = round_i128_mode(
                    i128::from(diff),
                    opts.rounding_increment,
                    opts.rounding_mode,
                );
                ((m / 13) as f64, (m % 13) as f64)
            }
        } else if is_arithmetic_calendar(&a.calendar) {
            let ad_data = TemporalPlainDateData {
                year: ay,
                month: am,
                day: ad,
                calendar: a.calendar.clone(),
            };
            let bd_data = TemporalPlainDateData {
                year: by,
                month: bm,
                day: bd,
                calendar: b.calendar.clone(),
            };
            let d = if opts.smallest_unit == "month" && opts.rounding_increment == 1 {
                let raw = difference_calendar_date(&ad_data, &bd_data, opts.largest_unit)?;
                TemporalDurationData {
                    years: neg_val(raw.years),
                    months: neg_val(raw.months),
                    ..Default::default()
                }
            } else {
                difference_plain_date_rounded(&ad_data, &bd_data, &opts, true)?
            };
            (d.years, d.months)
        } else {
            let diff = (i64::from(a.year) * 12 + i64::from(a.month))
                - (i64::from(b.year) * 12 + i64::from(b.month));
            if opts.largest_unit == "month" {
                let m = round_i128_mode(
                    i128::from(diff),
                    opts.rounding_increment,
                    opts.rounding_mode,
                );
                (0.0, m as f64)
            } else if opts.smallest_unit == "year" {
                let inc = 12 * opts.rounding_increment;
                let y = round_i128_mode(i128::from(diff), inc, opts.rounding_mode) / 12;
                (y as f64, 0.0)
            } else {
                let m = round_i128_mode(
                    i128::from(diff),
                    opts.rounding_increment,
                    opts.rounding_mode,
                );
                ((m / 12) as f64, (m % 12) as f64)
            }
        };
        alloc_with_data(
            vm,
            "Duration",
            TemporalDurationData {
                years: if years == 0.0 { 0.0 } else { years },
                months: if months == 0.0 { 0.0 } else { months },
                ..Default::default()
            },
        )
    })?;
    define_method(vm, proto, "equals", 1, |vm, this, args| {
        let a =
            get_host::<TemporalPlainYearMonthData>(vm, this, "Temporal.PlainYearMonth")?.clone();
        let b = to_plain_year_month_data(vm, arg(args, 0))?;
        Ok(JsValue::from_bool(
            a.year == b.year
                && a.month == b.month
                && a.ref_day == b.ref_day
                && a.calendar == b.calendar,
        ))
    })?;
    define_method(vm, proto, "toPlainDate", 1, |vm, this, args| {
        let ym =
            get_host::<TemporalPlainYearMonthData>(vm, this, "Temporal.PlainYearMonth")?.clone();
        let dv = vm.get_property(arg(args, 0), "day")?;
        let raw_day = req_i32(vm, dv)?;
        if raw_day < 1 {
            return Err(EcmaError::RangeError(format!("Invalid day: {raw_day}")));
        }
        let (year, month, day) = if is_arithmetic_calendar(&ym.calendar) {
            let (cy, cm, _) = iso_to_cal_ymd(&ym.calendar, ym.year, ym.month, ym.ref_day);
            let max_d = cal_days_in_month(&ym.calendar, cy, cm);
            let cd = raw_day.min(i32::from(max_d)) as u8;
            cal_to_iso_ymd(&ym.calendar, cy, cm, cd)
        } else {
            let max_d = days_in_month(ym.year, ym.month);
            let d = raw_day.min(i32::from(max_d)) as u8;
            (ym.year, ym.month, d)
        };
        validate_iso_date(year, month, day)?;
        alloc_with_data(
            vm,
            "PlainDate",
            TemporalPlainDateData {
                year,
                month,
                day,
                calendar: ym.calendar,
            },
        )
    })?;
    define_method(vm, proto, "toString", 0, |vm, this, args| {
        let ym =
            get_host::<TemporalPlainYearMonthData>(vm, this, "Temporal.PlainYearMonth")?.clone();
        let calendar_name = parse_calendar_name(vm, arg(args, 0))?;
        let base = if ym.calendar != ISO_CALENDAR
            || calendar_name == "always"
            || calendar_name == "critical"
        {
            format!(
                "{}-{:02}-{:02}",
                format_iso_year(ym.year),
                ym.month,
                ym.ref_day
            )
        } else {
            format_ym(&ym)
        };
        let out = append_calendar_annotation(base, &ym.calendar, calendar_name);
        vm.heap.alloc_string(out)
    })?;
    define_method(vm, proto, "toJSON", 0, |vm, this, _| {
        let ym = get_host::<TemporalPlainYearMonthData>(vm, this, "Temporal.PlainYearMonth")?;
        let base = if ym.calendar != ISO_CALENDAR {
            format!(
                "{}-{:02}-{:02}",
                format_iso_year(ym.year),
                ym.month,
                ym.ref_day
            )
        } else {
            format_ym(ym)
        };
        let out = append_calendar_annotation(base, &ym.calendar, "auto");
        vm.heap.alloc_string(out)
    })?;
    define_method(vm, proto, "toLocaleString", 0, |vm, this, args| {
        let ym =
            get_host::<TemporalPlainYearMonthData>(vm, this, "Temporal.PlainYearMonth")?.clone();
        temporal_to_locale_string(
            vm,
            this,
            args,
            Some(&ym.calendar),
            false,
            Some("timeStyle"),
            || Ok(format_ym(&ym)),
        )
    })?;
    define_method(vm, proto, "valueOf", 0, value_of_throws)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Temporal.PlainMonthDay
// ---------------------------------------------------------------------------

fn plain_month_day_ctor(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let month = to_integer_with_truncation_i32(vm, arg(args, 0))? as u8;
    let day = to_integer_with_truncation_i32(vm, arg(args, 1))? as u8;
    let calendar = to_calendar_id_arg(vm, arg(args, 2))?;
    let ref_year = opt_i32(vm, arg(args, 3), 1972)?;
    validate_iso_date(ref_year, month, day)?;
    let h = ctor_target::<TemporalPlainMonthDayData>(vm, this, "PlainMonthDay")?;
    vm.set_host_data(
        h,
        Box::new(TemporalPlainMonthDayData {
            month,
            day,
            ref_year,
            calendar,
        }),
    )?;
    Ok(JsValue::from_handle(h))
}

fn format_md(md: &TemporalPlainMonthDayData) -> String {
    format!("{:02}-{:02}", md.month, md.day)
}

fn install_plain_month_day(vm: &mut Vm, temporal: Handle, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    let cid = register_temporal_ctor(
        vm,
        temporal,
        "PlainMonthDay",
        2,
        proto,
        plain_month_day_ctor,
    )?;

    define_static(vm, cid, "from", 1, |vm, _, args| {
        let opts = arg(args, 1);
        let item = arg(args, 0);
        let md = if vm.heap.as_str(item).is_some() {
            let parsed = to_plain_month_day_data_with_overflow(vm, item, "constrain")?;
            let _ = parse_overflow(vm, opts)?;
            parsed
        } else if !is_js_object(item) {
            return Err(EcmaError::TypeError("Invalid PlainMonthDay value".into()));
        } else {
            let overflow = parse_overflow(vm, opts)?;
            to_plain_month_day_data_with_overflow(vm, item, overflow)?
        };
        alloc_with_data(vm, "PlainMonthDay", md)
    })?;

    define_getter(vm, proto, "calendarId", |vm, t, _| {
        let c = get_host::<TemporalPlainMonthDayData>(vm, t, "Temporal.PlainMonthDay")?
            .calendar
            .clone();
        vm.heap.alloc_string(c)
    })?;
    define_getter(vm, proto, "monthCode", |vm, t, _| {
        let md = get_host::<TemporalPlainMonthDayData>(vm, t, "Temporal.PlainMonthDay")?;
        let mc = if let Some(tz) = lunisolar_tz_hours(&md.calendar) {
            let days = epoch_days_from_ymd(md.ref_year, md.month, md.day);
            let (cy, cm, _) = epoch_days_to_lunisolar(days, tz);
            lunisolar_month_code(cy, cm, tz)
        } else if md.calendar == "hebrew" {
            let (cy, cm, _) = iso_to_cal_ymd("hebrew", md.ref_year, md.month, md.day);
            cal_month_code("hebrew", cy, cm)
        } else {
            format!("M{:02}", md.month)
        };
        vm.heap.alloc_string(mc)
    })?;
    define_getter(vm, proto, "day", |vm, t, _| {
        let md = get_host::<TemporalPlainMonthDayData>(vm, t, "Temporal.PlainMonthDay")?;
        if let Some(tz) = lunisolar_tz_hours(&md.calendar) {
            let days = epoch_days_from_ymd(md.ref_year, md.month, md.day);
            let (_, _, cd) = epoch_days_to_lunisolar(days, tz);
            return Ok(JsValue::from_int(i32::from(cd)));
        }
        if md.calendar == "hebrew" {
            let (_, _, cd) = iso_to_cal_ymd("hebrew", md.ref_year, md.month, md.day);
            return Ok(JsValue::from_int(i32::from(cd)));
        }
        Ok(JsValue::from_int(i32::from(md.day)))
    })?;

    define_method(vm, proto, "with", 1, |vm, this, args| {
        let mut md =
            get_host::<TemporalPlainMonthDayData>(vm, this, "Temporal.PlainMonthDay")?.clone();
        let like = arg(args, 0);
        if !is_js_object(like) {
            return Err(EcmaError::TypeError(
                "PlainMonthDay.prototype.with requires an object argument".into(),
            ));
        }
        reject_temporal_like_calendar_tz(vm, like)?;
        let opts = arg(args, 1);
        let bad_opts = !opts.is_undefined() && !is_js_object(opts);
        let overflow = if bad_opts {
            "constrain"
        } else {
            parse_overflow(vm, opts)?
        };
        let mut any_defined = false;
        let year_opt = opt_prop_f64(vm, like, "year")?;
        if year_opt.is_some() {
            any_defined = true;
        }
        let month_opt = opt_prop_f64(vm, like, "month")?;
        let mc_opt = opt_prop_month_code(vm, like)?;
        if month_opt.is_some() || mc_opt.is_some() {
            any_defined = true;
        }
        if md.calendar != ISO_CALENDAR && month_opt.is_some() && year_opt.is_none() {
            return Err(EcmaError::TypeError(
                "month requires year or era/eraYear for non-ISO calendar".into(),
            ));
        }
        if md.calendar == "hebrew" && (mc_opt.is_some() || month_opt.is_none()) {
            let (cur_hy, cur_hm, cur_hd) = iso_to_cal_ymd("hebrew", md.ref_year, md.month, md.day);
            let target_mc = if let Some(mc) = mc_opt {
                mc
            } else {
                cal_month_code("hebrew", cur_hy, cur_hm)
            };
            let day_opt = opt_prop_f64(vm, like, "day")?;
            if day_opt.is_some() {
                any_defined = true;
            }
            if !any_defined {
                return Err(EcmaError::TypeError(
                    "PlainMonthDay.prototype.with requires at least one recognized field".into(),
                ));
            }
            let raw_day = if let Some(d) = day_opt {
                let di = d.trunc() as i32;
                if di < 1 {
                    return Err(EcmaError::RangeError(format!("Invalid day: {di}")));
                }
                di
            } else {
                i32::from(cur_hd)
            };
            let max_d = match target_mc.as_str() {
                "M01" | "M02" | "M03" | "M05" | "M05L" | "M07" | "M09" | "M11" => 30u8,
                _ => 29u8,
            };
            let day = if raw_day > i32::from(max_d) {
                if overflow == "reject" {
                    return Err(EcmaError::RangeError(format!("Invalid day: {raw_day}")));
                }
                max_d
            } else {
                raw_day as u8
            };
            for hy in (5720..=5735).rev() {
                let n_months = hebrew_months_in_year(hy);
                for hm in 1..=n_months {
                    if cal_month_code("hebrew", hy, hm) == target_mc
                        && day <= hebrew_month_len(hy, hm)
                    {
                        let ep = hebrew_to_epoch_days(hy, hm, day);
                        let (iso_y, iso_m, iso_d) = ymd_from_epoch_days(ep);
                        if iso_y <= 1972 {
                            if bad_opts {
                                ensure_options_object(opts)?;
                            }
                            return alloc_with_data(
                                vm,
                                "PlainMonthDay",
                                TemporalPlainMonthDayData {
                                    month: iso_m,
                                    day: iso_d,
                                    ref_year: iso_y,
                                    calendar: md.calendar,
                                },
                            );
                        }
                    }
                }
            }
            return Err(EcmaError::RangeError(format!(
                "Invalid monthCode/day for hebrew: {target_mc}-{day:02}"
            )));
        }
        let overflow_year = year_opt.map(|v| v.trunc() as i32).unwrap_or(md.ref_year);
        let max_m = 12i32;
        match (month_opt, mc_opt) {
            (Some(v), Some(mc)) => {
                let mi = v.trunc() as i32;
                if mi < 1 || (mi > max_m && overflow == "reject") {
                    return Err(EcmaError::RangeError(format!("Invalid month: {mi}")));
                }
                let mc_m = parse_month_code_for_calendar(
                    &mc,
                    &md.calendar,
                    Some(overflow_year),
                    overflow,
                )?;
                if mi as u8 != mc_m {
                    return Err(EcmaError::RangeError(format!(
                        "month ({mi}) and monthCode ({mc}) do not match"
                    )));
                }
                md.month = mi.min(max_m) as u8;
            }
            (Some(v), None) => {
                let mi = v.trunc() as i32;
                if mi < 1 || (mi > max_m && overflow == "reject") {
                    return Err(EcmaError::RangeError(format!("Invalid month: {mi}")));
                }
                md.month = mi.min(max_m) as u8;
            }
            (None, Some(mc)) => {
                md.month = parse_month_code_for_calendar(
                    &mc,
                    &md.calendar,
                    Some(overflow_year),
                    overflow,
                )?;
            }
            (None, None) => {}
        }
        if let Some(d) = opt_prop_f64(vm, like, "day")? {
            any_defined = true;
            let di = d.trunc() as i32;
            if di < 1 {
                return Err(EcmaError::RangeError(format!("Invalid day: {di}")));
            }
            md.day = di.min(255) as u8;
        }
        if !any_defined {
            return Err(EcmaError::TypeError(
                "PlainMonthDay.prototype.with requires at least one recognized property".into(),
            ));
        }
        let max_d = days_in_month(overflow_year, md.month);
        if md.day > max_d {
            if overflow == "reject" {
                return Err(EcmaError::RangeError(format!(
                    "Invalid day {} for {}-{}",
                    md.day, overflow_year, md.month
                )));
            }
            md.day = max_d;
        }
        validate_iso_date(md.ref_year, md.month, md.day)?;
        if bad_opts {
            ensure_options_object(opts)?;
        }
        alloc_with_data(vm, "PlainMonthDay", md)
    })?;
    define_method(vm, proto, "equals", 1, |vm, this, args| {
        let a = get_host::<TemporalPlainMonthDayData>(vm, this, "Temporal.PlainMonthDay")?.clone();
        let b = to_plain_month_day_data(vm, arg(args, 0))?;
        Ok(JsValue::from_bool(
            a.ref_year == b.ref_year
                && a.month == b.month
                && a.day == b.day
                && a.calendar == b.calendar,
        ))
    })?;
    define_method(vm, proto, "toPlainDate", 1, |vm, this, args| {
        let md = get_host::<TemporalPlainMonthDayData>(vm, this, "Temporal.PlainMonthDay")?.clone();
        let item = arg(args, 0);
        if !is_js_object(item) {
            return Err(EcmaError::TypeError(
                "toPlainDate argument must be an object".into(),
            ));
        }
        let year = resolve_year_from_bag(vm, item, &md.calendar)?;
        validate_iso_date(year, md.month, md.day)?;
        alloc_with_data(
            vm,
            "PlainDate",
            TemporalPlainDateData {
                year,
                month: md.month,
                day: md.day,
                calendar: md.calendar,
            },
        )
    })?;
    define_method(vm, proto, "toString", 0, |vm, this, args| {
        let md = get_host::<TemporalPlainMonthDayData>(vm, this, "Temporal.PlainMonthDay")?.clone();
        let calendar_name = parse_calendar_name(vm, arg(args, 0))?;
        let base = if md.calendar != ISO_CALENDAR
            || calendar_name == "always"
            || calendar_name == "critical"
        {
            format!(
                "{}-{:02}-{:02}",
                format_iso_year(md.ref_year),
                md.month,
                md.day
            )
        } else {
            format_md(&md)
        };
        let out = append_calendar_annotation(base, &md.calendar, calendar_name);
        vm.heap.alloc_string(out)
    })?;
    define_method(vm, proto, "toJSON", 0, |vm, this, _| {
        let md = get_host::<TemporalPlainMonthDayData>(vm, this, "Temporal.PlainMonthDay")?;
        let base = if md.calendar != ISO_CALENDAR {
            format!(
                "{}-{:02}-{:02}",
                format_iso_year(md.ref_year),
                md.month,
                md.day
            )
        } else {
            format_md(md)
        };
        let out = append_calendar_annotation(base, &md.calendar, "auto");
        vm.heap.alloc_string(out)
    })?;
    define_method(vm, proto, "toLocaleString", 0, |vm, this, args| {
        let md = get_host::<TemporalPlainMonthDayData>(vm, this, "Temporal.PlainMonthDay")?.clone();
        temporal_to_locale_string(
            vm,
            this,
            args,
            Some(&md.calendar),
            false,
            Some("timeStyle"),
            || Ok(format_md(&md)),
        )
    })?;
    define_method(vm, proto, "valueOf", 0, value_of_throws)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Temporal.ZonedDateTime
// ---------------------------------------------------------------------------

/// Converts a JS value to an `i128` using ECMA-262 `ToBigInt`.
fn to_bigint(vm: &mut Vm, val: JsValue) -> EcmaResult<i128> {
    let prim = vm.to_primitive_hint(val, "number")?;
    if prim.is_undefined() || prim.is_null() || prim.as_int().is_some() || prim.as_f64().is_some() {
        return Err(EcmaError::TypeError(
            "Cannot convert value to a BigInt".into(),
        ));
    }
    if prim
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        return Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a BigInt".into(),
        ));
    }
    match crate::builtins::bigint::to_bigint_value(vm, prim)? {
        crate::bigint::JsBigInt::Small(i) => Ok(i),
        crate::bigint::JsBigInt::Large(_) => Err(EcmaError::RangeError(
            "epochNanoseconds out of range".into(),
        )),
    }
}

fn zoned_date_time_ctor(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let epoch_ns = to_bigint(vm, arg(args, 0))?;
    if epoch_ns.abs() > MAX_INSTANT_NS {
        return Err(EcmaError::RangeError(
            "epochNanoseconds out of range".into(),
        ));
    }
    let tz_val = arg(args, 1);
    if tz_val.is_undefined() {
        return Err(EcmaError::TypeError("timeZone is required".into()));
    }
    let raw_tz = to_tz_id_arg(vm, tz_val)?;
    let (time_zone, _) = canonicalize_bare_tz_id(&raw_tz)?;
    let calendar = to_calendar_id_arg(vm, arg(args, 2))?;
    let h = ctor_target::<TemporalZonedDateTimeData>(vm, this, "ZonedDateTime")?;
    vm.set_host_data(
        h,
        Box::new(TemporalZonedDateTimeData {
            epoch_ns,
            time_zone,
            calendar,
        }),
    )?;
    Ok(JsValue::from_handle(h))
}

fn zdt_parts(
    z: &TemporalZonedDateTimeData,
) -> EcmaResult<(TemporalPlainDateData, TemporalPlainTimeData, i128)> {
    let off = tz_offset_ns_at(&z.time_zone, z.epoch_ns)?;
    let (d, t) = epoch_ns_to_date_time(z.epoch_ns, off, &z.calendar);
    Ok((d, t, off))
}

fn format_zdt_iso(z: &TemporalZonedDateTimeData) -> EcmaResult<String> {
    let (d, t, off) = zdt_parts(z)?;
    Ok(format!(
        "{}T{}{}[{}]",
        format_iso_date(&d),
        format_iso_time(&t),
        format_offset_ns(off),
        z.time_zone
    ))
}

fn install_zoned_date_time(vm: &mut Vm, temporal: Handle, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    let cid = register_temporal_ctor(
        vm,
        temporal,
        "ZonedDateTime",
        2,
        proto,
        zoned_date_time_ctor,
    )?;

    define_static(vm, cid, "from", 1, |vm, _, args| {
        let opts = arg(args, 1);
        let item = arg(args, 0);
        let z = if let Some(s) = vm.heap.as_str(item).map(std::borrow::Cow::into_owned) {
            let (core, _, _) = strip_annotations(s.trim())?;
            let has_z = core.ends_with(['Z', 'z']);
            let (date, time, offset_ns, tz_ann) = parse_iso_datetime_full(&s)?;
            let raw_tz = tz_ann.ok_or_else(|| {
                EcmaError::RangeError("ZonedDateTime string must include [TimeZone]".into())
            })?;
            let (time_zone, tz_off) = canonicalize_bare_tz_id(&raw_tz)?;
            let disambiguation = parse_disambiguation(vm, opts)?;
            let offset_opt = parse_offset_option(vm, opts)?;
            let _ = parse_overflow(vm, opts)?;
            if matches!(offset_opt, "prefer" | "reject") {
                let ep = epoch_days_from_ymd(date.year, date.month, date.day);
                if !(-100_000_000..=100_000_000).contains(&ep) {
                    return Err(EcmaError::RangeError(
                        "ZonedDateTime wall-clock time is outside the representable range".into(),
                    ));
                }
            }
            if offset_opt == "reject" {
                validate_offset_matches_tz_annotation(&s)?;
            }
            let epoch_ns = if has_z {
                ymd_time_to_epoch_ns(&date, &time, 0)?
            } else if offset_ns.is_none() && !core.contains(['T', 't', ' ']) {
                zdt_start_of_day_ns(&time_zone, &date)?
            } else {
                let raw_off_s = extract_raw_offset_str(&s);
                let match_minutes = raw_off_s.is_some_and(|r| !offset_str_has_seconds(r));
                let off_str = offset_ns.map(format_offset_ns);
                let parsed_off = offset_ns.zip(off_str.as_deref());
                zdt_local_with_offset_opt_inner(
                    &time_zone,
                    tz_off,
                    &date,
                    &time,
                    parsed_off,
                    offset_opt,
                    disambiguation,
                    match_minutes,
                )?
            };
            TemporalZonedDateTimeData {
                epoch_ns,
                time_zone,
                calendar: date.calendar,
            }
        } else if !is_js_object(item) {
            return Err(EcmaError::TypeError("Invalid ZonedDateTime value".into()));
        } else {
            to_zoned_date_time_data_with_opts(vm, item, Some(opts))?
        };
        alloc_with_data(vm, "ZonedDateTime", z)
    })?;
    define_static(vm, cid, "compare", 2, |vm, _, args| {
        let a = to_zoned_date_time_data(vm, arg(args, 0))?;
        let b = to_zoned_date_time_data(vm, arg(args, 1))?;
        Ok(JsValue::from_int(a.epoch_ns.cmp(&b.epoch_ns) as i32))
    })?;

    define_getter(vm, proto, "calendarId", |vm, t, _| {
        let c = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?
            .calendar
            .clone();
        vm.heap.alloc_string(c)
    })?;
    define_getter(vm, proto, "timeZoneId", |vm, t, _| {
        let tz = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?
            .time_zone
            .clone();
        vm.heap.alloc_string(tz)
    })?;
    define_getter(vm, proto, "epochMilliseconds", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        Ok(Vm::number_to_value(z.epoch_ns.div_euclid(NS_PER_MS) as f64))
    })?;
    define_getter(vm, proto, "epochNanoseconds", |vm, t, _| {
        let ns = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?.epoch_ns;
        vm.heap.alloc_bigint(ns)
    })?;
    define_getter(vm, proto, "offset", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        let off = tz_offset_ns_at(&z.time_zone, z.epoch_ns)?;
        vm.heap.alloc_string(format_offset_ns(off))
    })?;
    define_getter(vm, proto, "offsetNanoseconds", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        let off = tz_offset_ns_at(&z.time_zone, z.epoch_ns)?;
        Ok(Vm::number_to_value(off as f64))
    })?;
    define_getter(vm, proto, "era", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        let d = zdt_parts(z)?.0;
        match calendar_era_and_year(&d.calendar, d.year, d.month, d.day) {
            Some((era, _)) => vm.heap.alloc_string(era),
            None => Ok(JsValue::undefined()),
        }
    })?;
    define_getter(vm, proto, "eraYear", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        let d = zdt_parts(z)?.0;
        match calendar_era_and_year(&d.calendar, d.year, d.month, d.day) {
            Some((_, ey)) => Ok(JsValue::from_int(ey)),
            None => Ok(JsValue::undefined()),
        }
    })?;
    define_getter(vm, proto, "year", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        let d = zdt_parts(z)?.0;
        let (cy, _, _) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_int(cy))
    })?;
    define_getter(vm, proto, "month", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        let d = zdt_parts(z)?.0;
        let (_, cm, _) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_int(i32::from(cm)))
    })?;
    define_getter(vm, proto, "monthCode", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        let d = zdt_parts(z)?.0;
        let (cy, cm, _) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        vm.heap.alloc_string(cal_month_code(&d.calendar, cy, cm))
    })?;
    define_getter(vm, proto, "day", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        let d = zdt_parts(z)?.0;
        let (_, _, cd) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_int(i32::from(cd)))
    })?;
    define_getter(vm, proto, "hour", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        Ok(JsValue::from_int(i32::from(zdt_parts(z)?.1.hour)))
    })?;
    define_getter(vm, proto, "minute", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        Ok(JsValue::from_int(i32::from(zdt_parts(z)?.1.minute)))
    })?;
    define_getter(vm, proto, "second", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        Ok(JsValue::from_int(i32::from(zdt_parts(z)?.1.second)))
    })?;
    define_getter(vm, proto, "millisecond", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        Ok(JsValue::from_int(i32::from(zdt_parts(z)?.1.millisecond)))
    })?;
    define_getter(vm, proto, "microsecond", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        Ok(JsValue::from_int(i32::from(zdt_parts(z)?.1.microsecond)))
    })?;
    define_getter(vm, proto, "nanosecond", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        Ok(JsValue::from_int(i32::from(zdt_parts(z)?.1.nanosecond)))
    })?;
    define_getter(vm, proto, "dayOfWeek", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        let d = zdt_parts(z)?.0;
        Ok(JsValue::from_int(i32::from(day_of_week(
            d.year, d.month, d.day,
        ))))
    })?;
    define_getter(vm, proto, "dayOfYear", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        let d = zdt_parts(z)?.0;
        let (cy, cm, cd) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_int(i32::from(cal_day_of_year(
            &d.calendar,
            cy,
            cm,
            cd,
        ))))
    })?;
    define_getter(vm, proto, "weekOfYear", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        if z.calendar != ISO_CALENDAR {
            return Ok(JsValue::undefined());
        }
        let d = zdt_parts(z)?.0;
        Ok(JsValue::from_int(i32::from(
            iso_week_of_year(d.year, d.month, d.day).0,
        )))
    })?;
    define_getter(vm, proto, "yearOfWeek", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        if z.calendar != ISO_CALENDAR {
            return Ok(JsValue::undefined());
        }
        let d = zdt_parts(z)?.0;
        Ok(JsValue::from_int(
            iso_week_of_year(d.year, d.month, d.day).1,
        ))
    })?;
    define_getter(vm, proto, "daysInWeek", |vm, t, _| {
        let _ = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        Ok(JsValue::from_int(7))
    })?;
    define_getter(vm, proto, "daysInMonth", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        let d = zdt_parts(z)?.0;
        let (cy, cm, _) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_int(i32::from(cal_days_in_month(
            &d.calendar,
            cy,
            cm,
        ))))
    })?;
    define_getter(vm, proto, "daysInYear", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        let d = zdt_parts(z)?.0;
        let (cy, _, _) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_int(i32::from(cal_days_in_year(
            &d.calendar,
            cy,
        ))))
    })?;
    define_getter(vm, proto, "monthsInYear", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        let d = zdt_parts(z)?.0;
        let (cy, _, _) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_int(i32::from(cal_months_in_year(
            &d.calendar,
            cy,
        ))))
    })?;
    define_getter(vm, proto, "inLeapYear", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        let d = zdt_parts(z)?.0;
        let (cy, _, _) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
        Ok(JsValue::from_bool(cal_is_leap_year(&d.calendar, cy)))
    })?;
    define_getter(vm, proto, "hoursInDay", |vm, t, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, t, "Temporal.ZonedDateTime")?;
        let (date, _, _) = zdt_parts(z)?;
        let today_ns = zdt_start_of_day_ns(&z.time_zone, &date)?;
        let tomorrow_days = epoch_days_from_ymd(date.year, date.month, date.day) + 1;
        let (ty, tm, td) = ymd_from_epoch_days(tomorrow_days);
        let tomorrow = TemporalPlainDateData {
            year: ty,
            month: tm,
            day: td,
            calendar: date.calendar,
        };
        let tomorrow_ns = zdt_start_of_day_ns(&z.time_zone, &tomorrow)?;
        Ok(JsValue::from_f64(
            ((tomorrow_ns - today_ns) as f64) / (NS_PER_HOUR as f64),
        ))
    })?;

    define_method(vm, proto, "with", 1, |vm, this, args| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, this, "Temporal.ZonedDateTime")?.clone();
        let (mut d, mut time, off) = zdt_parts(&z)?;
        let like = arg(args, 0);
        if !is_js_object(like) {
            return Err(EcmaError::TypeError(
                "ZonedDateTime.prototype.with requires an object argument".into(),
            ));
        }
        reject_temporal_like_calendar_tz(vm, like)?;
        let opts = arg(args, 1);
        // PrepareTemporalFields reads fields in alphabetical order before options.
        let day_opt = opt_prop_f64(vm, like, "day")?;
        let hour_opt = opt_prop_f64(vm, like, "hour")?;
        let micro_opt = opt_prop_f64(vm, like, "microsecond")?;
        let milli_opt = opt_prop_f64(vm, like, "millisecond")?;
        let minute_opt = opt_prop_f64(vm, like, "minute")?;
        let month_opt = opt_prop_f64(vm, like, "month")?;
        let mc_opt = opt_prop_month_code(vm, like)?;
        let nano_opt = opt_prop_f64(vm, like, "nanosecond")?;
        let off_opt_str = opt_prop_strict_offset_str(vm, like)?;
        let second_opt = opt_prop_f64(vm, like, "second")?;
        let year_opt = opt_prop_f64(vm, like, "year")?;
        let bad_opts = !opts.is_undefined() && !is_js_object(opts);
        let (disambiguation, offset_opt, overflow) = if bad_opts {
            ("compatible", "prefer", "constrain")
        } else {
            (
                parse_disambiguation(vm, opts)?,
                parse_offset_option(vm, opts)?,
                parse_overflow(vm, opts)?,
            )
        };
        let mut any_defined = false;
        if is_arithmetic_calendar(&d.calendar) {
            let (mut cy, mut cm, mut cd) = iso_to_cal_ymd(&d.calendar, d.year, d.month, d.day);
            let old_cy = cy;
            let old_cm = cm;
            if let Some(ey) = resolve_with_era_year(vm, like, &d.calendar, true)? {
                any_defined = true;
                cy = ey;
            }
            if let Some(v) = year_opt {
                any_defined = true;
                cy = v.trunc() as i32;
            }
            if month_opt.is_some() || mc_opt.is_some() {
                any_defined = true;
            }
            let max_m = i32::from(cal_months_in_year(&d.calendar, cy));
            match (month_opt, mc_opt.as_deref()) {
                (Some(v), Some(mc)) => {
                    let mi = v.trunc() as i32;
                    if mi < 1 || (mi > max_m && overflow == "reject") {
                        return Err(EcmaError::RangeError(format!("Invalid month: {mi}")));
                    }
                    let mc_m = parse_month_code_for_calendar(mc, &d.calendar, Some(cy), overflow)?;
                    if mi as u8 != mc_m {
                        return Err(EcmaError::RangeError(format!(
                            "month ({mi}) and monthCode ({mc}) do not match"
                        )));
                    }
                    cm = mi.min(max_m) as u8;
                }
                (Some(v), None) => {
                    let mi = v.trunc() as i32;
                    if mi < 1 || (mi > max_m && overflow == "reject") {
                        return Err(EcmaError::RangeError(format!("Invalid month: {mi}")));
                    }
                    cm = mi.min(max_m) as u8;
                }
                (None, Some(mc)) => {
                    cm = parse_month_code_for_calendar(mc, &d.calendar, Some(cy), overflow)?;
                }
                (None, None) => {
                    if cy != old_cy {
                        let mc = cal_month_code(&d.calendar, old_cy, old_cm);
                        cm = parse_month_code_for_calendar(&mc, &d.calendar, Some(cy), overflow)?;
                    }
                }
            }
            if let Some(v) = day_opt {
                any_defined = true;
                let di = v.trunc() as i32;
                if di < 1 {
                    return Err(EcmaError::RangeError(format!("Invalid day: {di}")));
                }
                cd = di.min(255) as u8;
            }
            let max_d = cal_days_in_month(&d.calendar, cy, cm);
            if cd > max_d {
                if overflow == "reject" {
                    return Err(EcmaError::RangeError(format!("Invalid day: {cd}")));
                }
                cd = max_d;
            }
            let (y, m, day) = cal_to_iso_ymd(&d.calendar, cy, cm, cd);
            d.year = y;
            d.month = m;
            d.day = day;
        } else {
            let era_year = resolve_with_era_year(vm, like, &d.calendar, false)?;
            if let Some(v) = year_opt {
                any_defined = true;
                let yi = iso_year_from_calendar_year(&d.calendar, v.trunc() as i32);
                if let Some(ey) = era_year
                    && ey != yi
                {
                    return Err(EcmaError::RangeError(format!(
                        "year ({yi}) does not match era/eraYear"
                    )));
                }
                d.year = yi;
            } else if let Some(ey) = era_year {
                any_defined = true;
                d.year = ey;
            }
            if month_opt.is_some() || mc_opt.is_some() {
                any_defined = true;
            }
            let max_m = i32::from(cal_months_in_year(&d.calendar, d.year));
            match (month_opt, mc_opt.as_deref()) {
                (Some(v), Some(mc)) => {
                    let mi = v.trunc() as i32;
                    if mi < 1 || (mi > max_m && overflow == "reject") {
                        return Err(EcmaError::RangeError(format!("Invalid month: {mi}")));
                    }
                    let mc_m =
                        parse_month_code_for_calendar(mc, &d.calendar, Some(d.year), overflow)?;
                    if mi as u8 != mc_m {
                        return Err(EcmaError::RangeError(format!(
                            "month ({mi}) and monthCode ({mc}) do not match"
                        )));
                    }
                    d.month = mi.min(max_m) as u8;
                }
                (Some(v), None) => {
                    let mi = v.trunc() as i32;
                    if mi < 1 || (mi > max_m && overflow == "reject") {
                        return Err(EcmaError::RangeError(format!("Invalid month: {mi}")));
                    }
                    d.month = mi.min(max_m) as u8;
                }
                (None, Some(mc)) => {
                    d.month =
                        parse_month_code_for_calendar(mc, &d.calendar, Some(d.year), overflow)?;
                }
                (None, None) => {}
            }
            if let Some(v) = day_opt {
                any_defined = true;
                let di = v.trunc() as i32;
                if di < 1 {
                    return Err(EcmaError::RangeError(format!("Invalid day: {di}")));
                }
                d.day = di.min(255) as u8;
            }
            let max_d = days_in_month(d.year, d.month);
            if d.day > max_d {
                if overflow == "reject" {
                    return Err(EcmaError::RangeError(format!("Invalid day: {}", d.day)));
                }
                d.day = max_d;
            }
        }
        let clamp_time = |name: &str, v: f64, max: i32| -> EcmaResult<i32> {
            let i = v.trunc() as i32;
            if i < 0 {
                return Err(EcmaError::RangeError(format!("Invalid {name}: {i}")));
            }
            if i > max {
                if overflow == "reject" {
                    return Err(EcmaError::RangeError(format!("Invalid {name}: {i}")));
                }
                return Ok(max);
            }
            Ok(i)
        };
        if let Some(v) = hour_opt {
            any_defined = true;
            time.hour = clamp_time("hour", v, 23)? as u8;
        }
        if let Some(v) = minute_opt {
            any_defined = true;
            time.minute = clamp_time("minute", v, 59)? as u8;
        }
        if let Some(v) = second_opt {
            any_defined = true;
            time.second = clamp_time("second", v, 59)? as u8;
        }
        if let Some(v) = milli_opt {
            any_defined = true;
            time.millisecond = clamp_time("millisecond", v, 999)? as u16;
        }
        if let Some(v) = micro_opt {
            any_defined = true;
            time.microsecond = clamp_time("microsecond", v, 999)? as u16;
        }
        if let Some(v) = nano_opt {
            any_defined = true;
            time.nanosecond = clamp_time("nanosecond", v, 999)? as u16;
        }
        let mut explicit_offset: Option<(i128, String)> = None;
        if let Some(off_s) = off_opt_str {
            any_defined = true;
            let parsed_off = parse_numeric_utc_offset_ns(&off_s, true)?;
            explicit_offset = Some((parsed_off, off_s));
        }
        if !any_defined {
            return Err(EcmaError::TypeError(
                "ZonedDateTime.prototype.with object must contain at least one Temporal field"
                    .into(),
            ));
        }
        validate_iso_date(d.year, d.month, d.day)?;
        validate_iso_time(&time)?;
        let parsed_off = explicit_offset
            .as_ref()
            .map(|(o, s)| (*o, s.as_str()))
            .or(Some((off, "")));
        let epoch_ns = if explicit_offset.is_none() {
            zdt_local_with_offset_opt(
                &z.time_zone,
                off,
                &d,
                &time,
                Some((off, "")),
                if offset_opt == "ignore" {
                    "ignore"
                } else {
                    "prefer"
                },
                disambiguation,
            )?
        } else {
            zdt_local_with_offset_opt(
                &z.time_zone,
                off,
                &d,
                &time,
                parsed_off,
                offset_opt,
                disambiguation,
            )?
        };
        if bad_opts {
            ensure_options_object(opts)?;
        }
        alloc_with_data(
            vm,
            "ZonedDateTime",
            TemporalZonedDateTimeData {
                epoch_ns,
                time_zone: z.time_zone,
                calendar: z.calendar,
            },
        )
    })?;
    define_method(vm, proto, "withPlainTime", 0, |vm, this, args| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, this, "Temporal.ZonedDateTime")?.clone();
        let (d, _, off) = zdt_parts(&z)?;
        let epoch_ns = if args.is_empty() || arg(args, 0).is_undefined() {
            zdt_start_of_day_ns(&z.time_zone, &d)?
        } else {
            let time = to_plain_time_data(vm, arg(args, 0))?;
            zdt_local_to_epoch_ns(&z.time_zone, off, &d, &time, "compatible")?
        };
        alloc_with_data(
            vm,
            "ZonedDateTime",
            TemporalZonedDateTimeData {
                epoch_ns,
                time_zone: z.time_zone,
                calendar: z.calendar,
            },
        )
    })?;
    define_method(vm, proto, "withTimeZone", 1, |vm, this, args| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, this, "Temporal.ZonedDateTime")?.clone();
        let raw_tz = to_tz_id_arg(vm, arg(args, 0))?;
        let (tz, _) = canonicalize_tz_id(&raw_tz)?;
        alloc_with_data(
            vm,
            "ZonedDateTime",
            TemporalZonedDateTimeData {
                epoch_ns: z.epoch_ns,
                time_zone: tz,
                calendar: z.calendar,
            },
        )
    })?;
    define_method(vm, proto, "withCalendar", 1, |vm, this, args| {
        let mut z =
            get_host::<TemporalZonedDateTimeData>(vm, this, "Temporal.ZonedDateTime")?.clone();
        z.calendar = to_calendar_arg(vm, arg(args, 0))?;
        alloc_with_data(vm, "ZonedDateTime", z)
    })?;
    define_method(vm, proto, "add", 1, |vm, this, args| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, this, "Temporal.ZonedDateTime")?.clone();
        let dur = to_duration_data(vm, arg(args, 0))?;
        let overflow = parse_overflow(vm, arg(args, 1))?;
        let has_date = dur.years != 0.0 || dur.months != 0.0 || dur.weeks != 0.0 || dur.days != 0.0;
        let epoch_ns = if has_date {
            let (d, time, off) = zdt_parts(&z)?;
            let d_next = add_date_duration(&d, &dur, overflow)?;
            zdt_local_to_epoch_ns(&z.time_zone, off, &d_next, &time, "compatible")?
                + duration_time_ns(&dur, false)
        } else {
            z.epoch_ns + duration_time_ns(&dur, false)
        };
        if epoch_ns.abs() > MAX_INSTANT_NS {
            return Err(EcmaError::RangeError("ZonedDateTime out of range".into()));
        }
        alloc_with_data(
            vm,
            "ZonedDateTime",
            TemporalZonedDateTimeData {
                epoch_ns,
                time_zone: z.time_zone,
                calendar: z.calendar,
            },
        )
    })?;
    define_method(vm, proto, "subtract", 1, |vm, this, args| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, this, "Temporal.ZonedDateTime")?.clone();
        let dur = to_duration_data(vm, arg(args, 0))?;
        let overflow = parse_overflow(vm, arg(args, 1))?;
        let has_date = dur.years != 0.0 || dur.months != 0.0 || dur.weeks != 0.0 || dur.days != 0.0;
        let epoch_ns = if has_date {
            let (d, time, off) = zdt_parts(&z)?;
            let neg = TemporalDurationData {
                years: -dur.years,
                months: -dur.months,
                weeks: -dur.weeks,
                days: -dur.days,
                ..Default::default()
            };
            let d_next = add_date_duration(&d, &neg, overflow)?;
            zdt_local_to_epoch_ns(&z.time_zone, off, &d_next, &time, "compatible")?
                - duration_time_ns(&dur, false)
        } else {
            z.epoch_ns - duration_time_ns(&dur, false)
        };
        if epoch_ns.abs() > MAX_INSTANT_NS {
            return Err(EcmaError::RangeError("ZonedDateTime out of range".into()));
        }
        alloc_with_data(
            vm,
            "ZonedDateTime",
            TemporalZonedDateTimeData {
                epoch_ns,
                time_zone: z.time_zone,
                calendar: z.calendar,
            },
        )
    })?;
    define_method(vm, proto, "until", 1, |vm, this, args| {
        let az = get_host::<TemporalZonedDateTimeData>(vm, this, "Temporal.ZonedDateTime")?.clone();
        let bz = to_zoned_date_time_data(vm, arg(args, 0))?;
        if az.calendar != bz.calendar {
            return Err(EcmaError::RangeError(format!(
                "Cannot compute difference between calendars {} and {}",
                az.calendar, bz.calendar
            )));
        }
        let opts = parse_diff_options(vm, arg(args, 1), "hour", "nanosecond", 0, 9)?;
        if matches!(opts.largest_unit, "year" | "month" | "week" | "day")
            && canonical_iana_tz(&az.time_zone) != canonical_iana_tz(&bz.time_zone)
        {
            return Err(EcmaError::RangeError(format!(
                "Cannot compute difference between time zones {} and {}",
                az.time_zone, bz.time_zone
            )));
        }
        if matches!(opts.largest_unit, "year" | "month" | "week" | "day")
            && matches!(
                opts.smallest_unit,
                "hour" | "minute" | "second" | "millisecond" | "microsecond"
            )
            && az.epoch_ns != bz.epoch_ns
        {
            let abs_diff = (bz.epoch_ns - az.epoch_ns).unsigned_abs();
            if abs_diff % (NS_PER_DAY as u128) != 0 {
                let step: i128 = if bz.epoch_ns > az.epoch_ns { 1 } else { -1 };
                let whole_days = (abs_diff / (NS_PER_DAY as u128)) as i128;
                let next_day_end = az
                    .epoch_ns
                    .checked_add(step * (whole_days + 1) * NS_PER_DAY)
                    .ok_or_else(|| {
                        EcmaError::RangeError(
                            "ZonedDateTime difference rounding out of range".into(),
                        )
                    })?;
                if !(-MAX_INSTANT_NS..=MAX_INSTANT_NS).contains(&next_day_end) {
                    return Err(EcmaError::RangeError(
                        "ZonedDateTime difference rounding out of range".into(),
                    ));
                }
            }
        }
        if opts.smallest_unit == "day" && az.epoch_ns != bz.epoch_ns {
            let inc = NS_PER_DAY
                .checked_mul(opts.rounding_increment)
                .ok_or_else(|| EcmaError::RangeError("roundingIncrement overflow".into()))?;
            let abs_diff = (bz.epoch_ns - az.epoch_ns).unsigned_abs();
            if abs_diff % (inc as u128) != 0 {
                let step: i128 = if bz.epoch_ns > az.epoch_ns { 1 } else { -1 };
                let quot = (abs_diff / (inc as u128)) as i128;
                let next_end = quot
                    .checked_add(1)
                    .and_then(|q| q.checked_mul(inc))
                    .and_then(|d| d.checked_mul(step))
                    .and_then(|d| az.epoch_ns.checked_add(d))
                    .ok_or_else(|| {
                        EcmaError::RangeError(
                            "ZonedDateTime difference rounding out of range".into(),
                        )
                    })?;
                if !(-MAX_INSTANT_NS..=MAX_INSTANT_NS).contains(&next_end) {
                    return Err(EcmaError::RangeError(
                        "ZonedDateTime difference rounding out of range".into(),
                    ));
                }
            }
        }
        if matches!(opts.largest_unit, "year" | "month" | "week" | "day") {
            let out = difference_zdt_with_tz(&az, &bz, &opts, false)?;
            return alloc_with_data(vm, "Duration", out);
        }
        let mut diff = bz.epoch_ns - az.epoch_ns;
        if let Some(smallest_ns) = unit_to_ns(opts.smallest_unit) {
            let inc = smallest_ns
                .checked_mul(opts.rounding_increment)
                .ok_or_else(|| EcmaError::RangeError("roundingIncrement overflow".into()))?;
            diff = round_i128_mode(diff, inc, opts.rounding_mode);
        }
        let largest_ns = unit_to_ns(opts.largest_unit).unwrap_or(NS_PER_DAY);
        alloc_with_data(vm, "Duration", balance_duration_from_ns(diff, largest_ns))
    })?;
    define_method(vm, proto, "since", 1, |vm, this, args| {
        let az = get_host::<TemporalZonedDateTimeData>(vm, this, "Temporal.ZonedDateTime")?.clone();
        let bz = to_zoned_date_time_data(vm, arg(args, 0))?;
        if az.calendar != bz.calendar {
            return Err(EcmaError::RangeError(format!(
                "Cannot compute difference between calendars {} and {}",
                az.calendar, bz.calendar
            )));
        }
        let opts = parse_diff_options(vm, arg(args, 1), "hour", "nanosecond", 0, 9)?;
        if matches!(opts.largest_unit, "year" | "month" | "week" | "day")
            && canonical_iana_tz(&az.time_zone) != canonical_iana_tz(&bz.time_zone)
        {
            return Err(EcmaError::RangeError(format!(
                "Cannot compute difference between time zones {} and {}",
                az.time_zone, bz.time_zone
            )));
        }
        if matches!(opts.largest_unit, "year" | "month" | "week" | "day")
            && matches!(
                opts.smallest_unit,
                "hour" | "minute" | "second" | "millisecond" | "microsecond"
            )
            && az.epoch_ns != bz.epoch_ns
        {
            let abs_diff = (bz.epoch_ns - az.epoch_ns).unsigned_abs();
            if abs_diff % (NS_PER_DAY as u128) != 0 {
                let step: i128 = if bz.epoch_ns > az.epoch_ns { 1 } else { -1 };
                let whole_days = (abs_diff / (NS_PER_DAY as u128)) as i128;
                let next_day_end = az
                    .epoch_ns
                    .checked_add(step * (whole_days + 1) * NS_PER_DAY)
                    .ok_or_else(|| {
                        EcmaError::RangeError(
                            "ZonedDateTime difference rounding out of range".into(),
                        )
                    })?;
                if !(-MAX_INSTANT_NS..=MAX_INSTANT_NS).contains(&next_day_end) {
                    return Err(EcmaError::RangeError(
                        "ZonedDateTime difference rounding out of range".into(),
                    ));
                }
            }
        }
        if opts.smallest_unit == "day" && az.epoch_ns != bz.epoch_ns {
            let inc = NS_PER_DAY
                .checked_mul(opts.rounding_increment)
                .ok_or_else(|| EcmaError::RangeError("roundingIncrement overflow".into()))?;
            let abs_diff = (bz.epoch_ns - az.epoch_ns).unsigned_abs();
            if abs_diff % (inc as u128) != 0 {
                let step: i128 = if bz.epoch_ns > az.epoch_ns { 1 } else { -1 };
                let quot = (abs_diff / (inc as u128)) as i128;
                let next_end = quot
                    .checked_add(1)
                    .and_then(|q| q.checked_mul(inc))
                    .and_then(|d| d.checked_mul(step))
                    .and_then(|d| az.epoch_ns.checked_add(d))
                    .ok_or_else(|| {
                        EcmaError::RangeError(
                            "ZonedDateTime difference rounding out of range".into(),
                        )
                    })?;
                if !(-MAX_INSTANT_NS..=MAX_INSTANT_NS).contains(&next_end) {
                    return Err(EcmaError::RangeError(
                        "ZonedDateTime difference rounding out of range".into(),
                    ));
                }
            }
        }
        if matches!(opts.largest_unit, "year" | "month" | "week" | "day") {
            let out = difference_zdt_with_tz(&az, &bz, &opts, true)?;
            return alloc_with_data(vm, "Duration", out);
        }
        let mut diff = az.epoch_ns - bz.epoch_ns;
        if let Some(smallest_ns) = unit_to_ns(opts.smallest_unit) {
            let inc = smallest_ns
                .checked_mul(opts.rounding_increment)
                .ok_or_else(|| EcmaError::RangeError("roundingIncrement overflow".into()))?;
            diff = round_i128_mode(diff, inc, opts.rounding_mode);
        }
        let largest_ns = unit_to_ns(opts.largest_unit).unwrap_or(NS_PER_DAY);
        alloc_with_data(vm, "Duration", balance_duration_from_ns(diff, largest_ns))
    })?;
    define_method(vm, proto, "round", 1, |vm, this, args| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, this, "Temporal.ZonedDateTime")?.clone();
        let (smallest, _, r_inc, r_mode) = parse_round_options(vm, arg(args, 0))?;
        let unit =
            smallest.ok_or_else(|| EcmaError::RangeError("smallestUnit is required".into()))?;
        let unit_ns = unit_to_ns(&unit)
            .ok_or_else(|| EcmaError::RangeError(format!("Invalid unit: {unit}")))?;
        if let Some((canon_unit, _)) = unit_rank(&unit) {
            if canon_unit == "day" && r_inc != 1 {
                return Err(EcmaError::RangeError(format!(
                    "roundingIncrement {r_inc} is invalid for smallestUnit day"
                )));
            }
            validate_duration_rounding_increment(r_inc, canon_unit)?;
        }
        let inc = unit_ns
            .checked_mul(r_inc)
            .ok_or_else(|| EcmaError::RangeError("roundingIncrement overflow".into()))?;
        let rounded = if unit == "day" || unit == "days" {
            let (d, _t, off) = zdt_parts(&z)?;
            let (day_start, next_day_start) = if load_tz_data(&z.time_zone).is_some() {
                let ds = zdt_start_of_day_ns(&z.time_zone, &d)?;
                let next_days = epoch_days_from_ymd(d.year, d.month, d.day) + 1;
                let (ny, nm, nd) = ymd_from_epoch_days(next_days);
                let next_d = TemporalPlainDateData {
                    year: ny,
                    month: nm,
                    day: nd,
                    calendar: d.calendar.clone(),
                };
                let nds = zdt_start_of_day_ns(&z.time_zone, &next_d)?;
                (ds, nds)
            } else {
                let ds = i128::from(epoch_days_from_ymd(d.year, d.month, d.day))
                    .checked_mul(NS_PER_DAY)
                    .and_then(|v| v.checked_sub(off))
                    .ok_or_else(|| {
                        EcmaError::RangeError("ZonedDateTime day start out of range".into())
                    })?;
                let nds = ds.checked_add(NS_PER_DAY).ok_or_else(|| {
                    EcmaError::RangeError("ZonedDateTime next day start out of range".into())
                })?;
                (ds, nds)
            };
            let day_length = next_day_start.checked_sub(day_start).ok_or_else(|| {
                EcmaError::RangeError("ZonedDateTime day length out of range".into())
            })?;
            if day_start.abs() > MAX_INSTANT_NS
                || next_day_start.abs() > MAX_INSTANT_NS
                || day_length <= 0
            {
                return Err(EcmaError::RangeError(
                    "Upper bound for day rounding is out of range".into(),
                ));
            }
            let rem = z.epoch_ns - day_start;
            let round_up = if rem == 0 {
                false
            } else {
                round_progress_up(false, rem as u128, day_length as u128, true, r_mode)
            };
            if round_up { next_day_start } else { day_start }
        } else {
            round_i128_as_if_positive(z.epoch_ns, inc, r_mode)
        };
        if rounded.abs() > MAX_INSTANT_NS {
            return Err(EcmaError::RangeError(
                "ZonedDateTime rounded outside valid range".into(),
            ));
        }
        let rounded_off = tz_offset_ns_at(&z.time_zone, rounded)?;
        let (rounded_d, _) = epoch_ns_to_date_time(rounded, rounded_off, &z.calendar);
        validate_iso_date(rounded_d.year, rounded_d.month, rounded_d.day)?;
        alloc_with_data(
            vm,
            "ZonedDateTime",
            TemporalZonedDateTimeData {
                epoch_ns: rounded,
                time_zone: z.time_zone,
                calendar: z.calendar,
            },
        )
    })?;
    define_method(vm, proto, "equals", 1, |vm, this, args| {
        let a = get_host::<TemporalZonedDateTimeData>(vm, this, "Temporal.ZonedDateTime")?.clone();
        let b = to_zoned_date_time_data(vm, arg(args, 0))?;
        let tz_eq = canonical_iana_tz(&a.time_zone) == canonical_iana_tz(&b.time_zone);
        Ok(JsValue::from_bool(
            a.epoch_ns == b.epoch_ns && tz_eq && a.calendar == b.calendar,
        ))
    })?;
    define_method(vm, proto, "toInstant", 0, |vm, this, _| {
        let ns =
            get_host::<TemporalZonedDateTimeData>(vm, this, "Temporal.ZonedDateTime")?.epoch_ns;
        alloc_with_data(vm, "Instant", TemporalInstantData { epoch_ns: ns })
    })?;
    define_method(vm, proto, "toPlainDate", 0, |vm, this, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, this, "Temporal.ZonedDateTime")?;
        alloc_with_data(vm, "PlainDate", zdt_parts(z)?.0)
    })?;
    define_method(vm, proto, "toPlainTime", 0, |vm, this, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, this, "Temporal.ZonedDateTime")?;
        alloc_with_data(vm, "PlainTime", zdt_parts(z)?.1)
    })?;
    define_method(vm, proto, "toPlainDateTime", 0, |vm, this, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, this, "Temporal.ZonedDateTime")?;
        let (date, time, _) = zdt_parts(z)?;
        alloc_with_data(
            vm,
            "PlainDateTime",
            TemporalPlainDateTimeData { date, time },
        )
    })?;
    define_method(vm, proto, "getTimeZoneTransition", 1, |vm, this, args| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, this, "Temporal.ZonedDateTime")?.clone();
        let param = arg(args, 0);
        if param.is_undefined() {
            return Err(EcmaError::TypeError(
                "direction is required for getTimeZoneTransition".into(),
            ));
        }
        let direction = if let Some(s) = vm.heap.as_str(param) {
            s.into_owned()
        } else if is_js_object(param) {
            let dir_v = vm.get_property(param, "direction")?;
            if dir_v.is_undefined() {
                return Err(EcmaError::RangeError(
                    "direction option is required for getTimeZoneTransition".into(),
                ));
            }
            vm.to_js_string(dir_v)?
        } else {
            return Err(EcmaError::TypeError(
                "Invalid direction for getTimeZoneTransition".into(),
            ));
        };
        if direction != "next" && direction != "previous" {
            return Err(EcmaError::RangeError(format!(
                "Invalid direction for getTimeZoneTransition: {direction}"
            )));
        }
        if let Some(tz) = load_tz_data(&z.time_zone) {
            let trans = if direction == "next" {
                tz.next_transition(z.epoch_ns)
            } else {
                tz.previous_transition(z.epoch_ns)
            };
            if let Some(epoch_ns) = trans {
                return alloc_with_data(
                    vm,
                    "ZonedDateTime",
                    TemporalZonedDateTimeData {
                        epoch_ns,
                        time_zone: z.time_zone,
                        calendar: z.calendar,
                    },
                );
            }
        }
        Ok(JsValue::null())
    })?;
    define_method(vm, proto, "startOfDay", 0, |vm, this, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, this, "Temporal.ZonedDateTime")?.clone();
        let (date, _, _) = zdt_parts(&z)?;
        let epoch_ns = zdt_start_of_day_ns(&z.time_zone, &date)?;
        alloc_with_data(
            vm,
            "ZonedDateTime",
            TemporalZonedDateTimeData {
                epoch_ns,
                time_zone: z.time_zone,
                calendar: z.calendar,
            },
        )
    })?;
    define_method(vm, proto, "toString", 0, |vm, this, args| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, this, "Temporal.ZonedDateTime")?.clone();
        let opt = arg(args, 0);
        ensure_options_object(opt)?;
        let calendar_name = parse_calendar_name(vm, opt)?;
        let mut precision = ToStringPrecision::Auto;
        let (show_offset, rounding_mode, smallest_unit_raw, tz_name_opt) = if opt.is_undefined() {
            ("auto", "trunc", None, "auto")
        } else {
            let fsd_val = vm.get_property(opt, "fractionalSecondDigits")?;
            if !fsd_val.is_undefined() {
                if let Some(n) = fsd_val.as_number() {
                    let floored = n.floor();
                    if !floored.is_finite() || !(0.0..=9.0).contains(&floored) {
                        return Err(EcmaError::RangeError(
                            "fractionalSecondDigits must be between 0 and 9".into(),
                        ));
                    }
                    precision = ToStringPrecision::Digits(floored as u8);
                } else if fsd_val
                    .as_handle()
                    .is_some_and(|h| h.kind() == HeapKind::Symbol)
                {
                    return Err(EcmaError::TypeError(
                        "Cannot convert a Symbol value to a string".into(),
                    ));
                } else {
                    let s = vm.to_js_string(fsd_val)?;
                    if s != "auto" {
                        return Err(EcmaError::RangeError(format!(
                            "Invalid fractionalSecondDigits: {s}"
                        )));
                    }
                }
            }
            (
                parse_show_offset(vm, opt)?,
                parse_rounding_mode_default(vm, opt, "trunc")?,
                opt_prop_str(vm, opt, "smallestUnit")?,
                parse_time_zone_name(vm, opt)?,
            )
        };
        let rounding_increment_ns = if let Some(su) = smallest_unit_raw {
            match su.as_str() {
                "minute" | "minutes" => {
                    precision = ToStringPrecision::Minute;
                    NS_PER_MIN
                }
                "second" | "seconds" => {
                    precision = ToStringPrecision::Digits(0);
                    NS_PER_SEC
                }
                "millisecond" | "milliseconds" => {
                    precision = ToStringPrecision::Digits(3);
                    NS_PER_MS
                }
                "microsecond" | "microseconds" => {
                    precision = ToStringPrecision::Digits(6);
                    NS_PER_US
                }
                "nanosecond" | "nanoseconds" => {
                    precision = ToStringPrecision::Digits(9);
                    1
                }
                _ => {
                    return Err(EcmaError::RangeError(format!(
                        "Invalid smallestUnit for toString: {su}"
                    )));
                }
            }
        } else {
            match precision {
                ToStringPrecision::Auto => 1,
                ToStringPrecision::Minute => NS_PER_MIN,
                ToStringPrecision::Digits(d) => 10i128.pow(9 - u32::from(d)),
            }
        };
        let rounded_ns =
            round_i128_as_if_positive(z.epoch_ns, rounding_increment_ns, rounding_mode);
        let off = tz_offset_ns_at(&z.time_zone, rounded_ns)?;
        let (d, t) = epoch_ns_to_date_time(rounded_ns, off, &z.calendar);
        let offset_str = if show_offset == "never" {
            String::new()
        } else {
            format_offset_ns(off)
        };
        let tz_annotation = match tz_name_opt {
            "never" => String::new(),
            "critical" => format!("[!{}]", z.time_zone),
            _ => format!("[{}]", z.time_zone),
        };
        let base = format!(
            "{}T{}{}{}",
            format_iso_date(&d),
            format_iso_time_with_precision(&t, precision),
            offset_str,
            tz_annotation
        );
        let s = append_calendar_annotation(base, &z.calendar, calendar_name);
        vm.heap.alloc_string(s)
    })?;
    define_method(vm, proto, "toJSON", 0, |vm, this, _| {
        let z = get_host::<TemporalZonedDateTimeData>(vm, this, "Temporal.ZonedDateTime")?;
        let s = append_calendar_annotation(format_zdt_iso(z)?, &z.calendar, "auto");
        vm.heap.alloc_string(s)
    })?;
    define_method(vm, proto, "toLocaleString", 0, zdt_to_locale_string)?;
    define_method(vm, proto, "valueOf", 0, value_of_throws)?;
    Ok(())
}
