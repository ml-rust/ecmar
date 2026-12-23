//! Arbitrary-precision BigInt representation.

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};

/// Maximum supported bit length for `pow` and shifts (`2^20` bits).
const MAX_BIGINT_BITS: u64 = 1 << 20;

/// Heap-allocated arbitrary-precision integer magnitude and sign.
#[derive(Clone, Debug)]
pub struct LargeBigInt {
    /// Sign flag (`true` for negative; never `true` for zero).
    pub(crate) neg: bool,
    /// Little-endian 64-bit magnitude limbs; invariant: no trailing zeros, never fits in `i128`.
    pub(crate) limbs: Vec<u64>,
}

/// Arbitrary-precision ECMAScript BigInt with inline `i128` fast path.
#[derive(Clone, Debug)]
pub enum JsBigInt {
    /// Inline signed 128-bit integer.
    Small(i128),
    /// Heap-allocated integer outside `i128::MIN..=i128::MAX`.
    Large(Box<LargeBigInt>),
}

/// Stack-allocated magnitude view for a [`JsBigInt`] without allocating for `Small`.
enum MagView<'a> {
    Small {
        neg: bool,
        buf: [u64; 2],
        len: usize,
    },
    Large {
        neg: bool,
        limbs: &'a [u64],
    },
}

impl<'a> MagView<'a> {
    fn of(v: &'a JsBigInt) -> Self {
        match v {
            JsBigInt::Small(x) => {
                let (neg, buf, len) = i128_to_mag_limbs(*x);
                Self::Small { neg, buf, len }
            }
            JsBigInt::Large(l) => Self::Large {
                neg: l.neg,
                limbs: &l.limbs,
            },
        }
    }

    fn sign_and_limbs(&self) -> (bool, &[u64]) {
        match self {
            Self::Small { neg, buf, len } => (*neg, &buf[..*len]),
            Self::Large { neg, limbs } => (*neg, limbs),
        }
    }
}

fn i128_to_mag_limbs(v: i128) -> (bool, [u64; 2], usize) {
    let neg = v < 0;
    let mag = v.unsigned_abs();
    if mag == 0 {
        (false, [0, 0], 0)
    } else if mag <= u128::from(u64::MAX) {
        (neg, [mag as u64, 0], 1)
    } else {
        (neg, [mag as u64, (mag >> 64) as u64], 2)
    }
}

fn trim_zeros(limbs: &mut Vec<u64>) {
    while let Some(&0) = limbs.last() {
        limbs.pop();
    }
}

fn cmp_mag(a: &[u64], b: &[u64]) -> Ordering {
    match a.len().cmp(&b.len()) {
        Ordering::Equal => {
            for i in (0..a.len()).rev() {
                match a[i].cmp(&b[i]) {
                    Ordering::Equal => continue,
                    ord => return ord,
                }
            }
            Ordering::Equal
        }
        ord => ord,
    }
}

fn bit_len_mag(limbs: &[u64]) -> u64 {
    match limbs.last() {
        None | Some(&0) => 0,
        Some(&top) => ((limbs.len() - 1) as u64) * 64 + u64::from(64 - top.leading_zeros()),
    }
}

fn add_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
    let max_len = a.len().max(b.len());
    let mut out = Vec::with_capacity(max_len + 1);
    let mut carry = 0u128;
    for i in 0..max_len {
        let ai = u128::from(a.get(i).copied().unwrap_or(0));
        let bi = u128::from(b.get(i).copied().unwrap_or(0));
        let sum = ai + bi + carry;
        out.push(sum as u64);
        carry = sum >> 64;
    }
    if carry != 0 {
        out.push(carry as u64);
    }
    out
}

/// Computes `a - b` on magnitudes, assuming `cmp_mag(a, b) != Ordering::Less`.
fn sub_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = Vec::with_capacity(a.len());
    let mut borrow = 0u64;
    for (i, &ai) in a.iter().enumerate() {
        let bi = b.get(i).copied().unwrap_or(0);
        let (d1, b1) = ai.overflowing_sub(bi);
        let (d2, b2) = d1.overflowing_sub(borrow);
        out.push(d2);
        borrow = u64::from(b1 || b2);
    }
    trim_zeros(&mut out);
    out
}

fn add_signed_mag(aneg: bool, a: &[u64], bneg: bool, b: &[u64]) -> JsBigInt {
    if aneg == bneg {
        JsBigInt::from_sign_limbs(aneg, add_mag(a, b))
    } else {
        match cmp_mag(a, b) {
            Ordering::Equal => JsBigInt::Small(0),
            Ordering::Greater => JsBigInt::from_sign_limbs(aneg, sub_mag(a, b)),
            Ordering::Less => JsBigInt::from_sign_limbs(bneg, sub_mag(b, a)),
        }
    }
}

fn mul_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0u64; a.len() + b.len()];
    for (i, &ai_u64) in a.iter().enumerate() {
        let ai = u128::from(ai_u64);
        if ai == 0 {
            continue;
        }
        let mut carry = 0u128;
        for (j, &bj_u64) in b.iter().enumerate() {
            let prod = ai * u128::from(bj_u64) + u128::from(out[i + j]) + carry;
            out[i + j] = prod as u64;
            carry = prod >> 64;
        }
        out[i + b.len()] = carry as u64;
    }
    trim_zeros(&mut out);
    out
}

/// Multiplies `limbs` by `mul` and adds `add` in place.
fn mul_add_u64(limbs: &mut Vec<u64>, mul: u64, add: u64) {
    let m = u128::from(mul);
    let mut carry = u128::from(add);
    for limb in limbs.iter_mut() {
        let prod = u128::from(*limb) * m + carry;
        *limb = prod as u64;
        carry = prod >> 64;
    }
    if carry != 0 {
        limbs.push(carry as u64);
    }
    trim_zeros(limbs);
}

/// Divides `limbs` by non-zero `divisor` in place, returning the remainder.
fn div_rem_u64_in_place(limbs: &mut Vec<u64>, divisor: u64) -> u64 {
    let d = u128::from(divisor);
    let mut rem = 0u128;
    for limb in limbs.iter_mut().rev() {
        let cur = (rem << 64) | u128::from(*limb);
        *limb = (cur / d) as u64;
        rem = cur % d;
    }
    trim_zeros(limbs);
    rem as u64
}

/// Divides magnitude `u` by non-empty magnitude `v` using single-limb fast path
/// or Knuth Algorithm D (base `2^64`).
fn div_rem_mag(u: &[u64], v: &[u64]) -> (Vec<u64>, Vec<u64>) {
    match cmp_mag(u, v) {
        Ordering::Less => return (Vec::new(), u.to_vec()),
        Ordering::Equal => return (vec![1], Vec::new()),
        Ordering::Greater => {}
    }

    if v.len() == 1 {
        let d = u128::from(v[0]);
        let mut q = vec![0u64; u.len()];
        let mut rem = 0u128;
        for i in (0..u.len()).rev() {
            let cur = (rem << 64) | u128::from(u[i]);
            q[i] = (cur / d) as u64;
            rem = cur % d;
        }
        trim_zeros(&mut q);
        let r = if rem == 0 {
            Vec::new()
        } else {
            vec![rem as u64]
        };
        return (q, r);
    }

    let n = v.len();
    let m = u.len() - n;
    let shift = v[n - 1].leading_zeros();

    let mut vn = vec![0u64; n];
    let mut un = vec![0u64; m + n + 1];
    if shift == 0 {
        vn.copy_from_slice(v);
        un[..m + n].copy_from_slice(u);
    } else {
        let rshift = 64 - shift;
        let mut carry = 0u64;
        for i in 0..n {
            vn[i] = (v[i] << shift) | carry;
            carry = v[i] >> rshift;
        }
        carry = 0;
        for i in 0..(m + n) {
            un[i] = (u[i] << shift) | carry;
            carry = u[i] >> rshift;
        }
        un[m + n] = carry;
    }

    let vn_hi = u128::from(vn[n - 1]);
    let vn_lo = u128::from(vn[n - 2]);
    let base: u128 = 1u128 << 64;
    let mut q = vec![0u64; m + 1];

    for j in (0..=m).rev() {
        let top = (u128::from(un[j + n]) << 64) | u128::from(un[j + n - 1]);
        let mut qhat = top / vn_hi;
        let mut rhat = top % vn_hi;
        while qhat >= base || qhat * vn_lo > (rhat << 64) + u128::from(un[j + n - 2]) {
            qhat -= 1;
            rhat += vn_hi;
            if rhat >= base {
                break;
            }
        }

        let mut borrow = 0u128;
        for i in 0..n {
            let p = qhat * u128::from(vn[i]) + borrow;
            let lo = p as u64;
            borrow = p >> 64;
            let (diff, b) = un[j + i].overflowing_sub(lo);
            un[j + i] = diff;
            if b {
                borrow += 1;
            }
        }
        let (top_diff, underflow) = un[j + n].overflowing_sub(borrow as u64);
        un[j + n] = top_diff;

        if underflow || (borrow >> 64) != 0 {
            qhat -= 1;
            let mut carry = 0u128;
            for i in 0..n {
                let sum = u128::from(un[j + i]) + u128::from(vn[i]) + carry;
                un[j + i] = sum as u64;
                carry = sum >> 64;
            }
            un[j + n] = un[j + n].wrapping_add(carry as u64);
        }

        q[j] = qhat as u64;
    }

    let mut r = vec![0u64; n];
    if shift == 0 {
        r.copy_from_slice(&un[..n]);
    } else {
        let rshift = 64 - shift;
        for i in 0..n - 1 {
            r[i] = (un[i] >> shift) | (un[i + 1] << rshift);
        }
        r[n - 1] = un[n - 1] >> shift;
    }

    trim_zeros(&mut q);
    trim_zeros(&mut r);
    (q, r)
}

/// Decrements a non-empty magnitude by 1.
fn sub_one_mag(limbs: &[u64]) -> Vec<u64> {
    let mut out = limbs.to_vec();
    for limb in &mut out {
        if *limb > 0 {
            *limb -= 1;
            break;
        }
        *limb = u64::MAX;
    }
    trim_zeros(&mut out);
    out
}

/// Increments a magnitude by 1.
fn add_one_mag(limbs: &mut Vec<u64>) {
    let mut carry = true;
    for limb in limbs.iter_mut() {
        if !carry {
            break;
        }
        let (next, c) = limb.overflowing_add(1);
        *limb = next;
        carry = c;
    }
    if carry {
        limbs.push(1);
    }
}

fn shl_mag(limbs: &[u64], bits: u64) -> Vec<u64> {
    if limbs.is_empty() || bits == 0 {
        return limbs.to_vec();
    }
    let limb_shift = (bits / 64) as usize;
    let bit_shift = (bits % 64) as u32;
    let mut out = vec![0u64; limbs.len() + limb_shift + usize::from(bit_shift != 0)];
    if bit_shift == 0 {
        out[limb_shift..limb_shift + limbs.len()].copy_from_slice(limbs);
    } else {
        let rshift = 64 - bit_shift;
        let mut carry = 0u64;
        for (i, &limb) in limbs.iter().enumerate() {
            out[limb_shift + i] = (limb << bit_shift) | carry;
            carry = limb >> rshift;
        }
        out[limb_shift + limbs.len()] = carry;
    }
    trim_zeros(&mut out);
    out
}

fn shr_mag(limbs: &[u64], bits: u64) -> Vec<u64> {
    if limbs.is_empty() || bits == 0 {
        return limbs.to_vec();
    }
    let limb_shift = (bits / 64) as usize;
    if limb_shift >= limbs.len() {
        return Vec::new();
    }
    let bit_shift = (bits % 64) as u32;
    let new_len = limbs.len() - limb_shift;
    let mut out = vec![0u64; new_len];
    if bit_shift == 0 {
        out.copy_from_slice(&limbs[limb_shift..]);
    } else {
        let lshift = 64 - bit_shift;
        for i in 0..new_len {
            let lo = limbs[limb_shift + i] >> bit_shift;
            let hi = limbs
                .get(limb_shift + i + 1)
                .map_or(0, |&next| next << lshift);
            out[i] = lo | hi;
        }
    }
    trim_zeros(&mut out);
    out
}

/// Gets bit `bit_idx` from little-endian magnitude limbs.
fn get_bit_mag(limbs: &[u64], bit_idx: u64) -> bool {
    let limb_idx = (bit_idx / 64) as usize;
    let offset = (bit_idx % 64) as u32;
    limbs
        .get(limb_idx)
        .is_some_and(|&limb| ((limb >> offset) & 1) != 0)
}

/// Extracts `count` bits starting down from `top_bit` (inclusive) as a `u64`.
/// `count` must be in `1..=64`.
fn extract_top_bits(limbs: &[u64], bit_len: u64, count: u32) -> u64 {
    debug_assert!((1..=64).contains(&count));
    let mut result = 0u64;
    let start_bit = bit_len - 1;
    for i in 0..u64::from(count) {
        result <<= 1;
        if i <= start_bit && get_bit_mag(limbs, start_bit - i) {
            result |= 1;
        }
    }
    result
}

fn is_js_whitespace(c: char) -> bool {
    matches!(
        c,
        '\t' | '\n' | '\x0B' | '\x0C' | '\r' | ' ' | '\u{00A0}' | '\u{1680}' | '\u{2000}'
            ..='\u{200A}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202F}'
                | '\u{205F}'
                | '\u{3000}'
                | '\u{FEFF}'
    )
}

fn digit_value(b: u8, radix: u32) -> Option<u32> {
    let v = match b {
        b'0'..=b'9' => u32::from(b - b'0'),
        b'a'..=b'z' => u32::from(b - b'a') + 10,
        b'A'..=b'Z' => u32::from(b - b'A') + 10,
        _ => return None,
    };
    (v < radix).then_some(v)
}

fn max_u64_chunk_radix(radix: u32) -> (u64, usize) {
    let r = u64::from(radix);
    let mut base = 1u64;
    let mut digits = 0usize;
    while let Some(next) = base.checked_mul(r) {
        base = next;
        digits += 1;
    }
    (base, digits)
}

impl JsBigInt {
    /// Canonical constructor that strips trailing zero limbs and normalizes
    /// any value fitting in `i128::MIN..=i128::MAX` to [`JsBigInt::Small`].
    pub(crate) fn from_sign_limbs(neg: bool, mut limbs: Vec<u64>) -> Self {
        trim_zeros(&mut limbs);
        match limbs.len() {
            0 => Self::Small(0),
            1 => {
                let mag = i128::from(limbs[0]);
                Self::Small(if neg { -mag } else { mag })
            }
            2 => {
                let mag = u128::from(limbs[0]) | (u128::from(limbs[1]) << 64);
                let max_pos = i128::MAX as u128;
                let min_neg_mag = 1u128 << 127;
                if !neg && mag <= max_pos {
                    Self::Small(mag as i128)
                } else if neg && mag == min_neg_mag {
                    Self::Small(i128::MIN)
                } else if neg && mag < min_neg_mag {
                    Self::Small(-(mag as i128))
                } else {
                    Self::Large(Box::new(LargeBigInt { neg, limbs }))
                }
            }
            _ => Self::Large(Box::new(LargeBigInt { neg, limbs })),
        }
    }

    /// Creates a `JsBigInt` from an `i128`.
    #[allow(dead_code)]
    pub(crate) const fn from_i128(v: i128) -> Self {
        Self::Small(v)
    }

    /// Creates a `JsBigInt` from a `u128`.
    pub(crate) fn from_u128(v: u128) -> Self {
        if v <= i128::MAX as u128 {
            Self::Small(v as i128)
        } else {
            Self::Large(Box::new(LargeBigInt {
                neg: false,
                limbs: vec![v as u64, (v >> 64) as u64],
            }))
        }
    }

    /// Creates a `JsBigInt` from an `i64`.
    #[allow(dead_code)]
    pub(crate) const fn from_i64(v: i64) -> Self {
        Self::Small(v as i128)
    }

    /// Creates a `JsBigInt` from a `u64`.
    #[allow(dead_code)]
    pub(crate) const fn from_u64(v: u64) -> Self {
        Self::Small(v as i128)
    }

    /// Creates a `JsBigInt` from an exact finite integral `f64`.
    /// Returns `None` for `NaN`, `±Infinity`, and non-integer values.
    pub(crate) fn from_f64_exact(f: f64) -> Option<Self> {
        if !f.is_finite() {
            return None;
        }
        if f == 0.0 {
            return Some(Self::Small(0));
        }
        let bits = f.to_bits();
        let neg = (bits >> 63) != 0;
        let exp_bits = ((bits >> 52) & 0x7ff) as i32;
        if exp_bits == 0 {
            // Subnormal non-zero values satisfy 0 < |f| < 1.
            return None;
        }
        let exp = exp_bits - 1023;
        if exp < 0 {
            return None;
        }
        let frac = bits & ((1u64 << 52) - 1);
        let sig = (1u64 << 52) | frac;
        let shift = exp - 52;
        if shift < 0 {
            let rshift = (-shift) as u32;
            if (sig & ((1u64 << rshift) - 1)) != 0 {
                return None;
            }
            let val = i128::from(sig >> rshift);
            Some(Self::Small(if neg { -val } else { val }))
        } else {
            let shift_u64 = shift as u64;
            if shift_u64 <= 75 {
                let mag = u128::from(sig) << shift_u64;
                if mag <= i128::MAX as u128 {
                    let val = mag as i128;
                    Some(Self::Small(if neg { -val } else { val }))
                } else if neg && mag == (1u128 << 127) {
                    Some(Self::Small(i128::MIN))
                } else {
                    Some(Self::from_sign_limbs(
                        neg,
                        vec![mag as u64, (mag >> 64) as u64],
                    ))
                }
            } else {
                Some(Self::from_sign_limbs(neg, shl_mag(&[sig], shift_u64)))
            }
        }
    }

    /// Parses a signed integer string in the given radix (`2..=36`).
    pub(crate) fn parse_radix(s: &str, radix: u32) -> Option<Self> {
        if !(2..=36).contains(&radix) || s.is_empty() {
            return None;
        }
        let bytes = s.as_bytes();
        let (neg, digits) = match bytes[0] {
            b'-' => (true, &bytes[1..]),
            b'+' => (false, &bytes[1..]),
            _ => (false, bytes),
        };
        if digits.is_empty() {
            return None;
        }
        let mut limbs = Vec::new();
        let mut chunk_val = 0u64;
        let mut chunk_mul = 1u64;
        let (_, max_digits) = max_u64_chunk_radix(radix);
        let mut chunk_len = 0usize;
        let r = u64::from(radix);

        for &b in digits {
            let d = digit_value(b, radix)?;
            chunk_val = chunk_val * r + u64::from(d);
            chunk_mul *= r;
            chunk_len += 1;
            if chunk_len == max_digits {
                mul_add_u64(&mut limbs, chunk_mul, chunk_val);
                if bit_len_mag(&limbs) > MAX_BIGINT_BITS {
                    return None;
                }
                chunk_val = 0;
                chunk_mul = 1;
                chunk_len = 0;
            }
        }
        if chunk_len > 0 {
            mul_add_u64(&mut limbs, chunk_mul, chunk_val);
            if bit_len_mag(&limbs) > MAX_BIGINT_BITS {
                return None;
            }
        }
        Some(Self::from_sign_limbs(neg, limbs))
    }

    /// Parses a string according to ECMAScript `StringToBigInt`.
    pub(crate) fn parse_js_str(s: &str) -> Option<Self> {
        let trimmed = s.trim_matches(is_js_whitespace);
        if trimmed.is_empty() {
            return Some(Self::Small(0));
        }
        if let Some(rest) = trimmed
            .strip_prefix("0x")
            .or_else(|| trimmed.strip_prefix("0X"))
        {
            if rest.starts_with(['+', '-']) {
                return None;
            }
            return Self::parse_radix(rest, 16);
        }
        if let Some(rest) = trimmed
            .strip_prefix("0o")
            .or_else(|| trimmed.strip_prefix("0O"))
        {
            if rest.starts_with(['+', '-']) {
                return None;
            }
            return Self::parse_radix(rest, 8);
        }
        if let Some(rest) = trimmed
            .strip_prefix("0b")
            .or_else(|| trimmed.strip_prefix("0B"))
        {
            if rest.starts_with(['+', '-']) {
                return None;
            }
            return Self::parse_radix(rest, 2);
        }
        Self::parse_radix(trimmed, 10)
    }

    /// Formats this integer in the given radix (`2..=36`), using lowercase digits.
    pub(crate) fn to_str_radix(&self, radix: u32) -> String {
        if !(2..=36).contains(&radix) {
            return String::new();
        }
        if self.is_zero() {
            return "0".to_owned();
        }
        let view = MagView::of(self);
        let (neg, src_limbs) = view.sign_and_limbs();
        let (chunk_base, chunk_digits) = max_u64_chunk_radix(radix);
        let mut limbs = src_limbs.to_vec();
        let mut chunks = Vec::new();
        while !limbs.is_empty() {
            chunks.push(div_rem_u64_in_place(&mut limbs, chunk_base));
        }
        let mut out = String::new();
        if neg {
            out.push('-');
        }
        const DIGITS: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";
        let r = u64::from(radix);
        let mut buf = [b'0'; 64];

        for (idx, &chunk) in chunks.iter().rev().enumerate() {
            let mut val = chunk;
            let mut pos = buf.len();
            if val == 0 {
                pos -= 1;
                buf[pos] = b'0';
            } else {
                while val > 0 {
                    pos -= 1;
                    buf[pos] = DIGITS[(val % r) as usize];
                    val /= r;
                }
            }
            if idx > 0 {
                let written = buf.len() - pos;
                for _ in written..chunk_digits {
                    out.push('0');
                }
            }
            for &b in &buf[pos..] {
                out.push(b as char);
            }
        }
        out
    }

    /// Returns `true` if this value is `0n`.
    pub(crate) fn is_zero(&self) -> bool {
        matches!(self, Self::Small(0))
    }

    /// Returns `true` if this value is strictly negative.
    pub(crate) fn is_neg(&self) -> bool {
        match self {
            Self::Small(v) => *v < 0,
            Self::Large(l) => l.neg,
        }
    }

    /// Returns the inline `i128` value if it fits in `i128::MIN..=i128::MAX`.
    #[allow(dead_code)]
    pub(crate) const fn as_i128(&self) -> Option<i128> {
        match self {
            Self::Small(v) => Some(*v),
            Self::Large(_) => None,
        }
    }

    /// Converts this integer to `f64` using IEEE-754 round-to-nearest-even.
    pub(crate) fn to_f64(&self) -> f64 {
        match self {
            Self::Small(v) => *v as f64,
            Self::Large(l) => {
                let bl = bit_len_mag(&l.limbs);
                if bl > 1024 {
                    return if l.neg {
                        f64::NEG_INFINITY
                    } else {
                        f64::INFINITY
                    };
                }
                let mut sig = extract_top_bits(&l.limbs, bl, 53);
                let mut exp = (bl as i32) - 1;
                if bl > 53 {
                    let round_idx = bl - 54;
                    let round_bit = get_bit_mag(&l.limbs, round_idx);
                    let mut sticky = false;
                    if round_idx > 0 {
                        let full_limbs = (round_idx / 64) as usize;
                        let rem_bits = (round_idx % 64) as u32;
                        for &limb in &l.limbs[..full_limbs] {
                            if limb != 0 {
                                sticky = true;
                                break;
                            }
                        }
                        if !sticky && rem_bits > 0 {
                            let mask = (1u64 << rem_bits) - 1;
                            if l.limbs
                                .get(full_limbs)
                                .is_some_and(|&limb| (limb & mask) != 0)
                            {
                                sticky = true;
                            }
                        }
                    }
                    if round_bit && (sticky || (sig & 1) != 0) {
                        sig += 1;
                        if sig == (1u64 << 53) {
                            sig >>= 1;
                            exp += 1;
                        }
                    }
                }
                if exp > 1023 {
                    return if l.neg {
                        f64::NEG_INFINITY
                    } else {
                        f64::INFINITY
                    };
                }
                let sign = if l.neg { 1u64 << 63 } else { 0 };
                let exp_bits = ((exp + 1023) as u64) << 52;
                let frac = sig & ((1u64 << 52) - 1);
                f64::from_bits(sign | exp_bits | frac)
            }
        }
    }

    /// Wraps this integer to a signed 64-bit value (two's complement).
    pub(crate) fn to_i64_wrapping(&self) -> i64 {
        self.to_u64_wrapping() as i64
    }

    /// Wraps this integer to an unsigned 64-bit value (two's complement).
    pub(crate) fn to_u64_wrapping(&self) -> u64 {
        match self {
            Self::Small(v) => *v as u64,
            Self::Large(l) => {
                let lo = l.limbs.first().copied().unwrap_or(0);
                if l.neg { lo.wrapping_neg() } else { lo }
            }
        }
    }

    /// ECMAScript `BigInt.asUintN(bits, self)`.
    pub(crate) fn as_uint_n(&self, bits: u64) -> Result<Self, &'static str> {
        if bits == 0 || self.is_zero() {
            return Ok(Self::Small(0));
        }
        let view = MagView::of(self);
        let (neg, mag) = view.sign_and_limbs();
        if !neg && bit_len_mag(mag) <= bits {
            return Ok(self.clone());
        }
        if neg && bits > MAX_BIGINT_BITS {
            return Err("Maximum BigInt size exceeded");
        }
        let full_limbs = (bits / 64) as usize;
        let rem_bits = (bits % 64) as u32;
        let total_limbs = full_limbs + usize::from(rem_bits != 0);
        let mm1_owned;
        let src = if neg {
            mm1_owned = sub_one_mag(mag);
            mm1_owned.as_slice()
        } else {
            mag
        };
        let mut out = Vec::with_capacity(total_limbs);
        for i in 0..total_limbs {
            let v = src.get(i).copied().unwrap_or(0);
            out.push(if neg { !v } else { v });
        }
        if rem_bits != 0
            && let Some(last) = out.last_mut()
        {
            *last &= (1u64 << rem_bits) - 1;
        }
        Ok(Self::from_sign_limbs(false, out))
    }

    /// ECMAScript `BigInt.asIntN(bits, self)`.
    pub(crate) fn as_int_n(&self, bits: u64) -> Result<Self, &'static str> {
        if bits == 0 || self.is_zero() {
            return Ok(Self::Small(0));
        }
        let view = MagView::of(self);
        let (neg, mag) = view.sign_and_limbs();
        if !neg {
            if bits > bit_len_mag(mag) {
                return Ok(self.clone());
            }
        } else {
            let mm1 = sub_one_mag(mag);
            if bits > bit_len_mag(&mm1) {
                return Ok(self.clone());
            }
        }
        let u = self.as_uint_n(bits)?;
        let uview = MagView::of(&u);
        let (_, umag) = uview.sign_and_limbs();
        if !get_bit_mag(umag, bits - 1) {
            return Ok(u);
        }
        // Negative result: -(2^bits - u) = -(bit_not_in_width(u) + 1).
        let full_limbs = (bits / 64) as usize;
        let rem_bits = (bits % 64) as u32;
        let total_limbs = full_limbs + usize::from(rem_bits != 0);
        let mut out = Vec::with_capacity(total_limbs);
        for i in 0..total_limbs {
            out.push(!umag.get(i).copied().unwrap_or(0));
        }
        if rem_bits != 0
            && let Some(last) = out.last_mut()
        {
            *last &= (1u64 << rem_bits) - 1;
        }
        add_one_mag(&mut out);
        Ok(Self::from_sign_limbs(true, out))
    }

    /// Approximate heap bytes owned by this value.
    pub(crate) fn approx_heap_bytes(&self) -> usize {
        match self {
            Self::Small(_) => 0,
            Self::Large(l) => {
                std::mem::size_of::<LargeBigInt>() + l.limbs.capacity() * std::mem::size_of::<u64>()
            }
        }
    }

    /// Exact addition.
    pub(crate) fn add(&self, rhs: &Self) -> Self {
        if let (Self::Small(a), Self::Small(b)) = (self, rhs)
            && let Some(sum) = a.checked_add(*b)
        {
            return Self::Small(sum);
        }
        let av = MagView::of(self);
        let bv = MagView::of(rhs);
        let (aneg, alimbs) = av.sign_and_limbs();
        let (bneg, blimbs) = bv.sign_and_limbs();
        add_signed_mag(aneg, alimbs, bneg, blimbs)
    }

    /// Exact subtraction.
    pub(crate) fn sub(&self, rhs: &Self) -> Self {
        if let (Self::Small(a), Self::Small(b)) = (self, rhs)
            && let Some(diff) = a.checked_sub(*b)
        {
            return Self::Small(diff);
        }
        let av = MagView::of(self);
        let bv = MagView::of(rhs);
        let (aneg, alimbs) = av.sign_and_limbs();
        let (bneg, blimbs) = bv.sign_and_limbs();
        add_signed_mag(aneg, alimbs, !bneg && !blimbs.is_empty(), blimbs)
    }

    /// Exact multiplication.
    pub(crate) fn mul(&self, rhs: &Self) -> Self {
        if let (Self::Small(a), Self::Small(b)) = (self, rhs)
            && let Some(prod) = a.checked_mul(*b)
        {
            return Self::Small(prod);
        }
        let av = MagView::of(self);
        let bv = MagView::of(rhs);
        let (aneg, alimbs) = av.sign_and_limbs();
        let (bneg, blimbs) = bv.sign_and_limbs();
        if alimbs.is_empty() || blimbs.is_empty() {
            return Self::Small(0);
        }
        Self::from_sign_limbs(aneg ^ bneg, mul_mag(alimbs, blimbs))
    }

    /// Exact truncated-toward-zero division and remainder.
    /// Returns `None` on division by zero.
    pub(crate) fn div_rem(&self, rhs: &Self) -> Option<(Self, Self)> {
        if rhs.is_zero() {
            return None;
        }
        if let (Self::Small(a), Self::Small(b)) = (self, rhs) {
            if *a == i128::MIN && *b == -1 {
                return Some((Self::from_u128(1u128 << 127), Self::Small(0)));
            }
            if let (Some(q), Some(r)) = (a.checked_div(*b), a.checked_rem(*b)) {
                return Some((Self::Small(q), Self::Small(r)));
            }
        }
        let av = MagView::of(self);
        let bv = MagView::of(rhs);
        let (aneg, alimbs) = av.sign_and_limbs();
        let (bneg, blimbs) = bv.sign_and_limbs();
        let (q_mag, r_mag) = div_rem_mag(alimbs, blimbs);
        let q = Self::from_sign_limbs(aneg ^ bneg, q_mag);
        let r = Self::from_sign_limbs(aneg, r_mag);
        Some((q, r))
    }

    /// Exact truncated-toward-zero division. Returns `None` on division by zero.
    pub(crate) fn div(&self, rhs: &Self) -> Option<Self> {
        self.div_rem(rhs).map(|(q, _)| q)
    }

    /// Exact truncated-toward-zero remainder. Returns `None` on division by zero.
    pub(crate) fn rem(&self, rhs: &Self) -> Option<Self> {
        self.div_rem(rhs).map(|(_, r)| r)
    }

    /// Exact unary negation.
    pub(crate) fn neg(&self) -> Self {
        match self {
            Self::Small(i128::MIN) => Self::from_u128(1u128 << 127),
            Self::Small(v) => Self::Small(-v),
            Self::Large(l) => Self::from_sign_limbs(!l.neg, l.limbs.clone()),
        }
    }

    /// Exact bitwise NOT (`!x == -(x + 1)`).
    pub(crate) fn bit_not(&self) -> Self {
        match self {
            Self::Small(v) => Self::Small(!v),
            Self::Large(l) => {
                let mut limbs = l.limbs.clone();
                if l.neg {
                    Self::from_sign_limbs(false, sub_one_mag(&limbs))
                } else {
                    add_one_mag(&mut limbs);
                    Self::from_sign_limbs(true, limbs)
                }
            }
        }
    }

    /// Exact exponentiation using binary exponentiation.
    pub(crate) fn pow(&self, exp: &Self) -> Result<Self, &'static str> {
        if exp.is_neg() {
            return Err("Exponent must be positive");
        }
        if exp.is_zero() {
            return Ok(Self::Small(1));
        }
        match self {
            Self::Small(0) => return Ok(Self::Small(0)),
            Self::Small(1) => return Ok(Self::Small(1)),
            Self::Small(-1) => {
                let odd = (exp.to_u64_wrapping() & 1) != 0;
                return Ok(Self::Small(if odd { -1 } else { 1 }));
            }
            _ => {}
        }
        let exp_u64 = match exp {
            Self::Small(v) if *v >= 0 && *v <= i128::from(u64::MAX) => *v as u64,
            _ => return Err("BigInt exceeds maximum bit length"),
        };
        let view = MagView::of(self);
        let (neg, mag) = view.sign_and_limbs();
        let base_bits = bit_len_mag(mag);
        // Conservative lower bound: |x|^exp has at least (base_bits - 1) * exp + 1 bits.
        if base_bits > 1 && (base_bits - 1).saturating_mul(exp_u64) >= MAX_BIGINT_BITS {
            return Err("BigInt exceeds maximum bit length");
        }

        let mut base = mag.to_vec();
        let mut result = vec![1u64];
        let mut e = exp_u64;
        while e > 0 {
            if (e & 1) != 0 {
                result = mul_mag(&result, &base);
                if bit_len_mag(&result) > MAX_BIGINT_BITS {
                    return Err("BigInt exceeds maximum bit length");
                }
            }
            e >>= 1;
            if e > 0 {
                base = mul_mag(&base, &base);
                if bit_len_mag(&base) > MAX_BIGINT_BITS {
                    return Err("BigInt exceeds maximum bit length");
                }
            }
        }
        let res_neg = neg && (exp_u64 & 1) != 0;
        Ok(Self::from_sign_limbs(res_neg, result))
    }

    fn bit_op(&self, rhs: &Self, op: fn(u64, u64) -> u64) -> Self {
        let av = MagView::of(self);
        let bv = MagView::of(rhs);
        let (aneg, amag) = av.sign_and_limbs();
        let (bneg, bmag) = bv.sign_and_limbs();

        let amm1_owned;
        let a_src = if aneg {
            amm1_owned = sub_one_mag(amag);
            amm1_owned.as_slice()
        } else {
            amag
        };
        let bmm1_owned;
        let b_src = if bneg {
            bmm1_owned = sub_one_mag(bmag);
            bmm1_owned.as_slice()
        } else {
            bmag
        };

        let sign_ext = |neg: bool| if neg { u64::MAX } else { 0 };
        let res_neg = op(sign_ext(aneg), sign_ext(bneg)) != 0;
        let max_len = a_src.len().max(b_src.len());
        let mut out = Vec::with_capacity(max_len + 1);
        for i in 0..max_len {
            let av_limb = a_src.get(i).copied().unwrap_or(0);
            let bv_limb = b_src.get(i).copied().unwrap_or(0);
            let a_twos = if aneg { !av_limb } else { av_limb };
            let b_twos = if bneg { !bv_limb } else { bv_limb };
            out.push(op(a_twos, b_twos));
        }

        if res_neg {
            for limb in &mut out {
                *limb = !*limb;
            }
            add_one_mag(&mut out);
        }
        Self::from_sign_limbs(res_neg, out)
    }

    /// Exact two's-complement bitwise AND.
    pub(crate) fn bit_and(&self, rhs: &Self) -> Self {
        if let (Self::Small(a), Self::Small(b)) = (self, rhs) {
            return Self::Small(a & b);
        }
        self.bit_op(rhs, |a, b| a & b)
    }

    /// Exact two's-complement bitwise OR.
    pub(crate) fn bit_or(&self, rhs: &Self) -> Self {
        if let (Self::Small(a), Self::Small(b)) = (self, rhs) {
            return Self::Small(a | b);
        }
        self.bit_op(rhs, |a, b| a | b)
    }

    /// Exact two's-complement bitwise XOR.
    pub(crate) fn bit_xor(&self, rhs: &Self) -> Self {
        if let (Self::Small(a), Self::Small(b)) = (self, rhs) {
            return Self::Small(a ^ b);
        }
        self.bit_op(rhs, |a, b| a ^ b)
    }

    fn shl_u64(&self, shift: u64) -> Result<Self, &'static str> {
        if shift == 0 || self.is_zero() {
            return Ok(self.clone());
        }
        if shift > MAX_BIGINT_BITS {
            return Err("BigInt shift exceeds maximum bit length");
        }
        let view = MagView::of(self);
        let (neg, mag) = view.sign_and_limbs();
        if bit_len_mag(mag).saturating_add(shift) > MAX_BIGINT_BITS {
            return Err("BigInt exceeds maximum bit length");
        }
        Ok(Self::from_sign_limbs(neg, shl_mag(mag, shift)))
    }

    fn shr_u64(&self, shift: u64) -> Result<Self, &'static str> {
        if shift == 0 || self.is_zero() {
            return Ok(self.clone());
        }
        if shift > MAX_BIGINT_BITS {
            return Err("BigInt shift exceeds maximum bit length");
        }
        let view = MagView::of(self);
        let (neg, mag) = view.sign_and_limbs();
        if !neg {
            Ok(Self::from_sign_limbs(false, shr_mag(mag, shift)))
        } else {
            let mm1 = sub_one_mag(mag);
            let mut shifted = shr_mag(&mm1, shift);
            add_one_mag(&mut shifted);
            Ok(Self::from_sign_limbs(true, shifted))
        }
    }

    /// Exact left shift (`<<`). Negative shift shifts right arithmetically.
    pub(crate) fn shl(&self, rhs: &Self) -> Result<Self, &'static str> {
        if rhs.is_zero() || self.is_zero() {
            return Ok(self.clone());
        }
        if let Self::Small(s) = rhs {
            if *s >= 0 && *s <= i128::from(MAX_BIGINT_BITS) {
                return self.shl_u64(*s as u64);
            }
            if *s < 0 && s.unsigned_abs() <= u128::from(MAX_BIGINT_BITS) {
                return self.shr_u64(s.unsigned_abs() as u64);
            }
        }
        Err("BigInt shift exceeds maximum bit length")
    }

    /// Exact arithmetic right shift (`>>`), flooring toward `-Infinity`.
    /// Negative shift shifts left.
    pub(crate) fn shr(&self, rhs: &Self) -> Result<Self, &'static str> {
        if rhs.is_zero() || self.is_zero() {
            return Ok(self.clone());
        }
        if let Self::Small(s) = rhs {
            if *s >= 0 && *s <= i128::from(MAX_BIGINT_BITS) {
                return self.shr_u64(*s as u64);
            }
            if *s < 0 && s.unsigned_abs() <= u128::from(MAX_BIGINT_BITS) {
                return self.shl_u64(s.unsigned_abs() as u64);
            }
        }
        Err("BigInt shift exceeds maximum bit length")
    }

    /// Exact comparison against an IEEE-754 `f64`. Returns `None` for `NaN`.
    pub(crate) fn cmp_f64(&self, f: f64) -> Option<Ordering> {
        if f.is_nan() {
            return None;
        }
        if f == f64::INFINITY {
            return Some(Ordering::Less);
        }
        if f == f64::NEG_INFINITY {
            return Some(Ordering::Greater);
        }
        if f == 0.0 {
            return Some(self.cmp(&Self::Small(0)));
        }
        let trunc = f.trunc();
        let int_big = Self::from_f64_exact(trunc)?;
        match self.cmp(&int_big) {
            Ordering::Equal => {
                if f > trunc {
                    Some(Ordering::Less)
                } else if f < trunc {
                    Some(Ordering::Greater)
                } else {
                    Some(Ordering::Equal)
                }
            }
            ord => Some(ord),
        }
    }
}

impl PartialEq for JsBigInt {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Small(a), Self::Small(b)) => a == b,
            (Self::Large(a), Self::Large(b)) => a.neg == b.neg && a.limbs == b.limbs,
            _ => false,
        }
    }
}

impl Eq for JsBigInt {}

impl PartialOrd for JsBigInt {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for JsBigInt {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Small(a), Self::Small(b)) => a.cmp(b),
            (Self::Small(_), Self::Large(b)) => {
                if b.neg {
                    Ordering::Greater
                } else {
                    Ordering::Less
                }
            }
            (Self::Large(a), Self::Small(_)) => {
                if a.neg {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }
            }
            (Self::Large(a), Self::Large(b)) => match (a.neg, b.neg) {
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
                (false, false) => cmp_mag(&a.limbs, &b.limbs),
                (true, true) => cmp_mag(&b.limbs, &a.limbs),
            },
        }
    }
}

impl Hash for JsBigInt {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Small(v) => {
                0u8.hash(state);
                v.hash(state);
            }
            Self::Large(l) => {
                1u8.hash(state);
                l.neg.hash(state);
                l.limbs.hash(state);
            }
        }
    }
}

impl fmt::Display for JsBigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_str_radix(10))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn i128_min_and_boundary_arithmetic() {
        let min = JsBigInt::from_i128(i128::MIN);
        let max = JsBigInt::from_i128(i128::MAX);
        let neg_one = JsBigInt::from_i128(-1);
        let one = JsBigInt::from_i128(1);
        let zero = JsBigInt::from_i128(0);

        let neg_min = min.neg();
        assert_eq!(neg_min, JsBigInt::from_u128(1u128 << 127));
        assert!(matches!(neg_min, JsBigInt::Large(_)));
        assert_eq!(neg_min.neg(), min);
        assert!(matches!(neg_min.neg(), JsBigInt::Small(i128::MIN)));

        assert_eq!(min.div(&neg_one).unwrap(), neg_min);
        assert_eq!(min.rem(&neg_one).unwrap(), zero);
        assert_eq!(min.div_rem(&neg_one).unwrap(), (neg_min.clone(), zero));

        let max_plus_one = max.add(&one);
        assert_eq!(max_plus_one, neg_min);
        assert_eq!(max_plus_one.sub(&one), max);
        assert!(matches!(max_plus_one.sub(&one), JsBigInt::Small(i128::MAX)));

        let min_minus_one = min.sub(&one);
        assert!(matches!(min_minus_one, JsBigInt::Large(_)));
        assert_eq!(min_minus_one.add(&one), min);
        assert!(matches!(
            min_minus_one.add(&one),
            JsBigInt::Small(i128::MIN)
        ));

        assert!(min.div(&JsBigInt::from_i128(0)).is_none());
        assert!(min.rem(&JsBigInt::from_i128(0)).is_none());
    }

    #[test]
    fn twos_complement_bitwise_and_shifts() {
        let big_pos = JsBigInt::from_i128(1)
            .shl(&JsBigInt::from_i128(200))
            .unwrap();
        let big_neg = big_pos.neg(); // -2^200
        let one = JsBigInt::from_i128(1);
        let neg_one = JsBigInt::from_i128(-1);

        // !x == -(x + 1)
        assert_eq!(big_pos.bit_not(), big_pos.add(&one).neg());
        assert_eq!(big_neg.bit_not(), big_neg.add(&one).neg());
        assert_eq!(neg_one.bit_not(), JsBigInt::from_i128(0));

        // & | ^ across Small and Large with negative sign extension
        assert_eq!(big_neg.bit_and(&neg_one), big_neg);
        assert_eq!(big_neg.bit_or(&neg_one), neg_one);
        assert_eq!(big_neg.bit_xor(&neg_one), big_neg.bit_not());
        assert_eq!(big_neg.bit_and(&big_pos), big_pos);
        assert_eq!(
            JsBigInt::from_i128(-2).bit_or(&JsBigInt::from_i128(1)),
            neg_one
        );
        assert_eq!(
            JsBigInt::from_i128(-2).bit_xor(&JsBigInt::from_i128(-3)),
            JsBigInt::from_i128(3)
        );
        assert_eq!(
            big_neg.sub(&one).bit_and(&JsBigInt::from_i128(0xff)),
            JsBigInt::from_i128(0xff)
        );

        // Arithmetic right shift floors toward -Infinity
        assert_eq!(
            JsBigInt::from_i128(-1).shr(&one).unwrap(),
            JsBigInt::from_i128(-1)
        );
        assert_eq!(
            JsBigInt::from_i128(-2).shr(&one).unwrap(),
            JsBigInt::from_i128(-1)
        );
        assert_eq!(
            JsBigInt::from_i128(-3).shr(&one).unwrap(),
            JsBigInt::from_i128(-2)
        );
        assert_eq!(big_neg.shr(&JsBigInt::from_i128(200)).unwrap(), neg_one);
        assert_eq!(big_neg.shr(&JsBigInt::from_i128(201)).unwrap(), neg_one);
        // Negative shift reverses direction
        assert_eq!(
            big_pos.shr(&JsBigInt::from_i128(-5)).unwrap(),
            big_pos.shl(&JsBigInt::from_i128(5)).unwrap()
        );
        assert_eq!(big_neg.shl(&JsBigInt::from_i128(-200)).unwrap(), neg_one);
        assert!(one.shl(&JsBigInt::from_i128(1 << 21)).is_err());
        assert!(one.shr(&JsBigInt::from_i128(1 << 21)).is_err());
    }

    #[test]
    fn as_int_n_and_as_uint_n() {
        let neg_one = JsBigInt::from_i128(-1);
        assert_eq!(neg_one.as_uint_n(0), Ok(JsBigInt::from_i128(0)));
        assert_eq!(neg_one.as_int_n(0), Ok(JsBigInt::from_i128(0)));
        assert_eq!(neg_one.as_uint_n(8), Ok(JsBigInt::from_i128(255)));
        assert_eq!(neg_one.as_int_n(8), Ok(JsBigInt::from_i128(-1)));
        assert_eq!(
            JsBigInt::from_i128(128).as_int_n(8),
            Ok(JsBigInt::from_i128(-128))
        );
        assert_eq!(
            JsBigInt::from_i128(127).as_int_n(8),
            Ok(JsBigInt::from_i128(127))
        );
        let big = JsBigInt::from_i128(1)
            .shl(&JsBigInt::from_i128(130))
            .unwrap()
            .neg();
        assert_eq!(big.as_uint_n(128), Ok(JsBigInt::from_i128(0)));
        assert_eq!(
            big.sub(&JsBigInt::from_i128(1)).as_int_n(128),
            Ok(neg_one.clone())
        );
        assert_eq!(
            JsBigInt::from_i128(1).as_int_n(9_007_199_254_740_991),
            Ok(JsBigInt::from_i128(1))
        );
        assert_eq!(neg_one.as_int_n(9_007_199_254_740_991), Ok(neg_one.clone()));
        assert_eq!(
            JsBigInt::from_i128(1).as_uint_n(9_007_199_254_740_991),
            Ok(JsBigInt::from_i128(1))
        );
        assert!(neg_one.as_uint_n(9_007_199_254_740_991).is_err());
    }

    #[test]
    fn f64_conversions_and_cmp() {
        assert_eq!(JsBigInt::from_f64_exact(f64::NAN), None);
        assert_eq!(JsBigInt::from_f64_exact(f64::INFINITY), None);
        assert_eq!(JsBigInt::from_f64_exact(1.5), None);
        assert_eq!(JsBigInt::from_f64_exact(0.5), None);
        assert_eq!(JsBigInt::from_f64_exact(-0.0), Some(JsBigInt::from_i128(0)));
        assert_eq!(
            JsBigInt::from_f64_exact(42.0),
            Some(JsBigInt::from_i128(42))
        );

        let two_1023 = JsBigInt::from_i128(1)
            .shl(&JsBigInt::from_i128(1023))
            .unwrap();
        assert_eq!(two_1023.to_f64(), 2.0_f64.powi(1023));
        assert_eq!(
            JsBigInt::from_f64_exact(2.0_f64.powi(1023)),
            Some(two_1023.clone())
        );

        let two_1024 = two_1023.shl(&JsBigInt::from_i128(1)).unwrap();
        assert_eq!(two_1024.to_f64(), f64::INFINITY);
        assert_eq!(two_1024.neg().to_f64(), f64::NEG_INFINITY);

        assert_eq!(JsBigInt::from_i128(5).cmp_f64(5.0), Some(Ordering::Equal));
        assert_eq!(JsBigInt::from_i128(5).cmp_f64(5.1), Some(Ordering::Less));
        assert_eq!(JsBigInt::from_i128(5).cmp_f64(4.9), Some(Ordering::Greater));
        assert_eq!(JsBigInt::from_i128(-5).cmp_f64(-4.9), Some(Ordering::Less));
        assert_eq!(
            JsBigInt::from_i128(-5).cmp_f64(-5.1),
            Some(Ordering::Greater)
        );
        assert_eq!(JsBigInt::from_i128(5).cmp_f64(f64::NAN), None);
        assert_eq!(
            JsBigInt::from_i128(5).cmp_f64(f64::INFINITY),
            Some(Ordering::Less)
        );
        assert_eq!(
            JsBigInt::from_i128(5).cmp_f64(f64::NEG_INFINITY),
            Some(Ordering::Greater)
        );
    }

    #[test]
    fn parse_and_format_radix() {
        assert_eq!(JsBigInt::parse_js_str("   "), Some(JsBigInt::from_i128(0)));
        assert_eq!(
            JsBigInt::parse_js_str("0xff"),
            Some(JsBigInt::from_i128(255))
        );
        assert_eq!(
            JsBigInt::parse_js_str("0o77"),
            Some(JsBigInt::from_i128(63))
        );
        assert_eq!(
            JsBigInt::parse_js_str("0b1010"),
            Some(JsBigInt::from_i128(10))
        );
        assert_eq!(JsBigInt::parse_js_str("-0xff"), None);
        assert_eq!(JsBigInt::parse_js_str("+0b1"), None);

        let dec = "-12345678901234567890123456789012345678901234567890";
        let v = JsBigInt::parse_js_str(dec).unwrap();
        assert_eq!(v.to_str_radix(10), dec);
        assert_eq!(v.to_string(), dec);
        let hex = v.to_str_radix(16);
        assert_eq!(JsBigInt::parse_radix(&hex, 16), Some(v.clone()));
        let bin = v.to_str_radix(2);
        assert_eq!(JsBigInt::parse_radix(&bin, 2), Some(v.clone()));
        let b36 = v.to_str_radix(36);
        assert_eq!(JsBigInt::parse_radix(&b36, 36), Some(v));
    }

    #[test]
    fn pow_semantics() {
        let two = JsBigInt::from_i128(2);
        let res = two.pow(&JsBigInt::from_i128(256)).unwrap();
        assert_eq!(
            res.to_str_radix(16),
            "10000000000000000000000000000000000000000000000000000000000000000"
        );
        assert!(two.pow(&JsBigInt::from_i128(-1)).is_err());
        assert_eq!(
            JsBigInt::from_i128(0).pow(&JsBigInt::from_i128(0)).unwrap(),
            JsBigInt::from_i128(1)
        );
        assert_eq!(
            JsBigInt::from_i128(-3)
                .pow(&JsBigInt::from_i128(3))
                .unwrap(),
            JsBigInt::from_i128(-27)
        );
    }

    #[test]
    fn b45_secp256k1_modpow_checksum() {
        fn modpow(mut base: JsBigInt, mut exp: JsBigInt, modulus: &JsBigInt) -> JsBigInt {
            let mut result = JsBigInt::from_i128(1);
            let zero = JsBigInt::from_i128(0);
            let one = JsBigInt::from_i128(1);
            while exp > zero {
                if !exp.bit_and(&one).is_zero() {
                    result = result.mul(&base).rem(modulus).unwrap();
                }
                base = base.mul(&base).rem(modulus).unwrap();
                exp = exp.shr(&one).unwrap();
            }
            result
        }

        let p = JsBigInt::parse_js_str(
            "0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2f",
        )
        .unwrap();
        let gx = JsBigInt::parse_js_str(
            "0x79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798",
        )
        .unwrap();
        let gy = JsBigInt::parse_js_str(
            "0x483ada7726a3c4655da4fbfc0e1108a8fd17b448a68554199c47d08ffb10d4b8",
        )
        .unwrap();

        let mut a = gx;
        let mut b = gy;
        for _ in 0..5000 {
            a = a.mul(&b).rem(&p).unwrap();
            b = b.mul(&b).add(&a).rem(&p).unwrap();
        }
        let inv = modpow(a.clone(), p.sub(&JsBigInt::from_i128(2)), &p);
        let one = a.mul(&inv).rem(&p).unwrap();
        let mut mix = a
            .bit_xor(&b.shr(&JsBigInt::from_i128(3)).unwrap())
            .bit_xor(&inv);
        let mask = JsBigInt::from_i128(0xffffff);
        let shift = JsBigInt::from_i128(24);
        let zero = JsBigInt::from_i128(0);
        let mut sum: i32 = 0;
        while mix > zero {
            let low = mix.bit_and(&mask).to_i64_wrapping() as i32;
            sum = sum.wrapping_mul(31).wrapping_add(low);
            mix = mix.shr(&shift).unwrap();
        }
        let checksum = sum.wrapping_add(one.to_i64_wrapping() as i32);
        assert_eq!(checksum, 1_661_741_262);
    }
}
