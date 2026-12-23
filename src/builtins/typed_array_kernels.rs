//! Byte-level element kernels shared by `TypedArray` and `DataView` builtins.
//!
//! Kernels operate on borrowed buffer bytes and never allocate on the JS heap. `TypedArray`
//! storage is little-endian; `DataView` passes its own byte order.

use std::cmp::Ordering;

use super::typed_array::{f16_to_f64, f64_to_f16};
use crate::heap::TypedArrayKind;

/// One decoded element.
#[derive(Debug, Clone, Copy)]
pub(super) enum Elem {
    /// Integer kinds up to 32 bits signed.
    Int(i32),
    /// `Uint32`, boxed as a Smi when it fits.
    U32(u32),
    /// Floating-point kinds, always boxed as a double.
    Float(f64),
    /// `BigInt64` and `BigUint64`.
    Big(i128),
}

impl Elem {
    /// The element as a Number; `BigInt` elements yield `0.0`.
    #[inline]
    pub(super) fn as_f64(self) -> f64 {
        match self {
            Self::Int(v) => f64::from(v),
            Self::U32(v) => f64::from(v),
            Self::Float(v) => v,
            Self::Big(_) => 0.0,
        }
    }

    /// The element as a `BigInt`; Number elements yield `0`.
    #[inline]
    pub(super) fn as_big(self) -> i128 {
        match self {
            Self::Big(v) => v,
            _ => 0,
        }
    }
}

/// `ToUint32`: truncate, then reduce modulo 2^32.
#[inline]
pub(super) fn to_uint32(num: f64) -> u32 {
    // `as i64` truncates toward zero and is exact for every magnitude below 2^63.
    if num.abs() < 9_223_372_036_854_775_808.0 {
        num as i64 as u32
    } else if num.is_finite() {
        num.rem_euclid(4_294_967_296.0) as u32
    } else {
        0
    }
}

/// `ToInt32`.
#[inline]
pub(super) fn to_int32(num: f64) -> i32 {
    to_uint32(num) as i32
}

/// `ToUint8`.
#[inline]
pub(super) fn to_uint8(num: f64) -> u8 {
    to_uint32(num) as u8
}

/// `ToUint8Clamp`: saturate, rounding ties to even.
#[inline]
pub(super) fn to_uint8_clamped(num: f64) -> u8 {
    if num.is_nan() || num <= 0.0 {
        return 0;
    }
    if num >= 255.0 {
        return 255;
    }
    num.round_ties_even() as u8
}

/// Decodes the element at the start of `bytes`, or `None` if `bytes` is too short.
#[inline]
pub(super) fn decode(bytes: &[u8], kind: TypedArrayKind, le: bool) -> Option<Elem> {
    macro_rules! load {
        ($t:ty) => {{
            let raw = *bytes.first_chunk()?;
            if le {
                <$t>::from_le_bytes(raw)
            } else {
                <$t>::from_be_bytes(raw)
            }
        }};
    }
    Some(match kind {
        TypedArrayKind::Int8 => Elem::Int(i32::from(*bytes.first()? as i8)),
        TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => {
            Elem::Int(i32::from(*bytes.first()?))
        }
        TypedArrayKind::Int16 => Elem::Int(i32::from(load!(i16))),
        TypedArrayKind::Uint16 => Elem::Int(i32::from(load!(u16))),
        TypedArrayKind::Int32 => Elem::Int(load!(i32)),
        TypedArrayKind::Uint32 => Elem::U32(load!(u32)),
        TypedArrayKind::Float16 => Elem::Float(f16_to_f64(load!(u16))),
        TypedArrayKind::Float32 => Elem::Float(f64::from(load!(f32))),
        TypedArrayKind::Float64 => Elem::Float(load!(f64)),
        TypedArrayKind::BigInt64 => Elem::Big(i128::from(load!(i64))),
        TypedArrayKind::BigUint64 => Elem::Big(i128::from(load!(u64))),
    })
}

/// Encodes `num` (Number kinds) or `bi` (`BigInt` kinds) at the start of `dst`.
///
/// Does nothing if `dst` is shorter than one element.
#[inline]
pub(super) fn encode(dst: &mut [u8], kind: TypedArrayKind, num: f64, bi: i128, le: bool) {
    macro_rules! store {
        ($v:expr) => {{
            let v = $v;
            if let Some(d) = dst.first_chunk_mut() {
                *d = if le { v.to_le_bytes() } else { v.to_be_bytes() };
            }
        }};
    }
    match kind {
        TypedArrayKind::Int8 | TypedArrayKind::Uint8 => store!(to_uint8(num)),
        TypedArrayKind::Uint8Clamped => store!(to_uint8_clamped(num)),
        TypedArrayKind::Int16 | TypedArrayKind::Uint16 => store!(to_uint32(num) as u16),
        TypedArrayKind::Int32 | TypedArrayKind::Uint32 => store!(to_uint32(num)),
        TypedArrayKind::Float16 => store!(f64_to_f16(num)),
        TypedArrayKind::Float32 => store!(num as f32),
        TypedArrayKind::Float64 => store!(num),
        TypedArrayKind::BigInt64 | TypedArrayKind::BigUint64 => store!(bi as u64),
    }
}

/// Returns `true` when converting `src` elements to `dst` preserves every byte.
pub(super) fn bytes_identical(src: TypedArrayKind, dst: TypedArrayKind) -> bool {
    use TypedArrayKind as K;
    src == dst
        || matches!(
            (src, dst),
            (K::Int8, K::Uint8)
                | (K::Uint8, K::Int8 | K::Uint8Clamped)
                | (K::Uint8Clamped, K::Int8 | K::Uint8)
                | (K::Int16, K::Uint16)
                | (K::Uint16, K::Int16)
                | (K::Int32, K::Uint32)
                | (K::Uint32, K::Int32)
                | (K::BigInt64, K::BigUint64)
                | (K::BigUint64, K::BigInt64)
        )
}

/// Converts the elements of `src` into `dst`. The two slices never alias.
pub(super) fn convert(
    src: &[u8],
    src_kind: TypedArrayKind,
    dst: &mut [u8],
    dst_kind: TypedArrayKind,
) {
    if bytes_identical(src_kind, dst_kind) {
        let n = src.len().min(dst.len());
        dst[..n].copy_from_slice(&src[..n]);
        return;
    }
    for (s, d) in src
        .chunks_exact(src_kind.byte_width())
        .zip(dst.chunks_exact_mut(dst_kind.byte_width()))
    {
        if let Some(e) = decode(s, src_kind, true) {
            encode(d, dst_kind, e.as_f64(), e.as_big(), true);
        }
    }
}

/// Stores one value into every element of `dst`.
pub(super) fn fill(dst: &mut [u8], kind: TypedArrayKind, num: f64, bi: i128) {
    let width = kind.byte_width();
    let mut pattern = [0u8; 8];
    encode(&mut pattern, kind, num, bi, true);
    if width == 1 {
        dst.fill(pattern[0]);
        return;
    }
    for chunk in dst.chunks_exact_mut(width) {
        chunk.copy_from_slice(&pattern[..chunk.len()]);
    }
}

/// Reverses element order; `bytes.len()` must be a multiple of `width`.
pub(super) fn reverse(bytes: &mut [u8], width: usize) {
    bytes.reverse();
    if width > 1 {
        for chunk in bytes.chunks_exact_mut(width) {
            chunk.reverse();
        }
    }
}

/// Default `%TypedArray%.prototype.sort` order: ascending, `-0` before `+0`, `NaN` last.
fn cmp_float(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a.total_cmp(&b),
    }
}

/// Sorts little-endian element storage in place with the default comparator.
pub(super) fn sort(bytes: &mut [u8], kind: TypedArrayKind) {
    macro_rules! sort_as {
        ($t:ty, $cmp:expr) => {{
            const N: usize = std::mem::size_of::<$t>();
            let mut values: Vec<$t> = bytes
                .chunks_exact(N)
                .filter_map(|c| c.first_chunk::<N>().map(|raw| <$t>::from_le_bytes(*raw)))
                .collect();
            values.sort_unstable_by($cmp);
            for (chunk, v) in bytes.chunks_exact_mut(N).zip(values) {
                chunk.copy_from_slice(&v.to_le_bytes());
            }
        }};
    }
    match kind {
        TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => bytes.sort_unstable(),
        TypedArrayKind::Int8 => bytes.sort_unstable_by_key(|&b| b as i8),
        TypedArrayKind::Int16 => sort_as!(i16, Ord::cmp),
        TypedArrayKind::Uint16 => sort_as!(u16, Ord::cmp),
        TypedArrayKind::Int32 => sort_as!(i32, Ord::cmp),
        TypedArrayKind::Uint32 => sort_as!(u32, Ord::cmp),
        TypedArrayKind::BigInt64 => sort_as!(i64, Ord::cmp),
        TypedArrayKind::BigUint64 => sort_as!(u64, Ord::cmp),
        TypedArrayKind::Float16 => {
            sort_as!(u16, |a, b| cmp_float(f16_to_f64(*a), f16_to_f64(*b)));
        }
        TypedArrayKind::Float32 => {
            sort_as!(f32, |a, b| cmp_float(f64::from(*a), f64::from(*b)));
        }
        TypedArrayKind::Float64 => sort_as!(f64, |a, b| cmp_float(*a, *b)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_conversion_is_modular() {
        assert_eq!(to_uint32(-1.9), u32::MAX);
        assert_eq!(to_uint32(4_294_967_297.5), 1);
        assert_eq!(to_uint32(f64::NAN), 0);
        assert_eq!(to_uint32(f64::INFINITY), 0);
        assert_eq!(to_uint32(18_446_744_073_709_551_616.0), 0);
        assert_eq!(to_int32(2_147_483_648.0), i32::MIN);
        assert_eq!(to_uint8(-257.0), 255);
        assert_eq!(to_uint8_clamped(2.5), 2);
    }

    #[test]
    fn float_sort_orders_signed_zero_and_nan() {
        let input = [f64::NAN, 1.0, 0.0, -0.0, -f64::NAN, -1.0];
        let mut bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
        sort(&mut bytes, TypedArrayKind::Float64);
        let out: Vec<f64> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|r| f64::from_le_bytes(*r))
            .collect();
        assert_eq!(out[0], -1.0);
        assert!(out[1].is_sign_negative() && out[1] == 0.0);
        assert!(out[2].is_sign_positive() && out[2] == 0.0);
        assert_eq!(out[3], 1.0);
        assert!(out[4].is_nan() && out[5].is_nan());
    }
}
