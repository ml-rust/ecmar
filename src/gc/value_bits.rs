//! Handle detection on NaN-boxed value bits.
//!
//! This mirrors the `TAG_HANDLE` encoding in `crate::value`: the top 16 bits
//! are `0xfffd`, bits 32..39 hold the kind and bits 0..31 hold the handle.

/// Top-16-bit mask of a NaN-boxed tag.
pub const VALUE_TAG_MASK: u64 = 0xffff_0000_0000_0000;

/// Tag bits of a NaN-boxed handle value.
pub const VALUE_HANDLE_TAG: u64 = 0xfffd_0000_0000_0000;

/// Returns `true` if `bits` is a NaN-boxed handle value.
#[inline]
pub const fn is_handle_value(bits: u64) -> bool {
    bits & VALUE_TAG_MASK == VALUE_HANDLE_TAG
}

/// Returns the handle inside a NaN-boxed handle value, or `None`.
///
/// A handle value with payload 0 returns `None`, because 0 is the null cell.
#[inline]
pub const fn value_handle(bits: u64) -> Option<u32> {
    if is_handle_value(bits) && bits as u32 != 0 {
        Some(bits as u32)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::{Handle, HeapKind, JsValue};

    #[test]
    fn matches_value_encoding() {
        let v = JsValue::from_handle(Handle::new(HeapKind::Object, 4242));
        assert!(is_handle_value(v.to_bits()));
        assert_eq!(value_handle(v.to_bits()), Some(4242));
        let s = JsValue::from_handle(Handle::new(HeapKind::Iterator, 7));
        assert_eq!(value_handle(s.to_bits()), Some(7));
        assert_eq!(value_handle(JsValue::from_f64(1.5).to_bits()), None);
        assert_eq!(value_handle(JsValue::from_f64(f64::NAN).to_bits()), None);
        assert_eq!(value_handle(VALUE_HANDLE_TAG), None);
    }
}
