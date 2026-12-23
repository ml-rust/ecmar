//! Errors raised by the arena and the allocator.

use std::fmt;

use crate::error::EcmaError;

/// Error returned by arena creation and allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GcError {
    /// No free cell or block run exists after the collection retry.
    OutOfMemory,
    /// The requested heap limit needs more than 2³² arena words.
    ArenaTooLarge {
        /// The `max_heap_bytes` value that was requested.
        requested_bytes: u64,
    },
}

impl fmt::Display for GcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfMemory => write!(f, "OutOfMemory: heap limit exceeded"),
            Self::ArenaTooLarge { requested_bytes } => write!(
                f,
                "OutOfMemory: max_heap_bytes {requested_bytes} exceeds the 32 GiB arena cap; lower max_heap_bytes"
            ),
        }
    }
}

impl std::error::Error for GcError {}

impl From<GcError> for EcmaError {
    fn from(_: GcError) -> Self {
        Self::OutOfMemory
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_to_out_of_memory() {
        assert_eq!(
            EcmaError::from(GcError::OutOfMemory),
            EcmaError::OutOfMemory
        );
        let big = GcError::ArenaTooLarge {
            requested_bytes: 1 << 40,
        };
        assert_eq!(EcmaError::from(big), EcmaError::OutOfMemory);
        assert!(big.to_string().contains("max_heap_bytes"));
    }
}
