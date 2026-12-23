//! Small-object size classes (§5.1).

use super::block::BLOCK_WORDS;

/// Cell sizes in words, header included, ascending.
pub const SIZE_CLASS_WORDS: [u32; 15] =
    [4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128, 192, 256];

/// Number of small size classes.
pub const NUM_SIZE_CLASSES: usize = SIZE_CLASS_WORDS.len();

/// Largest cell size, in words, served by a size class.
pub const MAX_SMALL_WORDS: u32 = SIZE_CLASS_WORDS[NUM_SIZE_CLASSES - 1];

/// Index into [`SIZE_CLASS_WORDS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SizeClass(u8);

/// Lookup table from a word count to its size class index.
const CLASS_BY_WORDS: [u8; MAX_SMALL_WORDS as usize + 1] = build_class_table();

const fn build_class_table() -> [u8; MAX_SMALL_WORDS as usize + 1] {
    let mut table = [0u8; MAX_SMALL_WORDS as usize + 1];
    let mut words = 0usize;
    let mut class = 0usize;
    while words <= MAX_SMALL_WORDS as usize {
        while (SIZE_CLASS_WORDS[class] as usize) < words {
            class += 1;
        }
        table[words] = class as u8;
        words += 1;
    }
    table
}

impl SizeClass {
    /// Returns the smallest class that fits `words`, or `None` for large space.
    pub const fn for_words(words: u32) -> Option<Self> {
        if words > MAX_SMALL_WORDS {
            return None;
        }
        Some(Self(CLASS_BY_WORDS[words as usize]))
    }

    /// Returns the class with index `index`, or `None` when out of range.
    pub const fn from_index(index: u8) -> Option<Self> {
        if (index as usize) < NUM_SIZE_CLASSES {
            Some(Self(index))
        } else {
            None
        }
    }

    /// Returns the class index, as stored in the header size class byte.
    pub const fn index(self) -> u8 {
        self.0
    }

    /// Returns the cell size in words.
    pub const fn words(self) -> u32 {
        SIZE_CLASS_WORDS[self.0 as usize]
    }

    /// Returns the cell size in bytes.
    pub const fn bytes(self) -> u64 {
        self.words() as u64 * 8
    }

    /// Returns how many cells of this class fit in one block.
    pub const fn cells_per_block(self) -> u32 {
        BLOCK_WORDS / self.words()
    }
}

/// Returns an iterator over every size class, smallest first.
pub fn all_size_classes() -> impl Iterator<Item = SizeClass> {
    (0..NUM_SIZE_CLASSES as u8).map(SizeClass)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_picks_smallest_fit() {
        assert_eq!(SizeClass::for_words(0).map(SizeClass::words), Some(4));
        assert_eq!(SizeClass::for_words(2).map(SizeClass::words), Some(4));
        assert_eq!(SizeClass::for_words(4).map(SizeClass::words), Some(4));
        assert_eq!(SizeClass::for_words(5).map(SizeClass::words), Some(6));
        assert_eq!(SizeClass::for_words(13).map(SizeClass::words), Some(16));
        assert_eq!(SizeClass::for_words(33).map(SizeClass::words), Some(48));
        assert_eq!(SizeClass::for_words(255).map(SizeClass::words), Some(256));
        assert_eq!(SizeClass::for_words(256).map(SizeClass::words), Some(256));
        assert_eq!(SizeClass::for_words(257), None);
        assert_eq!(SizeClass::for_words(u32::MAX), None);
    }

    #[test]
    fn every_boundary_maps_exactly() {
        let mut prev = 0;
        for class in all_size_classes() {
            let w = class.words();
            assert_eq!(SizeClass::for_words(w), Some(class));
            assert_eq!(SizeClass::for_words(prev + 1), Some(class));
            assert_eq!(w % 2, 0, "classes keep 2-word granule alignment");
            prev = w;
        }
    }

    #[test]
    fn index_round_trip_and_cells() {
        for class in all_size_classes() {
            assert_eq!(SizeClass::from_index(class.index()), Some(class));
            assert!(class.cells_per_block() * class.words() <= BLOCK_WORDS);
            assert_eq!(class.bytes(), u64::from(class.words()) * 8);
        }
        assert_eq!(SizeClass::from_index(15), None);
        assert_eq!(
            SizeClass::for_words(4).map(SizeClass::cells_per_block),
            Some(512)
        );
        assert_eq!(
            SizeClass::for_words(6).map(SizeClass::cells_per_block),
            Some(341)
        );
        assert_eq!(
            SizeClass::for_words(256).map(SizeClass::cells_per_block),
            Some(8)
        );
    }
}
