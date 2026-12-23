//! Masked word arena and non-moving generational collector.
//!
//! The heap layer stores every cell in one fixed [`Arena`]. A handle is the
//! `u32` word offset of a cell header ([`header`]). Small cells come from
//! 16 KiB blocks split into size classes ([`size_class`]). Large cells take
//! contiguous block runs.
//!
//! [`Gc`] allocates cells, runs the write barrier and collects:
//!
//! - **Minor GC:** marks from the roots and the remembered set. Frees only
//!   cells allocated since the last GC. Marked cells stay marked (sticky).
//! - **Full GC:** clears marks and retraces everything. Processes weak
//!   references and ephemerons.
//!
//! The heap layer implements [`GcHost`] to report roots, enumerate the
//! children of each cell kind, clear weak references and drop side-table
//! payloads of freed cells. Every handle store into a cell goes through a
//! barriered write ([`Gc::write_value`], [`Gc::write_handle`],
//! [`Gc::set_proto`], [`Gc::set_storage`]) or calls [`Gc::barrier`].
//!
//! The module is safe Rust. JIT code reads [`Gc::base_ptr`] and [`Gc::mask`]
//! and can bump [`AllocCursor`] windows inline.

mod alloc;
pub mod arena;
mod barrier;
pub mod block;
mod collector;
pub mod error;
pub mod header;
mod mark;
pub mod policy;
pub mod size_class;
mod space;
pub mod stats;
mod sweep;
#[cfg(test)]
mod test_host;
pub mod trace;
pub mod value_bits;

pub use arena::Arena;
pub use block::{BLOCK_BYTES, BLOCK_SHIFT, BLOCK_WORDS, BlockMeta, BlockUse, SweepState};
pub use collector::{AllocCursor, CellInit, Gc, GcConfig};
pub use error::GcError;
pub use header::{CellFlags, CellState, HEADER_WORDS, Header};
pub use policy::{Collection, DEFAULT_NURSERY_BYTES, GcPolicy, MIN_FULL_TRIGGER_BYTES};
pub use size_class::{NUM_SIZE_CLASSES, SIZE_CLASS_WORDS, SizeClass};
pub use stats::GcStats;
pub use trace::{GcHost, Tracer, WeakSweep, WeakView};
