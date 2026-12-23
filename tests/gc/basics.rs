//! Allocation, barrier, collection and OOM through the public API.

use ecmar::EcmaError;
use ecmar::gc::{BLOCK_WORDS, CellState, Collection, GcError, SizeClass};

use crate::common::{GraphHost, gc_with_blocks, node};

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[test]
fn arena_exposes_jit_values() -> TestResult {
    let gc = gc_with_blocks(6)?;
    assert_eq!(gc.mask(), 8 * BLOCK_WORDS - 1);
    assert!(!gc.base_ptr().is_null());
    assert_eq!(gc.arena().len_words(), u64::from(gc.mask()) + 1);
    Ok(())
}

#[test]
fn old_to_young_edge_survives_minor_gc() -> TestResult {
    let mut gc = gc_with_blocks(6)?;
    let mut host = GraphHost::default();
    let parent = gc.alloc(&mut host, 4, node(2))?;
    host.roots.push(parent);
    gc.collect(&mut host, Collection::Minor);
    assert_eq!(gc.state(parent), Some(CellState::Old));
    let child = gc.alloc(&mut host, 4, node(0))?;
    let garbage = gc.alloc(&mut host, 4, node(0))?;
    gc.write_handle(parent, 2, child);
    assert_eq!(gc.state(parent), Some(CellState::Remembered));
    gc.collect(&mut host, Collection::Minor);
    gc.finish_sweeping(&mut host);
    assert_eq!(gc.state(child), Some(CellState::Old));
    assert!(host.freed.contains(&garbage));
    assert!(!host.freed.contains(&child));
    assert!(gc.remembered().is_empty());
    Ok(())
}

#[test]
fn full_gc_frees_dead_old_graph() -> TestResult {
    let mut gc = gc_with_blocks(6)?;
    let mut host = GraphHost::default();
    let a = gc.alloc(&mut host, 4, node(1))?;
    let b = gc.alloc(&mut host, 4, node(1))?;
    gc.write_handle(a, 2, b);
    gc.write_handle(b, 2, a);
    host.roots.push(a);
    gc.collect(&mut host, Collection::Full);
    assert_eq!(gc.live_bytes(), 64);
    host.roots.clear();
    gc.collect(&mut host, Collection::Minor);
    gc.finish_sweeping(&mut host);
    // A dead Old cycle outlives minor GC.
    assert!(host.freed.is_empty());
    gc.collect(&mut host, Collection::Full);
    gc.finish_sweeping(&mut host);
    host.freed.sort_unstable();
    assert_eq!(host.freed, vec![a, b]);
    assert_eq!(gc.live_bytes(), 0);
    Ok(())
}

#[test]
fn out_of_memory_maps_to_ecma_error() -> TestResult {
    let mut gc = gc_with_blocks(3)?;
    let mut host = GraphHost::default();
    let result = loop {
        match gc.alloc(&mut host, 200, node(0)) {
            Ok(cell) => host.roots.push(cell),
            Err(e) => break e,
        }
    };
    assert_eq!(result, GcError::OutOfMemory);
    assert_eq!(EcmaError::from(result), EcmaError::OutOfMemory);
    assert_eq!(host.roots.len(), 24);
    Ok(())
}

#[test]
fn large_objects_round_trip() -> TestResult {
    let mut gc = gc_with_blocks(12)?;
    let mut host = GraphHost::default();
    let big = gc.alloc(&mut host, 5000, node(1))?;
    host.roots.push(big);
    // This allocation passes the nursery budget, so a minor GC makes `big` Old.
    let small = gc.alloc(&mut host, 4, node(0))?;
    assert_eq!(gc.state(big), Some(CellState::Old));
    gc.write_handle(big, 2, small);
    assert_eq!(gc.state(big), Some(CellState::Remembered));
    gc.write_raw(big, 4999, 0xfeed);
    assert_eq!(gc.cell_words(big), Some(3 * BLOCK_WORDS));
    gc.collect(&mut host, Collection::Full);
    assert!(gc.is_allocated(small));
    assert_eq!(gc.read(big, 4999), 0xfeed);
    host.roots.clear();
    gc.collect(&mut host, Collection::Full);
    assert!(host.freed.contains(&big));
    assert!(!gc.is_allocated(big));
    Ok(())
}

#[test]
fn size_class_cursor_is_visible() -> TestResult {
    let mut gc = gc_with_blocks(6)?;
    let mut host = GraphHost::default();
    let class = SizeClass::for_words(12).ok_or("class")?;
    let a = gc.alloc(&mut host, 11, node(0))?;
    let window = gc.alloc_cursor(class);
    assert_eq!(window.cursor, a + 12);
    assert!(window.end > window.cursor);
    Ok(())
}
