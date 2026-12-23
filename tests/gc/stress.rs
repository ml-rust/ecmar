//! Randomized object-graph test against a reference reachability model.
//!
//! The model tracks every object the collector has not freed, its slots, and
//! whether it is young (allocated since the last GC) or remembered. After
//! each step it checks:
//!
//! - every freed cell was unreachable from the roots
//! - every reachable object keeps its id, slots and GC state
//! - a minor GC frees exactly the young objects outside the minor-live set
//! - a full GC frees every unreachable object and `live_bytes` matches

use std::collections::{HashMap, HashSet};

use ecmar::gc::{CellState, Collection, Gc};

use crate::common::{GraphHost, KIND_NODE, Rng, gc_with_blocks, node};

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[derive(Debug, Clone)]
struct Obj {
    cell: u32,
    slots: Vec<Option<u64>>,
    young: bool,
    remembered: bool,
}

#[derive(Debug, Default)]
struct Model {
    objs: HashMap<u64, Obj>,
    by_cell: HashMap<u32, u64>,
    roots: Vec<u64>,
    next_id: u64,
}

impl Model {
    fn obj(&self, id: u64) -> Result<&Obj, String> {
        self.objs.get(&id).ok_or_else(|| format!("model has no object {id}"))
    }

    fn cell(&self, id: u64) -> Result<u32, String> {
        self.obj(id).map(|o| o.cell)
    }

    /// Objects reachable from the roots.
    fn reachable(&self) -> HashSet<u64> {
        let mut seen = HashSet::new();
        let mut stack: Vec<u64> = self.roots.clone();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            if let Some(o) = self.objs.get(&id) {
                stack.extend(o.slots.iter().flatten().copied());
            }
        }
        seen
    }

    /// Young objects a minor GC keeps: reached from the roots or from
    /// remembered objects, tracing only through young objects.
    fn minor_live_young(&self) -> HashSet<u64> {
        let mut seen = HashSet::new();
        let mut stack: Vec<u64> = self.roots.clone();
        for o in self.objs.values() {
            if o.remembered {
                stack.extend(o.slots.iter().flatten().copied());
            }
        }
        while let Some(id) = stack.pop() {
            let Some(o) = self.objs.get(&id) else {
                continue;
            };
            if !o.young || !seen.insert(id) {
                continue;
            }
            stack.extend(o.slots.iter().flatten().copied());
        }
        seen
    }

    fn sync_roots(&self, host: &mut GraphHost) -> Result<(), String> {
        host.roots = self
            .roots
            .iter()
            .map(|&id| self.cell(id))
            .collect::<Result<_, _>>()?;
        Ok(())
    }

    /// Removes freed cells. Each must belong to an unreachable object.
    fn take_freed(&mut self, host: &mut GraphHost) -> Result<Vec<u64>, String> {
        let reachable = self.reachable();
        let mut gone = Vec::new();
        for cell in host.freed.drain(..) {
            let id = self
                .by_cell
                .remove(&cell)
                .ok_or_else(|| format!("freed cell {cell} is not a model object"))?;
            if reachable.contains(&id) {
                return Err(format!("freed reachable object {id} at cell {cell}"));
            }
            self.objs.remove(&id);
            gone.push(id);
        }
        Ok(gone)
    }

    /// Every survivor of a GC is Old and nothing is remembered.
    fn after_gc(&mut self) {
        for o in self.objs.values_mut() {
            o.young = false;
            o.remembered = false;
        }
    }

    fn random_reachable(&self, rng: &mut Rng, with_slots: bool) -> Option<u64> {
        let mut ids: Vec<u64> = self
            .reachable()
            .into_iter()
            .filter(|id| {
                !with_slots || self.objs.get(id).is_some_and(|o| !o.slots.is_empty())
            })
            .collect();
        ids.sort_unstable();
        if ids.is_empty() {
            None
        } else {
            Some(ids[rng.below(ids.len())])
        }
    }
}

fn gc_counts(gc: &Gc) -> (u64, u64) {
    (gc.stats().minor_collections, gc.stats().full_collections)
}

/// Stores `target` into slot `k` of `owner` in both the heap and the model.
fn link(gc: &mut Gc, model: &mut Model, owner: u64, k: usize, target: Option<u64>) -> TestResult {
    let target_cell = match target {
        Some(t) => model.cell(t)?,
        None => 0,
    };
    let o = model
        .objs
        .get_mut(&owner)
        .ok_or_else(|| format!("no owner {owner}"))?;
    gc.write_handle(o.cell, 2 + k as u32, target_cell);
    *o.slots.get_mut(k).ok_or("slot out of range")? = target;
    if target.is_some() && !o.young {
        o.remembered = true;
    }
    Ok(())
}

fn alloc_object(gc: &mut Gc, host: &mut GraphHost, model: &mut Model, rng: &mut Rng) -> TestResult {
    let slots = rng.below(5) as u32;
    let words = if rng.below(100) == 0 { 300 } else { 3 + slots };
    model.sync_roots(host)?;
    let before = gc_counts(gc);
    let cell = gc.alloc(host, words, node(slots))?;
    model.take_freed(host)?;
    if gc_counts(gc) != before {
        model.after_gc();
    }
    if model.by_cell.contains_key(&cell) {
        return Err(format!("cell {cell} reused while its object is live").into());
    }
    let id = model.next_id;
    model.next_id += 1;
    gc.write_raw(cell, 2 + slots, id);
    model.objs.insert(
        id,
        Obj {
            cell,
            slots: vec![None; slots as usize],
            young: true,
            remembered: false,
        },
    );
    model.by_cell.insert(cell, id);
    let parent = if rng.below(10) < 4 {
        model.random_reachable(rng, true)
    } else {
        None
    };
    match parent {
        Some(p) => {
            let n = model.obj(p)?.slots.len();
            let k = rng.below(n);
            link(gc, model, p, k, Some(id))?;
        }
        None => model.roots.push(id),
    }
    Ok(())
}

fn set_random_slot(gc: &mut Gc, model: &mut Model, rng: &mut Rng) -> TestResult {
    let Some(owner) = model.random_reachable(rng, true) else {
        return Ok(());
    };
    let n = model.obj(owner)?.slots.len();
    let k = rng.below(n);
    let target = if rng.below(4) == 0 {
        None
    } else {
        model.random_reachable(rng, false)
    };
    link(gc, model, owner, k, target)
}

fn check_reachable(gc: &Gc, model: &Model) -> TestResult {
    for id in model.reachable() {
        let o = model.obj(id)?;
        if !gc.is_allocated(o.cell) {
            return Err(format!("reachable object {id} at {} is not allocated", o.cell).into());
        }
        let header = gc.header(o.cell).ok_or("bad header")?;
        if header.kind != KIND_NODE || header.shape as usize != o.slots.len() {
            return Err(format!("object {id} header changed: {header:?}").into());
        }
        let slots = o.slots.len() as u32;
        if gc.read(o.cell, 2 + slots) != id {
            return Err(format!("object {id} id word overwritten").into());
        }
        for (k, slot) in o.slots.iter().enumerate() {
            let want = match slot {
                Some(t) => model.cell(*t)?,
                None => 0,
            };
            if gc.read_handle(o.cell, 2 + k as u32) != want {
                return Err(format!("object {id} slot {k} changed").into());
            }
        }
        let state = if o.young {
            CellState::New
        } else if o.remembered {
            CellState::Remembered
        } else {
            CellState::Old
        };
        if header.state != state {
            return Err(format!("object {id} state {:?}, model {state:?}", header.state).into());
        }
    }
    Ok(())
}

fn explicit_minor(gc: &mut Gc, host: &mut GraphHost, model: &mut Model) -> TestResult {
    // Free cells left over from the previous GC first, so the next set of
    // freed cells comes from this minor GC only.
    gc.finish_sweeping(host);
    model.take_freed(host)?;
    model.sync_roots(host)?;
    let keep = model.minor_live_young();
    let doomed: HashSet<u64> = model
        .objs
        .iter()
        .filter(|(id, o)| o.young && !keep.contains(*id))
        .map(|(&id, _)| id)
        .collect();
    gc.collect(host, Collection::Minor);
    gc.finish_sweeping(host);
    let gone: HashSet<u64> = model.take_freed(host)?.into_iter().collect();
    if gone != doomed {
        return Err(format!("minor GC freed {gone:?}, model expected {doomed:?}").into());
    }
    model.after_gc();
    if !gc.remembered().is_empty() {
        return Err("remembered set not cleared after minor GC".into());
    }
    Ok(())
}

fn explicit_full(gc: &mut Gc, host: &mut GraphHost, model: &mut Model) -> TestResult {
    model.sync_roots(host)?;
    gc.collect(host, Collection::Full);
    gc.finish_sweeping(host);
    model.take_freed(host)?;
    model.after_gc();
    let reachable = model.reachable();
    if model.objs.len() != reachable.len() {
        return Err(format!(
            "full GC left {} objects, {} reachable",
            model.objs.len(),
            reachable.len()
        )
        .into());
    }
    let mut expected = 0u64;
    for id in &reachable {
        let cell = model.cell(*id)?;
        expected += u64::from(gc.cell_words(cell).ok_or("no cell size")?) * 8;
    }
    if gc.live_bytes() != expected {
        return Err(format!("live_bytes {} but model {expected}", gc.live_bytes()).into());
    }
    Ok(())
}

fn run(seed: u64, steps: usize, stress: bool) -> TestResult {
    let mut gc = gc_with_blocks(80)?;
    gc.set_gc_stress(stress);
    let mut host = GraphHost::default();
    let mut model = Model {
        next_id: 1,
        ..Model::default()
    };
    let mut rng = Rng::new(seed);
    for _ in 0..steps {
        let mut roll = rng.below(100);
        if roll < 45 && model.objs.len() > 1200 {
            roll = 50;
        }
        match roll {
            0..=44 => alloc_object(&mut gc, &mut host, &mut model, &mut rng)?,
            45..=59 => {
                if !model.roots.is_empty() {
                    let i = rng.below(model.roots.len());
                    model.roots.swap_remove(i);
                }
            }
            60..=89 => set_random_slot(&mut gc, &mut model, &mut rng)?,
            90..=96 => explicit_minor(&mut gc, &mut host, &mut model)?,
            _ => explicit_full(&mut gc, &mut host, &mut model)?,
        }
        check_reachable(&gc, &model)?;
    }
    explicit_full(&mut gc, &mut host, &mut model)?;
    check_reachable(&gc, &model)?;
    model.roots.clear();
    explicit_full(&mut gc, &mut host, &mut model)?;
    if !model.objs.is_empty() || gc.live_bytes() != 0 {
        return Err("objects left after dropping every root".into());
    }
    if gc.stats().invalid_edges != 0 {
        return Err(format!("{} invalid edges", gc.stats().invalid_edges).into());
    }
    Ok(())
}

#[test]
fn random_graph_matches_reachability_model() -> TestResult {
    for seed in [1, 0xdead_beef, 0x1234_5678_9abc, 42] {
        run(seed, 1500, false)?;
    }
    Ok(())
}

#[test]
fn random_graph_under_gc_stress() -> TestResult {
    run(7, 300, true)
}
