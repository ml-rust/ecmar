//! Flat call-frame stack shared by the interpreter and direct JIT calls.
//!
//! - `Frame` is a plain `Copy` record. JIT code writes it in place.
//! - Rare per-frame state lives in pooled `FrameExtras`, attached on first use.
//! - `FrameLocals` holds boxed registers and captured upvalues. Heap contexts remove it.

use std::rc::Rc;

use crate::error::EcmaError;
use crate::heap::UpvalueId;
use crate::value::{Handle, JsValue};

use super::state::TryHandler;

/// `Frame::extras` value for a frame without attached extras.
pub(crate) const NO_EXTRAS: u32 = u32::MAX;

/// Frame flag: derived class constructor frame.
pub(crate) const FRAME_DERIVED_CTOR: u16 = 1 << 0;
/// Frame flag: `async` function frame.
pub(crate) const FRAME_ASYNC: u16 = 1 << 1;
/// Frame flag: generator or async generator frame.
pub(crate) const FRAME_GENERATOR: u16 = 1 << 2;
/// Frame flag: frame pushed by a direct native-to-native JIT call.
pub const FRAME_JIT: u16 = 1 << 3;

/// One activation record on the flat call stack.
///
/// The layout is `#[repr(C)]` because JIT code pushes frames with raw stores.
/// Every field is plain data, so a stale slot is always a valid value.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Frame {
    /// Prototype ID of the executing function.
    pub(crate) proto_id: u32,
    /// Flag bits: `FRAME_DERIVED_CTOR`, `FRAME_ASYNC`, `FRAME_GENERATOR`, `FRAME_JIT`.
    pub(crate) flags: u16,
    /// Argument count passed by the caller, saturated at `u16::MAX`.
    pub(crate) argc: u16,
    /// Next bytecode index to execute.
    pub(crate) ip: usize,
    /// First slot of this frame inside `Vm::reg_stack`.
    pub(crate) reg_base: usize,
    /// Number of register slots owned by this frame.
    pub(crate) reg_count: usize,
    /// `this` binding. `JsValue::empty()` before `super()` in a derived constructor.
    pub(crate) this_val: JsValue,
    /// Called function, or `undefined` for script and temporary frames.
    pub(crate) callee: JsValue,
    /// Index into the extras pool, or `NO_EXTRAS`.
    pub(crate) extras: u32,
    /// True when `FrameLocals::boxed` may hold a boxed register.
    pub(crate) has_boxed: bool,
}

// The baseline JIT writes `flags` and `argc` with one 32-bit store, and `extras` and
// `has_boxed` with one 64-bit store. These checks pin that layout.
const _: () = {
    assert!(std::mem::offset_of!(Frame, argc) == std::mem::offset_of!(Frame, flags) + 2);
    assert!(std::mem::offset_of!(Frame, has_boxed) == std::mem::offset_of!(Frame, extras) + 4);
    assert!(std::mem::offset_of!(Frame, extras) + 8 <= std::mem::size_of::<Frame>());
};

impl Default for Frame {
    #[inline]
    fn default() -> Self {
        Self::new(0, 0, 0, JsValue::undefined())
    }
}

impl Frame {
    /// Creates an interpreter frame record with no flags and no extras.
    #[inline]
    pub(crate) const fn new(
        proto_id: u32,
        reg_base: usize,
        reg_count: usize,
        this_val: JsValue,
    ) -> Self {
        Self {
            proto_id,
            flags: 0,
            argc: 0,
            ip: 0,
            reg_base,
            reg_count,
            this_val,
            callee: JsValue::undefined(),
            extras: NO_EXTRAS,
            has_boxed: false,
        }
    }

    /// Returns true when this frame runs a derived class constructor.
    #[inline]
    pub(crate) const fn is_derived_ctor(&self) -> bool {
        self.flags & FRAME_DERIVED_CTOR != 0
    }

    /// Returns true when JIT code pushed this frame.
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    #[inline]
    pub(crate) const fn is_jit(&self) -> bool {
        self.flags & FRAME_JIT != 0
    }
}

/// Rare per-frame state, pooled and attached on first use.
#[derive(Debug, Clone, Default)]
pub(crate) struct FrameExtras {
    /// Active `try` handlers, innermost last.
    pub(crate) try_stack: Vec<TryHandler>,
    /// Active `with` objects, innermost last.
    pub(crate) with_stack: Vec<JsValue>,
    /// Errors parked while a `finally` block runs: `(finally_target, error, thrown value)`.
    pub(crate) pending_throws: Vec<(u32, EcmaError, Option<JsValue>)>,
    /// `new.target` of a construct call. `undefined` otherwise.
    pub(crate) new_target: JsValue,
    /// Outer promise of an `async` function frame.
    pub(crate) async_promise: Option<Handle>,
    /// Owning generator of a generator or async generator frame.
    pub(crate) generator: Option<Handle>,
}

impl FrameExtras {
    /// Clears all state and keeps vector capacity for reuse.
    #[inline]
    fn reset(&mut self) {
        self.try_stack.clear();
        self.with_stack.clear();
        self.pending_throws.clear();
        self.new_target = JsValue::undefined();
        self.async_promise = None;
        self.generator = None;
    }

    /// Returns true when the record holds no state.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.try_stack.is_empty()
            && self.with_stack.is_empty()
            && self.pending_throws.is_empty()
            && self.new_target.is_undefined()
            && self.async_promise.is_none()
            && self.generator.is_none()
    }

    /// Appends every GC-visible value held by this record to `roots`.
    pub(crate) fn push_roots(&self, roots: &mut Vec<JsValue>) {
        roots.extend(self.with_stack.iter().copied());
        roots.push(self.new_target);
        if let Some(p) = self.async_promise {
            roots.push(JsValue::from_handle(p));
        }
        if let Some(g) = self.generator {
            roots.push(JsValue::from_handle(g));
        }
        for (_, _, exc) in &self.pending_throws {
            if let Some(v) = exc {
                roots.push(*v);
            }
        }
    }
}

/// Boxed registers and captured upvalues of one interpreter frame.
///
/// Heap contexts replace this record with a context handle on `Frame`.
#[derive(Debug, Clone, Default)]
pub(crate) struct FrameLocals {
    /// Upvalue cell per boxed register, indexed by register.
    pub(crate) boxed: Vec<Option<UpvalueId>>,
    /// Upvalues captured by the executing closure.
    pub(crate) upvalues: Option<Rc<[UpvalueId]>>,
}

impl FrameLocals {
    /// Returns the upvalue IDs referenced by this record.
    pub(crate) fn upvalue_ids(&self) -> impl Iterator<Item = UpvalueId> + '_ {
        self.boxed
            .iter()
            .flatten()
            .chain(self.upvalues.as_deref().unwrap_or(&[]).iter())
            .copied()
    }
}

/// A frame removed from the stack together with its owned state.
///
/// Generators and suspended `async` frames keep this between resumptions.
#[derive(Debug, Clone, Default)]
pub(crate) struct SavedFrame {
    /// Frame record. Its `extras` field is always `NO_EXTRAS`.
    pub(crate) frame: Frame,
    /// Detached extras, if the frame had any.
    pub(crate) extras: Option<FrameExtras>,
    /// Boxed registers and upvalues.
    pub(crate) locals: FrameLocals,
}

impl SavedFrame {
    /// Returns the detached extras or an empty record.
    #[inline]
    pub(crate) fn extras_or_default(&self) -> std::borrow::Cow<'_, FrameExtras> {
        match &self.extras {
            Some(e) => std::borrow::Cow::Borrowed(e),
            None => std::borrow::Cow::Owned(FrameExtras::default()),
        }
    }

    /// Appends every GC-visible value held by this frame to `roots`.
    pub(crate) fn push_roots(&self, roots: &mut Vec<JsValue>) {
        roots.push(self.frame.this_val);
        roots.push(self.frame.callee);
        if let Some(e) = &self.extras {
            e.push_roots(roots);
        }
    }
}

/// Raw view of the frame stack shared with JIT code.
///
/// JIT code pushes only while `len < cap`: it writes a `Frame` at `ptr[len]` and bumps `len`.
/// On return it stores the saved `len` back. Rust code updates `ptr` whenever the buffer grows.
#[repr(C)]
#[derive(Debug)]
pub struct FrameStackRaw {
    /// Base of the frame buffer. Every slot of the buffer is initialized.
    pub(crate) ptr: *mut Frame,
    /// Number of active frames.
    pub(crate) len: usize,
    /// JIT push limit: `min(buffer length, max call depth)` at the last JIT entry.
    pub(crate) cap: usize,
}

/// Flat stack of call frames with pooled extras.
#[derive(Debug)]
pub(crate) struct FrameStack {
    /// Backing buffer. All slots are initialized. Only `raw.len` of them are active.
    buf: Vec<Frame>,
    /// Shared view of `buf`. `raw.len` is the active frame count.
    raw: FrameStackRaw,
    /// Per-frame boxed registers and upvalues, indexed like `buf`.
    locals: Vec<FrameLocals>,
    /// Extras records. Free entries are listed in `free_extras`.
    extras: Vec<FrameExtras>,
    /// Indices of free entries in `extras`.
    free_extras: Vec<u32>,
}

impl FrameStack {
    /// Creates a stack with `cap` preallocated frame slots.
    pub(crate) fn with_capacity(cap: usize) -> Self {
        let mut buf = vec![Frame::default(); cap.max(1)];
        let raw = FrameStackRaw {
            ptr: buf.as_mut_ptr(),
            len: 0,
            cap: 0,
        };
        Self {
            buf,
            raw,
            locals: Vec::new(),
            extras: Vec::new(),
            free_extras: Vec::new(),
        }
    }

    /// Returns the number of active frames.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.raw.len
    }

    /// Returns true when no frame is active.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.raw.len == 0
    }

    /// Returns the active frames, bottom first.
    #[inline]
    pub(crate) fn as_slice(&self) -> &[Frame] {
        let len = self.raw.len.min(self.buf.len());
        self.buf.get(..len).unwrap_or(&[])
    }

    /// Returns the active frames mutably, bottom first.
    #[inline]
    fn as_mut_slice(&mut self) -> &mut [Frame] {
        let len = self.raw.len.min(self.buf.len());
        self.buf.get_mut(..len).unwrap_or(&mut [])
    }

    /// Iterates over active frames, bottom first.
    #[inline]
    pub(crate) fn iter(&self) -> std::slice::Iter<'_, Frame> {
        self.as_slice().iter()
    }

    /// Returns the active frame at `idx`.
    #[inline]
    pub(crate) fn get(&self, idx: usize) -> Option<&Frame> {
        self.as_slice().get(idx)
    }

    /// Returns the active frame at `idx` mutably.
    #[inline]
    pub(crate) fn get_mut(&mut self, idx: usize) -> Option<&mut Frame> {
        self.as_mut_slice().get_mut(idx)
    }

    /// Returns the top frame.
    #[inline]
    pub(crate) fn last(&self) -> Option<&Frame> {
        self.as_slice().last()
    }

    /// Returns the top frame mutably.
    #[inline]
    pub(crate) fn last_mut(&mut self) -> Option<&mut Frame> {
        self.as_mut_slice().last_mut()
    }

    /// Pushes `frame` and returns its index. The frame must carry `NO_EXTRAS`.
    #[inline]
    pub(crate) fn push(&mut self, mut frame: Frame) -> usize {
        frame.extras = NO_EXTRAS;
        let idx = self.raw.len;
        if let Some(slot) = self.buf.get_mut(idx) {
            *slot = frame;
        } else {
            self.buf.push(frame);
            self.buf.resize(self.buf.capacity(), Frame::default());
            self.raw.ptr = self.buf.as_mut_ptr();
        }
        self.raw.len = idx + 1;
        idx
    }

    /// Pops the top frame, recycles its extras, and clears its locals.
    ///
    /// The returned copy carries `NO_EXTRAS`.
    #[inline]
    pub(crate) fn pop(&mut self) -> Option<Frame> {
        let idx = self.raw.len.checked_sub(1)?;
        let mut frame = *self.buf.get(idx)?;
        self.raw.len = idx;
        self.release_extras(frame.extras);
        frame.extras = NO_EXTRAS;
        if let Some(locals) = self.locals.get_mut(idx) {
            locals.boxed.clear();
            locals.upvalues = None;
        }
        Some(frame)
    }

    /// Replaces the top frame record with `frame` and returns the previous record.
    ///
    /// Pair with `restore_top`. Lets a helper run an interpreter op on a JIT frame.
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    pub(crate) fn replace_top(&mut self, mut frame: Frame) -> Option<Frame> {
        frame.extras = NO_EXTRAS;
        let top = self.last_mut()?;
        Some(std::mem::replace(top, frame))
    }

    /// Restores a record returned by `replace_top`.
    ///
    /// Releases extras and locals attached to the temporary record meanwhile.
    /// Use it only to restore JIT frames, which own no locals.
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    pub(crate) fn restore_top(&mut self, saved: Frame) {
        let Some(idx) = self.raw.len.checked_sub(1) else {
            return;
        };
        let cur = self.buf.get(idx).map_or(NO_EXTRAS, |f| f.extras);
        if cur != saved.extras {
            self.release_extras(cur);
        }
        if let Some(locals) = self.locals.get_mut(idx) {
            locals.boxed.clear();
            locals.upvalues = None;
        }
        if let Some(slot) = self.buf.get_mut(idx) {
            *slot = saved;
        }
    }

    /// Pops the top frame and moves its extras and locals out.
    pub(crate) fn pop_saved(&mut self) -> Option<SavedFrame> {
        let idx = self.raw.len.checked_sub(1)?;
        let mut frame = *self.buf.get(idx)?;
        self.raw.len = idx;
        let extras = self.take_extras(frame.extras);
        frame.extras = NO_EXTRAS;
        let locals = self
            .locals
            .get_mut(idx)
            .map(std::mem::take)
            .unwrap_or_default();
        Some(SavedFrame {
            frame,
            extras,
            locals,
        })
    }

    /// Pushes a saved frame and reattaches its extras and locals. Returns its index.
    pub(crate) fn push_saved(&mut self, saved: SavedFrame) -> usize {
        let idx = self.push(saved.frame);
        if let Some(extras) = saved.extras
            && !extras.is_empty()
            && let Some(slot) = self.extras_or_alloc(idx)
        {
            *slot = extras;
        }
        if let Some(locals) = self.locals_or_alloc(idx) {
            *locals = saved.locals;
        }
        idx
    }

    /// Returns the extras of frame `idx`, if attached.
    #[inline]
    pub(crate) fn extras(&self, idx: usize) -> Option<&FrameExtras> {
        let e = self.get(idx)?.extras;
        if e == NO_EXTRAS {
            return None;
        }
        self.extras.get(e as usize)
    }

    /// Returns the extras of frame `idx` mutably, if attached.
    #[inline]
    pub(crate) fn extras_mut(&mut self, idx: usize) -> Option<&mut FrameExtras> {
        let e = self.get(idx)?.extras;
        if e == NO_EXTRAS {
            return None;
        }
        self.extras.get_mut(e as usize)
    }

    /// Returns the extras of frame `idx`, attaching a pooled record on first use.
    ///
    /// Returns `None` only when `idx` is not an active frame.
    pub(crate) fn extras_or_alloc(&mut self, idx: usize) -> Option<&mut FrameExtras> {
        let e = self.get(idx)?.extras;
        if e != NO_EXTRAS {
            return self.extras.get_mut(e as usize);
        }
        let slot = match self.free_extras.pop() {
            Some(s) => s,
            None => {
                let s = u32::try_from(self.extras.len()).ok()?;
                if s == NO_EXTRAS {
                    return None;
                }
                self.extras.push(FrameExtras::default());
                s
            }
        };
        if let Some(f) = self.get_mut(idx) {
            f.extras = slot;
        }
        self.extras.get_mut(slot as usize)
    }

    /// Returns the `new.target` of frame `idx`, or `undefined`.
    #[inline]
    pub(crate) fn new_target(&self, idx: usize) -> JsValue {
        self.extras(idx)
            .map_or_else(JsValue::undefined, |e| e.new_target)
    }

    /// Returns true when frame `idx` has an active `with` object.
    #[inline]
    pub(crate) fn has_with(&self, idx: usize) -> bool {
        self.extras(idx).is_some_and(|e| !e.with_stack.is_empty())
    }

    /// Returns the boxed registers and upvalues of frame `idx`.
    #[inline]
    pub(crate) fn locals(&self, idx: usize) -> Option<&FrameLocals> {
        if idx >= self.raw.len {
            return None;
        }
        self.locals.get(idx)
    }

    /// Returns the boxed registers and upvalues of frame `idx`, growing the table on demand.
    ///
    /// Returns `None` only when `idx` is not an active frame.
    pub(crate) fn locals_or_alloc(&mut self, idx: usize) -> Option<&mut FrameLocals> {
        if idx >= self.raw.len {
            return None;
        }
        if self.locals.len() <= idx {
            self.locals.resize_with(idx + 1, FrameLocals::default);
        }
        self.locals.get_mut(idx)
    }

    /// Returns the upvalues captured by frame `idx`.
    #[inline]
    pub(crate) fn upvalues(&self, idx: usize) -> Option<&Rc<[UpvalueId]>> {
        self.locals(idx)?.upvalues.as_ref()
    }

    /// Returns the upvalue cell boxing register `reg` of frame `idx`.
    #[inline]
    pub(crate) fn boxed_slot(&self, idx: usize, reg: u16) -> Option<UpvalueId> {
        self.locals(idx)?.boxed.get(reg as usize).copied().flatten()
    }

    /// Returns true when any active frame was pushed by JIT code.
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    pub(crate) fn has_jit_frames(&self) -> bool {
        self.iter().any(Frame::is_jit)
    }

    /// Sets the JIT push limit to `max_depth` frames and returns the shared view.
    ///
    /// The limit never exceeds the buffer, so JIT pushes never need growth.
    /// The pointer stays valid while this stack is not moved.
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    #[inline]
    pub(crate) fn prepare_jit(&mut self, max_depth: usize) -> *mut FrameStackRaw {
        self.raw.cap = max_depth.min(self.buf.len());
        std::ptr::addr_of_mut!(self.raw)
    }

    /// Appends GC roots held by active frames, their extras, and their locals' upvalue IDs.
    pub(crate) fn push_roots(&self, roots: &mut Vec<JsValue>, upvalue_ids: &mut Vec<UpvalueId>) {
        for (idx, frame) in self.iter().enumerate() {
            roots.push(frame.this_val);
            roots.push(frame.callee);
            if let Some(e) = self.extras(idx) {
                e.push_roots(roots);
            }
            if let Some(l) = self.locals(idx) {
                upvalue_ids.extend(l.upvalue_ids());
            }
        }
    }

    /// Returns the number of pooled extras records, free or in use.
    #[cfg(test)]
    fn extras_pool_len(&self) -> usize {
        self.extras.len()
    }

    fn release_extras(&mut self, e: u32) {
        if e == NO_EXTRAS {
            return;
        }
        if let Some(rec) = self.extras.get_mut(e as usize) {
            rec.reset();
            self.free_extras.push(e);
        }
    }

    fn take_extras(&mut self, e: u32) -> Option<FrameExtras> {
        if e == NO_EXTRAS {
            return None;
        }
        let rec = self.extras.get_mut(e as usize)?;
        let out = std::mem::take(rec);
        self.free_extras.push(e);
        if out.is_empty() { None } else { Some(out) }
    }
}

impl std::ops::Index<usize> for FrameStack {
    type Output = Frame;

    #[inline]
    fn index(&self, idx: usize) -> &Frame {
        &self.as_slice()[idx]
    }
}

impl std::ops::IndexMut<usize> for FrameStack {
    #[inline]
    fn index_mut(&mut self, idx: usize) -> &mut Frame {
        &mut self.as_mut_slice()[idx]
    }
}

impl<'a> IntoIterator for &'a FrameStack {
    type Item = &'a Frame;
    type IntoIter = std::slice::Iter<'a, Frame>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(proto_id: u32) -> Frame {
        Frame::new(proto_id, 0, 4, JsValue::undefined())
    }

    #[test]
    fn push_pop_tracks_len_and_order() {
        let mut s = FrameStack::with_capacity(2);
        assert!(s.is_empty());
        assert_eq!(s.push(frame(1)), 0);
        assert_eq!(s.push(frame(2)), 1);
        assert_eq!(s.push(frame(3)), 2);
        assert_eq!(s.len(), 3);
        assert_eq!(s.last().map(|f| f.proto_id), Some(3));
        assert_eq!(s[1].proto_id, 2);
        assert_eq!(s.pop().map(|f| f.proto_id), Some(3));
        assert_eq!(s.pop().map(|f| f.proto_id), Some(2));
        assert_eq!(s.len(), 1);
        assert!(s.get(1).is_none());
    }

    #[test]
    fn growth_updates_raw_view() {
        let mut s = FrameStack::with_capacity(1);
        for i in 0..64 {
            s.push(frame(i));
        }
        assert_eq!(s.raw.len, 64);
        assert!(s.buf.len() >= 64);
        assert_eq!(s.raw.ptr, s.buf.as_mut_ptr());
        s.prepare_jit(16);
        assert_eq!(s.raw.cap, 16);
        s.prepare_jit(usize::MAX);
        assert_eq!(s.raw.cap, s.buf.len());
    }

    #[test]
    fn extras_are_lazy() {
        let mut s = FrameStack::with_capacity(4);
        let idx = s.push(frame(0));
        assert!(s.extras(idx).is_none());
        assert!(s.new_target(idx).is_undefined());
        assert!(!s.has_with(idx));
        assert_eq!(s.extras_pool_len(), 0);
        if let Some(e) = s.extras_or_alloc(idx) {
            e.with_stack.push(JsValue::null());
        }
        assert!(s.has_with(idx));
        assert_eq!(s.extras_pool_len(), 1);
    }

    #[test]
    fn extras_are_recycled_and_reset() {
        let mut s = FrameStack::with_capacity(4);
        let a = s.push(frame(0));
        if let Some(e) = s.extras_or_alloc(a) {
            e.new_target = JsValue::from_int(7);
            e.try_stack.push(TryHandler {
                catch_target: 1,
                catch_reg: 0,
                finally_target: u32::MAX,
                with_depth: 0,
            });
        }
        s.pop();
        let b = s.push(frame(1));
        assert!(s.extras(b).is_none());
        let rec = s.extras_or_alloc(b).map(|e| (e.is_empty(), e.try_stack.capacity()));
        assert_eq!(rec.map(|r| r.0), Some(true));
        assert!(rec.is_some_and(|r| r.1 >= 1));
        assert_eq!(s.extras_pool_len(), 1);
    }

    #[test]
    fn nested_frames_get_distinct_extras() {
        let mut s = FrameStack::with_capacity(4);
        let a = s.push(frame(0));
        let b = s.push(frame(1));
        if let Some(e) = s.extras_or_alloc(a) {
            e.new_target = JsValue::from_int(1);
        }
        if let Some(e) = s.extras_or_alloc(b) {
            e.new_target = JsValue::from_int(2);
        }
        assert_eq!(s.new_target(a).as_int(), Some(1));
        assert_eq!(s.new_target(b).as_int(), Some(2));
        assert_eq!(s.extras_pool_len(), 2);
    }

    #[test]
    fn saved_frames_round_trip() {
        let mut s = FrameStack::with_capacity(4);
        let idx = s.push(frame(5));
        if let Some(e) = s.extras_or_alloc(idx) {
            e.with_stack.push(JsValue::from_int(9));
        }
        if let Some(l) = s.locals_or_alloc(idx) {
            l.boxed = vec![None, Some(UpvalueId(3))];
        }
        let saved = s.pop_saved();
        assert!(s.is_empty());
        let saved = saved.unwrap_or_default();
        assert_eq!(saved.frame.proto_id, 5);
        assert_eq!(saved.frame.extras, NO_EXTRAS);
        assert_eq!(saved.locals.boxed.len(), 2);
        let back = s.push_saved(saved);
        assert!(s.has_with(back));
        assert_eq!(s.boxed_slot(back, 1), Some(UpvalueId(3)));
        s.pop();
        let again = s.push(frame(6));
        assert!(s.extras(again).is_none());
        assert_eq!(s.boxed_slot(again, 1), None);
    }

    #[test]
    fn pop_clears_locals() {
        let mut s = FrameStack::with_capacity(4);
        let idx = s.push(frame(0));
        if let Some(l) = s.locals_or_alloc(idx) {
            l.upvalues = Some(Rc::from(vec![UpvalueId(1)]));
        }
        assert!(s.upvalues(idx).is_some());
        s.pop();
        let idx = s.push(frame(0));
        assert!(s.upvalues(idx).is_none());
    }

    #[test]
    fn replace_top_restores_record_and_releases_temp_extras() {
        let mut s = FrameStack::with_capacity(4);
        let mut jf = frame(1);
        jf.flags = FRAME_JIT;
        s.push(frame(0));
        s.push(jf);
        let saved = s.replace_top(frame(2));
        assert_eq!(s.last().map(|f| f.proto_id), Some(2));
        if let Some(e) = s.extras_or_alloc(1) {
            e.with_stack.push(JsValue::null());
        }
        if let Some(saved) = saved {
            s.restore_top(saved);
        }
        assert!(s.last().is_some_and(Frame::is_jit));
        assert!(s.extras(1).is_none());
        let again = s.push(frame(3));
        assert!(s.extras_or_alloc(again).is_some_and(|e| e.is_empty()));
        assert_eq!(s.extras_pool_len(), 1);
    }

    #[test]
    fn jit_flag_is_visible() {
        let mut s = FrameStack::with_capacity(4);
        s.push(frame(0));
        assert!(!s.has_jit_frames());
        let mut jf = frame(1);
        jf.flags = FRAME_JIT;
        s.push(jf);
        assert!(s.has_jit_frames());
        s.pop();
        assert!(!s.has_jit_frames());
    }
}
