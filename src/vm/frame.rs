//! Flat call-frame stack shared by the interpreter and direct JIT calls.
//!
//! - `Frame` is a plain `Copy` record. JIT code writes it in place.
//! - Rare per-frame state lives in pooled `FrameExtras`, attached on first use.

use crate::error::EcmaError;
use crate::value::{Handle, HeapKind, JsValue};

use super::state::TryHandler;

/// `Frame::extras` value for a frame without attached extras.
pub const NO_EXTRAS: u32 = u32::MAX;

/// `Frame::context` value for a frame without a lexical context.
pub const NO_CONTEXT: u32 = u32::MAX;

/// Upper bound on reserved call-frame slots for [`FrameStack`].
pub(crate) const MAX_FRAME_STACK: usize = 1_048_576;

/// Frame flag: derived class constructor frame.
pub(crate) const FRAME_DERIVED_CTOR: u16 = 1 << 0;
/// Frame flag: `async` function frame.
pub(crate) const FRAME_ASYNC: u16 = 1 << 1;
/// Frame flag: generator or async generator frame.
pub(crate) const FRAME_GENERATOR: u16 = 1 << 2;
/// Frame flag: frame pushed by a direct native-to-native JIT call.
pub const FRAME_JIT: u16 = 1 << 3;
/// Frame flag: `new.target` equals `callee` when `FrameExtras::new_target` is unset.
pub const FRAME_NEW_TARGET_IS_CALLEE: u16 = 1 << 4;
/// Frame flag: frame invoked via `[[Construct]]` (`new` / `super()` / `Reflect.construct`).
pub(crate) const FRAME_CONSTRUCT: u16 = 1 << 5;
/// Frame flag: async frame appended when a rejected promise resumes an `await`.
pub(crate) const FRAME_AWAITED: u16 = 1 << 6;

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
    /// Context heap slot index, or `NO_CONTEXT`.
    pub(crate) context: u32,
}

// The baseline JIT writes `flags` and `argc` with one 32-bit store, and `extras` and
// `context` with one 64-bit store. These checks pin that layout.
const _: () = {
    assert!(std::mem::offset_of!(Frame, argc) == std::mem::offset_of!(Frame, flags) + 2);
    assert!(std::mem::offset_of!(Frame, context) == std::mem::offset_of!(Frame, extras) + 4);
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
            context: NO_CONTEXT,
        }
    }

    /// Encodes an optional context handle as a raw `Frame::context` slot index.
    #[inline]
    pub(crate) const fn encode_context(ctx: Option<Handle>) -> u32 {
        match ctx {
            Some(h) => h.index(),
            None => NO_CONTEXT,
        }
    }

    /// Returns the active context handle of this frame, if any.
    #[inline]
    pub(crate) const fn context(&self) -> Option<Handle> {
        if self.context == NO_CONTEXT {
            None
        } else {
            Some(Handle::new(HeapKind::Context, self.context))
        }
    }

    /// Sets the active context handle of this frame.
    #[inline]
    pub(crate) fn set_context(&mut self, ctx: Option<Handle>) {
        self.context = Self::encode_context(ctx);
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
    /// Per-evaluation tagged template ID for script/module/eval top-level frames (`0` = none).
    pub(crate) eval_id: u64,
    /// Caller's realm when this frame switched realms on entry.
    pub(crate) caller_realm: Option<super::RealmId>,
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
        self.eval_id = 0;
        self.caller_realm = None;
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
            && self.eval_id == 0
            && self.caller_realm.is_none()
    }

    /// Visits every GC-visible value held by this record with its root group name.
    pub(crate) fn visit_roots(&self, f: &mut impl FnMut(&'static str, JsValue)) {
        for &v in &self.with_stack {
            f("frames", v);
        }
        f("frames", self.new_target);
        if let Some(p) = self.async_promise {
            f("frames", JsValue::from_handle(p));
        }
        if let Some(g) = self.generator {
            f("frames", JsValue::from_handle(g));
        }
        for (_, _, exc) in &self.pending_throws {
            if let Some(v) = exc {
                f("pending_throws", *v);
            }
        }
        for h in &self.try_stack {
            if let Some(ctx) = h.context {
                f("frames", JsValue::from_handle(ctx));
            }
        }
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

    /// Visits every GC-visible value held by this frame with its root group name.
    pub(crate) fn visit_roots(&self, f: &mut impl FnMut(&'static str, JsValue)) {
        f("async_continuations", self.frame.this_val);
        f("async_continuations", self.frame.callee);
        if let Some(ctx) = self.frame.context() {
            f("async_continuations", JsValue::from_handle(ctx));
        }
        if let Some(e) = &self.extras {
            e.visit_roots(&mut |_, v| f("async_continuations", v));
        }
    }
}

/// Raw view of the frame stack shared with JIT code.
///
/// JIT code pushes only while `len < cap`: it writes a `Frame` at `ptr[len]` and bumps `len`.
/// On return it stores the saved `len` back. The backing buffer is reserved once for the
/// VM's lifetime (and only grown while no JIT code is active), so `ptr` stays stable during
/// every JIT call.
#[repr(C)]
#[derive(Debug)]
pub struct FrameStackRaw {
    /// Base of the frame buffer. Every slot in `0..buf.len()` is initialized.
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
    /// Maximum call depth configured at the last JIT entry (`usize::MAX` until set).
    max_depth: usize,
    /// Extras records. Free entries are listed in `free_extras`.
    extras: Vec<FrameExtras>,
    /// Indices of free entries in `extras`.
    free_extras: Vec<u32>,
}

impl FrameStack {
    /// Creates a stack with `cap` initialized and reserved frame slots.
    #[cfg(test)]
    pub(crate) fn with_capacity(cap: usize) -> Self {
        Self::with_reserved(cap, cap)
    }

    /// Creates a stack reserving virtual address space for `max_cap` frames while
    /// initializing only `initial_len` slots up front.
    ///
    /// Growth up to `reserved_capacity()` only extends `buf.len()` and never reallocates.
    pub(crate) fn with_reserved(initial_len: usize, max_cap: usize) -> Self {
        let reserved = max_cap.clamp(1, MAX_FRAME_STACK);
        let init = initial_len.clamp(1, reserved);
        let mut buf = Vec::with_capacity(reserved);
        buf.resize(init, Frame::default());
        let raw = FrameStackRaw {
            ptr: buf.as_mut_ptr(),
            len: 0,
            cap: 0,
        };
        Self {
            buf,
            raw,
            max_depth: reserved,
            extras: Vec::new(),
            free_extras: Vec::new(),
        }
    }

    /// Returns the fixed reserved capacity of the backing frame buffer.
    #[inline]
    pub(crate) fn reserved_capacity(&self) -> usize {
        self.buf.capacity()
    }

    /// Increases the reserved backing buffer capacity while no JIT code is running.
    ///
    /// Callers must ensure `Vm::jit_ctx_depth == 0` before calling this method.
    pub(crate) fn reserve_idle(&mut self, new_cap: usize) {
        let target = new_cap.clamp(1, MAX_FRAME_STACK);
        if target > self.buf.capacity() {
            self.buf
                .reserve_exact(target.saturating_sub(self.buf.len()));
            self.raw.ptr = self.buf.as_mut_ptr();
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
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn last_mut(&mut self) -> Option<&mut Frame> {
        self.as_mut_slice().last_mut()
    }

    /// Pushes `frame` and returns its index. The frame must carry `NO_EXTRAS`.
    #[inline]
    pub(crate) fn push(&mut self, mut frame: Frame) -> Result<usize, EcmaError> {
        frame.extras = NO_EXTRAS;
        let idx = self.raw.len;
        if let Some(slot) = self.buf.get_mut(idx) {
            *slot = frame;
        } else {
            let cap = self.buf.capacity();
            if idx >= cap {
                return Err(EcmaError::RangeError(
                    "Maximum call stack size exceeded".to_owned(),
                ));
            }
            let old_ptr = self.buf.as_ptr();
            let new_len = self.buf.len().saturating_mul(2).max(idx + 1).min(cap);
            self.buf.resize(new_len, Frame::default());
            debug_assert_eq!(
                old_ptr,
                self.buf.as_ptr(),
                "FrameStack::buf must never reallocate"
            );
            if let Some(slot) = self.buf.get_mut(idx) {
                *slot = frame;
            }
            self.raw.cap = self.buf.len().min(self.max_depth).min(cap);
        }
        self.raw.len = idx + 1;
        Ok(idx)
    }

    /// Pops the top frame and recycles its extras.
    ///
    /// The returned copy carries `NO_EXTRAS`.
    #[inline]
    pub(crate) fn pop(&mut self) -> Option<Frame> {
        let idx = self.raw.len.checked_sub(1)?;
        let mut frame = *self.buf.get(idx)?;
        self.raw.len = idx;
        self.release_extras(frame.extras);
        frame.extras = NO_EXTRAS;
        Some(frame)
    }

    /// Pops the top frame and moves its extras out.
    pub(crate) fn pop_saved(&mut self) -> Option<SavedFrame> {
        let idx = self.raw.len.checked_sub(1)?;
        let mut frame = *self.buf.get(idx)?;
        self.raw.len = idx;
        let extras = self.take_extras(frame.extras);
        frame.extras = NO_EXTRAS;
        Some(SavedFrame { frame, extras })
    }

    /// Pushes a saved frame and reattaches its extras. Returns its index.
    pub(crate) fn push_saved(&mut self, saved: SavedFrame) -> Result<usize, EcmaError> {
        let idx = self.push(saved.frame)?;
        if let Some(extras) = saved.extras
            && !extras.is_empty()
            && let Some(slot) = self.extras_or_alloc(idx)
        {
            *slot = extras;
        }
        Ok(idx)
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
        if let Some(e) = self.extras(idx)
            && !e.new_target.is_undefined()
        {
            return e.new_target;
        }
        self.get(idx)
            .filter(|f| f.flags & FRAME_NEW_TARGET_IS_CALLEE != 0)
            .map_or_else(JsValue::undefined, |f| f.callee)
    }

    /// Returns true when frame `idx` has an active `with` object.
    #[inline]
    pub(crate) fn has_with(&self, idx: usize) -> bool {
        self.extras(idx).is_some_and(|e| !e.with_stack.is_empty())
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
        let effective_max = max_depth.min(self.buf.capacity());
        self.max_depth = effective_max;
        self.raw.cap = effective_max.min(self.buf.len());
        std::ptr::addr_of_mut!(self.raw)
    }

    /// Returns the current JIT push limit (`raw.cap`).
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    #[inline]
    pub(crate) fn raw_cap(&self) -> usize {
        self.raw.cap
    }

    /// Extends the initialized prefix of the backing buffer so JIT direct calls can push
    /// up to `min_len` frames without exceeding `max_depth` or the reserved capacity.
    ///
    /// Never reallocates. Returns `false` if `min_len` exceeds `max_depth` or reserved capacity.
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    pub(crate) fn grow_for_jit(&mut self, min_len: usize, max_depth: usize) -> bool {
        let effective_max = max_depth.min(self.buf.capacity());
        self.max_depth = effective_max;
        if min_len > effective_max {
            return false;
        }
        if self.buf.len() < min_len {
            let old_ptr = self.buf.as_ptr();
            let new_len = self
                .buf
                .len()
                .saturating_mul(2)
                .max(min_len)
                .min(effective_max);
            self.buf.resize(new_len, Frame::default());
            debug_assert_eq!(
                old_ptr,
                self.buf.as_ptr(),
                "FrameStack::buf must never reallocate"
            );
        }
        self.raw.cap = self.buf.len().min(effective_max);
        true
    }

    /// Visits GC roots held by active frames and their extras with their root group name.
    pub(crate) fn visit_roots(&self, f: &mut impl FnMut(&'static str, JsValue)) {
        for (idx, frame) in self.iter().enumerate() {
            f("frames", frame.this_val);
            f("frames", frame.callee);
            if let Some(ctx) = frame.context() {
                f("frames", JsValue::from_handle(ctx));
            }
            if let Some(e) = self.extras(idx) {
                e.visit_roots(f);
            }
        }
    }

    /// Returns the number of pooled extras records, free or in use.
    #[cfg(test)]
    fn extras_pool_len(&self) -> usize {
        self.extras.len()
    }

    /// Releases and detaches the pooled extras of frame `idx`, if any.
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    #[inline]
    pub(crate) fn release_extras_at(&mut self, idx: usize) {
        let Some(f) = self.get_mut(idx) else {
            return;
        };
        let e = f.extras;
        if e == NO_EXTRAS {
            return;
        }
        f.extras = NO_EXTRAS;
        self.release_extras(e);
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
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn frame(proto_id: u32) -> Frame {
        Frame::new(proto_id, 0, 4, JsValue::undefined())
    }

    #[test]
    fn push_pop_tracks_len_and_order() {
        let mut s = FrameStack::with_reserved(2, 4);
        assert!(s.is_empty());
        assert_eq!(s.push(frame(1)).unwrap(), 0);
        assert_eq!(s.push(frame(2)).unwrap(), 1);
        assert_eq!(s.push(frame(3)).unwrap(), 2);
        assert_eq!(s.len(), 3);
        assert_eq!(s.last().map(|f| f.proto_id), Some(3));
        assert_eq!(s[1].proto_id, 2);
        assert_eq!(s.pop().map(|f| f.proto_id), Some(3));
        assert_eq!(s.pop().map(|f| f.proto_id), Some(2));
        assert_eq!(s.len(), 1);
        assert!(s.get(1).is_none());
    }

    #[test]
    fn push_past_reserved_capacity_returns_range_error() {
        let mut s = FrameStack::with_reserved(1, 2);
        assert_eq!(s.push(frame(1)).unwrap(), 0);
        assert_eq!(s.push(frame(2)).unwrap(), 1);
        assert!(matches!(
            &s.push(frame(3)),
            Err(EcmaError::RangeError(msg)) if msg == "Maximum call stack size exceeded"
        ));
        assert_eq!(s.len(), 2);
    }

    #[test]
    fn growth_updates_raw_view() {
        let mut s = FrameStack::with_reserved(1, 64);
        let initial_ptr = s.raw.ptr;
        for i in 0..64 {
            s.push(frame(i)).unwrap();
        }
        assert_eq!(s.raw.len, 64);
        assert_eq!(s.buf.len(), 64);
        assert_eq!(s.raw.ptr, initial_ptr);
        assert_eq!(s.raw.ptr, s.buf.as_mut_ptr());
        s.prepare_jit(16);
        assert_eq!(s.raw.cap, 16);
        s.prepare_jit(usize::MAX);
        assert_eq!(s.raw.cap, s.buf.len());
        assert!(!s.grow_for_jit(65, 128));
    }

    #[test]
    fn extras_are_lazy() {
        let mut s = FrameStack::with_capacity(4);
        let idx = s.push(frame(0)).unwrap();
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
        let a = s.push(frame(0)).unwrap();
        if let Some(e) = s.extras_or_alloc(a) {
            e.new_target = JsValue::from_int(7);
            e.try_stack.push(TryHandler {
                catch_target: 1,
                catch_reg: 0,
                finally_target: u32::MAX,
                with_depth: 0,
                context: None,
            });
        }
        s.pop();
        let b = s.push(frame(1)).unwrap();
        assert!(s.extras(b).is_none());
        let rec = s
            .extras_or_alloc(b)
            .map(|e| (e.is_empty(), e.try_stack.capacity()));
        assert_eq!(rec.map(|r| r.0), Some(true));
        assert!(rec.is_some_and(|r| r.1 >= 1));
        assert_eq!(s.extras_pool_len(), 1);
    }

    #[test]
    fn nested_frames_get_distinct_extras() {
        let mut s = FrameStack::with_capacity(4);
        let a = s.push(frame(0)).unwrap();
        let b = s.push(frame(1)).unwrap();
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
        let ctx = Handle::new(HeapKind::Context, 3);
        let mut s = FrameStack::with_capacity(4);
        let idx = s.push(frame(5)).unwrap();
        s[idx].set_context(Some(ctx));
        if let Some(e) = s.extras_or_alloc(idx) {
            e.with_stack.push(JsValue::from_int(9));
        }
        let saved = s.pop_saved();
        assert!(s.is_empty());
        let saved = saved.unwrap_or_default();
        assert_eq!(saved.frame.proto_id, 5);
        assert_eq!(saved.frame.extras, NO_EXTRAS);
        assert_eq!(saved.frame.context(), Some(ctx));
        let back = s.push_saved(saved).unwrap();
        assert!(s.has_with(back));
        assert_eq!(s[back].context(), Some(ctx));
        s.pop();
        let again = s.push(frame(6)).unwrap();
        assert!(s.extras(again).is_none());
        assert_eq!(s[again].context(), None);
    }

    #[test]
    fn context_round_trip_and_roots() {
        let ctx0 = Handle::new(HeapKind::Context, 0);
        let try_ctx = Handle::new(HeapKind::Context, 7);
        let mut s = FrameStack::with_capacity(4);
        let idx = s.push(frame(0)).unwrap();
        assert_eq!(s[idx].context, NO_CONTEXT);
        assert_eq!(s[idx].context(), None);
        s[idx].set_context(Some(ctx0));
        assert_eq!(s[idx].context(), Some(ctx0));
        assert_eq!(Frame::encode_context(None), NO_CONTEXT);
        assert_eq!(Frame::encode_context(Some(ctx0)), 0);
        if let Some(e) = s.extras_or_alloc(idx) {
            e.try_stack.push(TryHandler {
                catch_target: 1,
                catch_reg: 0,
                finally_target: u32::MAX,
                with_depth: 0,
                context: Some(try_ctx),
            });
        }
        let mut roots = Vec::new();
        s.visit_roots(&mut |_, v| roots.push(v));
        assert!(roots.contains(&JsValue::from_handle(ctx0)));
        assert!(roots.contains(&JsValue::from_handle(try_ctx)));
        s[idx].set_context(None);
        assert_eq!(s[idx].context(), None);
    }

    #[test]
    fn jit_flag_is_visible() {
        let mut s = FrameStack::with_capacity(4);
        s.push(frame(0)).unwrap();
        assert!(!s.has_jit_frames());
        let mut jf = frame(1);
        jf.flags = FRAME_JIT;
        s.push(jf).unwrap();
        assert!(s.has_jit_frames());
        s.pop();
        assert!(!s.has_jit_frames());
    }
}
