//! Real ECMAScript `Error` constructors, `.stack`, `.cause`, and `Error.isError`.

use crate::error::{EcmaError, EcmaResult};
use crate::property::{HostData, PropertyAttributes, PropertyDescriptor, PropertyKind};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::{FRAME_AWAITED, FRAME_CONSTRUCT, Vm};

const INLINE_FRAMES: usize = 4;
/// Private `StackFrameRecord::flags` bit marking a native/built-in call frame.
const STACK_FRAME_NATIVE: u16 = 1 << 15;
/// Private `StackFrameRecord::flags` bit marking a synthetic `<instance_members_initializer>` frame.
const STACK_FRAME_FIELD_INIT: u16 = 1 << 14;
/// Private `StackFrameRecord::flags` bit marking a frame whose `pc` is a source byte offset
/// (`proto.source_start`) rather than a bytecode PC.
const STACK_FRAME_PC_IS_OFFSET: u16 = 1 << 13;

/// Compact, allocation-free snapshot of one call frame captured at `Error` creation.
#[derive(Clone, Copy)]
pub(crate) struct StackFrameRecord {
    proto_id: u32,
    pc: u32,
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    frame_idx: u32,
    flags: u16,
    /// Per-function lazy eval caller captured from `vm.fn_eval_origins` for `new Function`.
    eval_caller: Option<crate::bytecode::EvalCallerInfo>,
    /// Receiver value traced by GC via [`HostData::trace`], or `undefined`.
    this_val: JsValue,
    /// Native/built-in callee handle when `STACK_FRAME_NATIVE` is set; traced by GC.
    native_callee: JsValue,
    /// Outer promise of an `async` function frame, or `undefined`; traced by GC.
    async_promise: JsValue,
}

impl StackFrameRecord {
    const EMPTY: Self = Self {
        proto_id: 0,
        pc: 0,
        frame_idx: u32::MAX,
        flags: 0,
        eval_caller: None,
        this_val: JsValue::undefined(),
        native_callee: JsValue::undefined(),
        async_promise: JsValue::undefined(),
    };

    #[inline]
    fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        if self.this_val.as_handle().is_some() {
            visitor(self.this_val);
        }
        if self.native_callee.as_handle().is_some() {
            visitor(self.native_callee);
        }
        if self.async_promise.as_handle().is_some() {
            visitor(self.async_promise);
        }
    }

    #[inline]
    fn trace_protos(&self, visitor: &mut dyn FnMut(u32)) {
        if (self.flags & STACK_FRAME_NATIVE) == 0 {
            visitor(self.proto_id);
        }
        if let Some(caller) = self.eval_caller {
            visitor(caller.proto_id);
        }
    }
}

/// Inline-first buffer avoiding a second heap allocation for shallow stacks.
#[allow(clippy::large_enum_variant)]
pub(crate) enum CapturedFrames {
    Inline {
        len: u8,
        buf: [StackFrameRecord; INLINE_FRAMES],
    },
    Heap(Vec<StackFrameRecord>),
}

impl CapturedFrames {
    fn empty() -> Self {
        Self::Inline {
            len: 0,
            buf: [StackFrameRecord::EMPTY; INLINE_FRAMES],
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => usize::from(*len),
            Self::Heap(v) => v.len(),
        }
    }

    fn push(&mut self, rec: StackFrameRecord) {
        match self {
            Self::Inline { len, buf } => {
                let idx = usize::from(*len);
                if idx < INLINE_FRAMES {
                    buf[idx] = rec;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(INLINE_FRAMES * 2);
                    v.extend_from_slice(&buf[..]);
                    v.push(rec);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(rec),
        }
    }

    fn as_slice(&self) -> &[StackFrameRecord] {
        match self {
            Self::Inline { len, buf } => &buf[..usize::from(*len)],
            Self::Heap(v) => v.as_slice(),
        }
    }

    pub(crate) fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        for rec in self.as_slice() {
            rec.trace(visitor);
        }
    }

    pub(crate) fn trace_protos(&self, visitor: &mut dyn FnMut(u32)) {
        for rec in self.as_slice() {
            rec.trace_protos(visitor);
        }
    }

    #[cfg(feature = "jit")]
    pub(crate) fn patch_frame_pc(&mut self, frame_idx: u32, pc: u32) {
        let slice = match self {
            Self::Inline { len, buf } => &mut buf[..usize::from(*len)],
            Self::Heap(v) => v.as_mut_slice(),
        };
        for rec in slice {
            if rec.frame_idx == frame_idx {
                rec.pc = pc;
            }
        }
    }
}

/// Lazily formatted stack trace state shared by `Error` objects and `captureStackTrace` targets.
#[allow(clippy::large_enum_variant)]
enum ErrorStack {
    None,
    Lazy { frames: CapturedFrames },
    Formatted(String),
    FormattedValue(JsValue),
}

impl ErrorStack {
    fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        match self {
            Self::Lazy { frames } => frames.trace(visitor),
            Self::FormattedValue(v) if v.as_handle().is_some() => visitor(*v),
            _ => {}
        }
    }

    fn trace_protos(&self, visitor: &mut dyn FnMut(u32)) {
        if let Self::Lazy { frames } = self {
            frames.trace_protos(visitor);
        }
    }
}

/// Unforgeable internal brand marking real ECMAScript `Error` objects.
struct ErrorBrand {
    stack: ErrorStack,
}

impl HostData for ErrorBrand {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        self.stack.trace(visitor);
    }

    fn trace_protos(&self, visitor: &mut dyn FnMut(u32)) {
        self.stack.trace_protos(visitor);
    }
}

/// Non-branded stack storage for `Error.captureStackTrace` on ordinary objects.
struct CapturedStack {
    stack: ErrorStack,
}

impl HostData for CapturedStack {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        self.stack.trace(visitor);
    }

    fn trace_protos(&self, visitor: &mut dyn FnMut(u32)) {
        self.stack.trace_protos(visitor);
    }
}

/// Per-frame snapshot exposed to `Error.prepareStackTrace` as a `CallSite` object.
struct CallSiteData {
    rec: StackFrameRecord,
}

impl HostData for CallSiteData {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        self.rec.trace(visitor);
    }

    fn trace_protos(&self, visitor: &mut dyn FnMut(u32)) {
        self.rec.trace_protos(visitor);
    }
}

/// Returns `true` if `val` is a branded ECMAScript `Error` object.
pub(crate) fn is_error_object(vm: &Vm, val: JsValue) -> bool {
    let Some(h) = val.as_handle() else {
        return false;
    };
    vm.heap.host_data::<ErrorBrand>(h).is_some()
}

fn get_prop_proto_chain(vm: &Vm, start: Handle, key: &str) -> Option<JsValue> {
    let mut cur = start;
    for _ in 0..32 {
        if let Some(v) = vm.heap.get_own_property(cur, key, &vm.shapes) {
            return Some(v);
        }
        let o = vm.heap.obj(cur)?;
        cur = o.proto()?;
    }
    None
}

/// Formats an `Error` object (or ordinary object with `name`/`message` on its prototype chain)
/// as `"Name: message"` (or `name` / `message` if one is empty).
pub(crate) fn format_error_object(vm: &Vm, val: JsValue) -> Option<String> {
    let h = val.as_handle()?;
    let is_branded = vm.heap.host_data::<ErrorBrand>(h).is_some();
    let name_val = get_prop_proto_chain(vm, h, "name");
    let msg_val = get_prop_proto_chain(vm, h, "message");
    if !is_branded && name_val.is_none() && msg_val.is_none() {
        return None;
    }
    let name = name_val.map(|v| vm.format_value(v)).unwrap_or_else(|| {
        if is_branded {
            "Error".into()
        } else {
            String::new()
        }
    });
    let msg = msg_val.map(|v| vm.format_value(v)).unwrap_or_default();
    if name.is_empty() {
        Some(msg)
    } else if msg.is_empty() {
        Some(name)
    } else {
        Some(format!("{name}: {msg}"))
    }
}

fn read_stack_trace_limit(vm: &Vm) -> Option<usize> {
    let Some(err_ctor) = vm.cur_realm.globals.get("Error").copied() else {
        return Some(10);
    };
    let Some(nid) = err_ctor
        .as_handle()
        .and_then(|h| vm.heap.native_fn(h))
        .map(|id| id.0)
    else {
        return Some(10);
    };
    let Some(bag) = vm.native_props.get(&nid).copied() else {
        return Some(10);
    };
    let val = vm
        .heap
        .get_own_property(bag, "stackTraceLimit", &vm.shapes)?;
    let n = if let Some(i) = val.as_int() {
        f64::from(i)
    } else {
        val.as_number()?
    };
    if n.is_nan() || n <= 0.0 {
        Some(0)
    } else if n.is_infinite() {
        Some(usize::MAX)
    } else {
        Some(n as usize)
    }
}

fn sanitize_receiver(vm: &Vm, this_val: JsValue) -> JsValue {
    if is_object_value(this_val).is_none() || this_val == vm.cur_realm.global_this {
        JsValue::undefined()
    } else {
        this_val
    }
}

fn native_raw_name_cow(vm: &Vm, callee_h: Handle) -> Option<std::borrow::Cow<'_, str>> {
    let nid = vm.heap.native_fn(callee_h)?.0;
    let bag = vm.native_props.get(&nid).copied()?;
    let val = vm.heap.get_own_property(bag, "name", &vm.shapes)?;
    vm.heap.as_str(val).filter(|s| !s.is_empty())
}

fn native_raw_name(vm: &Vm, callee_h: Handle) -> Option<String> {
    native_raw_name_cow(vm, callee_h).map(std::borrow::Cow::into_owned)
}

fn should_skip_native_frame(vm: &Vm, nf: &crate::vm::NativeFrameEntry) -> bool {
    if vm.cur_realm.error_stack_get == Some(nf.callee_handle)
        || vm.cur_realm.error_stack_set == Some(nf.callee_handle)
    {
        return true;
    }
    let Some(name) = native_raw_name_cow(vm, nf.callee_handle) else {
        return true;
    };
    if matches!(
        name.as_ref(),
        "Error"
            | "EvalError"
            | "TypeError"
            | "RangeError"
            | "SyntaxError"
            | "ReferenceError"
            | "URIError"
            | "AggregateError"
            | "SuppressedError"
            | "captureStackTrace"
            | "get stack"
            | "set stack"
            | "call"
            | "apply"
            | "construct"
    ) {
        return true;
    }
    if nf.is_ctor && name.as_ref() == "Array" {
        return true;
    }
    // Check if the callee is `Error` or an Error subclass constructor even if renamed.
    if nf.is_ctor
        && let Some(err_ctor) = vm.cur_realm.globals.get("Error").copied()
        && err_ctor.as_handle() == Some(nf.callee_handle)
    {
        return true;
    }
    false
}

fn resolve_native_frame_display(
    vm: &Vm,
    callee_val: JsValue,
    this_val: JsValue,
    is_ctor: bool,
) -> Option<String> {
    let h = callee_val.as_handle()?;
    let name = native_raw_name(vm, h)?;
    if is_ctor {
        if matches!(name.as_str(), "BigInt" | "Symbol") {
            return Some(name);
        }
        return Some(format!("new {name}"));
    }
    match name.as_str() {
        "eval" | "decodeURIComponent" | "decodeURI" | "encodeURIComponent" | "encodeURI" => {
            return Some(name);
        }
        "parse" | "stringify" => {
            if vm
                .cur_realm
                .globals
                .get("JSON")
                .is_some_and(|j| *j == this_val)
            {
                return Some(format!("JSON.{name}"));
            }
        }
        "next" => {
            if let Some(gh) = this_val.as_handle()
                && gh.kind() == HeapKind::Generator
            {
                if let Some(g) = vm.heap.generator(gh)
                    && let Some(p) = vm.protos.get(g.proto_id as usize)
                    && let Some(gn) = p.name.as_deref().filter(|s| !s.is_empty())
                {
                    return Some(format!("{gn}.next"));
                }
                return Some("Generator.next".into());
            }
        }
        _ => {}
    }
    if vm
        .cur_realm
        .globals
        .get("Reflect")
        .is_some_and(|r| *r == this_val)
    {
        return Some(format!("Reflect.{name}"));
    }
    if let Some(th) = this_val.as_handle() {
        match th.kind() {
            HeapKind::Array => return Some(format!("Array.{name}")),
            HeapKind::String => return Some(format!("String.{name}")),
            HeapKind::Map => return Some(format!("Map.{name}")),
            HeapKind::Set => return Some(format!("Set.{name}")),
            HeapKind::RegExp => return Some(format!("RegExp.{name}")),
            HeapKind::Promise => return Some(format!("Promise.{name}")),
            HeapKind::BigInt => return Some(format!("BigInt.{name}")),
            HeapKind::Symbol => return Some(format!("Symbol.{name}")),
            HeapKind::TypedArray => return Some(format!("TypedArray.{name}")),
            HeapKind::NativeFn => return Some(format!("Function.{name}")),
            _ => {}
        }
    } else if this_val.is_number() || this_val.as_int().is_some() {
        return Some(format!("Number.{name}"));
    } else if this_val.as_bool().is_some() {
        return Some(format!("Boolean.{name}"));
    }
    if let Some(tn) = resolve_type_name(vm, this_val) {
        Some(format!("{tn}.{name}"))
    } else {
        Some(name)
    }
}

pub(crate) fn capture_stack_frames_now(vm: &Vm) -> Option<CapturedFrames> {
    capture_stack_frames(vm, None)
}

/// Appends an awaited async caller frame to a rejected `Error` object when resuming
/// a suspended `async` function or `async generator`.
pub(crate) fn append_awaited_frame(vm: &mut Vm, reason: JsValue, frame_idx: usize) {
    let Some(h) = reason.as_handle() else {
        return;
    };
    let Some(limit) = read_stack_trace_limit(vm) else {
        return;
    };
    if limit == 0 {
        return;
    }
    let Some(frame) = vm.frames.get(frame_idx) else {
        return;
    };
    let eval_caller = if vm.fn_eval_origins.is_empty() {
        None
    } else {
        frame
            .callee
            .as_handle()
            .and_then(|ch| vm.fn_eval_origins.get(&ch).copied())
    };
    let async_promise = vm
        .frames
        .extras(frame_idx)
        .and_then(|e| e.async_promise)
        .map_or(JsValue::undefined(), JsValue::from_handle);
    let rec = StackFrameRecord {
        proto_id: frame.proto_id,
        pc: u32::try_from(frame.ip.saturating_sub(1)).unwrap_or(0),
        frame_idx: u32::MAX,
        flags: frame.flags | FRAME_AWAITED,
        eval_caller,
        this_val: sanitize_receiver(vm, frame.this_val),
        native_callee: JsValue::undefined(),
        async_promise,
    };
    if let Some(brand) = vm.heap.host_data_mut::<ErrorBrand>(h)
        && let ErrorStack::Lazy { frames } = &mut brand.stack
        && frames.len() < limit
    {
        if !rec.async_promise.is_undefined()
            && frames
                .as_slice()
                .iter()
                .any(|f| f.async_promise == rec.async_promise)
        {
            return;
        }
        frames.push(rec);
    }
}

fn push_native_frames_above(
    vm: &Vm,
    nf_idx: &mut usize,
    min_depth: usize,
    skipping: bool,
    limit: usize,
    frames: &mut CapturedFrames,
) {
    while *nf_idx > 0 && vm.native_frames[*nf_idx - 1].frame_depth > min_depth {
        *nf_idx -= 1;
        if skipping || frames.len() >= limit {
            continue;
        }
        let nf = &vm.native_frames[*nf_idx];
        if should_skip_native_frame(vm, nf) {
            continue;
        }
        frames.push(StackFrameRecord {
            proto_id: 0,
            pc: 0,
            frame_idx: u32::MAX,
            flags: STACK_FRAME_NATIVE | if nf.is_ctor { FRAME_CONSTRUCT } else { 0 },
            eval_caller: None,
            this_val: nf.this_val,
            native_callee: JsValue::from_handle(nf.callee_handle),
            async_promise: JsValue::undefined(),
        });
    }
}

#[cfg(feature = "jit")]
#[derive(Clone, Copy)]
enum JitFramePos<'a> {
    CallSite {
        outer_pc: u32,
        chain: &'a [(u32, u32)],
    },
    InlineDeopt {
        frames: &'a [crate::jit::DeoptFrame],
    },
    ResumePc(u32),
}

#[cfg(feature = "jit")]
#[derive(Clone, Copy)]
struct JitEntrySegment {
    entry_fidx: usize,
    fp: usize,
    resume_pc: u32,
    deopt_site_id: u32,
    active_compiled: *const crate::jit::CompiledNativeFn,
    child_frame_exited: u8,
    caller_call_pc: u32,
}

#[cfg(feature = "jit")]
const JIT_POS_INLINE_CAP: usize = 16;

#[cfg(feature = "jit")]
#[allow(clippy::large_enum_variant)]
enum JitFramePositions<'a> {
    Inline {
        base: usize,
        len: usize,
        slots: [Option<JitFramePos<'a>>; JIT_POS_INLINE_CAP],
    },
    Heap {
        base: usize,
        slots: Vec<Option<JitFramePos<'a>>>,
    },
}

#[cfg(feature = "jit")]
impl<'a> JitFramePositions<'a> {
    #[inline]
    fn empty() -> Self {
        Self::Inline {
            base: 0,
            len: 0,
            slots: [None; JIT_POS_INLINE_CAP],
        }
    }

    #[inline]
    fn new(base: usize, len: usize) -> Self {
        if len <= JIT_POS_INLINE_CAP {
            Self::Inline {
                base,
                len,
                slots: [None; JIT_POS_INLINE_CAP],
            }
        } else {
            Self::Heap {
                base,
                slots: vec![None; len],
            }
        }
    }

    #[inline]
    fn get(&self, fidx: usize) -> Option<JitFramePos<'a>> {
        match self {
            Self::Inline { base, len, slots } => {
                let off = fidx.checked_sub(*base)?;
                if off < *len { slots[off] } else { None }
            }
            Self::Heap { base, slots } => slots.get(fidx.checked_sub(*base)?).copied().flatten(),
        }
    }

    #[inline]
    fn set(&mut self, fidx: usize, pos: JitFramePos<'a>) {
        match self {
            Self::Inline { base, len, slots } => {
                if let Some(off) = fidx.checked_sub(*base)
                    && off < *len
                {
                    slots[off] = Some(pos);
                }
            }
            Self::Heap { base, slots } => {
                if let Some(off) = fidx.checked_sub(*base)
                    && let Some(slot) = slots.get_mut(off)
                {
                    *slot = Some(pos);
                }
            }
        }
    }
}

#[cfg(feature = "jit")]
const JIT_SEG_INLINE_CAP: usize = 8;

#[cfg(feature = "jit")]
#[inline(never)]
#[allow(unsafe_code)]
fn collect_jit_frame_positions(
    vm: &Vm,
    min_fidx: usize,
    top_needed: usize,
) -> JitFramePositions<'_> {
    let frame_count = vm.frames.len();
    if vm.jit_ctx_depth == 0 || vm.jit_stack_top == 0 || frame_count == 0 || min_fidx >= top_needed
    {
        return JitFramePositions::empty();
    }
    let window_end = top_needed.min(frame_count);
    let window_start = min_fidx.min(window_end);
    if window_start >= window_end {
        return JitFramePositions::empty();
    }
    let mut has_jit_in_window = false;
    for i in window_start..window_end {
        if (vm.frames[i].flags & crate::vm::FRAME_JIT) != 0 {
            has_jit_in_window = true;
            break;
        }
    }
    if !has_jit_in_window {
        return JitFramePositions::empty();
    }

    let resolve_entry_fidx = |vm_frames_depth: u32| -> usize {
        (vm_frames_depth as usize)
            .saturating_sub(1)
            .min(frame_count - 1)
    };
    let est_segs = vm
        .saved_jit_entries
        .len()
        .saturating_add(vm.active_fast_jit_ctxs.len())
        .saturating_add(1);
    let empty_seg = JitEntrySegment {
        entry_fidx: 0,
        fp: 0,
        resume_pc: u32::MAX,
        deopt_site_id: u32::MAX,
        active_compiled: std::ptr::null(),
        child_frame_exited: 0,
        caller_call_pc: u32::MAX,
    };
    let mut inline_segs = [empty_seg; JIT_SEG_INLINE_CAP];
    let mut inline_seg_len = 0usize;
    let mut heap_segs: Vec<JitEntrySegment> = if est_segs > JIT_SEG_INLINE_CAP {
        Vec::with_capacity(est_segs)
    } else {
        Vec::new()
    };
    let use_heap_segs = est_segs > JIT_SEG_INLINE_CAP;
    let mut push_seg = |seg: JitEntrySegment| {
        if use_heap_segs {
            heap_segs.push(seg);
        } else {
            inline_segs[inline_seg_len] = seg;
            inline_seg_len += 1;
        }
    };
    for s in &vm.saved_jit_entries {
        push_seg(JitEntrySegment {
            entry_fidx: resolve_entry_fidx(s.vm_frames_depth),
            fp: s.jit_fp,
            resume_pc: s.resume_pc,
            deopt_site_id: s.deopt_site_id,
            active_compiled: s.active_compiled,
            child_frame_exited: s.child_frame_exited,
            caller_call_pc: s.caller_call_pc,
        });
    }
    if let Some(ctx) = vm.jit_ctx.as_deref()
        && ctx.jit_fp != 0
    {
        push_seg(JitEntrySegment {
            entry_fidx: resolve_entry_fidx(ctx.vm_frames_depth),
            fp: ctx.jit_fp,
            resume_pc: ctx.resume_pc,
            deopt_site_id: ctx.deopt_site_id,
            active_compiled: ctx.active_compiled,
            child_frame_exited: ctx.child_frame_exited,
            caller_call_pc: ctx.caller_call_pc,
        });
    }
    for &fctx_ptr in &vm.active_fast_jit_ctxs {
        if !fctx_ptr.is_null() {
            // SAFETY: `fctx_ptr` points to a live `FastJsComparator::ctx` on the active call stack.
            let fctx = unsafe { &*fctx_ptr };
            if fctx.jit_fp != 0 {
                push_seg(JitEntrySegment {
                    entry_fidx: resolve_entry_fidx(fctx.vm_frames_depth),
                    fp: fctx.jit_fp,
                    resume_pc: fctx.resume_pc,
                    deopt_site_id: fctx.deopt_site_id,
                    active_compiled: fctx.active_compiled,
                    child_frame_exited: fctx.child_frame_exited,
                    caller_call_pc: fctx.caller_call_pc,
                });
            }
        }
    }
    let segments: &mut [JitEntrySegment] = if use_heap_segs {
        heap_segs.as_mut_slice()
    } else {
        &mut inline_segs[..inline_seg_len]
    };
    if segments.is_empty() {
        return JitFramePositions::empty();
    }
    if segments.len() > 1 {
        segments.sort_unstable_by_key(|s| s.entry_fidx);
    }

    vm.ensure_jit_code_ranges();
    let code_idx = vm.jit_code_ranges.borrow();
    if code_idx.ranges.is_empty() || code_idx.min_addr > code_idx.max_addr {
        return JitFramePositions::empty();
    }
    let min_addr = code_idx.min_addr;
    let max_addr = code_idx.max_addr;
    let ranges = code_idx.ranges.as_slice();

    let sp_anchor: usize = 0;
    let align = std::mem::align_of::<usize>();
    let word_size = std::mem::size_of::<usize>();
    let low_sp = ((&raw const sp_anchor) as usize + (align - 1)) & !(align - 1);
    let high_sp = vm.jit_stack_top;
    if low_sp >= high_sp {
        return JitFramePositions::empty();
    }

    let mut positions = JitFramePositions::new(window_start, window_end - window_start);
    let stubs_range = crate::jit::baseline::shared_baseline_stubs_range();

    for (seg_idx, seg) in segments.iter().enumerate() {
        let entry_fidx = seg.entry_fidx;
        let seg_end = if seg_idx + 1 < segments.len() {
            segments[seg_idx + 1].entry_fidx.min(frame_count)
        } else {
            frame_count
        };
        if entry_fidx >= seg_end || seg_end <= window_start || entry_fidx >= window_end {
            continue;
        }
        let Some(seg_top_fidx) = (entry_fidx..seg_end)
            .rev()
            .find(|&i| (vm.frames[i].flags & crate::vm::FRAME_JIT) != 0)
            .or_else(|| (seg.fp != 0).then_some(entry_fidx))
        else {
            continue;
        };

        // When a direct JIT child has already exited and `jit_resume_child_in_place` runs,
        // `seg.fp` belongs to the caller (`seg_top_fidx - 1`), and `seg_top_fidx` already has
        // its exact `ip` populated by `resume_direct_child_error`.
        let fast_child_bailout = seg.child_frame_exited == 2;
        let child_exited = seg.child_frame_exited == 1;
        let child_still_jit = seg_top_fidx + 1 == seg_end && seg_top_fidx > entry_fidx;
        let fp_owner_fidx = if child_exited && child_still_jit {
            seg_top_fidx - 1
        } else {
            seg_top_fidx
        };
        if !fast_child_bailout && fp_owner_fidx >= window_start && fp_owner_fidx < window_end {
            let owner_frame = &vm.frames[fp_owner_fidx];
            let mut set_inline = false;
            if seg.deopt_site_id != u32::MAX && !seg.active_compiled.is_null() {
                // SAFETY: `active_compiled` is retained in `Vm::jit_retired_code` while `jit_ctx_depth > 0`.
                let sites = unsafe { (*seg.active_compiled).deopt_sites() };
                if let Some(site) = sites.get(seg.deopt_site_id as usize)
                    && site.frames.len() > 1
                    && site.frames[0].proto_id == owner_frame.proto_id
                {
                    positions.set(
                        fp_owner_fidx,
                        JitFramePos::InlineDeopt {
                            frames: site.frames.as_slice(),
                        },
                    );
                    set_inline = true;
                }
            }
            let owner_pc = if child_exited {
                seg.caller_call_pc
            } else {
                seg.resume_pc
            };
            if !set_inline
                && owner_pc != u32::MAX
                && vm
                    .protos
                    .get(owner_frame.proto_id as usize)
                    .is_some_and(|p| (owner_pc as usize) < p.code.len())
            {
                positions.set(fp_owner_fidx, JitFramePos::ResumePc(owner_pc));
            }
        }

        // Walk the real native frame-pointer chain for callers inside this JIT entry segment,
        // stopping as soon as we pass `window_start` or `entry_fidx`.
        let caller_offset = usize::from(!fast_child_bailout);
        let max_steps = (fp_owner_fidx - entry_fidx).saturating_add(16);
        let mut cur_fp = seg.fp;
        let mut steps = 0usize;
        let mut k = 0usize;
        while cur_fp != 0 && steps < max_steps {
            let Some(caller_fidx) = fp_owner_fidx.checked_sub(caller_offset + k) else {
                break;
            };
            if caller_fidx < entry_fidx || caller_fidx < window_start {
                break;
            }
            if cur_fp % align != 0
                || cur_fp < low_sp
                || cur_fp.saturating_add(2 * word_size) > high_sp
            {
                break;
            }
            // SAFETY: `cur_fp` is a live frame pointer saved by JIT prologues and
            // lies strictly within `[low_sp, high_sp)` with pointer alignment.
            let (next_fp, ret_addr) = unsafe {
                let next_fp = (cur_fp as *const usize).read();
                let ret_addr = ((cur_fp + word_size) as *const usize).read();
                (next_fp, ret_addr)
            };
            if stubs_range.is_some_and(|(s, e)| ret_addr >= s && ret_addr <= e) {
                if next_fp <= cur_fp {
                    break;
                }
                cur_fp = next_fp;
                steps += 1;
                continue;
            }
            let mut matched = None;
            let mut skip_trampoline = false;
            if ret_addr >= min_addr && ret_addr <= max_addr {
                let idx = ranges.partition_point(|r| r.start <= ret_addr);
                let mut j = idx;
                while j > 0 {
                    let r = ranges[j - 1];
                    if r.max_end < ret_addr {
                        break;
                    }
                    if ret_addr <= r.end {
                        // SAFETY: `r.compiled` points to a live `CompiledNativeFn` in
                        // `vm.jit_table`, `vm.osr_*_cache`, or `vm.jit_retired_code`.
                        let c = unsafe { &*r.compiled };
                        if let Some((pc, chain)) = c.lookup_call_site(ret_addr) {
                            if pc == u32::MAX {
                                skip_trampoline = true;
                            } else {
                                matched = Some((c.proto_id(), pc, chain));
                            }
                            break;
                        }
                    }
                    j -= 1;
                }
            }
            if matched.is_none() && !skip_trampoline && !seg.active_compiled.is_null() {
                // SAFETY: `active_compiled` is retained in `Vm::jit_retired_code` while `jit_ctx_depth > 0`.
                let c = unsafe { &*seg.active_compiled };
                if let Some((pc, chain)) = c.lookup_call_site(ret_addr) {
                    if pc == u32::MAX {
                        skip_trampoline = true;
                    } else {
                        matched = Some((c.proto_id(), pc, chain));
                    }
                }
            }
            if skip_trampoline {
                if next_fp <= cur_fp {
                    break;
                }
                cur_fp = next_fp;
                steps += 1;
                continue;
            }
            let Some((site_pid, outer_pc, chain)) = matched else {
                break;
            };
            if vm.frames[caller_fidx].proto_id == site_pid {
                positions.set(caller_fidx, JitFramePos::CallSite { outer_pc, chain });
                k += 1;
            } else {
                break;
            }
            if next_fp <= cur_fp {
                break;
            }
            cur_fp = next_fp;
            steps += 1;
        }
    }
    positions
}

fn capture_stack_frames(vm: &Vm, skip_until_callee: Option<JsValue>) -> Option<CapturedFrames> {
    let limit = read_stack_trace_limit(vm)?;
    if limit == 0 {
        return Some(CapturedFrames::empty());
    }
    #[cfg(feature = "jit")]
    let jit_positions = if let Some(skip_callee) = skip_until_callee {
        match vm
            .frames
            .iter()
            .enumerate()
            .rev()
            .find(|(_, f)| f.callee == skip_callee)
        {
            Some((skip_fidx, _)) => {
                let min_fidx = skip_fidx.saturating_sub(limit);
                collect_jit_frame_positions(vm, min_fidx, skip_fidx)
            }
            None => JitFramePositions::empty(),
        }
    } else {
        let top_needed = vm.frames.len();
        let min_fidx = top_needed.saturating_sub(limit);
        collect_jit_frame_positions(vm, min_fidx, top_needed)
    };

    let est_frames = vm
        .frames
        .len()
        .saturating_add(vm.native_frames.len())
        .min(limit);
    let mut frames = if est_frames > INLINE_FRAMES {
        CapturedFrames::Heap(Vec::with_capacity(est_frames))
    } else {
        CapturedFrames::empty()
    };
    let mut skipping = skip_until_callee.is_some();
    let mut nf_idx = vm.native_frames.len();
    for (fidx, frame) in vm.frames.iter().enumerate().rev() {
        if nf_idx > 0 {
            push_native_frames_above(vm, &mut nf_idx, fidx, skipping, limit, &mut frames);
        }
        if skipping {
            if Some(frame.callee) == skip_until_callee {
                skipping = false;
            }
            continue;
        }
        if frames.len() >= limit {
            break;
        }
        #[cfg(feature = "jit")]
        if let Some(pos) = jit_positions.get(fidx) {
            match pos {
                JitFramePos::InlineDeopt { frames: site } => {
                    for df in site[1..].iter().rev() {
                        if frames.len() >= limit {
                            return Some(frames);
                        }
                        frames.push(StackFrameRecord {
                            proto_id: df.proto_id,
                            pc: df.resume_pc,
                            frame_idx: u32::MAX,
                            flags: 0,
                            eval_caller: None,
                            this_val: JsValue::undefined(),
                            native_callee: JsValue::undefined(),
                            async_promise: JsValue::undefined(),
                        });
                    }
                    if frames.len() < limit {
                        let eval_caller = if vm.fn_eval_origins.is_empty() {
                            None
                        } else {
                            frame
                                .callee
                                .as_handle()
                                .and_then(|h| vm.fn_eval_origins.get(&h).copied())
                        };
                        let async_promise = vm
                            .frames
                            .extras(fidx)
                            .and_then(|e| e.async_promise)
                            .map_or(JsValue::undefined(), JsValue::from_handle);
                        frames.push(StackFrameRecord {
                            proto_id: frame.proto_id,
                            pc: site[0].resume_pc,
                            frame_idx: fidx as u32,
                            flags: frame.flags,
                            eval_caller,
                            this_val: sanitize_receiver(vm, frame.this_val),
                            native_callee: JsValue::undefined(),
                            async_promise,
                        });
                    }
                    continue;
                }
                JitFramePos::CallSite { outer_pc, chain } => {
                    for &(ip_pid, ip_pc) in chain.iter() {
                        if frames.len() >= limit {
                            return Some(frames);
                        }
                        frames.push(StackFrameRecord {
                            proto_id: ip_pid,
                            pc: ip_pc,
                            frame_idx: u32::MAX,
                            flags: 0,
                            eval_caller: None,
                            this_val: JsValue::undefined(),
                            native_callee: JsValue::undefined(),
                            async_promise: JsValue::undefined(),
                        });
                    }
                    if frames.len() < limit {
                        let eval_caller = if vm.fn_eval_origins.is_empty() {
                            None
                        } else {
                            frame
                                .callee
                                .as_handle()
                                .and_then(|h| vm.fn_eval_origins.get(&h).copied())
                        };
                        let need_callee_name =
                            vm.protos.get(frame.proto_id as usize).is_some_and(|p| {
                                p.name
                                    .as_deref()
                                    .is_none_or(|s| s.is_empty() || s == "<anonymous>")
                                    && p.display_name.as_deref().is_none_or(str::is_empty)
                            });
                        let js_callee = if need_callee_name {
                            frame.callee
                        } else {
                            JsValue::undefined()
                        };
                        let async_promise = vm
                            .frames
                            .extras(fidx)
                            .and_then(|e| e.async_promise)
                            .map_or(JsValue::undefined(), JsValue::from_handle);
                        frames.push(StackFrameRecord {
                            proto_id: frame.proto_id,
                            pc: outer_pc,
                            frame_idx: fidx as u32,
                            flags: frame.flags,
                            eval_caller,
                            this_val: sanitize_receiver(vm, frame.this_val),
                            native_callee: js_callee,
                            async_promise,
                        });
                    }
                    continue;
                }
                JitFramePos::ResumePc(rpc) => {
                    let eval_caller = if vm.fn_eval_origins.is_empty() {
                        None
                    } else {
                        frame
                            .callee
                            .as_handle()
                            .and_then(|h| vm.fn_eval_origins.get(&h).copied())
                    };
                    let need_callee_name =
                        vm.protos.get(frame.proto_id as usize).is_some_and(|p| {
                            p.name
                                .as_deref()
                                .is_none_or(|s| s.is_empty() || s == "<anonymous>")
                                && p.display_name.as_deref().is_none_or(str::is_empty)
                        });
                    let js_callee = if need_callee_name {
                        frame.callee
                    } else {
                        JsValue::undefined()
                    };
                    let async_promise = vm
                        .frames
                        .extras(fidx)
                        .and_then(|e| e.async_promise)
                        .map_or(JsValue::undefined(), JsValue::from_handle);
                    frames.push(StackFrameRecord {
                        proto_id: frame.proto_id,
                        pc: rpc,
                        frame_idx: fidx as u32,
                        flags: frame.flags,
                        eval_caller,
                        this_val: sanitize_receiver(vm, frame.this_val),
                        native_callee: js_callee,
                        async_promise,
                    });
                    continue;
                }
            }
        }
        let eval_caller = if vm.fn_eval_origins.is_empty() {
            None
        } else {
            frame
                .callee
                .as_handle()
                .and_then(|h| vm.fn_eval_origins.get(&h).copied())
        };
        let need_callee_name = vm.protos.get(frame.proto_id as usize).is_some_and(|p| {
            p.name
                .as_deref()
                .is_none_or(|s| s.is_empty() || s == "<anonymous>")
                && p.display_name.as_deref().is_none_or(str::is_empty)
        });
        let js_callee = if need_callee_name {
            frame.callee
        } else {
            JsValue::undefined()
        };
        let async_promise = vm
            .frames
            .extras(fidx)
            .and_then(|e| e.async_promise)
            .map_or(JsValue::undefined(), JsValue::from_handle);
        frames.push(StackFrameRecord {
            proto_id: frame.proto_id,
            pc: u32::try_from(frame.ip.saturating_sub(1)).unwrap_or(0),
            frame_idx: fidx as u32,
            flags: frame.flags,
            eval_caller,
            this_val: sanitize_receiver(vm, frame.this_val),
            native_callee: js_callee,
            async_promise,
        });
    }
    Some(frames)
}

fn resolve_type_name(vm: &Vm, this_val: JsValue) -> Option<String> {
    let h = is_object_value(this_val)?;
    if h.kind() == HeapKind::Function {
        let f = vm.heap.func(h)?;
        let p = vm.protos.get(f.proto_id() as usize)?;
        return p.name.clone().filter(|s| !s.is_empty());
    }
    let o = vm.heap.obj(h)?;
    let proto = o.proto()?;
    let ctor = vm.heap.get_own_property(proto, "constructor", &vm.shapes)?;
    let ctor_h = ctor.as_handle()?;
    let name_val = match ctor_h.kind() {
        HeapKind::Function => {
            let f = vm.heap.func(ctor_h)?;
            let p = vm.protos.get(f.proto_id() as usize)?;
            return p.name.clone().filter(|s| !s.is_empty());
        }
        HeapKind::NativeFn => {
            let nid = vm.heap.native_fn(ctor_h)?.0;
            let bag = vm.native_props.get(&nid).copied()?;
            vm.heap.get_own_property(bag, "name", &vm.shapes)?
        }
        _ => return None,
    };
    vm.heap
        .as_str(name_val)
        .filter(|s| !s.is_empty())
        .map(|s| s.into_owned())
}

enum FastPropStr {
    Found(JsValue),
    Undefined,
    Slow,
}

fn fast_str_data_prop(vm: &Vm, start: Handle, key: &str) -> FastPropStr {
    if !matches!(start.kind(), HeapKind::Object) {
        return FastPropStr::Slow;
    }
    let mut cur = start;
    for _ in 0..32 {
        if let Some((_, desc)) = vm.heap.get_property_descriptor(cur, key, &vm.shapes) {
            return match desc.kind {
                PropertyKind::Data => {
                    if let Some(v) = vm.heap.get_own_property(cur, key, &vm.shapes) {
                        if v.is_undefined() {
                            FastPropStr::Undefined
                        } else if v.as_handle().is_some_and(|h| h.kind() == HeapKind::String) {
                            FastPropStr::Found(v)
                        } else {
                            FastPropStr::Slow
                        }
                    } else {
                        FastPropStr::Slow
                    }
                }
                PropertyKind::Accessor { .. } => FastPropStr::Slow,
            };
        }
        let Some(o) = vm.heap.obj(cur) else {
            return FastPropStr::Undefined;
        };
        let Some(next) = o.proto() else {
            return FastPropStr::Undefined;
        };
        if !matches!(next.kind(), HeapKind::Object) {
            return FastPropStr::Slow;
        }
        cur = next;
    }
    FastPropStr::Slow
}

fn format_header_for_object(vm: &mut Vm, h: Handle) -> EcmaResult<String> {
    let fast_name = fast_str_data_prop(vm, h, "name");
    let fast_msg = fast_str_data_prop(vm, h, "message");
    if !matches!(fast_name, FastPropStr::Slow) && !matches!(fast_msg, FastPropStr::Slow) {
        let name = match fast_name {
            FastPropStr::Found(v) => vm.heap.as_str(v).unwrap_or_default().into_owned(),
            FastPropStr::Undefined => "Error".to_string(),
            FastPropStr::Slow => String::new(),
        };
        let msg = match fast_msg {
            FastPropStr::Found(v) => vm.heap.as_str(v).unwrap_or_default().into_owned(),
            FastPropStr::Undefined | FastPropStr::Slow => String::new(),
        };
        return if name.is_empty() {
            Ok(msg)
        } else if msg.is_empty() {
            Ok(name)
        } else {
            Ok(format!("{name}: {msg}"))
        };
    }
    let this = JsValue::from_handle(h);
    let root_mark = vm.save_roots();
    vm.push_root(this);
    let res = (|| -> EcmaResult<String> {
        let name_val = vm.get_property(this, "name")?;
        let name_js = if name_val.is_undefined() {
            vm.heap.alloc_string("Error")?
        } else {
            vm.to_js_string_value(name_val)?
        };
        vm.push_root(name_js);
        let msg_val = vm.get_property(this, "message")?;
        let msg_js = if msg_val.is_undefined() {
            None
        } else {
            Some(vm.to_js_string_value(msg_val)?)
        };
        let name = vm.format_value(name_js);
        let msg = msg_js.map(|v| vm.format_value(v)).unwrap_or_default();
        if name.is_empty() {
            Ok(msg)
        } else if msg.is_empty() {
            Ok(name)
        } else {
            Ok(format!("{name}: {msg}"))
        }
    })();
    vm.restore_roots(root_mark);
    res
}

const MAX_EVAL_ORIGIN_DEPTH: usize = 16;

fn resolve_eval_origin_from_caller(
    vm: &Vm,
    caller: crate::bytecode::EvalCallerInfo,
    depth: usize,
) -> Option<String> {
    if depth >= MAX_EVAL_ORIGIN_DEPTH {
        return None;
    }
    let proto = vm.protos.get(caller.proto_id as usize)?;
    let caller_name = match proto.name.as_deref() {
        None | Some("") | Some("<script>") => "<anonymous>",
        Some(n) => n,
    };
    let origin = proto.script_origin.as_deref();
    let url = origin
        .map(|o| o.url.as_ref())
        .filter(|u| !u.is_empty())
        .unwrap_or("<anonymous>");
    let loc = match proto.resolve_line_col(caller.pc) {
        Some((line, col)) => format!("{url}:{line}:{col}"),
        None => url.to_string(),
    };
    let parent = origin.and_then(|o| resolve_eval_origin(vm, o, depth + 1));
    if let Some(p) = parent {
        Some(format!("eval at {caller_name} ({loc}), {p}"))
    } else {
        Some(format!("eval at {caller_name} ({loc})"))
    }
}

fn resolve_eval_origin(
    vm: &Vm,
    origin: &crate::bytecode::ScriptOrigin,
    depth: usize,
) -> Option<String> {
    if let Some(caller) = origin.eval_caller {
        return resolve_eval_origin_from_caller(vm, caller, depth);
    }
    origin.eval_origin().map(str::to_string)
}

#[inline]
fn resolve_rec_line_col(
    proto: &crate::bytecode::FunctionProto,
    rec: &StackFrameRecord,
) -> Option<(u32, u32)> {
    if (rec.flags & STACK_FRAME_PC_IS_OFFSET) != 0 {
        proto.resolve_offset_line_col(rec.pc)
    } else {
        proto.resolve_line_col(rec.pc)
    }
}

fn expand_field_init_record(
    vm: &Vm,
    rec: &StackFrameRecord,
) -> Option<(StackFrameRecord, StackFrameRecord)> {
    if (rec.flags & (STACK_FRAME_NATIVE | STACK_FRAME_FIELD_INIT | STACK_FRAME_PC_IS_OFFSET)) != 0 {
        return None;
    }
    let proto = vm.protos.get(rec.proto_id as usize)?;
    let ctor_pc = proto.field_init_ctor_pc(rec.pc)?;
    let init_rec = StackFrameRecord {
        flags: (rec.flags & !FRAME_CONSTRUCT) | STACK_FRAME_FIELD_INIT,
        ..*rec
    };
    let ctor_rec = if ctor_pc == u32::MAX {
        StackFrameRecord {
            pc: proto.source_start,
            flags: rec.flags | FRAME_CONSTRUCT | STACK_FRAME_PC_IS_OFFSET,
            ..*rec
        }
    } else {
        StackFrameRecord {
            pc: ctor_pc,
            flags: rec.flags | FRAME_CONSTRUCT,
            ..*rec
        }
    };
    Some((init_rec, ctor_rec))
}

fn format_call_site_string(vm: &Vm, rec: &StackFrameRecord) -> String {
    if (rec.flags & STACK_FRAME_NATIVE) != 0 {
        let is_ctor = (rec.flags & FRAME_CONSTRUCT) != 0;
        let display = resolve_native_frame_display(vm, rec.native_callee, rec.this_val, is_ctor)
            .unwrap_or_else(|| "<native>".to_string());
        return format!("{display} (<anonymous>)");
    }
    let proto = vm.protos.get(rec.proto_id as usize);
    let (line, col) = proto
        .and_then(|p| resolve_rec_line_col(p, rec))
        .unwrap_or((1, 1));
    let origin = proto.and_then(|p| p.script_origin.as_deref());
    let eval_origin = if let Some(caller) = rec.eval_caller {
        resolve_eval_origin_from_caller(vm, caller, 0)
    } else {
        origin.and_then(|o| resolve_eval_origin(vm, o, 0))
    };
    let loc = if let Some(eo) = eval_origin.as_deref() {
        format!("{eo}, <anonymous>:{line}:{col}")
    } else if let Some(url) = origin.map(|o| o.url.as_ref()).filter(|u| !u.is_empty()) {
        format!("{url}:{line}:{col}")
    } else {
        format!("<anonymous>:{line}:{col}")
    };
    if (rec.flags & STACK_FRAME_FIELD_INIT) != 0 {
        return format!("<instance_members_initializer> ({loc})");
    }
    let static_name = proto
        .and_then(|p| p.name.as_deref())
        .filter(|s| !s.is_empty());
    let display_name = proto
        .and_then(|p| p.display_name.as_deref())
        .filter(|s| !s.is_empty());
    let runtime_name: Option<String> =
        if static_name.is_none_or(|s| s == "<anonymous>") && display_name.is_none() {
            rec.native_callee.as_handle().and_then(|h| {
                let bag = if h.kind() == HeapKind::Function {
                    vm.heap.func(h)?.props()?
                } else {
                    h
                };
                let v = vm.heap.get_own_property(bag, "name", &vm.shapes)?;
                vm.heap
                    .as_str(v)
                    .map(|s| s.into_owned())
                    .filter(|s| !s.is_empty())
            })
        } else {
            None
        };
    let raw_name = static_name
        .filter(|s| *s != "<anonymous>")
        .or(display_name)
        .or(runtime_name.as_deref())
        .or(static_name);
    let is_top = matches!(raw_name, Some("<script>") | Some("<module>"));
    let is_eval_anon = eval_origin.is_some()
        && matches!(
            raw_name,
            Some("anonymous") | Some("<anonymous>") | Some("<script>") | Some("<module>") | None
        );
    let is_ctor = (rec.flags & FRAME_CONSTRUCT) != 0 || proto.is_some_and(|p| p.is_class_ctor);
    let is_async = (rec.flags & FRAME_AWAITED) != 0;
    let async_prefix = if is_async && !is_ctor { "async " } else { "" };

    if is_eval_anon {
        format!("{async_prefix}eval ({loc})")
    } else if is_top {
        format!("{async_prefix}{loc}")
    } else if is_ctor {
        let cname = raw_name.filter(|s| !s.is_empty()).unwrap_or("<anonymous>");
        format!("new {cname} ({loc})")
    } else if let Some(name) = raw_name.filter(|s| !s.is_empty() && *s != "<anonymous>") {
        if name.starts_with("get ")
            || name.starts_with("set ")
            || name.starts_with('#')
            || name.starts_with('[')
            || name.starts_with('<')
            || name.contains('.')
        {
            format!("{async_prefix}{name} ({loc})")
        } else if let Some(tn) = resolve_type_name(vm, rec.this_val) {
            format!("{async_prefix}{tn}.{name} ({loc})")
        } else if is_object_value(rec.this_val).is_some_and(|h| h.kind() == HeapKind::Object) {
            format!("{async_prefix}Object.{name} ({loc})")
        } else {
            format!("{async_prefix}{name} ({loc})")
        }
    } else {
        format!("{async_prefix}{loc}")
    }
}

fn format_stack_from_parts(vm: &Vm, header: String, frames: &[StackFrameRecord]) -> String {
    let mut out = header;
    let limit = read_stack_trace_limit(vm);
    let mut emitted = 0usize;
    for rec in frames {
        if limit.is_some_and(|l| emitted >= l) {
            break;
        }
        if let Some((init_rec, ctor_rec)) = expand_field_init_record(vm, rec) {
            out.push_str("\n    at ");
            out.push_str(&format_call_site_string(vm, &init_rec));
            emitted += 1;
            if limit.is_some_and(|l| emitted >= l) {
                break;
            }
            out.push_str("\n    at ");
            out.push_str(&format_call_site_string(vm, &ctor_rec));
            emitted += 1;
        } else {
            out.push_str("\n    at ");
            out.push_str(&format_call_site_string(vm, rec));
            emitted += 1;
        }
    }
    out
}

fn is_object_value(val: JsValue) -> Option<Handle> {
    val.as_handle().filter(|h| {
        !matches!(
            h.kind(),
            HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
        )
    })
}

/// Allocates a real branded `Error` (or subclass) object with `.name`, `.message`, `.stack`,
/// and optional `.cause`.
pub(crate) fn alloc_error_object(
    vm: &mut Vm,
    name: &str,
    message: &str,
    cause: Option<JsValue>,
) -> EcmaResult<JsValue> {
    alloc_error_object_opt_msg(vm, name, Some(message), cause, None)
}

/// Allocates an error object for a VM-thrown error, consuming `vm.pending_error_frames`
/// captured at the throw site when available.
pub(crate) fn alloc_error_object_from_vm_error(
    vm: &mut Vm,
    name: &str,
    message: &str,
) -> EcmaResult<JsValue> {
    let captured = vm.take_pending_error_frames();
    let msg_val = Some(vm.heap.alloc_string(message)?);
    alloc_error_object_opt_msg_val(vm, name, msg_val, None, captured)
}

fn alloc_error_object_opt_msg(
    vm: &mut Vm,
    name: &str,
    message: Option<&str>,
    cause: Option<JsValue>,
    captured: Option<Option<CapturedFrames>>,
) -> EcmaResult<JsValue> {
    let msg_val = match message {
        Some(msg) => Some(vm.heap.alloc_string(msg)?),
        None => None,
    };
    alloc_error_object_opt_msg_val(vm, name, msg_val, cause, captured)
}

fn alloc_error_object_opt_msg_val(
    vm: &mut Vm,
    name: &str,
    message_val: Option<JsValue>,
    cause: Option<JsValue>,
    captured: Option<Option<CapturedFrames>>,
) -> EcmaResult<JsValue> {
    let proto = vm
        .cur_realm
        .error_protos
        .get(name)
        .copied()
        .or(vm.cur_realm.error_proto)
        .or(vm.cur_realm.object_proto);
    let root_mark = vm.save_roots();
    if let Some(m) = message_val {
        vm.push_root(m);
    }
    if let Some(c) = cause {
        vm.push_root(c);
    }
    let res = (|| -> EcmaResult<JsValue> {
        let obj = vm.heap.alloc_object(proto)?;
        vm.push_root(JsValue::from_handle(obj));
        let frames_opt = match captured {
            Some(opt) => opt,
            None => capture_stack_frames(vm, None),
        };
        let has_stack = frames_opt.is_some();
        let stack = match frames_opt {
            Some(frames) => ErrorStack::Lazy { frames },
            None => ErrorStack::None,
        };
        let _ = vm.heap.set_host_data(obj, Box::new(ErrorBrand { stack }));

        if has_stack
            && let (Some(get_h), Some(set_h)) =
                (vm.cur_realm.error_stack_get, vm.cur_realm.error_stack_set)
        {
            vm.define_accessor(
                obj,
                "stack",
                Some(JsValue::from_handle(get_h)),
                Some(JsValue::from_handle(set_h)),
                PropertyAttributes::new(false, false, true),
            )?;
        }

        let has_proto_name = proto
            .and_then(|p| vm.heap.get_own_property(p, "name", &vm.shapes))
            .and_then(|v| vm.heap.as_str(v))
            .is_some_and(|s| s == name);
        let non_enum = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
        if !has_proto_name {
            let name_val = vm.heap.alloc_string(name)?;
            let _ = vm
                .heap
                .define_property(obj, "name", name_val, non_enum, &mut vm.shapes)?;
        }
        if let Some(msg_val) = message_val {
            let _ = vm
                .heap
                .define_property(obj, "message", msg_val, non_enum, &mut vm.shapes)?;
        }

        if let Some(c) = cause {
            let _ = vm
                .heap
                .define_property(obj, "cause", c, non_enum, &mut vm.shapes)?;
        }

        Ok(JsValue::from_handle(obj))
    })();
    vm.restore_roots(root_mark);
    res
}

fn extract_cause(vm: &mut Vm, options: Option<&JsValue>) -> EcmaResult<Option<JsValue>> {
    let Some(opt) = options.copied() else {
        return Ok(None);
    };
    let Some(h) = is_object_value(opt) else {
        return Ok(None);
    };
    let has_cause = if h.kind() == HeapKind::Proxy {
        let key = vm.heap.alloc_string("cause")?;
        vm.push_root(key);
        crate::builtins::proxy_has(vm, h, key)?
    } else {
        vm.has_property_str(opt, "cause")
    };
    if !has_cause {
        return Ok(None);
    }
    Ok(Some(vm.get_property(opt, "cause")?))
}

fn error_to_string(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if is_object_value(this).is_none() {
        return Err(EcmaError::TypeError(
            "Error.prototype.toString called on non-object".into(),
        ));
    }
    let root_mark = vm.save_roots();
    let name_val = vm.get_property(this, "name")?;
    let name_js = if name_val.is_undefined() {
        vm.heap.alloc_string("Error")?
    } else {
        vm.to_js_string_value(name_val)?
    };
    vm.push_root(name_js);
    let msg_res = (|| -> EcmaResult<JsValue> {
        let msg_val = vm.get_property(this, "message")?;
        if msg_val.is_undefined() {
            vm.heap.alloc_string(String::new())
        } else {
            vm.to_js_string_value(msg_val)
        }
    })();
    vm.restore_roots(root_mark);
    let msg_js = msg_res?;
    let name_h = name_js.as_handle();
    let msg_h = msg_js.as_handle();
    let name_empty = name_h.is_none_or(|h| vm.heap.string_utf16_len(h) == Some(0));
    let msg_empty = msg_h.is_none_or(|h| vm.heap.string_utf16_len(h) == Some(0));
    if name_empty {
        return Ok(msg_js);
    }
    if msg_empty {
        return Ok(name_js);
    }
    let has_lone = name_h.is_some_and(|h| vm.heap.string_has_lone_surrogate(h))
        || msg_h.is_some_and(|h| vm.heap.string_has_lone_surrogate(h));
    if has_lone {
        let mut out = Vec::new();
        if let Some(h) = name_h {
            vm.heap.append_utf16_to(h, &mut out);
        }
        out.extend_from_slice(&[b':' as u16, b' ' as u16]);
        if let Some(h) = msg_h {
            vm.heap.append_utf16_to(h, &mut out);
        }
        return vm
            .heap
            .alloc_utf16_string_vec(out)
            .map(JsValue::from_handle);
    }
    let name = vm.format_value(name_js);
    let msg = vm.format_value(msg_js);
    vm.heap.alloc_string(format!("{name}: {msg}"))
}

fn error_is_error(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    Ok(JsValue::from_bool(is_error_object(vm, val)))
}

fn call_site_data(vm: &Vm, this: JsValue) -> Option<&CallSiteData> {
    let h = this.as_handle()?;
    vm.heap.host_data::<CallSiteData>(h)
}

fn cs_get_this(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    Ok(call_site_data(vm, this)
        .map(|d| d.rec.this_val)
        .unwrap_or_else(JsValue::undefined))
}

fn cs_get_type_name(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(d) = call_site_data(vm, this) else {
        return Ok(JsValue::null());
    };
    match resolve_type_name(vm, d.rec.this_val) {
        Some(tn) => vm.heap.alloc_string(tn),
        None => Ok(JsValue::null()),
    }
}

fn cs_get_function(_vm: &mut Vm, _this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    Ok(JsValue::undefined())
}

fn cs_get_function_name(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(d) = call_site_data(vm, this) else {
        return Ok(JsValue::null());
    };
    if (d.rec.flags & STACK_FRAME_NATIVE) != 0 {
        let Some(h) = d.rec.native_callee.as_handle() else {
            return Ok(JsValue::null());
        };
        return match native_raw_name(vm, h) {
            Some(n) => vm.heap.alloc_string(n),
            None => Ok(JsValue::null()),
        };
    }
    if (d.rec.flags & STACK_FRAME_FIELD_INIT) != 0 {
        return vm.heap.alloc_string("<instance_members_initializer>");
    }
    let name = vm
        .protos
        .get(d.rec.proto_id as usize)
        .and_then(|p| p.name.as_deref())
        .filter(|s| !s.is_empty() && !matches!(*s, "<script>" | "<module>" | "<anonymous>"))
        .map(str::to_string);
    match name {
        Some(n) => vm.heap.alloc_string(n),
        None => Ok(JsValue::null()),
    }
}

fn cs_get_method_name(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(d) = call_site_data(vm, this) else {
        return Ok(JsValue::null());
    };
    if d.rec.this_val.is_undefined() || d.rec.this_val.is_null() {
        return Ok(JsValue::null());
    }
    cs_get_function_name(vm, this, &[])
}

fn cs_get_file_name(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(d) = call_site_data(vm, this) else {
        return Ok(JsValue::null());
    };
    if (d.rec.flags & STACK_FRAME_NATIVE) != 0 {
        return Ok(JsValue::null());
    }
    let url = vm
        .protos
        .get(d.rec.proto_id as usize)
        .and_then(|p| p.script_origin.as_deref())
        .map(|o| o.url.as_ref())
        .filter(|u| !u.is_empty())
        .map(str::to_string);
    match url {
        Some(u) => vm.heap.alloc_string(u),
        None => Ok(JsValue::null()),
    }
}

fn cs_get_line_number(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(d) = call_site_data(vm, this) else {
        return Ok(JsValue::null());
    };
    if (d.rec.flags & STACK_FRAME_NATIVE) != 0 {
        return Ok(JsValue::null());
    }
    let line = vm
        .protos
        .get(d.rec.proto_id as usize)
        .and_then(|p| resolve_rec_line_col(p, &d.rec))
        .map(|(l, _)| l);
    match line {
        Some(l) => Ok(JsValue::from_int(l as i32)),
        None => Ok(JsValue::null()),
    }
}

fn cs_get_column_number(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(d) = call_site_data(vm, this) else {
        return Ok(JsValue::null());
    };
    if (d.rec.flags & STACK_FRAME_NATIVE) != 0 {
        return Ok(JsValue::null());
    }
    let col = vm
        .protos
        .get(d.rec.proto_id as usize)
        .and_then(|p| resolve_rec_line_col(p, &d.rec))
        .map(|(_, c)| c);
    match col {
        Some(c) => Ok(JsValue::from_int(c as i32)),
        None => Ok(JsValue::null()),
    }
}

fn cs_get_eval_origin(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(d) = call_site_data(vm, this) else {
        return Ok(JsValue::undefined());
    };
    let eval_origin = if let Some(caller) = d.rec.eval_caller {
        resolve_eval_origin_from_caller(vm, caller, 0)
    } else {
        vm.protos
            .get(d.rec.proto_id as usize)
            .and_then(|p| p.script_origin.as_deref())
            .and_then(|o| resolve_eval_origin(vm, o, 0))
    };
    match eval_origin {
        Some(s) => vm.heap.alloc_string(s),
        None => Ok(JsValue::undefined()),
    }
}

fn cs_is_toplevel(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(d) = call_site_data(vm, this) else {
        return Ok(JsValue::from_bool(false));
    };
    Ok(JsValue::from_bool(d.rec.this_val.is_undefined()))
}

fn cs_is_eval(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(d) = call_site_data(vm, this) else {
        return Ok(JsValue::from_bool(false));
    };
    let is_ev = d.rec.eval_caller.is_some()
        || vm
            .protos
            .get(d.rec.proto_id as usize)
            .and_then(|p| p.script_origin.as_deref())
            .is_some_and(|o| o.eval_caller.is_some() || o.eval_origin().is_some());
    Ok(JsValue::from_bool(is_ev))
}

fn cs_is_native(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(d) = call_site_data(vm, this) else {
        return Ok(JsValue::from_bool(false));
    };
    Ok(JsValue::from_bool((d.rec.flags & STACK_FRAME_NATIVE) != 0))
}

fn cs_is_constructor(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(d) = call_site_data(vm, this) else {
        return Ok(JsValue::from_bool(false));
    };
    Ok(JsValue::from_bool((d.rec.flags & FRAME_CONSTRUCT) != 0))
}

fn cs_is_async(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(d) = call_site_data(vm, this) else {
        return Ok(JsValue::from_bool(false));
    };
    Ok(JsValue::from_bool((d.rec.flags & FRAME_AWAITED) != 0))
}

fn cs_to_string(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(d) = call_site_data(vm, this) else {
        return vm.heap.alloc_string(String::new());
    };
    let rec = d.rec;
    let s = format_call_site_string(vm, &rec);
    vm.heap.alloc_string(s)
}

fn ensure_call_site_proto(vm: &mut Vm) -> EcmaResult<Handle> {
    if let Some(p) = vm.cur_realm.call_site_proto {
        return Ok(p);
    }
    let proto = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    let root_mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(proto));
    let desc = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    let methods: [(&str, crate::vm::BuiltinFn); 15] = [
        ("getThis", cs_get_this),
        ("getTypeName", cs_get_type_name),
        ("getFunction", cs_get_function),
        ("getFunctionName", cs_get_function_name),
        ("getMethodName", cs_get_method_name),
        ("getFileName", cs_get_file_name),
        ("getLineNumber", cs_get_line_number),
        ("getColumnNumber", cs_get_column_number),
        ("getEvalOrigin", cs_get_eval_origin),
        ("isToplevel", cs_is_toplevel),
        ("isEval", cs_is_eval),
        ("isNative", cs_is_native),
        ("isConstructor", cs_is_constructor),
        ("isAsync", cs_is_async),
        ("toString", cs_to_string),
    ];
    let res = (|| -> EcmaResult<()> {
        for (name, f) in methods {
            let fn_val = vm.alloc_builtin(f)?;
            let _ = vm
                .heap
                .define_property(proto, name, fn_val, desc, &mut vm.shapes)?;
        }
        Ok(())
    })();
    vm.restore_roots(root_mark);
    res?;
    vm.cur_realm.call_site_proto = Some(proto);
    Ok(proto)
}

fn find_prepare_stack_trace(vm: &Vm) -> Option<(JsValue, JsValue)> {
    if vm.in_prepare_stack_trace {
        return None;
    }
    let err_ctor = vm.cur_realm.globals.get("Error").copied()?;
    let nid = err_ctor
        .as_handle()
        .and_then(|h| vm.heap.native_fn(h))
        .map(|id| id.0)?;
    let bag = vm.native_props.get(&nid).copied()?;
    let prep = vm
        .heap
        .get_own_property(bag, "prepareStackTrace", &vm.shapes)?;
    if Vm::is_callable_value(prep) {
        Some((err_ctor, prep))
    } else {
        None
    }
}

fn try_prepare_stack_trace(
    vm: &mut Vm,
    this: JsValue,
    records: &[StackFrameRecord],
) -> EcmaResult<Option<JsValue>> {
    let Some((err_ctor, prep)) = find_prepare_stack_trace(vm) else {
        return Ok(None);
    };
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(err_ctor);
    vm.push_root(prep);
    let sites_res = (|| -> EcmaResult<JsValue> {
        let proto = ensure_call_site_proto(vm)?;
        vm.push_root(JsValue::from_handle(proto));
        let limit = read_stack_trace_limit(vm);
        let mut items = Vec::with_capacity(records.len());
        for rec in records {
            if limit.is_some_and(|l| items.len() >= l) {
                break;
            }
            if let Some((init_rec, ctor_rec)) = expand_field_init_record(vm, rec) {
                for r in [init_rec, ctor_rec] {
                    if limit.is_some_and(|l| items.len() >= l) {
                        break;
                    }
                    let cs = vm.heap.alloc_object(Some(proto))?;
                    let _ = vm.heap.set_host_data(cs, Box::new(CallSiteData { rec: r }));
                    let cs_val = JsValue::from_handle(cs);
                    vm.push_root(cs_val);
                    items.push(cs_val);
                }
            } else {
                let cs = vm.heap.alloc_object(Some(proto))?;
                let _ = vm
                    .heap
                    .set_host_data(cs, Box::new(CallSiteData { rec: *rec }));
                let cs_val = JsValue::from_handle(cs);
                vm.push_root(cs_val);
                items.push(cs_val);
            }
        }
        vm.heap.alloc_array(items).map(JsValue::from_handle)
    })();
    let sites_arr = match sites_res {
        Ok(arr) => arr,
        Err(e) => {
            vm.restore_roots(root_mark);
            return Err(e);
        }
    };
    vm.push_root(sites_arr);
    vm.in_prepare_stack_trace = true;
    let call_res = vm.call_value(prep, err_ctor, &[this, sites_arr]);
    vm.in_prepare_stack_trace = false;
    vm.restore_roots(root_mark);
    call_res.map(Some)
}

fn error_stack_get(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = is_object_value(this) else {
        return Err(EcmaError::TypeError(
            "Error.prototype.stack getter called on non-object".into(),
        ));
    };
    let snapshot: Option<Vec<StackFrameRecord>> = match vm.heap.host_data::<ErrorBrand>(h) {
        Some(brand) => match &brand.stack {
            ErrorStack::None => return Ok(JsValue::undefined()),
            ErrorStack::Formatted(s) => return vm.heap.alloc_string(s.clone()),
            ErrorStack::FormattedValue(v) => return Ok(*v),
            ErrorStack::Lazy { frames } => {
                if find_prepare_stack_trace(vm).is_some() {
                    Some(frames.as_slice().to_vec())
                } else {
                    None
                }
            }
        },
        None => return Ok(JsValue::undefined()),
    };
    if let Some(records) = snapshot
        && let Some(val) = try_prepare_stack_trace(vm, this, &records)?
    {
        if let Some(brand_mut) = vm.heap.host_data_mut::<ErrorBrand>(h) {
            brand_mut.stack = ErrorStack::FormattedValue(val);
        }
        return Ok(val);
    }
    let root_mark = vm.save_roots();
    vm.push_root(this);
    let header_res = format_header_for_object(vm, h);
    vm.restore_roots(root_mark);
    let header = header_res?;
    let formatted = match vm.heap.host_data::<ErrorBrand>(h) {
        Some(brand) => match &brand.stack {
            ErrorStack::None => return Ok(JsValue::undefined()),
            ErrorStack::Formatted(s) => s.clone(),
            ErrorStack::FormattedValue(v) => return Ok(*v),
            ErrorStack::Lazy { frames } => {
                let s = format_stack_from_parts(vm, header, frames.as_slice());
                if let Some(brand_mut) = vm.heap.host_data_mut::<ErrorBrand>(h) {
                    brand_mut.stack = ErrorStack::Formatted(s.clone());
                }
                s
            }
        },
        None => return Ok(JsValue::undefined()),
    };
    vm.heap.alloc_string(formatted)
}

fn captured_stack_get(
    vm: &mut Vm,
    callee: Handle,
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    let Some(h) = is_object_value(this) else {
        return Ok(JsValue::undefined());
    };
    let snapshot: Option<Vec<StackFrameRecord>> = match vm.heap.host_data::<CapturedStack>(callee) {
        Some(cs) => match &cs.stack {
            ErrorStack::None => return Ok(JsValue::undefined()),
            ErrorStack::Formatted(s) => return vm.heap.alloc_string(s.clone()),
            ErrorStack::FormattedValue(v) => return Ok(*v),
            ErrorStack::Lazy { frames } => {
                if find_prepare_stack_trace(vm).is_some() {
                    Some(frames.as_slice().to_vec())
                } else {
                    None
                }
            }
        },
        None => return Ok(JsValue::undefined()),
    };
    if let Some(records) = snapshot
        && let Some(val) = try_prepare_stack_trace(vm, this, &records)?
    {
        if let Some(cs_mut) = vm.heap.host_data_mut::<CapturedStack>(callee) {
            cs_mut.stack = ErrorStack::FormattedValue(val);
        }
        return Ok(val);
    }
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(JsValue::from_handle(callee));
    let header_res = format_header_for_object(vm, h);
    vm.restore_roots(root_mark);
    let header = header_res?;
    let formatted = match vm.heap.host_data::<CapturedStack>(callee) {
        Some(cs) => match &cs.stack {
            ErrorStack::None => return Ok(JsValue::undefined()),
            ErrorStack::Formatted(s) => s.clone(),
            ErrorStack::FormattedValue(v) => return Ok(*v),
            ErrorStack::Lazy { frames } => {
                let s = format_stack_from_parts(vm, header, frames.as_slice());
                if let Some(cs_mut) = vm.heap.host_data_mut::<CapturedStack>(callee) {
                    cs_mut.stack = ErrorStack::Formatted(s.clone());
                }
                s
            }
        },
        None => return Ok(JsValue::undefined()),
    };
    vm.heap.alloc_string(formatted)
}

fn captured_stack_set(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = is_object_value(this) else {
        return Ok(JsValue::undefined());
    };
    let v = args.first().copied().unwrap_or_else(JsValue::undefined);
    let bag = vm.resolve_prop_target(h)?;
    let _ = vm.heap.define_property(
        bag,
        "stack",
        v,
        PropertyDescriptor::data_default(),
        &mut vm.shapes,
    )?;
    Ok(JsValue::undefined())
}

fn error_capture_stack_trace(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let Some(target_h) = is_object_value(target) else {
        return Err(EcmaError::TypeError("invalid_argument".into()));
    };
    if target_h.kind() == HeapKind::Proxy {
        return Err(EcmaError::TypeError("invalid_argument".into()));
    }
    let ctor_opt = args.get(1).copied().filter(|v| {
        v.as_handle()
            .is_some_and(|h| matches!(h.kind(), HeapKind::Function | HeapKind::NativeFn))
    });
    let frames_opt = capture_stack_frames(vm, ctor_opt);
    if let Some(brand) = vm.heap.host_data_mut::<ErrorBrand>(target_h) {
        brand.stack = match frames_opt {
            Some(frames) => ErrorStack::Lazy { frames },
            None => ErrorStack::None,
        };
        return Ok(JsValue::undefined());
    }
    let bag = vm.resolve_prop_target(target_h)?;
    if let Some((_, existing)) = vm.heap.get_property_descriptor(bag, "stack", &vm.shapes) {
        if !existing.attrs.configurable {
            return Err(EcmaError::TypeError(
                "Cannot redefine property: stack".into(),
            ));
        }
    } else if !vm.heap.is_extensible(bag) {
        return Err(EcmaError::TypeError(
            "Cannot define property stack, object is not extensible".into(),
        ));
    }
    let Some(frames) = frames_opt else {
        return Ok(JsValue::undefined());
    };
    let root_mark = vm.save_roots();
    vm.push_root(target);
    let res = (|| -> EcmaResult<()> {
        let get_fn = vm.alloc_host_fn_with_data(
            captured_stack_get,
            Box::new(CapturedStack {
                stack: ErrorStack::Lazy { frames },
            }),
            "get stack",
            0,
        )?;
        vm.push_root(get_fn);
        let set_fn = vm.alloc_builtin(captured_stack_set)?;
        vm.push_root(set_fn);
        vm.define_accessor(
            target_h,
            "stack",
            Some(get_fn),
            Some(set_fn),
            PropertyAttributes::new(false, false, true),
        )
    })();
    vm.restore_roots(root_mark);
    res?;
    Ok(JsValue::undefined())
}

fn error_stack_set(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = is_object_value(this) else {
        return Ok(JsValue::undefined());
    };
    let v = args.first().copied().unwrap_or_else(JsValue::undefined);
    let bag = vm.resolve_prop_target(h)?;
    if let Some((_, existing)) = vm.heap.get_property_descriptor(bag, "stack", &vm.shapes) {
        if !existing.attrs.configurable {
            return Err(EcmaError::TypeError(
                "Cannot redefine property: stack".into(),
            ));
        }
    } else if !vm.heap.is_extensible(bag) {
        return Err(EcmaError::TypeError(
            "Cannot define property stack, object is not extensible".into(),
        ));
    }
    let _ = vm.heap.define_property(
        bag,
        "stack",
        v,
        PropertyDescriptor::data_default(),
        &mut vm.shapes,
    )?;
    Ok(JsValue::undefined())
}

fn make_standard_error(vm: &mut Vm, error_name: &str, args: &[JsValue]) -> EcmaResult<JsValue> {
    let message_val = match args.first().copied() {
        Some(v) if !v.is_undefined() => {
            let s = vm.to_js_string_value(v)?;
            vm.push_root(s);
            Some(s)
        }
        _ => None,
    };
    let cause = extract_cause(vm, args.get(1))?;
    alloc_error_object_opt_msg_val(vm, error_name, message_val, cause, None)
}

fn iterable_to_list(vm: &mut Vm, val: JsValue) -> EcmaResult<Vec<JsValue>> {
    if val
        .as_handle()
        .is_some_and(|h| matches!(h.kind(), HeapKind::Object | HeapKind::Proxy))
        && let Some(iter) = vm.lookup_symbol_iterator(val, false)?
    {
        if is_object_value(iter).is_none() {
            return Err(EcmaError::TypeError(
                "Iterator result is not an object".into(),
            ));
        }
        if iter
            .as_handle()
            .is_some_and(|h| matches!(h.kind(), HeapKind::Iterator | HeapKind::Generator))
        {
            return crate::builtins::iterator::collect_iterable(vm, iter);
        }
        let root_mark = vm.save_roots();
        vm.push_root(iter);
        let mut out = Vec::new();
        let res = (|| -> EcmaResult<()> {
            let next_method = vm.get_prop_ic(iter, "next", u32::MAX, 0)?;
            vm.push_root(next_method);
            loop {
                let step = vm.call_value(next_method, iter, &[])?;
                if is_object_value(step).is_none() {
                    return Err(EcmaError::TypeError(
                        "Iterator result is not an object".into(),
                    ));
                }
                let iter_mark = vm.save_roots();
                vm.push_root(step);
                let done_val = vm.get_prop_ic(step, "done", u32::MAX, 0)?;
                if vm.is_truthy(done_val) {
                    vm.restore_roots(iter_mark);
                    break;
                }
                let item = vm.get_prop_ic(step, "value", u32::MAX, 0)?;
                vm.restore_roots(iter_mark);
                vm.push_root(item);
                out.push(item);
            }
            Ok(())
        })();
        vm.restore_roots(root_mark);
        res?;
        return Ok(out);
    }
    crate::builtins::iterator::collect_iterable(vm, val)
}

fn make_aggregate_error(vm: &mut Vm, args: &[JsValue]) -> EcmaResult<JsValue> {
    let message_val = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => {
            let s = vm.to_js_string_value(v)?;
            vm.push_root(s);
            Some(s)
        }
        _ => None,
    };
    let cause = extract_cause(vm, args.get(2))?;
    if let Some(c) = cause {
        vm.push_root(c);
    }
    let errors_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let root_mark = vm.save_roots();
    let items = iterable_to_list(vm, errors_arg)?;
    for &item in &items {
        vm.push_root(item);
    }
    let errors_val = JsValue::from_handle(vm.heap.alloc_array(items)?);
    vm.restore_roots(root_mark);
    vm.push_root(errors_val);
    let err_val = alloc_error_object_opt_msg_val(vm, "AggregateError", message_val, cause, None)?;
    if let Some(h) = err_val.as_handle() {
        let non_enum = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
        let _ = vm
            .heap
            .define_property(h, "errors", errors_val, non_enum, &mut vm.shapes)?;
    }
    Ok(err_val)
}

fn make_suppressed_error(vm: &mut Vm, args: &[JsValue]) -> EcmaResult<JsValue> {
    let error_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let suppressed_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let message_val = match args.get(2).copied() {
        Some(v) if !v.is_undefined() => {
            let s = vm.to_js_string_value(v)?;
            vm.push_root(s);
            Some(s)
        }
        _ => None,
    };
    let cause = extract_cause(vm, args.get(3))?;
    alloc_error_object_opt_msg_val(vm, "SuppressedError", message_val, cause, None).and_then(
        |err_val| {
            if let Some(h) = err_val.as_handle() {
                let non_enum = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
                let _ = vm
                    .heap
                    .define_property(h, "error", error_arg, non_enum, &mut vm.shapes)?;
                let _ = vm.heap.define_property(
                    h,
                    "suppressed",
                    suppressed_arg,
                    non_enum,
                    &mut vm.shapes,
                )?;
            }
            Ok(err_val)
        },
    )
}

/// Installs `Error`, `EvalError`, `TypeError`, `RangeError`, `SyntaxError`, `ReferenceError`,
/// `URIError`, `AggregateError`, `SuppressedError`, and `Error.isError`.
pub(crate) fn install_errors(vm: &mut Vm, object_proto: Handle) -> EcmaResult<()> {
    let (err_ctor, error_proto) = vm.create_constructor(Box::new(|vm, _this, args| {
        make_standard_error(vm, "Error", args)
    }))?;
    if let Some(mut o) = vm.heap.obj_mut(error_proto) {
        o.set_proto(Some(object_proto));
    }
    vm.cur_realm.error_proto = Some(error_proto);
    vm.cur_realm
        .error_protos
        .insert("Error".into(), error_proto);

    let non_enum = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    let non_all = PropertyDescriptor::data(PropertyAttributes::new(false, false, false));
    let fn_meta_desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, true));
    let set_ctor_meta = |vm: &mut Vm, nid: u32, name: &str, length: i32| -> EcmaResult<()> {
        let bag = match vm.native_props.get(&nid).copied() {
            Some(h) => h,
            None => {
                let h = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
                vm.native_props.insert(nid, h);
                vm.mark_native_prop_dirty(nid);
                h
            }
        };
        let n = vm.heap.alloc_string(name)?;
        let _ = vm
            .heap
            .define_property(bag, "name", n, fn_meta_desc, &mut vm.shapes)?;
        let _ = vm.heap.define_property(
            bag,
            "length",
            JsValue::from_int(length),
            fn_meta_desc,
            &mut vm.shapes,
        )?;
        Ok(())
    };
    let set_ctor_proto = |vm: &mut Vm, nid: u32, proto: Handle| -> EcmaResult<()> {
        let bag = match vm.native_props.get(&nid).copied() {
            Some(h) => h,
            None => {
                let h = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
                vm.native_props.insert(nid, h);
                vm.mark_native_prop_dirty(nid);
                h
            }
        };
        let _ = vm.heap.define_property(
            bag,
            "prototype",
            JsValue::from_handle(proto),
            non_all,
            &mut vm.shapes,
        )?;
        Ok(())
    };

    let err_name = vm.heap.alloc_string("Error")?;
    let err_msg = vm.heap.alloc_string("")?;
    let to_str = vm.alloc_builtin(error_to_string)?;
    if let Some(to_str_nid) = to_str
        .as_handle()
        .and_then(|h| vm.heap.native_fn(h).map(|id| id.0))
    {
        set_ctor_meta(vm, to_str_nid, "toString", 0)?;
    }
    let _ = vm.heap.define_property(
        error_proto,
        "constructor",
        JsValue::from_handle(err_ctor),
        non_enum,
        &mut vm.shapes,
    )?;
    let _ = vm
        .heap
        .define_property(error_proto, "name", err_name, non_enum, &mut vm.shapes)?;
    let _ = vm
        .heap
        .define_property(error_proto, "message", err_msg, non_enum, &mut vm.shapes)?;
    let _ = vm
        .heap
        .define_property(error_proto, "toString", to_str, non_enum, &mut vm.shapes)?;
    let stack_get = vm.alloc_builtin(error_stack_get)?;
    if let Some(get_h) = stack_get.as_handle() {
        if let Some(nid) = vm.heap.native_fn(get_h).map(|id| id.0) {
            set_ctor_meta(vm, nid, "get stack", 0)?;
        }
        vm.cur_realm.error_stack_get = Some(get_h);
    }
    let stack_set = vm.alloc_builtin(error_stack_set)?;
    if let Some(set_h) = stack_set.as_handle() {
        if let Some(nid) = vm.heap.native_fn(set_h).map(|id| id.0) {
            set_ctor_meta(vm, nid, "set stack", 1)?;
        }
        vm.cur_realm.error_stack_set = Some(set_h);
    }

    let err_nid = vm.heap.native_fn(err_ctor).map(|id| id.0);
    if let Some(nid) = err_nid {
        let is_err_fn = vm.alloc_builtin(error_is_error)?;
        let is_err_nid = is_err_fn
            .as_handle()
            .and_then(|h| vm.heap.native_fn(h))
            .map(|id| id.0);
        if let Some(is_err_nid) = is_err_nid {
            set_ctor_meta(vm, is_err_nid, "isError", 1)?;
        }
        vm.set_native_prop(nid, "isError", is_err_fn)?;
        let cap_fn = vm.alloc_builtin(error_capture_stack_trace)?;
        if let Some(cap_nid) = cap_fn
            .as_handle()
            .and_then(|h| vm.heap.native_fn(h))
            .map(|id| id.0)
        {
            set_ctor_meta(vm, cap_nid, "captureStackTrace", 2)?;
        }
        vm.set_native_prop(nid, "captureStackTrace", cap_fn)?;
        if let Some(bag) = vm.native_props.get(&nid).copied() {
            let _ = vm.heap.define_property(
                bag,
                "stackTraceLimit",
                JsValue::from_int(10),
                PropertyDescriptor::data(PropertyAttributes::new(true, true, true)),
                &mut vm.shapes,
            )?;
        }
        set_ctor_proto(vm, nid, error_proto)?;
        set_ctor_meta(vm, nid, "Error", 1)?;
    }
    vm.cur_realm
        .globals
        .insert("Error".into(), JsValue::from_handle(err_ctor));

    let subclasses: [&'static str; 6] = [
        "EvalError",
        "TypeError",
        "RangeError",
        "SyntaxError",
        "ReferenceError",
        "URIError",
    ];
    for name in subclasses {
        let (sub_ctor, sub_proto) = vm.create_constructor(Box::new(move |vm, _this, args| {
            make_standard_error(vm, name, args)
        }))?;
        if let Some(mut o) = vm.heap.obj_mut(sub_proto) {
            o.set_proto(Some(error_proto));
        }
        vm.cur_realm.error_protos.insert(name.into(), sub_proto);
        let n_val = vm.heap.alloc_string(name)?;
        let m_val = vm.heap.alloc_string("")?;
        let _ = vm
            .heap
            .define_property(sub_proto, "name", n_val, non_enum, &mut vm.shapes)?;
        let _ = vm
            .heap
            .define_property(sub_proto, "message", m_val, non_enum, &mut vm.shapes)?;
        let sub_nid = vm.heap.native_fn(sub_ctor).map(|id| id.0);
        if let Some(nid) = sub_nid {
            vm.native_protos.insert(nid, err_ctor);
            vm.mark_native_proto_dirty(nid);
            set_ctor_proto(vm, nid, sub_proto)?;
            set_ctor_meta(vm, nid, name, 1)?;
        }
        let _ = vm.heap.define_property(
            sub_proto,
            "constructor",
            JsValue::from_handle(sub_ctor),
            non_enum,
            &mut vm.shapes,
        )?;
        vm.cur_realm
            .globals
            .insert(name.into(), JsValue::from_handle(sub_ctor));
    }

    for (name, is_aggregate, len) in [("AggregateError", true, 2), ("SuppressedError", false, 3)] {
        let (sub_ctor, sub_proto) = vm.create_constructor(Box::new(move |vm, _this, args| {
            if is_aggregate {
                make_aggregate_error(vm, args)
            } else {
                make_suppressed_error(vm, args)
            }
        }))?;
        if let Some(mut o) = vm.heap.obj_mut(sub_proto) {
            o.set_proto(Some(error_proto));
        }
        vm.cur_realm.error_protos.insert(name.into(), sub_proto);
        let n_val = vm.heap.alloc_string(name)?;
        let m_val = vm.heap.alloc_string("")?;
        let _ = vm
            .heap
            .define_property(sub_proto, "name", n_val, non_enum, &mut vm.shapes)?;
        let _ = vm
            .heap
            .define_property(sub_proto, "message", m_val, non_enum, &mut vm.shapes)?;
        let sub_nid = vm.heap.native_fn(sub_ctor).map(|id| id.0);
        if let Some(nid) = sub_nid {
            vm.native_protos.insert(nid, err_ctor);
            vm.mark_native_proto_dirty(nid);
            set_ctor_proto(vm, nid, sub_proto)?;
            set_ctor_meta(vm, nid, name, len)?;
        }
        let _ = vm.heap.define_property(
            sub_proto,
            "constructor",
            JsValue::from_handle(sub_ctor),
            non_enum,
            &mut vm.shapes,
        )?;
        vm.cur_realm
            .globals
            .insert(name.into(), JsValue::from_handle(sub_ctor));
    }

    Ok(())
}
