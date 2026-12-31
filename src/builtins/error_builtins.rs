//! Real ECMAScript `Error` constructors, `.stack`, `.cause`, and `Error.isError`.

use crate::error::{EcmaError, EcmaResult};
use crate::property::{HostData, PropertyAttributes, PropertyDescriptor, PropertyKind};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::{FRAME_ASYNC, FRAME_CONSTRUCT, Vm};

const INLINE_FRAMES: usize = 4;

/// Compact, allocation-free snapshot of one call frame captured at `Error` creation.
#[derive(Clone, Copy)]
pub(crate) struct StackFrameRecord {
    proto_id: u32,
    pc: u32,
    frame_idx: u32,
    flags: u16,
    /// Per-function lazy eval caller captured from `vm.fn_eval_origins` for `new Function`.
    eval_caller: Option<crate::bytecode::EvalCallerInfo>,
    /// Receiver value traced by GC via [`HostData::trace`], or `undefined`.
    this_val: JsValue,
}

impl StackFrameRecord {
    const EMPTY: Self = Self {
        proto_id: 0,
        pc: 0,
        frame_idx: u32::MAX,
        flags: 0,
        eval_caller: None,
        this_val: JsValue::undefined(),
    };
}

/// Inline-first buffer avoiding a second heap allocation for shallow stacks.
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
            if rec.this_val.as_handle().is_some() {
                visitor(rec.this_val);
            }
        }
    }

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
enum ErrorStack {
    None,
    Lazy { frames: CapturedFrames },
    Formatted(String),
}

impl ErrorStack {
    fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        if let Self::Lazy { frames } = self {
            frames.trace(visitor);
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

pub(crate) fn capture_stack_frames_now(vm: &Vm) -> Option<CapturedFrames> {
    capture_stack_frames(vm, None)
}

fn capture_stack_frames(vm: &Vm, skip_until_callee: Option<JsValue>) -> Option<CapturedFrames> {
    let limit = read_stack_trace_limit(vm)?;
    if limit == 0 {
        return Some(CapturedFrames::empty());
    }
    #[cfg(feature = "jit")]
    let mut inline_site: Option<&[crate::jit::DeoptFrame]> =
        vm.jit_ctx.as_deref().and_then(|ctx| {
            if vm.jit_ctx_depth == 0 {
                return None;
            }
            ctx.active_deopt_site()
                .filter(|s| s.frames.len() > 1)
                .map(|s| s.frames.as_slice())
        });

    let mut frames = CapturedFrames::empty();
    let mut skipping = skip_until_callee.is_some();
    for (fidx, frame) in vm.frames.iter().enumerate().rev() {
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
        if (frame.flags & crate::vm::FRAME_JIT) != 0
            && let Some(site) = inline_site
            && site.first().is_some_and(|f| f.proto_id == frame.proto_id)
        {
            inline_site = None;
            let last_idx = site.len() - 1;
            for (i, df) in site[1..].iter().enumerate().rev() {
                if frames.len() >= limit {
                    return Some(frames);
                }
                let flags = if i + 1 == last_idx {
                    frame.flags & !crate::vm::FRAME_JIT
                } else {
                    0
                };
                frames.push(StackFrameRecord {
                    proto_id: df.proto_id,
                    pc: df.resume_pc,
                    frame_idx: u32::MAX,
                    flags,
                    eval_caller: None,
                    this_val: JsValue::undefined(),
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
                frames.push(StackFrameRecord {
                    proto_id: frame.proto_id,
                    pc: site[0].resume_pc,
                    frame_idx: fidx as u32,
                    flags: frame.flags,
                    eval_caller,
                    this_val: sanitize_receiver(vm, frame.this_val),
                });
            }
            continue;
        }
        let eval_caller = if vm.fn_eval_origins.is_empty() {
            None
        } else {
            frame
                .callee
                .as_handle()
                .and_then(|h| vm.fn_eval_origins.get(&h).copied())
        };
        frames.push(StackFrameRecord {
            proto_id: frame.proto_id,
            pc: u32::try_from(frame.ip.saturating_sub(1)).unwrap_or(0),
            frame_idx: fidx as u32,
            flags: frame.flags,
            eval_caller,
            this_val: sanitize_receiver(vm, frame.this_val),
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

fn format_header_for_object(vm: &mut Vm, h: Handle) -> EcmaResult<String> {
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

fn format_stack_from_parts(vm: &Vm, header: String, frames: &[StackFrameRecord]) -> String {
    let mut out = header;
    for rec in frames {
        let proto = vm.protos.get(rec.proto_id as usize);
        let (line, col) = proto
            .and_then(|p| p.resolve_line_col(rec.pc))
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
        let raw_name = proto.and_then(|p| p.name.as_deref());
        let is_top = matches!(raw_name, Some("<script>") | Some("<module>"));
        let is_ctor = (rec.flags & FRAME_CONSTRUCT) != 0 || proto.is_some_and(|p| p.is_class_ctor);
        let is_async = (rec.flags & FRAME_ASYNC) != 0 || proto.is_some_and(|p| p.is_async);
        let async_prefix = if is_async && !is_ctor { "async " } else { "" };

        out.push_str("\n    at ");
        if eval_origin.is_some() && is_top {
            out.push_str(async_prefix);
            out.push_str("eval (");
            out.push_str(&loc);
            out.push(')');
        } else if is_top {
            out.push_str(&loc);
        } else if is_ctor {
            let cname = raw_name.filter(|s| !s.is_empty()).unwrap_or("<anonymous>");
            out.push_str("new ");
            out.push_str(cname);
            out.push_str(" (");
            out.push_str(&loc);
            out.push(')');
        } else if let Some(name) = raw_name.filter(|s| !s.is_empty() && *s != "<anonymous>") {
            out.push_str(async_prefix);
            if name.starts_with("get ") || name.starts_with("set ") {
                out.push_str(name);
            } else if let Some(tn) = resolve_type_name(vm, rec.this_val) {
                out.push_str(&tn);
                out.push('.');
                out.push_str(name);
            } else {
                out.push_str(name);
            }
            out.push_str(" (");
            out.push_str(&loc);
            out.push(')');
        } else {
            out.push_str(async_prefix);
            out.push_str(&loc);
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
        let stack = match frames_opt {
            Some(frames) => ErrorStack::Lazy { frames },
            None => ErrorStack::None,
        };
        let _ = vm.heap.set_host_data(obj, Box::new(ErrorBrand { stack }));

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

fn error_stack_get(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = is_object_value(this) else {
        return Err(EcmaError::TypeError(
            "Error.prototype.stack getter called on non-object".into(),
        ));
    };
    match vm.heap.host_data::<ErrorBrand>(h) {
        Some(brand) => match &brand.stack {
            ErrorStack::None => return Ok(JsValue::undefined()),
            ErrorStack::Formatted(s) => return vm.heap.alloc_string(s.clone()),
            ErrorStack::Lazy { .. } => {}
        },
        None => return Ok(JsValue::undefined()),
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
    match vm.heap.host_data::<CapturedStack>(callee) {
        Some(cs) => match &cs.stack {
            ErrorStack::None => return Ok(JsValue::undefined()),
            ErrorStack::Formatted(s) => return vm.heap.alloc_string(s.clone()),
            ErrorStack::Lazy { .. } => {}
        },
        None => return Ok(JsValue::undefined()),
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
        return Err(EcmaError::TypeError(
            "Error.prototype.stack setter called on non-object".into(),
        ));
    };
    let v = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !v.is_string() {
        return Err(EcmaError::TypeError(
            "Error.prototype.stack setter value must be a string".into(),
        ));
    }
    if vm.cur_realm.error_proto == Some(h) {
        return Err(EcmaError::TypeError(
            "Cannot assign to read only property 'stack' of Error.prototype".into(),
        ));
    }
    if h.kind() == HeapKind::Proxy {
        let key_val = vm.heap.alloc_string("stack")?;
        vm.push_root(key_val);
        let existing = crate::builtins::proxy_get_own_descriptor(vm, h, key_val)?;
        if existing.is_undefined() {
            let desc_obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
            vm.push_root(JsValue::from_handle(desc_obj));
            let def = PropertyDescriptor::data_default();
            let _ = vm
                .heap
                .define_property(desc_obj, "value", v, def, &mut vm.shapes)?;
            let _ = vm.heap.define_property(
                desc_obj,
                "writable",
                JsValue::from_bool(true),
                def,
                &mut vm.shapes,
            )?;
            let _ = vm.heap.define_property(
                desc_obj,
                "enumerable",
                JsValue::from_bool(true),
                def,
                &mut vm.shapes,
            )?;
            let _ = vm.heap.define_property(
                desc_obj,
                "configurable",
                JsValue::from_bool(true),
                def,
                &mut vm.shapes,
            )?;
            let ok = crate::builtins::proxy_define_property(
                vm,
                h,
                key_val,
                JsValue::from_handle(desc_obj),
            )?;
            if !ok {
                return Err(EcmaError::TypeError(
                    "Cannot define property 'stack' on object".into(),
                ));
            }
        } else {
            let ok = crate::builtins::proxy_set(vm, h, key_val, v, this)?;
            if !ok {
                return Err(EcmaError::TypeError(
                    "Cannot set property 'stack' on object".into(),
                ));
            }
        }
        return Ok(JsValue::undefined());
    }
    let bag = vm.resolve_prop_target(h)?;
    match vm.heap.get_property_descriptor(bag, "stack", &vm.shapes) {
        None => {
            if !vm.heap.is_extensible(bag) {
                return Err(EcmaError::TypeError(
                    "Cannot add property stack, object is not extensible".into(),
                ));
            }
            let _ = vm.heap.define_property(
                bag,
                "stack",
                v,
                PropertyDescriptor::data_default(),
                &mut vm.shapes,
            )?;
        }
        Some((_, desc)) => match desc.kind {
            PropertyKind::Accessor { setter, .. } => {
                if let Some(setter_fn) = setter {
                    let _ = vm.call_value(setter_fn, this, &[v])?;
                } else {
                    return Err(EcmaError::TypeError(
                        "Cannot set property stack which has only a getter".into(),
                    ));
                }
            }
            PropertyKind::Data => {
                if !desc.attrs.writable {
                    return Err(EcmaError::TypeError(
                        "Cannot assign to read only property 'stack'".into(),
                    ));
                }
                let _ = vm.heap.set_property(bag, "stack", v, &mut vm.shapes)?;
            }
        },
    }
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
    if let Some(nid) = stack_get
        .as_handle()
        .and_then(|h| vm.heap.native_fn(h).map(|id| id.0))
    {
        set_ctor_meta(vm, nid, "get stack", 0)?;
    }
    let stack_set = vm.alloc_builtin(error_stack_set)?;
    if let Some(nid) = stack_set
        .as_handle()
        .and_then(|h| vm.heap.native_fn(h).map(|id| id.0))
    {
        set_ctor_meta(vm, nid, "set stack", 1)?;
    }
    vm.define_accessor(
        error_proto,
        "stack",
        Some(stack_get),
        Some(stack_set),
        PropertyAttributes::new(false, false, true),
    )?;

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
    let _ = vm.heap.define_property(
        error_proto,
        "constructor",
        JsValue::from_handle(err_ctor),
        non_enum,
        &mut vm.shapes,
    )?;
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
