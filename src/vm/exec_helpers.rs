//! Cohesive opcode execution helpers for [`Vm`].

use crate::bytecode::UpvalueDesc;
use crate::error::{EcmaError, EcmaResult};
use crate::heap::{HeapObject, JsClosure, PromiseState};
use crate::value::{HeapKind, JsValue};
use crate::vm::state::{NativeCallable, Vm};

/// Returns `true` if a constructor return value should override the newly allocated instance.
#[inline]
fn is_constructor_object_override(val: JsValue) -> bool {
    val.as_handle().is_some_and(|rh| {
        matches!(
            rh.kind(),
            HeapKind::Object
                | HeapKind::Array
                | HeapKind::Function
                | HeapKind::NativeFn
                | HeapKind::Map
                | HeapKind::Set
                | HeapKind::RegExp
                | HeapKind::Promise
                | HeapKind::TypedArray
                | HeapKind::ArrayBuffer
        )
    })
}

/// Maximum prototype-chain hops before breaking to prevent cycles.
const MAX_PROTO_DEPTH: usize = 64;

impl Vm {
    /// Executes numeric binary operator `op` and stores result into `dst`.
    pub(super) fn exec_num_bin<F>(&mut self, frame_idx: usize, dst: u16, a: u16, b: u16, op: F)
    where
        F: FnOnce(f64, f64) -> f64,
    {
        let x = self.to_number(self.read_reg(frame_idx, a));
        let y = self.to_number(self.read_reg(frame_idx, b));
        self.write_reg(frame_idx, dst, Self::number_to_value(op(x, y)));
    }

    /// Executes `OpCode::Add` / `OpCode::AddInt`.
    pub(super) fn exec_add(
        &mut self,
        frame_idx: usize,
        dst: u16,
        a: u16,
        b: u16,
    ) -> EcmaResult<()> {
        let va = self.read_reg(frame_idx, a);
        let vb = self.read_reg(frame_idx, b);
        let res = if let (Some(ia), Some(ib)) = (va.as_int(), vb.as_int()) {
            if let Some(sum) = ia.checked_add(ib) {
                JsValue::from_int(sum)
            } else {
                JsValue::from_f64(f64::from(ia) + f64::from(ib))
            }
        } else if va.is_string() || vb.is_string() {
            let s = format!("{}{}", self.format_value(va), self.format_value(vb));
            self.heap.alloc_string(s)?
        } else {
            Self::number_to_value(self.to_number(va) + self.to_number(vb))
        };
        self.write_reg(frame_idx, dst, res);
        Ok(())
    }

    /// Executes `OpCode::BoxLocal`.
    pub(super) fn exec_box_local(&mut self, frame_idx: usize, reg: u16) -> EcmaResult<()> {
        let existing = self
            .frames
            .get(frame_idx)
            .and_then(|f| f.boxed.get(reg as usize).copied().flatten());
        if existing.is_none() {
            let val = self.read_reg(frame_idx, reg);
            let uv = self.heap.alloc_upvalue(val)?;
            if let Some(f) = self.frames.get_mut(frame_idx) {
                if f.boxed.len() <= reg as usize {
                    f.boxed.resize(reg as usize + 1, None);
                }
                if let Some(slot) = f.boxed.get_mut(reg as usize) {
                    *slot = Some(uv);
                }
                f.has_boxed = true;
            }
        }
        Ok(())
    }

    /// Executes `OpCode::AttachMethod` for both instance (`prototype`) and `static` methods.
    pub(super) fn exec_attach_method(
        &mut self,
        frame_idx: usize,
        proto_id: u32,
        ctor: u16,
        name_idx: u16,
        func: u16,
        is_static: bool,
    ) -> EcmaResult<()> {
        let ctor_v = self.read_reg(frame_idx, ctor);
        let fn_v = self.read_reg(frame_idx, func);
        let name = self.read_const_string(proto_id, name_idx);
        let Some(ch) = ctor_v.as_handle() else {
            return Ok(());
        };
        let target = if is_static {
            let existing = match self.heap.get(ch) {
                Some(HeapObject::Function(f)) => f.props,
                _ => return Ok(()),
            };
            match existing {
                Some(p) => Some(p),
                None => {
                    let p = self.heap.alloc_object(self.object_proto)?;
                    if let Some(HeapObject::Function(f)) = self.heap.get_mut(ch) {
                        f.props = Some(p);
                    }
                    Some(p)
                }
            }
        } else {
            match self.heap.get(ch) {
                Some(HeapObject::Function(f)) => f.prototype,
                _ => None,
            }
        };
        if let Some(t) = target {
            let _ = self.heap.set_property(t, &name, fn_v, &mut self.shapes)?;
        }
        Ok(())
    }

    /// Executes `OpCode::AttachAccessor`, merging getter/setter onto the same descriptor.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_attach_accessor(
        &mut self,
        frame_idx: usize,
        proto_id: u32,
        ctor: u16,
        name_idx: u16,
        func: u16,
        is_static: bool,
        is_setter: bool,
    ) -> EcmaResult<()> {
        let ctor_v = self.read_reg(frame_idx, ctor);
        let fn_v = self.read_reg(frame_idx, func);
        let name = self.read_const_string(proto_id, name_idx);
        let Some(ch) = ctor_v.as_handle() else {
            return Ok(());
        };
        let target = if is_static {
            let existing = match self.heap.get(ch) {
                Some(HeapObject::Function(f)) => f.props,
                _ => return Ok(()),
            };
            match existing {
                Some(p) => Some(p),
                None => {
                    let p = self.heap.alloc_object(self.object_proto)?;
                    if let Some(HeapObject::Function(f)) = self.heap.get_mut(ch) {
                        f.props = Some(p);
                    }
                    Some(p)
                }
            }
        } else {
            match self.heap.get(ch) {
                Some(HeapObject::Function(f)) => f.prototype,
                _ => None,
            }
        };
        let Some(t) = target else {
            return Ok(());
        };
        let (mut getter, mut setter) = match self
            .heap
            .get_property_descriptor(t, &name, &self.shapes)
            .map(|(_, d)| d.kind)
        {
            Some(crate::property::PropertyKind::Accessor { getter, setter }) => (getter, setter),
            _ => (None, None),
        };
        if is_setter {
            setter = Some(fn_v);
        } else {
            getter = Some(fn_v);
        }
        let attrs = crate::property::PropertyAttributes::new(true, false, true);
        let _ = self.heap.define_property(
            t,
            &name,
            JsValue::undefined(),
            crate::property::PropertyDescriptor::accessor(getter, setter, attrs),
            &mut self.shapes,
        )?;
        Ok(())
    }

    fn private_bag_handle(
        &mut self,
        obj: JsValue,
        create: bool,
    ) -> EcmaResult<Option<crate::value::Handle>> {
        let Some(h) = obj.as_handle() else {
            return Ok(None);
        };
        match h.kind() {
            HeapKind::Object => Ok(Some(h)),
            HeapKind::Function => {
                let props = match self.heap.get(h) {
                    Some(HeapObject::Function(f)) => f.props,
                    _ => None,
                };
                if let Some(p) = props {
                    return Ok(Some(p));
                }
                if create {
                    let p = self.heap.alloc_object(self.object_proto)?;
                    if let Some(HeapObject::Function(f)) = self.heap.get_mut(h) {
                        f.props = Some(p);
                    }
                    Ok(Some(p))
                } else {
                    Ok(None)
                }
            }
            _ => Ok(None),
        }
    }

    /// Initializes a private member slot (`#name`) on an object or class constructor.
    pub(super) fn exec_init_private(
        &mut self,
        obj: JsValue,
        name: &str,
        val: JsValue,
    ) -> EcmaResult<()> {
        let Some(bag) = self.private_bag_handle(obj, true)? else {
            return Err(EcmaError::TypeError(format!(
                "Cannot initialize private member '{name}' on non-object"
            )));
        };
        self.heap.init_private(bag, name, val)
    }

    /// Reads a private member (`#name`) with brand checking.
    pub(super) fn exec_get_private(&mut self, obj: JsValue, name: &str) -> EcmaResult<JsValue> {
        let Some(bag) = self.private_bag_handle(obj, false)? else {
            return Err(EcmaError::TypeError(format!(
                "Cannot read private member '{name}' from an object whose class did not declare it"
            )));
        };
        self.heap.get_private(bag, name).ok_or_else(|| {
            EcmaError::TypeError(format!(
                "Cannot read private member '{name}' from an object whose class did not declare it"
            ))
        })
    }

    /// Writes a private member (`#name`) with brand checking.
    pub(super) fn exec_set_private(
        &mut self,
        obj: JsValue,
        name: &str,
        val: JsValue,
    ) -> EcmaResult<()> {
        let Some(bag) = self.private_bag_handle(obj, false)? else {
            return Err(EcmaError::TypeError(format!(
                "Cannot write private member '{name}' to an object whose class did not declare it"
            )));
        };
        if !self.heap.set_private(bag, name, val) {
            return Err(EcmaError::TypeError(format!(
                "Cannot write private member '{name}' to an object whose class did not declare it"
            )));
        }
        Ok(())
    }

    /// Checks whether private member (`#name`) exists on an object or class constructor.
    pub(super) fn exec_has_private(&self, obj: JsValue, name: &str) -> bool {
        let Some(handle) = obj.as_handle() else {
            return false;
        };
        match handle.kind() {
            HeapKind::Object => self.heap.has_private(handle, name),
            HeapKind::Function => match self.heap.get(handle) {
                Some(HeapObject::Function(f)) => {
                    f.props.is_some_and(|p| self.heap.has_private(p, name))
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// Executes `OpCode::InheritClass`.
    pub(super) fn exec_inherit_class(&mut self, frame_idx: usize, sub_ctor: u16, super_ctor: u16) {
        let sub_v = self.read_reg(frame_idx, sub_ctor);
        let sup_v = self.read_reg(frame_idx, super_ctor);
        if let (Some(sub_h), Some(sup_h)) = (sub_v.as_handle(), sup_v.as_handle()) {
            let (sub_proto, sup_proto) = (
                match self.heap.get(sub_h) {
                    Some(HeapObject::Function(f)) => f.prototype,
                    _ => None,
                },
                match self.heap.get(sup_h) {
                    Some(HeapObject::Function(f)) => f.prototype,
                    _ => None,
                },
            );
            if let (Some(sp), Some(supp)) = (sub_proto, sup_proto)
                && let Some(HeapObject::Object(o)) = self.heap.get_mut(sp)
            {
                o.proto = Some(supp);
            }
            if let Some(HeapObject::Function(f)) = self.heap.get_mut(sub_h) {
                f.super_ctor = Some(sup_h);
            }
        }
    }

    /// Executes `OpCode::In`, walking the prototype chain with a cycle guard.
    pub(super) fn exec_in(&self, frame_idx: usize, dst: u16, a: u16, b: u16) -> bool {
        let key = self.format_value(self.read_reg(frame_idx, a));
        let obj = self.read_reg(frame_idx, b);
        let _ = dst;
        let Some(handle) = obj.as_handle() else {
            return false;
        };
        let proto = match handle.kind() {
            HeapKind::Object => {
                if self
                    .heap
                    .get_own_property(handle, &key, &self.shapes)
                    .is_some()
                {
                    return true;
                }
                match self.heap.get(handle) {
                    Some(HeapObject::Object(o)) => o.proto.or(self.object_proto),
                    _ => None,
                }
            }
            HeapKind::Array => {
                if key == "length" {
                    return true;
                }
                if let Ok(idx) = key.parse::<usize>()
                    && let Some(HeapObject::Array(arr)) = self.heap.get(handle)
                    && idx < arr.len()
                {
                    return true;
                }
                self.array_proto
            }
            HeapKind::Function => {
                if key == "prototype" {
                    return true;
                }
                if let Some(HeapObject::Function(f)) = self.heap.get(handle)
                    && let Some(props) = f.props
                    && self
                        .heap
                        .get_own_property(props, &key, &self.shapes)
                        .is_some()
                {
                    return true;
                }
                self.object_proto
            }
            HeapKind::String => self.string_proto,
            HeapKind::Promise => self.promise_proto,
            HeapKind::Map => self.map_proto,
            HeapKind::Set => self.set_proto,
            HeapKind::Symbol => {
                if key == "description" {
                    return true;
                }
                self.symbol_proto
            }
            HeapKind::ArrayBuffer => {
                if key == "byteLength" {
                    return true;
                }
                self.object_proto
            }
            HeapKind::TypedArray => {
                if key == "length" || key == "byteLength" || key == "buffer" {
                    return true;
                }
                if let Ok(idx) = key.parse::<usize>()
                    && let Some(HeapObject::TypedArray(ta)) = self.heap.get(handle)
                    && idx < ta.length
                {
                    return true;
                }
                self.typed_array_proto
            }
            HeapKind::RegExp => {
                if matches!(
                    key.as_str(),
                    "source"
                        | "flags"
                        | "ignoreCase"
                        | "multiline"
                        | "dotAll"
                        | "global"
                        | "lastIndex"
                ) {
                    return true;
                }
                self.regexp_proto
            }
            HeapKind::NativeFn => {
                if key == "prototype"
                    && let Some(HeapObject::NativeFn(id)) = self.heap.get(handle)
                    && matches!(
                        self.natives.get(id.0 as usize),
                        Some(NativeCallable::HostCtor { .. })
                    )
                {
                    return true;
                }
                None
            }
        };
        let mut cur = proto;
        let mut guard = 0usize;
        while let Some(h) = cur {
            if guard > MAX_PROTO_DEPTH {
                break;
            }
            guard += 1;
            if self.heap.get_own_property(h, &key, &self.shapes).is_some() {
                return true;
            }
            cur = match self.heap.get(h) {
                Some(HeapObject::Object(o)) => o.proto,
                _ => None,
            };
        }
        false
    }

    /// Executes `OpCode::Instanceof` with a prototype-walk cycle guard.
    pub(super) fn exec_instanceof(&self, inst: JsValue, ctor: JsValue) -> bool {
        let (Some(ih), Some(ch)) = (inst.as_handle(), ctor.as_handle()) else {
            return false;
        };
        let target_proto = match self.heap.get(ch) {
            Some(HeapObject::Function(f)) => f.prototype,
            Some(HeapObject::NativeFn(id)) => match self.natives.get(id.0 as usize) {
                Some(NativeCallable::HostCtor { prototype, .. }) => Some(*prototype),
                _ => None,
            },
            _ => None,
        };
        let Some(target_proto) = target_proto else {
            return false;
        };
        let mut cur = match self.heap.get(ih) {
            Some(HeapObject::Object(o)) => o.proto,
            _ => None,
        };
        let mut guard = 0usize;
        while let Some(p) = cur {
            if guard > MAX_PROTO_DEPTH {
                break;
            }
            guard += 1;
            if p == target_proto {
                return true;
            }
            cur = match self.heap.get(p) {
                Some(HeapObject::Object(o)) => o.proto,
                _ => None,
            };
        }
        false
    }

    /// Executes `OpCode::MakeClosure`.
    pub(super) fn exec_make_closure(
        &mut self,
        frame_idx: usize,
        dst: u16,
        child_id: u32,
    ) -> EcmaResult<()> {
        let (descs, is_async, is_arrow) = match self.protos.get(child_id as usize) {
            Some(p) => (p.upvalues.clone(), p.is_async, p.is_arrow),
            None => return Err(EcmaError::TypeError("Missing child prototype".into())),
        };
        let mut captured = Vec::with_capacity(descs.len());
        for desc in descs {
            match desc {
                UpvalueDesc::Local(reg) => {
                    if let Some(uv) = self
                        .frames
                        .get(frame_idx)
                        .and_then(|f| f.boxed.get(reg as usize).copied().flatten())
                    {
                        captured.push(uv);
                    }
                }
                UpvalueDesc::Upvalue(uv_idx) => {
                    if let Some(uv) = self
                        .frames
                        .get(frame_idx)
                        .and_then(|f| f.upvalues.get(uv_idx as usize).copied())
                    {
                        captured.push(uv);
                    }
                }
            }
        }
        let bound_this = if is_arrow {
            self.frames.get(frame_idx).map(|f| f.this_val)
        } else {
            None
        };
        let proto_obj = if is_arrow {
            None
        } else {
            Some(self.heap.alloc_object(self.object_proto)?)
        };
        let handle = self.heap.alloc(HeapObject::Function(JsClosure {
            proto_id: child_id,
            upvalues: captured,
            is_async,
            prototype: proto_obj,
            props: None,
            super_ctor: None,
            bound_this,
        }))?;
        self.write_reg(frame_idx, dst, JsValue::from_handle(handle));
        Ok(())
    }

    /// Executes `OpCode::New`.
    pub(super) fn exec_new(&mut self, ctor: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
        let Some(ch) = ctor.as_handle() else {
            return Err(EcmaError::TypeError("Constructor is not callable".into()));
        };
        if ch.kind() == HeapKind::NativeFn {
            let ctor_proto = match self.heap.get(ch) {
                Some(HeapObject::NativeFn(id)) => match self.natives.get(id.0 as usize) {
                    Some(NativeCallable::HostCtor { prototype, .. }) => Some(*prototype),
                    _ => None,
                },
                _ => None,
            };
            if let Some(proto) = ctor_proto {
                let instance = self.heap.alloc_object(Some(proto))?;
                let inst_val = JsValue::from_handle(instance);
                let root_mark = self.save_roots();
                self.push_root(inst_val);
                let result = self.call_value(ctor, inst_val, args);
                self.restore_roots(root_mark);
                let result = result?;
                return if is_constructor_object_override(result) {
                    Ok(result)
                } else {
                    Ok(inst_val)
                };
            }
            return self.call_value(ctor, JsValue::undefined(), args);
        }
        let proto = match self.heap.get(ch) {
            Some(HeapObject::Function(f)) => f.prototype,
            _ => return Err(EcmaError::TypeError("Constructor is not callable".into())),
        };
        let instance = self.heap.alloc_object(proto.or(self.object_proto))?;
        let inst_val = JsValue::from_handle(instance);
        let root_mark = self.save_roots();
        self.push_root(inst_val);
        let result = self.call_value(ctor, inst_val, args);
        self.restore_roots(root_mark);
        let result = result?;
        if is_constructor_object_override(result) {
            Ok(result)
        } else {
            Ok(inst_val)
        }
    }

    /// Executes `OpCode::Await`.
    pub(super) fn exec_await(&mut self, val: JsValue) -> EcmaResult<JsValue> {
        let Some(h) = val.as_handle() else {
            return Ok(val);
        };
        if h.kind() != HeapKind::Promise {
            return Ok(val);
        }
        self.drain_microtasks()?;
        let state = match self.heap.get(h) {
            Some(HeapObject::Promise(p)) => p.state.clone(),
            _ => return Ok(val),
        };
        match state {
            PromiseState::Fulfilled(v) => Ok(v),
            PromiseState::Rejected(r) => {
                self.pending_exception = Some(r);
                Err(EcmaError::Thrown(
                    crate::builtins::format_error_object(self, r)
                        .unwrap_or_else(|| self.format_value(r)),
                ))
            }
            PromiseState::Pending => Ok(JsValue::undefined()),
        }
    }

    #[cfg(feature = "jit")]
    pub(super) fn finish_jit_outcome(
        &mut self,
        outcome: crate::jit::JitOutcome,
        saved_fuel: u64,
    ) -> Option<EcmaResult<JsValue>> {
        match outcome {
            crate::jit::JitOutcome::Int(n) => {
                self.stats.native_jit_executions += 1;
                let val = match i32::try_from(n) {
                    Ok(i) => JsValue::from_int(i),
                    Err(_) => JsValue::from_f64(n as f64),
                };
                Some(Ok(val))
            }
            crate::jit::JitOutcome::Bool(b) => {
                self.stats.native_jit_executions += 1;
                Some(Ok(JsValue::from_bool(b)))
            }
            crate::jit::JitOutcome::Undefined => {
                self.stats.native_jit_executions += 1;
                Some(Ok(JsValue::undefined()))
            }
            crate::jit::JitOutcome::FuelExhausted => {
                self.stats.native_jit_executions += 1;
                Some(Err(EcmaError::FuelExhausted))
            }
            crate::jit::JitOutcome::Bailout => {
                self.fuel = saved_fuel;
                None
            }
        }
    }

    #[cfg(feature = "jit")]
    pub(super) fn try_exec_osr(
        &mut self,
        frame_idx: usize,
        proto_id: u32,
        target: u32,
    ) -> Option<EcmaResult<JsValue>> {
        let (has_boxed, has_try) = self
            .frames
            .get(frame_idx)
            .map(|f| (f.has_boxed, !f.try_stack.is_empty()))?;
        if has_boxed || has_try {
            return None;
        }
        let key = (proto_id, target);
        if !self.osr_cache.contains_key(&key) {
            let compiler = self.jit_compiler.as_ref()?;
            let proto = self.protos.get(proto_id as usize)?;
            let compiled = compiler.compile_osr(proto, target);
            self.osr_cache.insert(key, compiled);
        }
        let compiled = self.osr_cache.get(&key)?.as_ref()?;
        let reg_count = self.protos.get(proto_id as usize)?.reg_count as usize;
        if compiled.param_count() != reg_count.checked_mul(2)? {
            return None;
        }
        let mut params = vec![0i64; reg_count * 2];
        let frame = self.frames.get(frame_idx)?;
        for r in 0..reg_count {
            let val = frame
                .regs
                .get(r)
                .copied()
                .unwrap_or_else(JsValue::undefined);
            if let Some(i) = val.as_int() {
                params[r] = i64::from(i);
                params[reg_count + r] = 0;
            } else if let Some(b) = val.as_bool() {
                params[r] = i64::from(b);
                params[reg_count + r] = 1;
            } else if val.is_undefined() {
                params[r] = 0;
                params[reg_count + r] = 2;
            } else {
                return None;
            }
        }
        let saved_fuel = self.fuel;
        let outcome = compiled.execute(&params, &mut self.fuel);
        self.finish_jit_outcome(outcome, saved_fuel)
    }

    #[cfg(feature = "jit")]
    pub(super) fn maybe_compile_native_jit(&mut self, proto_id: u32) {
        if self.jit_cache.contains_key(&proto_id) {
            return;
        }
        let Some(compiler) = self.jit_compiler.as_ref() else {
            return;
        };
        let Some(proto) = self.protos.get(proto_id as usize) else {
            return;
        };
        let compiled = compiler.compile(proto);
        if compiled.is_some() {
            self.stats.native_jit_compilations += 1;
        }
        self.jit_cache.insert(proto_id, compiled);
    }

    #[cfg(feature = "jit")]
    pub(super) fn try_exec_native_jit(
        &mut self,
        proto_id: u32,
        args: &[JsValue],
    ) -> Option<EcmaResult<JsValue>> {
        let compiled = self.jit_cache.get(&proto_id)?.as_ref()?;
        let param_count = compiled.param_count();
        if args.len() < param_count {
            return None;
        }
        let mut inline_params = [0i64; 8];
        let mut heap_params = Vec::new();
        let params: &[i64] = if param_count <= inline_params.len() {
            for (slot, arg) in inline_params.iter_mut().zip(args.iter()).take(param_count) {
                *slot = i64::from(arg.as_int()?);
            }
            &inline_params[..param_count]
        } else {
            heap_params.reserve(param_count);
            for arg in args.iter().take(param_count) {
                heap_params.push(i64::from(arg.as_int()?));
            }
            &heap_params
        };
        let saved_fuel = self.fuel;
        let outcome = compiled.execute(params, &mut self.fuel);
        self.finish_jit_outcome(outcome, saved_fuel)
    }
}
