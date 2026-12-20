//! Cohesive opcode execution helpers for [`Vm`].

use crate::bytecode::UpvalueDesc;
use crate::error::{EcmaError, EcmaResult};
use crate::heap::{HeapObject, JsClosure, PromiseState};
use crate::value::{HeapKind, JsValue};
use crate::vm::state::Vm;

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
            HeapKind::NativeFn => None,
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
        let Some(HeapObject::Function(f)) = self.heap.get(ch) else {
            return false;
        };
        let Some(target_proto) = f.prototype else {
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
            return self.call_value(ctor, JsValue::undefined(), args);
        }
        let proto = match self.heap.get(ch) {
            Some(HeapObject::Function(f)) => f.prototype,
            _ => return Err(EcmaError::TypeError("Constructor is not callable".into())),
        };
        let instance = self.heap.alloc_object(proto.or(self.object_proto))?;
        let inst_val = JsValue::from_handle(instance);
        let result = self.call_value(ctor, inst_val, args)?;
        if let Some(rh) = result.as_handle()
            && rh.kind() == HeapKind::Object
        {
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
            PromiseState::Rejected(r) => Err(EcmaError::Thrown(self.format_value(r))),
            PromiseState::Pending => Ok(JsValue::undefined()),
        }
    }
}
