//! Bytecode dispatch loop, call execution, exception unwinding, and Tier-1 promotion.

use crate::bytecode::{Constant, OpCode};
use crate::error::{EcmaError, EcmaResult};
use crate::heap::HeapObject;
use crate::tier1::optimize_proto;
use crate::value::{HeapKind, JsValue};
use crate::vm::state::{CallFrame, DEFAULT_MAX_CALL_DEPTH, NativeCallable, TryHandler, Vm};

impl Vm {
    /// Executes a compiled top-level script prototype.
    pub(crate) fn run_script(&mut self, entry_id: u32) -> EcmaResult<JsValue> {
        let reg_count = self
            .protos
            .get(entry_id as usize)
            .map(|p| p.reg_count)
            .unwrap_or(1);
        self.frames.push(CallFrame::new(
            entry_id,
            reg_count,
            Vec::new(),
            JsValue::undefined(),
        ));
        let res = self.run_frame_loop(self.frames.len() - 1);
        self.frames.pop();
        res
    }

    /// Invokes a JS closure or native callable synchronously.
    pub fn call_value(
        &mut self,
        callee: JsValue,
        this_val: JsValue,
        args: &[JsValue],
    ) -> EcmaResult<JsValue> {
        self.consume_fuel()?;
        if self.frames.len() >= DEFAULT_MAX_CALL_DEPTH {
            return Err(EcmaError::RangeError(
                "maximum call stack size exceeded".into(),
            ));
        }
        let Some(handle) = callee.as_handle() else {
            return Err(EcmaError::TypeError("Value is not a function".into()));
        };
        match handle.kind() {
            HeapKind::NativeFn => {
                let id = match self.heap.get(handle) {
                    Some(HeapObject::NativeFn(id)) => id.0 as usize,
                    _ => return Err(EcmaError::TypeError("Invalid native function".into())),
                };
                if id >= self.natives.len() {
                    return Err(EcmaError::TypeError("Unknown native function".into()));
                }
                // Temporarily swap out callable to satisfy borrow checker with zero unsafe.
                let Some(slot) = self.natives.get_mut(id) else {
                    return Err(EcmaError::TypeError("Unknown native function".into()));
                };
                let dummy = NativeCallable::Builtin(|_, _, _| Ok(JsValue::undefined()));
                let mut callable = std::mem::replace(slot, dummy);
                let res = match &mut callable {
                    NativeCallable::Builtin(f) => f(self, this_val, args),
                    NativeCallable::Host(f) => f(self, args),
                };
                if let Some(slot_back) = self.natives.get_mut(id) {
                    *slot_back = callable;
                }
                res
            }
            HeapKind::Function => self.call_js_function(handle, this_val, args),
            _ => Err(EcmaError::TypeError("Value is not a function".into())),
        }
    }

    fn call_js_function(
        &mut self,
        handle: crate::value::Handle,
        this_val: JsValue,
        args: &[JsValue],
    ) -> EcmaResult<JsValue> {
        let (proto_id, upvalues, is_async, bound_this) = match self.heap.get(handle) {
            Some(HeapObject::Function(f)) => {
                (f.proto_id, f.upvalues.clone(), f.is_async, f.bound_this)
            }
            _ => return Err(EcmaError::TypeError("Invalid function".into())),
        };
        self.maybe_promote_tier1(proto_id);
        #[cfg(feature = "jit")]
        if !is_async && let Some(res) = self.try_exec_native_jit(proto_id, args) {
            return res;
        }
        let (reg_count, param_count, has_rest) = match self.protos.get(proto_id as usize) {
            Some(p) => (p.reg_count, p.param_count as usize, p.has_rest),
            None => return Err(EcmaError::TypeError("Missing function prototype".into())),
        };
        let effective_this = bound_this.unwrap_or(this_val);
        let mut frame = CallFrame::new(proto_id, reg_count, upvalues, effective_this);
        for i in 0..param_count {
            if let Some(slot) = frame.regs.get_mut(i) {
                *slot = args.get(i).copied().unwrap_or_else(JsValue::undefined);
            }
        }
        if has_rest {
            let rest = if args.len() > param_count {
                args[param_count..].to_vec()
            } else {
                Vec::new()
            };
            let arr = self.heap.alloc_array(rest)?;
            if let Some(slot) = frame.regs.get_mut(param_count) {
                *slot = JsValue::from_handle(arr);
            }
        }

        self.frames.push(frame);
        let frame_idx = self.frames.len() - 1;
        let res = self.run_frame_loop(frame_idx);
        self.frames.pop();

        if is_async {
            let promise = self.heap.alloc_promise()?;
            match res {
                Ok(val) => self.fulfill_promise(promise, val),
                Err(err) => {
                    let msg = self.heap.alloc_string(err.to_string())?;
                    self.reject_promise(promise, msg);
                }
            }
            Ok(JsValue::from_handle(promise))
        } else {
            res
        }
    }

    fn maybe_promote_tier1(&mut self, proto_id: u32) {
        let is_hot = {
            let Some(proto) = self.protos.get_mut(proto_id as usize) else {
                return;
            };
            proto.hotness = proto.hotness.saturating_add(1);
            if proto.hotness >= self.hot_threshold && optimize_proto(proto) {
                self.stats.tier1_compilations += 1;
            }
            proto.hotness >= self.hot_threshold
        };
        #[cfg(feature = "jit")]
        if is_hot {
            self.maybe_compile_native_jit(proto_id);
        }
        #[cfg(not(feature = "jit"))]
        let _ = is_hot;
    }

    #[cfg(feature = "jit")]
    fn maybe_compile_native_jit(&mut self, proto_id: u32) {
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
    fn try_exec_native_jit(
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
        match compiled.execute(params, &mut self.fuel) {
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

    pub(super) fn read_const_string(&self, proto_id: u32, idx: u16) -> String {
        self.protos
            .get(proto_id as usize)
            .and_then(|p| p.constants.get(idx as usize))
            .and_then(|c| match c {
                Constant::String(s) => Some(s.clone()),
                Constant::Number(_) => None,
            })
            .unwrap_or_default()
    }

    fn run_frame_loop(&mut self, frame_idx: usize) -> EcmaResult<JsValue> {
        loop {
            let (proto_id, ip) = match self.frames.get(frame_idx) {
                Some(f) => (f.proto_id, f.ip),
                None => return Ok(JsValue::undefined()),
            };
            let op = match self
                .protos
                .get(proto_id as usize)
                .and_then(|p| p.code.get(ip))
                .copied()
            {
                Some(op) => op,
                None => return Ok(JsValue::undefined()),
            };
            if let Some(f) = self.frames.get_mut(frame_idx) {
                f.ip += 1;
            }
            self.stats.instructions_executed += 1;

            match self.exec_one(frame_idx, proto_id, op) {
                Ok(Some(ret)) => return Ok(ret),
                Ok(None) => {}
                Err(err) => {
                    if !self.handle_exception(frame_idx, &err)? {
                        return Err(err);
                    }
                }
            }
        }
    }

    fn handle_exception(&mut self, frame_idx: usize, err: &EcmaError) -> EcmaResult<bool> {
        if matches!(err, EcmaError::FuelExhausted | EcmaError::OutOfMemory) {
            return Ok(false);
        }
        let handler = self
            .frames
            .get_mut(frame_idx)
            .and_then(|f| f.try_stack.pop());
        let Some(h) = handler else {
            return Ok(false);
        };
        if h.catch_target != u32::MAX {
            let msg = match err {
                EcmaError::Thrown(m) => m.clone(),
                other => other.to_string(),
            };
            let val = self.heap.alloc_string(msg)?;
            self.write_reg(frame_idx, h.catch_reg, val);
            if let Some(f) = self.frames.get_mut(frame_idx) {
                if h.finally_target != u32::MAX {
                    f.try_stack.push(TryHandler {
                        catch_target: u32::MAX,
                        catch_reg: 0,
                        finally_target: h.finally_target,
                    });
                }
                f.ip = h.catch_target as usize;
            }
            return Ok(true);
        }
        if h.finally_target != u32::MAX {
            if let Some(f) = self.frames.get_mut(frame_idx) {
                f.pending_throws.push((h.finally_target, err.clone()));
                f.ip = h.finally_target as usize;
            }
            return Ok(true);
        }
        Ok(false)
    }

    fn exec_one(
        &mut self,
        frame_idx: usize,
        proto_id: u32,
        op: OpCode,
    ) -> EcmaResult<Option<JsValue>> {
        match op {
            OpCode::Nop => {}
            OpCode::LoadConst { dst, idx } => {
                let c = self
                    .protos
                    .get(proto_id as usize)
                    .and_then(|p| p.constants.get(idx as usize))
                    .cloned();
                let val = match c {
                    Some(Constant::Number(n)) => JsValue::from_f64(n),
                    Some(Constant::String(s)) => self.heap.alloc_string(s)?,
                    None => JsValue::undefined(),
                };
                self.write_reg(frame_idx, dst, val);
            }
            OpCode::LoadSmi { dst, val } => self.write_reg(frame_idx, dst, JsValue::from_int(val)),
            OpCode::LoadUndef { dst } => self.write_reg(frame_idx, dst, JsValue::undefined()),
            OpCode::LoadNull { dst } => self.write_reg(frame_idx, dst, JsValue::null()),
            OpCode::LoadBool { dst, val } => {
                self.write_reg(frame_idx, dst, JsValue::from_bool(val));
            }
            OpCode::LoadThis { dst } => {
                let t = self
                    .frames
                    .get(frame_idx)
                    .map(|f| f.this_val)
                    .unwrap_or_else(JsValue::undefined);
                self.write_reg(frame_idx, dst, t);
            }
            OpCode::Move { dst, src } => {
                let v = self.read_reg(frame_idx, src);
                self.write_reg(frame_idx, dst, v);
            }
            OpCode::GetGlobal { dst, name_idx } => {
                let name = self.read_const_string(proto_id, name_idx);
                let val = self
                    .globals
                    .get(&name)
                    .copied()
                    .unwrap_or_else(JsValue::undefined);
                self.write_reg(frame_idx, dst, val);
            }
            OpCode::SetGlobal { name_idx, src } => {
                let name = self.read_const_string(proto_id, name_idx);
                let val = self.read_reg(frame_idx, src);
                self.globals.insert(name, val);
            }
            OpCode::BoxLocal { reg } => self.exec_box_local(frame_idx, reg)?,
            OpCode::GetUpvalue { dst, idx } => {
                let uv = self
                    .frames
                    .get(frame_idx)
                    .and_then(|f| f.upvalues.get(idx as usize).copied());
                let val = uv
                    .map(|u| self.heap.get_upvalue(u))
                    .unwrap_or_else(JsValue::undefined);
                self.write_reg(frame_idx, dst, val);
            }
            OpCode::SetUpvalue { idx, src } => {
                let val = self.read_reg(frame_idx, src);
                let uv = self
                    .frames
                    .get(frame_idx)
                    .and_then(|f| f.upvalues.get(idx as usize).copied());
                if let Some(u) = uv {
                    self.heap.set_upvalue(u, val);
                }
            }
            OpCode::MakeClosure {
                dst,
                proto_id: child_id,
            } => self.exec_make_closure(frame_idx, dst, child_id)?,
            OpCode::GetPropIc {
                dst,
                obj,
                name_idx,
                ic_idx,
            } => {
                let receiver = self.read_reg(frame_idx, obj);
                let name = self.read_const_string(proto_id, name_idx);
                let val = self.get_prop_ic(receiver, &name, proto_id, ic_idx)?;
                self.write_reg(frame_idx, dst, val);
            }
            OpCode::SetPropIc {
                obj,
                name_idx,
                val,
                ic_idx,
            } => {
                let receiver = self.read_reg(frame_idx, obj);
                let v = self.read_reg(frame_idx, val);
                let name = self.read_const_string(proto_id, name_idx);
                self.set_prop_ic(receiver, &name, v, proto_id, ic_idx)?;
            }
            OpCode::GetIndex { dst, obj, key } => {
                let o = self.read_reg(frame_idx, obj);
                let k = self.read_reg(frame_idx, key);
                let v = self.get_index(o, k)?;
                self.write_reg(frame_idx, dst, v);
            }
            OpCode::SetIndex { obj, key, val } => {
                let o = self.read_reg(frame_idx, obj);
                let k = self.read_reg(frame_idx, key);
                let v = self.read_reg(frame_idx, val);
                self.set_index(o, k, v)?;
            }
            OpCode::NewObject { dst } => {
                let h = self.heap.alloc_object(self.object_proto)?;
                self.write_reg(frame_idx, dst, JsValue::from_handle(h));
            }
            OpCode::NewArray { dst, start, count } => {
                let mut elems = Vec::with_capacity(count as usize);
                for i in 0..count {
                    elems.push(self.read_reg(frame_idx, start + i));
                }
                let h = self.heap.alloc_array(elems)?;
                self.write_reg(frame_idx, dst, JsValue::from_handle(h));
            }
            OpCode::ArrayPush { arr, val } => {
                let a = self.read_reg(frame_idx, arr);
                let v = self.read_reg(frame_idx, val);
                if let Some(h) = a.as_handle() {
                    self.heap.grow_accounting(8)?;
                    if let Some(HeapObject::Array(vec)) = self.heap.get_mut(h) {
                        vec.push(v);
                    }
                }
            }
            OpCode::ArraySpread { arr, src } => {
                let a = self.read_reg(frame_idx, arr);
                let s = self.read_reg(frame_idx, src);
                let items = match s.as_handle().and_then(|h| self.heap.get(h)) {
                    Some(HeapObject::Array(vec)) => vec.clone(),
                    _ => Vec::new(),
                };
                if let Some(h) = a.as_handle() {
                    self.heap.grow_accounting(items.len().saturating_mul(8))?;
                    if let Some(HeapObject::Array(vec)) = self.heap.get_mut(h) {
                        vec.extend(items);
                    }
                }
            }
            OpCode::ObjectSpread { dst, src } => {
                let d = self.read_reg(frame_idx, dst);
                let s = self.read_reg(frame_idx, src);
                if let (Some(dh), Some(sh)) = (d.as_handle(), s.as_handle()) {
                    for k in self.own_keys(s) {
                        if let Some(v) = self.heap.get_own_property(sh, &k, &self.shapes) {
                            let _ = self.heap.set_property(dh, &k, v, &mut self.shapes)?;
                        }
                    }
                }
            }
            OpCode::ObjectKeys { dst, obj } => {
                let o = self.read_reg(frame_idx, obj);
                let keys = self.own_keys(o);
                let mut vals = Vec::with_capacity(keys.len());
                for k in keys {
                    vals.push(self.heap.alloc_string(k)?);
                }
                let h = self.heap.alloc_array(vals)?;
                self.write_reg(frame_idx, dst, JsValue::from_handle(h));
            }
            OpCode::AttachMethod {
                ctor,
                name_idx,
                func,
                is_static,
            } => self.exec_attach_method(frame_idx, proto_id, ctor, name_idx, func, is_static)?,
            OpCode::InheritClass {
                sub_ctor,
                super_ctor,
            } => self.exec_inherit_class(frame_idx, sub_ctor, super_ctor),
            OpCode::Add { dst, a, b } | OpCode::AddInt { dst, a, b } => {
                self.exec_add(frame_idx, dst, a, b)?;
            }
            OpCode::IncLocal { dst } => {
                let v = self.read_reg(frame_idx, dst);
                let res = if let Some(i) = v.as_int() {
                    match i.checked_add(1) {
                        Some(n) => JsValue::from_int(n),
                        None => JsValue::from_f64(f64::from(i) + 1.0),
                    }
                } else {
                    Self::number_to_value(self.to_number(v) + 1.0)
                };
                self.write_reg(frame_idx, dst, res);
            }
            OpCode::Sub { dst, a, b } => self.exec_num_bin(frame_idx, dst, a, b, |x, y| x - y),
            OpCode::Mul { dst, a, b } => self.exec_num_bin(frame_idx, dst, a, b, |x, y| x * y),
            OpCode::Div { dst, a, b } => self.exec_num_bin(frame_idx, dst, a, b, |x, y| x / y),
            OpCode::Mod { dst, a, b } => self.exec_num_bin(frame_idx, dst, a, b, |x, y| x % y),
            OpCode::Pow { dst, a, b } => self.exec_num_bin(frame_idx, dst, a, b, f64::powf),
            OpCode::BitAnd { dst, a, b } => {
                let x = self.to_number(self.read_reg(frame_idx, a)) as i32;
                let y = self.to_number(self.read_reg(frame_idx, b)) as i32;
                self.write_reg(frame_idx, dst, JsValue::from_int(x & y));
            }
            OpCode::BitOr { dst, a, b } => {
                let x = self.to_number(self.read_reg(frame_idx, a)) as i32;
                let y = self.to_number(self.read_reg(frame_idx, b)) as i32;
                self.write_reg(frame_idx, dst, JsValue::from_int(x | y));
            }
            OpCode::BitXor { dst, a, b } => {
                let x = self.to_number(self.read_reg(frame_idx, a)) as i32;
                let y = self.to_number(self.read_reg(frame_idx, b)) as i32;
                self.write_reg(frame_idx, dst, JsValue::from_int(x ^ y));
            }
            OpCode::Shl { dst, a, b } => {
                let x = self.to_number(self.read_reg(frame_idx, a)) as i32;
                let y = self.to_number(self.read_reg(frame_idx, b)) as u32 & 31;
                self.write_reg(frame_idx, dst, JsValue::from_int(x.wrapping_shl(y)));
            }
            OpCode::Shr { dst, a, b } => {
                let x = self.to_number(self.read_reg(frame_idx, a)) as i32;
                let y = self.to_number(self.read_reg(frame_idx, b)) as u32 & 31;
                self.write_reg(frame_idx, dst, JsValue::from_int(x.wrapping_shr(y)));
            }
            OpCode::UShr { dst, a, b } => {
                let x = self.to_number(self.read_reg(frame_idx, a)) as u32;
                let y = self.to_number(self.read_reg(frame_idx, b)) as u32 & 31;
                self.write_reg(
                    frame_idx,
                    dst,
                    JsValue::from_f64(f64::from(x.wrapping_shr(y))),
                );
            }
            OpCode::EqEq { dst, a, b } => {
                let eq = self.abstract_eq(self.read_reg(frame_idx, a), self.read_reg(frame_idx, b));
                self.write_reg(frame_idx, dst, JsValue::from_bool(eq));
            }
            OpCode::BangEq { dst, a, b } => {
                let eq = self.abstract_eq(self.read_reg(frame_idx, a), self.read_reg(frame_idx, b));
                self.write_reg(frame_idx, dst, JsValue::from_bool(!eq));
            }
            OpCode::StrictEq { dst, a, b } => {
                let eq = self.strict_eq(self.read_reg(frame_idx, a), self.read_reg(frame_idx, b));
                self.write_reg(frame_idx, dst, JsValue::from_bool(eq));
            }
            OpCode::StrictNe { dst, a, b } => {
                let eq = self.strict_eq(self.read_reg(frame_idx, a), self.read_reg(frame_idx, b));
                self.write_reg(frame_idx, dst, JsValue::from_bool(!eq));
            }
            OpCode::Lt { dst, a, b } | OpCode::LessInt { dst, a, b } => {
                let va = self.read_reg(frame_idx, a);
                let vb = self.read_reg(frame_idx, b);
                let lt = if let (Some(ia), Some(ib)) = (va.as_int(), vb.as_int()) {
                    ia < ib
                } else {
                    self.to_number(va) < self.to_number(vb)
                };
                self.write_reg(frame_idx, dst, JsValue::from_bool(lt));
            }
            OpCode::LtEq { dst, a, b } => {
                let res = self.to_number(self.read_reg(frame_idx, a))
                    <= self.to_number(self.read_reg(frame_idx, b));
                self.write_reg(frame_idx, dst, JsValue::from_bool(res));
            }
            OpCode::Gt { dst, a, b } => {
                let res = self.to_number(self.read_reg(frame_idx, a))
                    > self.to_number(self.read_reg(frame_idx, b));
                self.write_reg(frame_idx, dst, JsValue::from_bool(res));
            }
            OpCode::GtEq { dst, a, b } => {
                let res = self.to_number(self.read_reg(frame_idx, a))
                    >= self.to_number(self.read_reg(frame_idx, b));
                self.write_reg(frame_idx, dst, JsValue::from_bool(res));
            }
            OpCode::In { dst, a, b } => {
                let has = self.exec_in(frame_idx, dst, a, b);
                self.write_reg(frame_idx, dst, JsValue::from_bool(has));
            }
            OpCode::Instanceof { dst, a, b } => {
                let inst = self.read_reg(frame_idx, a);
                let ctor = self.read_reg(frame_idx, b);
                let found = self.exec_instanceof(inst, ctor);
                self.write_reg(frame_idx, dst, JsValue::from_bool(found));
            }
            OpCode::Neg { dst, src } => {
                let v = -self.to_number(self.read_reg(frame_idx, src));
                self.write_reg(frame_idx, dst, Self::number_to_value(v));
            }
            OpCode::Pos { dst, src } => {
                let v = self.to_number(self.read_reg(frame_idx, src));
                self.write_reg(frame_idx, dst, Self::number_to_value(v));
            }
            OpCode::Not { dst, src } => {
                let b = !self.is_truthy(self.read_reg(frame_idx, src));
                self.write_reg(frame_idx, dst, JsValue::from_bool(b));
            }
            OpCode::BitNot { dst, src } => {
                let v = !(self.to_number(self.read_reg(frame_idx, src)) as i32);
                self.write_reg(frame_idx, dst, JsValue::from_int(v));
            }
            OpCode::Typeof { dst, src } => {
                let val = self.read_reg(frame_idx, src);
                let ty = self.typeof_value(val)?;
                self.write_reg(frame_idx, dst, ty);
            }
            OpCode::Jump { target } => {
                if let Some(f) = self.frames.get_mut(frame_idx) {
                    f.ip = target as usize;
                }
            }
            OpCode::LoopBack { target } => {
                self.consume_fuel()?;
                self.maybe_promote_tier1(proto_id);
                if let Some(f) = self.frames.get_mut(frame_idx) {
                    f.ip = target as usize;
                }
            }
            OpCode::JumpIfFalse { cond, target } => {
                if !self.is_truthy(self.read_reg(frame_idx, cond))
                    && let Some(f) = self.frames.get_mut(frame_idx)
                {
                    f.ip = target as usize;
                }
            }
            OpCode::JumpIfTrue { cond, target } => {
                if self.is_truthy(self.read_reg(frame_idx, cond))
                    && let Some(f) = self.frames.get_mut(frame_idx)
                {
                    f.ip = target as usize;
                }
            }
            OpCode::JumpIfNullish { val, target } => {
                if self.read_reg(frame_idx, val).is_nullish()
                    && let Some(f) = self.frames.get_mut(frame_idx)
                {
                    f.ip = target as usize;
                }
            }
            OpCode::Call {
                dst,
                callee,
                base,
                argc,
            } => {
                let f = self.read_reg(frame_idx, callee);
                let mut args = Vec::with_capacity(argc as usize);
                for i in 0..argc {
                    args.push(self.read_reg(frame_idx, base + i));
                }
                let out = self.call_value(f, JsValue::undefined(), &args)?;
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::CallMethod {
                dst,
                this_reg,
                callee,
                base,
                argc,
            } => {
                let this_val = self.read_reg(frame_idx, this_reg);
                let f = self.read_reg(frame_idx, callee);
                let mut args = Vec::with_capacity(argc as usize);
                for i in 0..argc {
                    args.push(self.read_reg(frame_idx, base + i));
                }
                let out = self.call_value(f, this_val, &args)?;
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::New {
                dst,
                callee,
                base,
                argc,
            } => {
                let ctor = self.read_reg(frame_idx, callee);
                let mut args = Vec::with_capacity(argc as usize);
                for i in 0..argc {
                    args.push(self.read_reg(frame_idx, base + i));
                }
                let out = self.exec_new(ctor, &args)?;
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::Return { src } => {
                return Ok(Some(self.read_reg(frame_idx, src)));
            }
            OpCode::Throw { src } => {
                let val = self.read_reg(frame_idx, src);
                return Err(EcmaError::Thrown(self.format_value(val)));
            }
            OpCode::PushTry {
                catch_target,
                catch_reg,
                finally_target,
            } => {
                if let Some(f) = self.frames.get_mut(frame_idx) {
                    f.try_stack.push(TryHandler {
                        catch_target,
                        catch_reg,
                        finally_target,
                    });
                }
            }
            OpCode::PopTry => {
                if let Some(f) = self.frames.get_mut(frame_idx) {
                    f.try_stack.pop();
                }
            }
            OpCode::EndFinally { finally_target } => {
                let pending = self.frames.get_mut(frame_idx).and_then(|f| {
                    if f.pending_throws
                        .last()
                        .is_some_and(|(t, _)| *t == finally_target)
                    {
                        f.pending_throws.pop().map(|(_, err)| err)
                    } else {
                        None
                    }
                });
                if let Some(err) = pending {
                    return Err(err);
                }
            }
            OpCode::Await { dst, src } => {
                let val = self.read_reg(frame_idx, src);
                let out = self.exec_await(val)?;
                self.write_reg(frame_idx, dst, out);
            }
        }
        Ok(None)
    }
}
