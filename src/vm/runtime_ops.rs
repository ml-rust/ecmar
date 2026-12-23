//! Opcode bodies shared by the interpreter and the JIT runtime helpers.
//!
//! Each function takes operand values and returns the result value. None of
//! them reads or writes a register or needs a call frame of its own.

use super::state::{TryHandler, Vm};
use crate::error::{EcmaError, EcmaResult};
use crate::value::{Handle, HeapKind, JsValue};

/// Opcode selector for [`Vm::runtime_op`].
#[cfg(feature = "jit")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum RuntimeOp {
    /// `a.push(b)` on a compiler-owned array literal.
    ArrayPush = 0,
    /// Appends the iteration of `b` to array `a`.
    ArraySpread,
    /// Copies own enumerable properties of `b` into `a`.
    ObjectSpread,
    /// New object with the properties of `a` except the keys listed in array `b`.
    ObjectRest,
    /// New array with the elements of `a` from index `imm`.
    ArraySlice,
    /// ECMAScript `ToString(a)`.
    ToString,
    /// `delete a[b]`.
    DeleteProp,
    /// `a in b`.
    In,
    /// `a ** b`.
    Pow,
    /// `throw a`.
    Throw,
    /// Throws `TypeError` with the message at constant index `imm`.
    ThrowTypeError,
    /// Initializes the private member named by constant `imm` on `a` to `b`.
    InitPrivate,
    /// `GetIterator(a)`. `imm` is `1` for `for await`.
    GetIterator,
    /// Array of the enumerable keys of `a`.
    ObjectKeys,
    /// `true` if string key `b` still exists on `a` during `for..in`.
    ForInHasKey,
    /// New `RegExp` from constant indices `imm & 0xffff` and `imm >> 16`.
    NewRegExp,
}

#[cfg(feature = "jit")]
impl RuntimeOp {
    /// Decodes the discriminant used by JIT code.
    pub(crate) fn from_code(code: u32) -> Option<Self> {
        const ALL: [RuntimeOp; 16] = [
            RuntimeOp::ArrayPush,
            RuntimeOp::ArraySpread,
            RuntimeOp::ObjectSpread,
            RuntimeOp::ObjectRest,
            RuntimeOp::ArraySlice,
            RuntimeOp::ToString,
            RuntimeOp::DeleteProp,
            RuntimeOp::In,
            RuntimeOp::Pow,
            RuntimeOp::Throw,
            RuntimeOp::ThrowTypeError,
            RuntimeOp::InitPrivate,
            RuntimeOp::GetIterator,
            RuntimeOp::ObjectKeys,
            RuntimeOp::ForInHasKey,
            RuntimeOp::NewRegExp,
        ];
        ALL.get(code as usize).copied()
    }
}

impl Vm {
    /// Runs `op` on operands `a` and `b`. The caller roots both operands.
    ///
    /// Ops without a result return `undefined`.
    #[cfg(feature = "jit")]
    pub(crate) fn runtime_op(
        &mut self,
        proto_id: u32,
        op: RuntimeOp,
        imm: u32,
        a: JsValue,
        b: JsValue,
    ) -> EcmaResult<JsValue> {
        match op {
            RuntimeOp::ArrayPush => self.op_array_push(a, b)?,
            RuntimeOp::ArraySpread => self.op_array_spread(a, b)?,
            RuntimeOp::ObjectSpread => self.op_object_spread(a, b)?,
            RuntimeOp::ObjectRest => return self.op_object_rest(a, b),
            RuntimeOp::ArraySlice => return self.op_array_slice(a, imm as usize),
            RuntimeOp::ToString => return self.op_to_string(a),
            RuntimeOp::DeleteProp => return self.op_delete_prop(proto_id, a, b),
            RuntimeOp::In => return self.op_in(a, b),
            RuntimeOp::Pow => return self.op_pow(a, b),
            RuntimeOp::Throw => return Err(self.op_throw(a)),
            RuntimeOp::ThrowTypeError => {
                return Err(self.op_throw_type_error(proto_id, imm as u16));
            }
            RuntimeOp::InitPrivate => {
                let name = self.read_const_str_arc(proto_id, imm as u16);
                self.exec_init_private(a, name.as_deref().unwrap_or(""), b)?;
            }
            RuntimeOp::GetIterator => return self.iterator_for(a, imm != 0, false),
            RuntimeOp::ObjectKeys => return self.op_object_keys(a),
            RuntimeOp::ForInHasKey => return Ok(JsValue::from_bool(self.op_for_in_has_key(a, b))),
            RuntimeOp::NewRegExp => {
                return self.op_new_regexp(proto_id, imm as u16, (imm >> 16) as u16);
            }
        }
        Ok(JsValue::undefined())
    }

    /// Executes `OpCode::PushTry` on frame `frame_idx`.
    pub(crate) fn exec_push_try(
        &mut self,
        frame_idx: usize,
        catch_target: u32,
        catch_reg: u16,
        finally_target: u32,
    ) {
        let context = self.frames.get(frame_idx).and_then(|f| f.context());
        if let Some(f) = self.frames.extras_or_alloc(frame_idx) {
            let with_depth = f.with_stack.len();
            f.try_stack.push(TryHandler {
                catch_target,
                catch_reg,
                finally_target,
                with_depth,
                context,
            });
        }
    }

    /// Executes `OpCode::PopTry` on frame `frame_idx`.
    pub(crate) fn exec_pop_try(&mut self, frame_idx: usize) {
        if let Some(f) = self.frames.extras_mut(frame_idx) {
            f.try_stack.pop();
        }
    }

    /// Gives the top frame its closure's context when a direct call left it unset,
    /// so a direct `eval` sees the enclosing scope.
    #[cfg(feature = "jit")]
    pub(crate) fn ensure_top_frame_context(&mut self) {
        let Some(top) = self.frames.last() else {
            return;
        };
        if top.context().is_some() {
            return;
        }
        let context = top
            .callee
            .as_handle()
            .and_then(|h| self.heap.func(h))
            .and_then(|f| f.context());
        if let Some(top) = self.frames.last_mut() {
            top.set_context(context);
        }
    }

    /// Appends `v` to array `a`.
    pub(super) fn op_array_push(&mut self, a: JsValue, v: JsValue) -> EcmaResult<()> {
        if let Some(h) = a.as_handle() {
            self.heap.check_budget(crate::heap::VALUE_BYTES)?;
            self.heap.update_array_elems(h, |vec| vec.push(v));
        }
        Ok(())
    }

    /// Appends the elements produced by spreading `s` to array `a`.
    pub(super) fn op_array_spread(&mut self, a: JsValue, s: JsValue) -> EcmaResult<()> {
        self.ensure_iteration_guard();
        let array_default_iter = s
            .as_handle()
            .filter(|sh| sh.kind() == HeapKind::Array)
            .is_some_and(|sh| self.array_has_default_iterator(sh));
        if array_default_iter && let (Some(h), Some(sh)) = (a.as_handle(), s.as_handle()) {
            const STACK_SPREAD_CAP: usize = 16;
            let mut stack_buf = [JsValue::undefined(); STACK_SPREAD_CAP];
            let inline_len = match self.heap.array(sh) {
                Some(vec) if vec.len() <= STACK_SPREAD_CAP && !vec.iter().any(|v| v.is_empty()) => {
                    let len = vec.len();
                    stack_buf[..len].copy_from_slice(vec.as_slice());
                    Some(len)
                }
                _ => None,
            };
            if let Some(len) = inline_len {
                if len > 0 {
                    self.heap
                        .check_budget(len.saturating_mul(crate::heap::VALUE_BYTES))?;
                    self.heap
                        .update_array_elems(h, |vec| vec.extend_from_slice(&stack_buf[..len]));
                }
                return Ok(());
            }
        }
        let items = match s.as_handle() {
            Some(sh) => match sh.kind() {
                HeapKind::Array if array_default_iter => match self.heap.array(sh) {
                    Some(vec) if !vec.iter().any(|v| v.is_empty()) => vec.to_vec(),
                    Some(_) => crate::builtins::collect_iterable(self, s)?,
                    _ => Vec::new(),
                },
                HeapKind::Array => {
                    let iter = self.iterator_for(s, false, false)?;
                    let iter_h = if let Some(ih) =
                        iter.as_handle().filter(|h| h.kind() == HeapKind::Iterator)
                    {
                        ih
                    } else {
                        self.heap.alloc(crate::heap::HeapObject::Iterator(
                            crate::heap::JsIterator {
                                source: crate::heap::IteratorSource::Wrapped(iter),
                            },
                        ))?
                    };
                    let mut out = Vec::new();
                    let root_mark = self.save_roots();
                    self.push_root(JsValue::from_handle(iter_h));
                    loop {
                        match crate::builtins::next_iterator_value(self, iter_h) {
                            Ok(Some(v)) => {
                                self.push_root(v);
                                out.push(v);
                            }
                            Ok(None) => break,
                            Err(e) => {
                                self.restore_roots(root_mark);
                                return Err(e);
                            }
                        }
                    }
                    self.restore_roots(root_mark);
                    out
                }
                HeapKind::TypedArray => {
                    let len = match self.heap.typed_array(sh) {
                        Some(ta) => ta.length,
                        _ => 0,
                    };
                    let mut out = Vec::with_capacity(len);
                    for i in 0..len {
                        if let Some(v) = crate::builtins::typed_array_get_mut(&mut self.heap, sh, i)
                        {
                            out.push(v);
                        }
                    }
                    out
                }
                _ => crate::builtins::collect_iterable(self, s)?,
            },
            None => Vec::new(),
        };
        if let Some(h) = a.as_handle()
            && !items.is_empty()
        {
            self.heap
                .check_budget(items.len().saturating_mul(crate::heap::VALUE_BYTES))?;
            self.heap.update_array_elems(h, |vec| vec.extend(items));
        }
        Ok(())
    }

    /// Executes object spread `{ ...s }` into `d`.
    pub(super) fn op_object_spread(&mut self, d: JsValue, s: JsValue) -> EcmaResult<()> {
        let (Some(dh), Some(sh)) = (d.as_handle(), s.as_handle()) else {
            return Ok(());
        };
        let plain_pair = if dh != sh {
            match (self.heap.obj(sh), self.heap.obj(dh)) {
                (Some(src_o), Some(dst_o))
                    if !src_o.is_dict()
                        && src_o.shape().is_plain_public()
                        && !dst_o.frozen()
                        && dst_o.extensible()
                        && !dst_o.is_dict()
                        && dst_o.shape().is_plain() =>
                {
                    Some((src_o.shape(), src_o.slot_len()))
                }
                _ => None,
            }
        } else {
            None
        };
        let Some((src_shape, src_slot_len)) = plain_pair.filter(|&(_, len)| len as usize <= 8)
        else {
            return self.copy_data_properties(dh, s, &[]);
        };
        const STACK_OBJ_CAP: usize = 8;
        let mut stack_entries: [Option<(crate::atom::PropertyKey, JsValue)>; STACK_OBJ_CAP] =
            Default::default();
        let mut count = 0usize;
        let mut needs_ordered = false;
        {
            let keys = self.shapes.keys(src_shape);
            for (idx, k) in keys.iter().enumerate() {
                if idx >= src_slot_len as usize {
                    break;
                }
                let digit_start = match *k {
                    crate::atom::PropertyKey::String(a) => self
                        .shapes
                        .atoms
                        .str(a)
                        .as_bytes()
                        .first()
                        .is_some_and(u8::is_ascii_digit),
                    _ => true,
                };
                if digit_start {
                    needs_ordered = true;
                    break;
                }
                if let Some(v) = self.heap.get_object_slot(sh, idx as u32) {
                    stack_entries[count] = Some((*k, v));
                    count += 1;
                }
            }
        }
        if needs_ordered {
            return self.copy_data_properties(dh, s, &[]);
        }
        for (k, v) in stack_entries.iter().take(count).flatten() {
            let _ = self.heap.set_property_key(dh, *k, *v, &mut self.shapes)?;
        }
        Ok(())
    }

    /// Executes object rest, excluding the keys listed in `excl`.
    pub(super) fn op_object_rest(&mut self, s: JsValue, excl: JsValue) -> EcmaResult<JsValue> {
        let excluded: Vec<String> = match excl.as_handle().and_then(|h| self.heap.array(h)) {
            Some(vec) => vec.iter().map(|v| self.format_value(*v)).collect(),
            _ => Vec::new(),
        };
        let out_h: Handle = self.heap.alloc_object(self.object_proto)?;
        let out = JsValue::from_handle(out_h);
        if s.as_handle().is_some() {
            // Getters on `s` run user code, so the new object needs a root.
            self.with_temp_roots(&[out], |vm| vm.copy_data_properties(out_h, s, &excluded))?;
        }
        Ok(out)
    }

    /// Copies the elements of `a` from `start` into a new array.
    pub(super) fn op_array_slice(&mut self, a: JsValue, start: usize) -> EcmaResult<JsValue> {
        let slice = match a.as_handle().and_then(|h| self.heap.array(h)) {
            Some(vec) => vec[start.min(vec.len())..].to_vec(),
            _ => Vec::new(),
        };
        Ok(JsValue::from_handle(self.heap.alloc_array(slice)?))
    }

    /// ECMAScript `ToString` for template substitutions.
    pub(super) fn op_to_string(&mut self, val: JsValue) -> EcmaResult<JsValue> {
        let symbol_error =
            || EcmaError::TypeError("Cannot convert a Symbol value to a string".into());
        let prim = match val.as_handle().map(Handle::kind) {
            Some(HeapKind::String) => return Ok(val),
            Some(HeapKind::Symbol) => return Err(symbol_error()),
            Some(HeapKind::BigInt) | None => val,
            Some(_) => self.to_primitive_hint(val, "string")?,
        };
        match prim.as_handle().map(Handle::kind) {
            Some(HeapKind::String) => Ok(prim),
            Some(HeapKind::Symbol) => Err(symbol_error()),
            _ => {
                let s = self.format_value(prim);
                self.heap.alloc_string(s)
            }
        }
    }

    /// Executes `delete o[k]`, throwing in strict code when the delete fails.
    pub(super) fn op_delete_prop(
        &mut self,
        proto_id: u32,
        o: JsValue,
        k: JsValue,
    ) -> EcmaResult<JsValue> {
        let ok = self.delete_property(o, k)?;
        if !ok
            && self
                .protos
                .get(proto_id as usize)
                .is_some_and(|p| p.is_strict)
        {
            return Err(EcmaError::TypeError("Cannot delete property".into()));
        }
        Ok(JsValue::from_bool(ok))
    }

    /// Executes `key in obj`.
    pub(super) fn op_in(&mut self, key: JsValue, obj: JsValue) -> EcmaResult<JsValue> {
        let has = if let Some(h) = obj.as_handle()
            && h.kind() == HeapKind::Proxy
        {
            crate::builtins::proxy_has(self, h, key)?
        } else {
            self.exec_in(key, obj)?
        };
        Ok(JsValue::from_bool(has))
    }

    /// Converts both operands to numeric primitives (`Number` or `BigInt`).
    pub(super) fn numeric_pair(
        &mut self,
        va: JsValue,
        vb: JsValue,
    ) -> EcmaResult<(JsValue, JsValue)> {
        if va
            .as_handle()
            .is_some_and(|h| h.kind() == crate::value::HeapKind::BigInt)
            && vb
                .as_handle()
                .is_some_and(|h| h.kind() == crate::value::HeapKind::BigInt)
        {
            return Ok((va, vb));
        }
        let lnum = if va.is_number() {
            va
        } else {
            self.with_temp_roots(&[vb], |vm| vm.to_numeric_checked(va))?
        };
        let rnum = if vb.is_number() {
            vb
        } else {
            self.with_temp_roots(&[lnum], |vm| vm.to_numeric_checked(vb))?
        };
        Ok((lnum, rnum))
    }

    /// Executes `a ** b`.
    pub(super) fn op_pow(&mut self, a: JsValue, b: JsValue) -> EcmaResult<JsValue> {
        let (lnum, rnum) = self.numeric_pair(a, b)?;
        match (self.heap.as_js_bigint(lnum), self.heap.as_js_bigint(rnum)) {
            (Some(ba), Some(bb)) => {
                let res = ba
                    .pow(&bb)
                    .map_err(|msg| EcmaError::RangeError(msg.into()))?;
                self.heap.alloc_js_bigint(res)
            }
            (Some(_), None) | (None, Some(_)) => Err(EcmaError::TypeError(
                "Cannot mix BigInt and other types".into(),
            )),
            (None, None) => {
                let res = js_pow(self.to_number(lnum), self.to_number(rnum));
                Ok(Self::number_to_value(res))
            }
        }
    }

    /// Records `val` as the pending exception and returns the matching error.
    pub(super) fn op_throw(&mut self, val: JsValue) -> EcmaError {
        self.pending_exception = Some(val);
        let msg = crate::builtins::format_error_object(self, val)
            .unwrap_or_else(|| self.format_value(val));
        EcmaError::Thrown(msg)
    }

    /// Returns the `TypeError` carrying the message at constant `msg_idx`.
    pub(super) fn op_throw_type_error(&mut self, proto_id: u32, msg_idx: u16) -> EcmaError {
        let msg = self
            .read_const_str_arc(proto_id, msg_idx)
            .as_deref()
            .unwrap_or("")
            .to_owned();
        EcmaError::TypeError(msg)
    }

    /// Returns the array of enumerable keys of `o`.
    pub(super) fn op_object_keys(&mut self, o: JsValue) -> EcmaResult<JsValue> {
        let keys = if let Some(h) = o.as_handle()
            && h.kind() == HeapKind::Proxy
        {
            crate::builtins::proxy_enumerable_own_keys(self, h)?
        } else {
            self.for_in_keys(o)?
        };
        let mut vals = Vec::with_capacity(keys.len());
        for k in keys {
            vals.push(self.heap.alloc_string(k)?);
        }
        Ok(JsValue::from_handle(self.heap.alloc_array(vals)?))
    }

    /// Exact integer limit representable losslessly in an IEEE-754 `f64` register.
    const MAX_EXACT_EPOCH: u64 = 1u64 << 53;

    /// Records `(shape, proto_epoch)` into `regs[snap..=snap+1]` for fast-path `for..in` checks.
    pub(super) fn record_for_in_snapshot(&mut self, frame_idx: usize, snap: u16, obj: JsValue) {
        let proto_epoch = self.proto_epoch;
        if proto_epoch <= Self::MAX_EXACT_EPOCH
            && let Some(obj_h) = obj.as_handle()
            && obj_h.kind() == HeapKind::Object
            && let Some(shape) = self
                .heap
                .obj(obj_h)
                .filter(|o| !o.is_dict())
                .map(|o| o.shape())
        {
            self.write_reg(frame_idx, snap, JsValue::from_int(shape.0 as i32));
            self.write_reg(frame_idx, snap + 1, JsValue::from_f64(proto_epoch as f64));
            return;
        }
        self.write_reg(frame_idx, snap, JsValue::undefined());
        self.write_reg(frame_idx, snap + 1, JsValue::undefined());
    }

    /// Fast-path `for..in` existence check using the snapshot in `regs[snap..=snap+1]`.
    pub(super) fn op_for_in_has_key_cached(
        &mut self,
        frame_idx: usize,
        snap: u16,
        obj: JsValue,
        key: JsValue,
    ) -> bool {
        if self.proto_epoch <= Self::MAX_EXACT_EPOCH
            && let Some(shape_i32) = self.read_reg(frame_idx, snap).as_int()
            && let Some(epoch_f) = self.read_reg(frame_idx, snap + 1).as_f64()
            && epoch_f.to_bits() == (self.proto_epoch as f64).to_bits()
            && let Some(obj_h) = obj.as_handle()
            && obj_h.kind() == HeapKind::Object
            && self
                .heap
                .obj(obj_h)
                .is_some_and(|ob| !ob.is_dict() && ob.shape().0 == shape_i32 as u32)
        {
            return true;
        }
        self.op_for_in_has_key(obj, key)
    }

    /// Checks whether string `key` still exists on `obj` or its prototype chain.
    pub(super) fn op_for_in_has_key(&mut self, obj: JsValue, key: JsValue) -> bool {
        let Some(key_str) = self.heap.as_str(key).map(|s| s.into_owned()) else {
            return false;
        };
        if obj.is_nullish() {
            return false;
        }
        if let Some(h) = obj.as_handle() {
            return match h.kind() {
                HeapKind::Proxy => true,
                HeapKind::String => {
                    if let Ok(idx) = key_str.parse::<usize>()
                        && let Some((s, is_ascii)) = self.heap.flatten_string_info(h)
                    {
                        let len = if is_ascii {
                            s.len()
                        } else {
                            s.encode_utf16().count()
                        };
                        if idx < len {
                            return true;
                        }
                    }
                    self.has_property_str(obj, &key_str)
                }
                _ => self.has_property_str(obj, &key_str),
            };
        }
        let proto = if obj.is_number() {
            self.number_proto
        } else if obj.as_bool().is_some() {
            self.bool_proto
        } else {
            None
        };
        proto.is_some_and(|p| self.has_property_str(JsValue::from_handle(p), &key_str))
    }

    /// Allocates the `RegExp` of a literal.
    pub(super) fn op_new_regexp(
        &mut self,
        proto_id: u32,
        pattern_idx: u16,
        flags_idx: u16,
    ) -> EcmaResult<JsValue> {
        let pattern = self.read_const_str_arc(proto_id, pattern_idx);
        let flags = self.read_const_str_arc(proto_id, flags_idx);
        crate::builtins::alloc_regexp(
            self,
            pattern.as_deref().unwrap_or(""),
            flags.as_deref().unwrap_or(""),
        )
    }

    /// Executes `#name in obj` through the inline cache at `(proto_id, ic_idx)`.
    ///
    /// The cache stores slot `u32::MAX` for a shape that lacks the member.
    pub(crate) fn op_has_private(
        &mut self,
        proto_id: u32,
        obj: JsValue,
        name_idx: u16,
        ic_idx: u16,
    ) -> EcmaResult<JsValue> {
        if !Self::is_js_object(obj) {
            return Err(EcmaError::TypeError(
                "Cannot use 'in' operator to search for a private member in a non-object".into(),
            ));
        }
        let shape = self
            .private_bag_peek(obj)
            .and_then(|bag| self.heap.obj(bag))
            .filter(|o| !o.is_dict())
            .map(|o| o.shape());
        if let Some(shape) = shape
            && let Some(slot) = self
                .protos
                .get_mut(proto_id as usize)
                .and_then(|p| p.ics.get_mut(ic_idx as usize))
                .and_then(|ic| ic.lookup(shape))
        {
            self.stats.ic_hits += 1;
            return Ok(JsValue::from_bool(slot != u32::MAX));
        }
        let key = self.const_private_key(proto_id, name_idx);
        let has = self.exec_has_private(obj, key);
        if let Some(shape) = shape {
            let slot = if has {
                self.shapes.find(shape, key).map_or(0, |(slot, _)| slot)
            } else {
                u32::MAX
            };
            if let Some(proto) = self.protos.get_mut(proto_id as usize)
                && proto
                    .ics
                    .get_mut(ic_idx as usize)
                    .is_some_and(|ic| ic.record(shape, slot))
            {
                proto.ic_epoch = proto.ic_epoch.wrapping_add(1);
            }
        }
        Ok(JsValue::from_bool(has))
    }
}

/// ECMAScript `Number::exponentiate(base, exp)` (`**` and `Math.pow`).
pub(crate) fn js_pow(base: f64, exp: f64) -> f64 {
    if exp.is_nan() || (exp.is_infinite() && base.abs() == 1.0) {
        f64::NAN
    } else {
        base.powf(exp)
    }
}
