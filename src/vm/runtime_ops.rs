//! Opcode bodies shared by the interpreter and the JIT runtime helpers.
//!
//! Each function takes operand values and returns the result value. None of
//! them reads or writes a register or needs a call frame of its own.

use super::state::{TryHandler, Vm};
use crate::bytecode::OpCode;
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
            RuntimeOp::In => return self.op_in_unified(a, b),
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
            RuntimeOp::ForInHasKey => return Ok(JsValue::from_bool(self.op_for_in_has_key(a, b)?)),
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
        let array_fast = s
            .as_handle()
            .filter(|sh| sh.kind() == HeapKind::Array)
            .is_some_and(|sh| self.can_fast_iterate_array(sh));
        if array_fast && let (Some(h), Some(sh)) = (a.as_handle(), s.as_handle()) {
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
                HeapKind::Array if array_fast => match self.heap.array(sh) {
                    Some(vec) if !vec.iter().any(|v| v.is_empty()) => vec.to_vec(),
                    Some(_) => crate::builtins::collect_iterable(self, s)?,
                    _ => Vec::new(),
                },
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
            None => crate::builtins::collect_iterable(self, s)?,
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
        let plain_pair =
            if dh != sh && !self.heap.is_host_collection(sh) && !self.heap.is_host_collection(dh) {
                match (self.heap.obj(sh), self.heap.obj(dh)) {
                    (Some(src_o), Some(dst_o))
                        if !src_o.is_dict()
                            && src_o.shape().is_plain_public()
                            && !dst_o.frozen()
                            && dst_o.extensible()
                            && !dst_o.is_dict()
                            && dst_o.shape().is_plain() =>
                    {
                        Some((dst_o.shape(), src_o.shape(), src_o.slot_len()))
                    }
                    _ => None,
                }
            } else {
                None
            };
        let Some((dst_shape, src_shape, src_slot_len)) = plain_pair else {
            return self.copy_data_properties(dh, s, &[]);
        };
        // Fast path 1: spreading into an empty root-shaped object copies slots verbatim.
        if dst_shape == crate::shape::ShapeId::ROOT {
            let keys = self.shapes.keys(src_shape);
            let all_non_digit = keys.iter().take(src_slot_len as usize).all(|k| match *k {
                crate::atom::PropertyKey::String(a) => !self
                    .shapes
                    .atoms
                    .str(a)
                    .as_bytes()
                    .first()
                    .is_some_and(u8::is_ascii_digit),
                _ => false,
            });
            if all_non_digit && keys.len() >= src_slot_len as usize {
                return self
                    .heap
                    .copy_object_slots_with_shape(dh, sh, src_shape, None);
            }
            return self.copy_data_properties(dh, s, &[]);
        }
        // Fast path 2: cached (dst_shape, src_shape) transition and copy plan.
        if src_slot_len as usize > 16 {
            return self.copy_data_properties(dh, s, &[]);
        }
        if let Some(plan) = self.spread_plan_cache.get(&(dst_shape, src_shape)).cloned() {
            return self.heap.copy_object_slots_with_shape(
                dh,
                sh,
                plan.result_shape,
                Some(&plan.copies),
            );
        }
        let mut src_keys: [Option<crate::atom::PropertyKey>; 16] = [None; 16];
        let mut key_count = 0usize;
        let mut needs_ordered = false;
        {
            let keys = self.shapes.keys(src_shape);
            for k in keys.iter().take(src_slot_len as usize) {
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
                src_keys[key_count] = Some(*k);
                key_count += 1;
            }
        }
        if needs_ordered {
            return self.copy_data_properties(dh, s, &[]);
        }
        let mut cur_shape = dst_shape;
        let mut copies: Vec<(u16, u16)> = Vec::with_capacity(key_count);
        for (src_slot, key_opt) in src_keys.iter().take(key_count).enumerate() {
            let Some(key) = *key_opt else {
                continue;
            };
            if let Some((existing_slot, existing_attrs)) = self.shapes.find(cur_shape, key) {
                if existing_attrs.is_accessor() || !existing_attrs.writable() {
                    return self.copy_data_properties(dh, s, &[]);
                }
                copies.push((existing_slot as u16, src_slot as u16));
            } else {
                let (next_shape, new_slot, _) = self.shapes.try_transition_key(
                    cur_shape,
                    key,
                    crate::shape::SlotAttrs::DEFAULT,
                )?;
                cur_shape = next_shape;
                copies.push((new_slot as u16, src_slot as u16));
            }
        }
        let copies_box = copies.into_boxed_slice();
        let res = self
            .heap
            .copy_object_slots_with_shape(dh, sh, cur_shape, Some(&copies_box));
        self.spread_plan_cache.insert(
            (dst_shape, src_shape),
            super::state::SpreadPlan {
                result_shape: cur_shape,
                copies: copies_box,
            },
        );
        res
    }

    /// Executes object rest, excluding the keys listed in `excl`.
    pub(super) fn op_object_rest(&mut self, s: JsValue, excl: JsValue) -> EcmaResult<JsValue> {
        let excluded: Vec<String> = match excl.as_handle().and_then(|h| self.heap.array(h)) {
            Some(vec) => vec
                .iter()
                .map(|v| self.to_property_key(*v).into_owned())
                .collect(),
            _ => Vec::new(),
        };
        let out_h: Handle = self.heap.alloc_object(self.cur_realm.object_proto)?;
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
            let prop = self.format_value(k);
            let tag = match o.as_handle().map(|h| h.kind()) {
                Some(crate::value::HeapKind::Array) => "#<Array>",
                _ => "#<Object>",
            };
            return Err(EcmaError::TypeError(format!(
                "Cannot delete property '{prop}' of {tag}"
            )));
        }
        Ok(JsValue::from_bool(ok))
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
                "Cannot mix BigInt and other types, use explicit conversions".into(),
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
    #[cfg(feature = "jit")]
    pub(super) fn op_throw_type_error(&mut self, proto_id: u32, msg_idx: u16) -> EcmaError {
        let frame_idx = self.frames.len().saturating_sub(1);
        self.exec_throw_type_error(frame_idx, proto_id, msg_idx)
    }

    /// Returns `true` when `proto` and its entire prototype chain contain no proxies
    /// and no enumerable non-symbol, non-private keys (zero heap allocation).
    pub(crate) fn proto_chain_has_no_enum_keys(&self, proto: Option<Handle>) -> bool {
        let Some(start) = proto else {
            return true;
        };
        let is_object_proto = self.cur_realm.object_proto == Some(start);
        let op_ver = if is_object_proto {
            self.proto_cells.get(&start).map(|n| n.cell.version())
        } else {
            None
        };
        if let Some(ver) = op_ver {
            let (cached_ver, cached_clean) = self.cur_realm.for_in_object_proto_clean.get();
            if cached_ver == ver {
                return cached_clean;
            }
        }
        let mut cur = Some(start);
        let mut clean = true;
        let mut depth = 0usize;
        while let Some(h) = cur {
            if depth >= 64 {
                clean = false;
                break;
            }
            depth += 1;
            if h.kind() != HeapKind::Object {
                clean = false;
                break;
            }
            let Some(obj) = self.heap.obj(h) else {
                clean = false;
                break;
            };
            if let Some(dict) = obj.dict() {
                if dict.iter().any(|(k, _, desc)| {
                    desc.is_none_or(|d| d.attrs.enumerable)
                        && matches!(
                            k,
                            crate::atom::PropertyKey::Index(_)
                                | crate::atom::PropertyKey::String(_)
                        )
                }) {
                    clean = false;
                    break;
                }
            } else if self.shapes.has_enum_keys(obj.shape()) {
                clean = false;
                break;
            }
            cur = obj.proto();
        }
        if let Some(ver) = op_ver {
            self.cur_realm.for_in_object_proto_clean.set((ver, clean));
        }
        clean
    }

    /// Returns the array of enumerable keys of `o`.
    pub(super) fn op_object_keys(&mut self, o: JsValue) -> EcmaResult<JsValue> {
        if let Some(h) = o.as_handle()
            && h.kind() == HeapKind::Object
            && !self.heap.is_host_collection(h)
            && let Some((shape, proto)) = self
                .heap
                .obj(h)
                .filter(|obj| !obj.is_dict())
                .map(|obj| (obj.shape(), obj.proto()))
            && self.proto_chain_has_no_enum_keys(proto)
        {
            let cacheable =
                proto == self.object_proto() && shape.0 <= crate::shape::ShapeId::INDEX_MASK;
            if cacheable
                && let Some(&cached) = self.shape_enum_arrays.get(shape.0 as usize)
                && cached != 0
            {
                return Ok(JsValue::from_bits(cached));
            }
            let keys = self.shapes.enum_keys_arc(shape);
            let mut vals = self.heap.take_reusable_array_vec(keys.len());
            for &k in keys.iter() {
                vals.push(self.get_or_alloc_atom_str(k)?);
            }
            let arr = JsValue::from_handle(self.heap.alloc_array(vals)?);
            if cacheable {
                let idx = shape.0 as usize;
                if self.shape_enum_arrays.len() <= idx {
                    self.shape_enum_arrays.resize(idx + 1, 0);
                }
                if self.shape_enum_arrays[idx] == 0 {
                    self.shape_enum_array_indices.push(shape.0);
                }
                self.shape_enum_arrays[idx] = arr.to_bits();
                #[cfg(feature = "jit")]
                {
                    self.sync_jit_ctx_for_in_cache();
                    for &k in keys.iter() {
                        if let crate::atom::PropertyKey::String(atom) = k
                            && let Some((slot, attrs)) = self.shapes.find(shape, k)
                            && !attrs.is_accessor()
                        {
                            self.record_mega_prop_own(shape, atom, slot, true);
                        }
                    }
                }
            }
            return Ok(arr);
        }
        let keys = self.for_in_keys(o)?;
        let mut vals = self.heap.take_reusable_array_vec(keys.len());
        for k in keys {
            vals.push(self.heap.alloc_string_from_key(&k)?);
        }
        Ok(JsValue::from_handle(self.heap.alloc_array(vals)?))
    }

    /// Maximum prototype handle index packed into the 24-bit upper field of `regs[snap + 1]`.
    const FOR_IN_MAX_PROTO_IDX: u32 = 0x00FF_FFFE;
    /// Sentinel 24-bit prototype field representing `null` (`None`) prototype.
    const FOR_IN_NO_PROTO: u64 = 0x00FF_FFFF;
    /// Maximum `for_in_proto_ver` packed into the 28-bit lower field of `regs[snap + 1]`.
    const FOR_IN_MAX_VER: u32 = 0x0FFF_FFFF;

    /// Records `(shape, (proto_idx << 28) | for_in_proto_ver)` into `regs[snap..=snap+1]`
    /// for fast-path `for..in` checks. Total packed width is 52 bits (exact in `f64`).
    pub(super) fn record_for_in_snapshot(&mut self, frame_idx: usize, snap: u16, obj: JsValue) {
        let ver = self.cur_realm.for_in_proto_ver;
        if let Some(obj_h) = obj.as_handle()
            && obj_h.kind() == HeapKind::Object
            && !self.heap.is_host_collection(obj_h)
            && let Some((shape, proto)) = self
                .heap
                .obj(obj_h)
                .filter(|o| !o.is_dict())
                .map(|o| (o.shape(), o.proto()))
        {
            let packed = match proto {
                None => Self::FOR_IN_NO_PROTO << 28,
                Some(p)
                    if p.index() <= Self::FOR_IN_MAX_PROTO_IDX && ver <= Self::FOR_IN_MAX_VER =>
                {
                    ((p.index() as u64) << 28) | (ver as u64)
                }
                Some(_) => {
                    self.write_reg(frame_idx, snap, JsValue::undefined());
                    self.write_reg(frame_idx, snap + 1, JsValue::undefined());
                    return;
                }
            };
            self.write_reg(frame_idx, snap, JsValue::from_int(shape.0 as i32));
            self.write_reg(frame_idx, snap + 1, JsValue::from_f64(packed as f64));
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
    ) -> EcmaResult<bool> {
        if let Some(shape_i32) = self.read_reg(frame_idx, snap).as_int()
            && let Some(packed_f) = self.read_reg(frame_idx, snap + 1).as_f64()
            && let Some(obj_h) = obj.as_handle()
            && obj_h.kind() == HeapKind::Object
            && let Some(ob) = self.heap.obj(obj_h)
            && !ob.is_dict()
            && ob.shape().0 == shape_i32 as u32
        {
            let ver = self.cur_realm.for_in_proto_ver;
            let expected_packed = match ob.proto() {
                None => Self::FOR_IN_NO_PROTO << 28,
                Some(p)
                    if p.index() <= Self::FOR_IN_MAX_PROTO_IDX && ver <= Self::FOR_IN_MAX_VER =>
                {
                    ((p.index() as u64) << 28) | (ver as u64)
                }
                Some(_) => return self.op_for_in_has_key(obj, key),
            };
            if packed_f.to_bits() == (expected_packed as f64).to_bits() {
                return Ok(true);
            }
        }
        self.op_for_in_has_key(obj, key)
    }

    /// Checks whether `key_str` is still present and enumerable on `proxy_h` or its
    /// prototype chain during `for..in` enumeration (ES262 `EnumerateObjectProperties`).
    fn proxy_for_in_has_key(&mut self, proxy_h: Handle, key_str: &str) -> EcmaResult<bool> {
        let mut cur = Some(proxy_h);
        for depth in 0..64 {
            let Some(h) = cur else {
                return Ok(false);
            };
            if h.kind() == HeapKind::Proxy {
                let iter_mark = self.save_roots();
                self.push_root(JsValue::from_handle(h));
                let key_val = match self.heap.alloc_string_from_key(key_str) {
                    Ok(v) => v,
                    Err(e) => {
                        self.restore_roots(iter_mark);
                        return Err(e);
                    }
                };
                self.push_root(key_val);
                let desc = match crate::builtins::proxy_get_own_descriptor(self, h, key_val) {
                    Ok(d) => d,
                    Err(e) => {
                        self.restore_roots(iter_mark);
                        return Err(e);
                    }
                };
                if !desc.is_undefined() {
                    self.push_root(desc);
                    let is_enum = match self.get_property(desc, "enumerable") {
                        Ok(v) => self.is_truthy(v),
                        Err(e) => {
                            self.restore_roots(iter_mark);
                            return Err(e);
                        }
                    };
                    self.restore_roots(iter_mark);
                    return Ok(is_enum);
                }
                let next = match self.proxy_proto_for_for_in(h, depth) {
                    Ok(n) => n,
                    Err(e) => {
                        self.restore_roots(iter_mark);
                        return Err(e);
                    }
                };
                self.restore_roots(iter_mark);
                cur = next;
            } else {
                return Ok(self.has_property_str_unified(JsValue::from_handle(h), key_str));
            }
        }
        Ok(false)
    }

    /// Checks whether string `key` still exists on `obj` or its prototype chain.
    pub(super) fn op_for_in_has_key(&mut self, obj: JsValue, key: JsValue) -> EcmaResult<bool> {
        if obj.is_nullish() {
            return Ok(false);
        }
        let str_len = obj
            .as_handle()
            .filter(|h| h.kind() == HeapKind::String)
            .and_then(|h| {
                self.heap.flatten_string_info(h).map(|(s, is_ascii)| {
                    if is_ascii {
                        s.len()
                    } else {
                        s.encode_utf16().count()
                    }
                })
            });
        let Some(key_str) = self.heap.as_str(key) else {
            return Ok(false);
        };
        if let Some(h) = obj.as_handle() {
            return match h.kind() {
                HeapKind::Proxy => {
                    let small = crate::vm::ops::SmallKeyName::from_str(key_str.as_ref());
                    drop(key_str);
                    self.proxy_for_in_has_key(h, small.as_str())
                }
                HeapKind::String => {
                    if let Some(len) = str_len
                        && let Ok(idx) = key_str.parse::<usize>()
                        && idx < len
                    {
                        return Ok(true);
                    }
                    Ok(self.has_property_str_unified(obj, &key_str))
                }
                _ if self.heap.is_host_collection(h) => {
                    let small = crate::vm::ops::SmallKeyName::from_str(key_str.as_ref());
                    drop(key_str);
                    match self.host_collection_has_prop_checked(h, small.as_str()) {
                        Ok(Some(has)) => Ok(has),
                        Ok(None) => Ok(self.has_property_str_unified(obj, small.as_str())),
                        Err(_) => Ok(false),
                    }
                }
                _ => Ok(self.has_property_str_unified(obj, &key_str)),
            };
        }
        let proto = if obj.is_number() {
            self.cur_realm.number_proto
        } else if obj.as_bool().is_some() {
            self.cur_realm.bool_proto
        } else {
            None
        };
        Ok(proto.is_some_and(|p| self.has_property_str_unified(JsValue::from_handle(p), &key_str)))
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
            let key = self.const_private_key(proto_id, name_idx);
            let display = if self.shapes.key_name(key).starts_with("\0brand_") {
                self.find_has_private_display_name(proto_id)
            } else {
                None
            };
            let key_name = self.shapes.key_name(key);
            let display = display
                .as_deref()
                .unwrap_or_else(|| crate::bytecode::display_private_name(&key_name));
            let target_s = self.format_value(obj);
            return Err(EcmaError::TypeError(format!(
                "Cannot use 'in' operator to search for '{display}' in {target_s}"
            )));
        }
        let shape = self
            .private_bag_peek(obj)
            .and_then(|bag| self.heap.obj(bag))
            .filter(|o| !o.is_dict())
            .map(|o| o.shape());
        if let Some(shape) = shape
            && let Some(slot) = self
                .protos
                .get(proto_id as usize)
                .and_then(|p| p.ic_slot(ic_idx as usize))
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
            let ext_delta = if let Some(proto) = self.protos.get_mut(proto_id as usize)
                && let Some(ic) = proto.ic_slot_mut(ic_idx as usize)
            {
                let (changed, delta) = ic.record_with_delta(shape, slot);
                if changed {
                    proto.ic_epoch = proto.ic_epoch.wrapping_add(1);
                }
                delta
            } else {
                0
            };
            if ext_delta > 0 {
                self.add_proto_external_bytes(proto_id as usize, ext_delta);
            }
        }
        Ok(JsValue::from_bool(has))
    }

    #[cold]
    #[inline(never)]
    fn find_has_private_display_name(&self, proto_id: u32) -> Option<String> {
        let frame = self.frames.last()?;
        let proto = self.protos.get(proto_id as usize)?;
        let jump_pc = frame.ip;
        let OpCode::JumpIfFalse { target, .. } = proto.code.get(jump_pc)? else {
            return None;
        };
        let end_pc = (*target as usize).checked_sub(1)?;
        let OpCode::HasPrivate { name_idx, .. } = proto.code.get(end_pc)? else {
            return None;
        };
        let raw = self.read_const_str_arc(proto_id, *name_idx)?;
        Some(crate::bytecode::display_private_name(&raw).to_owned())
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
