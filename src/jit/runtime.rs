//! Runtime context and `extern "C"` helper trampolines invoked by Cranelift JIT code.

#![allow(unsafe_code)]

use std::slice;

use crate::error::EcmaError;
use crate::heap::{FastSlotMeta, HeapObject};
use crate::value::{HeapKind, JsValue};
use crate::vm::{GlobalIcEntry, Vm};

/// Execution context passed as the sole argument to every Cranelift-compiled entry point.
#[repr(C)]
pub struct JitContext {
    /// Active VM pointer, valid for the duration of the native call.
    pub vm: *mut Vm,
    /// Active call-frame index inside `Vm::frames`.
    pub frame_idx: usize,
    /// Prototype ID of the executing bytecode function.
    pub proto_id: u32,
    /// Set to `1` by a trampoline when `pending_error` has been populated.
    pub has_error: i32,
    /// Pointer to the contiguous register buffer holding raw NaN-boxed `JsValue` bits.
    pub regs_ptr: *mut u64,
    /// Number of entries in `regs_ptr`.
    pub reg_count: usize,
    /// Remaining cooperative fuel budget.
    pub fuel: u64,
    /// Return value bit pattern written before returning `JIT_STATUS_OK_VALUE`.
    pub out_bits: u64,
    /// Bytecode PC at which the interpreter resumes on deopt, error, or fuel exhaustion.
    pub resume_pc: u32,
    /// Pointer to the static table of `extern "C"` VM runtime helper trampolines.
    pub helpers: *const JitHelpers,
    /// Active call frame's `this` binding encoded as raw NaN-boxed `JsValue` bits.
    pub this_bits: u64,
    /// Base pointer to the heap's parallel [`FastSlotMeta`] side-table.
    pub fast_meta_ptr: *const FastSlotMeta,
    /// Number of entries in `fast_meta_ptr`.
    pub fast_meta_len: usize,
    /// Pointer to `Vm::global_epoch`.
    pub global_epoch_ptr: *const u64,
    /// Base pointer to `Vm::proto_global_ic[proto_id]`.
    pub global_ics_ptr: *const GlobalIcEntry,
    /// Number of entries in `global_ics_ptr`.
    pub global_ics_len: usize,
    /// Number of native inline-cache hits accumulated during this JIT execution.
    pub ic_hits: u64,
    /// Pending ECMAScript error produced by a runtime trampoline.
    pub pending_error: Option<EcmaError>,
}

/// Function-pointer table of `extern "C"` helpers called from Cranelift-generated code.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct JitHelpers {
    /// IEEE-754 floating-point remainder (`a % b`).
    pub float_mod: extern "C" fn(f64, f64) -> f64,
    /// Reads a global variable by constant-pool name index.
    pub get_global: extern "C" fn(*mut JitContext, u32) -> u64,
    /// Writes a global variable by constant-pool name index.
    pub set_global: extern "C" fn(*mut JitContext, u32, u64) -> i32,
    /// Reads a named property via `Vm::get_prop_ic`.
    pub get_prop: extern "C" fn(*mut JitContext, u64, u32, u32) -> u64,
    /// Writes a named property via `Vm::set_prop_ic`.
    pub set_prop: extern "C" fn(*mut JitContext, u64, u32, u64, u32) -> i32,
    /// Reads a computed property via `Vm::get_index`.
    pub get_index: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Writes a computed property via `Vm::set_index`.
    pub set_index: extern "C" fn(*mut JitContext, u64, u64, u64) -> i32,
    /// Invokes a JS or native callable via `Vm::call_value`.
    pub call: extern "C" fn(*mut JitContext, u64, u64, *const u64, u32) -> u64,
    /// Reads a local register (dereferencing any boxed upvalue cell).
    pub get_boxed: extern "C" fn(*mut JitContext, u32) -> u64,
    /// Writes a local register (updating any boxed upvalue cell and frame slot).
    pub set_boxed: extern "C" fn(*mut JitContext, u32, u64) -> i32,
    /// Reads a captured upvalue by index.
    pub get_upvalue: extern "C" fn(*mut JitContext, u32) -> u64,
    /// Writes a captured upvalue by index.
    pub set_upvalue: extern "C" fn(*mut JitContext, u32, u64) -> i32,
    /// Ensures a local register is backed by a heap upvalue cell.
    pub box_local: extern "C" fn(*mut JitContext, u32) -> i32,
    /// Reads the active call frame's `this` binding.
    pub load_this: extern "C" fn(*mut JitContext) -> u64,
    /// Allocates and returns a string constant from `proto.constants[idx]`.
    pub load_const_str: extern "C" fn(*mut JitContext, u32) -> u64,
    /// Evaluates ECMAScript `typeof` on a value.
    pub typeof_val: extern "C" fn(*mut JitContext, u64) -> u64,
    /// Allocates an empty ordinary object.
    pub new_object: extern "C" fn(*mut JitContext) -> u64,
    /// Allocates an array from `count` contiguous NaN-boxed elements at `elems_ptr`.
    pub new_array: extern "C" fn(*mut JitContext, *const u64, u32) -> u64,
    /// Evaluates non-numeric ECMAScript `+` (string concatenation, BigInt, coercion).
    pub add_slow: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Executes a single bytecode instruction at `pc` via `Vm::exec_one`.
    pub exec_single_op: extern "C" fn(*mut JitContext, u32) -> i32,
}

/// Shared immutable table of default VM runtime trampolines.
pub static DEFAULT_JIT_HELPERS: JitHelpers = JitHelpers {
    float_mod: jit_float_mod,
    get_global: jit_get_global,
    set_global: jit_set_global,
    get_prop: jit_get_prop,
    set_prop: jit_set_prop,
    get_index: jit_get_index,
    set_index: jit_set_index,
    call: jit_call,
    get_boxed: jit_get_boxed,
    set_boxed: jit_set_boxed,
    get_upvalue: jit_get_upvalue,
    set_upvalue: jit_set_upvalue,
    box_local: jit_box_local,
    load_this: jit_load_this,
    load_const_str: jit_load_const_str,
    typeof_val: jit_typeof_val,
    new_object: jit_new_object,
    new_array: jit_new_array,
    add_slow: jit_add_slow,
    exec_single_op: jit_exec_single_op,
};

#[inline]
fn record_error(ctx: *mut JitContext, err: EcmaError) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `ctx` points to a valid, exclusively accessed `JitContext`.
    unsafe {
        (*ctx).pending_error = Some(err);
        (*ctx).has_error = 1;
    }
}

#[inline]
fn with_ctx_vm<R>(
    ctx: *mut JitContext,
    default: R,
    f: impl FnOnce(&mut Vm, usize, u32) -> Result<R, EcmaError>,
) -> R {
    if ctx.is_null() {
        return default;
    }
    // SAFETY: `ctx` and `(*ctx).vm` remain live and exclusively owned for the duration of
    // this synchronous trampoline call. No references outlive this closure.
    let (vm_ptr, frame_idx, proto_id) = unsafe { ((*ctx).vm, (*ctx).frame_idx, (*ctx).proto_id) };
    if vm_ptr.is_null() {
        return default;
    }
    // SAFETY: `vm_ptr` is exclusively borrowed for this call frame; the JIT holds only raw
    // `*mut JitContext` and never aliases `Vm`.
    let vm = unsafe { &mut *vm_ptr };
    match f(vm, frame_idx, proto_id) {
        Ok(v) => v,
        Err(err) => {
            record_error(ctx, err);
            default
        }
    }
}

#[inline]
fn with_ctx_vm_rooted<R>(
    ctx: *mut JitContext,
    default: R,
    f: impl FnOnce(&mut Vm, usize, u32) -> Result<R, EcmaError>,
) -> R {
    if ctx.is_null() {
        return default;
    }
    // SAFETY: `ctx` and its fields remain live and exclusively owned for the duration of
    // this synchronous trampoline call. `regs_ptr` aliases `vm.frames[frame_idx].regs`,
    // which is already traced by `Vm::collect_garbage`.
    let (vm_ptr, frame_idx, proto_id) = unsafe { ((*ctx).vm, (*ctx).frame_idx, (*ctx).proto_id) };
    if vm_ptr.is_null() {
        return default;
    }
    // SAFETY: `vm_ptr` is exclusively borrowed for this call frame; the JIT holds only raw
    // `*mut JitContext` and never aliases `Vm`.
    let vm = unsafe { &mut *vm_ptr };
    let res = f(vm, frame_idx, proto_id);
    let (fm_ptr, fm_len) = vm.heap.fast_meta_raw();
    let (gic_ptr, gic_len) = vm.global_ic_raw(proto_id);
    // SAFETY: `ctx` remains valid and exclusively accessed for this trampoline call.
    unsafe {
        (*ctx).fast_meta_ptr = fm_ptr;
        (*ctx).fast_meta_len = fm_len;
        (*ctx).global_ics_ptr = gic_ptr;
        (*ctx).global_ics_len = gic_len;
    }
    match res {
        Ok(v) => v,
        Err(err) => {
            record_error(ctx, err);
            default
        }
    }
}

/// Computes IEEE-754 floating-point remainder `a % b`.
pub extern "C" fn jit_float_mod(a: f64, b: f64) -> f64 {
    a % b
}

/// Reads a global binding by constant-pool index `name_idx`, populating `proto_global_ic`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_get_global(ctx: *mut JitContext, name_idx: u32) -> u64 {
    with_ctx_vm(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, _frame_idx, proto_id| {
            let p_idx = proto_id as usize;
            let n_idx = name_idx as usize;
            let epoch = vm.global_epoch;
            let name = vm.read_const_string(proto_id, name_idx as u16);
            let val = if let Some(mod_url) = name.strip_prefix("__ecmar_mod_ns_") {
                vm.modules
                    .get(mod_url)
                    .copied()
                    .map(JsValue::from_handle)
                    .unwrap_or_else(JsValue::undefined)
            } else {
                let v = vm
                    .globals
                    .get(&name)
                    .copied()
                    .unwrap_or_else(JsValue::undefined);
                if vm.proto_global_ic.len() <= p_idx {
                    vm.proto_global_ic.resize_with(p_idx + 1, Vec::new);
                }
                let const_len = vm
                    .protos
                    .get(p_idx)
                    .map_or(n_idx + 1, |p| p.constants.len().max(n_idx + 1));
                if let Some(row) = vm.proto_global_ic.get_mut(p_idx) {
                    if row.len() < const_len {
                        row.resize(
                            const_len,
                            GlobalIcEntry {
                                epoch: 0,
                                value: JsValue::undefined(),
                            },
                        );
                    }
                    if let Some(slot) = row.get_mut(n_idx) {
                        *slot = GlobalIcEntry { epoch, value: v };
                    }
                }
                let (gic_ptr, gic_len) = vm.global_ic_raw(proto_id);
                // SAFETY: `ctx` remains valid and exclusively accessed for this trampoline call.
                unsafe {
                    (*ctx).global_ics_ptr = gic_ptr;
                    (*ctx).global_ics_len = gic_len;
                }
                v
            };
            Ok(val.to_bits())
        },
    )
}

/// Writes a global binding by constant-pool index `name_idx`.
pub extern "C" fn jit_set_global(ctx: *mut JitContext, name_idx: u32, val_bits: u64) -> i32 {
    with_ctx_vm(ctx, 1, |vm, _frame_idx, proto_id| {
        let name = vm.read_const_string(proto_id, name_idx as u16);
        vm.globals.insert(name, JsValue::from_bits(val_bits));
        vm.bump_global_epoch();
        Ok(0)
    })
}

/// Reads a named property using the inline cache at `(proto_id, ic_idx)`.
pub extern "C" fn jit_get_prop(
    ctx: *mut JitContext,
    obj_bits: u64,
    name_idx: u32,
    ic_idx: u32,
) -> u64 {
    with_ctx_vm_rooted(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, _frame_idx, proto_id| {
            let obj = JsValue::from_bits(obj_bits);
            let name = vm.read_const_string(proto_id, name_idx as u16);
            let val = vm.get_prop_ic(obj, &name, proto_id, ic_idx as u16)?;
            if let Some(h) = obj.as_handle()
                && matches!(h.kind(), HeapKind::Object | HeapKind::Array)
            {
                vm.heap.refresh_fast_meta_if_slow(h);
            }
            Ok(val.to_bits())
        },
    )
}

/// Writes a named property using the inline cache at `(proto_id, ic_idx)`.
pub extern "C" fn jit_set_prop(
    ctx: *mut JitContext,
    obj_bits: u64,
    name_idx: u32,
    val_bits: u64,
    ic_idx: u32,
) -> i32 {
    with_ctx_vm_rooted(ctx, 1, |vm, _frame_idx, proto_id| {
        let obj = JsValue::from_bits(obj_bits);
        let name = vm.read_const_string(proto_id, name_idx as u16);
        vm.set_prop_ic(
            obj,
            &name,
            JsValue::from_bits(val_bits),
            proto_id,
            ic_idx as u16,
        )?;
        if let Some(h) = obj.as_handle()
            && matches!(h.kind(), HeapKind::Object | HeapKind::Array)
        {
            vm.heap.refresh_fast_meta(h);
        }
        Ok(0)
    })
}

/// Reads a computed property (`obj[key]`) including arrays and TypedArrays.
pub extern "C" fn jit_get_index(ctx: *mut JitContext, obj_bits: u64, key_bits: u64) -> u64 {
    with_ctx_vm_rooted(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, _frame_idx, _proto_id| {
            let obj = JsValue::from_bits(obj_bits);
            let val = vm.get_index(obj, JsValue::from_bits(key_bits))?;
            if let Some(h) = obj.as_handle()
                && matches!(h.kind(), HeapKind::Object | HeapKind::Array)
            {
                vm.heap.refresh_fast_meta_if_slow(h);
            }
            Ok(val.to_bits())
        },
    )
}

/// Writes a computed property (`obj[key] = val`) including arrays and TypedArrays.
pub extern "C" fn jit_set_index(
    ctx: *mut JitContext,
    obj_bits: u64,
    key_bits: u64,
    val_bits: u64,
) -> i32 {
    with_ctx_vm_rooted(ctx, 1, |vm, _frame_idx, _proto_id| {
        let obj = JsValue::from_bits(obj_bits);
        vm.set_index(
            obj,
            JsValue::from_bits(key_bits),
            JsValue::from_bits(val_bits),
        )?;
        if let Some(h) = obj.as_handle()
            && matches!(h.kind(), HeapKind::Object | HeapKind::Array)
        {
            vm.heap.refresh_fast_meta(h);
        }
        Ok(0)
    })
}

/// Invokes a JS or native callable, syncing cooperative fuel with `ctx.fuel`.
pub(crate) extern "C" fn jit_call(
    ctx: *mut JitContext,
    callee_bits: u64,
    this_bits: u64,
    args_ptr: *const u64,
    argc: u32,
) -> u64 {
    if ctx.is_null() {
        return JsValue::undefined().to_bits();
    }
    let count = argc as usize;
    let args: &[JsValue] = if count > 0 && !args_ptr.is_null() {
        // SAFETY: Cranelift stack slot holds `count` initialized `u64` NaN-boxed values,
        // and `JsValue` is `#[repr(transparent)]` over `u64`.
        unsafe { slice::from_raw_parts(args_ptr.cast::<JsValue>(), count) }
    } else {
        &[]
    };
    // Sync fuel from JIT context into VM before calling out, then back after return.
    // SAFETY: `ctx` is valid and exclusively accessed for this trampoline call.
    let saved_fuel = unsafe { (*ctx).fuel };
    with_ctx_vm_rooted(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, _frame_idx, _proto_id| {
            vm.fuel = saved_fuel;
            let callee = JsValue::from_bits(callee_bits);
            let this_val = JsValue::from_bits(this_bits);
            let res = if vm.frames.len() < vm.max_call_depth
                && let Some(handle) = callee.as_handle()
                && handle.kind() == HeapKind::Function
                && let Some(HeapObject::Function(f)) = vm.heap.get(handle)
                && !f.is_async
                && !f.is_generator
                && f.bound_new_target.is_none()
                && vm
                    .jit_table
                    .get(f.proto_id as usize)
                    .and_then(|e| e.as_ref())
                    .and_then(|o| o.as_ref())
                    .is_some()
                && vm
                    .protos
                    .get(f.proto_id as usize)
                    .is_some_and(|p| p.arguments_reg.is_none())
            {
                let callee_proto_id = f.proto_id;
                let upvalues = f.upvalues.clone();
                let bound_this = f.bound_this;
                let is_arrow = vm
                    .protos
                    .get(callee_proto_id as usize)
                    .is_some_and(|p| p.is_arrow);
                let mut effective_this = bound_this.unwrap_or(this_val);
                if !is_arrow
                    && effective_this.is_nullish()
                    && let Some(global_this) = vm.globals.get("globalThis").copied()
                {
                    effective_this = global_this;
                }
                match vm.consume_fuel() {
                    Ok(()) => match vm.try_exec_native_jit(
                        callee_proto_id,
                        args,
                        effective_this,
                        &upvalues,
                    ) {
                        Some(r) => r,
                        None => vm.call_value(callee, this_val, args),
                    },
                    Err(e) => Err(e),
                }
            } else {
                vm.call_value(callee, this_val, args)
            };
            // SAFETY: `ctx` remains valid after call returns; update remaining fuel.
            unsafe {
                (*ctx).fuel = vm.fuel;
            }
            Ok(res?.to_bits())
        },
    )
}

/// Reads a frame register, dereferencing its heap upvalue cell when boxed.
pub extern "C" fn jit_get_boxed(ctx: *mut JitContext, reg: u32) -> u64 {
    with_ctx_vm(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, frame_idx, _proto_id| Ok(vm.read_reg(frame_idx, reg as u16).to_bits()),
    )
}

/// Writes a frame register, updating its heap upvalue cell when boxed.
/// Writes a potentially-boxed local register (`frame.boxed` or `frame.regs`) and mirrors
/// `val_bits` into `ctx.regs_ptr` so single-op fallbacks never overwrite pre-boxed locals.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_set_boxed(ctx: *mut JitContext, reg: u32, val_bits: u64) -> i32 {
    if !ctx.is_null() {
        // SAFETY: `ctx` is valid and `reg < reg_count` is guaranteed by JIT register validation.
        unsafe {
            let r = reg as usize;
            if !(*ctx).regs_ptr.is_null() && r < (*ctx).reg_count {
                *(*ctx).regs_ptr.add(r) = val_bits;
            }
        }
    }
    with_ctx_vm(ctx, 1, |vm, frame_idx, _proto_id| {
        vm.write_reg(frame_idx, reg as u16, JsValue::from_bits(val_bits));
        Ok(0)
    })
}

/// Reads a captured upvalue slot from the active frame.
pub extern "C" fn jit_get_upvalue(ctx: *mut JitContext, idx: u32) -> u64 {
    with_ctx_vm(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, frame_idx, _proto_id| {
            let uv = vm
                .frames
                .get(frame_idx)
                .and_then(|f| f.upvalues.get(idx as usize).copied());
            let val = uv
                .map(|u| vm.heap.get_upvalue(u))
                .unwrap_or_else(JsValue::undefined);
            Ok(val.to_bits())
        },
    )
}

/// Writes a captured upvalue slot on the active frame.
pub extern "C" fn jit_set_upvalue(ctx: *mut JitContext, idx: u32, val_bits: u64) -> i32 {
    with_ctx_vm(ctx, 1, |vm, frame_idx, _proto_id| {
        let uv = vm
            .frames
            .get(frame_idx)
            .and_then(|f| f.upvalues.get(idx as usize).copied());
        if let Some(u) = uv {
            vm.heap.set_upvalue(u, JsValue::from_bits(val_bits));
        }
        Ok(0)
    })
}

/// Boxes a local register into a heap upvalue cell if not already boxed.
pub extern "C" fn jit_box_local(ctx: *mut JitContext, reg: u32) -> i32 {
    with_ctx_vm(ctx, 1, |vm, frame_idx, _proto_id| {
        vm.exec_box_local(frame_idx, reg as u16)?;
        Ok(0)
    })
}

/// Reads the active call frame's `this` binding.
pub extern "C" fn jit_load_this(ctx: *mut JitContext) -> u64 {
    with_ctx_vm(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, frame_idx, _proto_id| {
            let val = vm
                .frames
                .get(frame_idx)
                .map(|f| f.this_val)
                .unwrap_or_else(JsValue::undefined);
            Ok(val.to_bits())
        },
    )
}

/// Returns a cached string constant from `proto.constants[idx]`.
pub extern "C" fn jit_load_const_str(ctx: *mut JitContext, idx: u32) -> u64 {
    with_ctx_vm_rooted(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, _frame_idx, proto_id| {
            let h = vm.get_or_alloc_const_string(proto_id, idx)?;
            Ok(JsValue::from_handle(h).to_bits())
        },
    )
}

/// Evaluates ECMAScript `typeof` on `val_bits`.
pub extern "C" fn jit_typeof_val(ctx: *mut JitContext, val_bits: u64) -> u64 {
    with_ctx_vm_rooted(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, _frame_idx, _proto_id| {
            let ty = vm.typeof_value(JsValue::from_bits(val_bits))?;
            Ok(ty.to_bits())
        },
    )
}

/// Allocates an empty ordinary object inheriting from `Object.prototype`.
pub extern "C" fn jit_new_object(ctx: *mut JitContext) -> u64 {
    with_ctx_vm_rooted(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, _frame_idx, _proto_id| {
            let h = vm.heap.alloc_object(vm.object_proto)?;
            Ok(JsValue::from_handle(h).to_bits())
        },
    )
}

/// Allocates an array from `count` contiguous NaN-boxed elements at `elems_ptr`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_new_array(ctx: *mut JitContext, elems_ptr: *const u64, count: u32) -> u64 {
    let len = count as usize;
    let mut elems = Vec::with_capacity(len);
    if len > 0 && !elems_ptr.is_null() {
        // SAFETY: Cranelift stack slot holds `count` initialized `u64` NaN-boxed values.
        let raw_slice = unsafe { slice::from_raw_parts(elems_ptr, len) };
        for &bits in raw_slice {
            elems.push(JsValue::from_bits(bits));
        }
    }
    with_ctx_vm_rooted(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, _frame_idx, _proto_id| {
            let h = vm.heap.alloc_array(elems)?;
            Ok(JsValue::from_handle(h).to_bits())
        },
    )
}

/// Evaluates ECMAScript `+` for non-numeric operands (string concatenation, BigInt, coercion).
pub extern "C" fn jit_add_slow(ctx: *mut JitContext, a_bits: u64, b_bits: u64) -> u64 {
    with_ctx_vm_rooted(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, _frame_idx, _proto_id| {
            let va = JsValue::from_bits(a_bits);
            let vb = JsValue::from_bits(b_bits);
            let res = if let (Some(ia), Some(ib)) = (va.as_int(), vb.as_int()) {
                if let Some(sum) = ia.checked_add(ib) {
                    JsValue::from_int(sum)
                } else {
                    JsValue::from_f64(f64::from(ia) + f64::from(ib))
                }
            } else if let (Some(ba), Some(bb)) = (vm.heap.as_bigint(va), vm.heap.as_bigint(vb)) {
                vm.heap.alloc_bigint(ba.wrapping_add(bb))?
            } else if va.is_string() || vb.is_string() {
                let sa = vm.to_js_string(va)?;
                let sb = vm.to_js_string(vb)?;
                vm.heap.alloc_string(format!("{sa}{sb}"))?
            } else if vm.heap.as_bigint(va).is_some() || vm.heap.as_bigint(vb).is_some() {
                return Err(EcmaError::TypeError(
                    "Cannot mix BigInt and other types".into(),
                ));
            } else {
                Vm::number_to_value(vm.to_number(va) + vm.to_number(vb))
            };
            Ok(res.to_bits())
        },
    )
}

/// Executes a single bytecode instruction at `pc` via `Vm::exec_one`.
///
/// `ctx.regs_ptr` aliases `vm.frames[frame_idx].regs`, so no register copying is needed.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_exec_single_op(ctx: *mut JitContext, pc: u32) -> i32 {
    if ctx.is_null() {
        return 1;
    }
    // SAFETY: Caller guarantees `ctx` is valid and exclusively accessed for this trampoline call.
    let saved_fuel = unsafe { (*ctx).fuel };
    with_ctx_vm_rooted(ctx, 1, |vm, frame_idx, proto_id| {
        let Some(op) = vm
            .protos
            .get(proto_id as usize)
            .and_then(|p| p.code.get(pc as usize))
            .copied()
        else {
            return Ok(0);
        };
        if let Some(frame) = vm.frames.get_mut(frame_idx) {
            frame.ip = pc as usize + 1;
        }
        vm.fuel = saved_fuel;
        let exec_res = vm.exec_one(frame_idx, proto_id, op);
        // SAFETY: `ctx` remains valid after `exec_one` returns; sync remaining fuel back.
        unsafe {
            (*ctx).fuel = vm.fuel;
        }
        exec_res?;
        Ok(0)
    })
}
