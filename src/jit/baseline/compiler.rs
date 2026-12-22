//! Single-pass linear baseline JIT compiler (Sparkplug-style).

use crate::bytecode::FunctionProto;
use crate::jit::CodeArena;
use crate::jit::cranelift::CompiledNativeFn;

/// Compiles `proto` with the fast single-pass baseline emitter, returning `None`
/// on unsupported targets or ineligible prototypes.
pub fn compile_baseline(
    proto: &FunctionProto,
    extra_boxed: &[u16],
    arena: Option<&mut CodeArena>,
) -> Option<CompiledNativeFn> {
    #[cfg(target_arch = "x86_64")]
    {
        x86_64_impl::compile_baseline_x64(proto, extra_boxed, arena)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (proto, extra_boxed, arena);
        None
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_64_impl {
    use std::mem::offset_of;

    use crate::bytecode::{Constant, FunctionProto, OpCode};
    use crate::jit::CodeArena;
    use crate::jit::baseline::x64::{Cond, Reg, X64Asm};
    use crate::jit::cranelift::{
        CompiledNativeFn, JIT_STATUS_BAILOUT, JIT_STATUS_ERROR, JIT_STATUS_FUEL_EXHAUSTED,
        JIT_STATUS_OK_INT, collect_boxed_regs,
    };
    use crate::jit::runtime::{JitContext, JitHelpers, SINGLE_OP_BAILOUT, SINGLE_OP_OK};
    use crate::value::JsValue;

    const MAX_BASELINE_CODE_LEN: usize = 8192;

    const TAG_MASK: u64 = 0xfff8_0000_0000_0000;
    const TAG_INT: u64 = 0xfff9_0000_0000_0000;
    const TAG_BOOL: u64 = 0xfffa_0000_0000_0000;
    const TAG_NULL: u64 = 0xfffb_0000_0000_0000;
    const TAG_UNDEFINED: u64 = 0xfffc_0000_0000_0000;

    // Fixed callee-saved register assignments matching the System V ABI contract.
    const CTX: Reg = Reg::Rbx;
    const REGS: Reg = Reg::R12;
    const FAST_META: Reg = Reg::R13;
    const INLINE_SLOTS: Reg = Reg::R14;
    const FUEL: Reg = Reg::R15;

    const OFF_REGS_PTR: i32 = offset_of!(JitContext, regs_ptr) as i32;
    const OFF_FAST_META_PTR: i32 = offset_of!(JitContext, fast_meta_ptr) as i32;
    const OFF_INLINE_SLOTS_PTR: i32 = offset_of!(JitContext, inline_slots_ptr) as i32;
    const OFF_FUEL: i32 = offset_of!(JitContext, fuel) as i32;
    const OFF_OUT_BITS: i32 = offset_of!(JitContext, out_bits) as i32;
    const OFF_RESUME_PC: i32 = offset_of!(JitContext, resume_pc) as i32;
    const OFF_HELPERS: i32 = offset_of!(JitContext, helpers) as i32;
    const OFF_EXEC_SINGLE_OP: i32 = offset_of!(JitHelpers, exec_single_op) as i32;
    const OFF_IS_TRUTHY: i32 = offset_of!(JitHelpers, is_truthy) as i32;
    const OFF_GET_UPVALUE: i32 = offset_of!(JitHelpers, get_upvalue) as i32;
    const OFF_SET_UPVALUE: i32 = offset_of!(JitHelpers, set_upvalue) as i32;

    #[inline]
    fn reg_off(reg: u16) -> i32 {
        i32::from(reg) * 8
    }

    #[inline]
    fn reload_cached_ptrs(a: &mut X64Asm) {
        a.mov_rm(REGS, CTX, OFF_REGS_PTR);
        a.mov_rm(FAST_META, CTX, OFF_FAST_META_PTR);
        a.mov_rm(INLINE_SLOTS, CTX, OFF_INLINE_SLOTS_PTR);
        a.mov_rm(FUEL, CTX, OFF_FUEL);
    }

    struct BaselineEmitter {
        a: X64Asm,
        exit_ok_patches: Vec<usize>,
        exit_bailout_patches: Vec<usize>,
        exit_error_patches: Vec<usize>,
        exit_fuel_patches: Vec<usize>,
        single_op_patches: Vec<usize>,
        pc_patches: Vec<(usize, u32)>,
    }

    impl BaselineEmitter {
        fn new(code_len: usize) -> Self {
            Self {
                a: X64Asm::with_capacity(code_len.saturating_mul(24).max(256)),
                exit_ok_patches: Vec::new(),
                exit_bailout_patches: Vec::new(),
                exit_error_patches: Vec::new(),
                exit_fuel_patches: Vec::new(),
                single_op_patches: Vec::new(),
                pc_patches: Vec::new(),
            }
        }

        fn emit_prologue(&mut self) {
            self.a.push(Reg::Rbp);
            self.a.push(Reg::Rbx);
            self.a.push(Reg::R12);
            self.a.push(Reg::R13);
            self.a.push(Reg::R14);
            self.a.push(Reg::R15);
            // Entry RSP % 16 == 8; 6 pushes = 48 bytes; sub 24 aligns RSP % 16 == 0.
            self.a.sub_ri64(Reg::Rsp, 24);
            self.a.mov_rr(CTX, Reg::Rdi);
            reload_cached_ptrs(&mut self.a);
        }

        fn emit_epilogue_restore_ret(&mut self) {
            self.a.add_ri64(Reg::Rsp, 24);
            self.a.pop(Reg::R15);
            self.a.pop(Reg::R14);
            self.a.pop(Reg::R13);
            self.a.pop(Reg::R12);
            self.a.pop(Reg::Rbx);
            self.a.pop(Reg::Rbp);
            self.a.ret();
        }

        fn emit_exit_stubs(&mut self) {
            let ok_pos = self.a.pos();
            for p in self.exit_ok_patches.drain(..) {
                self.a.patch_rel32(p, ok_pos);
            }
            self.a.mov_mr(CTX, OFF_OUT_BITS, Reg::Rax);
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_ri32(Reg::Rax, JIT_STATUS_OK_INT as u32);
            self.emit_epilogue_restore_ret();

            let bail_pos = self.a.pos();
            for p in self.exit_bailout_patches.drain(..) {
                self.a.patch_rel32(p, bail_pos);
            }
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_ri32(Reg::Rax, JIT_STATUS_BAILOUT as u32);
            self.emit_epilogue_restore_ret();

            let err_pos = self.a.pos();
            for p in self.exit_error_patches.drain(..) {
                self.a.patch_rel32(p, err_pos);
            }
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_ri32(Reg::Rax, JIT_STATUS_ERROR as u32);
            self.emit_epilogue_restore_ret();

            let fuel_pos = self.a.pos();
            for p in self.exit_fuel_patches.drain(..) {
                self.a.patch_rel32(p, fuel_pos);
            }
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_ri32(Reg::Rax, JIT_STATUS_FUEL_EXHAUSTED as u32);
            self.emit_epilogue_restore_ret();

            // Shared `slow_single_op` helper stub invoked with `esi = pc`.
            // Entry RSP % 16 == 8 (call pushed return address); sub 8 aligns RSP % 16 == 0.
            let stub_pos = self.a.pos();
            for p in self.single_op_patches.drain(..) {
                self.a.patch_rel32(p, stub_pos);
            }
            self.a.sub_ri64(Reg::Rsp, 8);
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_EXEC_SINGLE_OP);
            self.a.call_r(Reg::Rax);
            reload_cached_ptrs(&mut self.a);
            self.a.cmp_ri32(Reg::Rax, SINGLE_OP_OK);
            let ok_ret = self.a.jcc_rel32(Cond::E);
            self.a.cmp_ri32(Reg::Rax, SINGLE_OP_BAILOUT);
            let bail_exit = self.a.jcc_rel32(Cond::E);
            // Discard alignment slot (8) + return address (8) to restore frame RSP.
            self.a.add_ri64(Reg::Rsp, 16);
            let j_err = self.a.jmp_rel32();
            self.a.patch_rel32(j_err, err_pos);
            let bail_exit_pos = self.a.pos();
            self.a.patch_rel32(bail_exit, bail_exit_pos);
            self.a.add_ri64(Reg::Rsp, 16);
            let j_bail = self.a.jmp_rel32();
            self.a.patch_rel32(j_bail, bail_pos);
            let ok_ret_pos = self.a.pos();
            self.a.patch_rel32(ok_ret, ok_ret_pos);
            self.a.add_ri64(Reg::Rsp, 8);
            self.a.ret();
        }

        fn emit_single_op(&mut self, pc: u32) {
            self.a.mov_ri32(Reg::Rsi, pc);
            let call_off = self.a.call_rel32();
            self.single_op_patches.push(call_off);
        }

        fn emit_get_upvalue(&mut self, dst: u16, idx: u16) {
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_ri32(Reg::Rsi, u32::from(idx));
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_GET_UPVALUE);
            self.a.call_r(Reg::Rax);
            reload_cached_ptrs(&mut self.a);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
        }

        fn emit_set_upvalue(&mut self, idx: u16, src: u16) {
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_rm(Reg::Rdx, REGS, reg_off(src));
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_ri32(Reg::Rsi, u32::from(idx));
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_SET_UPVALUE);
            self.a.call_r(Reg::Rax);
            reload_cached_ptrs(&mut self.a);
            self.a.test_rr32(Reg::Rax, Reg::Rax);
            let err = self.a.jcc_rel32(Cond::Ne);
            self.exit_error_patches.push(err);
        }

        fn emit_load_bits(&mut self, dst: u16, bits: u64) {
            self.a.mov_ri64(Reg::Rax, bits);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
        }

        /// Checks `(reg & TAG_MASK) == TAG_INT`; jumps to returned patch offset if not.
        fn emit_guard_smi(&mut self, val: Reg, scratch: Reg, mask_reg: Reg) -> usize {
            self.a.mov_rr(scratch, val);
            self.a.and_rr(scratch, mask_reg);
            self.a.mov_ri64(Reg::R10, TAG_INT);
            self.a.cmp_rr(scratch, Reg::R10);
            self.a.jcc_rel32(Cond::Ne)
        }

        /// Boxes the 32-bit integer result in `rax` (already zero-extended) as `TAG_INT | eax`.
        fn emit_store_smi_rax(&mut self, dst: u16) {
            self.a.mov_ri64(Reg::Rcx, TAG_INT);
            self.a.or_rr(Reg::Rax, Reg::Rcx);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
        }

        fn emit_store_bool(&mut self, dst: u16, cond_true: Cond) {
            let j_true = self.a.jcc_rel32(cond_true);
            self.emit_load_bits(dst, TAG_BOOL);
            let j_end = self.a.jmp_rel32();
            let t_pos = self.a.pos();
            self.a.patch_rel32(j_true, t_pos);
            self.emit_load_bits(dst, TAG_BOOL | 1);
            let end_pos = self.a.pos();
            self.a.patch_rel32(j_end, end_pos);
        }

        fn emit_smi_binary(
            &mut self,
            pc: u32,
            dst: u16,
            a_reg: u16,
            b_reg: u16,
            emit_op: impl FnOnce(&mut X64Asm) -> Option<usize>,
        ) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(a_reg));
            self.a.mov_rm(Reg::Rcx, REGS, reg_off(b_reg));
            self.a.mov_ri64(Reg::R9, TAG_MASK);
            let s1 = self.emit_guard_smi(Reg::Rax, Reg::Rdx, Reg::R9);
            let s2 = self.emit_guard_smi(Reg::Rcx, Reg::Rdx, Reg::R9);
            let ovf = emit_op(&mut self.a);
            self.emit_store_smi_rax(dst);
            let j_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            self.a.patch_rel32(s1, slow_pos);
            self.a.patch_rel32(s2, slow_pos);
            if let Some(o) = ovf {
                self.a.patch_rel32(o, slow_pos);
            }
            self.emit_single_op(pc);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_done, done_pos);
        }

        fn emit_smi_cmp(&mut self, pc: u32, dst: u16, a_reg: u16, b_reg: u16, cond: Cond) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(a_reg));
            self.a.mov_rm(Reg::Rcx, REGS, reg_off(b_reg));
            self.a.mov_ri64(Reg::R9, TAG_MASK);
            let s1 = self.emit_guard_smi(Reg::Rax, Reg::Rdx, Reg::R9);
            let s2 = self.emit_guard_smi(Reg::Rcx, Reg::Rdx, Reg::R9);
            self.a.cmp_rr32(Reg::Rax, Reg::Rcx);
            self.emit_store_bool(dst, cond);
            let j_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            self.a.patch_rel32(s1, slow_pos);
            self.a.patch_rel32(s2, slow_pos);
            self.emit_single_op(pc);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_done, done_pos);
        }

        fn emit_branch_truthy(&mut self, cond_reg: u16, target: u32, jump_if_true: bool) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(cond_reg));
            self.a.mov_ri64(Reg::R9, TAG_MASK);
            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.and_rr(Reg::Rcx, Reg::R9);

            // Fast path: TAG_INT (non-zero is truthy).
            self.a.mov_ri64(Reg::Rdx, TAG_INT);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            let not_int = self.a.jcc_rel32(Cond::Ne);
            self.a.test_rr32(Reg::Rax, Reg::Rax);
            let j_int = self
                .a
                .jcc_rel32(if jump_if_true { Cond::Ne } else { Cond::E });
            self.pc_patches.push((j_int, target));
            let done_int = self.a.jmp_rel32();

            let pos_not_int = self.a.pos();
            self.a.patch_rel32(not_int, pos_not_int);
            // Fast path: TAG_BOOL (1 is truthy, 0 is falsy).
            self.a.mov_ri64(Reg::Rdx, TAG_BOOL);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            let not_bool = self.a.jcc_rel32(Cond::Ne);
            self.a.test_rr32(Reg::Rax, Reg::Rax);
            let j_bool = self
                .a
                .jcc_rel32(if jump_if_true { Cond::Ne } else { Cond::E });
            self.pc_patches.push((j_bool, target));
            let done_bool = self.a.jmp_rel32();

            let pos_not_bool = self.a.pos();
            self.a.patch_rel32(not_bool, pos_not_bool);
            // Fast path: TAG_NULL and TAG_UNDEFINED are always falsy.
            self.a.mov_ri64(Reg::Rdx, TAG_NULL);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            let is_null = self.a.jcc_rel32(Cond::E);
            self.a.mov_ri64(Reg::Rdx, TAG_UNDEFINED);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            let is_undef = self.a.jcc_rel32(Cond::E);

            // Slow path: call helpers.is_truthy(ctx, val).
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_rr(Reg::Rsi, Reg::Rax);
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_IS_TRUTHY);
            self.a.call_r(Reg::Rax);
            reload_cached_ptrs(&mut self.a);
            self.a.test_rr32(Reg::Rax, Reg::Rax);
            let j_slow = self
                .a
                .jcc_rel32(if jump_if_true { Cond::Ne } else { Cond::E });
            self.pc_patches.push((j_slow, target));
            let done_slow = self.a.jmp_rel32();

            let nullish_pos = self.a.pos();
            self.a.patch_rel32(is_null, nullish_pos);
            self.a.patch_rel32(is_undef, nullish_pos);
            if !jump_if_true {
                let j_null = self.a.jmp_rel32();
                self.pc_patches.push((j_null, target));
            }

            let done_pos = self.a.pos();
            self.a.patch_rel32(done_int, done_pos);
            self.a.patch_rel32(done_bool, done_pos);
            self.a.patch_rel32(done_slow, done_pos);
        }

        fn emit_strict_eq(&mut self, pc: u32, dst: u16, a_reg: u16, b_reg: u16, invert: bool) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(a_reg));
            self.a.mov_rm(Reg::Rcx, REGS, reg_off(b_reg));
            self.a.mov_ri64(Reg::R9, TAG_MASK);
            self.a.mov_ri64(Reg::R10, TAG_INT);
            self.a.mov_ri64(Reg::R11, TAG_UNDEFINED);

            self.a.mov_rr(Reg::Rdx, Reg::Rax);
            self.a.and_rr(Reg::Rdx, Reg::R9);
            self.a.cmp_rr(Reg::Rdx, Reg::R10);
            let s1 = self.a.jcc_rel32(Cond::B);
            self.a.cmp_rr(Reg::Rdx, Reg::R11);
            let s2 = self.a.jcc_rel32(Cond::G);
            // Unsigned check for tag > TAG_UNDEFINED: since TAG_INT..=TAG_UNDEFINED
            // are contiguous 0xfff9..=0xfffc and TAG_HANDLE=0xfffd, TAG_EMPTY=0xfffe,
            // signed `Cond::G` handles 0xfffd/0xfffe > 0xfffc? Both are negative in i64
            // and 0xfffd > 0xfffc in signed i64 as well! Wait: for a positive double
            // 0x0000..0x7ff8, signed compare against 0xfff9_... (negative) would fail
            // `Cond::B` (unsigned <) cleanly because we jump to slow on `Cond::B`!
            // Better: use `Cond::G` only after checking `TAG_HANDLE` with `>=`:
            // Actually `cmp rdx, r11; jg slow` is exact for 0xfffd..0xffff because
            // -3 > -4 and -1 > -4 in signed two's complement, and all non-tagged values
            // (< 0xfff9_...) already exited at `Cond::B`!

            self.a.mov_rr(Reg::Rdx, Reg::Rcx);
            self.a.and_rr(Reg::Rdx, Reg::R9);
            self.a.cmp_rr(Reg::Rdx, Reg::R10);
            let s3 = self.a.jcc_rel32(Cond::B);
            self.a.cmp_rr(Reg::Rdx, Reg::R11);
            let s4 = self.a.jcc_rel32(Cond::G);

            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
            self.emit_store_bool(dst, if invert { Cond::Ne } else { Cond::E });
            let j_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            self.a.patch_rel32(s1, slow_pos);
            self.a.patch_rel32(s2, slow_pos);
            self.a.patch_rel32(s3, slow_pos);
            self.a.patch_rel32(s4, slow_pos);
            self.emit_single_op(pc);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_done, done_pos);
        }

        fn emit_not(&mut self, pc: u32, dst: u16, src: u16) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(src));
            self.a.mov_ri64(Reg::R9, TAG_MASK);
            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.and_rr(Reg::Rcx, Reg::R9);

            // TAG_BOOL -> flip bit 0.
            self.a.mov_ri64(Reg::Rdx, TAG_BOOL);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            let not_bool = self.a.jcc_rel32(Cond::Ne);
            self.a.mov_ri32(Reg::Rcx, 1);
            self.a.xor_rr32(Reg::Rax, Reg::Rcx);
            self.a.mov_ri64(Reg::Rdx, TAG_BOOL);
            self.a.or_rr(Reg::Rax, Reg::Rdx);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
            let done_bool = self.a.jmp_rel32();

            let pos_not_bool = self.a.pos();
            self.a.patch_rel32(not_bool, pos_not_bool);
            // TAG_INT -> (eax == 0).
            self.a.mov_ri64(Reg::Rdx, TAG_INT);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            let not_int = self.a.jcc_rel32(Cond::Ne);
            self.a.test_rr32(Reg::Rax, Reg::Rax);
            self.emit_store_bool(dst, Cond::E);
            let done_int = self.a.jmp_rel32();

            let pos_not_int = self.a.pos();
            self.a.patch_rel32(not_int, pos_not_int);
            // TAG_NULL / TAG_UNDEFINED -> true.
            self.a.mov_ri64(Reg::Rdx, TAG_NULL);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            let is_null = self.a.jcc_rel32(Cond::E);
            self.a.mov_ri64(Reg::Rdx, TAG_UNDEFINED);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            let is_undef = self.a.jcc_rel32(Cond::E);

            self.emit_single_op(pc);
            let done_slow = self.a.jmp_rel32();

            let nullish_pos = self.a.pos();
            self.a.patch_rel32(is_null, nullish_pos);
            self.a.patch_rel32(is_undef, nullish_pos);
            self.emit_load_bits(dst, TAG_BOOL | 1);

            let done_pos = self.a.pos();
            self.a.patch_rel32(done_bool, done_pos);
            self.a.patch_rel32(done_int, done_pos);
            self.a.patch_rel32(done_slow, done_pos);
        }

        fn emit_neg(&mut self, pc: u32, dst: u16, src: u16) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(src));
            self.a.mov_ri64(Reg::R9, TAG_MASK);
            let s1 = self.emit_guard_smi(Reg::Rax, Reg::Rdx, Reg::R9);
            // `-0` must yield `-0.0` (f64) and `-i32::MIN` overflows i32.
            self.a.test_rr32(Reg::Rax, Reg::Rax);
            let s2 = self.a.jcc_rel32(Cond::E);
            self.a.cmp_ri32(Reg::Rax, i32::MIN);
            let s3 = self.a.jcc_rel32(Cond::E);
            self.a.neg_r32(Reg::Rax);
            self.emit_store_smi_rax(dst);
            let j_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            self.a.patch_rel32(s1, slow_pos);
            self.a.patch_rel32(s2, slow_pos);
            self.a.patch_rel32(s3, slow_pos);
            self.emit_single_op(pc);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_done, done_pos);
        }

        fn emit_mul(&mut self, pc: u32, dst: u16, a_reg: u16, b_reg: u16) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(a_reg));
            self.a.mov_rm(Reg::Rcx, REGS, reg_off(b_reg));
            self.a.mov_ri64(Reg::R9, TAG_MASK);
            let s1 = self.emit_guard_smi(Reg::Rax, Reg::Rdx, Reg::R9);
            let s2 = self.emit_guard_smi(Reg::Rcx, Reg::Rdx, Reg::R9);
            // Save combined sign bits so `0 * -k` / `-k * 0` takes the slow path for `-0.0`.
            self.a.mov_rr(Reg::R8, Reg::Rax);
            self.a.or_rr32(Reg::R8, Reg::Rcx);
            self.a.imul_rr32(Reg::Rax, Reg::Rcx);
            let ovf = self.a.jcc_rel32(Cond::O);
            self.a.test_rr32(Reg::Rax, Reg::Rax);
            let non_zero = self.a.jcc_rel32(Cond::Ne);
            self.a.cmp_ri32(Reg::R8, 0);
            let neg_zero = self.a.jcc_rel32(Cond::L);
            let store_pos = self.a.pos();
            self.a.patch_rel32(non_zero, store_pos);
            self.emit_store_smi_rax(dst);
            let j_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            self.a.patch_rel32(s1, slow_pos);
            self.a.patch_rel32(s2, slow_pos);
            self.a.patch_rel32(ovf, slow_pos);
            self.a.patch_rel32(neg_zero, slow_pos);
            self.emit_single_op(pc);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_done, done_pos);
        }

        fn emit_inc_local(&mut self, pc: u32, dst: u16) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(dst));
            self.a.mov_ri64(Reg::R9, TAG_MASK);
            let s1 = self.emit_guard_smi(Reg::Rax, Reg::Rdx, Reg::R9);
            self.a.add_ri32(Reg::Rax, 1);
            let ovf = self.a.jcc_rel32(Cond::O);
            self.emit_store_smi_rax(dst);
            let j_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            self.a.patch_rel32(s1, slow_pos);
            self.a.patch_rel32(ovf, slow_pos);
            self.emit_single_op(pc);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_done, done_pos);
        }

        fn emit_loop_back(&mut self, target: u32) {
            // Skip decrement when fuel is unlimited (`u64::MAX`).
            self.a.mov_ri64(Reg::Rcx, u64::MAX);
            self.a.cmp_rr(FUEL, Reg::Rcx);
            let skip_dec = self.a.jcc_rel32(Cond::E);

            self.a.test_rr(FUEL, FUEL);
            let exhausted1 = self.a.jcc_rel32(Cond::E);
            self.a.sub_ri64(FUEL, 1);

            let do_jmp_pos = self.a.pos();
            self.a.patch_rel32(skip_dec, do_jmp_pos);
            let j_target = self.a.jmp_rel32();
            self.pc_patches.push((j_target, target));

            let ex_pos = self.a.pos();
            self.a.patch_rel32(exhausted1, ex_pos);
            self.a.mov_ri32(Reg::Rax, target);
            self.a.mov_mr32(CTX, OFF_RESUME_PC, Reg::Rax);
            let j_fuel = self.a.jmp_rel32();
            self.exit_fuel_patches.push(j_fuel);
        }
    }

    fn touches_boxed(op: OpCode, boxed: &[u16]) -> bool {
        if boxed.is_empty() {
            return false;
        }
        let has = |r: u16| boxed.binary_search(&r).is_ok();
        match op {
            OpCode::LoadUndef { dst }
            | OpCode::LoadNull { dst }
            | OpCode::LoadBool { dst, .. }
            | OpCode::LoadSmi { dst, .. }
            | OpCode::LoadConst { dst, .. }
            | OpCode::GetUpvalue { dst, .. }
            | OpCode::SetUpvalue { src: dst, .. }
            | OpCode::IncLocal { dst }
            | OpCode::Return { src: dst }
            | OpCode::JumpIfFalse { cond: dst, .. }
            | OpCode::JumpIfTrue { cond: dst, .. } => has(dst),
            OpCode::Move { dst, src } | OpCode::Not { dst, src } | OpCode::Neg { dst, src } => {
                has(dst) || has(src)
            }
            OpCode::Add { dst, a, b }
            | OpCode::AddInt { dst, a, b }
            | OpCode::Sub { dst, a, b }
            | OpCode::Mul { dst, a, b }
            | OpCode::BitOr { dst, a, b }
            | OpCode::BitAnd { dst, a, b }
            | OpCode::BitXor { dst, a, b }
            | OpCode::Lt { dst, a, b }
            | OpCode::LessInt { dst, a, b }
            | OpCode::LtEq { dst, a, b }
            | OpCode::Gt { dst, a, b }
            | OpCode::GtEq { dst, a, b }
            | OpCode::StrictEq { dst, a, b }
            | OpCode::StrictNe { dst, a, b } => has(dst) || has(a) || has(b),
            _ => false,
        }
    }

    pub(super) fn compile_baseline_x64(
        proto: &FunctionProto,
        extra_boxed: &[u16],
        arena: Option<&mut CodeArena>,
    ) -> Option<CompiledNativeFn> {
        if proto.is_async
            || proto.is_generator
            || proto.code.is_empty()
            || proto.reg_count == 0
            || proto.code.len() > MAX_BASELINE_CODE_LEN
        {
            return None;
        }

        let boxed_regs = collect_boxed_regs(proto, extra_boxed);
        let mut e = BaselineEmitter::new(proto.code.len());
        e.emit_prologue();

        let mut pc_offsets = Vec::with_capacity(proto.code.len() + 1);
        for (pc_usize, &op) in proto.code.iter().enumerate() {
            pc_offsets.push(e.a.pos());
            let pc = pc_usize as u32;
            if touches_boxed(op, &boxed_regs) {
                e.emit_single_op(pc);
                continue;
            }
            match op {
                OpCode::Nop => {}
                OpCode::LoadUndef { dst } => {
                    e.emit_load_bits(dst, JsValue::undefined().to_bits());
                }
                OpCode::LoadNull { dst } => {
                    e.emit_load_bits(dst, JsValue::null().to_bits());
                }
                OpCode::LoadBool { dst, val } => {
                    e.emit_load_bits(dst, JsValue::from_bool(val).to_bits());
                }
                OpCode::LoadSmi { dst, val } => {
                    e.emit_load_bits(dst, JsValue::from_int(val).to_bits());
                }
                OpCode::LoadConst { dst, idx } => match proto.constants.get(usize::from(idx)) {
                    Some(Constant::Number(n)) => {
                        e.emit_load_bits(dst, JsValue::from_f64(*n).to_bits());
                    }
                    _ => e.emit_single_op(pc),
                },
                OpCode::Move { dst, src } => {
                    e.a.mov_rm(Reg::Rax, REGS, reg_off(src));
                    e.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
                }
                OpCode::GetUpvalue { dst, idx } => e.emit_get_upvalue(dst, idx),
                OpCode::SetUpvalue { idx, src } => e.emit_set_upvalue(idx, src),
                OpCode::Jump { target } => {
                    let j = e.a.jmp_rel32();
                    e.pc_patches.push((j, target));
                }
                OpCode::JumpIfFalse { cond, target } => {
                    e.emit_branch_truthy(cond, target, false);
                }
                OpCode::JumpIfTrue { cond, target } => {
                    e.emit_branch_truthy(cond, target, true);
                }
                OpCode::LoopBack { target } => {
                    e.emit_loop_back(target);
                }
                OpCode::Return { src } => {
                    e.a.mov_rm(Reg::Rax, REGS, reg_off(src));
                    let j = e.a.jmp_rel32();
                    e.exit_ok_patches.push(j);
                }
                OpCode::IncLocal { dst } => e.emit_inc_local(pc, dst),
                OpCode::Add { dst, a, b } | OpCode::AddInt { dst, a, b } => {
                    e.emit_smi_binary(pc, dst, a, b, |asm| {
                        asm.add_rr32(Reg::Rax, Reg::Rcx);
                        Some(asm.jcc_rel32(Cond::O))
                    });
                }
                OpCode::Sub { dst, a, b } => {
                    e.emit_smi_binary(pc, dst, a, b, |asm| {
                        asm.sub_rr32(Reg::Rax, Reg::Rcx);
                        Some(asm.jcc_rel32(Cond::O))
                    });
                }
                OpCode::Mul { dst, a, b } => e.emit_mul(pc, dst, a, b),
                OpCode::BitOr { dst, a, b } => {
                    e.emit_smi_binary(pc, dst, a, b, |asm| {
                        asm.or_rr32(Reg::Rax, Reg::Rcx);
                        None
                    });
                }
                OpCode::BitAnd { dst, a, b } => {
                    e.emit_smi_binary(pc, dst, a, b, |asm| {
                        asm.and_rr32(Reg::Rax, Reg::Rcx);
                        None
                    });
                }
                OpCode::BitXor { dst, a, b } => {
                    e.emit_smi_binary(pc, dst, a, b, |asm| {
                        asm.xor_rr32(Reg::Rax, Reg::Rcx);
                        None
                    });
                }
                OpCode::Lt { dst, a, b } | OpCode::LessInt { dst, a, b } => {
                    e.emit_smi_cmp(pc, dst, a, b, Cond::L);
                }
                OpCode::LtEq { dst, a, b } => {
                    e.emit_smi_cmp(pc, dst, a, b, Cond::Le);
                }
                OpCode::Gt { dst, a, b } => {
                    e.emit_smi_cmp(pc, dst, a, b, Cond::G);
                }
                OpCode::GtEq { dst, a, b } => {
                    e.emit_smi_cmp(pc, dst, a, b, Cond::Ge);
                }
                OpCode::StrictEq { dst, a, b } => e.emit_strict_eq(pc, dst, a, b, false),
                OpCode::StrictNe { dst, a, b } => e.emit_strict_eq(pc, dst, a, b, true),
                OpCode::Not { dst, src } => e.emit_not(pc, dst, src),
                OpCode::Neg { dst, src } => e.emit_neg(pc, dst, src),
                _ => e.emit_single_op(pc),
            }
        }
        // Implicit fallthrough return `undefined`.
        pc_offsets.push(e.a.pos());
        e.a.mov_ri64(Reg::Rax, JsValue::undefined().to_bits());
        let j_fall = e.a.jmp_rel32();
        e.exit_ok_patches.push(j_fall);

        // Resolve all bytecode PC jump targets in O(jumps).
        let end_fallback = pc_offsets[proto.code.len()];
        for (patch_off, target_pc) in e.pc_patches.drain(..) {
            let target_off = pc_offsets
                .get(target_pc as usize)
                .copied()
                .unwrap_or(end_fallback);
            e.a.patch_rel32(patch_off, target_off);
        }

        e.emit_exit_stubs();
        CompiledNativeFn::from_bytes(&e.a.code, usize::from(proto.param_count), boxed_regs, arena)
    }
}
