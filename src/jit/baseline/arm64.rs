//! Zero-dependency AArch64 (AAPCS64) 32-bit fixed-width instruction encoder
//! and linear baseline JIT backend.
//!
//! Compiled unconditionally under `#[cfg(feature = "jit")]` so encoding and
//! codegen invariants are type-checked and unit-tested on x86-64 hosts as well
//! as native AArch64 targets.

#![cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]

use std::mem::offset_of;

use crate::bytecode::{Constant, FunctionProto, OpCode};
use crate::jit::baseline::compiler::touches_boxed;
use crate::jit::cranelift::{
    JIT_STATUS_BAILOUT, JIT_STATUS_ERROR, JIT_STATUS_FUEL_EXHAUSTED, JIT_STATUS_OK_INT,
    collect_boxed_regs,
};
use crate::jit::runtime::{
    JitContext, JitHelpers, SINGLE_OP_BAILOUT, SINGLE_OP_OK, SINGLE_OP_RETURN,
};
use crate::value::JsValue;

const MAX_BASELINE_ARM64_CODE_LEN: usize = 16_384;

const TAG_MASK: u64 = 0xffff_0000_0000_0000;
const TAG_INT: u64 = 0xfff9_0000_0000_0000;
const TAG_BOOL: u64 = 0xfffa_0000_0000_0000;
const TAG_NULL: u64 = 0xfffb_0000_0000_0000;
const TAG_UNDEFINED: u64 = 0xfffc_0000_0000_0000;

/// AArch64 general-purpose register encoding (`X0..X30`, `Sp`/`Xzr` = 31).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
#[allow(missing_docs)]
pub enum Reg {
    X0 = 0,
    X1 = 1,
    X2 = 2,
    X3 = 3,
    X4 = 4,
    X5 = 5,
    X6 = 6,
    X7 = 7,
    X8 = 8,
    X9 = 9,
    X10 = 10,
    X11 = 11,
    X12 = 12,
    X13 = 13,
    X14 = 14,
    X15 = 15,
    /// Intra-procedure-call scratch register (IP0).
    X16 = 16,
    /// Intra-procedure-call scratch register (IP1).
    X17 = 17,
    X18 = 18,
    X19 = 19,
    X20 = 20,
    X21 = 21,
    X22 = 22,
    X23 = 23,
    X24 = 24,
    X25 = 25,
    X26 = 26,
    X27 = 27,
    X28 = 28,
    /// Frame pointer (FP).
    X29 = 29,
    /// Link register (LR).
    X30 = 30,
    /// Stack pointer / zero register encoding (`31`).
    Sp = 31,
}

impl Reg {
    /// Zero register alias sharing encoding `31` with [`Reg::Sp`].
    pub const XZR: Self = Self::Sp;
}

/// AArch64 condition code encodings for conditional branches (`B.cond`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
#[allow(missing_docs)]
pub enum Cond {
    Eq = 0,
    Ne = 1,
    Cs = 2,
    Cc = 3,
    Mi = 4,
    Pl = 5,
    Vs = 6,
    Vc = 7,
    Hi = 8,
    Ls = 9,
    Ge = 10,
    Lt = 11,
    Gt = 12,
    Le = 13,
}

/// Minimal AArch64 little-endian instruction buffer.
#[derive(Debug, Default)]
pub struct Arm64Asm {
    /// Emitted machine-code bytes (always a multiple of 4).
    pub code: Vec<u8>,
}

impl Arm64Asm {
    /// Creates an empty assembler buffer with pre-allocated byte capacity.
    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            code: Vec::with_capacity(cap),
        }
    }

    /// Returns the current byte offset into `code`.
    #[inline]
    pub fn pos(&self) -> usize {
        self.code.len()
    }

    #[inline]
    fn emit(&mut self, insn: u32) {
        self.code.extend_from_slice(&insn.to_le_bytes());
    }

    /// `STP Xt1, Xt2, [Xn, #imm_bytes]!` (64-bit pair store, pre-indexed).
    ///
    /// `imm_bytes` must be an 8-byte multiple in `-512..=504` (16-byte aligned for `SP`).
    #[inline]
    pub fn stp_pre(&mut self, rt1: Reg, rt2: Reg, rn: Reg, imm_bytes: i32) {
        debug_assert!(imm_bytes % 8 == 0 && (-512..=504).contains(&imm_bytes));
        let imm7 = ((imm_bytes / 8) as u32) & 0x7f;
        let insn =
            0xA980_0000 | (imm7 << 15) | ((rt2 as u32) << 10) | ((rn as u32) << 5) | (rt1 as u32);
        self.emit(insn);
    }

    /// `LDP Xt1, Xt2, [Xn], #imm_bytes` (64-bit pair load, post-indexed).
    ///
    /// `imm_bytes` must be an 8-byte multiple in `-512..=504` (16-byte aligned for `SP`).
    #[inline]
    pub fn ldp_post(&mut self, rt1: Reg, rt2: Reg, rn: Reg, imm_bytes: i32) {
        debug_assert!(imm_bytes % 8 == 0 && (-512..=504).contains(&imm_bytes));
        let imm7 = ((imm_bytes / 8) as u32) & 0x7f;
        let insn =
            0xA8C0_0000 | (imm7 << 15) | ((rt2 as u32) << 10) | ((rn as u32) << 5) | (rt1 as u32);
        self.emit(insn);
    }

    /// `SUB SP, SP, #imm12`.
    #[inline]
    pub fn sub_sp_imm12(&mut self, imm12: u16) {
        self.sub_imm12(Reg::Sp, Reg::Sp, imm12);
    }

    /// `ADD SP, SP, #imm12`.
    #[inline]
    pub fn add_sp_imm12(&mut self, imm12: u16) {
        self.add_imm12(Reg::Sp, Reg::Sp, imm12);
    }

    /// `SUB Xd, Xn, #imm12` (unshifted 12-bit unsigned immediate).
    #[inline]
    pub fn sub_imm12(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        debug_assert!(imm12 <= 0x0fff);
        let insn =
            0xD100_0000 | ((u32::from(imm12) & 0x0fff) << 10) | ((rn as u32) << 5) | (rd as u32);
        self.emit(insn);
    }

    /// `ADD Xd, Xn, #imm12` (unshifted 12-bit unsigned immediate).
    #[inline]
    pub fn add_imm12(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        debug_assert!(imm12 <= 0x0fff);
        let insn =
            0x9100_0000 | ((u32::from(imm12) & 0x0fff) << 10) | ((rn as u32) << 5) | (rd as u32);
        self.emit(insn);
    }

    /// `MOV Xd, Xm` (encoded as `ORR Xd, XZR, Xm`).
    #[inline]
    pub fn mov_rr(&mut self, rd: Reg, rm: Reg) {
        let insn = 0xAA00_03E0 | ((rm as u32) << 16) | (rd as u32);
        self.emit(insn);
    }

    /// `MOVZ Xd, #imm16, LSL #shift` where `shift` is `0`, `16`, `32`, or `48`.
    #[inline]
    pub fn movz(&mut self, rd: Reg, imm16: u16, shift: u8) {
        debug_assert!(shift.is_multiple_of(16) && shift <= 48);
        let hw = u32::from(shift / 16) & 3;
        let insn = 0xD280_0000 | (hw << 21) | (u32::from(imm16) << 5) | (rd as u32);
        self.emit(insn);
    }

    /// `MOVK Xd, #imm16, LSL #shift` where `shift` is `0`, `16`, `32`, or `48`.
    #[inline]
    pub fn movk(&mut self, rd: Reg, imm16: u16, shift: u8) {
        debug_assert!(shift.is_multiple_of(16) && shift <= 48);
        let hw = u32::from(shift / 16) & 3;
        let insn = 0xF280_0000 | (hw << 21) | (u32::from(imm16) << 5) | (rd as u32);
        self.emit(insn);
    }

    /// Materializes a 64-bit immediate into `rd` using 1–4 `MOVZ`/`MOVK` instructions,
    /// skipping zero 16-bit halfwords.
    pub fn mov_imm64(&mut self, rd: Reg, imm: u64) {
        let mut emitted = false;
        for hw in 0u8..4 {
            let chunk = ((imm >> (hw * 16)) & 0xffff) as u16;
            if chunk != 0 {
                if !emitted {
                    self.movz(rd, chunk, hw * 16);
                    emitted = true;
                } else {
                    self.movk(rd, chunk, hw * 16);
                }
            }
        }
        if !emitted {
            self.movz(rd, 0, 0);
        }
    }

    /// `LDR Xt, [Xn, #offset]` with automatic `X16` scratch fallback for large/unaligned offsets.
    pub fn ldr_u64(&mut self, rt: Reg, rn: Reg, offset: usize) {
        if offset.is_multiple_of(8) && (offset / 8) <= 0x0fff {
            let imm12 = (offset / 8) as u32;
            self.emit(0xF940_0000 | (imm12 << 10) | ((rn as u32) << 5) | (rt as u32));
        } else {
            self.mov_imm64(Reg::X16, offset as u64);
            self.add_rr(Reg::X16, rn, Reg::X16);
            self.emit(0xF940_0000 | ((Reg::X16 as u32) << 5) | (rt as u32));
        }
    }

    /// `STR Xt, [Xn, #offset]` with automatic `X16` scratch fallback for large/unaligned offsets.
    pub fn str_u64(&mut self, rt: Reg, rn: Reg, offset: usize) {
        if offset.is_multiple_of(8) && (offset / 8) <= 0x0fff {
            let imm12 = (offset / 8) as u32;
            self.emit(0xF900_0000 | (imm12 << 10) | ((rn as u32) << 5) | (rt as u32));
        } else {
            self.mov_imm64(Reg::X16, offset as u64);
            self.add_rr(Reg::X16, rn, Reg::X16);
            self.emit(0xF900_0000 | ((Reg::X16 as u32) << 5) | (rt as u32));
        }
    }

    /// `LDR Wt, [Xn, #offset]` with automatic `X16` scratch fallback for large/unaligned offsets.
    pub fn ldr_u32(&mut self, rt: Reg, rn: Reg, offset: usize) {
        if offset.is_multiple_of(4) && (offset / 4) <= 0x0fff {
            let imm12 = (offset / 4) as u32;
            self.emit(0xB940_0000 | (imm12 << 10) | ((rn as u32) << 5) | (rt as u32));
        } else {
            self.mov_imm64(Reg::X16, offset as u64);
            self.add_rr(Reg::X16, rn, Reg::X16);
            self.emit(0xB940_0000 | ((Reg::X16 as u32) << 5) | (rt as u32));
        }
    }

    /// `STR Wt, [Xn, #offset]` with automatic `X16` scratch fallback for large/unaligned offsets.
    pub fn str_u32(&mut self, rt: Reg, rn: Reg, offset: usize) {
        if offset.is_multiple_of(4) && (offset / 4) <= 0x0fff {
            let imm12 = (offset / 4) as u32;
            self.emit(0xB900_0000 | (imm12 << 10) | ((rn as u32) << 5) | (rt as u32));
        } else {
            self.mov_imm64(Reg::X16, offset as u64);
            self.add_rr(Reg::X16, rn, Reg::X16);
            self.emit(0xB900_0000 | ((Reg::X16 as u32) << 5) | (rt as u32));
        }
    }

    /// `LDRB Wt, [Xn, #offset]` with automatic `X16` scratch fallback when `offset > 4095`.
    pub fn ldrb_u8(&mut self, rt: Reg, rn: Reg, offset: usize) {
        if offset <= 0x0fff {
            let imm12 = offset as u32;
            self.emit(0x3940_0000 | (imm12 << 10) | ((rn as u32) << 5) | (rt as u32));
        } else {
            self.mov_imm64(Reg::X16, offset as u64);
            self.add_rr(Reg::X16, rn, Reg::X16);
            self.emit(0x3940_0000 | ((Reg::X16 as u32) << 5) | (rt as u32));
        }
    }

    /// `ADD Xd, Xn, Xm`.
    #[inline]
    pub fn add_rr(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x8B00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    /// `ADDS Wd, Wn, Wm` (32-bit add setting condition flags including signed overflow `V`).
    #[inline]
    pub fn adds_w(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x2B00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    /// `SUB Xd, Xn, Xm`.
    #[inline]
    pub fn sub_rr(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0xCB00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    /// `SUBS Wd, Wn, Wm` (32-bit subtract setting condition flags including signed overflow `V`).
    #[inline]
    pub fn subs_w(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x6B00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    /// `SMULL Xd, Wn, Wm` (`SMADDL Xd, Wn, Wm, XZR`).
    #[inline]
    pub fn smull(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x9B20_7C00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    /// `AND Xd, Xn, Xm`.
    #[inline]
    pub fn and_rr(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x8A00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    /// `AND Wd, Wn, Wm`.
    #[inline]
    pub fn and_w(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x0A00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    /// `ORR Xd, Xn, Xm`.
    #[inline]
    pub fn orr_rr(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0xAA00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    /// `ORR Wd, Wn, Wm`.
    #[inline]
    pub fn orr_w(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x2A00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    /// `EOR Xd, Xn, Xm`.
    #[inline]
    pub fn eor_rr(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0xCA00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    /// `EOR Wd, Wn, Wm`.
    #[inline]
    pub fn eor_w(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x4A00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    /// `LSL Xd, Xn, #shift` (`UBFM Xd, Xn, (-shift) mod 64, 63 - shift`).
    #[inline]
    pub fn lsl_imm(&mut self, rd: Reg, rn: Reg, shift: u8) {
        debug_assert!(shift < 64);
        let immr = u32::from((64u8.wrapping_sub(shift)) & 63);
        let imms = u32::from(63 - shift);
        self.emit(0xD340_0000 | (immr << 16) | (imms << 10) | ((rn as u32) << 5) | (rd as u32));
    }

    /// `LSR Xd, Xn, #shift` (`UBFM Xd, Xn, shift, 63`).
    #[inline]
    pub fn lsr_imm(&mut self, rd: Reg, rn: Reg, shift: u8) {
        debug_assert!(shift < 64);
        let immr = u32::from(shift & 63);
        self.emit(0xD340_0000 | (immr << 16) | (63 << 10) | ((rn as u32) << 5) | (rd as u32));
    }

    /// `CMP Xn, Xm` (`SUBS XZR, Xn, Xm`).
    #[inline]
    pub fn cmp_rr(&mut self, rn: Reg, rm: Reg) {
        self.emit(0xEB00_001F | ((rm as u32) << 16) | ((rn as u32) << 5));
    }

    /// `CMP Wn, Wm` (`SUBS WZR, Wn, Wm`).
    #[inline]
    pub fn cmp_w(&mut self, rn: Reg, rm: Reg) {
        self.emit(0x6B00_001F | ((rm as u32) << 16) | ((rn as u32) << 5));
    }

    /// `TST Xn, Xm` (`ANDS XZR, Xn, Xm`).
    #[inline]
    pub fn tst_rr(&mut self, rn: Reg, rm: Reg) {
        self.emit(0xEA00_001F | ((rm as u32) << 16) | ((rn as u32) << 5));
    }

    /// `B <label>` placeholder; returns byte offset for [`Arm64Asm::patch_b26`].
    #[inline]
    pub fn b_rel26(&mut self) -> usize {
        let off = self.pos();
        self.emit(0x1400_0000);
        off
    }

    /// `BL <label>` placeholder; returns byte offset for [`Arm64Asm::patch_b26`].
    #[inline]
    pub fn bl_rel26(&mut self) -> usize {
        let off = self.pos();
        self.emit(0x9400_0000);
        off
    }

    /// `B.<cond> <label>` placeholder; returns byte offset for [`Arm64Asm::patch_b19`].
    #[inline]
    pub fn b_cond_rel19(&mut self, cond: Cond) -> usize {
        let off = self.pos();
        self.emit(0x5400_0000 | (cond as u32));
        off
    }

    /// `CBZ Xt, <label>` placeholder; returns byte offset for [`Arm64Asm::patch_b19`].
    #[inline]
    pub fn cbz(&mut self, rt: Reg) -> usize {
        let off = self.pos();
        self.emit(0xB400_0000 | (rt as u32));
        off
    }

    /// `CBNZ Xt, <label>` placeholder; returns byte offset for [`Arm64Asm::patch_b19`].
    #[inline]
    pub fn cbnz(&mut self, rt: Reg) -> usize {
        let off = self.pos();
        self.emit(0xB500_0000 | (rt as u32));
        off
    }

    /// `CBZ Wt, <label>` placeholder; returns byte offset for [`Arm64Asm::patch_b19`].
    #[inline]
    pub fn cbz_w(&mut self, rt: Reg) -> usize {
        let off = self.pos();
        self.emit(0x3400_0000 | (rt as u32));
        off
    }

    /// `CBNZ Wt, <label>` placeholder; returns byte offset for [`Arm64Asm::patch_b19`].
    #[inline]
    pub fn cbnz_w(&mut self, rt: Reg) -> usize {
        let off = self.pos();
        self.emit(0x3500_0000 | (rt as u32));
        off
    }

    /// `BLR Xn`.
    #[inline]
    pub fn blr(&mut self, rn: Reg) {
        self.emit(0xD63F_0000 | ((rn as u32) << 5));
    }

    /// `RET` (`RET X30`).
    #[inline]
    pub fn ret(&mut self) {
        self.emit(0xD65F_03C0);
    }

    /// Patches a `B`/`BL` instruction at `patch_off` to branch to `target_off`.
    /// Returns `false` if offsets are unaligned, out of bounds, or exceed signed `imm26`.
    pub fn patch_b26(&mut self, patch_off: usize, target_off: usize) -> bool {
        if !patch_off.is_multiple_of(4) || !target_off.is_multiple_of(4) {
            return false;
        }
        let Some(slot) = self.code.get_mut(patch_off..patch_off + 4) else {
            return false;
        };
        let byte_delta = (target_off as isize).wrapping_sub(patch_off as isize);
        let word_delta = byte_delta / 4;
        if !(-(1isize << 25)..(1isize << 25)).contains(&word_delta) {
            return false;
        }
        let existing = u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]);
        let patched = (existing & 0xFC00_0000) | ((word_delta as u32) & 0x03FF_FFFF);
        slot.copy_from_slice(&patched.to_le_bytes());
        true
    }

    /// Patches a `B.cond`/`CBZ`/`CBNZ` instruction at `patch_off` to branch to `target_off`.
    /// Returns `false` if offsets are unaligned, out of bounds, or exceed signed `imm19`.
    pub fn patch_b19(&mut self, patch_off: usize, target_off: usize) -> bool {
        if !patch_off.is_multiple_of(4) || !target_off.is_multiple_of(4) {
            return false;
        }
        let Some(slot) = self.code.get_mut(patch_off..patch_off + 4) else {
            return false;
        };
        let byte_delta = (target_off as isize).wrapping_sub(patch_off as isize);
        let word_delta = byte_delta / 4;
        if !(-(1isize << 18)..(1isize << 18)).contains(&word_delta) {
            return false;
        }
        let existing = u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]);
        let patched = (existing & 0xFF00_001F) | (((word_delta as u32) & 0x0007_FFFF) << 5);
        slot.copy_from_slice(&patched.to_le_bytes());
        true
    }
}

// Fixed AAPCS64 callee-saved register assignments.
const CTX: Reg = Reg::X19;
const REGS: Reg = Reg::X20;
const FAST_META: Reg = Reg::X21;
const INLINE_SLOTS: Reg = Reg::X22;
const FUEL: Reg = Reg::X23;

const OFF_HAS_ERROR: usize = offset_of!(JitContext, has_error);
const OFF_REGS_PTR: usize = offset_of!(JitContext, regs_ptr);
const OFF_FAST_META_PTR: usize = offset_of!(JitContext, fast_meta_ptr);
const OFF_INLINE_SLOTS_PTR: usize = offset_of!(JitContext, inline_slots_ptr);
const OFF_THIS_BITS: usize = offset_of!(JitContext, this_bits);
const OFF_FUEL: usize = offset_of!(JitContext, fuel);
const OFF_OUT_BITS: usize = offset_of!(JitContext, out_bits);
const OFF_RESUME_PC: usize = offset_of!(JitContext, resume_pc);
const OFF_HELPERS: usize = offset_of!(JitContext, helpers);

const OFF_EXEC_SINGLE_OP: usize = offset_of!(JitHelpers, exec_single_op);
const OFF_IS_TRUTHY: usize = offset_of!(JitHelpers, is_truthy);
const OFF_GET_UPVALUE: usize = offset_of!(JitHelpers, get_upvalue);
const OFF_SET_UPVALUE: usize = offset_of!(JitHelpers, set_upvalue);
const OFF_CALL: usize = offset_of!(JitHelpers, call);

#[inline]
fn reg_off(reg: u16) -> usize {
    usize::from(reg) * 8
}

#[inline]
fn reload_cached_ptrs(a: &mut Arm64Asm) {
    a.ldr_u64(REGS, CTX, OFF_REGS_PTR);
    a.ldr_u64(FAST_META, CTX, OFF_FAST_META_PTR);
    a.ldr_u64(INLINE_SLOTS, CTX, OFF_INLINE_SLOTS_PTR);
    a.ldr_u64(FUEL, CTX, OFF_FUEL);
}

struct Arm64BaselineEmitter {
    a: Arm64Asm,
    exit_ok_patches: Vec<usize>,
    exit_bailout_patches: Vec<usize>,
    exit_error_patches: Vec<usize>,
    exit_fuel_patches: Vec<usize>,
    single_op_patches: Vec<usize>,
    pc_patches: Vec<(usize, u32)>,
    patch_ok: bool,
}

impl Arm64BaselineEmitter {
    fn new(code_len: usize) -> Self {
        Self {
            a: Arm64Asm::with_capacity(code_len.saturating_mul(32).max(256)),
            exit_ok_patches: Vec::new(),
            exit_bailout_patches: Vec::new(),
            exit_error_patches: Vec::new(),
            exit_fuel_patches: Vec::new(),
            single_op_patches: Vec::new(),
            pc_patches: Vec::new(),
            patch_ok: true,
        }
    }

    #[inline]
    fn patch_b26(&mut self, patch_off: usize, target_off: usize) {
        if !self.a.patch_b26(patch_off, target_off) {
            self.patch_ok = false;
        }
    }

    #[inline]
    fn patch_b19(&mut self, patch_off: usize, target_off: usize) {
        if !self.a.patch_b19(patch_off, target_off) {
            self.patch_ok = false;
        }
    }

    fn emit_prologue(&mut self) {
        // Save callee-saved pairs (64 bytes, 16-byte aligned).
        self.a.stp_pre(Reg::X29, Reg::X30, Reg::Sp, -16);
        self.a.mov_rr(Reg::X29, Reg::Sp);
        self.a.stp_pre(Reg::X19, Reg::X20, Reg::Sp, -16);
        self.a.stp_pre(Reg::X21, Reg::X22, Reg::Sp, -16);
        self.a.stp_pre(Reg::X23, Reg::X24, Reg::Sp, -16);
        // Reserve 64-byte inline call argument buffer `[sp + 0..64]`.
        self.a.sub_sp_imm12(64);
        self.a.mov_rr(CTX, Reg::X0);
        reload_cached_ptrs(&mut self.a);
    }

    fn emit_epilogue_restore_ret(&mut self) {
        self.a.add_sp_imm12(64);
        self.a.ldp_post(Reg::X23, Reg::X24, Reg::Sp, 16);
        self.a.ldp_post(Reg::X21, Reg::X22, Reg::Sp, 16);
        self.a.ldp_post(Reg::X19, Reg::X20, Reg::Sp, 16);
        self.a.ldp_post(Reg::X29, Reg::X30, Reg::Sp, 16);
        self.a.ret();
    }

    fn emit_exit_stubs(&mut self) {
        let ok_pos = self.a.pos();
        let ok_patches = std::mem::take(&mut self.exit_ok_patches);
        for p in ok_patches {
            self.patch_b26(p, ok_pos);
        }
        self.a.str_u64(Reg::X0, CTX, OFF_OUT_BITS);
        self.a.str_u64(FUEL, CTX, OFF_FUEL);
        self.a.mov_imm64(Reg::X0, JIT_STATUS_OK_INT as u64);
        self.emit_epilogue_restore_ret();

        let bail_pos = self.a.pos();
        let bail_patches = std::mem::take(&mut self.exit_bailout_patches);
        for p in bail_patches {
            self.patch_b26(p, bail_pos);
        }
        self.a.str_u64(FUEL, CTX, OFF_FUEL);
        self.a.mov_imm64(Reg::X0, JIT_STATUS_BAILOUT as u64);
        self.emit_epilogue_restore_ret();

        let err_pos = self.a.pos();
        let err_patches = std::mem::take(&mut self.exit_error_patches);
        for p in err_patches {
            self.patch_b26(p, err_pos);
        }
        self.a.str_u64(FUEL, CTX, OFF_FUEL);
        self.a.mov_imm64(Reg::X0, JIT_STATUS_ERROR as u64);
        self.emit_epilogue_restore_ret();

        let fuel_pos = self.a.pos();
        let fuel_patches = std::mem::take(&mut self.exit_fuel_patches);
        for p in fuel_patches {
            self.patch_b26(p, fuel_pos);
        }
        self.a.str_u64(FUEL, CTX, OFF_FUEL);
        self.a.mov_imm64(Reg::X0, JIT_STATUS_FUEL_EXHAUSTED as u64);
        self.emit_epilogue_restore_ret();

        // Shared `slow_single_op` helper stub invoked via `bl` with `w1 = pc`.
        // Saves `x30` (caller return address) in a 16-byte aligned slot across `blr`.
        let stub_pos = self.a.pos();
        let single_patches = std::mem::take(&mut self.single_op_patches);
        for p in single_patches {
            self.patch_b26(p, stub_pos);
        }
        self.a.stp_pre(Reg::X30, Reg::X24, Reg::Sp, -16);
        self.a.str_u64(FUEL, CTX, OFF_FUEL);
        self.a.mov_rr(Reg::X0, CTX);
        self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
        self.a.ldr_u64(Reg::X16, Reg::X16, OFF_EXEC_SINGLE_OP);
        self.a.blr(Reg::X16);
        reload_cached_ptrs(&mut self.a);
        self.a.mov_imm64(Reg::X9, SINGLE_OP_OK as u64);
        self.a.cmp_w(Reg::X0, Reg::X9);
        let ok_ret = self.a.b_cond_rel19(Cond::Eq);
        self.a.mov_imm64(Reg::X9, SINGLE_OP_BAILOUT as u64);
        self.a.cmp_w(Reg::X0, Reg::X9);
        let bail_exit = self.a.b_cond_rel19(Cond::Eq);
        self.a.mov_imm64(Reg::X9, SINGLE_OP_RETURN as u64);
        self.a.cmp_w(Reg::X0, Reg::X9);
        let ret_exit = self.a.b_cond_rel19(Cond::Eq);
        // Error path: pop saved stub LR pair, then branch to `exit_error`.
        self.a.ldp_post(Reg::X30, Reg::X24, Reg::Sp, 16);
        let b_err = self.a.b_rel26();
        self.patch_b26(b_err, err_pos);
        let bail_exit_pos = self.a.pos();
        self.patch_b19(bail_exit, bail_exit_pos);
        self.a.ldp_post(Reg::X30, Reg::X24, Reg::Sp, 16);
        let b_bail = self.a.b_rel26();
        self.patch_b26(b_bail, bail_pos);
        let ret_exit_pos = self.a.pos();
        self.patch_b19(ret_exit, ret_exit_pos);
        self.a.ldp_post(Reg::X30, Reg::X24, Reg::Sp, 16);
        self.a.ldr_u64(Reg::X0, CTX, OFF_OUT_BITS);
        let b_ret = self.a.b_rel26();
        self.patch_b26(b_ret, ok_pos);
        let ok_ret_pos = self.a.pos();
        self.patch_b19(ok_ret, ok_ret_pos);
        self.a.ldp_post(Reg::X30, Reg::X24, Reg::Sp, 16);
        self.a.ret();
    }

    fn emit_single_op(&mut self, pc: u32) {
        self.a.mov_imm64(Reg::X1, u64::from(pc));
        let call_off = self.a.bl_rel26();
        self.single_op_patches.push(call_off);
    }

    fn emit_load_bits(&mut self, dst: u16, bits: u64) {
        self.a.mov_imm64(Reg::X0, bits);
        self.a.str_u64(Reg::X0, REGS, reg_off(dst));
    }

    /// Checks `(val & TAG_MASK) == TAG_INT`; branches to returned `B.NE` patch offset if not.
    fn emit_guard_smi(&mut self, val: Reg, scratch: Reg, mask_reg: Reg, tag_reg: Reg) -> usize {
        self.a.and_rr(scratch, val, mask_reg);
        self.a.cmp_rr(scratch, tag_reg);
        self.a.b_cond_rel19(Cond::Ne)
    }

    /// Boxes the 32-bit integer result in `x0` as `TAG_INT | w0`.
    fn emit_store_smi_x0(&mut self, dst: u16) {
        self.a.mov_imm64(Reg::X9, 0xFFFF_FFFF);
        self.a.and_rr(Reg::X0, Reg::X0, Reg::X9);
        self.a.mov_imm64(Reg::X10, TAG_INT);
        self.a.orr_rr(Reg::X0, Reg::X0, Reg::X10);
        self.a.str_u64(Reg::X0, REGS, reg_off(dst));
    }

    fn emit_store_bool(&mut self, dst: u16, cond_true: Cond) {
        let j_true = self.a.b_cond_rel19(cond_true);
        self.emit_load_bits(dst, TAG_BOOL);
        let j_end = self.a.b_rel26();
        let t_pos = self.a.pos();
        self.patch_b19(j_true, t_pos);
        self.emit_load_bits(dst, TAG_BOOL | 1);
        let end_pos = self.a.pos();
        self.patch_b26(j_end, end_pos);
    }

    fn emit_smi_binary(
        &mut self,
        pc: u32,
        dst: u16,
        a_reg: u16,
        b_reg: u16,
        emit_op: impl FnOnce(&mut Arm64Asm) -> Option<usize>,
    ) {
        self.a.ldr_u64(Reg::X0, REGS, reg_off(a_reg));
        self.a.ldr_u64(Reg::X1, REGS, reg_off(b_reg));
        self.a.mov_imm64(Reg::X9, TAG_MASK);
        self.a.mov_imm64(Reg::X10, TAG_INT);
        let s1 = self.emit_guard_smi(Reg::X0, Reg::X2, Reg::X9, Reg::X10);
        let s2 = self.emit_guard_smi(Reg::X1, Reg::X2, Reg::X9, Reg::X10);
        let ovf = emit_op(&mut self.a);
        self.emit_store_smi_x0(dst);
        let j_done = self.a.b_rel26();

        let slow_pos = self.a.pos();
        self.patch_b19(s1, slow_pos);
        self.patch_b19(s2, slow_pos);
        if let Some(o) = ovf {
            self.patch_b19(o, slow_pos);
        }
        self.emit_single_op(pc);

        let done_pos = self.a.pos();
        self.patch_b26(j_done, done_pos);
    }

    fn emit_smi_cmp(&mut self, pc: u32, dst: u16, a_reg: u16, b_reg: u16, cond: Cond) {
        self.a.ldr_u64(Reg::X0, REGS, reg_off(a_reg));
        self.a.ldr_u64(Reg::X1, REGS, reg_off(b_reg));
        self.a.mov_imm64(Reg::X9, TAG_MASK);
        self.a.mov_imm64(Reg::X10, TAG_INT);
        let s1 = self.emit_guard_smi(Reg::X0, Reg::X2, Reg::X9, Reg::X10);
        let s2 = self.emit_guard_smi(Reg::X1, Reg::X2, Reg::X9, Reg::X10);
        self.a.cmp_w(Reg::X0, Reg::X1);
        self.emit_store_bool(dst, cond);
        let j_done = self.a.b_rel26();

        let slow_pos = self.a.pos();
        self.patch_b19(s1, slow_pos);
        self.patch_b19(s2, slow_pos);
        self.emit_single_op(pc);

        let done_pos = self.a.pos();
        self.patch_b26(j_done, done_pos);
    }

    fn emit_inc_local(&mut self, pc: u32, dst: u16) {
        self.a.ldr_u64(Reg::X0, REGS, reg_off(dst));
        self.a.mov_imm64(Reg::X9, TAG_MASK);
        self.a.mov_imm64(Reg::X10, TAG_INT);
        let s1 = self.emit_guard_smi(Reg::X0, Reg::X2, Reg::X9, Reg::X10);
        self.a.mov_imm64(Reg::X1, 1);
        self.a.adds_w(Reg::X0, Reg::X0, Reg::X1);
        let ovf = self.a.b_cond_rel19(Cond::Vs);
        self.emit_store_smi_x0(dst);
        let j_done = self.a.b_rel26();

        let slow_pos = self.a.pos();
        self.patch_b19(s1, slow_pos);
        self.patch_b19(ovf, slow_pos);
        self.emit_single_op(pc);

        let done_pos = self.a.pos();
        self.patch_b26(j_done, done_pos);
    }

    fn emit_branch_truthy(&mut self, cond_reg: u16, target: u32, jump_if_true: bool) {
        self.a.ldr_u64(Reg::X0, REGS, reg_off(cond_reg));
        self.a.mov_imm64(Reg::X9, TAG_MASK);
        self.a.and_rr(Reg::X1, Reg::X0, Reg::X9);

        // Fast path: TAG_INT (non-zero is truthy).
        self.a.mov_imm64(Reg::X10, TAG_INT);
        self.a.cmp_rr(Reg::X1, Reg::X10);
        let not_int = self.a.b_cond_rel19(Cond::Ne);
        let j_int = if jump_if_true {
            self.a.cbnz_w(Reg::X0)
        } else {
            self.a.cbz_w(Reg::X0)
        };
        let j_int_b26 = {
            let skip = self.a.b_rel26();
            let hit_pos = self.a.pos();
            self.patch_b19(j_int, hit_pos);
            let b = self.a.b_rel26();
            let after_pos = self.a.pos();
            self.patch_b26(skip, after_pos);
            b
        };
        self.pc_patches.push((j_int_b26, target));
        let done_int = self.a.b_rel26();

        let pos_not_int = self.a.pos();
        self.patch_b19(not_int, pos_not_int);
        // Fast path: TAG_BOOL (1 is truthy, 0 is falsy).
        self.a.mov_imm64(Reg::X10, TAG_BOOL);
        self.a.cmp_rr(Reg::X1, Reg::X10);
        let not_bool = self.a.b_cond_rel19(Cond::Ne);
        let j_bool = if jump_if_true {
            self.a.cbnz_w(Reg::X0)
        } else {
            self.a.cbz_w(Reg::X0)
        };
        let j_bool_b26 = {
            let skip = self.a.b_rel26();
            let hit_pos = self.a.pos();
            self.patch_b19(j_bool, hit_pos);
            let b = self.a.b_rel26();
            let after_pos = self.a.pos();
            self.patch_b26(skip, after_pos);
            b
        };
        self.pc_patches.push((j_bool_b26, target));
        let done_bool = self.a.b_rel26();

        let pos_not_bool = self.a.pos();
        self.patch_b19(not_bool, pos_not_bool);
        // Fast path: TAG_NULL and TAG_UNDEFINED are always falsy.
        self.a.mov_imm64(Reg::X10, TAG_NULL);
        self.a.cmp_rr(Reg::X1, Reg::X10);
        let is_null = self.a.b_cond_rel19(Cond::Eq);
        self.a.mov_imm64(Reg::X10, TAG_UNDEFINED);
        self.a.cmp_rr(Reg::X1, Reg::X10);
        let is_undef = self.a.b_cond_rel19(Cond::Eq);

        // Slow path: call helpers.is_truthy(ctx, val).
        self.a.str_u64(FUEL, CTX, OFF_FUEL);
        self.a.mov_rr(Reg::X1, Reg::X0);
        self.a.mov_rr(Reg::X0, CTX);
        self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
        self.a.ldr_u64(Reg::X16, Reg::X16, OFF_IS_TRUTHY);
        self.a.blr(Reg::X16);
        reload_cached_ptrs(&mut self.a);
        let j_slow = if jump_if_true {
            self.a.cbnz_w(Reg::X0)
        } else {
            self.a.cbz_w(Reg::X0)
        };
        let j_slow_b26 = {
            let skip = self.a.b_rel26();
            let hit_pos = self.a.pos();
            self.patch_b19(j_slow, hit_pos);
            let b = self.a.b_rel26();
            let after_pos = self.a.pos();
            self.patch_b26(skip, after_pos);
            b
        };
        self.pc_patches.push((j_slow_b26, target));
        let done_slow = self.a.b_rel26();

        let nullish_pos = self.a.pos();
        self.patch_b19(is_null, nullish_pos);
        self.patch_b19(is_undef, nullish_pos);
        if !jump_if_true {
            let j_null = self.a.b_rel26();
            self.pc_patches.push((j_null, target));
        }

        let done_pos = self.a.pos();
        self.patch_b26(done_int, done_pos);
        self.patch_b26(done_bool, done_pos);
        self.patch_b26(done_slow, done_pos);
    }

    fn emit_loop_back(&mut self, target: u32) {
        // Skip decrement when fuel is unlimited (`u64::MAX`).
        self.a.mov_imm64(Reg::X9, u64::MAX);
        self.a.cmp_rr(FUEL, Reg::X9);
        let skip_dec = self.a.b_cond_rel19(Cond::Eq);

        let exhausted = self.a.cbz(FUEL);
        self.a.sub_imm12(FUEL, FUEL, 1);

        let do_jmp_pos = self.a.pos();
        self.patch_b19(skip_dec, do_jmp_pos);
        let j_target = self.a.b_rel26();
        self.pc_patches.push((j_target, target));

        let ex_pos = self.a.pos();
        self.patch_b19(exhausted, ex_pos);
        self.a.mov_imm64(Reg::X0, u64::from(target));
        self.a.str_u32(Reg::X0, CTX, OFF_RESUME_PC);
        let j_fuel = self.a.b_rel26();
        self.exit_fuel_patches.push(j_fuel);
    }

    fn emit_check_has_error(&mut self, pc: u32) {
        self.a.ldr_u32(Reg::X9, CTX, OFF_HAS_ERROR);
        let ok = self.a.cbz_w(Reg::X9);
        self.a.mov_imm64(Reg::X9, u64::from(pc));
        self.a.str_u32(Reg::X9, CTX, OFF_RESUME_PC);
        let j_err = self.a.b_rel26();
        self.exit_error_patches.push(j_err);
        let ok_pos = self.a.pos();
        self.patch_b19(ok, ok_pos);
    }

    fn emit_get_upvalue(&mut self, dst: u16, idx: u16) {
        self.a.str_u64(FUEL, CTX, OFF_FUEL);
        self.a.mov_rr(Reg::X0, CTX);
        self.a.mov_imm64(Reg::X1, u64::from(idx));
        self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
        self.a.ldr_u64(Reg::X16, Reg::X16, OFF_GET_UPVALUE);
        self.a.blr(Reg::X16);
        reload_cached_ptrs(&mut self.a);
        self.a.str_u64(Reg::X0, REGS, reg_off(dst));
    }

    fn emit_set_upvalue(&mut self, pc: u32, idx: u16, src: u16) {
        self.a.str_u64(FUEL, CTX, OFF_FUEL);
        self.a.ldr_u64(Reg::X2, REGS, reg_off(src));
        self.a.mov_rr(Reg::X0, CTX);
        self.a.mov_imm64(Reg::X1, u64::from(idx));
        self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
        self.a.ldr_u64(Reg::X16, Reg::X16, OFF_SET_UPVALUE);
        self.a.blr(Reg::X16);
        reload_cached_ptrs(&mut self.a);
        let ok = self.a.cbz_w(Reg::X0);
        self.a.mov_imm64(Reg::X9, u64::from(pc));
        self.a.str_u32(Reg::X9, CTX, OFF_RESUME_PC);
        let j_err = self.a.b_rel26();
        self.exit_error_patches.push(j_err);
        let ok_pos = self.a.pos();
        self.patch_b19(ok, ok_pos);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_call_op(
        &mut self,
        pc: u32,
        dst: u16,
        this_reg: Option<u16>,
        callee: u16,
        base: u16,
        argc: u16,
        call_ic_idx: u16,
    ) {
        if argc > 8 {
            self.emit_single_op(pc);
            return;
        }
        for i in 0..argc {
            self.a
                .ldr_u64(Reg::X0, REGS, reg_off(base.saturating_add(i)));
            self.a.str_u64(Reg::X0, Reg::Sp, usize::from(i) * 8);
        }
        self.a.str_u64(FUEL, CTX, OFF_FUEL);
        if let Some(tr) = this_reg {
            self.a.ldr_u64(Reg::X2, REGS, reg_off(tr));
        } else {
            self.a.mov_imm64(Reg::X2, TAG_UNDEFINED);
        }
        self.a.ldr_u64(Reg::X1, REGS, reg_off(callee));
        self.a.mov_rr(Reg::X0, CTX);
        self.a.add_imm12(Reg::X3, Reg::Sp, 0);
        self.a.mov_imm64(Reg::X4, u64::from(argc));
        self.a.mov_imm64(Reg::X5, u64::from(call_ic_idx));
        self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
        self.a.ldr_u64(Reg::X16, Reg::X16, OFF_CALL);
        self.a.blr(Reg::X16);
        reload_cached_ptrs(&mut self.a);
        self.emit_check_has_error(pc);
        self.a.str_u64(Reg::X0, REGS, reg_off(dst));
    }
}

/// Compiles `proto` to raw AArch64 (AAPCS64) machine-code bytes.
///
/// Returns `None` if the prototype is ineligible, exceeds the size budget, or
/// requires a branch displacement outside encoding range.
pub(crate) fn compile_baseline_arm64_bytes(
    proto: &FunctionProto,
    extra_boxed: &[u16],
) -> Option<Vec<u8>> {
    if proto.is_async
        || proto.is_generator
        || proto.has_rest
        || proto.arguments_reg.is_some()
        || proto.code.is_empty()
        || proto.reg_count == 0
        || proto.code.len() > MAX_BASELINE_ARM64_CODE_LEN
    {
        return None;
    }

    let boxed_regs = collect_boxed_regs(proto, extra_boxed);
    let mut e = Arm64BaselineEmitter::new(proto.code.len());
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
            OpCode::LoadThis { dst } => {
                e.a.ldr_u64(Reg::X0, CTX, OFF_THIS_BITS);
                e.a.str_u64(Reg::X0, REGS, reg_off(dst));
            }
            OpCode::Move { dst, src } => {
                e.a.ldr_u64(Reg::X0, REGS, reg_off(src));
                e.a.str_u64(Reg::X0, REGS, reg_off(dst));
            }
            OpCode::Jump { target } => {
                let j = e.a.b_rel26();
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
                e.a.ldr_u64(Reg::X0, REGS, reg_off(src));
                let j = e.a.b_rel26();
                e.exit_ok_patches.push(j);
            }
            OpCode::IncLocal { dst } => e.emit_inc_local(pc, dst),
            OpCode::Add { dst, a, b } | OpCode::AddInt { dst, a, b } => {
                e.emit_smi_binary(pc, dst, a, b, |asm| {
                    asm.adds_w(Reg::X0, Reg::X0, Reg::X1);
                    Some(asm.b_cond_rel19(Cond::Vs))
                });
            }
            OpCode::Sub { dst, a, b } => {
                e.emit_smi_binary(pc, dst, a, b, |asm| {
                    asm.subs_w(Reg::X0, Reg::X0, Reg::X1);
                    Some(asm.b_cond_rel19(Cond::Vs))
                });
            }
            OpCode::BitOr { dst, a, b } => {
                e.emit_smi_binary(pc, dst, a, b, |asm| {
                    asm.orr_w(Reg::X0, Reg::X0, Reg::X1);
                    None
                });
            }
            OpCode::BitAnd { dst, a, b } => {
                e.emit_smi_binary(pc, dst, a, b, |asm| {
                    asm.and_w(Reg::X0, Reg::X0, Reg::X1);
                    None
                });
            }
            OpCode::BitXor { dst, a, b } => {
                e.emit_smi_binary(pc, dst, a, b, |asm| {
                    asm.eor_w(Reg::X0, Reg::X0, Reg::X1);
                    None
                });
            }
            OpCode::Lt { dst, a, b } | OpCode::LessInt { dst, a, b } => {
                e.emit_smi_cmp(pc, dst, a, b, Cond::Lt);
            }
            OpCode::LtEq { dst, a, b } => {
                e.emit_smi_cmp(pc, dst, a, b, Cond::Le);
            }
            OpCode::Gt { dst, a, b } => {
                e.emit_smi_cmp(pc, dst, a, b, Cond::Gt);
            }
            OpCode::GtEq { dst, a, b } => {
                e.emit_smi_cmp(pc, dst, a, b, Cond::Ge);
            }
            OpCode::GetUpvalue { dst, idx } => e.emit_get_upvalue(dst, idx),
            OpCode::SetUpvalue { idx, src } => e.emit_set_upvalue(pc, idx, src),
            OpCode::Call {
                dst,
                callee,
                base,
                argc,
                call_ic_idx,
            } => e.emit_call_op(pc, dst, None, callee, base, argc, call_ic_idx),
            OpCode::CallMethod {
                dst,
                this_reg,
                callee,
                base,
                argc,
                call_ic_idx,
            } => e.emit_call_op(pc, dst, Some(this_reg), callee, base, argc, call_ic_idx),
            _ => e.emit_single_op(pc),
        }
    }

    // Implicit fallthrough return `undefined`.
    pc_offsets.push(e.a.pos());
    e.a.mov_imm64(Reg::X0, JsValue::undefined().to_bits());
    let j_fall = e.a.b_rel26();
    e.exit_ok_patches.push(j_fall);

    let end_fallback = *pc_offsets.get(proto.code.len())?;
    let pc_patches = std::mem::take(&mut e.pc_patches);
    for (patch_off, target_pc) in pc_patches {
        let target_off = pc_offsets
            .get(target_pc as usize)
            .copied()
            .unwrap_or(end_fallback);
        e.patch_b26(patch_off, target_off);
    }

    e.emit_exit_stubs();
    if !e.patch_ok || e.a.code.len() >= MAX_BASELINE_ARM64_CODE_LEN {
        return None;
    }
    Some(e.a.code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bytecode::Tier;

    fn words(code: &[u8]) -> Vec<u32> {
        code.as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect()
    }

    #[test]
    fn arm64_instruction_encodings_exact() {
        let mut a = Arm64Asm::with_capacity(128);
        a.stp_pre(Reg::X29, Reg::X30, Reg::Sp, -16);
        a.ldp_post(Reg::X29, Reg::X30, Reg::Sp, 16);
        a.mov_imm64(Reg::X0, 0);
        a.mov_imm64(Reg::X1, 0x1234_0000_5678_0000);
        a.ldr_u64(Reg::X2, Reg::X19, 16);
        a.str_u64(Reg::X2, Reg::X19, 24);
        a.adds_w(Reg::X0, Reg::X0, Reg::X1);
        let b_off = a.b_rel26();
        let bc_off = a.b_cond_rel19(Cond::Ne);
        let target = a.pos();
        a.blr(Reg::X16);
        a.ret();

        assert!(a.patch_b26(b_off, target));
        assert!(a.patch_b19(bc_off, target));
        // Misaligned patch must fail cleanly without panicking.
        assert!(!a.patch_b26(b_off + 2, target));
        assert!(!a.patch_b19(bc_off + 1, target));

        let w = words(&a.code);
        assert_eq!(w[0], 0xA9BF_7BFD); // stp x29, x30, [sp, #-16]!
        assert_eq!(w[1], 0xA8C1_7BFD); // ldp x29, x30, [sp], #16
        assert_eq!(w[2], 0xD280_0000); // movz x0, #0
        assert_eq!(w[3], 0xD2AA_CF01); // movz x1, #0x5678, lsl #16
        assert_eq!(w[4], 0xF2E2_4681); // movk x1, #0x1234, lsl #48
        assert_eq!(w[5], 0xF940_0A62); // ldr x2, [x19, #16]
        assert_eq!(w[6], 0xF900_0E62); // str x2, [x19, #24]
        assert_eq!(w[7], 0x2B01_0000); // adds w0, w0, w1
        assert_eq!(w[8], 0x1400_0002); // b +8 (2 words forward)
        assert_eq!(w[9], 0x5400_0021); // b.ne +4 (1 word forward)
        assert_eq!(w[10], 0xD63F_0200); // blr x16
        assert_eq!(w[11], 0xD65F_03C0); // ret
    }

    #[test]
    fn arm64_baseline_compiles_realistic_proto() {
        let proto = FunctionProto {
            name: Some("arm64_smoke".to_owned()),
            param_count: 1,
            has_rest: false,
            reg_count: 6,
            is_async: false,
            is_generator: false,
            is_arrow: false,
            is_strict: false,
            arguments_reg: None,
            code: std::sync::Arc::new(vec![
                OpCode::LoadSmi { dst: 1, val: 0 },
                OpCode::LoadConst { dst: 2, idx: 0 },
                OpCode::LoadThis { dst: 3 },
                OpCode::Lt { dst: 4, a: 1, b: 0 },
                OpCode::JumpIfFalse { cond: 4, target: 9 },
                OpCode::AddInt { dst: 1, a: 1, b: 2 },
                OpCode::IncLocal { dst: 1 },
                OpCode::PushTry {
                    catch_target: 11,
                    catch_reg: 5,
                    finally_target: u32::MAX,
                },
                OpCode::Call {
                    dst: 5,
                    callee: 3,
                    base: 1,
                    argc: 1,
                    call_ic_idx: 0,
                },
                OpCode::LoopBack { target: 3 },
                OpCode::PopTry,
                OpCode::Return { src: 1 },
            ]),
            constants: std::sync::Arc::new(vec![Constant::Number(1.0)]),
            upvalues: Vec::new(),
            ics: Vec::new(),
            live_proto_ics: Box::new([]),
            call_ics: Vec::new(),
            template_sites: Vec::new(),
            tier: Tier::Tier0,
            hotness: 0,
            ic_epoch: 0,
            index_feedback: Vec::new(),
            has_loop: true,
            lazy_body: None,
        };

        let compiled = compile_baseline_arm64_bytes(&proto, &[1]);
        assert!(compiled.is_some());
        if let Some(bytes) = compiled {
            assert!(!bytes.is_empty());
            assert_eq!(bytes.len() % 4, 0);
            assert!(bytes.len() < MAX_BASELINE_ARM64_CODE_LEN);
            let tail = &bytes[bytes.len() - 4..];
            let last_word = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
            assert_eq!(last_word, 0xD65F_03C0);
        }
    }
}
