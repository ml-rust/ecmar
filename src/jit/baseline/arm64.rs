//! Zero-dependency AArch64 (AAPCS64) 32-bit fixed-width instruction encoder
//! and linear baseline JIT backend.
//!
//! Compiled unconditionally under `#[cfg(feature = "jit")]` so encoding and
//! codegen invariants are type-checked and unit-tested on x86-64 hosts as well
//! as native AArch64 targets.

#![cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]

use std::mem::offset_of;

use crate::bytecode::{Constant, FunctionProto, OpCode};
use crate::heap::{
    FAST_META_ARRAY, FAST_META_NO_PROTO, FastSlotMeta, GEN_OLD, GEN_YOUNG, INLINE_PROP_SLOTS,
};
use crate::ic::GlobalIcSlot;
use crate::ic::{CallTarget, LiveProtoIc};
use crate::jit::baseline::compiler::touches_boxed;
use crate::jit::cranelift::{
    JIT_STATUS_BAILOUT, JIT_STATUS_ERROR, JIT_STATUS_FUEL_EXHAUSTED, JIT_STATUS_OK_INT,
    collect_boxed_regs,
};
use crate::jit::runtime::{
    JitContext, JitHelpers, SINGLE_OP_BAILOUT, SINGLE_OP_OK, SINGLE_OP_RETURN,
};
use crate::value::{HeapKind, JsValue};
use crate::vm::GlobalIcEntry;

const MAX_BASELINE_ARM64_CODE_LEN: usize = 16_384;

const TAG_MASK: u64 = 0xffff_0000_0000_0000;
const TAG_INT: u64 = 0xfff9_0000_0000_0000;
const TAG_BOOL: u64 = 0xfffa_0000_0000_0000;
const TAG_NULL: u64 = 0xfffb_0000_0000_0000;
const TAG_UNDEFINED: u64 = 0xfffc_0000_0000_0000;
const TAG_EMPTY: u64 = 0xfffe_0000_0000_0000;
const STRING_HANDLE_PREFIX: u64 = 0xfffd_0000;
const OBJECT_HANDLE_PREFIX: u64 = 0xfffd_0001;
const ARRAY_HANDLE_PREFIX: u64 = 0xfffd_0002;
const REGEXP_HANDLE_PREFIX: u64 = 0xfffd_000b;
const CONTEXT_HANDLE_PREFIX: u64 = 0xfffd_0016;
const TAG_HANDLE_HIGH16: u64 = 0xfffd;

const _: () = assert!(std::mem::size_of::<FastSlotMeta>() == 24);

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
#[derive(Debug)]
pub struct Arm64Asm {
    /// Emitted machine-code bytes (always a multiple of 4).
    pub code: Vec<u8>,
    /// Current bytecode PC being lowered (`u32::MAX` outside the bytecode loop).
    pub current_pc: u32,
    /// Exact return-address offsets recorded for calls emitted while `current_pc != u32::MAX`.
    pub call_sites: Vec<crate::jit::CallSiteEntry>,
}

impl Default for Arm64Asm {
    fn default() -> Self {
        Self::with_capacity(0)
    }
}

impl Arm64Asm {
    /// Creates an empty assembler buffer with pre-allocated byte capacity.
    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            code: Vec::with_capacity(cap),
            current_pc: u32::MAX,
            call_sites: Vec::new(),
        }
    }

    #[inline]
    fn record_call_site(&mut self) {
        if self.current_pc != u32::MAX
            && let Ok(ret_off) = u32::try_from(self.code.len())
        {
            self.call_sites.push(crate::jit::CallSiteEntry {
                start_off: ret_off,
                end_off: ret_off,
                pc: self.current_pc,
                inline_chain_id: u32::MAX,
            });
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

    /// `ASR Xd, Xn, #shift` (`SBFM Xd, Xn, shift, 63`).
    #[inline]
    pub fn asr_imm(&mut self, rd: Reg, rn: Reg, shift: u8) {
        debug_assert!(shift < 64);
        let immr = u32::from(shift & 63);
        self.emit(0x9340_0000 | (immr << 16) | (63 << 10) | ((rn as u32) << 5) | (rd as u32));
    }

    /// `NEG Wd, Wm` (`SUB Wd, WZR, Wm`).
    #[inline]
    pub fn neg_w(&mut self, rd: Reg, rm: Reg) {
        self.emit(0x4B00_03E0 | ((rm as u32) << 16) | (rd as u32));
    }

    /// `LDR Xt, [Xn, Xm]` (64-bit load with unscaled 64-bit register offset).
    #[inline]
    pub fn ldr_u64_reg_off(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0xF860_6800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rt as u32));
    }

    /// `STR Xt, [Xn, Xm]` (64-bit store with unscaled 64-bit register offset).
    #[inline]
    pub fn str_u64_reg_off(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0xF820_6800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rt as u32));
    }

    /// `CMP Xn, Xm` (`SUBS XZR, Xn, Xm`).
    #[inline]
    pub fn cmp_rr(&mut self, rn: Reg, rm: Reg) {
        self.emit(0xEB00_001F | ((rm as u32) << 16) | ((rn as u32) << 5));
    }

    /// `CMP Xn, Wm, SXTW` (`SUBS XZR, Xn, Wm, SXTW`) for signed 32-bit multiply overflow check.
    #[inline]
    pub fn cmp_x_sxtw(&mut self, rn: Reg, rm: Reg) {
        self.emit(0xEB20_C01F | ((rm as u32) << 16) | ((rn as u32) << 5));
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
        self.record_call_site();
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
const OFF_FAST_META_LEN: usize = offset_of!(JitContext, fast_meta_len);
const OFF_INLINE_SLOTS_PTR: usize = offset_of!(JitContext, inline_slots_ptr);
const OFF_SLOT_GEN_PTR: usize = offset_of!(JitContext, slot_gen_ptr);
const OFF_GLOBAL_EPOCH_PTR: usize = offset_of!(JitContext, global_epoch_ptr);
const OFF_ARRAY_PROPS_LEN_PTR: usize = offset_of!(JitContext, array_props_len_ptr);
const OFF_STRING_PROTO_IDX: usize = offset_of!(JitContext, string_proto_idx);
const OFF_PROTO_ID: usize = offset_of!(JitContext, proto_id);
const OFF_REG_COUNT: usize = offset_of!(JitContext, reg_count);
const OFF_TYPEOF_BITS: usize = offset_of!(JitContext, typeof_bits);
const OFF_GLOBAL_ICS_PTR: usize = offset_of!(JitContext, global_ics_ptr);
const OFF_GLOBAL_ICS_LEN: usize = offset_of!(JitContext, global_ics_len);
const OFF_THIS_BITS: usize = offset_of!(JitContext, this_bits);
const OFF_FUEL: usize = offset_of!(JitContext, fuel);
const OFF_STOP_WORD_PTR: usize = offset_of!(JitContext, stop_word_ptr);
const OFF_OUT_BITS: usize = offset_of!(JitContext, out_bits);
const OFF_RESUME_PC: usize = offset_of!(JitContext, resume_pc);
const OFF_CONTEXT_BITS: usize = offset_of!(JitContext, context_bits);
const OFF_HELPERS: usize = offset_of!(JitContext, helpers);
const OFF_FAST_STATUS: usize = offset_of!(JitContext, fast_status);
const OFF_JIT_FP: usize = offset_of!(JitContext, jit_fp);
const OFF_ARENA_BASE: usize = offset_of!(JitContext, arena_base);
const OFF_ARENA_MASK: usize = offset_of!(JitContext, arena_mask);

const OFF_EXEC_SINGLE_OP: usize = offset_of!(JitHelpers, exec_single_op);
const OFF_IS_TRUTHY: usize = offset_of!(JitHelpers, is_truthy);
const OFF_LOAD_CTX: usize = offset_of!(JitHelpers, load_ctx);
const OFF_STORE_CTX: usize = offset_of!(JitHelpers, store_ctx);
const OFF_LOAD_CONST_STR: usize = offset_of!(JitHelpers, load_const_str);
const OFF_GET_GLOBAL: usize = offset_of!(JitHelpers, get_global);
const OFF_SET_GLOBAL: usize = offset_of!(JitHelpers, set_global);
const OFF_GET_PROP: usize = offset_of!(JitHelpers, get_prop);
const OFF_SET_PROP: usize = offset_of!(JitHelpers, set_prop);
const OFF_DEFINE_OWN_PROP: usize = offset_of!(JitHelpers, define_own_prop);
const OFF_GET_INDEX: usize = offset_of!(JitHelpers, get_index);
const OFF_SET_INDEX: usize = offset_of!(JitHelpers, set_index);
const OFF_DEFINE_OWN_INDEX: usize = offset_of!(JitHelpers, define_own_index);
const OFF_CALL: usize = offset_of!(JitHelpers, call);
const OFF_CALL_HOST_METHOD: usize = offset_of!(JitHelpers, call_host_method);
const OFF_CALL_FAST_HOST: usize = offset_of!(JitHelpers, call_fast_host);
const OFF_CALL_FAST_GETTER: usize = offset_of!(JitHelpers, call_fast_getter);
const OFF_TYPEOF_VAL: usize = offset_of!(JitHelpers, typeof_val);
const OFF_NEW_OBJECT: usize = offset_of!(JitHelpers, new_object);
const OFF_NEW_ARRAY: usize = offset_of!(JitHelpers, new_array);
const OFF_STR_EQ: usize = offset_of!(JitHelpers, str_eq);
const OFF_WRITE_BARRIER: usize = offset_of!(JitHelpers, write_barrier);
const OFF_BARRIER_CELL: usize = offset_of!(JitHelpers, barrier_cell);

// Arena cell header layout (§3.2, little-endian 64-bit).
const ARENA_HDR_SHAPE_OFF: usize = 0;
const ARENA_HDR_STATE_OFF: usize = 5;
const ARENA_HDR_FLAGS_OFF: usize = 7;
const ARENA_HDR_PROTO_OFF: usize = 8;
const ARENA_HDR_STORAGE_OFF: usize = 12;
const ARENA_HDR_PAYLOAD_OFF: usize = 16;
const ARENA_OBJ_SLOT_LEN_OFF: usize = ARENA_HDR_PAYLOAD_OFF + INLINE_PROP_SLOTS * 8;
const ARENA_SLOTS_DATA_OFF: usize = 24;
const ARENA_CELL_STATE_OLD: u64 = 2;
const ARENA_FLAG_FROZEN: u64 = 1 << 1;
const ARENA_FLAG_IS_PROTOTYPE: u64 = 1 << 2;
const ARENA_FLAG_DICT_MODE: u64 = 1 << 3;

const OFF_LP_CELL_PTR: usize = offset_of!(LiveProtoIc, cell_ptr);
const OFF_LP_EXP_VER: usize = offset_of!(LiveProtoIc, expected_version);
const OFF_LP_EXPECTED_PROTO: usize = offset_of!(LiveProtoIc, expected_proto_idx);
const OFF_LP_HOLDER_IDX: usize = offset_of!(LiveProtoIc, holder_idx);
const OFF_LP_HOLDER_SLOT: usize = offset_of!(LiveProtoIc, holder_slot);
const OFF_LP_GETTER_PROTO_ID: usize = offset_of!(LiveProtoIc, getter_proto_id);
const OFF_LP_FAST_GETTER_ID: usize = offset_of!(LiveProtoIc, fast_getter_id);
const OFF_LP_RECV_SHAPE: usize = offset_of!(LiveProtoIc, receiver_shape);

const OFF_FM_SHAPE: usize = offset_of!(FastSlotMeta, shape_or_tag);
const OFF_FM_LEN: usize = offset_of!(FastSlotMeta, len);
const OFF_FM_PROTO_INDEX: usize = offset_of!(FastSlotMeta, proto_index);
const OFF_FM_DATA_PTR: usize = offset_of!(FastSlotMeta, data_ptr);

const OFF_GIC_E0_EPOCH: usize = offset_of!(GlobalIcSlot, e0) + offset_of!(GlobalIcEntry, epoch);
const OFF_GIC_E0_VALUE: usize = offset_of!(GlobalIcSlot, e0) + offset_of!(GlobalIcEntry, value);
const OFF_GIC_E1_EPOCH: usize = offset_of!(GlobalIcSlot, e1) + offset_of!(GlobalIcEntry, epoch);
const OFF_GIC_E1_VALUE: usize = offset_of!(GlobalIcSlot, e1) + offset_of!(GlobalIcEntry, value);
const SIZE_GLOBAL_IC: usize = std::mem::size_of::<GlobalIcSlot>();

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

    fn emit_prologue(&mut self, proto_id: u32, reg_count: u16) {
        // Save callee-saved pairs (64 bytes, 16-byte aligned).
        self.a.stp_pre(Reg::X29, Reg::X30, Reg::Sp, -16);
        self.a.mov_rr(Reg::X29, Reg::Sp);
        self.a.stp_pre(Reg::X19, Reg::X20, Reg::Sp, -16);
        self.a.stp_pre(Reg::X21, Reg::X22, Reg::Sp, -16);
        self.a.stp_pre(Reg::X23, Reg::X24, Reg::Sp, -16);
        // Reserve 64-byte inline call argument buffer `[sp + 0..64]`.
        self.a.sub_sp_imm12(64);
        self.a.mov_rr(CTX, Reg::X0);
        self.a.str_u64(Reg::X29, CTX, OFF_JIT_FP);
        if proto_id != u32::MAX {
            self.a.mov_imm64(Reg::X9, u64::from(proto_id));
            self.a.str_u32(Reg::X9, CTX, OFF_PROTO_ID);
        }
        self.a.mov_imm64(Reg::X9, u64::from(reg_count));
        self.a.str_u64(Reg::X9, CTX, OFF_REG_COUNT);
        reload_cached_ptrs(&mut self.a);
    }

    fn emit_epilogue_restore_ret(&mut self) {
        self.a.ldr_u64(Reg::X9, Reg::X29, 0);
        self.a.str_u64(Reg::X9, CTX, OFF_JIT_FP);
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
        self.a.mov_imm64(Reg::X9, 1);
        self.a
            .str_u32(Reg::X9, CTX, offset_of!(JitContext, resume_pc_is_next));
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
    fn emit_dec_local(&mut self, pc: u32, dst: u16) {
        self.a.ldr_u64(Reg::X0, REGS, reg_off(dst));
        self.a.mov_imm64(Reg::X9, TAG_MASK);
        self.a.mov_imm64(Reg::X10, TAG_INT);
        let s1 = self.emit_guard_smi(Reg::X0, Reg::X2, Reg::X9, Reg::X10);
        self.a.mov_imm64(Reg::X1, 1);
        self.a.subs_w(Reg::X0, Reg::X0, Reg::X1);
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

    fn emit_to_numeric(&mut self, pc: u32, dst: u16, src: u16) {
        self.a.ldr_u64(Reg::X0, REGS, reg_off(src));
        self.a.mov_imm64(Reg::X9, TAG_MASK);
        self.a.and_rr(Reg::X2, Reg::X0, Reg::X9);
        self.a.mov_imm64(Reg::X10, TAG_INT);
        self.a.cmp_rr(Reg::X2, Reg::X10);
        let slow = self.a.b_cond_rel19(Cond::Hi);
        self.a.str_u64(Reg::X0, REGS, reg_off(dst));
        let j_done = self.a.b_rel26();

        let slow_pos = self.a.pos();
        self.patch_b19(slow, slow_pos);
        self.emit_single_op(pc);

        let done_pos = self.a.pos();
        self.patch_b26(j_done, done_pos);
    }

    fn emit_branch_truthy(
        &mut self,
        cond_reg: u16,
        target: u32,
        jump_if_true: bool,
        is_backedge: bool,
    ) {
        let mut taken_patches = Vec::new();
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
        if is_backedge {
            taken_patches.push(j_int_b26);
        } else {
            self.pc_patches.push((j_int_b26, target));
        }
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
        if is_backedge {
            taken_patches.push(j_bool_b26);
        } else {
            self.pc_patches.push((j_bool_b26, target));
        }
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
        if is_backedge {
            taken_patches.push(j_slow_b26);
        } else {
            self.pc_patches.push((j_slow_b26, target));
        }
        let done_slow = self.a.b_rel26();

        let nullish_pos = self.a.pos();
        self.patch_b19(is_null, nullish_pos);
        self.patch_b19(is_undef, nullish_pos);
        if is_backedge {
            let skip_null = if jump_if_true {
                Some(self.a.b_rel26())
            } else {
                None
            };
            let taken_pos = self.a.pos();
            for p in taken_patches {
                self.patch_b26(p, taken_pos);
            }
            self.emit_stop_check(target);
            let j_target = self.a.b_rel26();
            self.pc_patches.push((j_target, target));
            if let Some(skip) = skip_null {
                let done_pos = self.a.pos();
                self.patch_b26(skip, done_pos);
            }
        } else if !jump_if_true {
            let j_null = self.a.b_rel26();
            self.pc_patches.push((j_null, target));
        }

        let done_pos = self.a.pos();
        self.patch_b26(done_int, done_pos);
        self.patch_b26(done_bool, done_pos);
        self.patch_b26(done_slow, done_pos);
    }

    fn emit_stop_check(&mut self, target: u32) {
        self.a.ldr_u64(Reg::X9, CTX, OFF_STOP_WORD_PTR);
        self.a.ldr_u64(Reg::X9, Reg::X9, 0);
        self.a.mov_imm64(Reg::X10, 1);
        self.a.tst_rr(Reg::X9, Reg::X10);
        let stopped = self.a.b_cond_rel19(Cond::Ne);
        let cont = self.a.b_rel26();

        let stop_pos = self.a.pos();
        self.patch_b19(stopped, stop_pos);
        self.a.mov_imm64(Reg::X0, u64::from(target));
        self.a.str_u32(Reg::X0, CTX, OFF_RESUME_PC);
        let j_fuel = self.a.b_rel26();
        self.exit_fuel_patches.push(j_fuel);

        let cont_pos = self.a.pos();
        self.patch_b26(cont, cont_pos);
    }

    fn emit_loop_back(&mut self, target: u32) {
        self.emit_stop_check(target);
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

    fn emit_load_ctx(&mut self, pc: u32, dst: u16, depth: u16, slot: u16, checked: bool) {
        let mut j_done = None;
        let mut miss = Vec::new();
        if depth <= 8 && usize::from(slot).checked_mul(8).is_some() {
            self.a.ldr_u64(Reg::X0, CTX, OFF_CONTEXT_BITS);
            self.a.lsr_imm(Reg::X9, Reg::X0, 32);
            self.a.mov_imm64(Reg::X10, CONTEXT_HANDLE_PREFIX);
            self.a.cmp_rr(Reg::X9, Reg::X10);
            miss.push(self.a.b_cond_rel19(Cond::Ne));

            self.a.mov_imm64(Reg::X10, 0xFFFF_FFFF);
            self.a.and_rr(Reg::X8, Reg::X0, Reg::X10);
            self.emit_arena_hdr(Reg::X8, Reg::X2, Reg::X9, &mut miss);

            for _ in 0..depth {
                self.a.ldr_u32(Reg::X8, Reg::X2, ARENA_HDR_PROTO_OFF);
                self.emit_arena_hdr(Reg::X8, Reg::X2, Reg::X9, &mut miss);
            }

            // Guard `slot < len` where `len = *(u32*)(ctx_hdr + 12)`.
            self.a.ldr_u32(Reg::X9, Reg::X2, ARENA_HDR_STORAGE_OFF);
            self.a.mov_imm64(Reg::X10, u64::from(slot));
            self.a.cmp_w(Reg::X9, Reg::X10);
            miss.push(self.a.b_cond_rel19(Cond::Ls));

            let slot_off = ARENA_HDR_PAYLOAD_OFF + usize::from(slot) * 8;
            self.a.ldr_u64(Reg::X0, Reg::X2, slot_off);
            self.a.mov_imm64(Reg::X10, TAG_EMPTY);
            self.a.cmp_rr(Reg::X0, Reg::X10);
            if checked {
                miss.push(self.a.b_cond_rel19(Cond::Eq));
            } else {
                let not_empty = self.a.b_cond_rel19(Cond::Ne);
                self.a.mov_imm64(Reg::X0, TAG_UNDEFINED);
                let not_empty_pos = self.a.pos();
                self.patch_b19(not_empty, not_empty_pos);
            }

            self.a.str_u64(Reg::X0, REGS, reg_off(dst));
            j_done = Some(self.a.b_rel26());
        }

        let slow_pos = self.a.pos();
        for p in miss {
            self.patch_b19(p, slow_pos);
        }
        if checked {
            self.emit_single_op(pc);
        } else {
            self.a.str_u64(FUEL, CTX, OFF_FUEL);
            self.a.mov_rr(Reg::X0, CTX);
            self.a.mov_imm64(Reg::X1, u64::from(depth));
            self.a.mov_imm64(Reg::X2, u64::from(slot));
            self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
            self.a.ldr_u64(Reg::X16, Reg::X16, OFF_LOAD_CTX);
            self.a.blr(Reg::X16);
            reload_cached_ptrs(&mut self.a);
            self.a.str_u64(Reg::X0, REGS, reg_off(dst));
        }

        if let Some(j) = j_done {
            let done_pos = self.a.pos();
            self.patch_b26(j, done_pos);
        }
    }

    fn emit_store_ctx(&mut self, pc: u32, depth: u16, slot: u16, src: u16, checked: bool) {
        let mut j_done = None;
        let mut miss = Vec::new();
        if depth <= 8 && usize::from(slot).checked_mul(8).is_some() {
            self.a.ldr_u64(Reg::X0, CTX, OFF_CONTEXT_BITS);
            self.a.lsr_imm(Reg::X9, Reg::X0, 32);
            self.a.mov_imm64(Reg::X10, CONTEXT_HANDLE_PREFIX);
            self.a.cmp_rr(Reg::X9, Reg::X10);
            miss.push(self.a.b_cond_rel19(Cond::Ne));

            self.a.mov_imm64(Reg::X10, 0xFFFF_FFFF);
            self.a.and_rr(Reg::X8, Reg::X0, Reg::X10);
            self.emit_arena_hdr(Reg::X8, Reg::X2, Reg::X9, &mut miss);

            for _ in 0..depth {
                self.a.ldr_u32(Reg::X8, Reg::X2, ARENA_HDR_PROTO_OFF);
                self.emit_arena_hdr(Reg::X8, Reg::X2, Reg::X9, &mut miss);
            }

            // Guard `slot < len` where `len = *(u32*)(ctx_hdr + 12)`.
            self.a.ldr_u32(Reg::X9, Reg::X2, ARENA_HDR_STORAGE_OFF);
            self.a.mov_imm64(Reg::X10, u64::from(slot));
            self.a.cmp_w(Reg::X9, Reg::X10);
            miss.push(self.a.b_cond_rel19(Cond::Ls));

            let slot_off = ARENA_HDR_PAYLOAD_OFF + usize::from(slot) * 8;
            if checked {
                self.a.ldr_u64(Reg::X0, Reg::X2, slot_off);
                self.a.mov_imm64(Reg::X10, TAG_EMPTY);
                self.a.cmp_rr(Reg::X0, Reg::X10);
                miss.push(self.a.b_cond_rel19(Cond::Eq));
            }
            self.a.ldr_u64(Reg::X3, REGS, reg_off(src));
            self.a.str_u64(Reg::X3, Reg::X2, slot_off);
            self.emit_arena_write_barrier(Reg::X8, Reg::X2, Reg::X3);
            j_done = Some(self.a.b_rel26());
        }

        let slow_pos = self.a.pos();
        for p in miss {
            self.patch_b19(p, slow_pos);
        }
        if checked {
            self.emit_single_op(pc);
        } else {
            self.a.str_u64(FUEL, CTX, OFF_FUEL);
            self.a.ldr_u64(Reg::X3, REGS, reg_off(src));
            self.a.mov_rr(Reg::X0, CTX);
            self.a.mov_imm64(Reg::X1, u64::from(depth));
            self.a.mov_imm64(Reg::X2, u64::from(slot));
            self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
            self.a.ldr_u64(Reg::X16, Reg::X16, OFF_STORE_CTX);
            self.a.blr(Reg::X16);
            reload_cached_ptrs(&mut self.a);
            self.emit_check_i32_error(pc);
        }

        if let Some(j) = j_done {
            let done_pos = self.a.pos();
            self.patch_b26(j, done_pos);
        }
    }

    /// Checks `w0 != 0` after an `i32`-returning helper; sets `resume_pc = pc` on error.
    fn emit_check_i32_error(&mut self, pc: u32) {
        let ok = self.a.cbz_w(Reg::X0);
        self.a.mov_imm64(Reg::X9, u64::from(pc));
        self.a.str_u32(Reg::X9, CTX, OFF_RESUME_PC);
        let j_err = self.a.b_rel26();
        self.exit_error_patches.push(j_err);
        let ok_pos = self.a.pos();
        self.patch_b19(ok, ok_pos);
    }

    /// Emits an inline generational write barrier after storing `val` into `obj_idx`.
    /// Preserves `CTX`, `REGS`, `FAST_META`, `INLINE_SLOTS`, and `FUEL`.
    fn emit_write_barrier(&mut self, obj_idx: Reg, val: Reg) {
        // Skip unless `(val >> 48) == TAG_HANDLE_HIGH16`.
        self.a.lsr_imm(Reg::X9, val, 48);
        self.a.mov_imm64(Reg::X10, TAG_HANDLE_HIGH16);
        self.a.cmp_rr(Reg::X9, Reg::X10);
        let skip1 = self.a.b_cond_rel19(Cond::Ne);

        // Load slot generation table; skip unless `sg[obj_idx] == GEN_OLD`.
        self.a.ldr_u64(Reg::X10, CTX, OFF_SLOT_GEN_PTR);
        self.a.add_rr(Reg::X9, Reg::X10, obj_idx);
        self.a.ldrb_u8(Reg::X9, Reg::X9, 0);
        self.a.mov_imm64(Reg::X11, u64::from(GEN_OLD));
        self.a.cmp_w(Reg::X9, Reg::X11);
        let skip2 = self.a.b_cond_rel19(Cond::Ne);

        // Skip unless `sg[val as u32] == GEN_YOUNG`.
        self.a.mov_imm64(Reg::X11, 0xFFFF_FFFF);
        self.a.and_rr(Reg::X9, val, Reg::X11);
        self.a.add_rr(Reg::X9, Reg::X10, Reg::X9);
        self.a.ldrb_u8(Reg::X9, Reg::X9, 0);
        self.a.mov_imm64(Reg::X11, u64::from(GEN_YOUNG));
        self.a.cmp_w(Reg::X9, Reg::X11);
        let skip3 = self.a.b_cond_rel19(Cond::Ne);

        // `write_barrier` cannot throw or trigger GC: no fuel flush / pointer reload needed.
        self.a.mov_rr(Reg::X1, obj_idx);
        self.a.mov_rr(Reg::X0, CTX);
        self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
        self.a.ldr_u64(Reg::X16, Reg::X16, OFF_WRITE_BARRIER);
        self.a.blr(Reg::X16);

        let done = self.a.pos();
        self.patch_b19(skip1, done);
        self.patch_b19(skip2, done);
        self.patch_b19(skip3, done);
    }

    /// Computes `out_hdr = arena_base + ((cell & arena_mask) as u64) * 8`.
    /// Guards `cell != 0` and `arena_base != null`, branching to `miss` otherwise.
    /// Clobbers `X16` and `tmp`. `out_hdr` must not alias `cell` if the caller needs `cell`.
    fn emit_arena_hdr(&mut self, cell: Reg, out_hdr: Reg, tmp: Reg, miss: &mut Vec<usize>) {
        miss.push(self.a.cbz_w(cell));
        self.a.ldr_u64(out_hdr, CTX, OFF_ARENA_BASE);
        miss.push(self.a.cbz(out_hdr));
        self.a.ldr_u32(tmp, CTX, OFF_ARENA_MASK);
        self.a.and_w(tmp, cell, tmp);
        self.a.lsl_imm(tmp, tmp, 3);
        self.a.add_rr(out_hdr, out_hdr, tmp);
    }

    /// Emits an inline sticky-mark write barrier after storing `val` into `cell` (header `hdr`).
    /// Calls `JitHelpers::barrier_cell(ctx, cell as u32)` when `(val >> 48) == 0xfffd` and
    /// `*(u8*)(hdr + 5) == CellState::Old (2)`.
    /// Preserves `CTX`, `REGS`, `FAST_META`, `INLINE_SLOTS`, and `FUEL`.
    /// Clobbers `X9`, `X10`, `X0`, `X1`, and `X16` (must not alias `cell`, `hdr`, or `val`).
    fn emit_arena_write_barrier(&mut self, cell: Reg, hdr: Reg, val: Reg) {
        self.a.lsr_imm(Reg::X9, val, 48);
        self.a.mov_imm64(Reg::X10, TAG_HANDLE_HIGH16);
        self.a.cmp_rr(Reg::X9, Reg::X10);
        let skip1 = self.a.b_cond_rel19(Cond::Ne);

        self.a.ldrb_u8(Reg::X9, hdr, ARENA_HDR_STATE_OFF);
        self.a.mov_imm64(Reg::X10, ARENA_CELL_STATE_OLD);
        self.a.cmp_w(Reg::X9, Reg::X10);
        let skip2 = self.a.b_cond_rel19(Cond::Ne);

        // `barrier_cell` cannot throw or trigger GC: no fuel flush / pointer reload needed.
        if cell != Reg::X1 {
            self.a.mov_rr(Reg::X1, cell);
        }
        self.a.mov_rr(Reg::X0, CTX);
        self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
        self.a.ldr_u64(Reg::X16, Reg::X16, OFF_BARRIER_CELL);
        self.a.blr(Reg::X16);

        let done = self.a.pos();
        self.patch_b19(skip1, done);
        self.patch_b19(skip2, done);
    }

    /// Checks `obj_v` (`X0`) matches `prefix` and `obj_idx < fast_meta_len`.
    /// On hit, leaves zero-extended `obj_idx` in `X8` and `&fast_meta[obj_idx]` in `X2`.
    fn emit_load_fast_meta_addr(&mut self, prefix: u64, miss: &mut Vec<usize>) {
        self.a.lsr_imm(Reg::X9, Reg::X0, 32);
        self.a.mov_imm64(Reg::X10, prefix);
        self.a.cmp_rr(Reg::X9, Reg::X10);
        miss.push(self.a.b_cond_rel19(Cond::Ne));

        self.a.mov_imm64(Reg::X10, 0xFFFF_FFFF);
        self.a.and_rr(Reg::X8, Reg::X0, Reg::X10);

        self.a.ldr_u64(Reg::X9, CTX, OFF_FAST_META_LEN);
        self.a.cmp_rr(Reg::X8, Reg::X9);
        miss.push(self.a.b_cond_rel19(Cond::Cs));

        // FastSlotMeta is 24 bytes: obj_idx * 24 = (obj_idx * 3) << 3.
        self.a.lsl_imm(Reg::X2, Reg::X8, 1);
        self.a.add_rr(Reg::X2, Reg::X2, Reg::X8);
        self.a.lsl_imm(Reg::X2, Reg::X2, 3);
        self.a.add_rr(Reg::X2, Reg::X2, FAST_META);
    }

    fn emit_load_const_str(&mut self, pc: u32, dst: u16, idx: u16) {
        self.a.str_u64(FUEL, CTX, OFF_FUEL);
        self.a.mov_rr(Reg::X0, CTX);
        self.a.mov_imm64(Reg::X1, u64::from(idx));
        self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
        self.a.ldr_u64(Reg::X16, Reg::X16, OFF_LOAD_CONST_STR);
        self.a.blr(Reg::X16);
        reload_cached_ptrs(&mut self.a);
        self.emit_check_has_error(pc);
        self.a.str_u64(Reg::X0, REGS, reg_off(dst));
    }

    fn emit_get_global(&mut self, proto: &FunctionProto, pc: u32, dst: u16, name_idx: u16) {
        self.a.ldr_u64(Reg::X0, CTX, OFF_GLOBAL_ICS_LEN);
        self.a.mov_imm64(Reg::X1, u64::from(name_idx));
        self.a.cmp_rr(Reg::X1, Reg::X0);
        let s1 = self.a.b_cond_rel19(Cond::Cs);

        self.a.ldr_u64(Reg::X2, CTX, OFF_GLOBAL_EPOCH_PTR);
        self.a.ldr_u64(Reg::X2, Reg::X2, 0);
        let s2 = self.a.cbz(Reg::X2);

        let byte_off = usize::from(name_idx) * SIZE_GLOBAL_IC;
        self.a.ldr_u64(Reg::X0, CTX, OFF_GLOBAL_ICS_PTR);
        self.a
            .ldr_u64(Reg::X1, Reg::X0, byte_off + OFF_GIC_E0_EPOCH);
        self.a.cmp_rr(Reg::X1, Reg::X2);
        let j_hit0 = self.a.b_cond_rel19(Cond::Eq);

        self.a
            .ldr_u64(Reg::X1, Reg::X0, byte_off + OFF_GIC_E1_EPOCH);
        self.a.cmp_rr(Reg::X1, Reg::X2);
        let s3 = self.a.b_cond_rel19(Cond::Ne);

        self.a
            .ldr_u64(Reg::X0, Reg::X0, byte_off + OFF_GIC_E1_VALUE);
        self.a.str_u64(Reg::X0, REGS, reg_off(dst));
        let j_done1 = self.a.b_rel26();

        let hit0_pos = self.a.pos();
        self.patch_b19(j_hit0, hit0_pos);
        self.a
            .ldr_u64(Reg::X0, Reg::X0, byte_off + OFF_GIC_E0_VALUE);
        self.a.str_u64(Reg::X0, REGS, reg_off(dst));
        let j_done = self.a.b_rel26();

        let slow_pos = self.a.pos();
        self.patch_b19(s1, slow_pos);
        self.patch_b19(s2, slow_pos);
        self.patch_b19(s3, slow_pos);
        let allow_missing_for_typeof = matches!(
            proto.code.get((pc + 1) as usize),
            Some(OpCode::Typeof { src, .. }) if *src == dst
        );
        self.a.str_u64(FUEL, CTX, OFF_FUEL);
        self.a.mov_rr(Reg::X0, CTX);
        self.a.mov_imm64(Reg::X1, u64::from(name_idx));
        self.a
            .mov_imm64(Reg::X2, u64::from(allow_missing_for_typeof));
        self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
        self.a.ldr_u64(Reg::X16, Reg::X16, OFF_GET_GLOBAL);
        self.a.blr(Reg::X16);
        reload_cached_ptrs(&mut self.a);
        self.emit_check_has_error(pc);
        self.a.str_u64(Reg::X0, REGS, reg_off(dst));

        let done_pos = self.a.pos();
        self.patch_b26(j_done, done_pos);
        self.patch_b26(j_done1, done_pos);
    }

    fn emit_set_global(&mut self, pc: u32, name_idx: u16, src: u16) {
        self.a.str_u64(FUEL, CTX, OFF_FUEL);
        self.a.ldr_u64(Reg::X2, REGS, reg_off(src));
        self.a.mov_rr(Reg::X0, CTX);
        self.a.mov_imm64(Reg::X1, u64::from(name_idx));
        self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
        self.a.ldr_u64(Reg::X16, Reg::X16, OFF_SET_GLOBAL);
        self.a.blr(Reg::X16);
        reload_cached_ptrs(&mut self.a);
        self.emit_check_i32_error(pc);
    }

    fn emit_get_prop_ic(
        &mut self,
        proto: &FunctionProto,
        pc: u32,
        dst: u16,
        obj: u16,
        name_idx: u16,
        ic_idx: u16,
    ) {
        let mut j_done = None;
        let mut miss = Vec::new();
        if let Some(entry) = proto
            .ic_slot(usize::from(ic_idx))
            .and_then(|ic| ic.monomorphic_entry())
            && entry.slot.checked_mul(8).is_some()
        {
            self.a.ldr_u64(Reg::X0, REGS, reg_off(obj));
            self.a.lsr_imm(Reg::X9, Reg::X0, 32);
            self.a.mov_imm64(Reg::X10, OBJECT_HANDLE_PREFIX);
            self.a.cmp_rr(Reg::X9, Reg::X10);
            miss.push(self.a.b_cond_rel19(Cond::Ne));

            self.a.mov_imm64(Reg::X10, 0xFFFF_FFFF);
            self.a.and_rr(Reg::X8, Reg::X0, Reg::X10);
            self.emit_arena_hdr(Reg::X8, Reg::X2, Reg::X9, &mut miss);

            self.a.ldr_u32(Reg::X9, Reg::X2, ARENA_HDR_SHAPE_OFF);
            self.a.mov_imm64(Reg::X10, u64::from(entry.shape.0));
            self.a.cmp_w(Reg::X9, Reg::X10);
            miss.push(self.a.b_cond_rel19(Cond::Ne));

            // Reject dictionary-mode objects.
            self.a.ldrb_u8(Reg::X9, Reg::X2, ARENA_HDR_FLAGS_OFF);
            self.a.mov_imm64(Reg::X10, ARENA_FLAG_DICT_MODE);
            self.a.tst_rr(Reg::X9, Reg::X10);
            miss.push(self.a.b_cond_rel19(Cond::Ne));

            self.a.ldr_u32(Reg::X9, Reg::X2, ARENA_OBJ_SLOT_LEN_OFF);
            self.a.mov_imm64(Reg::X10, u64::from(entry.slot));
            self.a.cmp_w(Reg::X9, Reg::X10);
            miss.push(self.a.b_cond_rel19(Cond::Ls));

            if (entry.slot as usize) < INLINE_PROP_SLOTS {
                let off = ARENA_HDR_PAYLOAD_OFF + (entry.slot as usize) * 8;
                self.a.ldr_u64(Reg::X0, Reg::X2, off);
            } else {
                self.a.ldr_u32(Reg::X8, Reg::X2, ARENA_HDR_STORAGE_OFF);
                self.emit_arena_hdr(Reg::X8, Reg::X9, Reg::X10, &mut miss);
                let ovf_off =
                    ARENA_SLOTS_DATA_OFF + ((entry.slot as usize) - INLINE_PROP_SLOTS) * 8;
                self.a.ldr_u64(Reg::X0, Reg::X9, ovf_off);
            }
            self.a.str_u64(Reg::X0, REGS, reg_off(dst));
            j_done = Some(self.a.b_rel26());
        } else if let Some(entry) = proto
            .ic_slot(usize::from(ic_idx))
            .and_then(|ic| ic.proto_entry())
        {
            let is_fast_getter = entry.getter.is_some() && entry.fast_getter_id.is_some();
            let is_data_slot = entry.getter.is_none();
            if is_fast_getter || is_data_slot {
                let live_ic_addr = (entry.receiver_kind == HeapKind::Object)
                    .then(|| {
                        proto
                            .live_proto_ics
                            .get(usize::from(ic_idx))
                            .map(|p| p as *const LiveProtoIc as u64)
                    })
                    .flatten();

                let kind_supported = matches!(
                    entry.receiver_kind,
                    HeapKind::Object | HeapKind::Array | HeapKind::String | HeapKind::RegExp
                );
                if kind_supported
                    && (live_ic_addr.is_some()
                        || entry.fast_getter_id.is_some()
                        || entry.holder_slot.checked_mul(8).is_some())
                {
                    self.a.ldr_u64(Reg::X0, REGS, reg_off(obj));
                    if let Some(lp) = live_ic_addr {
                        self.a.mov_imm64(Reg::X11, lp);
                    }

                    // Guard receiver kind / shape / expected proto.
                    match entry.receiver_kind {
                        HeapKind::Object => {
                            self.a.lsr_imm(Reg::X9, Reg::X0, 32);
                            self.a.mov_imm64(Reg::X10, OBJECT_HANDLE_PREFIX);
                            self.a.cmp_rr(Reg::X9, Reg::X10);
                            miss.push(self.a.b_cond_rel19(Cond::Ne));

                            self.a.mov_imm64(Reg::X10, 0xFFFF_FFFF);
                            self.a.and_rr(Reg::X8, Reg::X0, Reg::X10);
                            self.emit_arena_hdr(Reg::X8, Reg::X2, Reg::X9, &mut miss);

                            self.a.ldr_u32(Reg::X9, Reg::X2, ARENA_HDR_SHAPE_OFF);
                            if live_ic_addr.is_some() {
                                self.a.ldr_u32(Reg::X10, Reg::X11, OFF_LP_RECV_SHAPE);
                            } else {
                                self.a
                                    .mov_imm64(Reg::X10, u64::from(entry.receiver_shape.0));
                            }
                            self.a.cmp_w(Reg::X9, Reg::X10);
                            miss.push(self.a.b_cond_rel19(Cond::Ne));

                            // Reject dictionary-mode receivers.
                            self.a.ldrb_u8(Reg::X9, Reg::X2, ARENA_HDR_FLAGS_OFF);
                            self.a.mov_imm64(Reg::X10, ARENA_FLAG_DICT_MODE);
                            self.a.tst_rr(Reg::X9, Reg::X10);
                            miss.push(self.a.b_cond_rel19(Cond::Ne));

                            self.a.ldr_u32(Reg::X9, Reg::X2, ARENA_HDR_PROTO_OFF);
                            if live_ic_addr.is_some() {
                                self.a.ldr_u32(Reg::X10, Reg::X11, OFF_LP_EXPECTED_PROTO);
                                // LiveProtoIc uses FAST_META_NO_PROTO for None; arena hdr+8 uses 0.
                                self.a.mov_imm64(Reg::X12, u64::from(FAST_META_NO_PROTO));
                                self.a.cmp_w(Reg::X10, Reg::X12);
                                let not_no_proto = self.a.b_cond_rel19(Cond::Ne);
                                self.a.mov_imm64(Reg::X10, 0);
                                let not_no_proto_pos = self.a.pos();
                                self.patch_b19(not_no_proto, not_no_proto_pos);
                            } else {
                                let want_proto = entry.expected_proto.map_or(0, |h| h.index());
                                self.a.mov_imm64(Reg::X10, u64::from(want_proto));
                            }
                            self.a.cmp_w(Reg::X9, Reg::X10);
                            miss.push(self.a.b_cond_rel19(Cond::Ne));
                        }
                        HeapKind::Array => {
                            self.a.lsr_imm(Reg::X9, Reg::X0, 32);
                            self.a.mov_imm64(Reg::X10, ARRAY_HANDLE_PREFIX);
                            self.a.cmp_rr(Reg::X9, Reg::X10);
                            miss.push(self.a.b_cond_rel19(Cond::Ne));
                            self.a.mov_imm64(Reg::X10, 0xFFFF_FFFF);
                            self.a.and_rr(Reg::X8, Reg::X0, Reg::X10);
                            self.emit_arena_hdr(Reg::X8, Reg::X2, Reg::X9, &mut miss);
                            let want_proto = entry.expected_proto.map_or(0, |h| h.index());
                            self.a.ldr_u32(Reg::X9, Reg::X2, ARENA_HDR_PROTO_OFF);
                            self.a.mov_imm64(Reg::X10, u64::from(want_proto));
                            self.a.cmp_w(Reg::X9, Reg::X10);
                            miss.push(self.a.b_cond_rel19(Cond::Ne));
                            self.a.ldr_u64(Reg::X9, CTX, OFF_ARRAY_PROPS_LEN_PTR);
                            self.a.ldr_u64(Reg::X9, Reg::X9, 0);
                            miss.push(self.a.cbnz(Reg::X9));
                        }
                        HeapKind::String => {
                            self.a.lsr_imm(Reg::X9, Reg::X0, 32);
                            self.a.mov_imm64(Reg::X10, STRING_HANDLE_PREFIX);
                            self.a.cmp_rr(Reg::X9, Reg::X10);
                            miss.push(self.a.b_cond_rel19(Cond::Ne));
                            let want_proto = entry.expected_proto.map_or(0, |h| h.index());
                            self.a.ldr_u32(Reg::X9, CTX, OFF_STRING_PROTO_IDX);
                            self.a.mov_imm64(Reg::X10, u64::from(want_proto));
                            self.a.cmp_w(Reg::X9, Reg::X10);
                            miss.push(self.a.b_cond_rel19(Cond::Ne));
                        }
                        HeapKind::RegExp => {
                            self.a.lsr_imm(Reg::X9, Reg::X0, 32);
                            self.a.mov_imm64(Reg::X10, REGEXP_HANDLE_PREFIX);
                            self.a.cmp_rr(Reg::X9, Reg::X10);
                            miss.push(self.a.b_cond_rel19(Cond::Ne));
                            self.a.mov_imm64(Reg::X10, 0xFFFF_FFFF);
                            self.a.and_rr(Reg::X8, Reg::X0, Reg::X10);
                            self.emit_arena_hdr(Reg::X8, Reg::X2, Reg::X9, &mut miss);
                            let want_proto = entry.expected_proto.map_or(0, |h| h.index());
                            self.a.ldr_u32(Reg::X9, Reg::X2, ARENA_HDR_PROTO_OFF);
                            self.a.mov_imm64(Reg::X10, u64::from(want_proto));
                            self.a.cmp_w(Reg::X9, Reg::X10);
                            miss.push(self.a.b_cond_rel19(Cond::Ne));
                            self.a.ldr_u64(Reg::X9, CTX, OFF_ARRAY_PROPS_LEN_PTR);
                            self.a.ldr_u64(Reg::X9, Reg::X9, 0);
                            miss.push(self.a.cbnz(Reg::X9));
                        }
                        _ => {}
                    }

                    // Guard per-prototype validity cell version matches entry / live IC.
                    if live_ic_addr.is_some() {
                        self.a.ldr_u64(Reg::X9, Reg::X11, OFF_LP_CELL_PTR);
                        self.a.ldr_u32(Reg::X9, Reg::X9, 0);
                        self.a.ldr_u32(Reg::X10, Reg::X11, OFF_LP_EXP_VER);
                        self.a.cmp_w(Reg::X9, Reg::X10);
                        miss.push(self.a.b_cond_rel19(Cond::Ne));
                    } else if let Some(guard) = entry.cell.as_ref() {
                        self.a.mov_imm64(Reg::X9, guard.version_ptr() as u64);
                        self.a.ldr_u32(Reg::X9, Reg::X9, 0);
                        self.a.mov_imm64(Reg::X10, u64::from(guard.version));
                        self.a.cmp_w(Reg::X9, Reg::X10);
                        miss.push(self.a.b_cond_rel19(Cond::Ne));
                    }

                    if let Some(fg_id) = entry.fast_getter_id
                        && entry.getter.is_some()
                    {
                        if live_ic_addr.is_some() {
                            self.a.ldr_u32(Reg::X9, Reg::X11, OFF_LP_FAST_GETTER_ID);
                            self.a.mov_imm64(Reg::X10, u64::from(fg_id));
                            self.a.cmp_w(Reg::X9, Reg::X10);
                            miss.push(self.a.b_cond_rel19(Cond::Ne));
                        }
                        // Fast host getter: cannot GC/throw on hit (no fuel flush/reload).
                        self.a.mov_rr(Reg::X0, CTX);
                        self.a.mov_imm64(Reg::X1, u64::from(fg_id));
                        self.a.ldr_u64(Reg::X2, REGS, reg_off(obj));
                        self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
                        self.a.ldr_u64(Reg::X16, Reg::X16, OFF_CALL_FAST_GETTER);
                        self.a.blr(Reg::X16);
                        self.a.ldr_u32(Reg::X9, CTX, OFF_FAST_STATUS);
                        miss.push(self.a.cbnz_w(Reg::X9));
                        self.a.str_u64(Reg::X0, REGS, reg_off(dst));
                        j_done = Some(self.a.b_rel26());
                    } else {
                        // Plain prototype data/method slot load from holder object.
                        if live_ic_addr.is_some() {
                            self.a.ldr_u32(Reg::X9, Reg::X11, OFF_LP_GETTER_PROTO_ID);
                            self.a.mov_imm64(Reg::X10, u64::from(u32::MAX));
                            self.a.cmp_w(Reg::X9, Reg::X10);
                            miss.push(self.a.b_cond_rel19(Cond::Ne));
                            self.a.ldr_u32(Reg::X8, Reg::X11, OFF_LP_HOLDER_IDX);
                            self.a.ldr_u32(Reg::X9, Reg::X11, OFF_LP_HOLDER_SLOT);
                        } else {
                            self.a
                                .mov_imm64(Reg::X8, u64::from(entry.holder_handle.index()));
                            self.a.mov_imm64(Reg::X9, u64::from(entry.holder_slot));
                        }

                        self.emit_arena_hdr(Reg::X8, Reg::X2, Reg::X10, &mut miss);

                        // Reject dictionary-mode holders.
                        self.a.ldrb_u8(Reg::X10, Reg::X2, ARENA_HDR_FLAGS_OFF);
                        self.a.mov_imm64(Reg::X11, ARENA_FLAG_DICT_MODE);
                        self.a.tst_rr(Reg::X10, Reg::X11);
                        miss.push(self.a.b_cond_rel19(Cond::Ne));

                        self.a.ldr_u32(Reg::X10, Reg::X2, ARENA_OBJ_SLOT_LEN_OFF);
                        self.a.cmp_w(Reg::X10, Reg::X9);
                        miss.push(self.a.b_cond_rel19(Cond::Ls));

                        self.a.mov_imm64(Reg::X10, INLINE_PROP_SLOTS as u64);
                        self.a.cmp_w(Reg::X9, Reg::X10);
                        let j_ovf = self.a.b_cond_rel19(Cond::Cs);

                        self.a
                            .add_imm12(Reg::X10, Reg::X2, ARENA_HDR_PAYLOAD_OFF as u16);
                        self.a.lsl_imm(Reg::X9, Reg::X9, 3);
                        self.a.ldr_u64_reg_off(Reg::X0, Reg::X10, Reg::X9);
                        let j_store = self.a.b_rel26();

                        let ovf_pos = self.a.pos();
                        self.patch_b19(j_ovf, ovf_pos);
                        self.a.ldr_u32(Reg::X8, Reg::X2, ARENA_HDR_STORAGE_OFF);
                        self.emit_arena_hdr(Reg::X8, Reg::X10, Reg::X11, &mut miss);
                        self.a
                            .add_imm12(Reg::X10, Reg::X10, ARENA_SLOTS_DATA_OFF as u16);
                        self.a.sub_imm12(Reg::X9, Reg::X9, INLINE_PROP_SLOTS as u16);
                        self.a.lsl_imm(Reg::X9, Reg::X9, 3);
                        self.a.ldr_u64_reg_off(Reg::X0, Reg::X10, Reg::X9);

                        let store_pos = self.a.pos();
                        self.patch_b26(j_store, store_pos);
                        self.a.str_u64(Reg::X0, REGS, reg_off(dst));
                        j_done = Some(self.a.b_rel26());
                    }
                }
            }
        }

        let slow_pos = self.a.pos();
        for p in miss {
            self.patch_b19(p, slow_pos);
        }
        self.a.str_u64(FUEL, CTX, OFF_FUEL);
        self.a.ldr_u64(Reg::X1, REGS, reg_off(obj));
        self.a.mov_rr(Reg::X0, CTX);
        self.a.mov_imm64(Reg::X2, u64::from(name_idx));
        self.a.mov_imm64(Reg::X3, u64::from(ic_idx));
        self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
        self.a.ldr_u64(Reg::X16, Reg::X16, OFF_GET_PROP);
        self.a.blr(Reg::X16);
        reload_cached_ptrs(&mut self.a);
        self.emit_check_has_error(pc);
        self.a.str_u64(Reg::X0, REGS, reg_off(dst));

        if let Some(j) = j_done {
            let done_pos = self.a.pos();
            self.patch_b26(j, done_pos);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_set_prop_ic(
        &mut self,
        proto: &FunctionProto,
        pc: u32,
        obj: u16,
        name_idx: u16,
        val: u16,
        ic_idx: u16,
        define_own: bool,
    ) {
        let mut j_done = None;
        let mut miss = Vec::new();
        if let Some(entry) = proto
            .ic_slot(usize::from(ic_idx))
            .and_then(|ic| ic.monomorphic_entry())
            && entry.slot.checked_mul(8).is_some()
        {
            self.a.ldr_u64(Reg::X0, REGS, reg_off(obj));
            self.a.lsr_imm(Reg::X9, Reg::X0, 32);
            self.a.mov_imm64(Reg::X10, OBJECT_HANDLE_PREFIX);
            self.a.cmp_rr(Reg::X9, Reg::X10);
            miss.push(self.a.b_cond_rel19(Cond::Ne));

            self.a.mov_imm64(Reg::X10, 0xFFFF_FFFF);
            self.a.and_rr(Reg::X8, Reg::X0, Reg::X10);
            self.emit_arena_hdr(Reg::X8, Reg::X2, Reg::X9, &mut miss);

            self.a.ldr_u32(Reg::X9, Reg::X2, ARENA_HDR_SHAPE_OFF);
            self.a.mov_imm64(Reg::X10, u64::from(entry.shape.0));
            self.a.cmp_w(Reg::X9, Reg::X10);
            miss.push(self.a.b_cond_rel19(Cond::Ne));

            // Reject frozen, prototype, and dictionary-mode objects.
            self.a.ldrb_u8(Reg::X9, Reg::X2, ARENA_HDR_FLAGS_OFF);
            self.a.mov_imm64(
                Reg::X10,
                ARENA_FLAG_FROZEN | ARENA_FLAG_IS_PROTOTYPE | ARENA_FLAG_DICT_MODE,
            );
            self.a.tst_rr(Reg::X9, Reg::X10);
            miss.push(self.a.b_cond_rel19(Cond::Ne));

            self.a.ldr_u32(Reg::X9, Reg::X2, ARENA_OBJ_SLOT_LEN_OFF);
            self.a.mov_imm64(Reg::X10, u64::from(entry.slot));
            self.a.cmp_w(Reg::X9, Reg::X10);
            miss.push(self.a.b_cond_rel19(Cond::Ls));

            self.a.ldr_u64(Reg::X3, REGS, reg_off(val));
            if (entry.slot as usize) < INLINE_PROP_SLOTS {
                let off = ARENA_HDR_PAYLOAD_OFF + (entry.slot as usize) * 8;
                self.a.str_u64(Reg::X3, Reg::X2, off);
            } else {
                self.a.ldr_u32(Reg::X8, Reg::X2, ARENA_HDR_STORAGE_OFF);
                self.emit_arena_hdr(Reg::X8, Reg::X2, Reg::X11, &mut miss);
                let ovf_off =
                    ARENA_SLOTS_DATA_OFF + ((entry.slot as usize) - INLINE_PROP_SLOTS) * 8;
                self.a.str_u64(Reg::X3, Reg::X2, ovf_off);
            }
            self.emit_arena_write_barrier(Reg::X8, Reg::X2, Reg::X3);
            j_done = Some(self.a.b_rel26());
        }

        let slow_pos = self.a.pos();
        for p in miss {
            self.patch_b19(p, slow_pos);
        }
        self.a.str_u64(FUEL, CTX, OFF_FUEL);
        self.a.ldr_u64(Reg::X1, REGS, reg_off(obj));
        self.a.ldr_u64(Reg::X3, REGS, reg_off(val));
        self.a.mov_rr(Reg::X0, CTX);
        self.a.mov_imm64(Reg::X2, u64::from(name_idx));
        self.a.mov_imm64(Reg::X4, u64::from(ic_idx));
        self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
        self.a.ldr_u64(
            Reg::X16,
            Reg::X16,
            if define_own {
                OFF_DEFINE_OWN_PROP
            } else {
                OFF_SET_PROP
            },
        );
        self.a.blr(Reg::X16);
        reload_cached_ptrs(&mut self.a);
        self.emit_check_i32_error(pc);

        if let Some(j) = j_done {
            let done_pos = self.a.pos();
            self.patch_b26(j, done_pos);
        }
    }

    fn emit_get_index(&mut self, pc: u32, dst: u16, obj: u16, key: u16) {
        let mut miss = Vec::new();
        self.a.ldr_u64(Reg::X0, REGS, reg_off(obj));
        self.emit_load_fast_meta_addr(ARRAY_HANDLE_PREFIX, &mut miss);

        self.a.ldr_u64(Reg::X1, REGS, reg_off(key));
        self.a.mov_imm64(Reg::X9, TAG_MASK);
        self.a.mov_imm64(Reg::X10, TAG_INT);
        miss.push(self.emit_guard_smi(Reg::X1, Reg::X11, Reg::X9, Reg::X10));

        self.a.ldr_u32(Reg::X9, Reg::X2, OFF_FM_SHAPE);
        self.a.mov_imm64(Reg::X10, u64::from(FAST_META_ARRAY));
        self.a.cmp_w(Reg::X9, Reg::X10);
        miss.push(self.a.b_cond_rel19(Cond::Ne));

        self.a.mov_imm64(Reg::X10, 0xFFFF_FFFF);
        self.a.and_rr(Reg::X9, Reg::X1, Reg::X10);
        self.a.ldr_u32(Reg::X10, Reg::X2, OFF_FM_LEN);
        self.a.cmp_w(Reg::X9, Reg::X10);
        miss.push(self.a.b_cond_rel19(Cond::Cs));

        self.a.ldr_u64(Reg::X2, Reg::X2, OFF_FM_DATA_PTR);
        miss.push(self.a.cbz(Reg::X2));

        self.a.lsl_imm(Reg::X9, Reg::X9, 3);
        self.a.ldr_u64_reg_off(Reg::X0, Reg::X2, Reg::X9);
        self.a.mov_imm64(Reg::X10, TAG_EMPTY);
        self.a.cmp_rr(Reg::X0, Reg::X10);
        miss.push(self.a.b_cond_rel19(Cond::Eq));

        self.a.str_u64(Reg::X0, REGS, reg_off(dst));
        let j_done = self.a.b_rel26();

        let slow_pos = self.a.pos();
        for p in miss {
            self.patch_b19(p, slow_pos);
        }
        self.a.str_u64(FUEL, CTX, OFF_FUEL);
        self.a.ldr_u64(Reg::X1, REGS, reg_off(obj));
        self.a.ldr_u64(Reg::X2, REGS, reg_off(key));
        self.a.mov_rr(Reg::X0, CTX);
        self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
        self.a.ldr_u64(Reg::X16, Reg::X16, OFF_GET_INDEX);
        self.a.blr(Reg::X16);
        reload_cached_ptrs(&mut self.a);
        self.emit_check_has_error(pc);
        self.a.str_u64(Reg::X0, REGS, reg_off(dst));

        let done_pos = self.a.pos();
        self.patch_b26(j_done, done_pos);
    }

    fn emit_set_index(&mut self, pc: u32, obj: u16, key: u16, val: u16) {
        let mut miss = Vec::new();
        self.a.ldr_u64(Reg::X9, CTX, OFF_ARRAY_PROPS_LEN_PTR);
        self.a.ldr_u64(Reg::X9, Reg::X9, 0);
        miss.push(self.a.cbnz(Reg::X9));

        self.a.ldr_u64(Reg::X0, REGS, reg_off(obj));
        self.emit_load_fast_meta_addr(ARRAY_HANDLE_PREFIX, &mut miss);

        self.a.ldr_u64(Reg::X1, REGS, reg_off(key));
        self.a.mov_imm64(Reg::X9, TAG_MASK);
        self.a.mov_imm64(Reg::X10, TAG_INT);
        miss.push(self.emit_guard_smi(Reg::X1, Reg::X11, Reg::X9, Reg::X10));

        self.a.ldr_u32(Reg::X9, Reg::X2, OFF_FM_SHAPE);
        self.a.mov_imm64(Reg::X10, u64::from(FAST_META_ARRAY));
        self.a.cmp_w(Reg::X9, Reg::X10);
        miss.push(self.a.b_cond_rel19(Cond::Ne));

        self.a.mov_imm64(Reg::X10, 0xFFFF_FFFF);
        self.a.and_rr(Reg::X9, Reg::X1, Reg::X10);
        self.a.ldr_u32(Reg::X10, Reg::X2, OFF_FM_LEN);
        self.a.cmp_w(Reg::X9, Reg::X10);
        miss.push(self.a.b_cond_rel19(Cond::Cs));

        self.a.ldr_u64(Reg::X2, Reg::X2, OFF_FM_DATA_PTR);
        miss.push(self.a.cbz(Reg::X2));

        self.a.ldr_u64(Reg::X3, REGS, reg_off(val));
        self.a.mov_imm64(Reg::X10, TAG_EMPTY);
        self.a.cmp_rr(Reg::X3, Reg::X10);
        miss.push(self.a.b_cond_rel19(Cond::Eq));

        self.a.lsl_imm(Reg::X9, Reg::X9, 3);
        self.a.str_u64_reg_off(Reg::X3, Reg::X2, Reg::X9);
        self.emit_write_barrier(Reg::X8, Reg::X3);
        let j_done = self.a.b_rel26();

        let slow_pos = self.a.pos();
        for p in miss {
            self.patch_b19(p, slow_pos);
        }
        self.a.str_u64(FUEL, CTX, OFF_FUEL);
        self.a.ldr_u64(Reg::X1, REGS, reg_off(obj));
        self.a.ldr_u64(Reg::X2, REGS, reg_off(key));
        self.a.ldr_u64(Reg::X3, REGS, reg_off(val));
        self.a.mov_rr(Reg::X0, CTX);
        self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
        self.a.ldr_u64(Reg::X16, Reg::X16, OFF_SET_INDEX);
        self.a.blr(Reg::X16);
        reload_cached_ptrs(&mut self.a);
        self.emit_check_i32_error(pc);

        let done_pos = self.a.pos();
        self.patch_b26(j_done, done_pos);
    }

    fn emit_define_own_index(&mut self, pc: u32, obj: u16, key: u16, val: u16) {
        self.a.str_u64(FUEL, CTX, OFF_FUEL);
        self.a.ldr_u64(Reg::X1, REGS, reg_off(obj));
        self.a.ldr_u64(Reg::X2, REGS, reg_off(key));
        self.a.ldr_u64(Reg::X3, REGS, reg_off(val));
        self.a.mov_rr(Reg::X0, CTX);
        self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
        self.a.ldr_u64(Reg::X16, Reg::X16, OFF_DEFINE_OWN_INDEX);
        self.a.blr(Reg::X16);
        reload_cached_ptrs(&mut self.a);
        self.emit_check_i32_error(pc);
    }

    fn emit_mul(&mut self, pc: u32, dst: u16, a_reg: u16, b_reg: u16) {
        self.a.ldr_u64(Reg::X0, REGS, reg_off(a_reg));
        self.a.ldr_u64(Reg::X1, REGS, reg_off(b_reg));
        self.a.mov_imm64(Reg::X9, TAG_MASK);
        self.a.mov_imm64(Reg::X10, TAG_INT);
        let s1 = self.emit_guard_smi(Reg::X0, Reg::X2, Reg::X9, Reg::X10);
        let s2 = self.emit_guard_smi(Reg::X1, Reg::X2, Reg::X9, Reg::X10);

        self.a.smull(Reg::X2, Reg::X0, Reg::X1);
        self.a.cmp_x_sxtw(Reg::X2, Reg::X2);
        let ovf = self.a.b_cond_rel19(Cond::Ne);

        // Guard `-0.0`: if result == 0 and either operand had its sign bit set.
        let non_zero = self.a.cbnz_w(Reg::X2);
        self.a.orr_w(Reg::X3, Reg::X0, Reg::X1);
        self.a.lsr_imm(Reg::X3, Reg::X3, 31);
        let neg_zero = self.a.cbnz_w(Reg::X3);

        let store_pos = self.a.pos();
        self.patch_b19(non_zero, store_pos);
        self.a.mov_rr(Reg::X0, Reg::X2);
        self.emit_store_smi_x0(dst);
        let j_done = self.a.b_rel26();

        let slow_pos = self.a.pos();
        self.patch_b19(s1, slow_pos);
        self.patch_b19(s2, slow_pos);
        self.patch_b19(ovf, slow_pos);
        self.patch_b19(neg_zero, slow_pos);
        self.emit_single_op(pc);

        let done_pos = self.a.pos();
        self.patch_b26(j_done, done_pos);
    }

    fn emit_strict_eq(&mut self, pc: u32, dst: u16, a_reg: u16, b_reg: u16, invert: bool) {
        self.a.ldr_u64(Reg::X0, REGS, reg_off(a_reg));
        self.a.ldr_u64(Reg::X1, REGS, reg_off(b_reg));
        self.a.mov_imm64(Reg::X9, TAG_MASK);
        self.a.mov_imm64(Reg::X10, TAG_INT);
        self.a.mov_imm64(Reg::X11, TAG_UNDEFINED);

        self.a.and_rr(Reg::X2, Reg::X0, Reg::X9);
        self.a.cmp_rr(Reg::X2, Reg::X10);
        let s1 = self.a.b_cond_rel19(Cond::Cc);
        self.a.cmp_rr(Reg::X2, Reg::X11);
        let s2 = self.a.b_cond_rel19(Cond::Hi);

        self.a.and_rr(Reg::X2, Reg::X1, Reg::X9);
        self.a.cmp_rr(Reg::X2, Reg::X10);
        let s3 = self.a.b_cond_rel19(Cond::Cc);
        self.a.cmp_rr(Reg::X2, Reg::X11);
        let s4 = self.a.b_cond_rel19(Cond::Hi);

        self.a.cmp_rr(Reg::X0, Reg::X1);
        self.emit_store_bool(dst, if invert { Cond::Ne } else { Cond::Eq });
        let j_done = self.a.b_rel26();

        let slow_pos = self.a.pos();
        self.patch_b19(s1, slow_pos);
        self.patch_b19(s2, slow_pos);
        self.patch_b19(s3, slow_pos);
        self.patch_b19(s4, slow_pos);

        // Fast string equality when both operands are `HeapKind::String` handles.
        self.a.lsr_imm(Reg::X2, Reg::X0, 32);
        self.a.mov_imm64(Reg::X10, STRING_HANDLE_PREFIX);
        self.a.cmp_rr(Reg::X2, Reg::X10);
        let ns1 = self.a.b_cond_rel19(Cond::Ne);
        self.a.lsr_imm(Reg::X2, Reg::X1, 32);
        self.a.cmp_rr(Reg::X2, Reg::X10);
        let ns2 = self.a.b_cond_rel19(Cond::Ne);

        self.a.cmp_rr(Reg::X0, Reg::X1);
        let str_ne = self.a.b_cond_rel19(Cond::Ne);
        self.emit_load_bits(dst, JsValue::from_bool(!invert).to_bits());
        let j_str_same = self.a.b_rel26();

        let str_ne_pos = self.a.pos();
        self.patch_b19(str_ne, str_ne_pos);
        // `str_eq` cannot allocate or throw: no fuel flush / pointer reload needed.
        self.a.mov_rr(Reg::X2, Reg::X1);
        self.a.mov_rr(Reg::X1, Reg::X0);
        self.a.mov_rr(Reg::X0, CTX);
        self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
        self.a.ldr_u64(Reg::X16, Reg::X16, OFF_STR_EQ);
        self.a.blr(Reg::X16);
        self.a.cmp_w(Reg::X0, Reg::XZR);
        self.emit_store_bool(dst, if invert { Cond::Eq } else { Cond::Ne });
        let j_str_done = self.a.b_rel26();

        let fallback_pos = self.a.pos();
        self.patch_b19(ns1, fallback_pos);
        self.patch_b19(ns2, fallback_pos);
        self.emit_single_op(pc);

        let done_pos = self.a.pos();
        self.patch_b26(j_done, done_pos);
        self.patch_b26(j_str_same, done_pos);
        self.patch_b26(j_str_done, done_pos);
    }

    fn emit_not(&mut self, pc: u32, dst: u16, src: u16) {
        self.a.ldr_u64(Reg::X0, REGS, reg_off(src));
        self.a.mov_imm64(Reg::X9, TAG_MASK);
        self.a.and_rr(Reg::X1, Reg::X0, Reg::X9);

        // TAG_BOOL -> flip bit 0.
        self.a.mov_imm64(Reg::X10, TAG_BOOL);
        self.a.cmp_rr(Reg::X1, Reg::X10);
        let not_bool = self.a.b_cond_rel19(Cond::Ne);
        self.a.mov_imm64(Reg::X9, 1);
        self.a.eor_w(Reg::X0, Reg::X0, Reg::X9);
        self.a.orr_rr(Reg::X0, Reg::X0, Reg::X10);
        self.a.str_u64(Reg::X0, REGS, reg_off(dst));
        let done_bool = self.a.b_rel26();

        let pos_not_bool = self.a.pos();
        self.patch_b19(not_bool, pos_not_bool);
        // TAG_INT -> (w0 == 0).
        self.a.mov_imm64(Reg::X10, TAG_INT);
        self.a.cmp_rr(Reg::X1, Reg::X10);
        let not_int = self.a.b_cond_rel19(Cond::Ne);
        self.a.cmp_w(Reg::X0, Reg::XZR);
        self.emit_store_bool(dst, Cond::Eq);
        let done_int = self.a.b_rel26();

        let pos_not_int = self.a.pos();
        self.patch_b19(not_int, pos_not_int);
        // TAG_NULL / TAG_UNDEFINED -> true.
        self.a.mov_imm64(Reg::X10, TAG_NULL);
        self.a.cmp_rr(Reg::X1, Reg::X10);
        let is_null = self.a.b_cond_rel19(Cond::Eq);
        self.a.mov_imm64(Reg::X10, TAG_UNDEFINED);
        self.a.cmp_rr(Reg::X1, Reg::X10);
        let is_undef = self.a.b_cond_rel19(Cond::Eq);

        self.emit_single_op(pc);
        let done_slow = self.a.b_rel26();

        let nullish_pos = self.a.pos();
        self.patch_b19(is_null, nullish_pos);
        self.patch_b19(is_undef, nullish_pos);
        self.emit_load_bits(dst, TAG_BOOL | 1);

        let done_pos = self.a.pos();
        self.patch_b26(done_bool, done_pos);
        self.patch_b26(done_int, done_pos);
        self.patch_b26(done_slow, done_pos);
    }

    fn emit_neg(&mut self, pc: u32, dst: u16, src: u16) {
        self.a.ldr_u64(Reg::X0, REGS, reg_off(src));
        self.a.mov_imm64(Reg::X9, TAG_MASK);
        self.a.mov_imm64(Reg::X10, TAG_INT);
        let s1 = self.emit_guard_smi(Reg::X0, Reg::X2, Reg::X9, Reg::X10);
        // `-0` must yield `-0.0` (f64) and `-i32::MIN` overflows i32.
        let s2 = self.a.cbz_w(Reg::X0);
        self.a.mov_imm64(Reg::X1, u64::from(i32::MIN as u32));
        self.a.cmp_w(Reg::X0, Reg::X1);
        let s3 = self.a.b_cond_rel19(Cond::Eq);
        self.a.neg_w(Reg::X0, Reg::X0);
        self.emit_store_smi_x0(dst);
        let j_done = self.a.b_rel26();

        let slow_pos = self.a.pos();
        self.patch_b19(s1, slow_pos);
        self.patch_b19(s2, slow_pos);
        self.patch_b19(s3, slow_pos);
        self.emit_single_op(pc);

        let done_pos = self.a.pos();
        self.patch_b26(j_done, done_pos);
    }

    fn emit_typeof(&mut self, pc: u32, dst: u16, src: u16) {
        self.a.ldr_u64(Reg::X0, REGS, reg_off(src));

        // 0: "undefined"
        self.a.mov_imm64(Reg::X10, TAG_UNDEFINED);
        self.a.cmp_rr(Reg::X0, Reg::X10);
        let is_undef = self.a.b_cond_rel19(Cond::Eq);

        // 7: "object" (null)
        self.a.mov_imm64(Reg::X10, TAG_NULL);
        self.a.cmp_rr(Reg::X0, Reg::X10);
        let is_null = self.a.b_cond_rel19(Cond::Eq);

        self.a.mov_imm64(Reg::X9, TAG_MASK);
        self.a.and_rr(Reg::X1, Reg::X0, Reg::X9);

        // 1: "boolean"
        self.a.mov_imm64(Reg::X10, TAG_BOOL);
        self.a.cmp_rr(Reg::X1, Reg::X10);
        let is_bool = self.a.b_cond_rel19(Cond::Eq);

        // 2: "number" (TAG_INT or f64 with tag <= TAG_INT)
        self.a.mov_imm64(Reg::X10, TAG_INT);
        self.a.cmp_rr(Reg::X1, Reg::X10);
        let is_num = self.a.b_cond_rel19(Cond::Ls);

        // 3: "string"
        self.a.lsr_imm(Reg::X1, Reg::X0, 32);
        self.a.mov_imm64(Reg::X10, STRING_HANDLE_PREFIX);
        self.a.cmp_rr(Reg::X1, Reg::X10);
        let is_str = self.a.b_cond_rel19(Cond::Eq);

        // Slow path for objects, functions, symbols, bigints, etc.
        self.a.str_u64(FUEL, CTX, OFF_FUEL);
        self.a.mov_rr(Reg::X1, Reg::X0);
        self.a.mov_rr(Reg::X0, CTX);
        self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
        self.a.ldr_u64(Reg::X16, Reg::X16, OFF_TYPEOF_VAL);
        self.a.blr(Reg::X16);
        reload_cached_ptrs(&mut self.a);
        self.emit_check_has_error(pc);
        self.a.str_u64(Reg::X0, REGS, reg_off(dst));
        let done_slow = self.a.b_rel26();

        let undef_pos = self.a.pos();
        self.patch_b19(is_undef, undef_pos);
        self.a.ldr_u64(Reg::X0, CTX, OFF_TYPEOF_BITS);
        self.a.str_u64(Reg::X0, REGS, reg_off(dst));
        let done_undef = self.a.b_rel26();

        let null_pos = self.a.pos();
        self.patch_b19(is_null, null_pos);
        self.a.ldr_u64(Reg::X0, CTX, OFF_TYPEOF_BITS + 7 * 8);
        self.a.str_u64(Reg::X0, REGS, reg_off(dst));
        let done_null = self.a.b_rel26();

        let bool_pos = self.a.pos();
        self.patch_b19(is_bool, bool_pos);
        self.a.ldr_u64(Reg::X0, CTX, OFF_TYPEOF_BITS + 8);
        self.a.str_u64(Reg::X0, REGS, reg_off(dst));
        let done_bool = self.a.b_rel26();

        let num_pos = self.a.pos();
        self.patch_b19(is_num, num_pos);
        self.a.ldr_u64(Reg::X0, CTX, OFF_TYPEOF_BITS + 2 * 8);
        self.a.str_u64(Reg::X0, REGS, reg_off(dst));
        let done_num = self.a.b_rel26();

        let str_pos = self.a.pos();
        self.patch_b19(is_str, str_pos);
        self.a.ldr_u64(Reg::X0, CTX, OFF_TYPEOF_BITS + 3 * 8);
        self.a.str_u64(Reg::X0, REGS, reg_off(dst));

        let done_pos = self.a.pos();
        self.patch_b26(done_slow, done_pos);
        self.patch_b26(done_undef, done_pos);
        self.patch_b26(done_null, done_pos);
        self.patch_b26(done_bool, done_pos);
        self.patch_b26(done_num, done_pos);
    }

    fn emit_new_object(&mut self, pc: u32, dst: u16) {
        self.a.str_u64(FUEL, CTX, OFF_FUEL);
        self.a.mov_rr(Reg::X0, CTX);
        self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
        self.a.ldr_u64(Reg::X16, Reg::X16, OFF_NEW_OBJECT);
        self.a.blr(Reg::X16);
        reload_cached_ptrs(&mut self.a);
        self.emit_check_has_error(pc);
        self.a.str_u64(Reg::X0, REGS, reg_off(dst));
    }

    fn emit_new_array(&mut self, pc: u32, dst: u16, start: u16, count: u16) {
        if count > 8 {
            self.emit_single_op(pc);
            return;
        }
        for i in 0..count {
            self.a
                .ldr_u64(Reg::X0, REGS, reg_off(start.saturating_add(i)));
            self.a.str_u64(Reg::X0, Reg::Sp, usize::from(i) * 8);
        }
        self.a.str_u64(FUEL, CTX, OFF_FUEL);
        self.a.mov_rr(Reg::X0, CTX);
        self.a.add_imm12(Reg::X1, Reg::Sp, 0);
        self.a.mov_imm64(Reg::X2, u64::from(count));
        self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
        self.a.ldr_u64(Reg::X16, Reg::X16, OFF_NEW_ARRAY);
        self.a.blr(Reg::X16);
        reload_cached_ptrs(&mut self.a);
        self.emit_check_has_error(pc);
        self.a.str_u64(Reg::X0, REGS, reg_off(dst));
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_call_op(
        &mut self,
        proto: &FunctionProto,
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

        let mut j_after_host = None;
        let mut j_after_fast_host = None;
        let mut j_miss = None;
        let mut j_fast_fallback = None;
        if let Some(CallTarget::FastHost {
            fast_id,
            callee_bits,
        }) = proto
            .call_ics
            .get(usize::from(call_ic_idx))
            .map(|ic| ic.target)
        {
            self.a.ldr_u64(Reg::X0, REGS, reg_off(callee));
            self.a.mov_imm64(Reg::X1, callee_bits);
            self.a.cmp_rr(Reg::X0, Reg::X1);
            j_miss = Some(self.a.b_cond_rel19(Cond::Ne));

            if let Some(tr) = this_reg {
                self.a.ldr_u64(Reg::X2, REGS, reg_off(tr));
            } else {
                self.a.mov_imm64(Reg::X2, TAG_UNDEFINED);
            }
            self.a.mov_rr(Reg::X0, CTX);
            self.a.mov_imm64(Reg::X1, u64::from(fast_id));
            self.a.add_imm12(Reg::X3, Reg::Sp, 0);
            self.a.mov_imm64(Reg::X4, u64::from(argc));
            self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
            self.a.ldr_u64(Reg::X16, Reg::X16, OFF_CALL_FAST_HOST);
            self.a.blr(Reg::X16);

            self.a.ldr_u32(Reg::X9, CTX, OFF_FAST_STATUS);
            j_fast_fallback = Some(self.a.cbnz_w(Reg::X9));
            self.a.str_u64(Reg::X0, REGS, reg_off(dst));
            j_after_fast_host = Some(self.a.b_rel26());
        } else if let Some(CallTarget::HostMethod {
            native_id,
            callee_bits,
        }) = proto
            .call_ics
            .get(usize::from(call_ic_idx))
            .map(|ic| ic.target)
        {
            self.a.ldr_u64(Reg::X0, REGS, reg_off(callee));
            self.a.mov_imm64(Reg::X1, callee_bits);
            self.a.cmp_rr(Reg::X0, Reg::X1);
            j_miss = Some(self.a.b_cond_rel19(Cond::Ne));

            self.a.str_u64(FUEL, CTX, OFF_FUEL);
            if let Some(tr) = this_reg {
                self.a.ldr_u64(Reg::X2, REGS, reg_off(tr));
            } else {
                self.a.mov_imm64(Reg::X2, TAG_UNDEFINED);
            }
            self.a.mov_rr(Reg::X0, CTX);
            self.a.mov_imm64(Reg::X1, u64::from(native_id));
            self.a.add_imm12(Reg::X3, Reg::Sp, 0);
            self.a.mov_imm64(Reg::X4, u64::from(argc));
            self.a.ldr_u64(Reg::X16, CTX, OFF_HELPERS);
            self.a.ldr_u64(Reg::X16, Reg::X16, OFF_CALL_HOST_METHOD);
            self.a.blr(Reg::X16);
            j_after_host = Some(self.a.b_rel26());
        }

        let generic_pos = self.a.pos();
        if let Some(jm) = j_miss {
            self.patch_b19(jm, generic_pos);
        }
        if let Some(jf) = j_fast_fallback {
            self.patch_b19(jf, generic_pos);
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

        let after_pos = self.a.pos();
        if let Some(ja) = j_after_host {
            self.patch_b26(ja, after_pos);
        }
        reload_cached_ptrs(&mut self.a);
        self.emit_check_has_error(pc);
        self.a.str_u64(Reg::X0, REGS, reg_off(dst));
        let done_pos = self.a.pos();
        if let Some(jaf) = j_after_fast_host {
            self.patch_b26(jaf, done_pos);
        }
    }
}

/// Compiles `proto` to raw AArch64 (AAPCS64) machine-code bytes.
///
/// Returns `None` if the prototype is ineligible, exceeds the size budget, or
/// requires a branch displacement outside encoding range.
pub(crate) fn compile_baseline_arm64_bytes(
    proto: &FunctionProto,
    proto_id: u32,
    extra_boxed: &[u16],
) -> Option<(Vec<u8>, Vec<crate::jit::CallSiteEntry>)> {
    if proto.is_async
        || proto.is_generator
        || proto.has_rest
        || proto.arguments_reg.is_some()
        || (proto.call_flags & crate::bytecode::CALL_FLAG_UNESCAPED_ARGS) != 0
        || proto.code.is_empty()
        || proto.reg_count == 0
        || proto.code.len() > MAX_BASELINE_ARM64_CODE_LEN
    {
        return None;
    }

    let boxed_regs = collect_boxed_regs(proto, extra_boxed);
    let mut e = Arm64BaselineEmitter::new(proto.code.len());
    e.emit_prologue(proto_id, proto.reg_count);
    e.emit_stop_check(0);

    let mut pc_offsets = Vec::with_capacity(proto.code.len() + 1);
    for (pc_usize, &op) in proto.code.iter().enumerate() {
        pc_offsets.push(e.a.pos());
        let pc = pc_usize as u32;
        e.a.current_pc = pc;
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
                Some(Constant::String(_) | Constant::Utf16String(_)) => {
                    e.emit_load_const_str(pc, dst, idx)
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
            OpCode::GetGlobal { dst, name_idx } => e.emit_get_global(proto, pc, dst, name_idx),
            OpCode::SetGlobal { name_idx, src } => e.emit_set_global(pc, name_idx, src),
            OpCode::GetPropIc {
                dst,
                obj,
                name_idx,
                ic_idx,
            } => e.emit_get_prop_ic(proto, pc, dst, obj, name_idx, ic_idx),
            OpCode::SetPropIc {
                obj,
                name_idx,
                val,
                ic_idx,
            } => e.emit_set_prop_ic(proto, pc, obj, name_idx, val, ic_idx, false),
            OpCode::DefineOwnPropIc {
                obj,
                name_idx,
                val,
                ic_idx,
            } => e.emit_set_prop_ic(proto, pc, obj, name_idx, val, ic_idx, true),
            OpCode::PrepareIndexKey { .. } => e.emit_single_op(pc),
            OpCode::GetIndex { dst, obj, key } => e.emit_get_index(pc, dst, obj, key),
            OpCode::SetIndex { obj, key, val } => e.emit_set_index(pc, obj, key, val),
            OpCode::DefineOwnIndex { obj, key, val } => e.emit_define_own_index(pc, obj, key, val),
            OpCode::Call {
                dst,
                callee,
                base,
                argc,
                call_ic_idx,
            } => e.emit_call_op(proto, pc, dst, None, callee, base, argc, call_ic_idx),
            OpCode::CallMethod {
                dst,
                this_reg,
                callee,
                base,
                argc,
                call_ic_idx,
            } => e.emit_call_op(
                proto,
                pc,
                dst,
                Some(this_reg),
                callee,
                base,
                argc,
                call_ic_idx,
            ),
            OpCode::LoadCtx { dst, depth, slot } => e.emit_load_ctx(pc, dst, depth, slot, false),
            OpCode::LoadCtxChecked {
                dst, depth, slot, ..
            } => e.emit_load_ctx(pc, dst, depth, slot, true),
            OpCode::StoreCtx { depth, slot, src } => e.emit_store_ctx(pc, depth, slot, src, false),
            OpCode::StoreCtxChecked {
                depth, slot, src, ..
            } => e.emit_store_ctx(pc, depth, slot, src, true),
            OpCode::Jump { target } => {
                if target <= pc {
                    e.emit_loop_back(target);
                } else {
                    let j = e.a.b_rel26();
                    e.pc_patches.push((j, target));
                }
            }
            OpCode::JumpIfFalse { cond, target } => {
                e.emit_branch_truthy(cond, target, false, target <= pc);
            }
            OpCode::JumpIfTrue { cond, target } => {
                e.emit_branch_truthy(cond, target, true, target <= pc);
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
            OpCode::DecLocal { dst } => e.emit_dec_local(pc, dst),
            OpCode::ToNumeric { dst, src } => e.emit_to_numeric(pc, dst, src),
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
            OpCode::Mul { dst, a, b } => e.emit_mul(pc, dst, a, b),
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
            OpCode::StrictEq { dst, a, b } => e.emit_strict_eq(pc, dst, a, b, false),
            OpCode::StrictNe { dst, a, b } => e.emit_strict_eq(pc, dst, a, b, true),
            OpCode::Not { dst, src } => e.emit_not(pc, dst, src),
            OpCode::Neg { dst, src } => e.emit_neg(pc, dst, src),
            OpCode::NewObject { dst } => e.emit_new_object(pc, dst),
            OpCode::NewArray { dst, start, count } => e.emit_new_array(pc, dst, start, count),
            OpCode::Typeof { dst, src } => e.emit_typeof(pc, dst, src),
            _ => e.emit_single_op(pc),
        }
    }

    e.a.current_pc = u32::MAX;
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
    Some((e.a.code, e.a.call_sites))
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let mut proto = FunctionProto::default();
        proto.name = Some("arm64_smoke".to_owned());
        proto.param_count = 1;
        proto.reg_count = 8;
        proto.has_loop = true;
        proto.constants = std::sync::Arc::new(vec![
            Constant::Number(1.0),
            Constant::String("hello".into()),
        ]);
        proto.code = std::sync::Arc::new(vec![
            OpCode::LoadSmi { dst: 1, val: 0 },
            OpCode::LoadConst { dst: 2, idx: 0 },
            OpCode::LoadConst { dst: 3, idx: 1 },
            OpCode::LoadThis { dst: 4 },
            OpCode::GetGlobal {
                dst: 5,
                name_idx: 0,
            },
            OpCode::SetGlobal {
                name_idx: 0,
                src: 1,
            },
            OpCode::NewObject { dst: 5 },
            OpCode::SetPropIc {
                obj: 5,
                name_idx: 0,
                val: 1,
                ic_idx: 0,
            },
            OpCode::GetPropIc {
                dst: 6,
                obj: 5,
                name_idx: 0,
                ic_idx: 0,
            },
            OpCode::NewArray {
                dst: 7,
                start: 1,
                count: 2,
            },
            OpCode::SetIndex {
                obj: 7,
                key: 1,
                val: 2,
            },
            OpCode::GetIndex {
                dst: 6,
                obj: 7,
                key: 1,
            },
            OpCode::Mul { dst: 1, a: 1, b: 2 },
            OpCode::Neg { dst: 1, src: 1 },
            OpCode::Not { dst: 6, src: 1 },
            OpCode::StrictEq { dst: 6, a: 1, b: 2 },
            OpCode::Typeof { dst: 6, src: 3 },
            OpCode::Lt { dst: 6, a: 1, b: 0 },
            OpCode::JumpIfFalse {
                cond: 6,
                target: 23,
            },
            OpCode::AddInt { dst: 1, a: 1, b: 2 },
            OpCode::IncLocal { dst: 1 },
            OpCode::PushTry {
                catch_target: 25,
                catch_reg: 5,
                finally_target: u32::MAX,
            },
            OpCode::Call {
                dst: 5,
                callee: 4,
                base: 1,
                argc: 1,
                call_ic_idx: 0,
            },
            OpCode::CallMethod {
                dst: 5,
                this_reg: 4,
                callee: 4,
                base: 1,
                argc: 1,
                call_ic_idx: 0,
            },
            OpCode::LoopBack { target: 17 },
            OpCode::PopTry,
            OpCode::Return { src: 1 },
        ]);

        let compiled = compile_baseline_arm64_bytes(&proto, u32::MAX, &[1]);
        assert!(compiled.is_some());
        if let Some((bytes, _call_sites)) = compiled {
            assert!(!bytes.is_empty());
            assert_eq!(bytes.len() % 4, 0);
            assert!(bytes.len() < MAX_BASELINE_ARM64_CODE_LEN);
            assert_eq!(
                bytes.last_chunk::<4>().copied(),
                Some(0xD65F_03C0u32.to_le_bytes())
            );
        }
    }
}
