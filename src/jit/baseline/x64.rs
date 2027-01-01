//! Zero-dependency x86-64 System V template machine-code encoder.

/// General-purpose x86-64 register encoding (`0..=15`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Reg {
    /// Accumulator / return value register.
    Rax = 0,
    /// Counter / 4th argument register.
    Rcx = 1,
    /// Data / 3rd argument register.
    Rdx = 2,
    /// Callee-saved base register.
    Rbx = 3,
    /// Stack pointer register.
    Rsp = 4,
    /// Callee-saved frame pointer register.
    Rbp = 5,
    /// 2nd argument register.
    Rsi = 6,
    /// 1st argument register.
    Rdi = 7,
    /// Extended register 8 (5th argument).
    R8 = 8,
    /// Extended register 9 (6th argument).
    R9 = 9,
    /// Extended scratch register 10.
    R10 = 10,
    /// Extended scratch register 11.
    R11 = 11,
    /// Callee-saved extended register 12.
    R12 = 12,
    /// Callee-saved extended register 13.
    R13 = 13,
    /// Callee-saved extended register 14.
    R14 = 14,
    /// Callee-saved extended register 15.
    R15 = 15,
}

impl Reg {
    #[inline]
    const fn idx(self) -> u8 {
        self as u8
    }

    #[inline]
    const fn low(self) -> u8 {
        self.idx() & 7
    }

    #[inline]
    const fn hi(self) -> u8 {
        (self.idx() >> 3) & 1
    }
}

/// x86-64 SSE2 scalar register encoding (`xmm0..=xmm1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Xmm {
    /// SSE2 scratch register 0.
    Xmm0 = 0,
    /// SSE2 scratch register 1.
    Xmm1 = 1,
}

impl Xmm {
    #[inline]
    const fn idx(self) -> u8 {
        self as u8
    }
}

/// x86-64 condition code suffix for `jcc rel32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Cond {
    /// Equal (`ZF = 1`).
    E = 0x4,
    /// Not equal (`ZF = 0`).
    Ne = 0x5,
    /// Signed less (`SF != OF`).
    L = 0xC,
    /// Signed less or equal (`ZF = 1 || SF != OF`).
    Le = 0xE,
    /// Signed greater (`ZF = 0 && SF == OF`).
    G = 0xF,
    /// Signed greater or equal (`SF == OF`).
    Ge = 0xD,
    /// Unsigned above (`CF = 0 && ZF = 0`).
    A = 0x7,
    /// Unsigned above or equal (`CF = 0`).
    Ae = 0x3,
    /// Unsigned below (`CF = 1`).
    B = 0x2,
    /// Unsigned below or equal (`CF = 1 || ZF = 1`).
    Be = 0x6,
    /// Parity even / unordered NaN (`PF = 1`).
    P = 0xA,
    /// Parity odd / ordered (`PF = 0`).
    Np = 0xB,
    /// Sign / negative (`SF = 1`).
    S = 0x8,
    /// Not sign / non-negative (`SF = 0`).
    Ns = 0x9,
    /// Signed overflow (`OF = 1`).
    O = 0x0,
    /// No signed overflow (`OF = 0`).
    No = 0x1,
}

/// Minimal safe byte-buffer emitter for x86-64 machine code.
#[derive(Debug)]
pub struct X64Asm {
    /// Emitted machine-code bytes.
    pub code: Vec<u8>,
    /// Current bytecode PC being lowered (`u32::MAX` outside the bytecode loop).
    pub current_pc: u32,
    /// Exact return-address offsets recorded for calls emitted while `current_pc != u32::MAX`.
    pub call_sites: Vec<crate::jit::CallSiteEntry>,
}

impl Default for X64Asm {
    fn default() -> Self {
        Self::new()
    }
}

impl X64Asm {
    /// Creates an empty assembler buffer.
    #[inline]
    pub fn new() -> Self {
        Self {
            code: Vec::new(),
            current_pc: u32::MAX,
            call_sites: Vec::new(),
        }
    }

    /// Creates an assembler buffer with pre-reserved byte capacity.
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

    /// Current byte offset inside `self.code`.
    #[inline]
    pub fn pos(&self) -> usize {
        self.code.len()
    }

    #[inline]
    fn emit_u8(&mut self, b: u8) {
        self.code.push(b);
    }

    #[inline]
    fn emit_i32(&mut self, v: i32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn emit_u64(&mut self, v: u64) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn emit_rex(&mut self, w: bool, reg: Reg, rm: Reg) {
        let rex = 0x40 | (u8::from(w) << 3) | (reg.hi() << 2) | rm.hi();
        if rex != 0x40 {
            self.emit_u8(rex);
        }
    }

    #[inline]
    fn emit_rex_b(&mut self, w: bool, rm: Reg) {
        let rex = 0x40 | (u8::from(w) << 3) | rm.hi();
        if rex != 0x40 {
            self.emit_u8(rex);
        }
    }

    #[inline]
    fn emit_modrm(&mut self, mode: u8, reg_field: u8, rm: Reg) {
        self.emit_u8((mode << 6) | ((reg_field & 7) << 3) | rm.low());
    }

    /// Emits ModRM + optional SIB (`0x24` for `Rsp`/`R12`) + `disp32` for `[base + disp32]`.
    #[inline]
    fn emit_mem_disp32(&mut self, reg_field: u8, base: Reg, disp: i32) {
        self.emit_modrm(0b10, reg_field, base);
        if base.low() == 4 {
            // `Rsp`/`R12` requires a SIB byte with index=4 (none) and base=4.
            self.emit_u8(0x24);
        }
        self.emit_i32(disp);
    }

    /// `push r64`.
    pub fn push(&mut self, reg: Reg) {
        self.emit_rex_b(false, reg);
        self.emit_u8(0x50 + reg.low());
    }

    /// `pop r64`.
    pub fn pop(&mut self, reg: Reg) {
        self.emit_rex_b(false, reg);
        self.emit_u8(0x58 + reg.low());
    }

    /// `mov dst, src` (64-bit).
    pub fn mov_rr(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(true, src, dst);
        self.emit_u8(0x89);
        self.emit_modrm(0b11, src.idx(), dst);
    }

    /// `mov dst, imm64`.
    pub fn mov_ri64(&mut self, dst: Reg, imm: u64) {
        self.emit_rex_b(true, dst);
        self.emit_u8(0xB8 + dst.low());
        self.emit_u64(imm);
    }

    /// `mov dst_32, imm32` (zero-extends to 64-bit).
    pub fn mov_ri32(&mut self, dst: Reg, imm: u32) {
        self.emit_rex_b(false, dst);
        self.emit_u8(0xB8 + dst.low());
        self.code.extend_from_slice(&imm.to_le_bytes());
    }

    /// `mov dst, [base + disp32]` (64-bit load).
    pub fn mov_rm(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(true, dst, base);
        self.emit_u8(0x8B);
        self.emit_mem_disp32(dst.idx(), base, disp);
    }

    /// `mov [base + disp32], src` (64-bit store).
    pub fn mov_mr(&mut self, base: Reg, disp: i32, src: Reg) {
        self.emit_rex(true, src, base);
        self.emit_u8(0x89);
        self.emit_mem_disp32(src.idx(), base, disp);
    }

    /// `mov dst_32, [base + disp32]` (32-bit load, zero-extends to 64-bit).
    pub fn mov_rm32(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(false, dst, base);
        self.emit_u8(0x8B);
        self.emit_mem_disp32(dst.idx(), base, disp);
    }

    /// `mov [base + disp32], src_32` (32-bit store).
    pub fn mov_mr32(&mut self, base: Reg, disp: i32, src: Reg) {
        self.emit_rex(false, src, base);
        self.emit_u8(0x89);
        self.emit_mem_disp32(src.idx(), base, disp);
    }

    /// `movzx dst_32, byte ptr [base + disp32]` (zero-extends byte to 64-bit).
    pub fn movzx_rm8(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(false, dst, base);
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.emit_mem_disp32(dst.idx(), base, disp);
    }

    /// `lea dst, [base + disp32]` (64-bit effective address).
    pub fn lea_rm(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(true, dst, base);
        self.emit_u8(0x8D);
        self.emit_mem_disp32(dst.idx(), base, disp);
    }

    /// `add dst, src` (64-bit).
    pub fn add_rr(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(true, src, dst);
        self.emit_u8(0x01);
        self.emit_modrm(0b11, src.idx(), dst);
    }

    /// `add dst_32, src_32` (32-bit).
    pub fn add_rr32(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(false, src, dst);
        self.emit_u8(0x01);
        self.emit_modrm(0b11, src.idx(), dst);
    }

    /// `sub dst, src` (64-bit).
    pub fn sub_rr(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(true, src, dst);
        self.emit_u8(0x29);
        self.emit_modrm(0b11, src.idx(), dst);
    }

    /// `sub dst_32, src_32` (32-bit).
    pub fn sub_rr32(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(false, src, dst);
        self.emit_u8(0x29);
        self.emit_modrm(0b11, src.idx(), dst);
    }

    /// `imul dst_32, src_32` (signed 32-bit multiply; sets `OF`/`CF` on overflow).
    pub fn imul_rr32(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(false, dst, src);
        self.emit_u8(0x0F);
        self.emit_u8(0xAF);
        self.emit_modrm(0b11, dst.idx(), src);
    }

    /// `add dst_32, imm32`.
    pub fn add_ri32(&mut self, dst: Reg, imm: i32) {
        self.emit_rex_b(false, dst);
        self.emit_u8(0x81);
        self.emit_modrm(0b11, 0, dst);
        self.emit_i32(imm);
    }

    /// `sub dst_32, imm32`.
    pub fn sub_ri32(&mut self, dst: Reg, imm: i32) {
        self.emit_rex_b(false, dst);
        self.emit_u8(0x81);
        self.emit_modrm(0b11, 5, dst);
        self.emit_i32(imm);
    }

    /// `add dst, sign_ext(imm32)` (64-bit).
    pub fn add_ri64(&mut self, dst: Reg, imm: i32) {
        self.emit_rex_b(true, dst);
        self.emit_u8(0x81);
        self.emit_modrm(0b11, 0, dst);
        self.emit_i32(imm);
    }

    /// `sub dst, sign_ext(imm32)` (64-bit).
    pub fn sub_ri64(&mut self, dst: Reg, imm: i32) {
        self.emit_rex_b(true, dst);
        self.emit_u8(0x81);
        self.emit_modrm(0b11, 5, dst);
        self.emit_i32(imm);
    }

    /// `and dst, src` (64-bit).
    pub fn and_rr(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(true, src, dst);
        self.emit_u8(0x21);
        self.emit_modrm(0b11, src.idx(), dst);
    }

    /// `and dst_32, src_32` (32-bit).
    pub fn and_rr32(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(false, src, dst);
        self.emit_u8(0x21);
        self.emit_modrm(0b11, src.idx(), dst);
    }

    /// `or dst, src` (64-bit).
    pub fn or_rr(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(true, src, dst);
        self.emit_u8(0x09);
        self.emit_modrm(0b11, src.idx(), dst);
    }

    /// `or dst_32, src_32` (32-bit).
    pub fn or_rr32(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(false, src, dst);
        self.emit_u8(0x09);
        self.emit_modrm(0b11, src.idx(), dst);
    }

    /// `xor dst, src` (64-bit).
    pub fn xor_rr(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(true, src, dst);
        self.emit_u8(0x31);
        self.emit_modrm(0b11, src.idx(), dst);
    }

    /// `xor dst_32, src_32` (32-bit).
    pub fn xor_rr32(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(false, src, dst);
        self.emit_u8(0x31);
        self.emit_modrm(0b11, src.idx(), dst);
    }

    /// `cmp lhs, rhs` (64-bit).
    pub fn cmp_rr(&mut self, lhs: Reg, rhs: Reg) {
        self.emit_rex(true, rhs, lhs);
        self.emit_u8(0x39);
        self.emit_modrm(0b11, rhs.idx(), lhs);
    }

    /// `cmp lhs_32, rhs_32` (32-bit).
    pub fn cmp_rr32(&mut self, lhs: Reg, rhs: Reg) {
        self.emit_rex(false, rhs, lhs);
        self.emit_u8(0x39);
        self.emit_modrm(0b11, rhs.idx(), lhs);
    }

    /// `cmp dst_32, imm32`.
    pub fn cmp_ri32(&mut self, dst: Reg, imm: i32) {
        self.emit_rex_b(false, dst);
        self.emit_u8(0x81);
        self.emit_modrm(0b11, 7, dst);
        self.emit_i32(imm);
    }

    /// `test a, b` (64-bit).
    pub fn test_rr(&mut self, a: Reg, b: Reg) {
        self.emit_rex(true, b, a);
        self.emit_u8(0x85);
        self.emit_modrm(0b11, b.idx(), a);
    }

    /// `test a_32, b_32` (32-bit).
    pub fn test_rr32(&mut self, a: Reg, b: Reg) {
        self.emit_rex(false, b, a);
        self.emit_u8(0x85);
        self.emit_modrm(0b11, b.idx(), a);
    }

    /// `neg dst_32` (32-bit two's complement negate).
    pub fn neg_r32(&mut self, dst: Reg) {
        self.emit_rex_b(false, dst);
        self.emit_u8(0xF7);
        self.emit_modrm(0b11, 3, dst);
    }

    /// `not dst_32` (32-bit bitwise invert).
    pub fn not_r32(&mut self, dst: Reg) {
        self.emit_rex_b(false, dst);
        self.emit_u8(0xF7);
        self.emit_modrm(0b11, 2, dst);
    }

    /// `cdq` (sign-extend `eax` into `edx:eax`).
    pub fn cdq(&mut self) {
        self.emit_u8(0x99);
    }

    /// `idiv src_32` (signed divide `edx:eax` by `src_32`; quotient in `eax`, remainder in `edx`).
    pub fn idiv_r32(&mut self, src: Reg) {
        self.emit_rex_b(false, src);
        self.emit_u8(0xF7);
        self.emit_modrm(0b11, 7, src);
    }

    /// `shl dst, imm8` (64-bit).
    pub fn shl_ri8(&mut self, dst: Reg, imm: u8) {
        self.emit_rex_b(true, dst);
        self.emit_u8(0xC1);
        self.emit_modrm(0b11, 4, dst);
        self.emit_u8(imm);
    }

    /// `shr dst, imm8` (64-bit logical right shift).
    pub fn shr_ri8(&mut self, dst: Reg, imm: u8) {
        self.emit_rex_b(true, dst);
        self.emit_u8(0xC1);
        self.emit_modrm(0b11, 5, dst);
        self.emit_u8(imm);
    }

    /// `shl dst_32, cl` (32-bit shift left; count masked to 5 bits by hardware).
    pub fn shl_cl32(&mut self, dst: Reg) {
        self.emit_rex_b(false, dst);
        self.emit_u8(0xD3);
        self.emit_modrm(0b11, 4, dst);
    }

    /// `shr dst_32, cl` (32-bit logical shift right; count masked to 5 bits by hardware).
    pub fn shr_cl32(&mut self, dst: Reg) {
        self.emit_rex_b(false, dst);
        self.emit_u8(0xD3);
        self.emit_modrm(0b11, 5, dst);
    }

    /// `sar dst_32, cl` (32-bit arithmetic shift right; count masked to 5 bits by hardware).
    pub fn sar_cl32(&mut self, dst: Reg) {
        self.emit_rex_b(false, dst);
        self.emit_u8(0xD3);
        self.emit_modrm(0b11, 7, dst);
    }

    /// `jmp rel32`; returns byte offset of the 4-byte displacement to patch.
    pub fn jmp_rel32(&mut self) -> usize {
        self.emit_u8(0xE9);
        let patch_off = self.pos();
        self.emit_i32(0);
        patch_off
    }

    /// `jcc rel32`; returns byte offset of the 4-byte displacement to patch.
    pub fn jcc_rel32(&mut self, cond: Cond) -> usize {
        self.emit_u8(0x0F);
        self.emit_u8(0x80 + (cond as u8));
        let patch_off = self.pos();
        self.emit_i32(0);
        patch_off
    }

    /// Patches a `rel32` displacement emitted at `patch_off` to jump to `target_off`.
    pub fn patch_rel32(&mut self, patch_off: usize, target_off: usize) {
        let rel = (target_off as isize) - ((patch_off + 4) as isize);
        let bytes = (rel as i32).to_le_bytes();
        if let Some(slot) = self.code.get_mut(patch_off..patch_off + 4) {
            slot.copy_from_slice(&bytes);
        }
    }

    /// `call rel32`; returns byte offset of the 4-byte displacement to patch.
    pub fn call_rel32(&mut self) -> usize {
        self.emit_u8(0xE8);
        let patch_off = self.pos();
        self.emit_i32(0);
        self.record_call_site();
        patch_off
    }

    /// `call r64`.
    pub fn call_r(&mut self, reg: Reg) {
        self.emit_rex_b(false, reg);
        self.emit_u8(0xFF);
        self.emit_modrm(0b11, 2, reg);
        self.record_call_site();
    }

    /// `movq dst_xmm, src_r64` (bitwise 64-bit transfer into low lane).
    pub fn movq_xr(&mut self, dst: Xmm, src: Reg) {
        self.emit_u8(0x66);
        self.emit_rex_b(true, src);
        self.emit_u8(0x0F);
        self.emit_u8(0x6E);
        self.emit_modrm(0b11, dst.idx(), src);
    }

    /// `movq dst_r64, src_xmm` (bitwise 64-bit transfer from low lane).
    pub fn movq_rx(&mut self, dst: Reg, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex_b(true, dst);
        self.emit_u8(0x0F);
        self.emit_u8(0x7E);
        self.emit_modrm(0b11, src.idx(), dst);
    }

    /// `cvtsi2sd dst_xmm, src_r32` (signed 32-bit int to `f64`).
    pub fn cvtsi2sd_xr32(&mut self, dst: Xmm, src: Reg) {
        self.emit_u8(0xF2);
        self.emit_rex_b(false, src);
        self.emit_u8(0x0F);
        self.emit_u8(0x2A);
        self.emit_modrm(0b11, dst.idx(), src);
    }

    /// `cvtsi2sd dst_xmm, src_r64` (signed 64-bit int to `f64`).
    pub fn cvtsi2sd_xr64(&mut self, dst: Xmm, src: Reg) {
        self.emit_u8(0xF2);
        self.emit_rex_b(true, src);
        self.emit_u8(0x0F);
        self.emit_u8(0x2A);
        self.emit_modrm(0b11, dst.idx(), src);
    }

    /// `cvttsd2si dst_r32, src_xmm` (truncate `f64` to signed 32-bit int; returns `i32::MIN` on NaN/Inf/out-of-range).
    pub fn cvttsd2si_r32x(&mut self, dst: Reg, src: Xmm) {
        self.emit_u8(0xF2);
        if dst.hi() != 0 {
            self.emit_u8(0x40 | (dst.hi() << 2));
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x2C);
        self.emit_u8(0xC0 | (dst.low() << 3) | (src.idx() & 7));
    }

    /// `cvttsd2si dst_r64, src_xmm` (truncate `f64` to signed 64-bit int; returns `i64::MIN` on NaN/Inf/out-of-range).
    pub fn cvttsd2si_r64x(&mut self, dst: Reg, src: Xmm) {
        self.emit_u8(0xF2);
        self.emit_u8(0x48 | (dst.hi() << 2));
        self.emit_u8(0x0F);
        self.emit_u8(0x2C);
        self.emit_u8(0xC0 | (dst.low() << 3) | (src.idx() & 7));
    }

    /// `addsd dst, src` (scalar `f64` add).
    pub fn addsd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_u8(0xF2);
        self.emit_u8(0x0F);
        self.emit_u8(0x58);
        self.emit_u8(0xC0 | (dst.idx() << 3) | src.idx());
    }

    /// `subsd dst, src` (scalar `f64` subtract).
    pub fn subsd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_u8(0xF2);
        self.emit_u8(0x0F);
        self.emit_u8(0x5C);
        self.emit_u8(0xC0 | (dst.idx() << 3) | src.idx());
    }

    /// `mulsd dst, src` (scalar `f64` multiply).
    pub fn mulsd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_u8(0xF2);
        self.emit_u8(0x0F);
        self.emit_u8(0x59);
        self.emit_u8(0xC0 | (dst.idx() << 3) | src.idx());
    }

    /// `divsd dst, src` (scalar `f64` divide).
    pub fn divsd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_u8(0xF2);
        self.emit_u8(0x0F);
        self.emit_u8(0x5E);
        self.emit_u8(0xC0 | (dst.idx() << 3) | src.idx());
    }

    /// `sqrtsd dst, src` (scalar `f64` square root).
    pub fn sqrtsd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_u8(0xF2);
        self.emit_u8(0x0F);
        self.emit_u8(0x51);
        self.emit_u8(0xC0 | (dst.idx() << 3) | src.idx());
    }

    /// `ucomisd a, b` (unordered scalar `f64` compare; sets `PF=1` on NaN).
    pub fn ucomisd(&mut self, a: Xmm, b: Xmm) {
        self.emit_u8(0x66);
        self.emit_u8(0x0F);
        self.emit_u8(0x2E);
        self.emit_u8(0xC0 | (a.idx() << 3) | b.idx());
    }

    /// `movss dst_xmm, [base + disp32]` (scalar `f32` load).
    pub fn movss_xm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.emit_u8(0xF3);
        self.emit_rex_b(false, base);
        self.emit_u8(0x0F);
        self.emit_u8(0x10);
        self.emit_mem_disp32(dst.idx(), base, disp);
    }

    /// `movss [base + disp32], src_xmm` (scalar `f32` store).
    pub fn movss_mx(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.emit_u8(0xF3);
        self.emit_rex_b(false, base);
        self.emit_u8(0x0F);
        self.emit_u8(0x11);
        self.emit_mem_disp32(src.idx(), base, disp);
    }

    /// `cvtss2sd dst, src` (scalar `f32` to `f64`).
    pub fn cvtss2sd(&mut self, dst: Xmm, src: Xmm) {
        self.emit_u8(0xF3);
        self.emit_u8(0x0F);
        self.emit_u8(0x5A);
        self.emit_u8(0xC0 | (dst.idx() << 3) | src.idx());
    }

    /// `cvtsd2ss dst, src` (scalar `f64` to `f32`).
    pub fn cvtsd2ss(&mut self, dst: Xmm, src: Xmm) {
        self.emit_u8(0xF2);
        self.emit_u8(0x0F);
        self.emit_u8(0x5A);
        self.emit_u8(0xC0 | (dst.idx() << 3) | src.idx());
    }

    /// `ret`.
    pub fn ret(&mut self) {
        self.emit_u8(0xC3);
    }
}

#[cfg(test)]
mod tests {
    use super::{Cond, Reg, X64Asm, Xmm};

    #[test]
    fn encodes_r12_and_r13_memory_ops_and_rel32_patches() {
        let mut a = X64Asm::new();
        // mov rax, [r12 + 0x10]: REX.WB (0x49), 0x8B, ModRM(10, 0, 4)=0x84, SIB=0x24, disp32
        a.mov_rm(Reg::Rax, Reg::R12, 0x10);
        assert_eq!(a.code, &[0x49, 0x8B, 0x84, 0x24, 0x10, 0x00, 0x00, 0x00]);

        a.code.clear();
        // mov [r12 + 0x20], rcx: REX.WB (0x49), 0x89, ModRM(10, 1, 4)=0x8C, SIB=0x24, disp32
        a.mov_mr(Reg::R12, 0x20, Reg::Rcx);
        assert_eq!(a.code, &[0x49, 0x89, 0x8C, 0x24, 0x20, 0x00, 0x00, 0x00]);

        a.code.clear();
        // mov rax, [r13 + 0]: REX.WB (0x49), 0x8B, ModRM(10, 0, 5)=0x85, disp32=0
        a.mov_rm(Reg::Rax, Reg::R13, 0);
        assert_eq!(a.code, &[0x49, 0x8B, 0x85, 0x00, 0x00, 0x00, 0x00]);

        a.code.clear();
        // mov [r13 + 0x08], r14: REX.WRB (0x4D), 0x89, ModRM(10, 6, 5)=0xB5, disp32=8
        a.mov_mr(Reg::R13, 0x08, Reg::R14);
        assert_eq!(a.code, &[0x4D, 0x89, 0xB5, 0x08, 0x00, 0x00, 0x00]);

        a.code.clear();
        let j = a.jcc_rel32(Cond::E);
        a.add_rr32(Reg::Rax, Reg::Rcx);
        let target = a.pos();
        a.patch_rel32(j, target);
        // add_rr32 is 2 bytes (0x01 0xC8), so rel32 must be 2.
        assert_eq!(&a.code[0..6], &[0x0F, 0x84, 0x02, 0x00, 0x00, 0x00]);
    }

    #[test]
    fn encodes_movzx_rm8_and_lea_rm() {
        let mut a = X64Asm::new();
        // movzx eax, byte ptr [rsp + 0x08]
        a.movzx_rm8(Reg::Rax, Reg::Rsp, 0x08);
        assert_eq!(a.code, &[0x0F, 0xB6, 0x84, 0x24, 0x08, 0x00, 0x00, 0x00]);

        a.code.clear();
        // movzx r8d, byte ptr [r12 + 0x10]: REX.RB (0x45)
        a.movzx_rm8(Reg::R8, Reg::R12, 0x10);
        assert_eq!(
            a.code,
            &[0x45, 0x0F, 0xB6, 0x84, 0x24, 0x10, 0x00, 0x00, 0x00]
        );

        a.code.clear();
        // movzx ecx, byte ptr [r13 + 0]: REX.B (0x41)
        a.movzx_rm8(Reg::Rcx, Reg::R13, 0);
        assert_eq!(a.code, &[0x41, 0x0F, 0xB6, 0x8D, 0x00, 0x00, 0x00, 0x00]);

        a.code.clear();
        // lea rax, [rsp + 0]: REX.W (0x48), 0x8D, ModRM(10, 0, 4), SIB=0x24, disp32=0
        a.lea_rm(Reg::Rax, Reg::Rsp, 0);
        assert_eq!(a.code, &[0x48, 0x8D, 0x84, 0x24, 0x00, 0x00, 0x00, 0x00]);

        a.code.clear();
        // lea rcx, [r12 + 0x20]: REX.WB (0x49)
        a.lea_rm(Reg::Rcx, Reg::R12, 0x20);
        assert_eq!(a.code, &[0x49, 0x8D, 0x8C, 0x24, 0x20, 0x00, 0x00, 0x00]);

        a.code.clear();
        // lea r14, [r13 + 0x08]: REX.WRB (0x4D)
        a.lea_rm(Reg::R14, Reg::R13, 0x08);
        assert_eq!(a.code, &[0x4D, 0x8D, 0xB5, 0x08, 0x00, 0x00, 0x00]);
    }

    #[test]
    fn encodes_sse2_scalar_ops() {
        let mut a = X64Asm::new();
        a.movq_xr(Xmm::Xmm0, Reg::Rax);
        assert_eq!(a.code, &[0x66, 0x48, 0x0F, 0x6E, 0xC0]);

        a.code.clear();
        a.movq_xr(Xmm::Xmm1, Reg::R8);
        assert_eq!(a.code, &[0x66, 0x49, 0x0F, 0x6E, 0xC8]);

        a.code.clear();
        a.movq_rx(Reg::Rax, Xmm::Xmm0);
        assert_eq!(a.code, &[0x66, 0x48, 0x0F, 0x7E, 0xC0]);

        a.code.clear();
        a.movq_rx(Reg::R8, Xmm::Xmm1);
        assert_eq!(a.code, &[0x66, 0x49, 0x0F, 0x7E, 0xC8]);

        a.code.clear();
        a.cvtsi2sd_xr32(Xmm::Xmm0, Reg::Rax);
        assert_eq!(a.code, &[0xF2, 0x0F, 0x2A, 0xC0]);

        a.code.clear();
        a.cvtsi2sd_xr32(Xmm::Xmm1, Reg::R8);
        assert_eq!(a.code, &[0xF2, 0x41, 0x0F, 0x2A, 0xC8]);

        a.code.clear();
        a.addsd(Xmm::Xmm0, Xmm::Xmm1);
        assert_eq!(a.code, &[0xF2, 0x0F, 0x58, 0xC1]);

        a.code.clear();
        a.subsd(Xmm::Xmm0, Xmm::Xmm1);
        assert_eq!(a.code, &[0xF2, 0x0F, 0x5C, 0xC1]);

        a.code.clear();
        a.mulsd(Xmm::Xmm0, Xmm::Xmm1);
        assert_eq!(a.code, &[0xF2, 0x0F, 0x59, 0xC1]);

        a.code.clear();
        a.divsd(Xmm::Xmm0, Xmm::Xmm1);
        assert_eq!(a.code, &[0xF2, 0x0F, 0x5E, 0xC1]);

        a.code.clear();
        a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
        assert_eq!(a.code, &[0x66, 0x0F, 0x2E, 0xC1]);

        a.code.clear();
        a.movss_xm(Xmm::Xmm0, Reg::Rdx, 0);
        assert_eq!(a.code, &[0xF3, 0x0F, 0x10, 0x82, 0x00, 0x00, 0x00, 0x00]);

        a.code.clear();
        a.movss_xm(Xmm::Xmm1, Reg::R12, 4);
        assert_eq!(
            a.code,
            &[0xF3, 0x41, 0x0F, 0x10, 0x8C, 0x24, 0x04, 0x00, 0x00, 0x00]
        );

        a.code.clear();
        a.movss_mx(Reg::Rdx, 0, Xmm::Xmm0);
        assert_eq!(a.code, &[0xF3, 0x0F, 0x11, 0x82, 0x00, 0x00, 0x00, 0x00]);

        a.code.clear();
        a.movss_mx(Reg::R12, 4, Xmm::Xmm1);
        assert_eq!(
            a.code,
            &[0xF3, 0x41, 0x0F, 0x11, 0x8C, 0x24, 0x04, 0x00, 0x00, 0x00]
        );

        a.code.clear();
        a.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
        assert_eq!(a.code, &[0xF3, 0x0F, 0x5A, 0xC0]);

        a.code.clear();
        a.cvtsd2ss(Xmm::Xmm0, Xmm::Xmm0);
        assert_eq!(a.code, &[0xF2, 0x0F, 0x5A, 0xC0]);
    }
}
