//! Pass 7: Typed SSA [`OptGraph`] → Cranelift IR lowering.
//!
//! Lowers pure Part D1 arithmetic, bitwise, comparison, constant, control-flow, and
//! guard operations directly into Cranelift IR using the exact `(ctx: *mut JitContext) -> i32`
//! ABI, NaN-boxing layout, and cooperative fuel/stop checks as `crate::jit::cranelift`.
//!
//! All boxing of unboxed `I32`/`U32`/`F64`/`Bool` values for deoptimization or fuel-exhaustion
//! exits happens strictly inside cold exit blocks (`builder.set_cold_block`).

use std::collections::{HashMap, HashSet};
use std::mem::offset_of;

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{Block, BlockArg, InstBuilder, MemFlagsData, SigRef, Value, types};
use cranelift_codegen::isa::CallConv;
use cranelift_frontend::{FunctionBuilder, Variable};

use crate::jit::cranelift::{
    DeoptFrame, DeoptSite, JIT_STATUS_BAILOUT, JIT_STATUS_FUEL_EXHAUSTED, JIT_STATUS_OK_INT,
};
use crate::jit::runtime::{JitContext, JitHelpers};

use super::{
    ArithOp, BitOp, BlockId, CmpKind, DomTree, LoopInfo, Op, OptGraph, Repr, Terminator, ValId,
};

// NaN-boxing constants matching `crate::value` and `crate::jit::cranelift`.
const CANONICAL_NAN: i64 = 0x7ff8_0000_0000_0000_u64 as i64;
const TAG_MASK: i64 = 0xfff8_0000_0000_0000_u64 as i64;
const TAG_PREFIX_MASK: i64 = 0xffff_0000_0000_0000_u64 as i64;
const TAG_INT: i64 = 0xfff9_0000_0000_0000_u64 as i64;
const TAG_BOOL: i64 = 0xfffa_0000_0000_0000_u64 as i64;
const TAG_NULL: i64 = 0xfffb_0000_0000_0000_u64 as i64;
const TAG_UNDEFINED: i64 = 0xfffc_0000_0000_0000_u64 as i64;

/// Maps an SSA [`Repr`] to its Cranelift IR scalar type.
#[inline]
fn repr_to_cl_type(repr: Repr) -> types::Type {
    match repr {
        Repr::I32 | Repr::U32 => types::I32,
        Repr::F64 => types::F64,
        Repr::Bool => types::I8,
        Repr::Boxed => types::I64,
    }
}

/// Checks whether every operation and terminator in `graph` can be lowered soundly
/// without mutating the `FunctionBuilder`.
fn graph_supported_for_lowering(graph: &OptGraph) -> bool {
    if graph.blocks.is_empty() || graph.entry.idx() >= graph.blocks.len() {
        return false;
    }

    let reprs = graph.repr_map();

    for bb in &graph.blocks {
        for inst in &bb.insts {
            match &inst.op {
                Op::ConstI32(_)
                | Op::ConstF64(_)
                | Op::ConstBool(_)
                | Op::ConstUndef
                | Op::ConstNull
                | Op::ConstBoxed(_)
                | Op::This
                | Op::Nop => {}
                Op::Param(r) => {
                    if *r >= graph.reg_count {
                        return false;
                    }
                }
                Op::Copy(_)
                | Op::CheckInt { .. }
                | Op::CheckNumber { .. }
                | Op::CheckBool { .. }
                | Op::UnboxI32(_)
                | Op::UnboxF64(_)
                | Op::UnboxBool(_)
                | Op::BoxI32(_)
                | Op::BoxF64(_)
                | Op::BoxBool(_)
                | Op::I32ToF64(_)
                | Op::F64ToI32(_)
                | Op::ArithI32 { .. }
                | Op::ArithI32Wrap { .. }
                | Op::ArithF64 { .. }
                | Op::BitI32 { .. }
                | Op::CmpI32 { .. }
                | Op::CmpF64 { .. }
                | Op::NotBool(_) => {}
                Op::CmpBoxed { kind, .. } => {
                    if !matches!(kind, CmpKind::StrictEq | CmpKind::StrictNe) {
                        return false;
                    }
                }
                Op::Truthy(v) => {
                    // Boxed `Truthy` on arbitrary heap handles (e.g. strings) requires
                    // inspecting heap length; fall back if still boxed.
                    if matches!(reprs.get(v).copied().unwrap_or(Repr::Boxed), Repr::Boxed) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        if matches!(bb.term, Terminator::Branch { cond, .. }
            if matches!(reprs.get(&cond).copied().unwrap_or(Repr::Boxed), Repr::Boxed))
        {
            return false;
        }
    }
    true
}

/// Lowers `graph` into Cranelift IR on `builder`.
///
/// The caller must already have configured `builder.func.signature` to `(ctx: ptr_ty) -> i32`.
/// Returns `Some(deopt_sites)` on success, or `None` (without touching `builder`) if `graph`
/// contains any operation not yet supported by this lowering pass.
pub fn lower_to_cranelift(
    builder: &mut FunctionBuilder<'_>,
    graph: &OptGraph,
    ptr_ty: types::Type,
    call_conv: CallConv,
    has_fuel_limit: bool,
) -> Option<Vec<DeoptSite>> {
    if !graph_supported_for_lowering(graph) {
        return None;
    }

    let dom = DomTree::compute(graph);
    let loops = LoopInfo::find_loops(graph, &dom);

    // Precompute backedge set `(src_bb, dst_bb)` where `dst_bb` is a loop header
    // and `src_bb` lies in that loop's body.
    let mut backedges: HashSet<(BlockId, BlockId)> = HashSet::new();
    for lp in &loops.loops {
        for &latch in &lp.latches {
            backedges.insert((latch, lp.header));
        }
    }

    // Import `float_mod(f64, f64) -> f64` signature for `ArithF64 { op: Mod }`.
    let float_mod_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::F64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::F64));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::F64));
        builder.import_signature(sig)
    };

    // Create entry block and load invariant fields from `JitContext`.
    let entry_cl = builder.create_block();
    builder.append_block_params_for_function_params(entry_cl);
    builder.switch_to_block(entry_cl);
    let ctx_ptr = builder.block_params(entry_cl)[0];

    let regs_ptr = builder.ins().load(
        ptr_ty,
        MemFlagsData::trusted(),
        ctx_ptr,
        offset_of!(JitContext, regs_ptr) as i32,
    );
    let this_bits = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        ctx_ptr,
        offset_of!(JitContext, this_bits) as i32,
    );
    let helpers_ptr = builder.ins().load(
        ptr_ty,
        MemFlagsData::trusted().with_readonly(),
        ctx_ptr,
        offset_of!(JitContext, helpers) as i32,
    );
    let stop_word_ptr = builder.ins().load(
        ptr_ty,
        MemFlagsData::trusted().with_readonly(),
        ctx_ptr,
        offset_of!(JitContext, stop_word_ptr) as i32,
    );
    let fuel_init = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        ctx_ptr,
        offset_of!(JitContext, fuel) as i32,
    );
    let fuel_var = builder.declare_var(types::I64);
    builder.def_var(fuel_var, fuel_init);

    let mut state = LowerState {
        graph,
        ptr_ty,
        ctx_ptr,
        regs_ptr,
        this_bits,
        helpers_ptr,
        stop_word_ptr,
        fuel_var,
        has_fuel_limit,
        float_mod_sig,
        values: HashMap::with_capacity(graph.next_val as usize),
        cl_blocks: Vec::with_capacity(graph.blocks.len()),
        deopt_sites: Vec::new(),
        backedges,
    };

    // Allocate one Cranelift block per graph block and attach phi block parameters upfront.
    for bb in &graph.blocks {
        let cl_blk = builder.create_block();
        for phi in &bb.phis {
            let ty = repr_to_cl_type(phi.repr);
            let param = builder.append_block_param(cl_blk, ty);
            state.values.insert(phi.id, (param, phi.repr));
        }
        state.cl_blocks.push(cl_blk);
    }

    // Entry cooperative stop check (matches `cranelift.rs`).
    {
        let entry_pc = graph.block(graph.entry).start_pc;
        let word =
            builder
                .ins()
                .atomic_load(types::I64, MemFlagsData::trusted(), state.stop_word_ptr);
        let stop_bit = builder.ins().band_imm_u(word, 1);
        let stopped = builder.ins().icmp_imm_s(IntCC::NotEqual, stop_bit, 0);
        let stop_blk = builder.create_block();
        builder.set_cold_block(stop_blk);
        let entry_target = state.cl_blocks[graph.entry.idx()];
        builder
            .ins()
            .brif(stopped, stop_blk, &[], entry_target, &[]);
        builder.switch_to_block(stop_blk);
        state.emit_fuel_exhausted_return(builder, entry_pc, &[]);
    }

    // Lower every block in RPO so all dominating definitions precede uses.
    for &bb_id in &dom.rpo {
        let bi = bb_id.idx();
        let cl_blk = state.cl_blocks[bi];
        builder.switch_to_block(cl_blk);

        let insts = &graph.blocks[bi].insts;
        for inst in insts {
            if !state.lower_inst(builder, inst.id, &inst.op, inst.repr) {
                return None;
            }
        }

        let term = graph.blocks[bi].term;
        state.lower_terminator(builder, bb_id, term)?;
    }

    // Ensure any unreachable blocks in the graph still have a valid terminator.
    let rpo_set: HashSet<BlockId> = dom.rpo.iter().copied().collect();
    for bb in &graph.blocks {
        if !rpo_set.contains(&bb.id) {
            builder.switch_to_block(state.cl_blocks[bb.id.idx()]);
            builder
                .ins()
                .trap(cranelift_codegen::ir::TrapCode::unwrap_user(1));
        }
    }

    Some(state.deopt_sites)
}

struct LowerState<'a> {
    graph: &'a OptGraph,
    ptr_ty: types::Type,
    ctx_ptr: Value,
    regs_ptr: Value,
    this_bits: Value,
    helpers_ptr: Value,
    stop_word_ptr: Value,
    fuel_var: Variable,
    has_fuel_limit: bool,
    float_mod_sig: SigRef,
    values: HashMap<ValId, (Value, Repr)>,
    cl_blocks: Vec<Block>,
    deopt_sites: Vec<DeoptSite>,
    backedges: HashSet<(BlockId, BlockId)>,
}

impl<'a> LowerState<'a> {
    #[inline]
    fn get_val(&self, id: ValId) -> Option<(Value, Repr)> {
        self.values.get(&id).copied()
    }

    #[inline]
    fn set_val(&mut self, id: ValId, val: Value, repr: Repr) {
        self.values.insert(id, (val, repr));
    }

    #[inline]
    fn flush_fuel(&self, builder: &mut FunctionBuilder<'_>) {
        let fuel = builder.use_var(self.fuel_var);
        builder.ins().store(
            MemFlagsData::trusted(),
            fuel,
            self.ctx_ptr,
            offset_of!(JitContext, fuel) as i32,
        );
    }

    #[inline]
    fn is_int(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let mask = builder.ins().iconst(types::I64, TAG_PREFIX_MASK);
        let prefix = builder.ins().band(val, mask);
        builder.ins().icmp_imm_s(IntCC::Equal, prefix, TAG_INT)
    }

    #[inline]
    fn is_bool(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let mask = builder.ins().iconst(types::I64, TAG_PREFIX_MASK);
        let prefix = builder.ins().band(val, mask);
        builder.ins().icmp_imm_s(IntCC::Equal, prefix, TAG_BOOL)
    }

    #[inline]
    fn is_f64(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let mask = builder.ins().iconst(types::I64, TAG_MASK);
        let masked = builder.ins().band(val, mask);
        builder.ins().icmp_imm_s(IntCC::NotEqual, masked, TAG_MASK)
    }

    #[inline]
    fn is_number(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let int_flag = self.is_int(builder, val);
        let f64_flag = self.is_f64(builder, val);
        builder.ins().bor(int_flag, f64_flag)
    }

    #[inline]
    fn box_i32(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let ext = builder.ins().uextend(types::I64, val);
        let tag = builder.ins().iconst(types::I64, TAG_INT);
        builder.ins().bor(tag, ext)
    }

    #[inline]
    fn box_bool(&self, builder: &mut FunctionBuilder<'_>, flag: Value) -> Value {
        let ext = builder.ins().uextend(types::I64, flag);
        let tag = builder.ins().iconst(types::I64, TAG_BOOL);
        builder.ins().bor(tag, ext)
    }

    #[inline]
    fn box_f64(&self, builder: &mut FunctionBuilder<'_>, f: Value) -> Value {
        let is_nan = builder.ins().fcmp(FloatCC::Unordered, f, f);
        let raw_bits = builder.ins().bitcast(types::I64, MemFlagsData::new(), f);
        let canon = builder.ins().iconst(types::I64, CANONICAL_NAN);
        builder.ins().select(is_nan, canon, raw_bits)
    }

    fn box_u32(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let is_high = builder.ins().icmp_imm_s(IntCC::SignedLessThan, val, 0);
        let f64_blk = builder.create_block();
        let smi_blk = builder.create_block();
        let done_blk = builder.create_block();
        let out_param = builder.append_block_param(done_blk, types::I64);
        builder.ins().brif(is_high, f64_blk, &[], smi_blk, &[]);

        builder.switch_to_block(f64_blk);
        let f = builder.ins().fcvt_from_uint(types::F64, val);
        let boxed_f = self.box_f64(builder, f);
        builder.ins().jump(done_blk, &[BlockArg::Value(boxed_f)]);

        builder.switch_to_block(smi_blk);
        let boxed_i = self.box_i32(builder, val);
        builder.ins().jump(done_blk, &[BlockArg::Value(boxed_i)]);

        builder.switch_to_block(done_blk);
        out_param
    }

    fn box_to_i64(&self, builder: &mut FunctionBuilder<'_>, val: Value, repr: Repr) -> Value {
        match repr {
            Repr::I32 => self.box_i32(builder, val),
            Repr::U32 => self.box_u32(builder, val),
            Repr::F64 => self.box_f64(builder, val),
            Repr::Bool => self.box_bool(builder, val),
            Repr::Boxed => val,
        }
    }

    fn unbox_to_f64(&self, builder: &mut FunctionBuilder<'_>, val: Value, repr: Repr) -> Value {
        match repr {
            Repr::F64 => val,
            Repr::I32 => builder.ins().fcvt_from_sint(types::F64, val),
            Repr::U32 => builder.ins().fcvt_from_uint(types::F64, val),
            Repr::Bool => {
                let ext = builder.ins().uextend(types::I32, val);
                builder.ins().fcvt_from_sint(types::F64, ext)
            }
            Repr::Boxed => {
                let is_i = self.is_int(builder, val);
                let int_blk = builder.create_block();
                let f64_blk = builder.create_block();
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::F64);
                builder.ins().brif(is_i, int_blk, &[], f64_blk, &[]);

                builder.switch_to_block(int_blk);
                let iv = builder.ins().ireduce(types::I32, val);
                let fv = builder.ins().fcvt_from_sint(types::F64, iv);
                builder.ins().jump(done_blk, &[BlockArg::Value(fv)]);

                builder.switch_to_block(f64_blk);
                let dv = builder.ins().bitcast(types::F64, MemFlagsData::new(), val);
                builder.ins().jump(done_blk, &[BlockArg::Value(dv)]);

                builder.switch_to_block(done_blk);
                out_param
            }
        }
    }

    fn convert_repr(
        &self,
        builder: &mut FunctionBuilder<'_>,
        val: Value,
        from: Repr,
        to: Repr,
    ) -> Value {
        if from == to {
            return val;
        }
        match (from, to) {
            (Repr::Boxed, Repr::I32) | (Repr::Boxed, Repr::U32) => {
                builder.ins().ireduce(types::I32, val)
            }
            (Repr::Boxed, Repr::F64) => self.unbox_to_f64(builder, val, Repr::Boxed),
            (Repr::Boxed, Repr::Bool) => {
                let bit = builder.ins().band_imm_u(val, 1);
                builder.ins().ireduce(types::I8, bit)
            }
            (_, Repr::Boxed) => self.box_to_i64(builder, val, from),
            (Repr::I32, Repr::F64) => builder.ins().fcvt_from_sint(types::F64, val),
            (Repr::U32, Repr::F64) => builder.ins().fcvt_from_uint(types::F64, val),
            (Repr::I32, Repr::U32) | (Repr::U32, Repr::I32) => val,
            (Repr::Bool, Repr::F64) => self.unbox_to_f64(builder, val, Repr::Bool),
            (Repr::Bool, Repr::I32) | (Repr::Bool, Repr::U32) => {
                builder.ins().uextend(types::I32, val)
            }
            (Repr::F64, Repr::I32) => self.f64_to_i32_trunc(builder, val),
            (Repr::F64, Repr::U32) => builder.ins().fcvt_to_uint_sat(types::I32, val),
            (Repr::I32, Repr::Bool) | (Repr::U32, Repr::Bool) => {
                builder.ins().icmp_imm_s(IntCC::NotEqual, val, 0)
            }
            (Repr::F64, Repr::Bool) => {
                let zero = builder.ins().f64const(0.0);
                let ne_zero = builder.ins().fcmp(FloatCC::NotEqual, val, zero);
                let not_nan = builder.ins().fcmp(FloatCC::Equal, val, val);
                builder.ins().band(ne_zero, not_nan)
            }
            (Repr::I32, Repr::I32)
            | (Repr::U32, Repr::U32)
            | (Repr::F64, Repr::F64)
            | (Repr::Bool, Repr::Bool) => val,
        }
    }

    fn f64_to_i32_trunc(&self, builder: &mut FunctionBuilder<'_>, f: Value) -> Value {
        // Use saturating truncation to match fast-path JS `ToInt32` for in-range values.
        builder.ins().fcvt_to_sint_sat(types::I32, f)
    }

    /// Builds a [`DeoptSite`] walking `frame_idx`'s caller chain (outermost → innermost).
    fn record_deopt_site(&mut self, frame_idx: u32) -> (u32, u32) {
        let mut frames = Vec::new();
        let mut cur = self.graph.frames.get(frame_idx as usize);
        let resume_pc = cur.map_or(0, |f| f.pc);
        while let Some(fs) = cur {
            frames.push(DeoptFrame {
                proto_id: self.graph.proto_id,
                resume_pc: fs.pc,
            });
            cur = fs.caller.as_deref();
        }
        frames.reverse();
        if frames.is_empty() {
            frames.push(DeoptFrame {
                proto_id: self.graph.proto_id,
                resume_pc,
            });
        }
        let site_idx = self.deopt_sites.len() as u32;
        self.deopt_sites.push(DeoptSite { frames });
        (site_idx, resume_pc)
    }

    /// Creates a cold deoptimization exit block that boxes live `FrameState` values ONLY
    /// on the cold path, writes `resume_pc` / `deopt_site_id` / `fuel`, and returns
    /// `JIT_STATUS_BAILOUT`.
    fn fill_cold_deopt_block(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        deopt_blk: Block,
        frame_idx: u32,
    ) {
        builder.set_cold_block(deopt_blk);
        builder.switch_to_block(deopt_blk);

        let (site_idx, resume_pc) = self.record_deopt_site(frame_idx);

        // Box and store every live register from the FrameState snapshot ONLY in this cold block.
        if let Some(fs) = self.graph.frames.get(frame_idx as usize) {
            let live: Vec<(u16, ValId)> = fs.live_regs.clone();
            for (reg, vid) in live {
                if let Some((val, repr)) = self.get_val(vid) {
                    let boxed = self.box_to_i64(builder, val, repr);
                    builder.ins().store(
                        MemFlagsData::trusted(),
                        boxed,
                        self.regs_ptr,
                        (reg as i32) * 8,
                    );
                }
            }
        }

        self.flush_fuel(builder);
        let pc_v = builder.ins().iconst(types::I32, i64::from(resume_pc));
        builder.ins().store(
            MemFlagsData::trusted(),
            pc_v,
            self.ctx_ptr,
            offset_of!(JitContext, resume_pc) as i32,
        );
        let site_v = builder.ins().iconst(types::I32, i64::from(site_idx));
        builder.ins().store(
            MemFlagsData::trusted(),
            site_v,
            self.ctx_ptr,
            offset_of!(JitContext, deopt_site_id) as i32,
        );
        let status = builder
            .ins()
            .iconst(types::I32, i64::from(JIT_STATUS_BAILOUT));
        builder.ins().return_(&[status]);
    }

    fn emit_fuel_exhausted_return(
        &self,
        builder: &mut FunctionBuilder<'_>,
        resume_pc: u32,
        live_regs: &[(u16, Value, Repr)],
    ) {
        for &(reg, val, repr) in live_regs {
            let boxed = self.box_to_i64(builder, val, repr);
            builder.ins().store(
                MemFlagsData::trusted(),
                boxed,
                self.regs_ptr,
                (reg as i32) * 8,
            );
        }
        self.flush_fuel(builder);
        let pc_v = builder.ins().iconst(types::I32, i64::from(resume_pc));
        builder.ins().store(
            MemFlagsData::trusted(),
            pc_v,
            self.ctx_ptr,
            offset_of!(JitContext, resume_pc) as i32,
        );
        let no_site = builder.ins().iconst(types::I32, i64::from(u32::MAX));
        builder.ins().store(
            MemFlagsData::trusted(),
            no_site,
            self.ctx_ptr,
            offset_of!(JitContext, deopt_site_id) as i32,
        );
        let status = builder
            .ins()
            .iconst(types::I32, i64::from(JIT_STATUS_FUEL_EXHAUSTED));
        builder.ins().return_(&[status]);
    }

    fn emit_deopt_if(&mut self, builder: &mut FunctionBuilder<'_>, cond: Value, frame_idx: u32) {
        let deopt_blk = builder.create_block();
        let ok_blk = builder.create_block();
        builder.ins().brif(cond, deopt_blk, &[], ok_blk, &[]);
        self.fill_cold_deopt_block(builder, deopt_blk, frame_idx);
        builder.switch_to_block(ok_blk);
    }

    fn lower_inst(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        id: ValId,
        op: &Op,
        result_repr: Repr,
    ) -> bool {
        match op {
            Op::ConstI32(v) => {
                let cv = builder.ins().iconst(types::I32, i64::from(*v));
                self.set_val(id, cv, Repr::I32);
            }
            Op::ConstF64(v) => {
                let cv = builder.ins().f64const(*v);
                self.set_val(id, cv, Repr::F64);
            }
            Op::ConstBool(v) => {
                let cv = builder.ins().iconst(types::I8, i64::from(*v));
                self.set_val(id, cv, Repr::Bool);
            }
            Op::ConstUndef => {
                let cv = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                self.set_val(id, cv, Repr::Boxed);
            }
            Op::ConstNull => {
                let cv = builder.ins().iconst(types::I64, TAG_NULL);
                self.set_val(id, cv, Repr::Boxed);
            }
            Op::ConstBoxed(bits) => {
                let cv = builder.ins().iconst(types::I64, *bits as i64);
                self.set_val(id, cv, Repr::Boxed);
            }
            Op::Param(reg) => {
                let v = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    self.regs_ptr,
                    (*reg as i32) * 8,
                );
                self.set_val(id, v, Repr::Boxed);
            }
            Op::This => {
                self.set_val(id, self.this_bits, Repr::Boxed);
            }
            Op::Nop => {
                let cv = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                self.set_val(id, cv, Repr::Boxed);
            }
            Op::Copy(src) => {
                let Some((val, repr)) = self.get_val(*src) else {
                    return false;
                };
                let converted = self.convert_repr(builder, val, repr, result_repr);
                self.set_val(id, converted, result_repr);
            }

            // --- Checks (exit to cold deopt block; never rejoin fast path) ---
            Op::CheckInt { val, frame } => {
                let Some((v, repr)) = self.get_val(*val) else {
                    return false;
                };
                match repr {
                    Repr::I32 => {
                        self.set_val(id, v, Repr::I32);
                    }
                    Repr::U32 => {
                        let is_neg = builder.ins().icmp_imm_s(IntCC::SignedLessThan, v, 0);
                        self.emit_deopt_if(builder, is_neg, *frame);
                        self.set_val(id, v, Repr::I32);
                    }
                    Repr::Boxed => {
                        let is_i = self.is_int(builder, v);
                        let is_not_i = builder.ins().bxor_imm_u(is_i, 1);
                        self.emit_deopt_if(builder, is_not_i, *frame);
                        self.set_val(id, v, Repr::Boxed);
                    }
                    Repr::F64 => {
                        let min_v = builder.ins().f64const(-2_147_483_648.0);
                        let max_v = builder.ins().f64const(2_147_483_647.0);
                        let ge_min = builder.ins().fcmp(FloatCC::GreaterThanOrEqual, v, min_v);
                        let le_max = builder.ins().fcmp(FloatCC::LessThanOrEqual, v, max_v);
                        let in_range = builder.ins().band(ge_min, le_max);
                        let raw_bits = builder.ins().bitcast(types::I64, MemFlagsData::new(), v);
                        let neg_zero = builder
                            .ins()
                            .iconst(types::I64, (-0.0_f64).to_bits() as i64);
                        let not_neg_zero = builder.ins().icmp(IntCC::NotEqual, raw_bits, neg_zero);
                        let ok = builder.ins().band(in_range, not_neg_zero);
                        let not_ok = builder.ins().bxor_imm_u(ok, 1);
                        self.emit_deopt_if(builder, not_ok, *frame);
                        let iv = builder.ins().fcvt_to_sint(types::I32, v);
                        let back = builder.ins().fcvt_from_sint(types::F64, iv);
                        let not_exact = builder.ins().fcmp(FloatCC::NotEqual, back, v);
                        self.emit_deopt_if(builder, not_exact, *frame);
                        self.set_val(id, v, Repr::F64);
                    }
                    Repr::Bool => {
                        let deopt_blk = builder.create_block();
                        let dead = builder.create_block();
                        builder.ins().jump(deopt_blk, &[]);
                        self.fill_cold_deopt_block(builder, deopt_blk, *frame);
                        builder.switch_to_block(dead);
                        self.set_val(id, v, result_repr);
                    }
                }
            }
            Op::CheckNumber { val, frame } => {
                let Some((v, repr)) = self.get_val(*val) else {
                    return false;
                };
                match repr {
                    Repr::I32 | Repr::U32 | Repr::F64 => {
                        self.set_val(id, v, repr);
                    }
                    Repr::Boxed => {
                        let is_n = self.is_number(builder, v);
                        let not_n = builder.ins().bxor_imm_u(is_n, 1);
                        self.emit_deopt_if(builder, not_n, *frame);
                        self.set_val(id, v, Repr::Boxed);
                    }
                    Repr::Bool => {
                        let deopt_blk = builder.create_block();
                        let dead = builder.create_block();
                        builder.ins().jump(deopt_blk, &[]);
                        self.fill_cold_deopt_block(builder, deopt_blk, *frame);
                        builder.switch_to_block(dead);
                        self.set_val(id, v, result_repr);
                    }
                }
            }
            Op::CheckBool { val, frame } => {
                let Some((v, repr)) = self.get_val(*val) else {
                    return false;
                };
                match repr {
                    Repr::Bool => {
                        self.set_val(id, v, Repr::Bool);
                    }
                    Repr::Boxed => {
                        let is_b = self.is_bool(builder, v);
                        let not_b = builder.ins().bxor_imm_u(is_b, 1);
                        self.emit_deopt_if(builder, not_b, *frame);
                        self.set_val(id, v, Repr::Boxed);
                    }
                    _ => {
                        let deopt_blk = builder.create_block();
                        let dead = builder.create_block();
                        builder.ins().jump(deopt_blk, &[]);
                        self.fill_cold_deopt_block(builder, deopt_blk, *frame);
                        builder.switch_to_block(dead);
                        self.set_val(id, v, result_repr);
                    }
                }
            }

            // --- Boxing / unboxing / conversions ---
            Op::UnboxI32(src) => {
                let Some((v, repr)) = self.get_val(*src) else {
                    return false;
                };
                let iv = self.convert_repr(builder, v, repr, Repr::I32);
                self.set_val(id, iv, Repr::I32);
            }
            Op::UnboxF64(src) => {
                let Some((v, repr)) = self.get_val(*src) else {
                    return false;
                };
                let fv = self.unbox_to_f64(builder, v, repr);
                self.set_val(id, fv, Repr::F64);
            }
            Op::UnboxBool(src) => {
                let Some((v, repr)) = self.get_val(*src) else {
                    return false;
                };
                let bv = self.convert_repr(builder, v, repr, Repr::Bool);
                self.set_val(id, bv, Repr::Bool);
            }
            Op::BoxI32(src) => {
                let Some((v, repr)) = self.get_val(*src) else {
                    return false;
                };
                let boxed = if repr == Repr::U32 {
                    self.box_u32(builder, v)
                } else {
                    let iv = self.convert_repr(builder, v, repr, Repr::I32);
                    self.box_i32(builder, iv)
                };
                self.set_val(id, boxed, Repr::Boxed);
            }
            Op::BoxF64(src) => {
                let Some((v, repr)) = self.get_val(*src) else {
                    return false;
                };
                let fv = self.unbox_to_f64(builder, v, repr);
                let boxed = self.box_f64(builder, fv);
                self.set_val(id, boxed, Repr::Boxed);
            }
            Op::BoxBool(src) => {
                let Some((v, repr)) = self.get_val(*src) else {
                    return false;
                };
                let bv = self.convert_repr(builder, v, repr, Repr::Bool);
                let boxed = self.box_bool(builder, bv);
                self.set_val(id, boxed, Repr::Boxed);
            }
            Op::I32ToF64(src) => {
                let Some((v, repr)) = self.get_val(*src) else {
                    return false;
                };
                let fv = match repr {
                    Repr::U32 => builder.ins().fcvt_from_uint(types::F64, v),
                    Repr::I32 => builder.ins().fcvt_from_sint(types::F64, v),
                    _ => self.unbox_to_f64(builder, v, repr),
                };
                self.set_val(id, fv, Repr::F64);
            }
            Op::F64ToI32(src) => {
                let Some((v, repr)) = self.get_val(*src) else {
                    return false;
                };
                let fv = self.unbox_to_f64(builder, v, repr);
                let iv = self.f64_to_i32_trunc(builder, fv);
                self.set_val(id, iv, Repr::I32);
            }

            // --- Checked I32 arithmetic ---
            Op::ArithI32 {
                op,
                lhs,
                rhs,
                no_overflow,
                frame,
            } => {
                let Some((lv, lr)) = self.get_val(*lhs) else {
                    return false;
                };
                let li = self.convert_repr(builder, lv, lr, Repr::I32);
                let res = match op {
                    ArithOp::Neg => {
                        if !*no_overflow {
                            let is_zero = builder.ins().icmp_imm_s(IntCC::Equal, li, 0);
                            let is_min =
                                builder
                                    .ins()
                                    .icmp_imm_s(IntCC::Equal, li, i64::from(i32::MIN));
                            let bad = builder.ins().bor(is_zero, is_min);
                            self.emit_deopt_if(builder, bad, *frame);
                        }
                        builder.ins().ineg(li)
                    }
                    ArithOp::Add | ArithOp::Sub | ArithOp::Mul | ArithOp::Div | ArithOp::Mod => {
                        let Some(rhs_id) = rhs else {
                            return false;
                        };
                        let Some((rv, rr)) = self.get_val(*rhs_id) else {
                            return false;
                        };
                        let ri = self.convert_repr(builder, rv, rr, Repr::I32);
                        match op {
                            ArithOp::Add => {
                                if *no_overflow {
                                    builder.ins().iadd(li, ri)
                                } else {
                                    let (r, ovf) = builder.ins().sadd_overflow(li, ri);
                                    self.emit_deopt_if(builder, ovf, *frame);
                                    r
                                }
                            }
                            ArithOp::Sub => {
                                if *no_overflow {
                                    builder.ins().isub(li, ri)
                                } else {
                                    let (r, ovf) = builder.ins().ssub_overflow(li, ri);
                                    self.emit_deopt_if(builder, ovf, *frame);
                                    r
                                }
                            }
                            ArithOp::Mul => {
                                if *no_overflow {
                                    builder.ins().imul(li, ri)
                                } else {
                                    let (r, ovf) = builder.ins().smul_overflow(li, ri);
                                    self.emit_deopt_if(builder, ovf, *frame);
                                    let is_zero = builder.ins().icmp_imm_s(IntCC::Equal, r, 0);
                                    let or_bits = builder.ins().bor(li, ri);
                                    let either_neg =
                                        builder.ins().icmp_imm_s(IntCC::SignedLessThan, or_bits, 0);
                                    let neg_zero = builder.ins().band(is_zero, either_neg);
                                    self.emit_deopt_if(builder, neg_zero, *frame);
                                    r
                                }
                            }
                            ArithOp::Div => {
                                let rhs_zero = builder.ins().icmp_imm_s(IntCC::Equal, ri, 0);
                                self.emit_deopt_if(builder, rhs_zero, *frame);
                                let l_min =
                                    builder
                                        .ins()
                                        .icmp_imm_s(IntCC::Equal, li, i64::from(i32::MIN));
                                let r_m1 = builder.ins().icmp_imm_s(IntCC::Equal, ri, -1);
                                let min_div = builder.ins().band(l_min, r_m1);
                                self.emit_deopt_if(builder, min_div, *frame);
                                let l_zero = builder.ins().icmp_imm_s(IntCC::Equal, li, 0);
                                let r_neg = builder.ins().icmp_imm_s(IntCC::SignedLessThan, ri, 0);
                                let neg_zero = builder.ins().band(l_zero, r_neg);
                                self.emit_deopt_if(builder, neg_zero, *frame);
                                let rem = builder.ins().srem(li, ri);
                                let non_exact = builder.ins().icmp_imm_s(IntCC::NotEqual, rem, 0);
                                self.emit_deopt_if(builder, non_exact, *frame);
                                builder.ins().sdiv(li, ri)
                            }
                            ArithOp::Mod => {
                                let rhs_zero = builder.ins().icmp_imm_s(IntCC::Equal, ri, 0);
                                self.emit_deopt_if(builder, rhs_zero, *frame);
                                let l_min =
                                    builder
                                        .ins()
                                        .icmp_imm_s(IntCC::Equal, li, i64::from(i32::MIN));
                                let r_m1 = builder.ins().icmp_imm_s(IntCC::Equal, ri, -1);
                                let min_mod = builder.ins().band(l_min, r_m1);
                                self.emit_deopt_if(builder, min_mod, *frame);
                                let rem = builder.ins().srem(li, ri);
                                let rem_zero = builder.ins().icmp_imm_s(IntCC::Equal, rem, 0);
                                let l_neg = builder.ins().icmp_imm_s(IntCC::SignedLessThan, li, 0);
                                let neg_zero = builder.ins().band(rem_zero, l_neg);
                                self.emit_deopt_if(builder, neg_zero, *frame);
                                rem
                            }
                            ArithOp::Neg => return false,
                        }
                    }
                };
                self.set_val(id, res, Repr::I32);
            }

            // --- Wrapping I32 arithmetic (zero overflow check!) ---
            Op::ArithI32Wrap { op, lhs, rhs } => {
                let Some((lv, lr)) = self.get_val(*lhs) else {
                    return false;
                };
                let li = self.convert_repr(builder, lv, lr, Repr::I32);
                let res = match op {
                    ArithOp::Neg => builder.ins().ineg(li),
                    ArithOp::Add | ArithOp::Sub | ArithOp::Mul | ArithOp::Div | ArithOp::Mod => {
                        let Some(rhs_id) = rhs else {
                            return false;
                        };
                        let Some((rv, rr)) = self.get_val(*rhs_id) else {
                            return false;
                        };
                        let ri = self.convert_repr(builder, rv, rr, Repr::I32);
                        match op {
                            ArithOp::Add => builder.ins().iadd(li, ri),
                            ArithOp::Sub => builder.ins().isub(li, ri),
                            ArithOp::Mul => builder.ins().imul(li, ri),
                            ArithOp::Div => {
                                let rhs_zero = builder.ins().icmp_imm_s(IntCC::Equal, ri, 0);
                                let safe_blk = builder.create_block();
                                let zero_blk = builder.create_block();
                                let done_blk = builder.create_block();
                                let out_p = builder.append_block_param(done_blk, types::I32);
                                builder.ins().brif(rhs_zero, zero_blk, &[], safe_blk, &[]);
                                builder.switch_to_block(zero_blk);
                                let z = builder.ins().iconst(types::I32, 0);
                                builder.ins().jump(done_blk, &[BlockArg::Value(z)]);
                                builder.switch_to_block(safe_blk);
                                let l_min =
                                    builder
                                        .ins()
                                        .icmp_imm_s(IntCC::Equal, li, i64::from(i32::MIN));
                                let r_m1 = builder.ins().icmp_imm_s(IntCC::Equal, ri, -1);
                                let min_div = builder.ins().band(l_min, r_m1);
                                let normal_blk = builder.create_block();
                                let min_blk = builder.create_block();
                                builder.ins().brif(min_div, min_blk, &[], normal_blk, &[]);
                                builder.switch_to_block(min_blk);
                                let min_v = builder.ins().iconst(types::I32, i64::from(i32::MIN));
                                builder.ins().jump(done_blk, &[BlockArg::Value(min_v)]);
                                builder.switch_to_block(normal_blk);
                                let q = builder.ins().sdiv(li, ri);
                                builder.ins().jump(done_blk, &[BlockArg::Value(q)]);
                                builder.switch_to_block(done_blk);
                                out_p
                            }
                            ArithOp::Mod => {
                                let rhs_zero = builder.ins().icmp_imm_s(IntCC::Equal, ri, 0);
                                let l_min =
                                    builder
                                        .ins()
                                        .icmp_imm_s(IntCC::Equal, li, i64::from(i32::MIN));
                                let r_m1 = builder.ins().icmp_imm_s(IntCC::Equal, ri, -1);
                                let min_mod = builder.ins().band(l_min, r_m1);
                                let special = builder.ins().bor(rhs_zero, min_mod);
                                let safe_blk = builder.create_block();
                                let zero_blk = builder.create_block();
                                let done_blk = builder.create_block();
                                let out_p = builder.append_block_param(done_blk, types::I32);
                                builder.ins().brif(special, zero_blk, &[], safe_blk, &[]);
                                builder.switch_to_block(zero_blk);
                                let z = builder.ins().iconst(types::I32, 0);
                                builder.ins().jump(done_blk, &[BlockArg::Value(z)]);
                                builder.switch_to_block(safe_blk);
                                let r = builder.ins().srem(li, ri);
                                builder.ins().jump(done_blk, &[BlockArg::Value(r)]);
                                builder.switch_to_block(done_blk);
                                out_p
                            }
                            ArithOp::Neg => return false,
                        }
                    }
                };
                self.set_val(id, res, Repr::I32);
            }

            // --- F64 arithmetic ---
            Op::ArithF64 { op, lhs, rhs } => {
                let Some((lv, lr)) = self.get_val(*lhs) else {
                    return false;
                };
                let lf = self.unbox_to_f64(builder, lv, lr);
                let res = match op {
                    ArithOp::Neg => builder.ins().fneg(lf),
                    ArithOp::Add | ArithOp::Sub | ArithOp::Mul | ArithOp::Div | ArithOp::Mod => {
                        let Some(rhs_id) = rhs else {
                            return false;
                        };
                        let Some((rv, rr)) = self.get_val(*rhs_id) else {
                            return false;
                        };
                        let rf = self.unbox_to_f64(builder, rv, rr);
                        match op {
                            ArithOp::Add => builder.ins().fadd(lf, rf),
                            ArithOp::Sub => builder.ins().fsub(lf, rf),
                            ArithOp::Mul => builder.ins().fmul(lf, rf),
                            ArithOp::Div => builder.ins().fdiv(lf, rf),
                            ArithOp::Mod => {
                                let fn_ptr = builder.ins().load(
                                    self.ptr_ty,
                                    MemFlagsData::trusted().with_readonly(),
                                    self.helpers_ptr,
                                    offset_of!(JitHelpers, float_mod) as i32,
                                );
                                let call = builder.ins().call_indirect(
                                    self.float_mod_sig,
                                    fn_ptr,
                                    &[lf, rf],
                                );
                                builder.inst_results(call)[0]
                            }
                            ArithOp::Neg => return false,
                        }
                    }
                };
                self.set_val(id, res, Repr::F64);
            }

            // --- Bitwise I32 ops (shift counts masked `& 31` per JS spec) ---
            Op::BitI32 { op, lhs, rhs } => {
                let Some((lv, lr)) = self.get_val(*lhs) else {
                    return false;
                };
                let li = self.convert_repr(builder, lv, lr, Repr::I32);
                let res = match op {
                    BitOp::Not => builder.ins().bnot(li),
                    BitOp::And | BitOp::Or | BitOp::Xor | BitOp::Shl | BitOp::Shr | BitOp::UShr => {
                        let Some(rhs_id) = rhs else {
                            return false;
                        };
                        let Some((rv, rr)) = self.get_val(*rhs_id) else {
                            return false;
                        };
                        let ri = self.convert_repr(builder, rv, rr, Repr::I32);
                        match op {
                            BitOp::And => builder.ins().band(li, ri),
                            BitOp::Or => builder.ins().bor(li, ri),
                            BitOp::Xor => builder.ins().bxor(li, ri),
                            BitOp::Shl => {
                                let sh = builder.ins().band_imm_u(ri, 31);
                                builder.ins().ishl(li, sh)
                            }
                            BitOp::Shr => {
                                let sh = builder.ins().band_imm_u(ri, 31);
                                builder.ins().sshr(li, sh)
                            }
                            BitOp::UShr => {
                                let sh = builder.ins().band_imm_u(ri, 31);
                                builder.ins().ushr(li, sh)
                            }
                            BitOp::Not => return false,
                        }
                    }
                };
                let out_repr = if *op == BitOp::UShr && result_repr == Repr::U32 {
                    Repr::U32
                } else {
                    Repr::I32
                };
                self.set_val(id, res, out_repr);
            }

            // --- Comparisons ---
            Op::CmpI32 { kind, lhs, rhs } => {
                let (Some((lv, lr)), Some((rv, rr))) = (self.get_val(*lhs), self.get_val(*rhs))
                else {
                    return false;
                };
                let li = self.convert_repr(builder, lv, lr, Repr::I32);
                let ri = self.convert_repr(builder, rv, rr, Repr::I32);
                let cc = match kind {
                    CmpKind::Lt => IntCC::SignedLessThan,
                    CmpKind::Le => IntCC::SignedLessThanOrEqual,
                    CmpKind::Gt => IntCC::SignedGreaterThan,
                    CmpKind::Ge => IntCC::SignedGreaterThanOrEqual,
                    CmpKind::Eq | CmpKind::StrictEq => IntCC::Equal,
                    CmpKind::Ne | CmpKind::StrictNe => IntCC::NotEqual,
                };
                let b = builder.ins().icmp(cc, li, ri);
                self.set_val(id, b, Repr::Bool);
            }
            Op::CmpF64 { kind, lhs, rhs } => {
                let (Some((lv, lr)), Some((rv, rr))) = (self.get_val(*lhs), self.get_val(*rhs))
                else {
                    return false;
                };
                let lf = self.unbox_to_f64(builder, lv, lr);
                let rf = self.unbox_to_f64(builder, rv, rr);
                let cc = match kind {
                    CmpKind::Lt => FloatCC::LessThan,
                    CmpKind::Le => FloatCC::LessThanOrEqual,
                    CmpKind::Gt => FloatCC::GreaterThan,
                    CmpKind::Ge => FloatCC::GreaterThanOrEqual,
                    CmpKind::Eq | CmpKind::StrictEq => FloatCC::Equal,
                    CmpKind::Ne | CmpKind::StrictNe => FloatCC::NotEqual,
                };
                let b = builder.ins().fcmp(cc, lf, rf);
                self.set_val(id, b, Repr::Bool);
            }
            Op::CmpBoxed { kind, lhs, rhs, .. } => {
                let (Some((lv, lr)), Some((rv, rr))) = (self.get_val(*lhs), self.get_val(*rhs))
                else {
                    return false;
                };
                let lb = self.box_to_i64(builder, lv, lr);
                let rb = self.box_to_i64(builder, rv, rr);
                let is_eq = self.emit_strict_eq_boxed(builder, lb, rb);
                let res = match kind {
                    CmpKind::StrictEq => is_eq,
                    CmpKind::StrictNe => builder.ins().bxor_imm_u(is_eq, 1),
                    _ => return false,
                };
                self.set_val(id, res, Repr::Bool);
            }
            Op::Truthy(src) => {
                let Some((v, repr)) = self.get_val(*src) else {
                    return false;
                };
                let b = match repr {
                    Repr::Bool => v,
                    Repr::I32 | Repr::U32 => builder.ins().icmp_imm_s(IntCC::NotEqual, v, 0),
                    Repr::F64 => {
                        let zero = builder.ins().f64const(0.0);
                        let ne_zero = builder.ins().fcmp(FloatCC::NotEqual, v, zero);
                        let not_nan = builder.ins().fcmp(FloatCC::Equal, v, v);
                        builder.ins().band(ne_zero, not_nan)
                    }
                    Repr::Boxed => return false,
                };
                self.set_val(id, b, Repr::Bool);
            }
            Op::NotBool(src) => {
                let Some((v, repr)) = self.get_val(*src) else {
                    return false;
                };
                let b = self.convert_repr(builder, v, repr, Repr::Bool);
                let neg = builder.ins().bxor_imm_u(b, 1);
                self.set_val(id, neg, Repr::Bool);
            }
            _ => return false,
        }
        true
    }

    /// Strict equality `lhs === rhs` for NaN-boxed `I64` values (handles `-0.0 === +0.0`
    /// and `NaN !== NaN`).
    fn emit_strict_eq_boxed(
        &self,
        builder: &mut FunctionBuilder<'_>,
        lhs: Value,
        rhs: Value,
    ) -> Value {
        let bits_eq = builder.ins().icmp(IntCC::Equal, lhs, rhs);
        let l_is_f64 = self.is_f64(builder, lhs);
        let r_is_f64 = self.is_f64(builder, rhs);
        let both_f64 = builder.ins().band(l_is_f64, r_is_f64);

        let f64_blk = builder.create_block();
        let non_f64_blk = builder.create_block();
        let done_blk = builder.create_block();
        let out_p = builder.append_block_param(done_blk, types::I8);
        builder.ins().brif(both_f64, f64_blk, &[], non_f64_blk, &[]);

        builder.switch_to_block(f64_blk);
        let lf = builder.ins().bitcast(types::F64, MemFlagsData::new(), lhs);
        let rf = builder.ins().bitcast(types::F64, MemFlagsData::new(), rhs);
        let feq = builder.ins().fcmp(FloatCC::Equal, lf, rf);
        builder.ins().jump(done_blk, &[BlockArg::Value(feq)]);

        builder.switch_to_block(non_f64_blk);
        // Non-f64 values (ints, bools, null, undefined, handles) compare equal on identical bits.
        builder.ins().jump(done_blk, &[BlockArg::Value(bits_eq)]);

        builder.switch_to_block(done_blk);
        out_p
    }

    fn collect_phi_args(
        &self,
        builder: &mut FunctionBuilder<'_>,
        src_bb: BlockId,
        dst_bb: BlockId,
    ) -> Option<Vec<BlockArg>> {
        let phis = &self.graph.blocks[dst_bb.idx()].phis;
        let mut args = Vec::with_capacity(phis.len());
        for phi in phis {
            let vid = phi
                .args
                .iter()
                .find_map(|&(pred, v)| (pred == src_bb).then_some(v))?;
            let (val, repr) = self.get_val(vid)?;
            let converted = self.convert_repr(builder, val, repr, phi.repr);
            args.push(BlockArg::Value(converted));
        }
        Some(args)
    }

    fn collect_backedge_live_regs(
        &self,
        src_bb: BlockId,
        dst_bb: BlockId,
    ) -> Vec<(u16, Value, Repr)> {
        let phis = &self.graph.blocks[dst_bb.idx()].phis;
        let mut live = Vec::with_capacity(phis.len());
        for phi in phis {
            if let Some(vid) = phi
                .args
                .iter()
                .find_map(|&(pred, v)| (pred == src_bb).then_some(v))
                && let Some((val, repr)) = self.get_val(vid)
            {
                live.push((phi.reg, val, repr));
            }
        }
        live
    }

    /// Emits a jump from `src_bb` to `dst_bb`, inserting cooperative stop & fuel checks
    /// on every loop backedge.
    fn emit_jump_edge(
        &self,
        builder: &mut FunctionBuilder<'_>,
        src_bb: BlockId,
        dst_bb: BlockId,
    ) -> Option<()> {
        let phi_args = self.collect_phi_args(builder, src_bb, dst_bb)?;
        let dst_cl = self.cl_blocks[dst_bb.idx()];

        if !self.backedges.contains(&(src_bb, dst_bb)) {
            builder.ins().jump(dst_cl, &phi_args);
            return Some(());
        }

        // Loop backedge: cooperative stop check first.
        let resume_pc = self.graph.blocks[dst_bb.idx()].start_pc;
        let live_regs = self.collect_backedge_live_regs(src_bb, dst_bb);

        let stop_word =
            builder
                .ins()
                .atomic_load(types::I64, MemFlagsData::trusted(), self.stop_word_ptr);
        let stop_bit = builder.ins().band_imm_u(stop_word, 1);
        let is_stopped = builder.ins().icmp_imm_s(IntCC::NotEqual, stop_bit, 0);
        let stop_prep = builder.create_block();
        builder.set_cold_block(stop_prep);
        let after_stop = builder.create_block();
        builder
            .ins()
            .brif(is_stopped, stop_prep, &[], after_stop, &[]);

        builder.switch_to_block(stop_prep);
        self.emit_fuel_exhausted_return(builder, resume_pc, &live_regs);

        builder.switch_to_block(after_stop);
        if !self.has_fuel_limit {
            builder.ins().jump(dst_cl, &phi_args);
            return Some(());
        }

        let fuel = builder.use_var(self.fuel_var);
        let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, fuel, 0);
        let exhausted_prep = builder.create_block();
        builder.set_cold_block(exhausted_prep);
        let cont = builder.create_block();
        builder.ins().brif(is_empty, exhausted_prep, &[], cont, &[]);

        builder.switch_to_block(exhausted_prep);
        self.emit_fuel_exhausted_return(builder, resume_pc, &live_regs);

        builder.switch_to_block(cont);
        let next_fuel = builder.ins().iadd_imm_s(fuel, -1);
        builder.def_var(self.fuel_var, next_fuel);
        builder.ins().jump(dst_cl, &phi_args);
        Some(())
    }

    fn lower_terminator(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        bb_id: BlockId,
        term: Terminator,
    ) -> Option<()> {
        match term {
            Terminator::Jump(target) => {
                self.emit_jump_edge(builder, bb_id, target)?;
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                let (cv, cr) = self.get_val(cond)?;
                let b = self.convert_repr(builder, cv, cr, Repr::Bool);
                let then_is_back = self.backedges.contains(&(bb_id, then_bb));
                let else_is_back = self.backedges.contains(&(bb_id, else_bb));
                let then_has_phis = !self.graph.blocks[then_bb.idx()].phis.is_empty();
                let else_has_phis = !self.graph.blocks[else_bb.idx()].phis.is_empty();

                if !then_is_back && !else_is_back && !then_has_phis && !else_has_phis {
                    builder.ins().brif(
                        b,
                        self.cl_blocks[then_bb.idx()],
                        &[],
                        self.cl_blocks[else_bb.idx()],
                        &[],
                    );
                } else {
                    let then_tramp = builder.create_block();
                    let else_tramp = builder.create_block();
                    builder.ins().brif(b, then_tramp, &[], else_tramp, &[]);

                    builder.switch_to_block(then_tramp);
                    self.emit_jump_edge(builder, bb_id, then_bb)?;

                    builder.switch_to_block(else_tramp);
                    self.emit_jump_edge(builder, bb_id, else_bb)?;
                }
            }
            Terminator::Return(val_id) => {
                let (val, repr) = self.get_val(val_id)?;
                let boxed = self.box_to_i64(builder, val, repr);
                self.flush_fuel(builder);
                builder.ins().store(
                    MemFlagsData::trusted(),
                    boxed,
                    self.ctx_ptr,
                    offset_of!(JitContext, out_bits) as i32,
                );
                let status = builder
                    .ins()
                    .iconst(types::I32, i64::from(JIT_STATUS_OK_INT));
                builder.ins().return_(&[status]);
            }
            Terminator::Deopt { frame } => {
                let deopt_blk = builder.create_block();
                builder.ins().jump(deopt_blk, &[]);
                self.fill_cold_deopt_block(builder, deopt_blk, frame);
            }
            Terminator::Unreachable => {
                builder
                    .ins()
                    .trap(cranelift_codegen::ir::TrapCode::unwrap_user(1));
            }
        }
        Some(())
    }
}
