//! Cranelift IR-to-native-machine-code compiler for hot numeric bytecode functions.

use std::collections::HashSet;
use std::sync::Arc;

use cranelift_codegen::Context;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{AbiParam, Block, InstBuilder, MemFlagsData, types};
use cranelift_codegen::isa::{self, TargetIsa};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use target_lexicon::Triple;

use crate::bytecode::{FunctionProto, OpCode};
use crate::jit::exec_mem::ExecMem;

/// Return status: payload is a signed 64-bit integer result.
pub const JIT_STATUS_OK_INT: i32 = 0;

/// Return status: payload is a boolean result (`0` = `false`, `1` = `true`).
pub const JIT_STATUS_OK_BOOL: i32 = 1;

/// Return status: function returned `undefined`.
pub const JIT_STATUS_OK_UNDEF: i32 = 2;

/// Return status: cooperative fuel budget hit zero during a loop back-edge.
pub const JIT_STATUS_FUEL_EXHAUSTED: i32 = 3;

/// Return status: runtime assumption violated (overflow or `undefined` operand);
/// caller must fall back to the interpreter for exact ECMAScript semantics.
pub const JIT_STATUS_BAILOUT: i32 = 4;

const TAG_INT: i8 = 0;
const TAG_BOOL: i8 = 1;
const TAG_UNDEF: i8 = 2;

const MAX_SAFE_INT: i64 = (1i64 << 53) - 1;
const MIN_SAFE_INT: i64 = -MAX_SAFE_INT;

/// Outcome of executing a [`CompiledNativeFn`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JitOutcome {
    /// Function returned an integer payload.
    Int(i64),
    /// Function returned a boolean value.
    Bool(bool),
    /// Function returned `undefined`.
    Undefined,
    /// Cooperative fuel budget reached zero.
    FuelExhausted,
    /// Runtime bailout requiring fallback to the bytecode interpreter.
    Bailout,
}

/// Native machine code compiled from an eligible [`FunctionProto`].
#[derive(Debug)]
pub struct CompiledNativeFn {
    mem: ExecMem,
    code_size: usize,
}

impl CompiledNativeFn {
    /// Executes the compiled native function with integer parameters and cooperative fuel.
    ///
    /// Returns [`JitOutcome::Bailout`] if fewer arguments than `param_count` are supplied.
    pub fn execute(&self, params: &[i64], fuel: &mut u64) -> JitOutcome {
        let mut out = 0i64;
        let Some(status) = self.mem.call(params, fuel, &mut out) else {
            return JitOutcome::Bailout;
        };
        match status {
            JIT_STATUS_OK_INT => JitOutcome::Int(out),
            JIT_STATUS_OK_BOOL => JitOutcome::Bool(out != 0),
            JIT_STATUS_OK_UNDEF => JitOutcome::Undefined,
            JIT_STATUS_FUEL_EXHAUSTED => JitOutcome::FuelExhausted,
            _ => JitOutcome::Bailout,
        }
    }

    /// Returns the raw compiled machine code byte size (before page rounding).
    #[inline]
    pub fn code_size(&self) -> usize {
        self.code_size
    }

    /// Returns the page-aligned executable mapping size in bytes.
    #[inline]
    pub fn mapped_size(&self) -> usize {
        self.mem.len()
    }

    /// Returns the number of parameters expected by the compiled function.
    #[inline]
    pub fn param_count(&self) -> usize {
        self.mem.param_count()
    }
}

/// Cranelift compiler targeting the host architecture.
pub struct JitCompiler {
    isa: Arc<dyn TargetIsa>,
}

impl std::fmt::Debug for JitCompiler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JitCompiler")
            .field("triple", &self.isa.triple().to_string())
            .finish()
    }
}

impl JitCompiler {
    /// Creates a Cranelift compiler configured for the host target triple.
    pub fn new() -> Result<Self, String> {
        let triple = Triple::host();
        let isa_builder = isa::lookup(triple.clone())
            .map_err(|err| format!("unsupported JIT host target {triple}: {err}"))?;
        let mut flag_builder = settings::builder();
        flag_builder
            .set("opt_level", "speed")
            .map_err(|err| format!("failed to configure Cranelift opt_level: {err}"))?;
        let flags = settings::Flags::new(flag_builder);
        let isa = isa_builder
            .finish(flags)
            .map_err(|err| format!("failed to initialize Cranelift ISA for {triple}: {err}"))?;
        Ok(Self { isa })
    }

    /// Compiles `proto` into native machine code if every opcode is eligible.
    ///
    /// Returns `None` when the function is ineligible (unsupported opcodes,
    /// closures, rest parameters, empty code) or if compilation/mapping fails.
    pub fn compile(&self, proto: &FunctionProto) -> Option<CompiledNativeFn> {
        if !is_eligible(proto) {
            return None;
        }
        let code_bytes = self.emit_machine_code(proto, None)?;
        let code_size = code_bytes.len();
        let mem = ExecMem::from_code(&code_bytes, proto.param_count as usize).ok()?;
        Some(CompiledNativeFn { mem, code_size })
    }

    /// Compiles an on-stack-replacement (OSR) native entry point starting at loop header `entry_pc`.
    ///
    /// The returned function expects `reg_count * 2` `i64` slots in `params`:
    /// register values at `[0..reg_count]` and runtime type tags at `[reg_count..2*reg_count]`.
    pub fn compile_osr(&self, proto: &FunctionProto, entry_pc: u32) -> Option<CompiledNativeFn> {
        if !is_eligible(proto) || (entry_pc as usize) >= proto.code.len() {
            return None;
        }
        let reg_count = proto.reg_count as usize;
        let param_slots = reg_count.checked_mul(2)?;
        let code_bytes = self.emit_machine_code(proto, Some(entry_pc as usize))?;
        let code_size = code_bytes.len();
        let mem = ExecMem::from_code(&code_bytes, param_slots).ok()?;
        Some(CompiledNativeFn { mem, code_size })
    }

    fn emit_machine_code(
        &self,
        proto: &FunctionProto,
        osr_entry: Option<usize>,
    ) -> Option<Vec<u8>> {
        let mut ctx = Context::new();
        let ptr_ty = self.isa.pointer_type();
        let call_conv = self.isa.frontend_config().default_call_conv;
        let mut signature = cranelift_codegen::ir::Signature::new(call_conv);
        signature.params.push(AbiParam::new(ptr_ty)); // params_ptr
        signature.params.push(AbiParam::new(ptr_ty)); // fuel_ptr
        signature.params.push(AbiParam::new(ptr_ty)); // out_ptr
        signature.returns.push(AbiParam::new(types::I32));
        ctx.func.signature = signature;

        let mut fb_ctx = FunctionBuilderContext::new();
        {
            let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
            build_ir(&mut builder, proto, osr_entry)?;
            builder.seal_all_blocks();
            builder.finalize(self.isa.frontend_config());
        }

        let mut trap_sink = cranelift_codegen::control::ControlPlane::default();
        let compiled = ctx.compile(self.isa.as_ref(), &mut trap_sink).ok()?;
        Some(compiled.code_buffer().to_vec())
    }
}

/// Returns `true` when `proto` can be compiled by the numeric/integer Cranelift backend.
pub fn is_eligible(proto: &FunctionProto) -> bool {
    if proto.is_async || proto.has_rest || !proto.upvalues.is_empty() || proto.code.is_empty() {
        return false;
    }
    let reg_count = proto.reg_count as usize;
    if reg_count == 0 || usize::from(proto.param_count) > reg_count {
        return false;
    }
    let code_len = proto.code.len();
    for op in &proto.code {
        if !is_op_supported(*op, reg_count, code_len) {
            return false;
        }
    }
    true
}

fn is_op_supported(op: OpCode, reg_count: usize, code_len: usize) -> bool {
    let valid_reg = |r: u16| (r as usize) < reg_count;
    let valid_target = |t: u32| (t as usize) < code_len;

    match op {
        OpCode::Nop => true,
        OpCode::LoadSmi { dst, .. }
        | OpCode::LoadBool { dst, .. }
        | OpCode::LoadUndef { dst }
        | OpCode::IncLocal { dst }
        | OpCode::Return { src: dst } => valid_reg(dst),
        OpCode::Move { dst, src } | OpCode::Neg { dst, src } | OpCode::Not { dst, src } => {
            valid_reg(dst) && valid_reg(src)
        }
        OpCode::Add { dst, a, b }
        | OpCode::AddInt { dst, a, b }
        | OpCode::Sub { dst, a, b }
        | OpCode::Mul { dst, a, b }
        | OpCode::Lt { dst, a, b }
        | OpCode::LessInt { dst, a, b }
        | OpCode::LtEq { dst, a, b }
        | OpCode::Gt { dst, a, b }
        | OpCode::GtEq { dst, a, b }
        | OpCode::StrictEq { dst, a, b }
        | OpCode::EqEq { dst, a, b }
        | OpCode::StrictNe { dst, a, b }
        | OpCode::BangEq { dst, a, b } => valid_reg(dst) && valid_reg(a) && valid_reg(b),
        OpCode::Jump { target } | OpCode::LoopBack { target } => valid_target(target),
        OpCode::JumpIfFalse { cond, target } | OpCode::JumpIfTrue { cond, target } => {
            valid_reg(cond) && valid_target(target)
        }
        _ => false,
    }
}

struct IrState {
    val_vars: Vec<Variable>,
    tag_vars: Vec<Variable>,
    fuel_ptr: cranelift_codegen::ir::Value,
    out_ptr: cranelift_codegen::ir::Value,
    fuel_exhausted_block: Block,
    bailout_block: Block,
}

fn collect_block_starts(code: &[OpCode], osr_entry: Option<usize>) -> HashSet<usize> {
    let mut starts = HashSet::new();
    starts.insert(0);
    if let Some(pc) = osr_entry {
        starts.insert(pc);
    }
    for (idx, op) in code.iter().enumerate() {
        match *op {
            OpCode::Jump { target } | OpCode::LoopBack { target } => {
                starts.insert(target as usize);
                if idx + 1 < code.len() {
                    starts.insert(idx + 1);
                }
            }
            OpCode::JumpIfFalse { target, .. } | OpCode::JumpIfTrue { target, .. } => {
                starts.insert(target as usize);
                if idx + 1 < code.len() {
                    starts.insert(idx + 1);
                }
            }
            OpCode::Return { .. } if idx + 1 < code.len() => {
                starts.insert(idx + 1);
            }
            _ => {}
        }
    }
    starts
}

fn build_ir(
    builder: &mut FunctionBuilder<'_>,
    proto: &FunctionProto,
    osr_entry: Option<usize>,
) -> Option<()> {
    let entry_block = builder.create_block();
    builder.append_block_params_for_function_params(entry_block);

    let fuel_exhausted_block = builder.create_block();
    let bailout_block = builder.create_block();

    let starts = collect_block_starts(&proto.code, osr_entry);
    let mut blocks: Vec<Option<Block>> = vec![None; proto.code.len()];
    for &idx in &starts {
        if let Some(slot) = blocks.get_mut(idx) {
            *slot = Some(builder.create_block());
        }
    }

    let reg_count = proto.reg_count as usize;
    let mut val_vars = Vec::with_capacity(reg_count);
    let mut tag_vars = Vec::with_capacity(reg_count);
    for _ in 0..reg_count {
        val_vars.push(builder.declare_var(types::I64));
        tag_vars.push(builder.declare_var(types::I8));
    }

    builder.switch_to_block(entry_block);
    let entry_params = builder.block_params(entry_block);
    let params_ptr = *entry_params.first()?;
    let fuel_ptr = *entry_params.get(1)?;
    let out_ptr = *entry_params.get(2)?;

    if let Some(osr_pc) = osr_entry {
        for r in 0..reg_count {
            let val_offset = (r * 8) as i32;
            let tag_offset = ((reg_count + r) * 8) as i32;
            let val =
                builder
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), params_ptr, val_offset);
            let tag_i64 =
                builder
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), params_ptr, tag_offset);
            let tag = builder.ins().ireduce(types::I8, tag_i64);
            builder.def_var(val_vars[r], val);
            builder.def_var(tag_vars[r], tag);
        }
        let target_block = blocks.get(osr_pc).copied().flatten()?;
        builder.ins().jump(target_block, &[]);
    } else {
        let zero_i64 = builder.ins().iconst(types::I64, 0);
        let tag_int = builder.ins().iconst(types::I8, i64::from(TAG_INT));
        let tag_undef = builder.ins().iconst(types::I8, i64::from(TAG_UNDEF));
        for r in 0..reg_count {
            if r < proto.param_count as usize {
                let offset = (r * 8) as i32;
                let val =
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), params_ptr, offset);
                builder.def_var(val_vars[r], val);
                builder.def_var(tag_vars[r], tag_int);
            } else {
                builder.def_var(val_vars[r], zero_i64);
                builder.def_var(tag_vars[r], tag_undef);
            }
        }
        let first_block = blocks.first().copied().flatten()?;
        builder.ins().jump(first_block, &[]);
    }

    builder.switch_to_block(fuel_exhausted_block);
    let fuel_code = builder
        .ins()
        .iconst(types::I32, i64::from(JIT_STATUS_FUEL_EXHAUSTED));
    builder.ins().return_(&[fuel_code]);

    builder.switch_to_block(bailout_block);
    let bail_code = builder
        .ins()
        .iconst(types::I32, i64::from(JIT_STATUS_BAILOUT));
    builder.ins().return_(&[bail_code]);

    let state = IrState {
        val_vars,
        tag_vars,
        fuel_ptr,
        out_ptr,
        fuel_exhausted_block,
        bailout_block,
    };

    let mut block_terminated = true;
    for (idx, op) in proto.code.iter().copied().enumerate() {
        if let Some(blk) = blocks.get(idx).copied().flatten() {
            if !block_terminated {
                builder.ins().jump(blk, &[]);
            }
            builder.switch_to_block(blk);
        } else if block_terminated {
            continue;
        }

        let next_block = blocks.get(idx + 1).copied().flatten();
        block_terminated = emit_op(builder, &state, op, &blocks, next_block)?;
    }

    if !block_terminated {
        builder.ins().jump(bailout_block, &[]);
    }
    Some(())
}

fn check_not_undef(builder: &mut FunctionBuilder<'_>, state: &IrState, reg: u16) -> Option<()> {
    let tag = builder.use_var(*state.tag_vars.get(reg as usize)?);
    let is_undef = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, tag, i64::from(TAG_UNDEF));
    let cont = builder.create_block();
    builder
        .ins()
        .brif(is_undef, state.bailout_block, &[], cont, &[]);
    builder.switch_to_block(cont);
    Some(())
}

fn check_safe_int(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState,
    val: cranelift_codegen::ir::Value,
) {
    let max_val = builder.ins().iconst(types::I64, MAX_SAFE_INT);
    let min_val = builder.ins().iconst(types::I64, MIN_SAFE_INT);
    let above = builder.ins().icmp(IntCC::SignedGreaterThan, val, max_val);
    let below = builder.ins().icmp(IntCC::SignedLessThan, val, min_val);
    let out_of_range = builder.ins().bor(above, below);
    let ok = builder.create_block();
    builder
        .ins()
        .brif(out_of_range, state.bailout_block, &[], ok, &[]);
    builder.switch_to_block(ok);
}

fn emit_op(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState,
    op: OpCode,
    blocks: &[Option<Block>],
    next_block: Option<Block>,
) -> Option<bool> {
    match op {
        OpCode::Nop => Some(false),
        OpCode::LoadSmi { dst, val } => emit_const(builder, state, dst, i64::from(val), TAG_INT),
        OpCode::LoadBool { dst, val } => emit_const(builder, state, dst, i64::from(val), TAG_BOOL),
        OpCode::LoadUndef { dst } => emit_const(builder, state, dst, 0, TAG_UNDEF),
        OpCode::Move { dst, src } => emit_move(builder, state, dst, src),
        OpCode::IncLocal { dst } => emit_inc_local(builder, state, dst),
        OpCode::Add { dst, a, b } | OpCode::AddInt { dst, a, b } => {
            emit_checked_arith(builder, state, dst, a, b, ArithOp::Add)
        }
        OpCode::Sub { dst, a, b } => emit_checked_arith(builder, state, dst, a, b, ArithOp::Sub),
        OpCode::Mul { dst, a, b } => emit_checked_arith(builder, state, dst, a, b, ArithOp::Mul),
        OpCode::Neg { dst, src } => emit_neg(builder, state, dst, src),
        OpCode::Not { dst, src } => emit_not(builder, state, dst, src),
        OpCode::Lt { dst, a, b } | OpCode::LessInt { dst, a, b } => {
            emit_cmp(builder, state, dst, a, b, IntCC::SignedLessThan)
        }
        OpCode::LtEq { dst, a, b } => {
            emit_cmp(builder, state, dst, a, b, IntCC::SignedLessThanOrEqual)
        }
        OpCode::Gt { dst, a, b } => emit_cmp(builder, state, dst, a, b, IntCC::SignedGreaterThan),
        OpCode::GtEq { dst, a, b } => {
            emit_cmp(builder, state, dst, a, b, IntCC::SignedGreaterThanOrEqual)
        }
        OpCode::StrictEq { dst, a, b } => emit_strict_eq(builder, state, dst, a, b, false),
        OpCode::StrictNe { dst, a, b } => emit_strict_eq(builder, state, dst, a, b, true),
        OpCode::EqEq { dst, a, b } => emit_abstract_eq(builder, state, dst, a, b, false),
        OpCode::BangEq { dst, a, b } => emit_abstract_eq(builder, state, dst, a, b, true),
        OpCode::Jump { target } => {
            let blk = blocks.get(target as usize).copied().flatten()?;
            builder.ins().jump(blk, &[]);
            Some(true)
        }
        OpCode::LoopBack { target } => emit_loop_back(builder, state, blocks, target),
        OpCode::JumpIfFalse { cond, target } => {
            emit_branch(builder, state, blocks, next_block, cond, target, false)
        }
        OpCode::JumpIfTrue { cond, target } => {
            emit_branch(builder, state, blocks, next_block, cond, target, true)
        }
        OpCode::Return { src } => emit_return(builder, state, src),
        _ => None,
    }
}

fn emit_const(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState,
    dst: u16,
    val: i64,
    tag: i8,
) -> Option<bool> {
    let v = builder.ins().iconst(types::I64, val);
    let t = builder.ins().iconst(types::I8, i64::from(tag));
    builder.def_var(*state.val_vars.get(dst as usize)?, v);
    builder.def_var(*state.tag_vars.get(dst as usize)?, t);
    Some(false)
}

fn emit_move(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState,
    dst: u16,
    src: u16,
) -> Option<bool> {
    let v = builder.use_var(*state.val_vars.get(src as usize)?);
    let t = builder.use_var(*state.tag_vars.get(src as usize)?);
    builder.def_var(*state.val_vars.get(dst as usize)?, v);
    builder.def_var(*state.tag_vars.get(dst as usize)?, t);
    Some(false)
}

fn emit_inc_local(builder: &mut FunctionBuilder<'_>, state: &IrState, dst: u16) -> Option<bool> {
    check_not_undef(builder, state, dst)?;
    let a = builder.use_var(*state.val_vars.get(dst as usize)?);
    let one = builder.ins().iconst(types::I64, 1);
    let (sum, overflow) = builder.ins().sadd_overflow(a, one);
    let ok = builder.create_block();
    builder
        .ins()
        .brif(overflow, state.bailout_block, &[], ok, &[]);
    builder.switch_to_block(ok);
    check_safe_int(builder, state, sum);
    let t = builder.ins().iconst(types::I8, i64::from(TAG_INT));
    builder.def_var(*state.val_vars.get(dst as usize)?, sum);
    builder.def_var(*state.tag_vars.get(dst as usize)?, t);
    Some(false)
}

fn emit_neg(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState,
    dst: u16,
    src: u16,
) -> Option<bool> {
    check_not_undef(builder, state, src)?;
    let a = builder.use_var(*state.val_vars.get(src as usize)?);
    let min_val = builder.ins().iconst(types::I64, i64::MIN);
    let is_min = builder.ins().icmp(IntCC::Equal, a, min_val);
    let is_zero = builder.ins().icmp_imm_s(IntCC::Equal, a, 0);
    let should_bail = builder.ins().bor(is_min, is_zero);
    let ok = builder.create_block();
    builder
        .ins()
        .brif(should_bail, state.bailout_block, &[], ok, &[]);
    builder.switch_to_block(ok);
    let neg = builder.ins().ineg(a);
    check_safe_int(builder, state, neg);
    let t = builder.ins().iconst(types::I8, i64::from(TAG_INT));
    builder.def_var(*state.val_vars.get(dst as usize)?, neg);
    builder.def_var(*state.tag_vars.get(dst as usize)?, t);
    Some(false)
}

fn emit_not(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState,
    dst: u16,
    src: u16,
) -> Option<bool> {
    let tag = builder.use_var(*state.tag_vars.get(src as usize)?);
    let val = builder.use_var(*state.val_vars.get(src as usize)?);
    let is_undef = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, tag, i64::from(TAG_UNDEF));
    let is_zero = builder.ins().icmp_imm_s(IntCC::Equal, val, 0);
    let falsy = builder.ins().bor(is_undef, is_zero);
    let res = builder.ins().uextend(types::I64, falsy);
    let t = builder.ins().iconst(types::I8, i64::from(TAG_BOOL));
    builder.def_var(*state.val_vars.get(dst as usize)?, res);
    builder.def_var(*state.tag_vars.get(dst as usize)?, t);
    Some(false)
}

fn emit_loop_back(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState,
    blocks: &[Option<Block>],
    target: u32,
) -> Option<bool> {
    let blk = blocks.get(target as usize).copied().flatten()?;
    let fuel = builder
        .ins()
        .load(types::I64, MemFlagsData::trusted(), state.fuel_ptr, 0);
    let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, fuel, 0);
    let cont = builder.create_block();
    builder
        .ins()
        .brif(is_empty, state.fuel_exhausted_block, &[], cont, &[]);
    builder.switch_to_block(cont);
    let one = builder.ins().iconst(types::I64, 1);
    let next_fuel = builder.ins().isub(fuel, one);
    builder
        .ins()
        .store(MemFlagsData::trusted(), next_fuel, state.fuel_ptr, 0);
    builder.ins().jump(blk, &[]);
    Some(true)
}

fn emit_branch(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState,
    blocks: &[Option<Block>],
    next_block: Option<Block>,
    cond: u16,
    target: u32,
    on_true: bool,
) -> Option<bool> {
    let target_blk = blocks.get(target as usize).copied().flatten()?;
    let fall_blk = next_block?;
    let tag = builder.use_var(*state.tag_vars.get(cond as usize)?);
    let val = builder.use_var(*state.val_vars.get(cond as usize)?);
    let cmp = if on_true {
        let not_undef = builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, tag, i64::from(TAG_UNDEF));
        let non_zero = builder.ins().icmp_imm_s(IntCC::NotEqual, val, 0);
        builder.ins().band(not_undef, non_zero)
    } else {
        let is_undef = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, tag, i64::from(TAG_UNDEF));
        let is_zero = builder.ins().icmp_imm_s(IntCC::Equal, val, 0);
        builder.ins().bor(is_undef, is_zero)
    };
    builder.ins().brif(cmp, target_blk, &[], fall_blk, &[]);
    Some(true)
}

fn emit_return(builder: &mut FunctionBuilder<'_>, state: &IrState, src: u16) -> Option<bool> {
    let val = builder.use_var(*state.val_vars.get(src as usize)?);
    let tag = builder.use_var(*state.tag_vars.get(src as usize)?);
    builder
        .ins()
        .store(MemFlagsData::trusted(), val, state.out_ptr, 0);
    let status = builder.ins().uextend(types::I32, tag);
    builder.ins().return_(&[status]);
    Some(true)
}

#[derive(Clone, Copy)]
enum ArithOp {
    Add,
    Sub,
    Mul,
}

fn emit_checked_arith(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState,
    dst: u16,
    a_reg: u16,
    b_reg: u16,
    op: ArithOp,
) -> Option<bool> {
    check_not_undef(builder, state, a_reg)?;
    check_not_undef(builder, state, b_reg)?;
    let a = builder.use_var(*state.val_vars.get(a_reg as usize)?);
    let b = builder.use_var(*state.val_vars.get(b_reg as usize)?);
    let (res, overflow) = match op {
        ArithOp::Add => builder.ins().sadd_overflow(a, b),
        ArithOp::Sub => builder.ins().ssub_overflow(a, b),
        ArithOp::Mul => builder.ins().smul_overflow(a, b),
    };
    let ok = builder.create_block();
    builder
        .ins()
        .brif(overflow, state.bailout_block, &[], ok, &[]);
    builder.switch_to_block(ok);
    check_safe_int(builder, state, res);
    let t = builder.ins().iconst(types::I8, i64::from(TAG_INT));
    builder.def_var(*state.val_vars.get(dst as usize)?, res);
    builder.def_var(*state.tag_vars.get(dst as usize)?, t);
    Some(false)
}

fn emit_strict_eq(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState,
    dst: u16,
    a_reg: u16,
    b_reg: u16,
    negate: bool,
) -> Option<bool> {
    check_not_undef(builder, state, a_reg)?;
    check_not_undef(builder, state, b_reg)?;
    let tag_a = builder.use_var(*state.tag_vars.get(a_reg as usize)?);
    let tag_b = builder.use_var(*state.tag_vars.get(b_reg as usize)?);
    let val_a = builder.use_var(*state.val_vars.get(a_reg as usize)?);
    let val_b = builder.use_var(*state.val_vars.get(b_reg as usize)?);
    let tags_eq = builder.ins().icmp(IntCC::Equal, tag_a, tag_b);
    let vals_eq = builder.ins().icmp(IntCC::Equal, val_a, val_b);
    let eq = builder.ins().band(tags_eq, vals_eq);
    let cmp = if negate {
        builder.ins().bxor_imm_u(eq, 1)
    } else {
        eq
    };
    let res = builder.ins().uextend(types::I64, cmp);
    let t = builder.ins().iconst(types::I8, i64::from(TAG_BOOL));
    builder.def_var(*state.val_vars.get(dst as usize)?, res);
    builder.def_var(*state.tag_vars.get(dst as usize)?, t);
    Some(false)
}

fn check_int_or_bool(builder: &mut FunctionBuilder<'_>, state: &IrState, reg: u16) -> Option<()> {
    let tag = builder.use_var(*state.tag_vars.get(reg as usize)?);
    let is_int = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, tag, i64::from(TAG_INT));
    let is_bool = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, tag, i64::from(TAG_BOOL));
    let valid = builder.ins().bor(is_int, is_bool);
    let ok = builder.create_block();
    builder.ins().brif(valid, ok, &[], state.bailout_block, &[]);
    builder.switch_to_block(ok);
    Some(())
}

fn emit_abstract_eq(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState,
    dst: u16,
    a_reg: u16,
    b_reg: u16,
    negate: bool,
) -> Option<bool> {
    check_int_or_bool(builder, state, a_reg)?;
    check_int_or_bool(builder, state, b_reg)?;
    let a = builder.use_var(*state.val_vars.get(a_reg as usize)?);
    let b = builder.use_var(*state.val_vars.get(b_reg as usize)?);
    let cc = if negate {
        IntCC::NotEqual
    } else {
        IntCC::Equal
    };
    let cmp = builder.ins().icmp(cc, a, b);
    let res = builder.ins().uextend(types::I64, cmp);
    let t = builder.ins().iconst(types::I8, i64::from(TAG_BOOL));
    builder.def_var(*state.val_vars.get(dst as usize)?, res);
    builder.def_var(*state.tag_vars.get(dst as usize)?, t);
    Some(false)
}

fn emit_cmp(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState,
    dst: u16,
    a_reg: u16,
    b_reg: u16,
    cc: IntCC,
) -> Option<bool> {
    check_not_undef(builder, state, a_reg)?;
    check_not_undef(builder, state, b_reg)?;
    let a = builder.use_var(*state.val_vars.get(a_reg as usize)?);
    let b = builder.use_var(*state.val_vars.get(b_reg as usize)?);
    let cmp = builder.ins().icmp(cc, a, b);
    let res = builder.ins().uextend(types::I64, cmp);
    let t = builder.ins().iconst(types::I8, i64::from(TAG_BOOL));
    builder.def_var(*state.val_vars.get(dst as usize)?, res);
    builder.def_var(*state.tag_vars.get(dst as usize)?, t);
    Some(false)
}
