//! Cranelift IR-to-native-machine-code compiler for hot ECMAScript bytecode functions.
//!
//! Every virtual register holds a raw 64-bit NaN-boxed [`JsValue`](crate::value::JsValue)
//! bit pattern (`types::I64`), allowing exact zero-conversion interop with the VM frame
//! and seamless deoptimization back to the interpreter at any bytecode PC.

use std::collections::HashSet;
use std::mem::offset_of;
use std::sync::Arc;

use cranelift_codegen::Context;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    AbiParam, Block, InstBuilder, MemFlagsData, SigRef, Signature, StackSlot, StackSlotData,
    StackSlotKind, Value, types,
};
use cranelift_codegen::isa::{self, CallConv, TargetIsa};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use target_lexicon::Triple;

use crate::bytecode::{Constant, FunctionProto, OpCode};
use crate::jit::exec_mem::ExecMem;
use crate::jit::runtime::{JitContext, JitHelpers};
use crate::value::JsValue;

/// Return status: `ctx.out_bits` holds a raw NaN-boxed `JsValue` payload.
pub const JIT_STATUS_OK_INT: i32 = 0;

/// Return status: legacy boolean result tag.
pub const JIT_STATUS_OK_BOOL: i32 = 1;

/// Return status: legacy `undefined` result tag.
pub const JIT_STATUS_OK_UNDEF: i32 = 2;

/// Return status: cooperative fuel budget hit zero during a loop back-edge.
pub const JIT_STATUS_FUEL_EXHAUSTED: i32 = 3;

/// Return status: runtime assumption violated; caller resumes interpreter at `ctx.resume_pc`.
pub const JIT_STATUS_BAILOUT: i32 = 4;

/// Return status: a runtime helper trampoline recorded an error in `ctx.pending_error`.
pub const JIT_STATUS_ERROR: i32 = 5;

// NaN-boxing constants matching `crate::value`.
const CANONICAL_NAN: i64 = 0x7ff8_0000_0000_0000_u64 as i64;
const TAG_MASK: i64 = 0xfff8_0000_0000_0000_u64 as i64;
const TAG_PREFIX_MASK: i64 = 0xffff_0000_0000_0000_u64 as i64;
const TAG_INT: i64 = 0xfff9_0000_0000_0000_u64 as i64;
const TAG_BOOL: i64 = 0xfffa_0000_0000_0000_u64 as i64;
const TAG_NULL: i64 = 0xfffb_0000_0000_0000_u64 as i64;
const TAG_UNDEFINED: i64 = 0xfffc_0000_0000_0000_u64 as i64;

/// Outcome of executing a [`CompiledNativeFn`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JitOutcome {
    /// Function returned a raw NaN-boxed `JsValue` bit pattern.
    Value(u64),
    /// Cooperative fuel budget reached zero at `resume_pc`.
    FuelExhausted {
        /// Bytecode PC of the loop back-edge that exhausted fuel.
        resume_pc: u32,
    },
    /// Runtime bailout requiring seamless resume in the bytecode interpreter.
    Bailout {
        /// Bytecode PC where the interpreter must resume.
        resume_pc: u32,
    },
    /// Runtime trampoline threw an error stored in `JitContext::pending_error`.
    Error {
        /// Bytecode PC after or at the trapping instruction.
        resume_pc: u32,
    },
}

/// Native machine code compiled from an eligible [`FunctionProto`].
#[derive(Debug)]
pub struct CompiledNativeFn {
    mem: ExecMem,
    code_size: usize,
    boxed_regs: Vec<u16>,
}

impl CompiledNativeFn {
    /// Executes the compiled native function against `ctx`.
    pub fn execute(&self, ctx: &mut JitContext) -> JitOutcome {
        let status = self.mem.call(ctx);
        match status {
            JIT_STATUS_OK_INT => JitOutcome::Value(ctx.out_bits),
            JIT_STATUS_OK_BOOL => {
                JitOutcome::Value(JsValue::from_bool(ctx.out_bits != 0).to_bits())
            }
            JIT_STATUS_OK_UNDEF => JitOutcome::Value(JsValue::undefined().to_bits()),
            JIT_STATUS_FUEL_EXHAUSTED => JitOutcome::FuelExhausted {
                resume_pc: ctx.resume_pc,
            },
            JIT_STATUS_ERROR => JitOutcome::Error {
                resume_pc: ctx.resume_pc,
            },
            _ => JitOutcome::Bailout {
                resume_pc: ctx.resume_pc,
            },
        }
    }

    /// Returns the sorted list of registers accessed through boxed-local trampolines.
    #[inline]
    pub fn boxed_regs(&self) -> &[u16] {
        &self.boxed_regs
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
    pub fn compile(&self, proto: &FunctionProto) -> Option<CompiledNativeFn> {
        if !is_eligible(proto) {
            return None;
        }
        let boxed_regs = collect_boxed_regs(proto, &[]);
        let code_bytes = self.emit_machine_code(proto, None, &boxed_regs)?;
        let code_size = code_bytes.len();
        let mem = ExecMem::from_code(&code_bytes, proto.param_count as usize).ok()?;
        Some(CompiledNativeFn {
            mem,
            code_size,
            boxed_regs,
        })
    }

    /// Compiles an on-stack-replacement (OSR) native entry point starting at loop header `entry_pc`.
    ///
    /// `initial_boxed` lists registers already backed by heap upvalue cells in the active frame.
    pub fn compile_osr(
        &self,
        proto: &FunctionProto,
        entry_pc: u32,
        initial_boxed: &[u16],
    ) -> Option<CompiledNativeFn> {
        if !is_eligible(proto) || (entry_pc as usize) >= proto.code.len() {
            return None;
        }
        let boxed_regs = collect_boxed_regs(proto, initial_boxed);
        let code_bytes = self.emit_machine_code(proto, Some(entry_pc as usize), &boxed_regs)?;
        let code_size = code_bytes.len();
        let mem = ExecMem::from_code(&code_bytes, proto.reg_count as usize).ok()?;
        Some(CompiledNativeFn {
            mem,
            code_size,
            boxed_regs,
        })
    }

    fn emit_machine_code(
        &self,
        proto: &FunctionProto,
        osr_entry: Option<usize>,
        boxed_regs: &[u16],
    ) -> Option<Vec<u8>> {
        let mut ctx = Context::new();
        let ptr_ty = self.isa.pointer_type();
        let call_conv = self.isa.frontend_config().default_call_conv;
        let mut signature = Signature::new(call_conv);
        signature.params.push(AbiParam::new(ptr_ty)); // ctx: *mut JitContext
        signature.returns.push(AbiParam::new(types::I32));
        ctx.func.signature = signature;

        let mut fb_ctx = FunctionBuilderContext::new();
        {
            let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
            build_ir(
                &mut builder,
                proto,
                osr_entry,
                boxed_regs,
                ptr_ty,
                call_conv,
            )?;
            builder.seal_all_blocks();
            builder.finalize(self.isa.frontend_config());
        }

        let mut trap_sink = cranelift_codegen::control::ControlPlane::default();
        let compiled = ctx.compile(self.isa.as_ref(), &mut trap_sink).ok()?;
        Some(compiled.code_buffer().to_vec())
    }
}

/// Returns `true` when `proto` can be compiled by the Cranelift backend.
pub fn is_eligible(proto: &FunctionProto) -> bool {
    if proto.is_async || proto.is_generator || proto.has_rest || proto.code.is_empty() {
        return false;
    }
    let reg_count = proto.reg_count as usize;
    if reg_count == 0 || usize::from(proto.param_count) > reg_count {
        return false;
    }
    let code_len = proto.code.len();
    for op in &proto.code {
        if !is_op_supported(*op, proto, reg_count, code_len) {
            return false;
        }
    }
    true
}

fn is_op_supported(op: OpCode, proto: &FunctionProto, reg_count: usize, code_len: usize) -> bool {
    let valid_reg = |r: u16| (r as usize) < reg_count;
    let valid_target = |t: u32| (t as usize) < code_len;

    match op {
        OpCode::Nop => true,
        OpCode::LoadConst { dst, idx } => {
            valid_reg(dst) && matches!(proto.constants.get(idx as usize), Some(Constant::Number(_)))
        }
        OpCode::LoadSmi { dst, .. }
        | OpCode::LoadBool { dst, .. }
        | OpCode::LoadUndef { dst }
        | OpCode::LoadNull { dst }
        | OpCode::IncLocal { dst }
        | OpCode::GetGlobal { dst, .. }
        | OpCode::GetUpvalue { dst, .. }
        | OpCode::Return { src: dst } => valid_reg(dst),
        OpCode::SetGlobal { src, .. }
        | OpCode::SetUpvalue { src, .. }
        | OpCode::BoxLocal { reg: src } => valid_reg(src),
        OpCode::Move { dst, src } | OpCode::Neg { dst, src } | OpCode::Not { dst, src } => {
            valid_reg(dst) && valid_reg(src)
        }
        OpCode::GetPropIc { dst, obj, .. } => valid_reg(dst) && valid_reg(obj),
        OpCode::SetPropIc { obj, val, .. } => valid_reg(obj) && valid_reg(val),
        OpCode::GetIndex { dst, obj, key } => valid_reg(dst) && valid_reg(obj) && valid_reg(key),
        OpCode::SetIndex { obj, key, val } => valid_reg(obj) && valid_reg(key) && valid_reg(val),
        OpCode::Call {
            dst,
            callee,
            base,
            argc,
        } => {
            valid_reg(dst)
                && valid_reg(callee)
                && (usize::from(base) + usize::from(argc) <= reg_count)
        }
        OpCode::CallMethod {
            dst,
            this_reg,
            callee,
            base,
            argc,
        } => {
            valid_reg(dst)
                && valid_reg(this_reg)
                && valid_reg(callee)
                && (usize::from(base) + usize::from(argc) <= reg_count)
        }
        OpCode::Add { dst, a, b }
        | OpCode::AddInt { dst, a, b }
        | OpCode::Sub { dst, a, b }
        | OpCode::Mul { dst, a, b }
        | OpCode::Div { dst, a, b }
        | OpCode::Mod { dst, a, b }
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

fn collect_boxed_regs(proto: &FunctionProto, initial_boxed: &[u16]) -> Vec<u16> {
    let mut set: HashSet<u16> = initial_boxed.iter().copied().collect();
    for op in &proto.code {
        if let OpCode::BoxLocal { reg } = *op {
            set.insert(reg);
        }
    }
    let mut list: Vec<u16> = set.into_iter().collect();
    list.sort_unstable();
    list
}

fn max_call_argc(code: &[OpCode]) -> usize {
    let mut max_argc = 0usize;
    for op in code {
        match *op {
            OpCode::Call { argc, .. } | OpCode::CallMethod { argc, .. } => {
                max_argc = max_argc.max(usize::from(argc));
            }
            _ => {}
        }
    }
    max_argc
}

struct HelperSigs {
    float_mod: SigRef,
    get_global: SigRef,
    set_global: SigRef,
    get_prop: SigRef,
    set_prop: SigRef,
    get_index: SigRef,
    set_index: SigRef,
    call: SigRef,
    get_boxed: SigRef,
    set_boxed: SigRef,
    get_upvalue: SigRef,
    set_upvalue: SigRef,
    box_local: SigRef,
}

impl HelperSigs {
    fn import_all(
        builder: &mut FunctionBuilder<'_>,
        ptr_ty: types::Type,
        call_conv: CallConv,
    ) -> Self {
        let mk = |params: &[types::Type], ret: types::Type| {
            let mut s = Signature::new(call_conv);
            for &ty in params {
                s.params.push(AbiParam::new(ty));
            }
            s.returns.push(AbiParam::new(ret));
            s
        };
        Self {
            float_mod: builder.import_signature(mk(&[types::F64, types::F64], types::F64)),
            get_global: builder.import_signature(mk(&[ptr_ty, types::I32], types::I64)),
            set_global: builder.import_signature(mk(&[ptr_ty, types::I32, types::I64], types::I32)),
            get_prop: builder.import_signature(mk(
                &[ptr_ty, types::I64, types::I32, types::I32],
                types::I64,
            )),
            set_prop: builder.import_signature(mk(
                &[ptr_ty, types::I64, types::I32, types::I64, types::I32],
                types::I32,
            )),
            get_index: builder.import_signature(mk(&[ptr_ty, types::I64, types::I64], types::I64)),
            set_index: builder.import_signature(mk(
                &[ptr_ty, types::I64, types::I64, types::I64],
                types::I32,
            )),
            call: builder.import_signature(mk(
                &[ptr_ty, types::I64, types::I64, ptr_ty, types::I32],
                types::I64,
            )),
            get_boxed: builder.import_signature(mk(&[ptr_ty, types::I32], types::I64)),
            set_boxed: builder.import_signature(mk(&[ptr_ty, types::I32, types::I64], types::I32)),
            get_upvalue: builder.import_signature(mk(&[ptr_ty, types::I32], types::I64)),
            set_upvalue: builder
                .import_signature(mk(&[ptr_ty, types::I32, types::I64], types::I32)),
            box_local: builder.import_signature(mk(&[ptr_ty, types::I32], types::I32)),
        }
    }
}

struct IrState<'a> {
    proto: &'a FunctionProto,
    ptr_ty: types::Type,
    ctx_ptr: Value,
    helpers_ptr: Value,
    val_vars: Vec<Variable>,
    boxed_mask: Vec<bool>,
    sigs: HelperSigs,
    args_slot: Option<StackSlot>,
    resume_pc_var: Variable,
    tmp_f64_a: Variable,
    tmp_f64_b: Variable,
    tmp_bool: Variable,
    tmp_i64: Variable,
    fuel_exhausted_block: Block,
    bailout_block: Block,
    error_block: Block,
}

impl<'a> IrState<'a> {
    fn load_helper_fn(&self, builder: &mut FunctionBuilder<'_>, offset: usize) -> Value {
        builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.helpers_ptr,
            offset as i32,
        )
    }

    fn set_resume_pc(&self, builder: &mut FunctionBuilder<'_>, pc: u32) {
        let v = builder.ins().iconst(types::I32, i64::from(pc));
        builder.def_var(self.resume_pc_var, v);
    }

    fn jump_deopt(&self, builder: &mut FunctionBuilder<'_>, pc: u32) {
        self.set_resume_pc(builder, pc);
        builder.ins().jump(self.bailout_block, &[]);
    }

    fn check_helper_error(&self, builder: &mut FunctionBuilder<'_>, pc: u32) {
        let has_err = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, has_error) as i32,
        );
        let is_err = builder.ins().icmp_imm_s(IntCC::NotEqual, has_err, 0);
        let err_prep = builder.create_block();
        let ok = builder.create_block();
        builder.ins().brif(is_err, err_prep, &[], ok, &[]);
        builder.switch_to_block(err_prep);
        self.set_resume_pc(builder, pc);
        builder.ins().jump(self.error_block, &[]);
        builder.switch_to_block(ok);
    }

    fn read_reg(&self, builder: &mut FunctionBuilder<'_>, reg: u16, pc: u32) -> Option<Value> {
        let idx = reg as usize;
        if *self.boxed_mask.get(idx)? {
            let fn_ptr = self.load_helper_fn(builder, offset_of!(JitHelpers, get_boxed));
            let reg_v = builder.ins().iconst(types::I32, i64::from(reg));
            let inst =
                builder
                    .ins()
                    .call_indirect(self.sigs.get_boxed, fn_ptr, &[self.ctx_ptr, reg_v]);
            let val = *builder.inst_results(inst).first()?;
            self.check_helper_error(builder, pc);
            Some(val)
        } else {
            Some(builder.use_var(*self.val_vars.get(idx)?))
        }
    }

    fn write_reg(
        &self,
        builder: &mut FunctionBuilder<'_>,
        reg: u16,
        val: Value,
        pc: u32,
    ) -> Option<()> {
        let idx = reg as usize;
        if *self.boxed_mask.get(idx)? {
            let fn_ptr = self.load_helper_fn(builder, offset_of!(JitHelpers, set_boxed));
            let reg_v = builder.ins().iconst(types::I32, i64::from(reg));
            let _ = builder.ins().call_indirect(
                self.sigs.set_boxed,
                fn_ptr,
                &[self.ctx_ptr, reg_v, val],
            );
            self.check_helper_error(builder, pc);
        } else {
            builder.def_var(*self.val_vars.get(idx)?, val);
        }
        Some(())
    }

    fn emit_flush_regs(&self, builder: &mut FunctionBuilder<'_>) {
        let regs_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, regs_ptr) as i32,
        );
        for (r, &var) in self.val_vars.iter().enumerate() {
            if !self.boxed_mask.get(r).copied().unwrap_or(false) {
                let val = builder.use_var(var);
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), val, regs_ptr, (r * 8) as i32);
            }
        }
    }

    fn flush_regs_and_pc(&self, builder: &mut FunctionBuilder<'_>) {
        self.emit_flush_regs(builder);
        let pc = builder.use_var(self.resume_pc_var);
        builder.ins().store(
            MemFlagsData::trusted(),
            pc,
            self.ctx_ptr,
            offset_of!(JitContext, resume_pc) as i32,
        );
    }

    fn is_int(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let mask = builder.ins().iconst(types::I64, TAG_PREFIX_MASK);
        let prefix = builder.ins().band(val, mask);
        builder.ins().icmp_imm_s(IntCC::Equal, prefix, TAG_INT)
    }

    fn is_bool(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let mask = builder.ins().iconst(types::I64, TAG_PREFIX_MASK);
        let prefix = builder.ins().band(val, mask);
        builder.ins().icmp_imm_s(IntCC::Equal, prefix, TAG_BOOL)
    }

    fn is_f64(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let mask = builder.ins().iconst(types::I64, TAG_MASK);
        let masked = builder.ins().band(val, mask);
        builder.ins().icmp_imm_s(IntCC::NotEqual, masked, TAG_MASK)
    }

    fn is_number(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let int_flag = self.is_int(builder, val);
        let f64_flag = self.is_f64(builder, val);
        builder.ins().bor(int_flag, f64_flag)
    }

    fn is_nullish(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let is_null = builder.ins().icmp_imm_s(IntCC::Equal, val, TAG_NULL);
        let is_undef = builder.ins().icmp_imm_s(IntCC::Equal, val, TAG_UNDEFINED);
        builder.ins().bor(is_null, is_undef)
    }

    fn unbox_number_to_var(
        &self,
        builder: &mut FunctionBuilder<'_>,
        val: Value,
        out_var: Variable,
        deopt_pc: u32,
    ) {
        let int_flag = self.is_int(builder, val);
        let int_blk = builder.create_block();
        let not_int_blk = builder.create_block();
        let f64_blk = builder.create_block();
        let deopt_here = builder.create_block();
        let cont = builder.create_block();
        builder.ins().brif(int_flag, int_blk, &[], not_int_blk, &[]);

        builder.switch_to_block(int_blk);
        let i32_val = builder.ins().ireduce(types::I32, val);
        let as_f64 = builder.ins().fcvt_from_sint(types::F64, i32_val);
        builder.def_var(out_var, as_f64);
        builder.ins().jump(cont, &[]);

        builder.switch_to_block(not_int_blk);
        let f64_flag = self.is_f64(builder, val);
        builder.ins().brif(f64_flag, f64_blk, &[], deopt_here, &[]);

        builder.switch_to_block(f64_blk);
        let raw_f64 = builder.ins().bitcast(types::F64, MemFlagsData::new(), val);
        builder.def_var(out_var, raw_f64);
        builder.ins().jump(cont, &[]);

        builder.switch_to_block(deopt_here);
        self.jump_deopt(builder, deopt_pc);

        builder.switch_to_block(cont);
    }

    fn box_i32(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let ext = builder.ins().uextend(types::I64, val);
        let tag = builder.ins().iconst(types::I64, TAG_INT);
        builder.ins().bor(tag, ext)
    }

    fn box_bool(&self, builder: &mut FunctionBuilder<'_>, flag: Value) -> Value {
        let ext = builder.ins().uextend(types::I64, flag);
        let tag = builder.ins().iconst(types::I64, TAG_BOOL);
        builder.ins().bor(tag, ext)
    }

    fn box_f64(&self, builder: &mut FunctionBuilder<'_>, f: Value) -> Value {
        let is_nan = builder.ins().fcmp(FloatCC::Unordered, f, f);
        let raw_bits = builder.ins().bitcast(types::I64, MemFlagsData::new(), f);
        let canon = builder.ins().iconst(types::I64, CANONICAL_NAN);
        builder.ins().select(is_nan, canon, raw_bits)
    }

    fn eval_truthy_to_var(&self, builder: &mut FunctionBuilder<'_>, val: Value, pc: u32) {
        let done = builder.create_block();
        let int_blk = builder.create_block();
        let c_bool = builder.create_block();
        let bool_blk = builder.create_block();
        let c_nullish = builder.create_block();
        let nullish_blk = builder.create_block();
        let c_f64 = builder.create_block();
        let f64_blk = builder.create_block();
        let deopt_here = builder.create_block();

        let is_i = self.is_int(builder, val);
        builder.ins().brif(is_i, int_blk, &[], c_bool, &[]);

        builder.switch_to_block(int_blk);
        let i32_v = builder.ins().ireduce(types::I32, val);
        let nz = builder.ins().icmp_imm_s(IntCC::NotEqual, i32_v, 0);
        builder.def_var(self.tmp_bool, nz);
        builder.ins().jump(done, &[]);

        builder.switch_to_block(c_bool);
        let is_b = self.is_bool(builder, val);
        builder.ins().brif(is_b, bool_blk, &[], c_nullish, &[]);

        builder.switch_to_block(bool_blk);
        let one_mask = builder.ins().iconst(types::I64, 1);
        let bit = builder.ins().band(val, one_mask);
        let bval = builder.ins().icmp_imm_s(IntCC::NotEqual, bit, 0);
        builder.def_var(self.tmp_bool, bval);
        builder.ins().jump(done, &[]);

        builder.switch_to_block(c_nullish);
        let is_n = self.is_nullish(builder, val);
        builder.ins().brif(is_n, nullish_blk, &[], c_f64, &[]);

        builder.switch_to_block(nullish_blk);
        let f_false = builder.ins().iconst(types::I8, 0);
        builder.def_var(self.tmp_bool, f_false);
        builder.ins().jump(done, &[]);

        builder.switch_to_block(c_f64);
        let is_f = self.is_f64(builder, val);
        builder.ins().brif(is_f, f64_blk, &[], deopt_here, &[]);

        builder.switch_to_block(f64_blk);
        let f = builder.ins().bitcast(types::F64, MemFlagsData::new(), val);
        let zero_bits = builder.ins().iconst(types::I64, 0);
        let zero = builder
            .ins()
            .bitcast(types::F64, MemFlagsData::new(), zero_bits);
        let ordered = builder.ins().fcmp(FloatCC::Ordered, f, f);
        let non_zero = builder.ins().fcmp(FloatCC::NotEqual, f, zero);
        let f_truthy = builder.ins().band(ordered, non_zero);
        builder.def_var(self.tmp_bool, f_truthy);
        builder.ins().jump(done, &[]);

        builder.switch_to_block(deopt_here);
        self.jump_deopt(builder, pc);

        builder.switch_to_block(done);
    }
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
    boxed_regs: &[u16],
    ptr_ty: types::Type,
    call_conv: CallConv,
) -> Option<()> {
    let entry_block = builder.create_block();
    builder.append_block_params_for_function_params(entry_block);

    let fuel_exhausted_block = builder.create_block();
    let bailout_block = builder.create_block();
    let error_block = builder.create_block();

    let starts = collect_block_starts(&proto.code, osr_entry);
    let mut blocks: Vec<Option<Block>> = vec![None; proto.code.len()];
    for &idx in &starts {
        if let Some(slot) = blocks.get_mut(idx) {
            *slot = Some(builder.create_block());
        }
    }

    let reg_count = proto.reg_count as usize;
    let mut boxed_mask = vec![false; reg_count];
    for &r in boxed_regs {
        if let Some(slot) = boxed_mask.get_mut(r as usize) {
            *slot = true;
        }
    }

    let mut val_vars = Vec::with_capacity(reg_count);
    for _ in 0..reg_count {
        val_vars.push(builder.declare_var(types::I64));
    }
    let resume_pc_var = builder.declare_var(types::I32);
    let tmp_f64_a = builder.declare_var(types::F64);
    let tmp_f64_b = builder.declare_var(types::F64);
    let tmp_bool = builder.declare_var(types::I8);
    let tmp_i64 = builder.declare_var(types::I64);

    let argc_max = max_call_argc(&proto.code);
    let args_slot = if argc_max > 0 {
        let size = (argc_max * 8) as u32;
        Some(builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            size,
            3,
        )))
    } else {
        None
    };

    builder.switch_to_block(entry_block);
    let ctx_ptr = *builder.block_params(entry_block).first()?;
    let helpers_ptr = builder.ins().load(
        ptr_ty,
        MemFlagsData::trusted(),
        ctx_ptr,
        offset_of!(JitContext, helpers) as i32,
    );
    let regs_ptr = builder.ins().load(
        ptr_ty,
        MemFlagsData::trusted(),
        ctx_ptr,
        offset_of!(JitContext, regs_ptr) as i32,
    );

    let sigs = HelperSigs::import_all(builder, ptr_ty, call_conv);
    let undef_const = builder.ins().iconst(types::I64, TAG_UNDEFINED);
    let zero_pc = builder
        .ins()
        .iconst(types::I32, osr_entry.unwrap_or(0) as i64);
    builder.def_var(resume_pc_var, zero_pc);

    for (r, &var) in val_vars.iter().enumerate() {
        if osr_entry.is_some() || r < proto.param_count as usize {
            let val = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                regs_ptr,
                (r * 8) as i32,
            );
            builder.def_var(var, val);
        } else {
            builder.def_var(var, undef_const);
        }
    }

    let start_pc = osr_entry.unwrap_or(0);
    let start_block = blocks.get(start_pc).copied().flatten()?;
    builder.ins().jump(start_block, &[]);

    let state = IrState {
        proto,
        ptr_ty,
        ctx_ptr,
        helpers_ptr,
        val_vars,
        boxed_mask,
        sigs,
        args_slot,
        resume_pc_var,
        tmp_f64_a,
        tmp_f64_b,
        tmp_bool,
        tmp_i64,
        fuel_exhausted_block,
        bailout_block,
        error_block,
    };

    builder.switch_to_block(fuel_exhausted_block);
    state.flush_regs_and_pc(builder);
    let fuel_code = builder
        .ins()
        .iconst(types::I32, i64::from(JIT_STATUS_FUEL_EXHAUSTED));
    builder.ins().return_(&[fuel_code]);

    builder.switch_to_block(bailout_block);
    state.flush_regs_and_pc(builder);
    let bail_code = builder
        .ins()
        .iconst(types::I32, i64::from(JIT_STATUS_BAILOUT));
    builder.ins().return_(&[bail_code]);

    builder.switch_to_block(error_block);
    state.flush_regs_and_pc(builder);
    let err_code = builder
        .ins()
        .iconst(types::I32, i64::from(JIT_STATUS_ERROR));
    builder.ins().return_(&[err_code]);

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
        block_terminated = emit_op(builder, &state, idx as u32, op, &blocks, next_block)?;
    }

    if !block_terminated {
        state.jump_deopt(builder, proto.code.len() as u32);
    }
    Some(())
}

fn emit_op(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    op: OpCode,
    blocks: &[Option<Block>],
    next_block: Option<Block>,
) -> Option<bool> {
    match op {
        OpCode::Nop => Some(false),
        OpCode::LoadConst { dst, idx } => emit_load_const(builder, state, pc, dst, idx),
        OpCode::LoadSmi { dst, val } => {
            let bits = builder
                .ins()
                .iconst(types::I64, JsValue::from_int(val).to_bits() as i64);
            state.write_reg(builder, dst, bits, pc)?;
            Some(false)
        }
        OpCode::LoadBool { dst, val } => {
            let bits = builder
                .ins()
                .iconst(types::I64, JsValue::from_bool(val).to_bits() as i64);
            state.write_reg(builder, dst, bits, pc)?;
            Some(false)
        }
        OpCode::LoadUndef { dst } => {
            let bits = builder.ins().iconst(types::I64, TAG_UNDEFINED);
            state.write_reg(builder, dst, bits, pc)?;
            Some(false)
        }
        OpCode::LoadNull { dst } => {
            let bits = builder.ins().iconst(types::I64, TAG_NULL);
            state.write_reg(builder, dst, bits, pc)?;
            Some(false)
        }
        OpCode::Move { dst, src } => {
            let v = state.read_reg(builder, src, pc)?;
            state.write_reg(builder, dst, v, pc)?;
            Some(false)
        }
        OpCode::GetGlobal { dst, name_idx } => emit_get_global(builder, state, pc, dst, name_idx),
        OpCode::SetGlobal { name_idx, src } => emit_set_global(builder, state, pc, name_idx, src),
        OpCode::GetUpvalue { dst, idx } => emit_get_upvalue(builder, state, pc, dst, idx),
        OpCode::SetUpvalue { idx, src } => emit_set_upvalue(builder, state, pc, idx, src),
        OpCode::BoxLocal { reg } => emit_box_local(builder, state, pc, reg),
        OpCode::GetPropIc {
            dst,
            obj,
            name_idx,
            ic_idx,
        } => emit_get_prop(builder, state, pc, dst, obj, name_idx, ic_idx),
        OpCode::SetPropIc {
            obj,
            name_idx,
            val,
            ic_idx,
        } => emit_set_prop(builder, state, pc, obj, name_idx, val, ic_idx),
        OpCode::GetIndex { dst, obj, key } => emit_get_index(builder, state, pc, dst, obj, key),
        OpCode::SetIndex { obj, key, val } => emit_set_index(builder, state, pc, obj, key, val),
        OpCode::Call {
            dst,
            callee,
            base,
            argc,
        } => emit_call(builder, state, pc, dst, None, callee, base, argc),
        OpCode::CallMethod {
            dst,
            this_reg,
            callee,
            base,
            argc,
        } => emit_call(builder, state, pc, dst, Some(this_reg), callee, base, argc),
        OpCode::IncLocal { dst } => emit_inc_local(builder, state, pc, dst),
        OpCode::Add { dst, a, b } | OpCode::AddInt { dst, a, b } => {
            emit_arith(builder, state, pc, dst, a, b, ArithKind::Add)
        }
        OpCode::Sub { dst, a, b } => emit_arith(builder, state, pc, dst, a, b, ArithKind::Sub),
        OpCode::Mul { dst, a, b } => emit_arith(builder, state, pc, dst, a, b, ArithKind::Mul),
        OpCode::Div { dst, a, b } => emit_arith(builder, state, pc, dst, a, b, ArithKind::Div),
        OpCode::Mod { dst, a, b } => emit_arith(builder, state, pc, dst, a, b, ArithKind::Mod),
        OpCode::Neg { dst, src } => emit_neg(builder, state, pc, dst, src),
        OpCode::Not { dst, src } => emit_not(builder, state, pc, dst, src),
        OpCode::Lt { dst, a, b } | OpCode::LessInt { dst, a, b } => emit_num_cmp(
            builder,
            state,
            pc,
            dst,
            a,
            b,
            IntCC::SignedLessThan,
            FloatCC::LessThan,
        ),
        OpCode::LtEq { dst, a, b } => emit_num_cmp(
            builder,
            state,
            pc,
            dst,
            a,
            b,
            IntCC::SignedLessThanOrEqual,
            FloatCC::LessThanOrEqual,
        ),
        OpCode::Gt { dst, a, b } => emit_num_cmp(
            builder,
            state,
            pc,
            dst,
            a,
            b,
            IntCC::SignedGreaterThan,
            FloatCC::GreaterThan,
        ),
        OpCode::GtEq { dst, a, b } => emit_num_cmp(
            builder,
            state,
            pc,
            dst,
            a,
            b,
            IntCC::SignedGreaterThanOrEqual,
            FloatCC::GreaterThanOrEqual,
        ),
        OpCode::StrictEq { dst, a, b } => emit_eq(builder, state, pc, dst, a, b, false, true),
        OpCode::StrictNe { dst, a, b } => emit_eq(builder, state, pc, dst, a, b, true, true),
        OpCode::EqEq { dst, a, b } => emit_eq(builder, state, pc, dst, a, b, false, false),
        OpCode::BangEq { dst, a, b } => emit_eq(builder, state, pc, dst, a, b, true, false),
        OpCode::Jump { target } => {
            let blk = blocks.get(target as usize).copied().flatten()?;
            builder.ins().jump(blk, &[]);
            Some(true)
        }
        OpCode::LoopBack { target } => emit_loop_back(builder, state, pc, blocks, target),
        OpCode::JumpIfFalse { cond, target } => {
            emit_branch(builder, state, pc, blocks, next_block, cond, target, false)
        }
        OpCode::JumpIfTrue { cond, target } => {
            emit_branch(builder, state, pc, blocks, next_block, cond, target, true)
        }
        OpCode::Return { src } => {
            let val = state.read_reg(builder, src, pc)?;
            builder.ins().store(
                MemFlagsData::trusted(),
                val,
                state.ctx_ptr,
                offset_of!(JitContext, out_bits) as i32,
            );
            let status = builder
                .ins()
                .iconst(types::I32, i64::from(JIT_STATUS_OK_INT));
            builder.ins().return_(&[status]);
            Some(true)
        }
        _ => None,
    }
}

fn emit_load_const(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    idx: u16,
) -> Option<bool> {
    let Constant::Number(n) = state.proto.constants.get(idx as usize)? else {
        return None;
    };
    let bits = builder
        .ins()
        .iconst(types::I64, JsValue::from_f64(*n).to_bits() as i64);
    state.write_reg(builder, dst, bits, pc)?;
    Some(false)
}

fn emit_get_global(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    name_idx: u16,
) -> Option<bool> {
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, get_global));
    let idx_v = builder.ins().iconst(types::I32, i64::from(name_idx));
    let inst = builder
        .ins()
        .call_indirect(state.sigs.get_global, fn_ptr, &[state.ctx_ptr, idx_v]);
    let val = *builder.inst_results(inst).first()?;
    state.check_helper_error(builder, pc + 1);
    state.write_reg(builder, dst, val, pc + 1)?;
    Some(false)
}

fn emit_set_global(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    name_idx: u16,
    src: u16,
) -> Option<bool> {
    let val = state.read_reg(builder, src, pc)?;
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, set_global));
    let idx_v = builder.ins().iconst(types::I32, i64::from(name_idx));
    let _ =
        builder
            .ins()
            .call_indirect(state.sigs.set_global, fn_ptr, &[state.ctx_ptr, idx_v, val]);
    state.check_helper_error(builder, pc + 1);
    Some(false)
}

fn emit_get_upvalue(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    idx: u16,
) -> Option<bool> {
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, get_upvalue));
    let idx_v = builder.ins().iconst(types::I32, i64::from(idx));
    let inst = builder
        .ins()
        .call_indirect(state.sigs.get_upvalue, fn_ptr, &[state.ctx_ptr, idx_v]);
    let val = *builder.inst_results(inst).first()?;
    state.check_helper_error(builder, pc + 1);
    state.write_reg(builder, dst, val, pc + 1)?;
    Some(false)
}

fn emit_set_upvalue(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    idx: u16,
    src: u16,
) -> Option<bool> {
    let val = state.read_reg(builder, src, pc)?;
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, set_upvalue));
    let idx_v = builder.ins().iconst(types::I32, i64::from(idx));
    let _ =
        builder
            .ins()
            .call_indirect(state.sigs.set_upvalue, fn_ptr, &[state.ctx_ptr, idx_v, val]);
    state.check_helper_error(builder, pc + 1);
    Some(false)
}

fn emit_box_local(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    reg: u16,
) -> Option<bool> {
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, box_local));
    let reg_v = builder.ins().iconst(types::I32, i64::from(reg));
    let _ = builder
        .ins()
        .call_indirect(state.sigs.box_local, fn_ptr, &[state.ctx_ptr, reg_v]);
    state.check_helper_error(builder, pc + 1);
    Some(false)
}

fn emit_get_prop(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    obj: u16,
    name_idx: u16,
    ic_idx: u16,
) -> Option<bool> {
    let obj_v = state.read_reg(builder, obj, pc)?;
    state.emit_flush_regs(builder);
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, get_prop));
    let name_v = builder.ins().iconst(types::I32, i64::from(name_idx));
    let ic_v = builder.ins().iconst(types::I32, i64::from(ic_idx));
    let inst = builder.ins().call_indirect(
        state.sigs.get_prop,
        fn_ptr,
        &[state.ctx_ptr, obj_v, name_v, ic_v],
    );
    let val = *builder.inst_results(inst).first()?;
    state.check_helper_error(builder, pc + 1);
    state.write_reg(builder, dst, val, pc + 1)?;
    Some(false)
}

fn emit_set_prop(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    obj: u16,
    name_idx: u16,
    val: u16,
    ic_idx: u16,
) -> Option<bool> {
    let obj_v = state.read_reg(builder, obj, pc)?;
    let val_v = state.read_reg(builder, val, pc)?;
    state.emit_flush_regs(builder);
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, set_prop));
    let name_v = builder.ins().iconst(types::I32, i64::from(name_idx));
    let ic_v = builder.ins().iconst(types::I32, i64::from(ic_idx));
    let _ = builder.ins().call_indirect(
        state.sigs.set_prop,
        fn_ptr,
        &[state.ctx_ptr, obj_v, name_v, val_v, ic_v],
    );
    state.check_helper_error(builder, pc + 1);
    Some(false)
}

fn emit_get_index(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    obj: u16,
    key: u16,
) -> Option<bool> {
    let obj_v = state.read_reg(builder, obj, pc)?;
    let key_v = state.read_reg(builder, key, pc)?;
    state.emit_flush_regs(builder);
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, get_index));
    let inst =
        builder
            .ins()
            .call_indirect(state.sigs.get_index, fn_ptr, &[state.ctx_ptr, obj_v, key_v]);
    let val = *builder.inst_results(inst).first()?;
    state.check_helper_error(builder, pc + 1);
    state.write_reg(builder, dst, val, pc + 1)?;
    Some(false)
}

fn emit_set_index(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    obj: u16,
    key: u16,
    val: u16,
) -> Option<bool> {
    let obj_v = state.read_reg(builder, obj, pc)?;
    let key_v = state.read_reg(builder, key, pc)?;
    let val_v = state.read_reg(builder, val, pc)?;
    state.emit_flush_regs(builder);
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, set_index));
    let _ = builder.ins().call_indirect(
        state.sigs.set_index,
        fn_ptr,
        &[state.ctx_ptr, obj_v, key_v, val_v],
    );
    state.check_helper_error(builder, pc + 1);
    Some(false)
}

#[allow(clippy::too_many_arguments)]
fn emit_call(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    this_reg: Option<u16>,
    callee: u16,
    base: u16,
    argc: u16,
) -> Option<bool> {
    let callee_v = state.read_reg(builder, callee, pc)?;
    let this_v = match this_reg {
        Some(tr) => state.read_reg(builder, tr, pc)?,
        None => builder.ins().iconst(types::I64, TAG_UNDEFINED),
    };
    let args_ptr = if argc > 0 {
        let slot = state.args_slot?;
        let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
        for i in 0..argc {
            let arg_v = state.read_reg(builder, base + i, pc)?;
            builder
                .ins()
                .store(MemFlagsData::trusted(), arg_v, ptr, (i * 8) as i32);
        }
        ptr
    } else {
        builder.ins().iconst(state.ptr_ty, 0)
    };
    state.emit_flush_regs(builder);
    let argc_v = builder.ins().iconst(types::I32, i64::from(argc));
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, call));
    let inst = builder.ins().call_indirect(
        state.sigs.call,
        fn_ptr,
        &[state.ctx_ptr, callee_v, this_v, args_ptr, argc_v],
    );
    let ret = *builder.inst_results(inst).first()?;
    state.check_helper_error(builder, pc + 1);
    state.write_reg(builder, dst, ret, pc + 1)?;
    Some(false)
}

#[derive(Clone, Copy)]
enum ArithKind {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
}

fn emit_arith(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    a_reg: u16,
    b_reg: u16,
    kind: ArithKind,
) -> Option<bool> {
    let a = state.read_reg(builder, a_reg, pc)?;
    let b = state.read_reg(builder, b_reg, pc)?;

    let float_blk = builder.create_block();
    let done_blk = builder.create_block();

    if matches!(kind, ArithKind::Add | ArithKind::Sub | ArithKind::Mul) {
        let both_int = {
            let ia = state.is_int(builder, a);
            let ib = state.is_int(builder, b);
            builder.ins().band(ia, ib)
        };
        let int_blk = builder.create_block();
        builder.ins().brif(both_int, int_blk, &[], float_blk, &[]);

        builder.switch_to_block(int_blk);
        let ai = builder.ins().ireduce(types::I32, a);
        let bi = builder.ins().ireduce(types::I32, b);
        let (res_i, overflow) = match kind {
            ArithKind::Add => builder.ins().sadd_overflow(ai, bi),
            ArithKind::Sub => builder.ins().ssub_overflow(ai, bi),
            ArithKind::Mul => builder.ins().smul_overflow(ai, bi),
            _ => (ai, builder.ins().iconst(types::I8, 1)),
        };
        let ok_i = builder.create_block();
        if matches!(kind, ArithKind::Mul) {
            let check_neg_zero = builder.create_block();
            builder
                .ins()
                .brif(overflow, float_blk, &[], check_neg_zero, &[]);

            builder.switch_to_block(check_neg_zero);
            let is_zero = builder.ins().icmp_imm_s(IntCC::Equal, res_i, 0);
            let either_or = builder.ins().bor(ai, bi);
            let has_neg = builder
                .ins()
                .icmp_imm_s(IntCC::SignedLessThan, either_or, 0);
            let is_neg_zero = builder.ins().band(is_zero, has_neg);
            builder.ins().brif(is_neg_zero, float_blk, &[], ok_i, &[]);
        } else {
            builder.ins().brif(overflow, float_blk, &[], ok_i, &[]);
        }

        builder.switch_to_block(ok_i);
        let boxed = state.box_i32(builder, res_i);
        builder.def_var(state.tmp_i64, boxed);
        builder.ins().jump(done_blk, &[]);
    } else {
        builder.ins().jump(float_blk, &[]);
    }

    builder.switch_to_block(float_blk);
    state.unbox_number_to_var(builder, a, state.tmp_f64_a, pc);
    state.unbox_number_to_var(builder, b, state.tmp_f64_b, pc);
    let fa = builder.use_var(state.tmp_f64_a);
    let fb = builder.use_var(state.tmp_f64_b);
    let fres = match kind {
        ArithKind::Add => builder.ins().fadd(fa, fb),
        ArithKind::Sub => builder.ins().fsub(fa, fb),
        ArithKind::Mul => builder.ins().fmul(fa, fb),
        ArithKind::Div => builder.ins().fdiv(fa, fb),
        ArithKind::Mod => {
            let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, float_mod));
            let inst = builder
                .ins()
                .call_indirect(state.sigs.float_mod, fn_ptr, &[fa, fb]);
            *builder.inst_results(inst).first()?
        }
    };
    let boxed_f = state.box_f64(builder, fres);
    builder.def_var(state.tmp_i64, boxed_f);
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(done_blk);
    let out = builder.use_var(state.tmp_i64);
    state.write_reg(builder, dst, out, pc + 1)?;
    Some(false)
}

fn emit_inc_local(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
) -> Option<bool> {
    let a = state.read_reg(builder, dst, pc)?;
    let is_i = state.is_int(builder, a);
    let int_blk = builder.create_block();
    let float_blk = builder.create_block();
    let done_blk = builder.create_block();
    builder.ins().brif(is_i, int_blk, &[], float_blk, &[]);

    builder.switch_to_block(int_blk);
    let ai = builder.ins().ireduce(types::I32, a);
    let one_i = builder.ins().iconst(types::I32, 1);
    let (res_i, overflow) = builder.ins().sadd_overflow(ai, one_i);
    let ok_i = builder.create_block();
    builder.ins().brif(overflow, float_blk, &[], ok_i, &[]);

    builder.switch_to_block(ok_i);
    let boxed = state.box_i32(builder, res_i);
    builder.def_var(state.tmp_i64, boxed);
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(float_blk);
    state.unbox_number_to_var(builder, a, state.tmp_f64_a, pc);
    let fa = builder.use_var(state.tmp_f64_a);
    let one_bits = builder.ins().iconst(types::I64, 1.0_f64.to_bits() as i64);
    let one_f = builder
        .ins()
        .bitcast(types::F64, MemFlagsData::new(), one_bits);
    let fres = builder.ins().fadd(fa, one_f);
    let boxed_f = state.box_f64(builder, fres);
    builder.def_var(state.tmp_i64, boxed_f);
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(done_blk);
    let out = builder.use_var(state.tmp_i64);
    state.write_reg(builder, dst, out, pc + 1)?;
    Some(false)
}

fn emit_neg(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    src: u16,
) -> Option<bool> {
    let a = state.read_reg(builder, src, pc)?;
    state.unbox_number_to_var(builder, a, state.tmp_f64_a, pc);
    let fa = builder.use_var(state.tmp_f64_a);
    let neg_f = builder.ins().fneg(fa);
    let boxed = state.box_f64(builder, neg_f);
    state.write_reg(builder, dst, boxed, pc + 1)?;
    Some(false)
}

fn emit_not(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    src: u16,
) -> Option<bool> {
    let a = state.read_reg(builder, src, pc)?;
    state.eval_truthy_to_var(builder, a, pc);
    let truthy = builder.use_var(state.tmp_bool);
    let falsy = builder.ins().bxor_imm_u(truthy, 1);
    let boxed = state.box_bool(builder, falsy);
    state.write_reg(builder, dst, boxed, pc + 1)?;
    Some(false)
}

#[allow(clippy::too_many_arguments)]
fn emit_num_cmp(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    a_reg: u16,
    b_reg: u16,
    icc: IntCC,
    fcc: FloatCC,
) -> Option<bool> {
    let a = state.read_reg(builder, a_reg, pc)?;
    let b = state.read_reg(builder, b_reg, pc)?;
    let both_int = {
        let ia = state.is_int(builder, a);
        let ib = state.is_int(builder, b);
        builder.ins().band(ia, ib)
    };
    let int_blk = builder.create_block();
    let float_blk = builder.create_block();
    let done_blk = builder.create_block();
    builder.ins().brif(both_int, int_blk, &[], float_blk, &[]);

    builder.switch_to_block(int_blk);
    let ai = builder.ins().ireduce(types::I32, a);
    let bi = builder.ins().ireduce(types::I32, b);
    let icmp = builder.ins().icmp(icc, ai, bi);
    builder.def_var(state.tmp_bool, icmp);
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(float_blk);
    state.unbox_number_to_var(builder, a, state.tmp_f64_a, pc);
    state.unbox_number_to_var(builder, b, state.tmp_f64_b, pc);
    let fa = builder.use_var(state.tmp_f64_a);
    let fb = builder.use_var(state.tmp_f64_b);
    let fcmp = builder.ins().fcmp(fcc, fa, fb);
    builder.def_var(state.tmp_bool, fcmp);
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(done_blk);
    let flag = builder.use_var(state.tmp_bool);
    let boxed = state.box_bool(builder, flag);
    state.write_reg(builder, dst, boxed, pc + 1)?;
    Some(false)
}

#[allow(clippy::too_many_arguments)]
fn emit_eq(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    a_reg: u16,
    b_reg: u16,
    negate: bool,
    strict: bool,
) -> Option<bool> {
    let a = state.read_reg(builder, a_reg, pc)?;
    let b = state.read_reg(builder, b_reg, pc)?;

    let both_num = {
        let na = state.is_number(builder, a);
        let nb = state.is_number(builder, b);
        builder.ins().band(na, nb)
    };
    let num_blk = builder.create_block();
    let other_blk = builder.create_block();
    let simple_blk = builder.create_block();
    let deopt_here = builder.create_block();
    let done_blk = builder.create_block();

    builder.ins().brif(both_num, num_blk, &[], other_blk, &[]);

    builder.switch_to_block(num_blk);
    state.unbox_number_to_var(builder, a, state.tmp_f64_a, pc);
    state.unbox_number_to_var(builder, b, state.tmp_f64_b, pc);
    let fa = builder.use_var(state.tmp_f64_a);
    let fb = builder.use_var(state.tmp_f64_b);
    let fcc = if negate {
        FloatCC::NotEqual
    } else {
        FloatCC::Equal
    };
    let fcmp = builder.ins().fcmp(fcc, fa, fb);
    builder.def_var(state.tmp_bool, fcmp);
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(other_blk);
    let a_prim = {
        let ab = state.is_bool(builder, a);
        let an = state.is_nullish(builder, a);
        builder.ins().bor(ab, an)
    };
    let b_prim = {
        let bb = state.is_bool(builder, b);
        let bn = state.is_nullish(builder, b);
        builder.ins().bor(bb, bn)
    };
    let both_prim = builder.ins().band(a_prim, b_prim);
    builder
        .ins()
        .brif(both_prim, simple_blk, &[], deopt_here, &[]);

    builder.switch_to_block(simple_blk);
    let eq = if strict {
        builder.ins().icmp(IntCC::Equal, a, b)
    } else {
        let same = builder.ins().icmp(IntCC::Equal, a, b);
        let an = state.is_nullish(builder, a);
        let bn = state.is_nullish(builder, b);
        let both_n = builder.ins().band(an, bn);
        builder.ins().bor(same, both_n)
    };
    let cmp = if negate {
        builder.ins().bxor_imm_u(eq, 1)
    } else {
        eq
    };
    builder.def_var(state.tmp_bool, cmp);
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(deopt_here);
    state.jump_deopt(builder, pc);

    builder.switch_to_block(done_blk);
    let flag = builder.use_var(state.tmp_bool);
    let boxed = state.box_bool(builder, flag);
    state.write_reg(builder, dst, boxed, pc + 1)?;
    Some(false)
}

fn emit_loop_back(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    blocks: &[Option<Block>],
    target: u32,
) -> Option<bool> {
    let blk = blocks.get(target as usize).copied().flatten()?;
    let fuel = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, fuel) as i32,
    );
    let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, fuel, 0);
    let exhausted_prep = builder.create_block();
    let cont = builder.create_block();
    builder.ins().brif(is_empty, exhausted_prep, &[], cont, &[]);

    builder.switch_to_block(exhausted_prep);
    state.set_resume_pc(builder, pc);
    builder.ins().jump(state.fuel_exhausted_block, &[]);

    builder.switch_to_block(cont);
    let one = builder.ins().iconst(types::I64, 1);
    let next_fuel = builder.ins().isub(fuel, one);
    builder.ins().store(
        MemFlagsData::trusted(),
        next_fuel,
        state.ctx_ptr,
        offset_of!(JitContext, fuel) as i32,
    );
    builder.ins().jump(blk, &[]);
    Some(true)
}

#[allow(clippy::too_many_arguments)]
fn emit_branch(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    blocks: &[Option<Block>],
    next_block: Option<Block>,
    cond: u16,
    target: u32,
    on_true: bool,
) -> Option<bool> {
    let target_blk = blocks.get(target as usize).copied().flatten()?;
    let fall_blk = next_block?;
    let val = state.read_reg(builder, cond, pc)?;
    state.eval_truthy_to_var(builder, val, pc);
    let truthy = builder.use_var(state.tmp_bool);
    let take = if on_true {
        truthy
    } else {
        builder.ins().bxor_imm_u(truthy, 1)
    };
    builder.ins().brif(take, target_blk, &[], fall_blk, &[]);
    Some(true)
}
