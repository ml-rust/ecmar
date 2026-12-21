//! Compiler state, register allocation, lexical scopes, and upvalue resolution.

use crate::ast::Program;
use crate::bytecode::{Constant, FunctionProto, OpCode, Tier, UpvalueDesc};
use crate::error::{EcmaError, EcmaResult};
use crate::ic::PropertyIc;

/// Tracks a local binding inside the current function frame.
#[derive(Debug, Clone)]
pub(super) struct Local {
    pub(super) name: String,
    pub(super) depth: u32,
    pub(super) reg: u16,
    pub(super) is_const: bool,
    pub(super) is_captured: bool,
}

/// Active loop or switch patch lists for `break` and `continue`.
#[derive(Debug, Clone)]
pub(super) struct LoopCtx {
    pub(super) labels: Vec<String>,
    pub(super) is_switch: bool,
    pub(super) break_jumps: Vec<usize>,
    pub(super) continue_jumps: Vec<usize>,
}

/// Per-function compilation state.
#[derive(Debug)]
pub(super) struct FuncState {
    pub(super) name: Option<String>,
    pub(super) param_count: u16,
    pub(super) has_rest: bool,
    pub(super) is_script: bool,
    pub(super) is_async: bool,
    pub(super) is_arrow: bool,
    pub(super) code: Vec<OpCode>,
    pub(super) constants: Vec<Constant>,
    pub(super) ics: Vec<PropertyIc>,
    pub(super) locals: Vec<Local>,
    pub(super) upvalues: Vec<UpvalueDesc>,
    pub(super) scope_depth: u32,
    pub(super) next_reg: u16,
    pub(super) max_reg: u16,
    pub(super) loops: Vec<LoopCtx>,
    pub(super) pending_labels: Vec<String>,
}

impl FuncState {
    pub(super) fn new(
        name: Option<String>,
        is_script: bool,
        is_async: bool,
        is_arrow: bool,
    ) -> Self {
        Self {
            name,
            param_count: 0,
            has_rest: false,
            is_script,
            is_async,
            is_arrow,
            code: Vec::new(),
            constants: Vec::new(),
            ics: Vec::new(),
            locals: Vec::new(),
            upvalues: Vec::new(),
            scope_depth: 0,
            next_reg: 0,
            max_reg: 0,
            loops: Vec::new(),
            pending_labels: Vec::new(),
        }
    }

    pub(super) fn alloc_reg(&mut self) -> EcmaResult<u16> {
        let reg = self.next_reg;
        if reg == u16::MAX {
            return Err(EcmaError::RangeError("Register frame overflow".into()));
        }
        self.next_reg += 1;
        if self.next_reg > self.max_reg {
            self.max_reg = self.next_reg;
        }
        Ok(reg)
    }

    pub(super) fn add_const(&mut self, c: Constant) -> EcmaResult<u16> {
        if let Some(idx) = self.constants.iter().position(|existing| existing == &c) {
            return Ok(idx as u16);
        }
        let idx = u16::try_from(self.constants.len())
            .map_err(|_| EcmaError::RangeError("Constant pool overflow".into()))?;
        self.constants.push(c);
        Ok(idx)
    }

    pub(super) fn add_string_const(&mut self, s: &str) -> EcmaResult<u16> {
        self.add_const(Constant::String(s.to_owned()))
    }

    pub(super) fn add_ic(&mut self) -> EcmaResult<u16> {
        let idx = u16::try_from(self.ics.len())
            .map_err(|_| EcmaError::RangeError("Inline cache table overflow".into()))?;
        self.ics.push(PropertyIc::new());
        Ok(idx)
    }

    pub(super) fn emit(&mut self, op: OpCode) -> usize {
        let idx = self.code.len();
        self.code.push(op);
        idx
    }

    pub(super) fn patch_jump(&mut self, jump_idx: usize, target: u32) {
        let Some(op) = self.code.get_mut(jump_idx) else {
            return;
        };
        match op {
            OpCode::Jump { target: t }
            | OpCode::LoopBack { target: t }
            | OpCode::JumpIfFalse { target: t, .. }
            | OpCode::JumpIfTrue { target: t, .. }
            | OpCode::JumpIfNullish { target: t, .. }
            | OpCode::JumpIfUndef { target: t, .. } => *t = target,
            _ => {}
        }
    }

    pub(super) fn finish(self) -> FunctionProto {
        FunctionProto {
            name: self.name,
            param_count: self.param_count,
            has_rest: self.has_rest,
            reg_count: self.max_reg.max(1),
            is_async: self.is_async,
            is_arrow: self.is_arrow,
            code: self.code,
            constants: self.constants,
            upvalues: self.upvalues,
            ics: self.ics,
            tier: Tier::Tier0,
            hotness: 0,
        }
    }
}

/// Compiles parsed ECMAScript AST programs into bytecode prototypes.
pub struct Compiler {
    pub(super) funcs: Vec<FuncState>,
    pub(super) finished: Vec<FunctionProto>,
}

impl Compiler {
    /// Compiles a [`Program`] into a vector of [`FunctionProto`]s.
    ///
    /// The returned `entry_id` indexes the top-level script prototype.
    pub fn compile(program: &Program) -> EcmaResult<(Vec<FunctionProto>, u32)> {
        let mut compiler = Self {
            funcs: vec![FuncState::new(Some("<script>".into()), true, false, false)],
            finished: Vec::new(),
        };

        let result_reg = compiler.cur_mut()?.alloc_reg()?;
        compiler
            .cur_mut()?
            .emit(OpCode::LoadUndef { dst: result_reg });

        let len = program.body.len();
        for (i, stmt) in program.body.iter().enumerate() {
            let is_last = i + 1 == len;
            if is_last && let crate::ast::Stmt::Expr(expr) = stmt {
                compiler.compile_expr(expr, result_reg)?;
            } else {
                compiler.compile_stmt(stmt)?;
            }
        }

        compiler.cur_mut()?.emit(OpCode::Return { src: result_reg });
        let entry_state = compiler
            .funcs
            .pop()
            .ok_or_else(|| EcmaError::SyntaxError("Missing script compiler frame".into()))?;
        let entry_id = compiler.finished.len() as u32;
        compiler.finished.push(entry_state.finish());
        Ok((compiler.finished, entry_id))
    }

    pub(super) fn cur(&self) -> EcmaResult<&FuncState> {
        self.funcs
            .last()
            .ok_or_else(|| EcmaError::SyntaxError("Compiler frame stack empty".into()))
    }

    pub(super) fn cur_mut(&mut self) -> EcmaResult<&mut FuncState> {
        self.funcs
            .last_mut()
            .ok_or_else(|| EcmaError::SyntaxError("Compiler frame stack empty".into()))
    }

    pub(super) fn push_scope(&mut self) -> EcmaResult<()> {
        self.cur_mut()?.scope_depth += 1;
        Ok(())
    }

    pub(super) fn pop_scope(&mut self) -> EcmaResult<()> {
        let state = self.cur_mut()?;
        let depth = state.scope_depth;
        while state.locals.last().is_some_and(|l| l.depth == depth) {
            state.locals.pop();
        }
        state.scope_depth = depth.saturating_sub(1);
        Ok(())
    }

    pub(super) fn declare_local(&mut self, name: &str, is_const: bool) -> EcmaResult<u16> {
        let state = self.cur_mut()?;
        let reg = state.alloc_reg()?;
        let depth = state.scope_depth;
        state.locals.push(Local {
            name: name.to_owned(),
            depth,
            reg,
            is_const,
            is_captured: false,
        });
        Ok(reg)
    }

    pub(super) fn resolve_local_at(&self, frame_idx: usize, name: &str) -> Option<(u16, bool)> {
        let state = self.funcs.get(frame_idx)?;
        if state.is_script {
            return None;
        }
        for local in state.locals.iter().rev() {
            if local.name == name {
                return Some((local.reg, local.is_const));
            }
        }
        None
    }

    pub(super) fn resolve_upvalue_at(&mut self, frame_idx: usize, name: &str) -> Option<u16> {
        if frame_idx == 0 {
            return None;
        }
        let parent_idx = frame_idx - 1;
        if let Some((reg, _)) = self.resolve_local_at(parent_idx, name) {
            if let Some(parent) = self.funcs.get_mut(parent_idx) {
                for local in parent.locals.iter_mut().rev() {
                    if local.reg == reg {
                        local.is_captured = true;
                        break;
                    }
                }
            }
            return self.add_upvalue(frame_idx, UpvalueDesc::Local(reg));
        }

        let parent_uv = self.resolve_upvalue_at(parent_idx, name)?;
        self.add_upvalue(frame_idx, UpvalueDesc::Upvalue(parent_uv))
    }

    fn add_upvalue(&mut self, frame_idx: usize, desc: UpvalueDesc) -> Option<u16> {
        let state = self.funcs.get_mut(frame_idx)?;
        if let Some(pos) = state.upvalues.iter().position(|d| *d == desc) {
            return Some(pos as u16);
        }
        let idx = u16::try_from(state.upvalues.len()).ok()?;
        state.upvalues.push(desc);
        Some(idx)
    }

    pub(super) fn alloc_temp(&mut self) -> EcmaResult<u16> {
        self.cur_mut()?.alloc_reg()
    }

    pub(super) fn with_saved_regs<F, T>(&mut self, f: F) -> EcmaResult<T>
    where
        F: FnOnce(&mut Self) -> EcmaResult<T>,
    {
        let saved = self.cur()?.next_reg;
        let out = f(self)?;
        self.cur_mut()?.next_reg = saved;
        Ok(out)
    }
}
