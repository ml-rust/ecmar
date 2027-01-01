//! Expression bytecode compilation.

use crate::ast::{ArrayElem, AssignOp, BinOp, CallArg, Expr, ObjectProp, UnaryOp};
use crate::bytecode::{Constant, OpCode};
use crate::compiler::scope::{Compiler, ObjectScope};
use crate::error::{EcmaError, EcmaResult};

/// Chain nodes compiled per recursive segment of a long chain.
const CHAIN_SEGMENT: usize = 16;

impl Compiler {
    pub(super) fn compile_expr(&mut self, expr: &Expr, dst: u16) -> EcmaResult<()> {
        match self.precompiled {
            Some((node, reg)) if node == std::ptr::from_ref(expr) as usize => {
                self.precompiled = None;
                self.cur_mut()?.emit(OpCode::Move { dst, src: reg });
                Ok(())
            }
            None if !matches!(expr, Expr::OptionalChain(_))
                && expr.spine_exceeds(2 * CHAIN_SEGMENT) =>
            {
                self.compile_long_chain(expr, dst)
            }
            _ => self.compile_expr_scoped(expr, dst),
        }
    }

    /// Compiles a chain of any length with bounded recursion.
    ///
    /// The parser builds `a.b.c`, `a()()` and `a + b + c` in a loop, so they nest without
    /// limit. This compiles inner segments first into one register, innermost outwards.
    /// The chain child is always what a node evaluates first, so the order is unchanged.
    #[inline(never)]
    fn compile_long_chain(&mut self, expr: &Expr, dst: u16) -> EcmaResult<()> {
        let mut cuts = Vec::new();
        let mut parent = expr;
        let mut length = 0usize;
        while let Some(child) = parent.spine_child() {
            if matches!(parent, Expr::OptionalChain(_)) {
                break;
            }
            length += 1;
            // A call reads a member or optional-chain callee itself, so that node is never compiled alone.
            let is_method = matches!(parent, Expr::Call { .. })
                && matches!(
                    child,
                    Expr::Member { .. } | Expr::Index { .. } | Expr::OptionalChain(_)
                );
            if length >= CHAIN_SEGMENT && !is_method && child.spine_child().is_some() {
                cuts.push(child);
                length = 0;
            }
            parent = child;
        }
        let saved_regs = self.cur()?.next_reg;
        let reg = self.alloc_temp()?;
        let mut done = None;
        while let Some(node) = cuts.pop() {
            self.precompiled = done;
            self.compile_expr_scoped(node, reg)?;
            done = Some((std::ptr::from_ref(node) as usize, reg));
        }
        self.precompiled = done;
        self.compile_expr_scoped(expr, dst)?;
        self.cur_mut()?.restore_regs(saved_regs);
        Ok(())
    }

    fn compile_expr_scoped(&mut self, expr: &Expr, dst: u16) -> EcmaResult<()> {
        let saved_regs = self.cur()?.next_reg;
        let res = self.compile_expr_inner(expr, dst);
        if let Ok(cur) = self.cur_mut() {
            cur.restore_regs(saved_regs);
        }
        res
    }

    fn compile_expr_inner(&mut self, expr: &Expr, dst: u16) -> EcmaResult<()> {
        match expr {
            Expr::Number(n) => {
                if n.is_finite()
                    && n.fract() == 0.0
                    && *n >= f64::from(i32::MIN)
                    && *n <= f64::from(i32::MAX)
                    && (*n != 0.0 || !n.is_sign_negative())
                {
                    self.cur_mut()?.emit(OpCode::LoadSmi {
                        dst,
                        val: *n as i32,
                    });
                } else {
                    let idx = self.cur_mut()?.add_const(Constant::Number(*n))?;
                    self.cur_mut()?.emit(OpCode::LoadConst { dst, idx });
                }
                Ok(())
            }
            Expr::BigInt(n) => {
                let idx = self
                    .cur_mut()?
                    .add_const(Constant::BigInt(n.as_ref().clone()))?;
                self.cur_mut()?.emit(OpCode::LoadConst { dst, idx });
                Ok(())
            }
            Expr::String(s) => {
                let idx = self.cur_mut()?.add_string_const(s)?;
                self.cur_mut()?.emit(OpCode::LoadConst { dst, idx });
                Ok(())
            }
            Expr::RegExp(re) => {
                let pattern_idx = self.cur_mut()?.add_string_const(&re.pattern)?;
                let flags_idx = self.cur_mut()?.add_string_const(&re.flags)?;
                self.cur_mut()?.emit(OpCode::NewRegExp {
                    dst,
                    pattern_idx,
                    flags_idx,
                });
                Ok(())
            }
            Expr::Bool(b) => {
                self.cur_mut()?.emit(OpCode::LoadBool { dst, val: *b });
                Ok(())
            }
            Expr::Null => {
                self.cur_mut()?.emit(OpCode::LoadNull { dst });
                Ok(())
            }
            Expr::This => self.emit_load_this(dst),
            Expr::NewTarget => {
                self.cur_mut()?.emit(OpCode::LoadNewTarget { dst });
                Ok(())
            }
            Expr::Super => {
                if let Some(super_ctx) = self.cur()?.super_ctx.clone() {
                    return self.emit_read_ident(&super_ctx.0, dst);
                }
                let idx = self.cur_mut()?.add_string_const("super")?;
                self.cur_mut()?
                    .emit(OpCode::GetGlobal { dst, name_idx: idx });
                Ok(())
            }
            Expr::Ident(id) => self.emit_read_ident_id(*id, dst),
            Expr::Array(elems) => self.compile_array(elems, dst),
            Expr::Object(props) => self.compile_object(props, dst),
            Expr::Template(tpl) => self.compile_template(&tpl.parts, &tpl.exprs, dst),
            Expr::TemplateObject(obj) => {
                let idx = self
                    .cur_mut()?
                    .add_template_site(crate::bytecode::TemplateSite {
                        site_id: obj.site_id,
                        cooked: obj.cooked.clone(),
                        raw: obj.raw.clone(),
                    })?;
                self.cur_mut()?.emit(OpCode::GetTemplateObject { dst, idx });
                Ok(())
            }
            Expr::Function(func) => {
                if let Some(id) = func.name.filter(|&id| id != crate::name::NameId::EMPTY) {
                    self.push_scope()?;
                    let sreg = self.declare_local_id(id, true)?;
                    self.set_local_strict_only_const(sreg, true);
                    self.cur_mut()?.emit(OpCode::LoadUndef { dst: sreg });
                    self.compile_func_value(func, sreg)?;
                    self.emit_sync_local(sreg)?;
                    if sreg != dst {
                        self.cur_mut()?.emit(OpCode::Move { dst, src: sreg });
                    }
                    self.pop_scope()
                } else {
                    self.compile_func_value(func, dst)
                }
            }
            Expr::Class(class) => self.compile_class_value(class, dst),
            Expr::Unary { op, arg, offset } => self.compile_unary(*op, arg, *offset, dst),
            Expr::Update {
                target,
                increment,
                prefix,
                offset,
            } => self.compile_update(target, *increment, *prefix, *offset, dst),
            Expr::Binary {
                op,
                left,
                right,
                offset,
            } => self.compile_binary(*op, left, right, *offset, dst),
            Expr::HasPrivate { name, object } => {
                let obj_reg = self.alloc_temp()?;
                self.compile_expr(object, obj_reg)?;
                self.emit_has_private(dst, obj_reg, name)
            }
            Expr::Conditional {
                cond,
                then_expr,
                else_expr,
            } => {
                let c_reg = self.alloc_temp()?;
                self.compile_expr(cond, c_reg)?;
                let j_else = self.cur_mut()?.emit(OpCode::JumpIfFalse {
                    cond: c_reg,
                    target: 0,
                });
                self.compile_expr(then_expr, dst)?;
                let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
                let else_start = self.cur()?.code.len() as u32;
                self.cur_mut()?.patch_jump(j_else, else_start);
                self.compile_expr(else_expr, dst)?;
                let end = self.cur()?.code.len() as u32;
                self.cur_mut()?.patch_jump(j_end, end);
                Ok(())
            }
            Expr::Assign {
                op,
                target,
                value,
                offset,
            } => self.compile_assign(*op, target, value, *offset, dst),
            Expr::OptionalChain(inner) => self.compile_optional_chain(inner, dst),
            Expr::Member {
                object,
                property,
                optional,
                offset,
            } => self.compile_member_id(object, *property, *optional, *offset, dst),
            Expr::Index {
                object,
                index,
                optional,
                offset,
            } => self.compile_index(object, index, *optional, *offset, dst),
            Expr::Call {
                callee,
                args,
                optional,
                offset,
            } => self.compile_call(callee, args, *optional, *offset, dst),
            Expr::New {
                callee,
                args,
                offset,
            } => self.compile_new(callee, args, *offset, dst),
            Expr::Await { arg: inner, offset } => {
                let tmp = self.alloc_temp()?;
                self.compile_expr(inner, tmp)?;
                self.cur_mut()?.record_offset(*offset);
                self.cur_mut()?.emit(OpCode::Await { dst, src: tmp });
                Ok(())
            }
            Expr::Yield { arg, delegate } => {
                if *delegate {
                    let src_reg = self.alloc_temp()?;
                    if let Some(inner) = arg {
                        self.compile_expr(inner, src_reg)?;
                    } else {
                        self.cur_mut()?.emit(OpCode::LoadUndef { dst: src_reg });
                    }
                    let is_async = self.cur()?.is_async;
                    let iter_reg = self.alloc_temp()?;
                    self.cur_mut()?.emit(OpCode::GetIterator {
                        dst: iter_reg,
                        src: src_reg,
                        is_async,
                    });
                    let sent_reg = self.alloc_temp()?;
                    self.cur_mut()?.emit(OpCode::LoadUndef { dst: sent_reg });
                    let step_reg = self.alloc_temp()?;
                    let done_reg = self.alloc_temp()?;
                    let val_reg = self.alloc_temp()?;
                    let done_name = self.cur_mut()?.add_string_const("done")?;
                    let done_ic = self.cur_mut()?.add_ic()?;
                    let val_name = self.cur_mut()?.add_string_const("value")?;
                    let val_ic = self.cur_mut()?.add_ic()?;

                    let loop_start = self.cur()?.code.len() as u32;
                    self.cur_mut()?.emit(OpCode::IteratorNext {
                        dst: step_reg,
                        iter: iter_reg,
                        val: sent_reg,
                    });
                    if is_async {
                        self.cur_mut()?.emit(OpCode::Await {
                            dst: step_reg,
                            src: step_reg,
                        });
                    }
                    self.cur_mut()?.emit(OpCode::GetPropIc {
                        dst: done_reg,
                        obj: step_reg,
                        name_idx: done_name,
                        ic_idx: done_ic,
                    });
                    let j_done = self.cur_mut()?.emit(OpCode::JumpIfTrue {
                        cond: done_reg,
                        target: 0,
                    });
                    self.cur_mut()?.emit(OpCode::GetPropIc {
                        dst: val_reg,
                        obj: step_reg,
                        name_idx: val_name,
                        ic_idx: val_ic,
                    });
                    self.cur_mut()?.emit(OpCode::Yield {
                        dst: sent_reg,
                        src: val_reg,
                    });
                    self.cur_mut()?
                        .emit(OpCode::LoopBack { target: loop_start });
                    let done_pc = self.cur()?.code.len() as u32;
                    self.cur_mut()?.patch_jump(j_done, done_pc);
                    self.cur_mut()?.emit(OpCode::GetPropIc {
                        dst,
                        obj: step_reg,
                        name_idx: val_name,
                        ic_idx: val_ic,
                    });
                    Ok(())
                } else {
                    let tmp = self.alloc_temp()?;
                    if let Some(inner) = arg {
                        self.compile_expr(inner, tmp)?;
                    } else {
                        self.cur_mut()?.emit(OpCode::LoadUndef { dst: tmp });
                    }
                    // AsyncGeneratorYield(? Await(value)).
                    if self.cur()?.is_async {
                        self.cur_mut()?.emit(OpCode::Await { dst: tmp, src: tmp });
                    }
                    self.cur_mut()?.emit(OpCode::Yield { dst, src: tmp });
                    Ok(())
                }
            }
            Expr::ImportMeta => {
                self.cur_mut()?.emit(OpCode::ImportMeta { dst });
                Ok(())
            }
            Expr::DynamicImport {
                spec,
                options,
                phase,
            } => {
                let tmp = self.alloc_temp()?;
                self.compile_expr(spec, tmp)?;
                let opt_reg = if let Some(opts) = options {
                    let r = self.alloc_temp()?;
                    self.compile_expr(opts, r)?;
                    r
                } else {
                    u16::MAX
                };
                let phase_byte = match phase {
                    crate::ast::ImportPhase::Evaluation => 0,
                    crate::ast::ImportPhase::Source => 1,
                    crate::ast::ImportPhase::Defer => 2,
                };
                self.cur_mut()?.emit(OpCode::DynamicImport {
                    dst,
                    src: tmp,
                    options: opt_reg,
                    phase: phase_byte,
                });
                Ok(())
            }
            Expr::Sequence(exprs) => {
                for e in exprs {
                    self.compile_expr(e, dst)?;
                }
                Ok(())
            }
        }
    }

    pub(super) fn emit_read_ident(&mut self, name: &str, dst: u16) -> EcmaResult<()> {
        if let Some(max_depth) = self.with_check_depth(name) {
            let hit_reg = self.alloc_temp()?;
            let obj_reg = self.alloc_temp()?;
            let name_idx = self.cur_mut()?.add_string_const(name)?;
            self.emit_has_with(hit_reg, name_idx, obj_reg, max_depth)?;
            let j_miss = self.cur_mut()?.emit(OpCode::JumpIfFalse {
                cond: hit_reg,
                target: 0,
            });
            self.emit_with_get(dst, obj_reg, name_idx, name)?;
            let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
            let miss_pc = self.cur()?.code.len() as u32;
            self.cur_mut()?.patch_jump(j_miss, miss_pc);
            self.emit_read_ident_lexical(name, dst)?;
            let end_pc = self.cur()?.code.len() as u32;
            self.cur_mut()?.patch_jump(j_end, end_pc);
            return Ok(());
        }
        self.emit_read_ident_lexical(name, dst)
    }

    fn emit_read_ident_lexical(&mut self, name: &str, dst: u16) -> EcmaResult<()> {
        let frame_idx = self.funcs.len() - 1;
        if let Some((reg, _)) = self.resolve_local_at(frame_idx, name) {
            if self.is_local_tdz(frame_idx, reg) {
                return self.emit_throw_tdz(name);
            }
            if self.is_local_runtime_tdz(frame_idx, reg) {
                if let Some((depth, slot)) = self.local_ctx_loc(reg) {
                    let name_idx = self.cur_mut()?.add_string_const(name)?;
                    self.cur_mut()?.emit(OpCode::LoadCtxChecked {
                        dst,
                        depth,
                        slot,
                        name_idx,
                    });
                    return Ok(());
                }
                self.emit_local_runtime_tdz_check(frame_idx, reg, name)?;
                if reg != dst {
                    self.cur_mut()?.emit(OpCode::Move { dst, src: reg });
                }
                return Ok(());
            }
            if let Some((depth, slot)) = self.local_ctx_loc(reg) {
                self.cur_mut()?.emit(OpCode::LoadCtx { dst, depth, slot });
            } else if reg != dst {
                self.cur_mut()?.emit(OpCode::Move { dst, src: reg });
            }
            return Ok(());
        }
        if self.is_script_tdz(name) {
            return self.emit_throw_tdz(name);
        }
        if self.cur()?.is_static_init && self.is_upvalue_tdz(frame_idx, name) {
            return self.emit_throw_tdz(name);
        }
        if let Some(b) = self.resolve_outer_binding(frame_idx, name) {
            return self.emit_load_ctx_ref(b, dst, name);
        }
        if let Some((mod_slot, exported)) = self.imported_bindings.get(name).cloned() {
            let depth = self.module_ctx_depth()?;
            if exported.is_empty() {
                self.cur_mut()?.emit(OpCode::LoadCtx {
                    dst,
                    depth,
                    slot: mod_slot,
                });
            } else {
                let ns_reg = self.alloc_temp()?;
                self.cur_mut()?.emit(OpCode::LoadCtx {
                    dst: ns_reg,
                    depth,
                    slot: mod_slot,
                });
                let name_idx = self.cur_mut()?.add_string_const(&exported)?;
                let name_reg = self.alloc_temp()?;
                self.cur_mut()?.emit(OpCode::LoadConst {
                    dst: name_reg,
                    idx: name_idx,
                });
                let has_reg = self.alloc_temp()?;
                self.cur_mut()?.emit(OpCode::In {
                    dst: has_reg,
                    a: name_reg,
                    b: ns_reg,
                });
                let j_ok = self.cur_mut()?.emit(OpCode::JumpIfTrue {
                    cond: has_reg,
                    target: 0,
                });
                self.emit_throw_tdz(name)?;
                let ok_pc = self.cur()?.code.len() as u32;
                self.cur_mut()?.patch_jump(j_ok, ok_pc);
                let ic_idx = self.cur_mut()?.add_ic()?;
                self.cur_mut()?.emit(OpCode::GetPropIc {
                    dst,
                    obj: ns_reg,
                    name_idx,
                    ic_idx,
                });
            }
            return Ok(());
        }
        if name == "undefined" {
            self.cur_mut()?.emit(OpCode::LoadUndef { dst });
            return Ok(());
        }
        let name_idx = self.cur_mut()?.add_string_const(name)?;
        self.cur_mut()?.emit(OpCode::GetGlobal { dst, name_idx });
        Ok(())
    }

    fn emit_super_base(&mut self, super_ctx: &(String, bool), dst: u16) -> EcmaResult<()> {
        let saved_regs = self.cur()?.next_reg;
        let home_reg = self.alloc_temp()?;
        self.emit_read_ident(&super_ctx.0, home_reg)?;
        self.cur_mut()?.emit(OpCode::GetSuperBase {
            dst,
            home: home_reg,
        });
        self.cur_mut()?.restore_regs(saved_regs);
        Ok(())
    }

    fn emit_super_get_from_base(
        &mut self,
        base_reg: u16,
        key_reg: u16,
        this_reg: u16,
        dst: u16,
    ) -> EcmaResult<()> {
        self.cur_mut()?.emit(OpCode::GetSuperProp {
            dst,
            base: base_reg,
            key: key_reg,
            receiver: this_reg,
        });
        Ok(())
    }

    fn emit_super_set(
        &mut self,
        base_reg: u16,
        key_reg: u16,
        this_reg: u16,
        val_reg: u16,
    ) -> EcmaResult<()> {
        let saved_regs = self.cur()?.next_reg;
        let ok_reg = self.alloc_temp()?;
        self.cur_mut()?.emit(OpCode::SetSuperProp {
            dst: ok_reg,
            base: base_reg,
            key: key_reg,
            val: val_reg,
            receiver: this_reg,
        });
        if self.cur()?.is_strict {
            let j_ok = self.cur_mut()?.emit(OpCode::JumpIfTrue {
                cond: ok_reg,
                target: 0,
            });
            let msg_idx = self
                .cur_mut()?
                .add_string_const("Cannot assign to property of super")?;
            self.cur_mut()?.emit(OpCode::ThrowTypeError { msg_idx });
            let end = self.cur()?.code.len() as u32;
            self.cur_mut()?.patch_jump(j_ok, end);
        }
        self.cur_mut()?.restore_regs(saved_regs);
        Ok(())
    }

    pub(super) fn emit_assign_ident(&mut self, name: &str, src: u16) -> EcmaResult<()> {
        if let Some(max_depth) = self.with_check_depth(name) {
            let hit_reg = self.alloc_temp()?;
            let obj_reg = self.alloc_temp()?;
            let name_idx = self.cur_mut()?.add_string_const(name)?;
            self.emit_has_with(hit_reg, name_idx, obj_reg, max_depth)?;
            let j_miss = self.cur_mut()?.emit(OpCode::JumpIfFalse {
                cond: hit_reg,
                target: 0,
            });
            self.emit_with_set(obj_reg, name_idx, src, name)?;
            let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
            let miss_pc = self.cur()?.code.len() as u32;
            self.cur_mut()?.patch_jump(j_miss, miss_pc);
            self.emit_assign_ident_lexical(name, src)?;
            let end_pc = self.cur()?.code.len() as u32;
            self.cur_mut()?.patch_jump(j_end, end_pc);
            return Ok(());
        }
        self.emit_assign_ident_lexical(name, src)
    }

    fn is_upvalue_tdz(&self, frame_idx: usize, name: &str) -> bool {
        let mut idx = frame_idx;
        while idx > 0 {
            idx -= 1;
            if let Some((reg, _)) = self.resolve_local_at(idx, name) {
                return self.is_local_tdz(idx, reg);
            }
            if let Some(id) = self.names.lookup(name)
                && self
                    .funcs
                    .get(idx)
                    .is_some_and(|state| state.is_script && state.script_tdz.contains(&id))
            {
                return true;
            }
        }
        false
    }
    fn emit_assign_ident_lexical(&mut self, name: &str, src: u16) -> EcmaResult<()> {
        let frame_idx = self.funcs.len() - 1;
        if let Some((reg, is_const)) = self.resolve_local_at(frame_idx, name) {
            if self.is_local_tdz(frame_idx, reg) {
                return self.emit_throw_tdz(name);
            }
            let runtime_tdz = self.is_local_runtime_tdz(frame_idx, reg);
            if is_const {
                if self.is_local_strict_only_const(frame_idx, reg) && !self.cur()?.is_strict {
                    return Ok(());
                }
                if runtime_tdz {
                    self.emit_local_runtime_tdz_check(frame_idx, reg, name)?;
                }
                let msg_idx = self
                    .cur_mut()?
                    .add_string_const(&format!("Assignment to constant variable '{name}'"))?;
                self.cur_mut()?.emit(OpCode::ThrowTypeError { msg_idx });
                return Ok(());
            }
            if runtime_tdz {
                if let Some((depth, slot)) = self.local_ctx_loc(reg) {
                    let name_idx = self.cur_mut()?.add_string_const(name)?;
                    self.cur_mut()?.emit(OpCode::StoreCtxChecked {
                        depth,
                        slot,
                        src,
                        name_idx,
                    });
                } else {
                    self.emit_local_runtime_tdz_check(frame_idx, reg, name)?;
                    if reg != src {
                        self.cur_mut()?.emit(OpCode::Move { dst: reg, src });
                    }
                }
            } else if let Some((depth, slot)) = self.local_ctx_loc(reg) {
                self.cur_mut()?.emit(OpCode::StoreCtx { depth, slot, src });
            } else if reg != src {
                self.cur_mut()?.emit(OpCode::Move { dst: reg, src });
            }
            if frame_idx == 0 {
                self.sync_module_export_if_needed(name, src)?;
            }
            return Ok(());
        }
        if self.is_script_tdz(name) {
            return self.emit_throw_tdz(name);
        }
        if self.is_enclosing_script_tdz(name)
            && let Some(flag) = self.resolve_script_tdz_flag(name)
        {
            self.with_saved_regs(|c| {
                let flag_reg = c.alloc_temp()?;
                c.cur_mut()?.emit(OpCode::LoadCtx {
                    dst: flag_reg,
                    depth: flag.depth,
                    slot: flag.slot,
                });
                let j_ok = c.cur_mut()?.emit(OpCode::JumpIfTrue {
                    cond: flag_reg,
                    target: 0,
                });
                c.emit_throw_tdz(name)?;
                let ok_pc = c.cur()?.code.len() as u32;
                c.cur_mut()?.patch_jump(j_ok, ok_pc);
                Ok(())
            })?;
        }
        if self.cur()?.is_static_init && self.is_upvalue_tdz(frame_idx, name) {
            return self.emit_throw_tdz(name);
        }
        if let Some(b) = self.resolve_outer_binding(frame_idx, name) {
            if b.is_const {
                if b.strict_only_const && !self.cur()?.is_strict {
                    return Ok(());
                }
                if b.tdz {
                    self.with_saved_regs(|c| {
                        let tmp = c.alloc_temp()?;
                        c.emit_load_ctx_ref(b, tmp, name)
                    })?;
                }
                let msg_idx = self
                    .cur_mut()?
                    .add_string_const(&format!("Assignment to constant variable '{name}'"))?;
                self.cur_mut()?.emit(OpCode::ThrowTypeError { msg_idx });
                return Ok(());
            }
            self.emit_store_ctx_ref(b, src, name)?;
            self.sync_module_export_if_needed(name, src)?;
            return Ok(());
        }
        if self.imported_bindings.contains_key(name) {
            let msg_idx = self
                .cur_mut()?
                .add_string_const(&format!("Assignment to constant variable '{name}'"))?;
            self.cur_mut()?.emit(OpCode::ThrowTypeError { msg_idx });
            return Ok(());
        }
        let name_idx = self.cur_mut()?.add_string_const(name)?;
        self.cur_mut()?.emit(OpCode::SetGlobal { name_idx, src });
        if self.is_module
            && let Some(exp) = self.exported_bindings.get(name).cloned()
        {
            self.emit_set_module_export(&exp, src)?;
        }
        Ok(())
    }

    fn compile_array(&mut self, elems: &[ArrayElem], dst: u16) -> EcmaResult<()> {
        self.compile_array_named(elems, dst, None)
    }

    pub(super) fn compile_array_named(
        &mut self,
        elems: &[ArrayElem],
        dst: u16,
        array_var_name: Option<&str>,
    ) -> EcmaResult<()> {
        let has_spread = elems.iter().any(|e| matches!(e, ArrayElem::Spread(..)));
        let has_hole = elems.iter().any(|e| matches!(e, ArrayElem::Hole));
        if !has_spread && !has_hole {
            let start = self.cur()?.next_reg;
            for elem in elems {
                let r = self.alloc_temp()?;
                if let ArrayElem::Value(expr) = elem {
                    self.compile_expr(expr, r)?;
                    if let Some(var_name) = array_var_name
                        && matches!(expr, Expr::Function(f) if f.name.is_none())
                        && let Some(proto) = self.finished.last_mut()
                        && proto.display_name.is_none()
                    {
                        proto.display_name = Some(format!("Array.{var_name}"));
                    }
                }
            }
            self.cur_mut()?.emit(OpCode::NewArray {
                dst,
                start,
                count: elems.len() as u16,
            });
            self.cur_mut()?.restore_regs(start);
            return Ok(());
        }

        self.cur_mut()?.emit(OpCode::NewArray {
            dst,
            start: 0,
            count: 0,
        });
        let saved = self.cur()?.next_reg;
        if !has_spread {
            for (i, elem) in elems.iter().enumerate() {
                if let ArrayElem::Value(expr) = elem {
                    let idx_reg = self.alloc_temp()?;
                    self.cur_mut()?.emit(OpCode::LoadSmi {
                        dst: idx_reg,
                        val: i as i32,
                    });
                    let val_reg = self.alloc_temp()?;
                    self.compile_expr(expr, val_reg)?;
                    self.cur_mut()?.emit(OpCode::SetIndex {
                        obj: dst,
                        key: idx_reg,
                        val: val_reg,
                    });
                    self.cur_mut()?.restore_regs(saved);
                }
            }
            if matches!(elems.last(), Some(ArrayElem::Hole)) {
                let len_reg = self.alloc_temp()?;
                self.cur_mut()?.emit(OpCode::LoadSmi {
                    dst: len_reg,
                    val: elems.len() as i32,
                });
                let name_idx = self.cur_mut()?.add_string_const("length")?;
                let ic_idx = self.cur_mut()?.add_ic()?;
                self.cur_mut()?.emit(OpCode::SetPropIc {
                    obj: dst,
                    name_idx,
                    val: len_reg,
                    ic_idx,
                });
                self.cur_mut()?.restore_regs(saved);
            }
            return Ok(());
        }

        for elem in elems {
            match elem {
                ArrayElem::Value(expr) => {
                    let tmp = self.alloc_temp()?;
                    self.compile_expr(expr, tmp)?;
                    self.cur_mut()?
                        .emit(OpCode::ArrayPush { arr: dst, val: tmp });
                }
                ArrayElem::Spread(expr, offset) => {
                    let tmp = self.alloc_temp()?;
                    self.compile_expr(expr, tmp)?;
                    self.cur_mut()?.record_offset(*offset);
                    self.cur_mut()?
                        .emit(OpCode::ArraySpread { arr: dst, src: tmp });
                }
                ArrayElem::Hole => {
                    let len_reg = self.alloc_temp()?;
                    let one_reg = self.alloc_temp()?;
                    let name_idx = self.cur_mut()?.add_string_const("length")?;
                    let get_ic = self.cur_mut()?.add_ic()?;
                    self.cur_mut()?.emit(OpCode::GetPropIc {
                        dst: len_reg,
                        obj: dst,
                        name_idx,
                        ic_idx: get_ic,
                    });
                    self.cur_mut()?.emit(OpCode::LoadSmi {
                        dst: one_reg,
                        val: 1,
                    });
                    self.cur_mut()?.emit(OpCode::Add {
                        dst: len_reg,
                        a: len_reg,
                        b: one_reg,
                    });
                    let set_ic = self.cur_mut()?.add_ic()?;
                    self.cur_mut()?.emit(OpCode::SetPropIc {
                        obj: dst,
                        name_idx,
                        val: len_reg,
                        ic_idx: set_ic,
                    });
                }
            }
            self.cur_mut()?.restore_regs(saved);
        }
        Ok(())
    }

    fn compile_object(&mut self, props: &[ObjectProp], dst: u16) -> EcmaResult<()> {
        self.cur_mut()?.emit(OpCode::NewObject { dst });
        let needs_home = props.iter().any(|p| match p {
            ObjectProp::Accessor { func, .. } => super::stmt::func_has_super(func),
            ObjectProp::KeyValue {
                value: Expr::Function(func),
                ..
            } if !func.is_arrow => super::stmt::func_has_super(func),
            _ => false,
        });
        let mut pushed_home_scope = false;
        let home_super_ctx: Option<(String, bool)> = if needs_home {
            let home_name = super::stmt::next_home_name();
            self.push_scope()?;
            pushed_home_scope = true;
            let hreg = self.declare_local(&home_name, true)?;
            self.cur_mut()?.emit(OpCode::Move {
                dst: hreg,
                src: dst,
            });
            self.emit_sync_local(hreg)?;
            Some((home_name, true))
        } else {
            None
        };
        for prop in props {
            match prop {
                ObjectProp::Spread(expr) => {
                    let tmp = self.alloc_temp()?;
                    self.compile_expr(expr, tmp)?;
                    self.cur_mut()?.emit(OpCode::ObjectSpread { dst, src: tmp });
                }
                ObjectProp::KeyValue {
                    key,
                    value,
                    computed,
                    is_shorthand,
                } => {
                    if !computed && let Expr::String(name) = key {
                        let is_method = matches!(value, Expr::Function(func) if func.is_method);
                        let is_proto_setter = name == "__proto__" && !is_shorthand && !is_method;
                        let val_reg = self.alloc_temp()?;
                        if let Some(super_ctx) = &home_super_ctx
                            && let Expr::Function(func) = value
                            && !func.is_arrow
                        {
                            if !is_proto_setter
                                && func.name.is_none_or(|id| id == crate::name::NameId::EMPTY)
                            {
                                let mut named = func.clone();
                                named.name = Some(self.names.intern(name));
                                self.compile_func_value_with_super(
                                    &named,
                                    val_reg,
                                    Some(super_ctx.clone()),
                                )?;
                            } else {
                                self.compile_func_value_with_super(
                                    func,
                                    val_reg,
                                    Some(super_ctx.clone()),
                                )?;
                            }
                        } else if !is_proto_setter {
                            self.compile_expr_named(value, val_reg, name)?;
                        } else {
                            self.compile_expr(value, val_reg)?;
                        }
                        if is_proto_setter {
                            self.cur_mut()?.emit(OpCode::DefineObjectProto {
                                obj: dst,
                                proto: val_reg,
                            });
                        } else {
                            let name_idx = self.cur_mut()?.add_string_const(name)?;
                            let ic_idx = self.cur_mut()?.add_ic()?;
                            self.cur_mut()?.emit(OpCode::DefineOwnPropIc {
                                obj: dst,
                                name_idx,
                                val: val_reg,
                                ic_idx,
                            });
                        }
                    } else {
                        // ECMA-262 13.2.5.5: evaluate computed key and run ToPropertyKey
                        // before evaluating the value expression.
                        let key_reg = self.alloc_temp()?;
                        self.compile_expr(key, key_reg)?;
                        let dummy = self.alloc_temp()?;
                        self.cur_mut()?.emit(OpCode::LoadBool {
                            dst: dummy,
                            val: false,
                        });
                        self.cur_mut()?.emit(OpCode::PrepareIndexKey {
                            obj: dummy,
                            key: key_reg,
                        });
                        let val_reg = self.alloc_temp()?;
                        if let Some(super_ctx) = &home_super_ctx
                            && let Expr::Function(func) = value
                            && !func.is_arrow
                        {
                            self.compile_func_value_with_super(
                                func,
                                val_reg,
                                Some(super_ctx.clone()),
                            )?;
                        } else {
                            self.compile_expr(value, val_reg)?;
                        }
                        let is_anon = match value {
                            Expr::Function(func) => {
                                func.name.is_none_or(|id| id == crate::name::NameId::EMPTY)
                            }
                            Expr::Class(class) => {
                                class.name.as_deref().is_none_or(str::is_empty)
                                    && !class.methods.iter().any(|m| {
                                        m.is_static
                                            && !m.is_private
                                            && m.computed_key.is_none()
                                            && m.name == "name"
                                    })
                                    && !class.fields.iter().any(|f| {
                                        f.is_static
                                            && !f.is_private
                                            && f.computed_key.is_none()
                                            && f.name == "name"
                                    })
                            }
                            _ => false,
                        };
                        if is_anon {
                            self.emit_set_fn_name_from_key(val_reg, key_reg, "")?;
                        }
                        self.emit_define_data_prop_key(dst, key_reg, val_reg, true, true, true)?;
                    }
                }
                ObjectProp::Accessor {
                    key,
                    computed,
                    func,
                    is_setter,
                } => {
                    let key_reg = self.alloc_temp()?;
                    self.compile_expr(key, key_reg)?;
                    if *computed {
                        let dummy = self.alloc_temp()?;
                        self.cur_mut()?.emit(OpCode::LoadBool {
                            dst: dummy,
                            val: false,
                        });
                        self.cur_mut()?.emit(OpCode::PrepareIndexKey {
                            obj: dummy,
                            key: key_reg,
                        });
                    }
                    let fn_reg = self.alloc_temp()?;
                    let acc_super = home_super_ctx.clone();
                    let prefix = if *is_setter { "set " } else { "get " };
                    if !*computed
                        && let Expr::String(name) = key
                        && func.name.is_none_or(|id| id == crate::name::NameId::EMPTY)
                    {
                        let mut named = func.clone();
                        let s = format!("{prefix}{name}");
                        named.name = Some(self.names.intern(&s));
                        self.compile_func_value_with_super(&named, fn_reg, acc_super)?;
                    } else {
                        self.compile_func_value_with_super(func, fn_reg, acc_super)?;
                    }
                    if *computed {
                        self.emit_set_fn_name_from_key(fn_reg, key_reg, prefix)?;
                    }
                    self.cur_mut()?.emit(OpCode::DefineObjectAccessor {
                        obj: dst,
                        key: key_reg,
                        func: fn_reg,
                        is_setter: *is_setter,
                    });
                }
            }
        }
        if pushed_home_scope {
            self.pop_scope()?;
        }
        Ok(())
    }

    fn compile_template(&mut self, parts: &[String], exprs: &[Expr], dst: u16) -> EcmaResult<()> {
        if exprs.is_empty() {
            let first = parts.first().map(String::as_str).unwrap_or("");
            let first_idx = self.cur_mut()?.add_string_const(first)?;
            self.cur_mut()?.emit(OpCode::LoadConst {
                dst,
                idx: first_idx,
            });
            return Ok(());
        }
        let is_pure_prim = |e: &Expr| {
            matches!(
                e,
                Expr::String(_) | Expr::Number(_) | Expr::Bool(_) | Expr::Null
            )
        };
        let non_lit_count = exprs.iter().filter(|e| !is_pure_prim(e)).count();
        if non_lit_count > 1 {
            return self.with_saved_regs(|this| {
                let acc = this.alloc_temp()?;
                let tmp = this.alloc_temp()?;
                let mut has_acc = false;
                if let Some(first) = parts.first()
                    && !first.is_empty()
                {
                    let idx = this.cur_mut()?.add_string_const(first)?;
                    this.cur_mut()?.emit(OpCode::LoadConst { dst: acc, idx });
                    has_acc = true;
                }
                for (i, expr) in exprs.iter().enumerate() {
                    let target = if has_acc { tmp } else { acc };
                    this.compile_expr(expr, target)?;
                    this.cur_mut()?.emit(OpCode::ToString {
                        dst: target,
                        src: target,
                    });
                    if has_acc {
                        this.cur_mut()?.emit(OpCode::Add {
                            dst: acc,
                            a: acc,
                            b: tmp,
                        });
                    } else {
                        has_acc = true;
                    }
                    if let Some(chunk) = parts.get(i + 1)
                        && !chunk.is_empty()
                    {
                        let idx = this.cur_mut()?.add_string_const(chunk)?;
                        this.cur_mut()?.emit(OpCode::LoadConst { dst: tmp, idx });
                        this.cur_mut()?.emit(OpCode::Add {
                            dst: acc,
                            a: acc,
                            b: tmp,
                        });
                    }
                }
                this.cur_mut()?.emit(OpCode::Move { dst, src: acc });
                Ok(())
            });
        }
        let non_empty_quasis = parts.iter().filter(|p| !p.is_empty()).count();
        let count = non_empty_quasis
            .checked_add(exprs.len())
            .ok_or_else(|| EcmaError::SyntaxError("Template literal has too many parts".into()))?;
        let count_u16 = u16::try_from(count)
            .map_err(|_| EcmaError::SyntaxError("Template literal has too many parts".into()))?;
        self.with_saved_regs(|this| {
            let base = this.alloc_temp()?;
            for _ in 1..count_u16 {
                this.alloc_temp()?;
            }
            let mut slot = 0u16;
            if let Some(first) = parts.first()
                && !first.is_empty()
            {
                let idx = this.cur_mut()?.add_string_const(first)?;
                this.cur_mut()?.emit(OpCode::LoadConst {
                    dst: base + slot,
                    idx,
                });
                slot += 1;
            }
            for (i, expr) in exprs.iter().enumerate() {
                this.compile_expr(expr, base + slot)?;
                slot += 1;
                if let Some(chunk) = parts.get(i + 1)
                    && !chunk.is_empty()
                {
                    let idx = this.cur_mut()?.add_string_const(chunk)?;
                    this.cur_mut()?.emit(OpCode::LoadConst {
                        dst: base + slot,
                        idx,
                    });
                    slot += 1;
                }
            }
            if count_u16 == 1 {
                this.cur_mut()?.emit(OpCode::ToString { dst, src: base });
            } else {
                this.cur_mut()?.emit(OpCode::ConcatN {
                    dst,
                    base,
                    count: count_u16,
                    is_template: true,
                });
            }
            Ok(())
        })
    }

    fn compile_unary(
        &mut self,
        op: UnaryOp,
        arg: &Expr,
        _unary_offset: u32,
        dst: u16,
    ) -> EcmaResult<()> {
        if op == UnaryOp::Typeof
            && let Expr::Ident(id) = arg
        {
            let name = self.names.resolve(*id).to_owned();
            if self.should_check_with(&name) {
                let tmp = self.alloc_temp()?;
                self.emit_read_ident(&name, tmp)?;
                self.cur_mut()?.emit(OpCode::Typeof { dst, src: tmp });
                return Ok(());
            }
            let frame_idx = self.funcs.len() - 1;
            if self.resolve_local_at_id(frame_idx, *id).is_none()
                && self.resolve_outer_binding(frame_idx, &name).is_none()
                && !self.imported_bindings.contains_key(&name)
            {
                if self.is_script_tdz_id(*id) {
                    return self.emit_throw_tdz(&name);
                }
                let tmp = self.alloc_temp()?;
                let name_idx = self.cur_mut()?.add_string_const(&name)?;
                self.cur_mut()?
                    .emit(OpCode::GetGlobal { dst: tmp, name_idx });
                self.cur_mut()?.emit(OpCode::Typeof { dst, src: tmp });
                return Ok(());
            }
        }
        if op == UnaryOp::Delete {
            match arg {
                Expr::Ident(id)
                    if let Some(max_depth) = self.with_check_depth(self.names.resolve(*id)) =>
                {
                    let name = self.names.resolve(*id).to_owned();
                    let hit_reg = self.alloc_temp()?;
                    let obj_reg = self.alloc_temp()?;
                    let name_idx = self.cur_mut()?.add_string_const(&name)?;
                    self.emit_has_with(hit_reg, name_idx, obj_reg, max_depth)?;
                    let j_miss = self.cur_mut()?.emit(OpCode::JumpIfFalse {
                        cond: hit_reg,
                        target: 0,
                    });
                    let key_reg = self.alloc_temp()?;
                    self.cur_mut()?.emit(OpCode::LoadConst {
                        dst: key_reg,
                        idx: name_idx,
                    });
                    self.cur_mut()?.emit(OpCode::DeleteProp {
                        dst,
                        obj: obj_reg,
                        key: key_reg,
                    });
                    let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
                    let miss_pc = self.cur()?.code.len() as u32;
                    self.cur_mut()?.patch_jump(j_miss, miss_pc);
                    if self.is_ident_non_deletable(&name) {
                        self.cur_mut()?.emit(OpCode::LoadBool { dst, val: false });
                    } else {
                        self.emit_delete_global_ident(&name, dst)?;
                    }
                    let end_pc = self.cur()?.code.len() as u32;
                    self.cur_mut()?.patch_jump(j_end, end_pc);
                    return Ok(());
                }
                Expr::Ident(id) => {
                    let name = self.names.resolve(*id).to_owned();
                    if self.is_ident_non_deletable(&name) {
                        self.cur_mut()?.emit(OpCode::LoadBool { dst, val: false });
                    } else {
                        self.emit_delete_global_ident(&name, dst)?;
                    }
                    return Ok(());
                }
                Expr::OptionalChain(inner) => {
                    self.compile_delete_optional_chain(inner, dst)?;
                    return Ok(());
                }
                Expr::Member {
                    object,
                    property,
                    offset,
                    ..
                } => {
                    if matches!(object.as_ref(), Expr::Super) {
                        self.cur_mut()?.record_offset(*offset);
                        self.emit_throw_ref_error("Unsupported reference to 'super'")?;
                        return Ok(());
                    }
                    let obj_reg = self.alloc_temp()?;
                    self.compile_expr(object, obj_reg)?;
                    let key_reg = self.alloc_temp()?;
                    let key_idx = self.add_string_const_id(*property)?;
                    self.cur_mut()?.emit(OpCode::LoadConst {
                        dst: key_reg,
                        idx: key_idx,
                    });
                    self.cur_mut()?.emit(OpCode::DeleteProp {
                        dst,
                        obj: obj_reg,
                        key: key_reg,
                    });
                    return Ok(());
                }
                Expr::Index {
                    object,
                    index,
                    offset,
                    ..
                } => {
                    if matches!(object.as_ref(), Expr::Super) {
                        let key_reg = self.alloc_temp()?;
                        self.compile_expr(index, key_reg)?;
                        self.cur_mut()?.record_offset(*offset);
                        self.emit_throw_ref_error("Unsupported reference to 'super'")?;
                        return Ok(());
                    }
                    let obj_reg = self.alloc_temp()?;
                    self.compile_expr(object, obj_reg)?;
                    let key_reg = self.alloc_temp()?;
                    self.compile_expr(index, key_reg)?;
                    self.cur_mut()?.emit(OpCode::DeleteProp {
                        dst,
                        obj: obj_reg,
                        key: key_reg,
                    });
                    return Ok(());
                }
                _ => {
                    self.compile_expr(arg, dst)?;
                    self.cur_mut()?.emit(OpCode::LoadBool { dst, val: true });
                    return Ok(());
                }
            }
        }
        self.compile_expr(arg, dst)?;
        let inst = match op {
            UnaryOp::Neg => OpCode::Neg { dst, src: dst },
            UnaryOp::Pos => OpCode::Pos { dst, src: dst },
            UnaryOp::Not => OpCode::Not { dst, src: dst },
            UnaryOp::BitNot => OpCode::BitNot { dst, src: dst },
            UnaryOp::Typeof => OpCode::Typeof { dst, src: dst },
            UnaryOp::Void => OpCode::LoadUndef { dst },
            UnaryOp::Delete => OpCode::LoadBool { dst, val: true },
        };
        self.cur_mut()?.emit(inst);
        Ok(())
    }

    fn is_ident_non_deletable(&mut self, name: &str) -> bool {
        let frame_idx = self.funcs.len() - 1;
        self.resolve_local_at(frame_idx, name).is_some()
            || self.resolve_outer_binding(frame_idx, name).is_some()
            || self.is_script_non_deletable(name)
            || (name == "arguments" && !self.cur().is_ok_and(|s| s.is_script))
    }

    fn emit_delete_global_ident(&mut self, name: &str, dst: u16) -> EcmaResult<()> {
        let gt_reg = self.alloc_temp()?;
        let gt_idx = self.cur_mut()?.add_string_const("globalThis")?;
        self.cur_mut()?.emit(OpCode::GetGlobal {
            dst: gt_reg,
            name_idx: gt_idx,
        });
        let key_reg = self.alloc_temp()?;
        let name_idx = self.cur_mut()?.add_string_const(name)?;
        self.cur_mut()?.emit(OpCode::LoadConst {
            dst: key_reg,
            idx: name_idx,
        });
        self.cur_mut()?.emit(OpCode::DeleteProp {
            dst,
            obj: gt_reg,
            key: key_reg,
        });
        Ok(())
    }

    /// Applies ES2024 `ToNumeric` and adds or subtracts `1` (or `1n` for `BigInt`).
    ///
    /// For postfix updates, writes the coerced old value into `dst` and the updated
    /// value into `old`. For prefix updates, writes the updated value into `dst`.
    /// Returns the register holding the updated value.
    fn emit_update_numeric(
        &mut self,
        old: u16,
        increment: bool,
        prefix: bool,
        dst: u16,
    ) -> EcmaResult<u16> {
        let updated = if prefix { dst } else { old };
        let step_op = if increment {
            OpCode::IncLocal { dst: old }
        } else {
            OpCode::DecLocal { dst: old }
        };
        if prefix {
            self.cur_mut()?.emit(step_op);
            self.cur_mut()?.emit(OpCode::Move {
                dst: updated,
                src: old,
            });
        } else {
            self.cur_mut()?
                .emit(OpCode::ToNumeric { dst: old, src: old });
            self.cur_mut()?.emit(OpCode::Move { dst, src: old });
            self.cur_mut()?.emit(step_op);
        }
        Ok(updated)
    }

    pub(super) fn compile_update(
        &mut self,
        target: &Expr,
        increment: bool,
        prefix: bool,
        update_offset: u32,
        dst: u16,
    ) -> EcmaResult<()> {
        let saved_regs = self.cur()?.next_reg;
        let old = self.alloc_temp()?;
        let res = match target {
            Expr::Call { .. } => self.emit_call_assign_target(target),
            Expr::Member {
                object,
                property,
                offset,
                ..
            } => {
                let rec_off = if update_offset != u32::MAX {
                    update_offset
                } else {
                    *offset
                };
                let obj_reg = self.alloc_temp()?;
                self.compile_expr(object, obj_reg)?;
                let prop = self.names.resolve(*property).to_owned();
                if prop.starts_with('#') {
                    self.cur_mut()?.record_offset(rec_off);
                    self.emit_get_private(old, obj_reg, &prop)?;
                    let updated = self.emit_update_numeric(old, increment, prefix, dst)?;
                    self.cur_mut()?.record_offset(rec_off);
                    self.emit_set_private(obj_reg, &prop, updated)?;
                } else {
                    let name_idx = self.cur_mut()?.add_string_const(&prop)?;
                    let get_ic = self.cur_mut()?.add_ic()?;
                    self.cur_mut()?.record_offset(rec_off);
                    self.cur_mut()?.emit(OpCode::GetPropIc {
                        dst: old,
                        obj: obj_reg,
                        name_idx,
                        ic_idx: get_ic,
                    });
                    let updated = self.emit_update_numeric(old, increment, prefix, dst)?;
                    let set_ic = self.cur_mut()?.add_ic()?;
                    self.cur_mut()?.record_offset(rec_off);
                    self.cur_mut()?.emit(OpCode::SetPropIc {
                        obj: obj_reg,
                        name_idx,
                        val: updated,
                        ic_idx: set_ic,
                    });
                }
                Ok(())
            }
            Expr::Index { object, index, .. } => {
                let obj_reg = self.alloc_temp()?;
                let key_reg = self.alloc_temp()?;
                self.compile_expr(object, obj_reg)?;
                self.compile_expr(index, key_reg)?;
                if !matches!(
                    &**index,
                    Expr::Number(_)
                        | Expr::BigInt(_)
                        | Expr::String(_)
                        | Expr::Bool(_)
                        | Expr::Null
                ) {
                    self.cur_mut()?.emit(OpCode::PrepareIndexKey {
                        obj: obj_reg,
                        key: key_reg,
                    });
                }
                self.cur_mut()?.emit(OpCode::GetIndex {
                    dst: old,
                    obj: obj_reg,
                    key: key_reg,
                });
                let updated = self.emit_update_numeric(old, increment, prefix, dst)?;
                self.cur_mut()?.emit(OpCode::SetIndex {
                    obj: obj_reg,
                    key: key_reg,
                    val: updated,
                });
                Ok(())
            }
            // The binding is resolved once, so a getter that deletes it does not move the write.
            Expr::Ident(id)
                if let Some(max_depth) = self.with_check_depth(self.names.resolve(*id)) =>
            {
                let name = self.names.resolve(*id).to_owned();
                let hit_reg = self.alloc_temp()?;
                let obj_reg = self.alloc_temp()?;
                let name_idx = self.cur_mut()?.add_string_const(&name)?;
                self.emit_has_with(hit_reg, name_idx, obj_reg, max_depth)?;
                let j_miss = self.cur_mut()?.emit(OpCode::JumpIfFalse {
                    cond: hit_reg,
                    target: 0,
                });
                self.emit_with_get(old, obj_reg, name_idx, &name)?;
                let updated = self.emit_update_numeric(old, increment, prefix, dst)?;
                self.emit_with_set(obj_reg, name_idx, updated, &name)?;
                let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
                let miss_pc = self.cur()?.code.len() as u32;
                self.cur_mut()?.patch_jump(j_miss, miss_pc);
                self.emit_read_ident_lexical(&name, old)?;
                let updated = self.emit_update_numeric(old, increment, prefix, dst)?;
                self.emit_assign_ident_lexical(&name, updated)?;
                let end_pc = self.cur()?.code.len() as u32;
                self.cur_mut()?.patch_jump(j_end, end_pc);
                Ok(())
            }
            _ => {
                self.compile_expr(target, old)?;
                let updated = self.emit_update_numeric(old, increment, prefix, dst)?;
                self.emit_write_target(target, updated)
            }
        };
        if let Ok(cur) = self.cur_mut() {
            cur.restore_regs(saved_regs);
        }
        res
    }

    fn compile_binary(
        &mut self,
        op: BinOp,
        left: &Expr,
        right: &Expr,
        bin_offset: u32,
        dst: u16,
    ) -> EcmaResult<()> {
        match op {
            BinOp::And => {
                self.compile_expr(left, dst)?;
                let j = self.cur_mut()?.emit(OpCode::JumpIfFalse {
                    cond: dst,
                    target: 0,
                });
                self.compile_expr(right, dst)?;
                let end = self.cur()?.code.len() as u32;
                self.cur_mut()?.patch_jump(j, end);
                return Ok(());
            }
            BinOp::Or => {
                self.compile_expr(left, dst)?;
                let j = self.cur_mut()?.emit(OpCode::JumpIfTrue {
                    cond: dst,
                    target: 0,
                });
                self.compile_expr(right, dst)?;
                let end = self.cur()?.code.len() as u32;
                self.cur_mut()?.patch_jump(j, end);
                return Ok(());
            }
            BinOp::Nullish => {
                self.compile_expr(left, dst)?;
                let j_null = self.cur_mut()?.emit(OpCode::JumpIfNullish {
                    val: dst,
                    target: 0,
                });
                let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
                let r_start = self.cur()?.code.len() as u32;
                self.cur_mut()?.patch_jump(j_null, r_start);
                self.compile_expr(right, dst)?;
                let end = self.cur()?.code.len() as u32;
                self.cur_mut()?.patch_jump(j_end, end);
                return Ok(());
            }
            _ => {}
        }

        if op == BinOp::Add {
            let mut parts = Vec::new();
            let mut cur = left;
            while let Expr::Binary {
                op: BinOp::Add,
                left: l,
                right: r,
                ..
            } = cur
            {
                parts.push(r.as_ref());
                cur = l.as_ref();
            }
            parts.push(cur);
            parts.reverse();
            parts.push(right);

            if parts.len() >= 3
                && parts.len() <= 16
                && (matches!(parts[0], Expr::String(_)) || matches!(parts[1], Expr::String(_)))
            {
                let is_pure_prim = |e: &Expr| {
                    matches!(
                        e,
                        Expr::String(_) | Expr::Number(_) | Expr::Bool(_) | Expr::Null
                    )
                };
                // Only fuse when every operand after the first non-literal operand
                // is a pure primitive literal, so no identifier/getter/TDZ/unknown
                // name is read before an earlier operand's ToPrimitive runs.
                let mut eligible = true;
                for i in 0..parts.len() - 1 {
                    if !is_pure_prim(parts[i]) && !parts[i + 1..].iter().all(|p| is_pure_prim(p)) {
                        eligible = false;
                        break;
                    }
                }
                if eligible {
                    let count_u16 = parts.len() as u16;
                    return self.with_saved_regs(|this| {
                        let base = this.alloc_temp()?;
                        for _ in 1..count_u16 {
                            this.alloc_temp()?;
                        }
                        for (slot, part) in parts.iter().enumerate() {
                            this.compile_expr(part, base + slot as u16)?;
                        }
                        this.cur_mut()?.record_offset(bin_offset);
                        this.cur_mut()?.emit(OpCode::ConcatN {
                            dst,
                            base,
                            count: count_u16,
                            is_template: false,
                        });
                        Ok(())
                    });
                }
            }
        }

        let saved_regs = self.cur()?.next_reg;
        let a = self.alloc_temp()?;
        let b = self.alloc_temp()?;
        self.compile_expr(left, a)?;
        self.compile_expr(right, b)?;
        self.cur_mut()?.record_offset(bin_offset);
        self.cur_mut()?.emit(Self::binary_opcode(op, dst, a, b));
        self.cur_mut()?.restore_regs(saved_regs);
        Ok(())
    }

    fn binary_opcode(op: BinOp, dst: u16, a: u16, b: u16) -> OpCode {
        match op {
            BinOp::Add => OpCode::Add { dst, a, b },
            BinOp::Sub => OpCode::Sub { dst, a, b },
            BinOp::Mul => OpCode::Mul { dst, a, b },
            BinOp::Div => OpCode::Div { dst, a, b },
            BinOp::Mod => OpCode::Mod { dst, a, b },
            BinOp::Pow => OpCode::Pow { dst, a, b },
            BinOp::BitAnd => OpCode::BitAnd { dst, a, b },
            BinOp::BitOr => OpCode::BitOr { dst, a, b },
            BinOp::BitXor => OpCode::BitXor { dst, a, b },
            BinOp::Shl => OpCode::Shl { dst, a, b },
            BinOp::Shr => OpCode::Shr { dst, a, b },
            BinOp::UShr => OpCode::UShr { dst, a, b },
            BinOp::EqEq => OpCode::EqEq { dst, a, b },
            BinOp::BangEq => OpCode::BangEq { dst, a, b },
            BinOp::StrictEq => OpCode::StrictEq { dst, a, b },
            BinOp::StrictNe => OpCode::StrictNe { dst, a, b },
            BinOp::Lt => OpCode::Lt { dst, a, b },
            BinOp::LtEq => OpCode::LtEq { dst, a, b },
            BinOp::Gt => OpCode::Gt { dst, a, b },
            BinOp::GtEq => OpCode::GtEq { dst, a, b },
            BinOp::In => OpCode::In { dst, a, b },
            BinOp::Instanceof => OpCode::Instanceof { dst, a, b },
            BinOp::And | BinOp::Or | BinOp::Nullish => OpCode::Nop,
        }
    }

    fn compile_simple_assign(
        &mut self,
        target: &Expr,
        value: &Expr,
        assign_offset: u32,
        dst: u16,
    ) -> EcmaResult<()> {
        // ECMA-262 13.15.2: evaluate LeftHandSideExpression reference (object / key)
        // before evaluating AssignmentExpression (RHS).
        match target {
            Expr::Ident(id) => {
                let name = self.names.resolve(*id).to_owned();
                if let Some(max_depth) = self.with_check_depth(&name) {
                    let saved_regs = self.cur()?.next_reg;
                    let hit_reg = self.alloc_temp()?;
                    let obj_reg = self.alloc_temp()?;
                    let name_idx = self.cur_mut()?.add_string_const(&name)?;
                    self.emit_has_with(hit_reg, name_idx, obj_reg, max_depth)?;
                    self.compile_expr_named(value, dst, &name)?;
                    let j_miss = self.cur_mut()?.emit(OpCode::JumpIfFalse {
                        cond: hit_reg,
                        target: 0,
                    });
                    self.cur_mut()?.record_offset(assign_offset);
                    self.emit_with_set(obj_reg, name_idx, dst, &name)?;
                    let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
                    let miss_pc = self.cur()?.code.len() as u32;
                    self.cur_mut()?.patch_jump(j_miss, miss_pc);
                    self.cur_mut()?.record_offset(assign_offset);
                    self.emit_assign_ident_lexical(&name, dst)?;
                    let end_pc = self.cur()?.code.len() as u32;
                    self.cur_mut()?.patch_jump(j_end, end_pc);
                    self.cur_mut()?.restore_regs(saved_regs);
                    return Ok(());
                }
                self.compile_expr_named(value, dst, &name)?;
                self.cur_mut()?.record_offset(assign_offset);
                self.emit_assign_ident(&name, dst)
            }
            Expr::Member {
                object,
                property,
                offset,
                ..
            } => {
                let rec_off = if assign_offset != u32::MAX {
                    assign_offset
                } else {
                    *offset
                };
                let prop = self.names.resolve(*property).to_owned();
                let saved_regs = self.cur()?.next_reg;
                if matches!(object.as_ref(), Expr::Super)
                    && let Some(super_ctx) = self.cur()?.super_ctx.clone()
                {
                    let this_reg = self.alloc_temp()?;
                    self.emit_load_this(this_reg)?;
                    let base_reg = self.alloc_temp()?;
                    self.emit_super_base(&super_ctx, base_reg)?;
                    let key_reg = self.alloc_temp()?;
                    let name_idx = self.cur_mut()?.add_string_const(&prop)?;
                    self.cur_mut()?.emit(OpCode::LoadConst {
                        dst: key_reg,
                        idx: name_idx,
                    });
                    self.compile_expr(value, dst)?;
                    self.cur_mut()?.record_offset(rec_off);
                    self.emit_super_set(base_reg, key_reg, this_reg, dst)?;
                    self.cur_mut()?.restore_regs(saved_regs);
                    return Ok(());
                }
                let obj_reg = self.alloc_temp()?;
                self.compile_expr(object, obj_reg)?;
                self.compile_expr(value, dst)?;
                if !prop.starts_with('#')
                    && matches!(value, Expr::Function(f) if f.name.is_none())
                    && let Some(proto) = self.finished.last_mut()
                    && proto.display_name.is_none()
                {
                    let disp = match object.as_ref() {
                        Expr::Ident(base) => Some(format!("{}.{prop}", self.names.resolve(*base))),
                        Expr::Member {
                            object: base,
                            property: p,
                            ..
                        } if *p == crate::name::NameId::PROTOTYPE => match base.as_ref() {
                            Expr::Ident(ctor) => {
                                Some(format!("{}.{prop}", self.names.resolve(*ctor)))
                            }
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some(d) = disp {
                        proto.display_name = Some(d);
                    }
                }
                if prop.starts_with('#') {
                    self.cur_mut()?.record_offset(rec_off);
                    self.emit_set_private(obj_reg, &prop, dst)?;
                } else {
                    let name_idx = self.cur_mut()?.add_string_const(&prop)?;
                    let ic_idx = self.cur_mut()?.add_ic()?;
                    self.cur_mut()?.record_offset(rec_off);
                    self.cur_mut()?.emit(OpCode::SetPropIc {
                        obj: obj_reg,
                        name_idx,
                        val: dst,
                        ic_idx,
                    });
                }
                self.cur_mut()?.restore_regs(saved_regs);
                Ok(())
            }
            Expr::Index {
                object,
                index,
                offset,
                ..
            } => {
                let rec_off = if assign_offset != u32::MAX {
                    assign_offset
                } else {
                    *offset
                };
                let saved_regs = self.cur()?.next_reg;
                if matches!(object.as_ref(), Expr::Super)
                    && let Some(super_ctx) = self.cur()?.super_ctx.clone()
                {
                    let this_reg = self.alloc_temp()?;
                    self.emit_load_this(this_reg)?;
                    let base_reg = self.alloc_temp()?;
                    self.emit_super_base(&super_ctx, base_reg)?;
                    let key_reg = self.alloc_temp()?;
                    self.compile_expr(index, key_reg)?;
                    if !matches!(
                        &**index,
                        Expr::Number(_)
                            | Expr::BigInt(_)
                            | Expr::String(_)
                            | Expr::Bool(_)
                            | Expr::Null
                    ) {
                        let dummy = self.alloc_temp()?;
                        self.cur_mut()?.emit(OpCode::LoadBool {
                            dst: dummy,
                            val: false,
                        });
                        self.cur_mut()?.record_offset(rec_off);
                        self.cur_mut()?.emit(OpCode::PrepareIndexKey {
                            obj: dummy,
                            key: key_reg,
                        });
                    }
                    self.compile_expr(value, dst)?;
                    self.cur_mut()?.record_offset(rec_off);
                    self.emit_super_set(base_reg, key_reg, this_reg, dst)?;
                    self.cur_mut()?.restore_regs(saved_regs);
                    return Ok(());
                }
                let obj_reg = self.alloc_temp()?;
                let key_reg = self.alloc_temp()?;
                self.compile_expr(object, obj_reg)?;
                self.compile_expr(index, key_reg)?;
                self.compile_expr(value, dst)?;
                self.cur_mut()?.record_offset(rec_off);
                self.cur_mut()?.emit(OpCode::SetIndex {
                    obj: obj_reg,
                    key: key_reg,
                    val: dst,
                });
                self.cur_mut()?.restore_regs(saved_regs);
                Ok(())
            }
            Expr::Array(elems) => {
                self.compile_expr(value, dst)?;
                self.emit_assign_array_target(elems, dst)
            }
            Expr::Object(props) => {
                self.compile_expr(value, dst)?;
                self.emit_assign_object_target(props, dst)
            }
            Expr::Call { .. } => self.emit_call_assign_target(target),
            _ => Err(EcmaError::SyntaxError("Invalid assignment target".into())),
        }
    }

    /// Emits a call used as an assignment target (`f() = 1`, `f()++`). Sloppy code
    /// makes the call, then throws a `ReferenceError` before anything else runs.
    fn emit_call_assign_target(&mut self, call: &Expr) -> EcmaResult<()> {
        self.with_saved_regs(|c| {
            let tmp = c.alloc_temp()?;
            c.compile_expr(call, tmp)?;
            c.emit_throw_ref_error("Invalid left-hand side in assignment")
        })
    }

    fn emit_assign_array_target(&mut self, elems: &[ArrayElem], arr_reg: u16) -> EcmaResult<()> {
        let saved_regs = self.cur()?.next_reg;
        let iter_reg = self.alloc_temp()?;
        self.cur_mut()?.emit(OpCode::GetIterator {
            dst: iter_reg,
            src: arr_reg,
            is_async: false,
        });
        let done_reg = self.alloc_temp()?;
        self.cur_mut()?.emit(OpCode::LoadBool {
            dst: done_reg,
            val: false,
        });
        let undef_reg = self.alloc_temp()?;
        self.cur_mut()?.emit(OpCode::LoadUndef { dst: undef_reg });
        let step_reg = self.alloc_temp()?;
        let step_done_reg = self.alloc_temp()?;
        let elem_reg = self.alloc_temp()?;
        let catch_reg = self.alloc_temp()?;
        let done_name = self.cur_mut()?.add_string_const("done")?;
        let done_ic = self.cur_mut()?.add_ic()?;
        let val_name = self.cur_mut()?.add_string_const("value")?;
        let val_ic = self.cur_mut()?.add_ic()?;

        let push_idx = self.cur_mut()?.emit(OpCode::PushTry {
            catch_target: u32::MAX,
            catch_reg,
            finally_target: u32::MAX,
        });
        let elem_base = self.cur()?.next_reg;

        let mut has_rest = false;
        for elem in elems {
            match elem {
                ArrayElem::Spread(target, _) => {
                    has_rest = true;
                    let pre_member = match target {
                        Expr::Member {
                            object, property, ..
                        } => {
                            let obj_reg = self.alloc_temp()?;
                            self.compile_expr(object, obj_reg)?;
                            Some((obj_reg, self.names.resolve(*property).to_owned()))
                        }
                        _ => None,
                    };
                    let pre_index = match target {
                        Expr::Index { object, index, .. } => {
                            let obj_reg = self.alloc_temp()?;
                            let key_reg = self.alloc_temp()?;
                            self.compile_expr(object, obj_reg)?;
                            self.compile_expr(index, key_reg)?;
                            Some((obj_reg, key_reg))
                        }
                        _ => None,
                    };
                    let rest_reg = self.alloc_temp()?;
                    self.cur_mut()?.emit(OpCode::NewArray {
                        dst: rest_reg,
                        start: 0,
                        count: 0,
                    });
                    let j_skip = self.cur_mut()?.emit(OpCode::JumpIfTrue {
                        cond: done_reg,
                        target: 0,
                    });
                    let loop_start = self.cur()?.code.len() as u32;
                    self.cur_mut()?.emit(OpCode::LoadBool {
                        dst: done_reg,
                        val: true,
                    });
                    self.cur_mut()?.emit(OpCode::IteratorNext {
                        dst: step_reg,
                        iter: iter_reg,
                        val: undef_reg,
                    });
                    self.cur_mut()?.emit(OpCode::GetPropIc {
                        dst: step_done_reg,
                        obj: step_reg,
                        name_idx: done_name,
                        ic_idx: done_ic,
                    });
                    let j_done = self.cur_mut()?.emit(OpCode::JumpIfTrue {
                        cond: step_done_reg,
                        target: 0,
                    });
                    self.cur_mut()?.emit(OpCode::GetPropIc {
                        dst: elem_reg,
                        obj: step_reg,
                        name_idx: val_name,
                        ic_idx: val_ic,
                    });
                    self.cur_mut()?.emit(OpCode::LoadBool {
                        dst: done_reg,
                        val: false,
                    });
                    self.cur_mut()?.emit(OpCode::ArrayPush {
                        arr: rest_reg,
                        val: elem_reg,
                    });
                    self.cur_mut()?
                        .emit(OpCode::LoopBack { target: loop_start });
                    let rest_done = self.cur()?.code.len() as u32;
                    self.cur_mut()?.patch_jump(j_skip, rest_done);
                    self.cur_mut()?.patch_jump(j_done, rest_done);
                    if let Some((obj_reg, property)) = pre_member {
                        if property.starts_with('#') {
                            self.emit_set_private(obj_reg, &property, rest_reg)?;
                        } else {
                            let name_idx = self.cur_mut()?.add_string_const(&property)?;
                            let ic_idx = self.cur_mut()?.add_ic()?;
                            self.cur_mut()?.emit(OpCode::SetPropIc {
                                obj: obj_reg,
                                name_idx,
                                val: rest_reg,
                                ic_idx,
                            });
                        }
                    } else if let Some((obj_reg, key_reg)) = pre_index {
                        self.cur_mut()?.emit(OpCode::SetIndex {
                            obj: obj_reg,
                            key: key_reg,
                            val: rest_reg,
                        });
                    } else {
                        self.emit_write_target(target, rest_reg)?;
                    }
                    self.cur_mut()?.restore_regs(elem_base);
                    break;
                }
                ArrayElem::Hole => {
                    let j_skip = self.cur_mut()?.emit(OpCode::JumpIfTrue {
                        cond: done_reg,
                        target: 0,
                    });
                    self.cur_mut()?.emit(OpCode::LoadBool {
                        dst: done_reg,
                        val: true,
                    });
                    self.cur_mut()?.emit(OpCode::IteratorNext {
                        dst: step_reg,
                        iter: iter_reg,
                        val: undef_reg,
                    });
                    self.cur_mut()?.emit(OpCode::GetPropIc {
                        dst: step_done_reg,
                        obj: step_reg,
                        name_idx: done_name,
                        ic_idx: done_ic,
                    });
                    let j_done = self.cur_mut()?.emit(OpCode::JumpIfTrue {
                        cond: step_done_reg,
                        target: 0,
                    });
                    self.cur_mut()?.emit(OpCode::LoadBool {
                        dst: done_reg,
                        val: false,
                    });
                    let end = self.cur()?.code.len() as u32;
                    self.cur_mut()?.patch_jump(j_skip, end);
                    self.cur_mut()?.patch_jump(j_done, end);
                }
                ArrayElem::Value(expr) => {
                    let (target_expr, default_opt) = match expr {
                        Expr::Assign {
                            op: AssignOp::Assign,
                            target,
                            value: default,
                            ..
                        } => (target.as_ref(), Some(default.as_ref())),
                        other => (other, None),
                    };
                    let pre_member = match target_expr {
                        Expr::Member {
                            object, property, ..
                        } => {
                            let obj_reg = self.alloc_temp()?;
                            self.compile_expr(object, obj_reg)?;
                            Some((obj_reg, self.names.resolve(*property).to_owned()))
                        }
                        _ => None,
                    };
                    let pre_index = match target_expr {
                        Expr::Index { object, index, .. } => {
                            let obj_reg = self.alloc_temp()?;
                            let key_reg = self.alloc_temp()?;
                            self.compile_expr(object, obj_reg)?;
                            self.compile_expr(index, key_reg)?;
                            Some((obj_reg, key_reg))
                        }
                        _ => None,
                    };
                    self.cur_mut()?.emit(OpCode::LoadUndef { dst: elem_reg });
                    let j_skip = self.cur_mut()?.emit(OpCode::JumpIfTrue {
                        cond: done_reg,
                        target: 0,
                    });
                    self.cur_mut()?.emit(OpCode::LoadBool {
                        dst: done_reg,
                        val: true,
                    });
                    self.cur_mut()?.emit(OpCode::IteratorNext {
                        dst: step_reg,
                        iter: iter_reg,
                        val: undef_reg,
                    });
                    self.cur_mut()?.emit(OpCode::GetPropIc {
                        dst: step_done_reg,
                        obj: step_reg,
                        name_idx: done_name,
                        ic_idx: done_ic,
                    });
                    let j_done = self.cur_mut()?.emit(OpCode::JumpIfTrue {
                        cond: step_done_reg,
                        target: 0,
                    });
                    self.cur_mut()?.emit(OpCode::GetPropIc {
                        dst: elem_reg,
                        obj: step_reg,
                        name_idx: val_name,
                        ic_idx: val_ic,
                    });
                    self.cur_mut()?.emit(OpCode::LoadBool {
                        dst: done_reg,
                        val: false,
                    });
                    let step_end = self.cur()?.code.len() as u32;
                    self.cur_mut()?.patch_jump(j_skip, step_end);
                    self.cur_mut()?.patch_jump(j_done, step_end);
                    if let Some(default) = default_opt {
                        let inferred = if let Expr::Ident(id) = target_expr {
                            Some(self.names.resolve(*id).to_owned())
                        } else {
                            None
                        };
                        self.emit_default_if_undef_named(elem_reg, default, inferred.as_deref())?;
                    }
                    if let Some((obj_reg, property)) = pre_member {
                        if property.starts_with('#') {
                            self.emit_set_private(obj_reg, &property, elem_reg)?;
                        } else {
                            let name_idx = self.cur_mut()?.add_string_const(&property)?;
                            let ic_idx = self.cur_mut()?.add_ic()?;
                            self.cur_mut()?.emit(OpCode::SetPropIc {
                                obj: obj_reg,
                                name_idx,
                                val: elem_reg,
                                ic_idx,
                            });
                        }
                    } else if let Some((obj_reg, key_reg)) = pre_index {
                        self.cur_mut()?.emit(OpCode::SetIndex {
                            obj: obj_reg,
                            key: key_reg,
                            val: elem_reg,
                        });
                    } else {
                        self.emit_write_target(target_expr, elem_reg)?;
                    }
                    self.cur_mut()?.restore_regs(elem_base);
                }
            }
        }

        self.emit_array_iter_close_handlers(
            push_idx, iter_reg, done_reg, step_reg, catch_reg, has_rest,
        )?;
        self.cur_mut()?.restore_regs(saved_regs);
        Ok(())
    }

    /// Emits `IteratorClose` with object-result validation when `done_reg` is false.
    pub(super) fn emit_iter_close_checked(
        &mut self,
        iter_reg: u16,
        done_reg: u16,
        step_reg: u16,
        ret_name: u16,
    ) -> EcmaResult<()> {
        let saved = self.cur()?.next_reg;
        let j_already_done = self.cur_mut()?.emit(OpCode::JumpIfTrue {
            cond: done_reg,
            target: 0,
        });
        let ret_reg = self.alloc_temp()?;
        let ret_ic = self.cur_mut()?.add_ic()?;
        self.cur_mut()?.emit(OpCode::GetPropIc {
            dst: ret_reg,
            obj: iter_reg,
            name_idx: ret_name,
            ic_idx: ret_ic,
        });
        let j_no_return = self.cur_mut()?.emit(OpCode::JumpIfNullish {
            val: ret_reg,
            target: 0,
        });
        let call_ic_idx = self.cur_mut()?.alloc_call_ic();
        self.cur_mut()?.emit(OpCode::CallMethod {
            dst: step_reg,
            this_reg: iter_reg,
            callee: ret_reg,
            base: 0,
            argc: 0,
            call_ic_idx,
        });
        if self.cur()?.for_await_iters.contains(&iter_reg) {
            self.cur_mut()?.emit(OpCode::Await {
                dst: step_reg,
                src: step_reg,
            });
        }
        let j_ret_nullish = self.cur_mut()?.emit(OpCode::JumpIfNullish {
            val: step_reg,
            target: 0,
        });
        let typeof_reg = self.alloc_temp()?;
        self.cur_mut()?.emit(OpCode::Typeof {
            dst: typeof_reg,
            src: step_reg,
        });
        let type_str_reg = self.alloc_temp()?;
        let obj_str_idx = self.cur_mut()?.add_string_const("object")?;
        self.cur_mut()?.emit(OpCode::LoadConst {
            dst: type_str_reg,
            idx: obj_str_idx,
        });
        let is_type_reg = self.alloc_temp()?;
        self.cur_mut()?.emit(OpCode::StrictEq {
            dst: is_type_reg,
            a: typeof_reg,
            b: type_str_reg,
        });
        let j_is_obj = self.cur_mut()?.emit(OpCode::JumpIfTrue {
            cond: is_type_reg,
            target: 0,
        });
        let fn_str_idx = self.cur_mut()?.add_string_const("function")?;
        self.cur_mut()?.emit(OpCode::LoadConst {
            dst: type_str_reg,
            idx: fn_str_idx,
        });
        self.cur_mut()?.emit(OpCode::StrictEq {
            dst: is_type_reg,
            a: typeof_reg,
            b: type_str_reg,
        });
        let j_is_fn = self.cur_mut()?.emit(OpCode::JumpIfTrue {
            cond: is_type_reg,
            target: 0,
        });
        let not_obj_pc = self.cur()?.code.len() as u32;
        self.cur_mut()?.patch_jump(j_ret_nullish, not_obj_pc);
        let msg_idx = self
            .cur_mut()?
            .add_string_const("Iterator result is not an object")?;
        self.cur_mut()?.emit(OpCode::ThrowTypeError { msg_idx });
        let close_end = self.cur()?.code.len() as u32;
        self.cur_mut()?.patch_jump(j_is_obj, close_end);
        self.cur_mut()?.patch_jump(j_is_fn, close_end);
        self.cur_mut()?.patch_jump(j_already_done, close_end);
        self.cur_mut()?.patch_jump(j_no_return, close_end);
        self.cur_mut()?.restore_regs(saved);
        Ok(())
    }

    /// Emits normal, abrupt-throw, and generator-return (`finally`) close
    /// handlers for an array destructuring iterator guarded by `push_idx`.
    pub(super) fn emit_array_iter_close_handlers(
        &mut self,
        push_idx: usize,
        iter_reg: u16,
        done_reg: u16,
        step_reg: u16,
        catch_reg: u16,
        has_rest: bool,
    ) -> EcmaResult<()> {
        let ret_name = self.cur_mut()?.add_string_const("return")?;

        // Normal exit from the elements loop.
        self.cur_mut()?.emit(OpCode::PopTry);
        if !has_rest {
            self.emit_iter_close_checked(iter_reg, done_reg, step_reg, ret_name)?;
        }
        let j_after_all = self.cur_mut()?.emit(OpCode::Jump { target: 0 });

        // Abrupt throw exit: pop the finally handler pushed by handle_exception,
        // close iterator if not done (swallowing errors so original throw wins),
        // then rethrow.
        let catch_target = self.cur()?.code.len() as u32;
        if let Some(OpCode::PushTry {
            catch_target: ct, ..
        }) = self.cur_mut()?.code.get_mut(push_idx)
        {
            *ct = catch_target;
        }
        self.cur_mut()?.emit(OpCode::PopTry);
        let j_rethrow_done = self.cur_mut()?.emit(OpCode::JumpIfTrue {
            cond: done_reg,
            target: 0,
        });
        let ret_reg = self.alloc_temp()?;
        let ret_ic = self.cur_mut()?.add_ic()?;
        let ignore_reg = self.alloc_temp()?;
        let inner_push = self.cur_mut()?.emit(OpCode::PushTry {
            catch_target: u32::MAX,
            catch_reg: ignore_reg,
            finally_target: u32::MAX,
        });
        self.cur_mut()?.emit(OpCode::GetPropIc {
            dst: ret_reg,
            obj: iter_reg,
            name_idx: ret_name,
            ic_idx: ret_ic,
        });
        let j_no_return_abrupt = self.cur_mut()?.emit(OpCode::JumpIfNullish {
            val: ret_reg,
            target: 0,
        });
        let abrupt_call_ic = self.cur_mut()?.alloc_call_ic();
        self.cur_mut()?.emit(OpCode::CallMethod {
            dst: ignore_reg,
            this_reg: iter_reg,
            callee: ret_reg,
            base: 0,
            argc: 0,
            call_ic_idx: abrupt_call_ic,
        });
        let inner_done = self.cur()?.code.len() as u32;
        self.cur_mut()?.patch_jump(j_no_return_abrupt, inner_done);
        self.cur_mut()?.emit(OpCode::PopTry);
        let rethrow_pc = self.cur()?.code.len() as u32;
        if let Some(OpCode::PushTry {
            catch_target: ct, ..
        }) = self.cur_mut()?.code.get_mut(inner_push)
        {
            *ct = rethrow_pc;
        }
        self.cur_mut()?.patch_jump(j_rethrow_done, rethrow_pc);
        self.cur_mut()?.emit(OpCode::Throw { src: catch_reg });

        // Generator `return()` exit (`GEN_RETURN_SENTINEL`): close iterator if
        // not done; any error from `return` getter, call, or non-object result
        // overrides the return completion per ES2024 7.4.6.
        let finally_target = self.cur()?.code.len() as u32;
        if let Some(OpCode::PushTry {
            finally_target: ft, ..
        }) = self.cur_mut()?.code.get_mut(push_idx)
        {
            *ft = finally_target;
        }
        self.emit_iter_close_checked(iter_reg, done_reg, step_reg, ret_name)?;
        self.cur_mut()?.emit(OpCode::EndFinally { finally_target });

        let after_all = self.cur()?.code.len() as u32;
        self.cur_mut()?.patch_jump(j_after_all, after_all);
        Ok(())
    }

    fn emit_assign_object_target(&mut self, props: &[ObjectProp], obj_reg: u16) -> EcmaResult<()> {
        let j_nullish = self.cur_mut()?.emit(OpCode::JumpIfNullish {
            val: obj_reg,
            target: 0,
        });
        let j_ok = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
        let err_pc = self.cur()?.code.len() as u32;
        self.cur_mut()?.patch_jump(j_nullish, err_pc);
        let msg_idx = self
            .cur_mut()?
            .add_string_const("Cannot destructure null or undefined")?;
        self.cur_mut()?.emit(OpCode::ThrowTypeError { msg_idx });
        let ok_pc = self.cur()?.code.len() as u32;
        self.cur_mut()?.patch_jump(j_ok, ok_pc);

        let saved_regs = self.cur()?.next_reg;
        let has_rest = props.iter().any(|p| matches!(p, ObjectProp::Spread(_)));
        let exclude_arr = if has_rest {
            let arr = self.alloc_temp()?;
            self.cur_mut()?.emit(OpCode::NewArray {
                dst: arr,
                start: 0,
                count: 0,
            });
            Some(arr)
        } else {
            None
        };
        let prop_base = self.cur()?.next_reg;
        for prop in props {
            match prop {
                ObjectProp::KeyValue {
                    key,
                    value,
                    computed,
                    ..
                } => {
                    let val_reg = self.alloc_temp()?;
                    if !computed && let Expr::String(name) = key {
                        let name_idx = self.cur_mut()?.add_string_const(name)?;
                        let ic_idx = self.cur_mut()?.add_ic()?;
                        self.cur_mut()?.emit(OpCode::GetPropIc {
                            dst: val_reg,
                            obj: obj_reg,
                            name_idx,
                            ic_idx,
                        });
                        if let Some(arr) = exclude_arr {
                            let k_reg = self.alloc_temp()?;
                            self.cur_mut()?.emit(OpCode::LoadConst {
                                dst: k_reg,
                                idx: name_idx,
                            });
                            self.cur_mut()?.emit(OpCode::ArrayPush { arr, val: k_reg });
                        }
                    } else {
                        let key_reg = self.alloc_temp()?;
                        self.compile_expr(key, key_reg)?;
                        self.cur_mut()?.emit(OpCode::GetIndex {
                            dst: val_reg,
                            obj: obj_reg,
                            key: key_reg,
                        });
                        if let Some(arr) = exclude_arr {
                            self.cur_mut()?
                                .emit(OpCode::ArrayPush { arr, val: key_reg });
                        }
                    }
                    if let Expr::Assign {
                        op: AssignOp::Assign,
                        target,
                        value: default,
                        ..
                    } = value
                    {
                        let inferred = if let Expr::Ident(id) = target.as_ref() {
                            Some(self.names.resolve(*id).to_owned())
                        } else {
                            None
                        };
                        self.emit_default_if_undef_named(val_reg, default, inferred.as_deref())?;
                        self.emit_write_target(target, val_reg)?;
                    } else {
                        self.emit_write_target(value, val_reg)?;
                    }
                    self.cur_mut()?.restore_regs(prop_base);
                }
                ObjectProp::Spread(target) => {
                    let rest_reg = self.alloc_temp()?;
                    let excl = exclude_arr.unwrap_or(0);
                    self.cur_mut()?.emit(OpCode::ObjectRest {
                        dst: rest_reg,
                        src: obj_reg,
                        exclude_arr: excl,
                    });
                    self.emit_write_target(target, rest_reg)?;
                    self.cur_mut()?.restore_regs(prop_base);
                }
                ObjectProp::Accessor { .. } => {
                    return Err(EcmaError::SyntaxError("Invalid assignment target".into()));
                }
            }
        }
        self.cur_mut()?.restore_regs(saved_regs);
        Ok(())
    }

    fn emit_logical_assign_skip(
        &mut self,
        op: AssignOp,
        cond_reg: u16,
    ) -> EcmaResult<Option<usize>> {
        match op {
            AssignOp::And => Ok(Some(self.cur_mut()?.emit(OpCode::JumpIfFalse {
                cond: cond_reg,
                target: 0,
            }))),
            AssignOp::Or => Ok(Some(self.cur_mut()?.emit(OpCode::JumpIfTrue {
                cond: cond_reg,
                target: 0,
            }))),
            AssignOp::Nullish => {
                let j_null = self.cur_mut()?.emit(OpCode::JumpIfNullish {
                    val: cond_reg,
                    target: 0,
                });
                let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
                let rhs_start = self.cur()?.code.len() as u32;
                self.cur_mut()?.patch_jump(j_null, rhs_start);
                Ok(Some(j_end))
            }
            AssignOp::Assign
            | AssignOp::Add
            | AssignOp::Sub
            | AssignOp::Mul
            | AssignOp::Div
            | AssignOp::Mod
            | AssignOp::Pow
            | AssignOp::BitAnd
            | AssignOp::BitOr
            | AssignOp::BitXor
            | AssignOp::Shl
            | AssignOp::Shr
            | AssignOp::UShr => Ok(None),
        }
    }

    fn compound_assign_op(op: AssignOp, dst: u16, old: u16, rhs: u16) -> OpCode {
        match op {
            AssignOp::Add => OpCode::Add {
                dst,
                a: old,
                b: rhs,
            },
            AssignOp::Sub => OpCode::Sub {
                dst,
                a: old,
                b: rhs,
            },
            AssignOp::Mul => OpCode::Mul {
                dst,
                a: old,
                b: rhs,
            },
            AssignOp::Div => OpCode::Div {
                dst,
                a: old,
                b: rhs,
            },
            AssignOp::Mod => OpCode::Mod {
                dst,
                a: old,
                b: rhs,
            },
            AssignOp::Pow => OpCode::Pow {
                dst,
                a: old,
                b: rhs,
            },
            AssignOp::BitAnd => OpCode::BitAnd {
                dst,
                a: old,
                b: rhs,
            },
            AssignOp::BitOr => OpCode::BitOr {
                dst,
                a: old,
                b: rhs,
            },
            AssignOp::BitXor => OpCode::BitXor {
                dst,
                a: old,
                b: rhs,
            },
            AssignOp::Shl => OpCode::Shl {
                dst,
                a: old,
                b: rhs,
            },
            AssignOp::Shr => OpCode::Shr {
                dst,
                a: old,
                b: rhs,
            },
            AssignOp::UShr => OpCode::UShr {
                dst,
                a: old,
                b: rhs,
            },
            AssignOp::And | AssignOp::Or | AssignOp::Nullish | AssignOp::Assign => {
                OpCode::Move { dst, src: rhs }
            }
        }
    }

    fn compile_assign(
        &mut self,
        op: AssignOp,
        target: &Expr,
        value: &Expr,
        assign_offset: u32,
        dst: u16,
    ) -> EcmaResult<()> {
        if op == AssignOp::Assign {
            return self.compile_simple_assign(target, value, assign_offset, dst);
        }

        let is_logical = matches!(op, AssignOp::And | AssignOp::Or | AssignOp::Nullish);

        // ECMA-262 13.15.2: evaluate reference base (and key + ToPropertyKey)
        // exactly once before reading, evaluating RHS, and writing back.
        match target {
            Expr::Call { .. } if !is_logical => return self.emit_call_assign_target(target),
            Expr::Ident(id)
                if let Some(max_depth) = self.with_check_depth(self.names.resolve(*id)) =>
            {
                let name = self.names.resolve(*id).to_owned();
                let saved_regs = self.cur()?.next_reg;
                let hit_reg = self.alloc_temp()?;
                let obj_reg = self.alloc_temp()?;
                let name_idx = self.cur_mut()?.add_string_const(&name)?;
                self.emit_has_with(hit_reg, name_idx, obj_reg, max_depth)?;
                let j_miss = self.cur_mut()?.emit(OpCode::JumpIfFalse {
                    cond: hit_reg,
                    target: 0,
                });
                if is_logical {
                    self.emit_with_get(dst, obj_reg, name_idx, &name)?;
                    if let Some(j_skip) = self.emit_logical_assign_skip(op, dst)? {
                        self.compile_expr_named(value, dst, &name)?;
                        self.emit_with_set(obj_reg, name_idx, dst, &name)?;
                        let end_hit = self.cur()?.code.len() as u32;
                        self.cur_mut()?.patch_jump(j_skip, end_hit);
                    }
                } else {
                    let old = self.alloc_temp()?;
                    self.emit_with_get(old, obj_reg, name_idx, &name)?;
                    let rhs = self.alloc_temp()?;
                    self.compile_expr(value, rhs)?;
                    let inst = Self::compound_assign_op(op, dst, old, rhs);
                    self.cur_mut()?.emit(inst);
                    self.emit_with_set(obj_reg, name_idx, dst, &name)?;
                }
                let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
                let miss_pc = self.cur()?.code.len() as u32;
                self.cur_mut()?.patch_jump(j_miss, miss_pc);
                if is_logical {
                    self.emit_read_ident_lexical(&name, dst)?;
                    if let Some(j_skip) = self.emit_logical_assign_skip(op, dst)? {
                        self.compile_expr_named(value, dst, &name)?;
                        self.emit_assign_ident_lexical(&name, dst)?;
                        let end_miss = self.cur()?.code.len() as u32;
                        self.cur_mut()?.patch_jump(j_skip, end_miss);
                    }
                } else {
                    let old = self.alloc_temp()?;
                    self.emit_read_ident_lexical(&name, old)?;
                    let rhs = self.alloc_temp()?;
                    self.compile_expr(value, rhs)?;
                    let inst = Self::compound_assign_op(op, dst, old, rhs);
                    self.cur_mut()?.emit(inst);
                    self.emit_assign_ident_lexical(&name, dst)?;
                }
                let end_pc = self.cur()?.code.len() as u32;
                self.cur_mut()?.patch_jump(j_end, end_pc);
                self.cur_mut()?.restore_regs(saved_regs);
                return Ok(());
            }
            Expr::Member {
                object,
                property,
                offset,
                ..
            } => {
                let prop = self.names.resolve(*property).to_owned();
                let saved_regs = self.cur()?.next_reg;
                if matches!(object.as_ref(), Expr::Super)
                    && let Some(super_ctx) = self.cur()?.super_ctx.clone()
                {
                    let this_reg = self.alloc_temp()?;
                    self.emit_load_this(this_reg)?;
                    let base_reg = self.alloc_temp()?;
                    self.emit_super_base(&super_ctx, base_reg)?;
                    let key_reg = self.alloc_temp()?;
                    let name_idx = self.cur_mut()?.add_string_const(&prop)?;
                    self.cur_mut()?.emit(OpCode::LoadConst {
                        dst: key_reg,
                        idx: name_idx,
                    });
                    if is_logical {
                        self.cur_mut()?.record_offset(*offset);
                        self.emit_super_get_from_base(base_reg, key_reg, this_reg, dst)?;
                        if let Some(j_skip) = self.emit_logical_assign_skip(op, dst)? {
                            self.compile_expr(value, dst)?;
                            self.cur_mut()?.record_offset(*offset);
                            self.emit_super_set(base_reg, key_reg, this_reg, dst)?;
                            let end = self.cur()?.code.len() as u32;
                            self.cur_mut()?.patch_jump(j_skip, end);
                        }
                    } else {
                        let old = self.alloc_temp()?;
                        self.cur_mut()?.record_offset(*offset);
                        self.emit_super_get_from_base(base_reg, key_reg, this_reg, old)?;
                        let rhs = self.alloc_temp()?;
                        self.compile_expr(value, rhs)?;
                        let inst = Self::compound_assign_op(op, dst, old, rhs);
                        self.cur_mut()?.emit(inst);
                        self.cur_mut()?.record_offset(*offset);
                        self.emit_super_set(base_reg, key_reg, this_reg, dst)?;
                    }
                    self.cur_mut()?.restore_regs(saved_regs);
                    return Ok(());
                }
                let obj_reg = self.alloc_temp()?;
                self.compile_expr(object, obj_reg)?;
                let is_private = prop.starts_with('#');
                if is_logical {
                    if is_private {
                        self.cur_mut()?.record_offset(*offset);
                        self.emit_get_private(dst, obj_reg, &prop)?;
                    } else {
                        let name_idx = self.cur_mut()?.add_string_const(&prop)?;
                        let ic_idx = self.cur_mut()?.add_ic()?;
                        self.cur_mut()?.record_offset(*offset);
                        self.cur_mut()?.emit(OpCode::GetPropIc {
                            dst,
                            obj: obj_reg,
                            name_idx,
                            ic_idx,
                        });
                    }
                    if let Some(j_skip) = self.emit_logical_assign_skip(op, dst)? {
                        self.compile_expr(value, dst)?;
                        if is_private {
                            self.cur_mut()?.record_offset(*offset);
                            self.emit_set_private(obj_reg, &prop, dst)?;
                        } else {
                            let name_idx = self.cur_mut()?.add_string_const(&prop)?;
                            let ic_idx = self.cur_mut()?.add_ic()?;
                            self.cur_mut()?.record_offset(*offset);
                            self.cur_mut()?.emit(OpCode::SetPropIc {
                                obj: obj_reg,
                                name_idx,
                                val: dst,
                                ic_idx,
                            });
                        }
                        let end = self.cur()?.code.len() as u32;
                        self.cur_mut()?.patch_jump(j_skip, end);
                    }
                } else {
                    let rec_off = if assign_offset != u32::MAX {
                        assign_offset
                    } else {
                        *offset
                    };
                    let old = self.alloc_temp()?;
                    if is_private {
                        self.cur_mut()?.record_offset(rec_off);
                        self.emit_get_private(old, obj_reg, &prop)?;
                    } else {
                        let name_idx = self.cur_mut()?.add_string_const(&prop)?;
                        let ic_idx = self.cur_mut()?.add_ic()?;
                        self.cur_mut()?.record_offset(rec_off);
                        self.cur_mut()?.emit(OpCode::GetPropIc {
                            dst: old,
                            obj: obj_reg,
                            name_idx,
                            ic_idx,
                        });
                    }
                    let rhs = self.alloc_temp()?;
                    self.compile_expr(value, rhs)?;
                    let inst = Self::compound_assign_op(op, dst, old, rhs);
                    self.cur_mut()?.emit(inst);
                    if is_private {
                        self.cur_mut()?.record_offset(rec_off);
                        self.emit_set_private(obj_reg, &prop, dst)?;
                    } else {
                        let name_idx = self.cur_mut()?.add_string_const(&prop)?;
                        let ic_idx = self.cur_mut()?.add_ic()?;
                        self.cur_mut()?.record_offset(rec_off);
                        self.cur_mut()?.emit(OpCode::SetPropIc {
                            obj: obj_reg,
                            name_idx,
                            val: dst,
                            ic_idx,
                        });
                    }
                }
                self.cur_mut()?.restore_regs(saved_regs);
                return Ok(());
            }
            Expr::Index { object, index, .. } => {
                let saved_regs = self.cur()?.next_reg;
                if matches!(object.as_ref(), Expr::Super)
                    && let Some(super_ctx) = self.cur()?.super_ctx.clone()
                {
                    let this_reg = self.alloc_temp()?;
                    self.emit_load_this(this_reg)?;
                    let base_reg = self.alloc_temp()?;
                    self.emit_super_base(&super_ctx, base_reg)?;
                    let key_reg = self.alloc_temp()?;
                    self.compile_expr(index, key_reg)?;
                    if !matches!(
                        &**index,
                        Expr::Number(_)
                            | Expr::BigInt(_)
                            | Expr::String(_)
                            | Expr::Bool(_)
                            | Expr::Null
                    ) {
                        let dummy = self.alloc_temp()?;
                        self.cur_mut()?.emit(OpCode::LoadBool {
                            dst: dummy,
                            val: false,
                        });
                        self.cur_mut()?.emit(OpCode::PrepareIndexKey {
                            obj: dummy,
                            key: key_reg,
                        });
                    }
                    if is_logical {
                        self.emit_super_get_from_base(base_reg, key_reg, this_reg, dst)?;
                        if let Some(j_skip) = self.emit_logical_assign_skip(op, dst)? {
                            self.compile_expr(value, dst)?;
                            self.emit_super_set(base_reg, key_reg, this_reg, dst)?;
                            let end = self.cur()?.code.len() as u32;
                            self.cur_mut()?.patch_jump(j_skip, end);
                        }
                    } else {
                        let old = self.alloc_temp()?;
                        self.emit_super_get_from_base(base_reg, key_reg, this_reg, old)?;
                        let rhs = self.alloc_temp()?;
                        self.compile_expr(value, rhs)?;
                        let inst = Self::compound_assign_op(op, dst, old, rhs);
                        self.cur_mut()?.emit(inst);
                        self.emit_super_set(base_reg, key_reg, this_reg, dst)?;
                    }
                    self.cur_mut()?.restore_regs(saved_regs);
                    return Ok(());
                }
                let obj_reg = self.alloc_temp()?;
                let key_reg = self.alloc_temp()?;
                self.compile_expr(object, obj_reg)?;
                self.compile_expr(index, key_reg)?;
                if !matches!(
                    &**index,
                    Expr::Number(_)
                        | Expr::BigInt(_)
                        | Expr::String(_)
                        | Expr::Bool(_)
                        | Expr::Null
                ) {
                    self.cur_mut()?.emit(OpCode::PrepareIndexKey {
                        obj: obj_reg,
                        key: key_reg,
                    });
                }
                if is_logical {
                    self.cur_mut()?.emit(OpCode::GetIndex {
                        dst,
                        obj: obj_reg,
                        key: key_reg,
                    });
                    if let Some(j_skip) = self.emit_logical_assign_skip(op, dst)? {
                        self.compile_expr(value, dst)?;
                        self.cur_mut()?.emit(OpCode::SetIndex {
                            obj: obj_reg,
                            key: key_reg,
                            val: dst,
                        });
                        let end = self.cur()?.code.len() as u32;
                        self.cur_mut()?.patch_jump(j_skip, end);
                    }
                } else {
                    let old = self.alloc_temp()?;
                    self.cur_mut()?.emit(OpCode::GetIndex {
                        dst: old,
                        obj: obj_reg,
                        key: key_reg,
                    });
                    let rhs = self.alloc_temp()?;
                    self.compile_expr(value, rhs)?;
                    let inst = Self::compound_assign_op(op, dst, old, rhs);
                    self.cur_mut()?.emit(inst);
                    self.cur_mut()?.emit(OpCode::SetIndex {
                        obj: obj_reg,
                        key: key_reg,
                        val: dst,
                    });
                }
                self.cur_mut()?.restore_regs(saved_regs);
                return Ok(());
            }
            _ => {}
        }

        if is_logical {
            self.compile_expr(target, dst)?;
            if let Some(j_skip) = self.emit_logical_assign_skip(op, dst)? {
                if let Expr::Ident(id) = target {
                    let name = self.names.resolve(*id).to_owned();
                    self.compile_expr_named(value, dst, &name)?;
                } else {
                    self.compile_expr(value, dst)?;
                }
                self.emit_write_target(target, dst)?;
                let end = self.cur()?.code.len() as u32;
                self.cur_mut()?.patch_jump(j_skip, end);
            }
            return Ok(());
        }

        // Special-case `x += 1` on local variable to emit peephole-friendly `LoadSmi 1; Add`.
        if op == AssignOp::Add
            && self.cur()?.with_depth() == 0
            && let (Expr::Ident(id), Expr::Number(n)) = (target, value)
            && *n == 1.0
            && let Some((reg, is_const)) = self.resolve_local_at_id(self.funcs.len() - 1, *id)
            && !is_const
            && !self.is_local_tdz(self.funcs.len() - 1, reg)
            && !self.is_local_runtime_tdz(self.funcs.len() - 1, reg)
            && self.local_ctx_loc(reg).is_none()
        {
            let tmp = self.alloc_temp()?;
            self.cur_mut()?.emit(OpCode::LoadSmi { dst: tmp, val: 1 });
            self.cur_mut()?.emit(OpCode::Add {
                dst: reg,
                a: reg,
                b: tmp,
            });
            if reg != dst {
                self.cur_mut()?.emit(OpCode::Move { dst, src: reg });
            }
            return Ok(());
        }

        let old = self.alloc_temp()?;
        self.compile_expr(target, old)?;
        let rhs = self.alloc_temp()?;
        self.compile_expr(value, rhs)?;
        let inst = Self::compound_assign_op(op, dst, old, rhs);
        self.cur_mut()?.emit(inst);
        self.emit_write_target(target, dst)
    }

    /// Searches the `max_depth` innermost object scopes, as [`Self::with_check_depth`] returns
    /// it, for a name.
    ///
    /// Leaves a truthy value in `hit_reg` and the object in `obj_reg` on hit, or `false` in
    /// `hit_reg` on miss. The truthy value is `true` for the object of a `with` statement.
    pub(super) fn emit_has_with(
        &mut self,
        hit_reg: u16,
        name_idx: u16,
        obj_reg: u16,
        max_depth: u16,
    ) -> EcmaResult<()> {
        let scopes = self.cur()?.object_scopes.clone();
        let base = scopes.len().saturating_sub(usize::from(max_depth));
        let with_depth = |level: usize| {
            let n = scopes
                .iter()
                .skip(level)
                .filter(|s| **s == ObjectScope::With)
                .count();
            u16::try_from(n).map_err(|_| EcmaError::RangeError("With nesting too deep".into()))
        };
        let mut hits = Vec::new();
        let mut level = scopes.len();
        if level <= base {
            self.cur_mut()?.emit(OpCode::LoadBool {
                dst: hit_reg,
                val: false,
            });
        }
        while level > base {
            let top = level;
            level -= 1;
            if scopes.get(level) == Some(&ObjectScope::EvalVars) {
                self.emit_load_eval_scope(level, obj_reg)?;
                self.cur_mut()?.emit(OpCode::LoadBool {
                    dst: hit_reg,
                    val: false,
                });
                let j_none = self.cur_mut()?.emit(OpCode::JumpIfNullish {
                    val: obj_reg,
                    target: 0,
                });
                self.emit_with_prop_exists(hit_reg, obj_reg, name_idx)?;
                let j_miss = self.cur_mut()?.emit(OpCode::JumpIfFalse {
                    cond: hit_reg,
                    target: 0,
                });
                self.cur_mut()?.emit(OpCode::LoadSmi {
                    dst: hit_reg,
                    val: 1,
                });
                hits.push(self.cur_mut()?.emit(OpCode::Jump { target: 0 }));
                let miss_pc = self.cur()?.code.len() as u32;
                self.cur_mut()?.patch_jump(j_none, miss_pc);
                self.cur_mut()?.patch_jump(j_miss, miss_pc);
                continue;
            }
            while level > base && scopes.get(level - 1) == Some(&ObjectScope::With) {
                level -= 1;
            }
            self.cur_mut()?.emit(OpCode::HasWithProp {
                dst: hit_reg,
                name_idx,
                out_obj: obj_reg,
                min_depth: with_depth(top)?,
                max_depth: with_depth(level)?,
            });
            if level > base {
                hits.push(self.cur_mut()?.emit(OpCode::JumpIfTrue {
                    cond: hit_reg,
                    target: 0,
                }));
            }
        }
        let end_pc = self.cur()?.code.len() as u32;
        for j in hits {
            self.cur_mut()?.patch_jump(j, end_pc);
        }
        Ok(())
    }

    /// Turns the object that `emit_has_with` found for a called function into its `this` value.
    ///
    /// ECMA-262 §9.1.1.1.10: only the object of a `with` statement is one. A function that
    /// direct `eval` declared is called with `undefined`.
    fn emit_with_call_this(&mut self, hit_reg: u16, this_reg: u16) -> EcmaResult<()> {
        if !self.cur()?.object_scopes.contains(&ObjectScope::EvalVars) {
            return Ok(());
        }
        self.with_saved_regs(|c| {
            let cond = c.alloc_temp()?;
            c.cur_mut()?.emit(OpCode::LoadBool {
                dst: cond,
                val: true,
            });
            c.cur_mut()?.emit(OpCode::StrictEq {
                dst: cond,
                a: hit_reg,
                b: cond,
            });
            let j_keep = c.cur_mut()?.emit(OpCode::JumpIfTrue { cond, target: 0 });
            c.cur_mut()?.emit(OpCode::LoadUndef { dst: this_reg });
            let end_pc = c.cur()?.code.len() as u32;
            c.cur_mut()?.patch_jump(j_keep, end_pc);
            Ok(())
        })
    }

    /// Reads `name` from the `with` object `obj_reg` that `emit_has_with` found.
    ///
    /// ECMA-262 §9.1.1.2.6 (`GetBindingValue` of Object Environment Records) checks again that
    /// the property exists. A missing property is `undefined`, or a `ReferenceError` in strict
    /// mode.
    fn emit_with_get(
        &mut self,
        dst: u16,
        obj_reg: u16,
        name_idx: u16,
        name: &str,
    ) -> EcmaResult<()> {
        let is_strict = self.cur()?.is_strict;
        let j_missing = self.with_saved_regs(|c| {
            let exists_reg = c.alloc_temp()?;
            c.emit_with_prop_exists(exists_reg, obj_reg, name_idx)?;
            Ok(c.cur_mut()?.emit(OpCode::JumpIfFalse {
                cond: exists_reg,
                target: 0,
            }))
        })?;
        let ic_idx = self.cur_mut()?.add_ic()?;
        self.cur_mut()?.emit(OpCode::GetPropIc {
            dst,
            obj: obj_reg,
            name_idx,
            ic_idx,
        });
        let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
        let missing_pc = self.cur()?.code.len() as u32;
        self.cur_mut()?.patch_jump(j_missing, missing_pc);
        if is_strict {
            self.emit_throw_ref_error(&format!("{name} is not defined"))?;
        } else {
            self.cur_mut()?.emit(OpCode::LoadUndef { dst });
        }
        let end_pc = self.cur()?.code.len() as u32;
        self.cur_mut()?.patch_jump(j_end, end_pc);
        Ok(())
    }

    /// Writes `name` to the `with` object `obj_reg` that `emit_has_with` found.
    ///
    /// ECMA-262 §9.1.1.2.5 (`SetMutableBinding` of Object Environment Records) checks again that
    /// the property exists. Strict mode throws a `ReferenceError` when it was deleted, sloppy
    /// mode creates it again.
    pub(super) fn emit_with_set(
        &mut self,
        obj_reg: u16,
        name_idx: u16,
        val: u16,
        name: &str,
    ) -> EcmaResult<()> {
        self.with_saved_regs(|c| {
            let exists_reg = c.alloc_temp()?;
            c.emit_with_prop_exists(exists_reg, obj_reg, name_idx)?;
            if c.cur()?.is_strict {
                let j_set = c.cur_mut()?.emit(OpCode::JumpIfTrue {
                    cond: exists_reg,
                    target: 0,
                });
                c.emit_throw_ref_error(&format!("{name} is not defined"))?;
                let set_pc = c.cur()?.code.len() as u32;
                c.cur_mut()?.patch_jump(j_set, set_pc);
            }
            let ic_idx = c.cur_mut()?.add_ic()?;
            c.cur_mut()?.emit(OpCode::SetPropIc {
                obj: obj_reg,
                name_idx,
                val,
                ic_idx,
            });
            Ok(())
        })
    }

    /// Emits `HasProperty(obj, name)` into `dst`.
    fn emit_with_prop_exists(&mut self, dst: u16, obj_reg: u16, name_idx: u16) -> EcmaResult<()> {
        self.with_saved_regs(|c| {
            let key_reg = c.alloc_temp()?;
            c.cur_mut()?.emit(OpCode::LoadConst {
                dst: key_reg,
                idx: name_idx,
            });
            c.cur_mut()?.emit(OpCode::In {
                dst,
                a: key_reg,
                b: obj_reg,
            });
            Ok(())
        })
    }

    fn emit_write_target(&mut self, target: &Expr, val_reg: u16) -> EcmaResult<()> {
        match target {
            Expr::Ident(id) => {
                let name = self.names.resolve(*id).to_owned();
                self.emit_assign_ident(&name, val_reg)
            }
            Expr::Member {
                object,
                property,
                offset,
                ..
            } => {
                let obj_reg = self.alloc_temp()?;
                self.compile_expr(object, obj_reg)?;
                let prop = self.names.resolve(*property).to_owned();
                if prop.starts_with('#') {
                    self.cur_mut()?.record_offset(*offset);
                    return self.emit_set_private(obj_reg, &prop, val_reg);
                }
                let name_idx = self.cur_mut()?.add_string_const(&prop)?;
                let ic_idx = self.cur_mut()?.add_ic()?;
                self.cur_mut()?.record_offset(*offset);
                self.cur_mut()?.emit(OpCode::SetPropIc {
                    obj: obj_reg,
                    name_idx,
                    val: val_reg,
                    ic_idx,
                });
                Ok(())
            }
            Expr::Index {
                object,
                index,
                offset,
                ..
            } => {
                let obj_reg = self.alloc_temp()?;
                let key_reg = self.alloc_temp()?;
                self.compile_expr(object, obj_reg)?;
                self.compile_expr(index, key_reg)?;
                self.cur_mut()?.record_offset(*offset);
                self.cur_mut()?.emit(OpCode::SetIndex {
                    obj: obj_reg,
                    key: key_reg,
                    val: val_reg,
                });
                Ok(())
            }
            Expr::Array(elems) => self.emit_assign_array_target(elems, val_reg),
            Expr::Object(props) => self.emit_assign_object_target(props, val_reg),
            _ => Err(EcmaError::SyntaxError("Invalid assignment target".into())),
        }
    }

    #[inline]
    fn compile_member_id(
        &mut self,
        object: &Expr,
        property: crate::name::NameId,
        optional: bool,
        offset: u32,
        dst: u16,
    ) -> EcmaResult<()> {
        if !optional
            && property == crate::name::NameId::LENGTH
            && matches!(object, Expr::Ident(id) if *id == crate::name::NameId::ARGUMENTS)
            && self.cur()?.unescaped_arguments
        {
            self.cur_mut()?.emit(OpCode::GetArgCount { dst });
            return Ok(());
        }
        if matches!(object, Expr::Super) || self.names.resolve(property).starts_with('#') {
            let prop = self.names.resolve(property).to_owned();
            return self.compile_member(object, &prop, optional, offset, dst);
        }
        let saved_regs = self.cur()?.next_reg;
        let obj_reg = self.alloc_temp()?;
        self.compile_expr(object, obj_reg)?;
        let j_null = if optional {
            Some(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                val: obj_reg,
                target: 0,
            }))
        } else {
            None
        };
        self.cur_mut()?.record_offset(offset);
        let name_idx = self.add_string_const_id(property)?;
        let ic_idx = self.cur_mut()?.add_ic()?;
        self.cur_mut()?.emit(OpCode::GetPropIc {
            dst,
            obj: obj_reg,
            name_idx,
            ic_idx,
        });
        if let Some(j) = j_null {
            let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
            let null_target = self.cur()?.code.len() as u32;
            self.cur_mut()?.patch_jump(j, null_target);
            self.cur_mut()?.emit(OpCode::LoadUndef { dst });
            let end = self.cur()?.code.len() as u32;
            self.cur_mut()?.patch_jump(j_end, end);
        }
        self.cur_mut()?.restore_regs(saved_regs);
        Ok(())
    }

    fn compile_member(
        &mut self,
        object: &Expr,
        property: &str,
        optional: bool,
        offset: u32,
        dst: u16,
    ) -> EcmaResult<()> {
        if !optional
            && property == "length"
            && matches!(object, Expr::Ident(id) if *id == crate::name::NameId::ARGUMENTS)
            && self.cur()?.unescaped_arguments
        {
            self.cur_mut()?.emit(OpCode::GetArgCount { dst });
            return Ok(());
        }
        let saved_regs = self.cur()?.next_reg;
        if matches!(object, Expr::Super)
            && !property.starts_with('#')
            && let Some(super_ctx) = self.cur()?.super_ctx.clone()
        {
            let this_reg = self.alloc_temp()?;
            self.emit_load_this(this_reg)?;
            let home_reg = self.alloc_temp()?;
            self.emit_read_ident(&super_ctx.0, home_reg)?;
            let key_idx = self.cur_mut()?.add_string_const(property)?;
            let ic_idx = self.cur_mut()?.add_ic()?;
            self.cur_mut()?.record_offset(offset);
            self.cur_mut()?.emit(OpCode::GetSuperPropIc {
                dst,
                home: home_reg,
                key_idx,
                receiver: this_reg,
                ic_idx,
            });
            self.cur_mut()?.restore_regs(saved_regs);
            return Ok(());
        }
        let obj_reg = self.alloc_temp()?;
        self.compile_expr(object, obj_reg)?;
        let j_null = if optional {
            Some(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                val: obj_reg,
                target: 0,
            }))
        } else {
            None
        };
        self.cur_mut()?.record_offset(offset);
        if property.starts_with('#') {
            self.emit_get_private(dst, obj_reg, property)?;
        } else {
            let name_idx = self.cur_mut()?.add_string_const(property)?;
            let ic_idx = self.cur_mut()?.add_ic()?;
            self.cur_mut()?.emit(OpCode::GetPropIc {
                dst,
                obj: obj_reg,
                name_idx,
                ic_idx,
            });
        }
        if let Some(j) = j_null {
            let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
            let null_target = self.cur()?.code.len() as u32;
            self.cur_mut()?.patch_jump(j, null_target);
            self.cur_mut()?.emit(OpCode::LoadUndef { dst });
            let end = self.cur()?.code.len() as u32;
            self.cur_mut()?.patch_jump(j_end, end);
        }
        self.cur_mut()?.restore_regs(saved_regs);
        Ok(())
    }

    fn compile_index(
        &mut self,
        object: &Expr,
        index: &Expr,
        optional: bool,
        offset: u32,
        dst: u16,
    ) -> EcmaResult<()> {
        if !optional
            && matches!(object, Expr::Ident(id) if *id == crate::name::NameId::ARGUMENTS)
            && self.cur()?.unescaped_arguments
        {
            let saved_regs = self.cur()?.next_reg;
            let idx_reg = self.alloc_temp()?;
            self.compile_expr(index, idx_reg)?;
            self.cur_mut()?
                .emit(OpCode::GetArgIndex { dst, idx: idx_reg });
            self.cur_mut()?.restore_regs(saved_regs);
            return Ok(());
        }
        let saved_regs = self.cur()?.next_reg;
        if matches!(object, Expr::Super)
            && let Some(super_ctx) = self.cur()?.super_ctx.clone()
        {
            let this_reg = self.alloc_temp()?;
            self.emit_load_this(this_reg)?;
            let obj_reg = self.alloc_temp()?;
            self.emit_super_base(&super_ctx, obj_reg)?;
            let key_reg = self.alloc_temp()?;
            self.compile_expr(index, key_reg)?;
            if !matches!(
                index,
                Expr::Number(_) | Expr::BigInt(_) | Expr::String(_) | Expr::Bool(_) | Expr::Null
            ) {
                let dummy = self.alloc_temp()?;
                self.cur_mut()?.emit(OpCode::LoadBool {
                    dst: dummy,
                    val: false,
                });
                self.cur_mut()?.emit(OpCode::PrepareIndexKey {
                    obj: dummy,
                    key: key_reg,
                });
            }
            self.emit_super_get_from_base(obj_reg, key_reg, this_reg, dst)?;
            self.cur_mut()?.restore_regs(saved_regs);
            return Ok(());
        }
        let obj_reg = self.alloc_temp()?;
        self.compile_expr(object, obj_reg)?;
        let j_null = if optional {
            Some(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                val: obj_reg,
                target: 0,
            }))
        } else {
            None
        };
        let key_reg = self.alloc_temp()?;
        self.compile_expr(index, key_reg)?;
        self.cur_mut()?.record_offset(offset);
        self.cur_mut()?.emit(OpCode::GetIndex {
            dst,
            obj: obj_reg,
            key: key_reg,
        });
        if let Some(j) = j_null {
            let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
            let null_target = self.cur()?.code.len() as u32;
            self.cur_mut()?.patch_jump(j, null_target);
            self.cur_mut()?.emit(OpCode::LoadUndef { dst });
            let end = self.cur()?.code.len() as u32;
            self.cur_mut()?.patch_jump(j_end, end);
        }
        self.cur_mut()?.restore_regs(saved_regs);
        Ok(())
    }

    fn compile_call(
        &mut self,
        callee: &Expr,
        args: &[CallArg],
        optional: bool,
        offset: u32,
        dst: u16,
    ) -> EcmaResult<()> {
        let saved_regs = self.cur()?.next_reg;
        let res = self.compile_call_inner(callee, args, optional, offset, dst);
        if let Ok(cur) = self.cur_mut() {
            cur.restore_regs(saved_regs);
        }
        res
    }

    fn compile_call_args_array(
        &mut self,
        args: &[CallArg],
        dst: u16,
        offset: u32,
    ) -> EcmaResult<()> {
        self.cur_mut()?.emit(OpCode::NewArray {
            dst,
            start: 0,
            count: 0,
        });
        for arg in args {
            let tmp = self.alloc_temp()?;
            match arg {
                CallArg::Value(expr) => {
                    self.compile_expr(expr, tmp)?;
                    self.cur_mut()?
                        .emit(OpCode::ArrayPush { arr: dst, val: tmp });
                }
                CallArg::Spread(expr) => {
                    self.compile_expr(expr, tmp)?;
                    self.cur_mut()?.record_offset(offset);
                    self.cur_mut()?
                        .emit(OpCode::ArraySpread { arr: dst, src: tmp });
                }
            }
        }
        Ok(())
    }

    fn compile_call_inner(
        &mut self,
        callee: &Expr,
        args: &[CallArg],
        optional: bool,
        offset: u32,
        dst: u16,
    ) -> EcmaResult<()> {
        if !optional
            && args.len() == 2
            && self.cur()?.unescaped_arguments
            && let (
                Expr::Member {
                    object,
                    property,
                    optional: false,
                    ..
                },
                CallArg::Value(this_arg),
                CallArg::Value(second_arg),
            ) = (callee, &args[0], &args[1])
            && self.names.resolve(*property) == "apply"
            && matches!(second_arg, Expr::Ident(id) if *id == crate::name::NameId::ARGUMENTS)
        {
            let saved_regs = self.cur()?.next_reg;
            let callee_reg = self.alloc_temp()?;
            let this_reg = self.alloc_temp()?;
            self.compile_expr(object, callee_reg)?;
            self.compile_expr(this_arg, this_reg)?;
            let call_ic_idx = self.cur_mut()?.alloc_call_ic();
            self.cur_mut()?.record_offset(offset);
            self.cur_mut()?.emit(OpCode::CallApplyArgs {
                dst,
                callee: callee_reg,
                this_arg: this_reg,
                call_ic_idx,
            });
            self.cur_mut()?.restore_regs(saved_regs);
            return Ok(());
        }
        let has_spread = args.iter().any(|a| matches!(a, CallArg::Spread(_)));
        if self.cur()?.unescaped_arguments
            && let Some(extra) =
                super::scope::match_slice_call_arguments(callee, args, optional, &self.names)
            && extra.iter().all(|a| match a {
                CallArg::Value(Expr::Number(_) | Expr::String(_) | Expr::Bool(_) | Expr::Null) => {
                    true
                }
                CallArg::Value(Expr::Unary {
                    op: crate::ast::UnaryOp::Neg | crate::ast::UnaryOp::Pos,
                    arg,
                    ..
                }) => matches!(arg.as_ref(), Expr::Number(_)),
                _ => false,
            })
        {
            let saved_regs = self.cur()?.next_reg;
            let start_reg = if let Some(CallArg::Value(s)) = extra.first() {
                let r = self.alloc_temp()?;
                self.compile_expr(s, r)?;
                r
            } else {
                0
            };
            let end_reg = if let Some(CallArg::Value(e)) = extra.get(1) {
                let r = self.alloc_temp()?;
                self.compile_expr(e, r)?;
                r
            } else {
                0
            };
            self.cur_mut()?.emit(OpCode::SliceArgs {
                dst,
                start: start_reg,
                end: end_reg,
                argc: extra.len() as u8,
            });
            self.cur_mut()?.restore_regs(saved_regs);
            return Ok(());
        }
        let is_rest_forward = !optional
            && args.len() == 1
            && matches!(
                &args[0],
                CallArg::Spread(Expr::Ident(r))
                    if self.cur()?.rest_forward_param.as_deref() == Some(self.names.resolve(*r))
            );
        match callee {
            Expr::Ident(id)
                if let Some(max_depth) = self.with_check_depth(self.names.resolve(*id)) =>
            {
                let name = self.names.resolve(*id).to_owned();
                let hit_reg = self.alloc_temp()?;
                let this_reg = self.alloc_temp()?;
                let fn_reg = self.alloc_temp()?;
                let name_idx = self.cur_mut()?.add_string_const(&name)?;
                self.emit_has_with(hit_reg, name_idx, this_reg, max_depth)?;
                let j_miss = self.cur_mut()?.emit(OpCode::JumpIfFalse {
                    cond: hit_reg,
                    target: 0,
                });
                self.emit_with_get(fn_reg, this_reg, name_idx, &name)?;
                self.emit_with_call_this(hit_reg, this_reg)?;
                let j_resolved = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
                let miss_pc = self.cur()?.code.len() as u32;
                self.cur_mut()?.patch_jump(j_miss, miss_pc);
                self.emit_read_ident_lexical(&name, fn_reg)?;
                self.cur_mut()?.emit(OpCode::LoadUndef { dst: this_reg });
                let resolved_pc = self.cur()?.code.len() as u32;
                self.cur_mut()?.patch_jump(j_resolved, resolved_pc);

                // Both lookups share one copy of the arguments. Compiling them once per
                // lookup would double the bytecode for every level of nested calls.
                let j_null = if optional {
                    Some(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                        val: fn_reg,
                        target: 0,
                    }))
                } else {
                    None
                };
                let is_direct_eval = !optional && name == "eval";
                let base = self.cur()?.next_reg;
                let (call, eval_call) = if is_rest_forward && !is_direct_eval {
                    let call_ic_idx = self.cur_mut()?.alloc_call_ic();
                    let op = OpCode::CallSpreadArgs {
                        dst,
                        callee: fn_reg,
                        this_arg: this_reg,
                        call_ic_idx,
                    };
                    (op, op)
                } else if has_spread {
                    let args_arr = self.alloc_temp()?;
                    self.compile_call_args_array(args, args_arr, offset)?;
                    (
                        OpCode::CallMethodSpread {
                            dst,
                            this_reg,
                            callee: fn_reg,
                            args_arr,
                        },
                        OpCode::DirectCallSpread {
                            dst,
                            callee: fn_reg,
                            args_arr,
                        },
                    )
                } else {
                    for arg in args {
                        let r = self.alloc_temp()?;
                        if let CallArg::Value(expr) = arg {
                            self.compile_expr(expr, r)?;
                        }
                    }
                    let argc = args.len() as u16;
                    let call_ic_idx = self.cur_mut()?.alloc_call_ic();
                    self.cur_mut()?.record_offset(offset);
                    (
                        OpCode::CallMethod {
                            dst,
                            this_reg,
                            callee: fn_reg,
                            base,
                            argc,
                            call_ic_idx,
                        },
                        OpCode::DirectCall {
                            dst,
                            callee: fn_reg,
                            base,
                            argc,
                            call_ic_idx,
                        },
                    )
                };
                if is_direct_eval {
                    let j_eval = self.cur_mut()?.emit(OpCode::JumpIfFalse {
                        cond: hit_reg,
                        target: 0,
                    });
                    self.cur_mut()?.emit(call);
                    let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
                    let eval_pc = self.cur()?.code.len() as u32;
                    self.cur_mut()?.patch_jump(j_eval, eval_pc);
                    let pc = self.cur_mut()?.emit(eval_call);
                    self.record_eval_env(pc)?;
                    let end_pc = self.cur()?.code.len() as u32;
                    self.cur_mut()?.patch_jump(j_end, end_pc);
                } else {
                    self.cur_mut()?.emit(call);
                }
                self.cur_mut()?.restore_regs(base);
                if let Some(j) = j_null {
                    let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
                    let null_pc = self.cur()?.code.len() as u32;
                    self.cur_mut()?.patch_jump(j, null_pc);
                    self.cur_mut()?.emit(OpCode::LoadUndef { dst });
                    let end_pc = self.cur()?.code.len() as u32;
                    self.cur_mut()?.patch_jump(j_end, end_pc);
                }
                Ok(())
            }
            Expr::Super if !optional => {
                if let Some(super_ctx) = self.cur()?.super_ctx.clone() {
                    let is_default_forward = matches!(
                        args,
                        [CallArg::Spread(Expr::Ident(id))]
                            if self.names.resolve(*id) == "\0ecmar_super_args"
                    );
                    let super_pc;
                    if is_default_forward {
                        // ES2024 §15.7.14: default derived constructor forwards its raw
                        // argument list directly without allocating a rest array or invoking @@iterator.
                        self.cur_mut()?.record_offset(offset);
                        super_pc = self.cur()?.code.len() as u32;
                        self.cur_mut()?.emit(OpCode::SuperCallForward { dst });
                    } else {
                        let fn_reg = self.alloc_temp()?;
                        self.emit_read_ident(&super_ctx.0, fn_reg)?;
                        let this_reg = self.alloc_temp()?;
                        self.cur_mut()?.emit(OpCode::LoadUndef { dst: this_reg });
                        if has_spread {
                            let args_arr = self.alloc_temp()?;
                            self.compile_call_args_array(args, args_arr, offset)?;
                            self.cur_mut()?.record_offset(offset);
                            super_pc = self.cur()?.code.len() as u32;
                            self.cur_mut()?.emit(OpCode::SuperCallSpread {
                                dst,
                                this_reg,
                                callee: fn_reg,
                                args_arr,
                            });
                        } else {
                            let base = self.cur()?.next_reg;
                            for arg in args {
                                let r = self.alloc_temp()?;
                                if let CallArg::Value(expr) = arg {
                                    self.compile_expr(expr, r)?;
                                }
                            }
                            self.cur_mut()?.record_offset(offset);
                            super_pc = self.cur()?.code.len() as u32;
                            self.cur_mut()?.emit(OpCode::SuperCall {
                                dst,
                                this_reg,
                                callee: fn_reg,
                                base,
                                argc: args.len() as u16,
                            });
                            self.cur_mut()?.restore_regs(base);
                        }
                    }
                    self.emit_store_super_this(dst)?;
                    if let Some((fields, priv_methods)) = self.cur()?.pending_instance_inits.clone()
                    {
                        let init_start = self.cur()?.code.len() as u32;
                        self.emit_instance_inits(&fields, &priv_methods, true)?;
                        let init_end = self.cur()?.code.len() as u32;
                        if init_end > init_start {
                            self.cur_mut()?
                                .field_init_pc_ranges
                                .push((init_start, init_end, super_pc));
                        }
                    } else {
                        self.emit_call_instance_init(&super_ctx.0)?;
                    }
                    self.emit_load_this(dst)?;
                    return Ok(());
                }
                let fn_reg = self.alloc_temp()?;
                if matches!(callee, Expr::Ident(_)) {
                    self.cur_mut()?.record_offset(offset);
                }
                self.compile_expr(callee, fn_reg)?;
                if has_spread {
                    let args_arr = self.alloc_temp()?;
                    self.compile_call_args_array(args, args_arr, offset)?;
                    self.cur_mut()?.record_offset(offset);
                    self.cur_mut()?.emit(OpCode::CallSpread {
                        dst,
                        callee: fn_reg,
                        args_arr,
                    });
                } else {
                    let base = self.cur()?.next_reg;
                    for arg in args {
                        let r = self.alloc_temp()?;
                        if let CallArg::Value(expr) = arg {
                            self.compile_expr(expr, r)?;
                        }
                    }
                    let call_ic_idx = self.cur_mut()?.alloc_call_ic();
                    self.cur_mut()?.record_offset(offset);
                    self.cur_mut()?.emit(OpCode::Call {
                        dst,
                        callee: fn_reg,
                        base,
                        argc: args.len() as u16,
                        call_ic_idx,
                    });
                    self.cur_mut()?.restore_regs(base);
                }
                Ok(())
            }
            Expr::Index {
                object,
                index,
                optional: idx_opt,
                ..
            } if matches!(object.as_ref(), Expr::Super) => {
                let Some(super_ctx) = self.cur()?.super_ctx.clone() else {
                    let fn_reg = self.alloc_temp()?;
                    self.compile_expr(callee, fn_reg)?;
                    let j_null = if optional {
                        Some(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                            val: fn_reg,
                            target: 0,
                        }))
                    } else {
                        None
                    };
                    if has_spread {
                        let args_arr = self.alloc_temp()?;
                        self.compile_call_args_array(args, args_arr, offset)?;
                        self.cur_mut()?.record_offset(offset);
                        self.cur_mut()?.emit(OpCode::CallSpread {
                            dst,
                            callee: fn_reg,
                            args_arr,
                        });
                    } else {
                        let base = self.cur()?.next_reg;
                        for arg in args {
                            let r = self.alloc_temp()?;
                            if let CallArg::Value(expr) = arg {
                                self.compile_expr(expr, r)?;
                            }
                        }
                        let call_ic_idx = self.cur_mut()?.alloc_call_ic();
                        self.cur_mut()?.record_offset(offset);
                        self.cur_mut()?.emit(OpCode::Call {
                            dst,
                            callee: fn_reg,
                            base,
                            argc: args.len() as u16,
                            call_ic_idx,
                        });
                        self.cur_mut()?.restore_regs(base);
                    }
                    if let Some(j) = j_null {
                        let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
                        let null_target = self.cur()?.code.len() as u32;
                        self.cur_mut()?.patch_jump(j, null_target);
                        self.cur_mut()?.emit(OpCode::LoadUndef { dst });
                        let end = self.cur()?.code.len() as u32;
                        self.cur_mut()?.patch_jump(j_end, end);
                    }
                    return Ok(());
                };
                let this_reg = self.alloc_temp()?;
                let base_reg = self.alloc_temp()?;
                self.emit_super_base(&super_ctx, base_reg)?;
                self.emit_load_this(this_reg)?;
                let j_null = if *idx_opt || optional {
                    Some(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                        val: base_reg,
                        target: 0,
                    }))
                } else {
                    None
                };
                let key_reg = self.alloc_temp()?;
                self.compile_expr(index, key_reg)?;
                let fn_reg = self.alloc_temp()?;
                self.cur_mut()?.emit(OpCode::GetIndex {
                    dst: fn_reg,
                    obj: base_reg,
                    key: key_reg,
                });
                if is_rest_forward {
                    let call_ic_idx = self.cur_mut()?.alloc_call_ic();
                    self.cur_mut()?.emit(OpCode::CallSpreadArgs {
                        dst,
                        callee: fn_reg,
                        this_arg: this_reg,
                        call_ic_idx,
                    });
                } else if has_spread {
                    let args_arr = self.alloc_temp()?;
                    self.compile_call_args_array(args, args_arr, offset)?;
                    self.cur_mut()?.emit(OpCode::CallMethodSpread {
                        dst,
                        this_reg,
                        callee: fn_reg,
                        args_arr,
                    });
                } else {
                    let base = self.cur()?.next_reg;
                    for arg in args {
                        let r = self.alloc_temp()?;
                        if let CallArg::Value(expr) = arg {
                            self.compile_expr(expr, r)?;
                        }
                    }
                    let call_ic_idx = self.cur_mut()?.alloc_call_ic();
                    self.cur_mut()?.record_offset(offset);
                    self.cur_mut()?.emit(OpCode::CallMethod {
                        dst,
                        this_reg,
                        callee: fn_reg,
                        base,
                        argc: args.len() as u16,
                        call_ic_idx,
                    });
                    self.cur_mut()?.restore_regs(base);
                }
                if let Some(j) = j_null {
                    let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
                    let null_target = self.cur()?.code.len() as u32;
                    self.cur_mut()?.patch_jump(j, null_target);
                    self.cur_mut()?.emit(OpCode::LoadUndef { dst });
                    let end = self.cur()?.code.len() as u32;
                    self.cur_mut()?.patch_jump(j_end, end);
                }
                Ok(())
            }
            Expr::Index {
                object,
                index,
                optional: idx_opt,
                ..
            } => {
                let obj_reg = self.alloc_temp()?;
                self.compile_expr(object, obj_reg)?;
                let j_null = if *idx_opt {
                    Some(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                        val: obj_reg,
                        target: 0,
                    }))
                } else {
                    None
                };
                let key_reg = self.alloc_temp()?;
                self.compile_expr(index, key_reg)?;
                let fn_reg = self.alloc_temp()?;
                self.cur_mut()?.emit(OpCode::GetIndex {
                    dst: fn_reg,
                    obj: obj_reg,
                    key: key_reg,
                });
                let j_call_null = if optional {
                    Some(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                        val: fn_reg,
                        target: 0,
                    }))
                } else {
                    None
                };
                if is_rest_forward {
                    let call_ic_idx = self.cur_mut()?.alloc_call_ic();
                    self.cur_mut()?.emit(OpCode::CallSpreadArgs {
                        dst,
                        callee: fn_reg,
                        this_arg: obj_reg,
                        call_ic_idx,
                    });
                } else if has_spread {
                    let args_arr = self.alloc_temp()?;
                    self.compile_call_args_array(args, args_arr, offset)?;
                    self.cur_mut()?.emit(OpCode::CallMethodSpread {
                        dst,
                        this_reg: obj_reg,
                        callee: fn_reg,
                        args_arr,
                    });
                } else {
                    let base = self.cur()?.next_reg;
                    for arg in args {
                        let r = self.alloc_temp()?;
                        if let CallArg::Value(expr) = arg {
                            self.compile_expr(expr, r)?;
                        }
                    }
                    let call_ic_idx = self.cur_mut()?.alloc_call_ic();
                    self.cur_mut()?.record_offset(offset);
                    self.cur_mut()?.emit(OpCode::CallMethod {
                        dst,
                        this_reg: obj_reg,
                        callee: fn_reg,
                        base,
                        argc: args.len() as u16,
                        call_ic_idx,
                    });
                    self.cur_mut()?.restore_regs(base);
                }
                if j_null.is_some() || j_call_null.is_some() {
                    let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
                    let null_target = self.cur()?.code.len() as u32;
                    if let Some(j) = j_null {
                        self.cur_mut()?.patch_jump(j, null_target);
                    }
                    if let Some(j) = j_call_null {
                        self.cur_mut()?.patch_jump(j, null_target);
                    }
                    self.cur_mut()?.emit(OpCode::LoadUndef { dst });
                    let end = self.cur()?.code.len() as u32;
                    self.cur_mut()?.patch_jump(j_end, end);
                }
                Ok(())
            }
            Expr::Member {
                object,
                property,
                optional: mem_opt,
                offset: mem_offset,
                ..
            } => {
                let property = self.names.resolve(*property).to_owned();
                let this_reg = self.alloc_temp()?;
                let super_static_home = if matches!(object.as_ref(), Expr::Super)
                    && !property.starts_with('#')
                    && !*mem_opt
                    && !optional
                    && let Some(super_ctx) = self.cur()?.super_ctx.clone()
                {
                    let home_reg = self.alloc_temp()?;
                    self.emit_read_ident(&super_ctx.0, home_reg)?;
                    self.emit_load_this(this_reg)?;
                    Some(home_reg)
                } else {
                    None
                };
                let (j_null, fn_reg) = if let Some(home_reg) = super_static_home {
                    let fn_reg = self.alloc_temp()?;
                    let key_idx = self.cur_mut()?.add_string_const(&property)?;
                    let ic_idx = self.cur_mut()?.add_ic()?;
                    self.cur_mut()?.record_offset(*mem_offset);
                    self.cur_mut()?.emit(OpCode::GetSuperPropIc {
                        dst: fn_reg,
                        home: home_reg,
                        key_idx,
                        receiver: this_reg,
                        ic_idx,
                    });
                    (None, fn_reg)
                } else {
                    let lookup_reg = if matches!(object.as_ref(), Expr::Super)
                        && let Some(super_ctx) = self.cur()?.super_ctx.clone()
                    {
                        let base_reg = self.alloc_temp()?;
                        self.emit_super_base(&super_ctx, base_reg)?;
                        self.emit_load_this(this_reg)?;
                        base_reg
                    } else {
                        self.compile_expr(object, this_reg)?;
                        this_reg
                    };
                    let j_null = if *mem_opt || optional {
                        Some(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                            val: lookup_reg,
                            target: 0,
                        }))
                    } else {
                        None
                    };
                    let fn_reg = self.alloc_temp()?;
                    self.cur_mut()?.record_offset(*mem_offset);
                    if property.starts_with('#') {
                        self.emit_get_private(fn_reg, lookup_reg, &property)?;
                    } else {
                        let name_idx = self.cur_mut()?.add_string_const(&property)?;
                        let ic_idx = self.cur_mut()?.add_ic()?;
                        self.cur_mut()?.emit(OpCode::GetPropIc {
                            dst: fn_reg,
                            obj: lookup_reg,
                            name_idx,
                            ic_idx,
                        });
                    }
                    (j_null, fn_reg)
                };
                let j_call_null = if optional {
                    Some(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                        val: fn_reg,
                        target: 0,
                    }))
                } else {
                    None
                };
                if is_rest_forward {
                    let call_ic_idx = self.cur_mut()?.alloc_call_ic();
                    self.cur_mut()?.emit(OpCode::CallSpreadArgs {
                        dst,
                        callee: fn_reg,
                        this_arg: this_reg,
                        call_ic_idx,
                    });
                } else if has_spread {
                    let args_arr = self.alloc_temp()?;
                    self.compile_call_args_array(args, args_arr, offset)?;
                    self.cur_mut()?.emit(OpCode::CallMethodSpread {
                        dst,
                        this_reg,
                        callee: fn_reg,
                        args_arr,
                    });
                } else {
                    let base = self.cur()?.next_reg;
                    for arg in args {
                        let r = self.alloc_temp()?;
                        if let CallArg::Value(expr) = arg {
                            self.compile_expr(expr, r)?;
                        }
                    }
                    let call_ic_idx = self.cur_mut()?.alloc_call_ic();
                    self.cur_mut()?.record_offset(offset);
                    self.cur_mut()?.emit(OpCode::CallMethod {
                        dst,
                        this_reg,
                        callee: fn_reg,
                        base,
                        argc: args.len() as u16,
                        call_ic_idx,
                    });
                    self.cur_mut()?.restore_regs(base);
                }
                if j_null.is_some() || j_call_null.is_some() {
                    let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
                    let null_target = self.cur()?.code.len() as u32;
                    if let Some(j) = j_null {
                        self.cur_mut()?.patch_jump(j, null_target);
                    }
                    if let Some(j) = j_call_null {
                        self.cur_mut()?.patch_jump(j, null_target);
                    }
                    self.cur_mut()?.emit(OpCode::LoadUndef { dst });
                    let end = self.cur()?.code.len() as u32;
                    self.cur_mut()?.patch_jump(j_end, end);
                }
                Ok(())
            }
            Expr::OptionalChain(inner)
                if !optional
                    && matches!(inner.as_ref(), Expr::Member { .. } | Expr::Index { .. }) =>
            {
                let (base, links) = flatten_optional_chain(inner);
                let Some((last, prefix)) = links.split_last() else {
                    return self.compile_call_fallback(callee, args, optional, offset, dst);
                };
                let this_reg = self.alloc_temp()?;
                let fn_reg = self.alloc_temp()?;
                let mut exit_jumps = Vec::new();
                self.compile_optional_chain_links(base, prefix, this_reg, &mut exit_jumps)?;
                match last {
                    Expr::Member {
                        property,
                        optional: mem_opt,
                        offset: mem_offset,
                        ..
                    } => {
                        if *mem_opt {
                            exit_jumps.push(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                                val: this_reg,
                                target: 0,
                            }));
                        }
                        self.cur_mut()?.record_offset(*mem_offset);
                        let property = self.names.resolve(*property).to_owned();
                        if property.starts_with('#') {
                            self.emit_get_private(fn_reg, this_reg, &property)?;
                        } else {
                            let name_idx = self.cur_mut()?.add_string_const(&property)?;
                            let ic_idx = self.cur_mut()?.add_ic()?;
                            self.cur_mut()?.emit(OpCode::GetPropIc {
                                dst: fn_reg,
                                obj: this_reg,
                                name_idx,
                                ic_idx,
                            });
                        }
                    }
                    Expr::Index {
                        index,
                        optional: idx_opt,
                        ..
                    } => {
                        if *idx_opt {
                            exit_jumps.push(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                                val: this_reg,
                                target: 0,
                            }));
                        }
                        let key_reg = self.alloc_temp()?;
                        self.compile_expr(index, key_reg)?;
                        self.cur_mut()?.emit(OpCode::GetIndex {
                            dst: fn_reg,
                            obj: this_reg,
                            key: key_reg,
                        });
                    }
                    _ => return self.compile_call_fallback(callee, args, optional, offset, dst),
                }
                let j_call = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
                let null_pc = self.cur()?.code.len() as u32;
                for j in exit_jumps {
                    self.cur_mut()?.patch_jump(j, null_pc);
                }
                self.cur_mut()?.emit(OpCode::LoadUndef { dst: this_reg });
                self.cur_mut()?.emit(OpCode::LoadUndef { dst: fn_reg });
                let call_pc = self.cur()?.code.len() as u32;
                self.cur_mut()?.patch_jump(j_call, call_pc);
                if is_rest_forward {
                    let call_ic_idx = self.cur_mut()?.alloc_call_ic();
                    self.cur_mut()?.emit(OpCode::CallSpreadArgs {
                        dst,
                        callee: fn_reg,
                        this_arg: this_reg,
                        call_ic_idx,
                    });
                } else {
                    self.emit_call_method_with_args(dst, this_reg, fn_reg, args)?;
                }
                Ok(())
            }
            _ => self.compile_call_fallback(callee, args, optional, offset, dst),
        }
    }

    fn compile_call_fallback(
        &mut self,
        callee: &Expr,
        args: &[CallArg],
        optional: bool,
        offset: u32,
        dst: u16,
    ) -> EcmaResult<()> {
        let has_spread = args.iter().any(|a| matches!(a, CallArg::Spread(_)));
        let is_rest_forward = !optional
            && args.len() == 1
            && matches!(
                &args[0],
                CallArg::Spread(Expr::Ident(r))
                    if self.cur()?.rest_forward_param.as_deref() == Some(self.names.resolve(*r))
            );
        let fn_reg = self.alloc_temp()?;
        self.compile_expr(callee, fn_reg)?;
        let j_null = if optional {
            Some(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                val: fn_reg,
                target: 0,
            }))
        } else {
            None
        };
        let is_direct_eval =
            !optional && matches!(callee, Expr::Ident(id) if *id == crate::name::NameId::EVAL);
        if is_rest_forward && !is_direct_eval {
            let this_reg = self.alloc_temp()?;
            self.cur_mut()?.emit(OpCode::LoadUndef { dst: this_reg });
            let call_ic_idx = self.cur_mut()?.alloc_call_ic();
            self.cur_mut()?.record_offset(offset);
            self.cur_mut()?.emit(OpCode::CallSpreadArgs {
                dst,
                callee: fn_reg,
                this_arg: this_reg,
                call_ic_idx,
            });
        } else if has_spread {
            let args_arr = self.alloc_temp()?;
            self.compile_call_args_array(args, args_arr, offset)?;
            let op = if is_direct_eval {
                OpCode::DirectCallSpread {
                    dst,
                    callee: fn_reg,
                    args_arr,
                }
            } else {
                OpCode::CallSpread {
                    dst,
                    callee: fn_reg,
                    args_arr,
                }
            };
            self.cur_mut()?.record_offset(offset);
            let pc = self.cur_mut()?.emit(op);
            if is_direct_eval {
                self.record_eval_env(pc)?;
            }
        } else {
            let base = self.cur()?.next_reg;
            for arg in args {
                let r = self.alloc_temp()?;
                if let CallArg::Value(expr) = arg {
                    self.compile_expr(expr, r)?;
                }
            }
            let call_ic_idx = self.cur_mut()?.alloc_call_ic();
            let op = if is_direct_eval {
                OpCode::DirectCall {
                    dst,
                    callee: fn_reg,
                    base,
                    argc: args.len() as u16,
                    call_ic_idx,
                }
            } else {
                OpCode::Call {
                    dst,
                    callee: fn_reg,
                    base,
                    argc: args.len() as u16,
                    call_ic_idx,
                }
            };
            self.cur_mut()?.record_offset(offset);
            let pc = self.cur_mut()?.emit(op);
            if is_direct_eval {
                self.record_eval_env(pc)?;
            }
            self.cur_mut()?.restore_regs(base);
        }
        if let Some(j) = j_null {
            let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
            let null_target = self.cur()?.code.len() as u32;
            self.cur_mut()?.patch_jump(j, null_target);
            self.cur_mut()?.emit(OpCode::LoadUndef { dst });
            let end = self.cur()?.code.len() as u32;
            self.cur_mut()?.patch_jump(j_end, end);
        }
        Ok(())
    }

    fn emit_call_method_with_args(
        &mut self,
        dst: u16,
        this_reg: u16,
        callee: u16,
        args: &[CallArg],
    ) -> EcmaResult<()> {
        let has_spread = args.iter().any(|a| matches!(a, CallArg::Spread(_)));
        if has_spread {
            let args_arr = self.alloc_temp()?;
            self.compile_call_args_array(args, args_arr, 0)?;
            self.cur_mut()?.emit(OpCode::CallMethodSpread {
                dst,
                this_reg,
                callee,
                args_arr,
            });
        } else {
            let base = self.cur()?.next_reg;
            for arg in args {
                let r = self.alloc_temp()?;
                if let CallArg::Value(expr) = arg {
                    self.compile_expr(expr, r)?;
                }
            }
            let call_ic_idx = self.cur_mut()?.alloc_call_ic();
            self.cur_mut()?.emit(OpCode::CallMethod {
                dst,
                this_reg,
                callee,
                base,
                argc: args.len() as u16,
                call_ic_idx,
            });
            self.cur_mut()?.restore_regs(base);
        }
        Ok(())
    }

    fn emit_call_plain_with_args(
        &mut self,
        dst: u16,
        callee: u16,
        args: &[CallArg],
    ) -> EcmaResult<()> {
        let has_spread = args.iter().any(|a| matches!(a, CallArg::Spread(_)));
        if has_spread {
            let args_arr = self.alloc_temp()?;
            self.compile_call_args_array(args, args_arr, 0)?;
            self.cur_mut()?.emit(OpCode::CallSpread {
                dst,
                callee,
                args_arr,
            });
        } else {
            let base = self.cur()?.next_reg;
            for arg in args {
                let r = self.alloc_temp()?;
                if let CallArg::Value(expr) = arg {
                    self.compile_expr(expr, r)?;
                }
            }
            let call_ic_idx = self.cur_mut()?.alloc_call_ic();
            self.cur_mut()?.emit(OpCode::Call {
                dst,
                callee,
                base,
                argc: args.len() as u16,
                call_ic_idx,
            });
            self.cur_mut()?.restore_regs(base);
        }
        Ok(())
    }

    fn compile_optional_chain(&mut self, inner: &Expr, dst: u16) -> EcmaResult<()> {
        let saved_regs = self.cur()?.next_reg;
        let (base, links) = flatten_optional_chain(inner);
        let mut exit_jumps = Vec::new();
        self.compile_optional_chain_links(base, &links, dst, &mut exit_jumps)?;
        if !exit_jumps.is_empty() {
            let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
            let exit_pc = self.cur()?.code.len() as u32;
            for j in exit_jumps {
                self.cur_mut()?.patch_jump(j, exit_pc);
            }
            self.cur_mut()?.emit(OpCode::LoadUndef { dst });
            let end_pc = self.cur()?.code.len() as u32;
            self.cur_mut()?.patch_jump(j_end, end_pc);
        }
        self.cur_mut()?.restore_regs(saved_regs);
        Ok(())
    }

    fn compile_delete_optional_chain(&mut self, inner: &Expr, dst: u16) -> EcmaResult<()> {
        let saved_regs = self.cur()?.next_reg;
        let (base, links) = flatten_optional_chain(inner);
        let mut exit_jumps = Vec::new();
        if let Some((last, prefix)) = links.split_last() {
            match last {
                Expr::Member {
                    property,
                    optional: mem_opt,
                    ..
                } => {
                    let obj_reg = self.alloc_temp()?;
                    self.compile_optional_chain_links(base, prefix, obj_reg, &mut exit_jumps)?;
                    if *mem_opt {
                        exit_jumps.push(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                            val: obj_reg,
                            target: 0,
                        }));
                    }
                    let key_reg = self.alloc_temp()?;
                    let key_idx = self.add_string_const_id(*property)?;
                    self.cur_mut()?.emit(OpCode::LoadConst {
                        dst: key_reg,
                        idx: key_idx,
                    });
                    self.cur_mut()?.emit(OpCode::DeleteProp {
                        dst,
                        obj: obj_reg,
                        key: key_reg,
                    });
                    if !exit_jumps.is_empty() {
                        let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
                        let exit_pc = self.cur()?.code.len() as u32;
                        for j in exit_jumps {
                            self.cur_mut()?.patch_jump(j, exit_pc);
                        }
                        self.cur_mut()?.emit(OpCode::LoadBool { dst, val: true });
                        let end_pc = self.cur()?.code.len() as u32;
                        self.cur_mut()?.patch_jump(j_end, end_pc);
                    }
                }
                Expr::Index {
                    index,
                    optional: idx_opt,
                    ..
                } => {
                    let obj_reg = self.alloc_temp()?;
                    self.compile_optional_chain_links(base, prefix, obj_reg, &mut exit_jumps)?;
                    if *idx_opt {
                        exit_jumps.push(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                            val: obj_reg,
                            target: 0,
                        }));
                    }
                    let key_reg = self.alloc_temp()?;
                    self.compile_expr(index, key_reg)?;
                    self.cur_mut()?.emit(OpCode::DeleteProp {
                        dst,
                        obj: obj_reg,
                        key: key_reg,
                    });
                    if !exit_jumps.is_empty() {
                        let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
                        let exit_pc = self.cur()?.code.len() as u32;
                        for j in exit_jumps {
                            self.cur_mut()?.patch_jump(j, exit_pc);
                        }
                        self.cur_mut()?.emit(OpCode::LoadBool { dst, val: true });
                        let end_pc = self.cur()?.code.len() as u32;
                        self.cur_mut()?.patch_jump(j_end, end_pc);
                    }
                }
                _ => {
                    self.compile_optional_chain_links(base, &links, dst, &mut exit_jumps)?;
                    let exit_pc = self.cur()?.code.len() as u32;
                    for j in exit_jumps {
                        self.cur_mut()?.patch_jump(j, exit_pc);
                    }
                    self.cur_mut()?.emit(OpCode::LoadBool { dst, val: true });
                }
            }
        } else {
            self.compile_expr(base, dst)?;
            self.cur_mut()?.emit(OpCode::LoadBool { dst, val: true });
        }
        self.cur_mut()?.restore_regs(saved_regs);
        Ok(())
    }

    fn compile_optional_chain_links(
        &mut self,
        base: &Expr,
        links: &[&Expr],
        cur_reg: u16,
        exit_jumps: &mut Vec<usize>,
    ) -> EcmaResult<()> {
        let mut i = 0usize;
        if matches!(base, Expr::Super)
            && let Some(first) = links.first()
        {
            match first {
                Expr::Call {
                    args,
                    optional: false,
                    offset,
                    ..
                } => {
                    self.compile_call_inner(base, args, false, *offset, cur_reg)?;
                    i = 1;
                }
                Expr::Member {
                    property,
                    optional: false,
                    offset,
                    ..
                } => {
                    if let Some(Expr::Call {
                        args,
                        optional: call_opt,
                        offset: call_offset,
                        ..
                    }) = links.get(1)
                    {
                        if *call_opt {
                            if let Some(super_ctx) = self.cur()?.super_ctx.clone() {
                                let link_regs = self.cur()?.next_reg;
                                let this_reg = self.alloc_temp()?;
                                let base_reg = self.alloc_temp()?;
                                let fn_reg = self.alloc_temp()?;
                                self.emit_super_base(&super_ctx, base_reg)?;
                                self.emit_load_this(this_reg)?;
                                let name_idx = self.add_string_const_id(*property)?;
                                let ic_idx = self.cur_mut()?.add_ic()?;
                                self.cur_mut()?.record_offset(*offset);
                                self.cur_mut()?.emit(OpCode::GetPropIc {
                                    dst: fn_reg,
                                    obj: base_reg,
                                    name_idx,
                                    ic_idx,
                                });
                                exit_jumps.push(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                                    val: fn_reg,
                                    target: 0,
                                }));
                                self.cur_mut()?.record_offset(*call_offset);
                                self.emit_call_method_with_args(cur_reg, this_reg, fn_reg, args)?;
                                self.cur_mut()?.restore_regs(link_regs);
                            } else {
                                self.compile_call_inner(first, args, true, *call_offset, cur_reg)?;
                            }
                        } else {
                            self.compile_call_inner(first, args, false, *call_offset, cur_reg)?;
                        }
                        i = 2;
                    } else {
                        let prop = self.names.resolve(*property).to_owned();
                        self.compile_member(base, &prop, false, *offset, cur_reg)?;
                        i = 1;
                    }
                }
                Expr::Index {
                    index,
                    optional: false,
                    offset,
                    ..
                } => {
                    if let Some(Expr::Call {
                        args,
                        optional: call_opt,
                        offset: call_offset,
                        ..
                    }) = links.get(1)
                    {
                        if *call_opt {
                            if let Some(super_ctx) = self.cur()?.super_ctx.clone() {
                                let link_regs = self.cur()?.next_reg;
                                let this_reg = self.alloc_temp()?;
                                let base_reg = self.alloc_temp()?;
                                let key_reg = self.alloc_temp()?;
                                let fn_reg = self.alloc_temp()?;
                                self.emit_super_base(&super_ctx, base_reg)?;
                                self.emit_load_this(this_reg)?;
                                self.compile_expr(index, key_reg)?;
                                self.cur_mut()?.record_offset(*offset);
                                self.cur_mut()?.emit(OpCode::GetIndex {
                                    dst: fn_reg,
                                    obj: base_reg,
                                    key: key_reg,
                                });
                                exit_jumps.push(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                                    val: fn_reg,
                                    target: 0,
                                }));
                                self.cur_mut()?.record_offset(*call_offset);
                                self.emit_call_method_with_args(cur_reg, this_reg, fn_reg, args)?;
                                self.cur_mut()?.restore_regs(link_regs);
                            } else {
                                self.compile_call_inner(first, args, true, *call_offset, cur_reg)?;
                            }
                        } else {
                            self.compile_call_inner(first, args, false, *call_offset, cur_reg)?;
                        }
                        i = 2;
                    } else {
                        self.compile_index(base, index, false, *offset, cur_reg)?;
                        i = 1;
                    }
                }
                _ => self.compile_expr(base, cur_reg)?,
            }
        } else if let Expr::OptionalChain(inner) = base
            && matches!(inner.as_ref(), Expr::Member { .. } | Expr::Index { .. })
            && let Some(Expr::Call {
                args,
                optional: true,
                ..
            }) = links.first()
        {
            let link_regs = self.cur()?.next_reg;
            let (inner_base, inner_links) = flatten_optional_chain(inner);
            if let Some((last, prefix)) = inner_links.split_last() {
                let this_reg = self.alloc_temp()?;
                let fn_reg = self.alloc_temp()?;
                self.compile_optional_chain_links(inner_base, prefix, this_reg, exit_jumps)?;
                match last {
                    Expr::Member {
                        property,
                        optional: mem_opt,
                        offset: mem_offset,
                        ..
                    } => {
                        if *mem_opt {
                            exit_jumps.push(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                                val: this_reg,
                                target: 0,
                            }));
                        }
                        self.cur_mut()?.record_offset(*mem_offset);
                        let property = self.names.resolve(*property).to_owned();
                        if property.starts_with('#') {
                            self.emit_get_private(fn_reg, this_reg, &property)?;
                        } else {
                            let name_idx = self.cur_mut()?.add_string_const(&property)?;
                            let ic_idx = self.cur_mut()?.add_ic()?;
                            self.cur_mut()?.emit(OpCode::GetPropIc {
                                dst: fn_reg,
                                obj: this_reg,
                                name_idx,
                                ic_idx,
                            });
                        }
                    }
                    Expr::Index {
                        index,
                        optional: idx_opt,
                        ..
                    } => {
                        if *idx_opt {
                            exit_jumps.push(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                                val: this_reg,
                                target: 0,
                            }));
                        }
                        let key_reg = self.alloc_temp()?;
                        self.compile_expr(index, key_reg)?;
                        self.cur_mut()?.emit(OpCode::GetIndex {
                            dst: fn_reg,
                            obj: this_reg,
                            key: key_reg,
                        });
                    }
                    _ => {}
                }
                exit_jumps.push(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                    val: fn_reg,
                    target: 0,
                }));
                self.emit_call_method_with_args(cur_reg, this_reg, fn_reg, args)?;
                self.cur_mut()?.restore_regs(link_regs);
                i = 1;
            } else {
                self.cur_mut()?.restore_regs(link_regs);
                self.compile_expr(base, cur_reg)?;
            }
        } else if let Expr::Ident(id) = base
            && let Some(max_depth) = self.with_check_depth(self.names.resolve(*id))
            && let Some(Expr::Call {
                args,
                optional,
                offset,
                ..
            }) = links.first()
        {
            let name = self.names.resolve(*id).to_owned();
            let link_regs = self.cur()?.next_reg;
            let hit_reg = self.alloc_temp()?;
            let this_reg = self.alloc_temp()?;
            let fn_reg = self.alloc_temp()?;
            let name_idx = self.cur_mut()?.add_string_const(&name)?;
            self.emit_has_with(hit_reg, name_idx, this_reg, max_depth)?;
            let j_miss = self.cur_mut()?.emit(OpCode::JumpIfFalse {
                cond: hit_reg,
                target: 0,
            });
            self.emit_with_get(fn_reg, this_reg, name_idx, &name)?;
            self.emit_with_call_this(hit_reg, this_reg)?;
            let j_resolved = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
            let miss_pc = self.cur()?.code.len() as u32;
            self.cur_mut()?.patch_jump(j_miss, miss_pc);
            self.emit_read_ident_lexical(&name, fn_reg)?;
            self.cur_mut()?.emit(OpCode::LoadUndef { dst: this_reg });
            let resolved_pc = self.cur()?.code.len() as u32;
            self.cur_mut()?.patch_jump(j_resolved, resolved_pc);

            // Both lookups share one copy of the arguments. Compiling them once per
            // lookup would double the bytecode for every level of nested optional calls.
            if *optional {
                exit_jumps.push(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                    val: fn_reg,
                    target: 0,
                }));
            }
            let is_direct_eval = !*optional && name == "eval";
            if is_direct_eval {
                let has_spread = args.iter().any(|a| matches!(a, CallArg::Spread(_)));
                let base = self.cur()?.next_reg;
                let (call, eval_call) = if has_spread {
                    let args_arr = self.alloc_temp()?;
                    self.compile_call_args_array(args, args_arr, *offset)?;
                    (
                        OpCode::CallMethodSpread {
                            dst: cur_reg,
                            this_reg,
                            callee: fn_reg,
                            args_arr,
                        },
                        OpCode::DirectCallSpread {
                            dst: cur_reg,
                            callee: fn_reg,
                            args_arr,
                        },
                    )
                } else {
                    for arg in args {
                        let r = self.alloc_temp()?;
                        if let CallArg::Value(expr) = arg {
                            self.compile_expr(expr, r)?;
                        }
                    }
                    let call_ic_idx = self.cur_mut()?.alloc_call_ic();
                    (
                        OpCode::CallMethod {
                            dst: cur_reg,
                            this_reg,
                            callee: fn_reg,
                            base,
                            argc: args.len() as u16,
                            call_ic_idx,
                        },
                        OpCode::DirectCall {
                            dst: cur_reg,
                            callee: fn_reg,
                            base,
                            argc: args.len() as u16,
                            call_ic_idx,
                        },
                    )
                };
                let j_eval = self.cur_mut()?.emit(OpCode::JumpIfFalse {
                    cond: hit_reg,
                    target: 0,
                });
                self.cur_mut()?.emit(call);
                let j_end = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
                let eval_pc = self.cur()?.code.len() as u32;
                self.cur_mut()?.patch_jump(j_eval, eval_pc);
                let pc = self.cur_mut()?.emit(eval_call);
                self.record_eval_env(pc)?;
                let end_pc = self.cur()?.code.len() as u32;
                self.cur_mut()?.patch_jump(j_end, end_pc);
                self.cur_mut()?.restore_regs(base);
            } else {
                self.emit_call_method_with_args(cur_reg, this_reg, fn_reg, args)?;
            }
            self.cur_mut()?.restore_regs(link_regs);
            i = 1;
        } else {
            self.compile_expr(base, cur_reg)?;
        }

        while i < links.len() {
            let link_regs = self.cur()?.next_reg;
            match links[i] {
                Expr::Member {
                    property, optional, ..
                } => {
                    if *optional {
                        exit_jumps.push(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                            val: cur_reg,
                            target: 0,
                        }));
                    }
                    if let Some(Expr::Call {
                        args,
                        optional: call_opt,
                        ..
                    }) = links.get(i + 1)
                    {
                        let property = self.names.resolve(*property).to_owned();
                        let fn_reg = self.alloc_temp()?;
                        if property.starts_with('#') {
                            self.emit_get_private(fn_reg, cur_reg, &property)?;
                        } else {
                            let name_idx = self.cur_mut()?.add_string_const(&property)?;
                            let ic_idx = self.cur_mut()?.add_ic()?;
                            self.cur_mut()?.emit(OpCode::GetPropIc {
                                dst: fn_reg,
                                obj: cur_reg,
                                name_idx,
                                ic_idx,
                            });
                        }
                        if *call_opt {
                            exit_jumps.push(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                                val: fn_reg,
                                target: 0,
                            }));
                        }
                        self.emit_call_method_with_args(cur_reg, cur_reg, fn_reg, args)?;
                        i += 2;
                    } else {
                        let property = self.names.resolve(*property).to_owned();
                        if property.starts_with('#') {
                            self.emit_get_private(cur_reg, cur_reg, &property)?;
                        } else {
                            let name_idx = self.cur_mut()?.add_string_const(&property)?;
                            let ic_idx = self.cur_mut()?.add_ic()?;
                            self.cur_mut()?.emit(OpCode::GetPropIc {
                                dst: cur_reg,
                                obj: cur_reg,
                                name_idx,
                                ic_idx,
                            });
                        }
                        i += 1;
                    }
                }
                Expr::Index {
                    index, optional, ..
                } => {
                    if *optional {
                        exit_jumps.push(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                            val: cur_reg,
                            target: 0,
                        }));
                    }
                    let key_reg = self.alloc_temp()?;
                    self.compile_expr(index, key_reg)?;
                    if let Some(Expr::Call {
                        args,
                        optional: call_opt,
                        ..
                    }) = links.get(i + 1)
                    {
                        let fn_reg = self.alloc_temp()?;
                        self.cur_mut()?.emit(OpCode::GetIndex {
                            dst: fn_reg,
                            obj: cur_reg,
                            key: key_reg,
                        });
                        if *call_opt {
                            exit_jumps.push(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                                val: fn_reg,
                                target: 0,
                            }));
                        }
                        self.emit_call_method_with_args(cur_reg, cur_reg, fn_reg, args)?;
                        i += 2;
                    } else {
                        self.cur_mut()?.emit(OpCode::GetIndex {
                            dst: cur_reg,
                            obj: cur_reg,
                            key: key_reg,
                        });
                        i += 1;
                    }
                }
                Expr::Call { args, optional, .. } => {
                    if *optional {
                        exit_jumps.push(self.cur_mut()?.emit(OpCode::JumpIfNullish {
                            val: cur_reg,
                            target: 0,
                        }));
                    }
                    self.emit_call_plain_with_args(cur_reg, cur_reg, args)?;
                    i += 1;
                }
                _ => {
                    i += 1;
                }
            }
            self.cur_mut()?.restore_regs(link_regs);
        }
        Ok(())
    }
}

fn flatten_optional_chain(mut expr: &Expr) -> (&Expr, Vec<&Expr>) {
    let mut links = Vec::new();
    loop {
        match expr {
            Expr::Member { object, .. } | Expr::Index { object, .. } => {
                links.push(expr);
                expr = object;
            }
            Expr::Call { callee, .. } => {
                links.push(expr);
                expr = callee;
            }
            _ => break,
        }
    }
    links.reverse();
    (expr, links)
}

impl Compiler {
    fn compile_new(
        &mut self,
        callee: &Expr,
        args: &[CallArg],
        offset: u32,
        dst: u16,
    ) -> EcmaResult<()> {
        let saved_regs = self.cur()?.next_reg;
        let ctor_reg = self.alloc_temp()?;
        self.compile_expr(callee, ctor_reg)?;
        let has_spread = args.iter().any(|a| matches!(a, CallArg::Spread(_)));
        if has_spread {
            let args_arr = self.alloc_temp()?;
            self.compile_call_args_array(args, args_arr, offset)?;
            self.cur_mut()?.record_offset(offset);
            self.cur_mut()?.emit(OpCode::NewSpread {
                dst,
                callee: ctor_reg,
                args_arr,
            });
        } else {
            let base = self.cur()?.next_reg;
            for arg in args {
                let r = self.alloc_temp()?;
                if let CallArg::Value(expr) = arg {
                    self.compile_expr(expr, r)?;
                }
            }
            self.cur_mut()?.record_offset(offset);
            self.cur_mut()?.emit(OpCode::New {
                dst,
                callee: ctor_reg,
                base,
                argc: args.len() as u16,
            });
        }
        self.cur_mut()?.restore_regs(saved_regs);
        Ok(())
    }
}
