//! Destructuring pattern bytecode compilation helpers.

use crate::ast::{ArrayPatElem, Expr, ObjectPatProp, Pattern, VarKind};
use crate::bytecode::OpCode;
use crate::compiler::scope::Compiler;
use crate::error::EcmaResult;

impl Compiler {
    /// Binds the value currently in `val_reg` to `pattern`.
    ///
    /// When `kind` is `Some(k)`, declares fresh local/global bindings.
    /// When `kind` is `None`, assigns to existing bindings.
    pub(super) fn emit_bind_pattern(
        &mut self,
        pattern: &Pattern,
        val_reg: u16,
        kind: Option<VarKind>,
    ) -> EcmaResult<()> {
        match pattern {
            Pattern::Ident(id) => match kind {
                Some(k) => {
                    let is_lexical = matches!(
                        k,
                        VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing
                    );
                    if !self.cur()?.is_script && !self.is_module {
                        let local_reg = if k == VarKind::Var {
                            let frame_idx = self.funcs.len().saturating_sub(1);
                            match self.resolve_local_at_id(frame_idx, *id) {
                                Some((r, _)) => r,
                                None => self.declare_local_id(*id, false)?,
                            }
                        } else {
                            match self.lookup_local_in_scope_id(*id) {
                                Some((r, _)) => r,
                                None => self.declare_local_id(*id, k == VarKind::Const)?,
                            }
                        };
                        if local_reg != val_reg {
                            self.cur_mut()?.emit(OpCode::Move {
                                dst: local_reg,
                                src: val_reg,
                            });
                        }
                        self.emit_sync_local(local_reg)?;
                        if is_lexical {
                            self.set_local_tdz(local_reg, false);
                        }
                        return Ok(());
                    }
                    let name = self.names.resolve(*id).to_owned();
                    self.emit_declare_and_store(k, &name, val_reg)
                }
                None => {
                    if self.funcs.len() > 1
                        && self
                            .funcs
                            .first()
                            .is_some_and(|r| r.is_script && r.script_tdz.contains(id))
                    {
                        let name = self.names.resolve(*id).to_owned();
                        if self.is_enclosing_script_tdz(&name)
                            && let Some(flag) = self.resolve_script_tdz_flag(&name)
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
                                c.emit_throw_tdz(&name)?;
                                let ok_pc = c.cur()?.code.len() as u32;
                                c.cur_mut()?.patch_jump(j_ok, ok_pc);
                                Ok(())
                            })?;
                        }
                    }
                    self.emit_write_ident_id(*id, val_reg)
                }
            },
            Pattern::Array(elems) => self.emit_bind_array(elems, val_reg, kind),
            Pattern::Object(props) => self.emit_bind_object(props, val_reg, kind),
        }
    }

    pub(super) fn emit_declare_and_store(
        &mut self,
        kind: VarKind,
        name: &str,
        val_reg: u16,
    ) -> EcmaResult<()> {
        let is_lexical = matches!(
            kind,
            VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing
        );
        if self.cur()?.is_script {
            if is_lexical {
                let name_idx = self.cur_mut()?.add_string_const(name)?;
                self.cur_mut()?.emit(OpCode::SetGlobal {
                    name_idx,
                    src: val_reg,
                });
                self.clear_script_tdz(name);
                Ok(())
            } else {
                self.emit_set_script_var(name, val_reg)
            }
        } else {
            let local_reg = if kind == VarKind::Var {
                let frame_idx = self.funcs.len().saturating_sub(1);
                match self.resolve_local_at(frame_idx, name) {
                    Some((r, _)) => r,
                    None => self.declare_local(name, false)?,
                }
            } else {
                match self.lookup_local_in_scope(name) {
                    Some((r, _)) => r,
                    None => self.declare_local(name, kind == VarKind::Const)?,
                }
            };
            if local_reg != val_reg {
                self.cur_mut()?.emit(OpCode::Move {
                    dst: local_reg,
                    src: val_reg,
                });
            }
            self.emit_sync_local(local_reg)?;
            if is_lexical {
                self.set_local_tdz(local_reg, false);
            }
            if self.is_module && self.funcs.len() == 1 && self.cur()?.scope_depth == 0 {
                self.sync_module_export_if_needed(name, local_reg)?;
            }
            Ok(())
        }
    }

    pub(super) fn emit_default_if_undef_named(
        &mut self,
        target_reg: u16,
        default: &Expr,
        inferred_name: Option<&str>,
    ) -> EcmaResult<()> {
        let j_undef = self.cur_mut()?.emit(OpCode::JumpIfUndef {
            val: target_reg,
            target: 0,
        });
        let j_done = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
        let def_start = self.cur()?.code.len() as u32;
        self.cur_mut()?.patch_jump(j_undef, def_start);
        match (default, inferred_name) {
            (Expr::Function(func), Some(name))
                if func.name.is_none_or(|id| id == crate::name::NameId::EMPTY) =>
            {
                let mut named = func.clone();
                named.name = Some(self.names.intern(name));
                self.compile_func_value(&named, target_reg)?;
            }
            (Expr::Class(class), Some(name)) if class.name.as_deref().is_none_or(str::is_empty) => {
                let has_static_name = class.methods.iter().any(|m| {
                    m.is_static && !m.is_private && m.computed_key.is_none() && m.name == "name"
                }) || class.fields.iter().any(|f| {
                    f.is_static && !f.is_private && f.computed_key.is_none() && f.name == "name"
                });
                let class_name = (!has_static_name).then_some(name);
                self.compile_class_value_named(class, target_reg, class_name)?;
            }
            _ => {
                self.compile_expr(default, target_reg)?;
            }
        }
        let end = self.cur()?.code.len() as u32;
        self.cur_mut()?.patch_jump(j_done, end);
        Ok(())
    }

    fn emit_bind_array(
        &mut self,
        elems: &[ArrayPatElem],
        arr_reg: u16,
        kind: Option<VarKind>,
    ) -> EcmaResult<()> {
        let saved_regs = self.cur()?.next_reg;
        let iter_reg = self.cur_mut()?.alloc_pinned_reg()?;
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

        let needs_try = self.cur()?.is_script
            || self.cur()?.is_generator
            || kind.is_none()
            || elems.iter().any(|e| {
                e.is_rest
                    || e.default.is_some()
                    || !matches!(e.pattern, None | Some(Pattern::Ident(_)))
            });
        let push_idx = needs_try
            .then(|| {
                self.cur_mut().map(|cur| {
                    cur.emit(OpCode::PushTry {
                        catch_target: u32::MAX,
                        catch_reg,
                        finally_target: u32::MAX,
                    })
                })
            })
            .transpose()?;

        let mut has_rest = false;
        for elem in elems {
            if elem.is_rest {
                has_rest = true;
                let Some(pat) = &elem.pattern else {
                    break;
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
                self.emit_bind_pattern(pat, rest_reg, kind)?;
                break;
            }
            let Some(pat) = &elem.pattern else {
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
                continue;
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
            if let Some(default) = &elem.default {
                let inferred = match pat {
                    Pattern::Ident(id) => Some(self.names.resolve(*id).to_owned()),
                    _ => None,
                };
                self.emit_default_if_undef_named(elem_reg, default, inferred.as_deref())?;
            }
            self.emit_bind_pattern(pat, elem_reg, kind)?;
        }

        if let Some(push_idx) = push_idx {
            self.emit_array_iter_close_handlers(
                push_idx, iter_reg, done_reg, step_reg, catch_reg, has_rest,
            )?;
        } else {
            let ret_name = self.cur_mut()?.add_string_const("return")?;
            self.emit_iter_close_checked(iter_reg, done_reg, step_reg, ret_name)?;
        }
        self.cur_mut()?.restore_regs(saved_regs);
        Ok(())
    }

    fn emit_bind_object(
        &mut self,
        props: &[ObjectPatProp],
        obj_reg: u16,
        kind: Option<VarKind>,
    ) -> EcmaResult<()> {
        let j_nullish = self.cur_mut()?.emit(OpCode::JumpIfNullish {
            val: obj_reg,
            target: 0,
        });
        let j_ok = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
        let err_pc = self.cur()?.code.len() as u32;
        self.cur_mut()?.patch_jump(j_nullish, err_pc);
        if let Some(ObjectPatProp::Key { offset, .. }) = props.first() {
            self.cur_mut()?.record_offset(*offset);
        }
        let msg_idx = self
            .cur_mut()?
            .add_string_const("Cannot destructure null or undefined")?;
        self.cur_mut()?.emit(OpCode::ThrowTypeError { msg_idx });
        let ok_pc = self.cur()?.code.len() as u32;
        self.cur_mut()?.patch_jump(j_ok, ok_pc);

        let has_rest = props.iter().any(|p| matches!(p, ObjectPatProp::Rest(_)));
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
        let mut val_scratch: Option<u16> = None;
        let mut key_scratch: Option<u16> = None;

        for prop in props {
            match prop {
                ObjectPatProp::Key {
                    key,
                    computed,
                    pattern,
                    default,
                    offset,
                } => {
                    self.cur_mut()?.record_offset(*offset);
                    let val_reg = match val_scratch {
                        Some(r) => r,
                        None => {
                            let r = self.alloc_temp()?;
                            val_scratch = Some(r);
                            r
                        }
                    };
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
                            let k_reg = match key_scratch {
                                Some(r) => r,
                                None => {
                                    let r = self.alloc_temp()?;
                                    key_scratch = Some(r);
                                    r
                                }
                            };
                            self.cur_mut()?.emit(OpCode::LoadConst {
                                dst: k_reg,
                                idx: name_idx,
                            });
                            self.cur_mut()?.emit(OpCode::ArrayPush { arr, val: k_reg });
                        }
                    } else {
                        let key_reg = match key_scratch {
                            Some(r) => r,
                            None => {
                                let r = self.alloc_temp()?;
                                key_scratch = Some(r);
                                r
                            }
                        };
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
                    if let Some(def) = default {
                        let inferred = match pattern {
                            Pattern::Ident(id) => Some(self.names.resolve(*id).to_owned()),
                            _ => None,
                        };
                        self.emit_default_if_undef_named(val_reg, def, inferred.as_deref())?;
                    }
                    self.emit_bind_pattern(pattern, val_reg, kind)?;
                }
                ObjectPatProp::Rest(id) => {
                    let rest_reg = match val_scratch {
                        Some(r) => r,
                        None => {
                            let r = self.alloc_temp()?;
                            val_scratch = Some(r);
                            r
                        }
                    };
                    let excl = exclude_arr.unwrap_or(0);
                    self.cur_mut()?.emit(OpCode::ObjectRest {
                        dst: rest_reg,
                        src: obj_reg,
                        exclude_arr: excl,
                    });
                    let name = self.names.resolve(*id).to_owned();
                    match kind {
                        Some(k) => self.emit_declare_and_store(k, &name, rest_reg)?,
                        None => self.emit_assign_ident(&name, rest_reg)?,
                    }
                }
            }
        }
        Ok(())
    }
}
