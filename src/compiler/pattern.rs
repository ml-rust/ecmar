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
            Pattern::Ident(name) => match kind {
                Some(k) => self.emit_declare_and_store(k, name, val_reg),
                None => self.emit_assign_ident(name, val_reg),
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
        if self.cur()?.is_script {
            let name_idx = self.cur_mut()?.add_string_const(name)?;
            self.cur_mut()?.emit(OpCode::SetGlobal {
                name_idx,
                src: val_reg,
            });
            Ok(())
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
            if self.cur()?.closure_loop_depth > 0 && matches!(kind, VarKind::Let | VarKind::Const) {
                self.emit_box_local(local_reg)?;
            }
            if local_reg != val_reg {
                self.cur_mut()?.emit(OpCode::Move {
                    dst: local_reg,
                    src: val_reg,
                });
            }
            if self.is_module && self.funcs.len() == 1 && self.cur()?.scope_depth == 0 {
                self.sync_module_export_if_needed(name, local_reg)?;
            }
            Ok(())
        }
    }

    pub(super) fn emit_default_if_undef(
        &mut self,
        target_reg: u16,
        default: &Expr,
    ) -> EcmaResult<()> {
        let j_undef = self.cur_mut()?.emit(OpCode::JumpIfUndef {
            val: target_reg,
            target: 0,
        });
        let j_done = self.cur_mut()?.emit(OpCode::Jump { target: 0 });
        let def_start = self.cur()?.code.len() as u32;
        self.cur_mut()?.patch_jump(j_undef, def_start);
        self.compile_expr(default, target_reg)?;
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
        let mut idx_scratch: Option<u16> = None;
        let mut elem_scratch: Option<u16> = None;
        for (i, elem) in elems.iter().enumerate() {
            if elem.is_rest {
                let Some(pat) = &elem.pattern else {
                    break;
                };
                let rest_reg = match elem_scratch {
                    Some(r) => r,
                    None => self.alloc_temp()?,
                };
                self.cur_mut()?.emit(OpCode::ArraySlice {
                    dst: rest_reg,
                    arr: arr_reg,
                    start: i as u16,
                });
                self.emit_bind_pattern(pat, rest_reg, kind)?;
                break;
            }
            let Some(pat) = &elem.pattern else {
                continue;
            };
            let idx_reg = match idx_scratch {
                Some(r) => r,
                None => {
                    let r = self.alloc_temp()?;
                    idx_scratch = Some(r);
                    r
                }
            };
            self.cur_mut()?.emit(OpCode::LoadSmi {
                dst: idx_reg,
                val: i as i32,
            });
            let elem_reg = match elem_scratch {
                Some(r) => r,
                None => {
                    let r = self.alloc_temp()?;
                    elem_scratch = Some(r);
                    r
                }
            };
            self.cur_mut()?.emit(OpCode::GetIndex {
                dst: elem_reg,
                obj: arr_reg,
                key: idx_reg,
            });
            if let Some(default) = &elem.default {
                self.emit_default_if_undef(elem_reg, default)?;
            }
            self.emit_bind_pattern(pat, elem_reg, kind)?;
        }
        Ok(())
    }

    fn emit_bind_object(
        &mut self,
        props: &[ObjectPatProp],
        obj_reg: u16,
        kind: Option<VarKind>,
    ) -> EcmaResult<()> {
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
                } => {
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
                        self.emit_default_if_undef(val_reg, def)?;
                    }
                    self.emit_bind_pattern(pattern, val_reg, kind)?;
                }
                ObjectPatProp::Rest(name) => {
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
                    match kind {
                        Some(k) => self.emit_declare_and_store(k, name, rest_reg)?,
                        None => self.emit_assign_ident(name, rest_reg)?,
                    }
                }
            }
        }
        Ok(())
    }
}
