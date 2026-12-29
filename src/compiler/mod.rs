//! Register bytecode compiler translating AST nodes into [`FunctionProto`](crate::bytecode::FunctionProto)s.

mod expr;
mod pattern;
mod scope;
mod stmt;

pub use scope::Compiler;
pub(crate) use scope::EvalCaller;
