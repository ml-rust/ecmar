//! ECMAScript recursive-descent statement and Pratt expression parser.

mod expr;
mod pattern;
mod stmt;

pub use stmt::{ParseMode, Parser, SkipTable};
