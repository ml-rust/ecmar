//! Abstract syntax tree definitions for ECMAScript programs.

use crate::name::{NameId, NameTable};

/// Complete parsed ECMAScript program.
#[derive(Debug, Clone)]
pub struct Program {
    /// Top-level statements in source order.
    pub body: Vec<Stmt>,
    /// Whether the program was parsed as an ES module.
    pub is_module: bool,
    /// Arena of interned identifiers, property names, and bindings referenced by this AST.
    pub names: NameTable,
}

/// Binding declaration kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarKind {
    /// `let`
    Let,
    /// `const`
    Const,
    /// `var`
    Var,
    /// `using`
    Using,
    /// `await using`
    AwaitUsing,
}

/// Binding destructuring pattern used in declarations, parameters, and loops.
#[derive(Debug, Clone)]
pub enum Pattern {
    /// Simple identifier binding `x`.
    Ident(NameId),
    /// Array destructuring pattern `[a, b = 1, ...rest]`.
    Array(Vec<ArrayPatElem>),
    /// Object destructuring pattern `{ x, y: z = 2, ...others }`.
    Object(Vec<ObjectPatProp>),
}

/// Element inside an array destructuring pattern.
#[derive(Debug, Clone)]
pub struct ArrayPatElem {
    /// Target binding pattern (`None` for elided slots).
    pub pattern: Option<Pattern>,
    /// Optional default value expression.
    pub default: Option<Expr>,
    /// Whether this element is a `...rest` element.
    pub is_rest: bool,
}

/// Property entry inside an object destructuring pattern.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum ObjectPatProp {
    /// Named or computed key binding (`x`, `y: z = 2`, `[k]: v`).
    Key {
        /// Property key expression.
        key: Expr,
        /// Whether the key is computed (`[k]`).
        computed: bool,
        /// Target binding pattern.
        pattern: Pattern,
        /// Optional default value expression.
        default: Option<Expr>,
        /// Byte offset of the property key in source (`u32::MAX` if synthetic).
        offset: u32,
    },
    /// Rest property `...others` capturing remaining enumerable own keys.
    Rest(NameId),
}

/// Function parameter with optional default expression or rest flag.
#[derive(Debug, Clone)]
pub struct Param {
    /// Parameter binding pattern.
    pub pattern: Pattern,
    /// Optional default value expression.
    pub default: Option<Expr>,
    /// Whether this is a `...rest` parameter.
    pub is_rest: bool,
}

/// Bitflag: function body contains a direct `eval(...)` call.
pub const PREPARSE_FLAG_HAS_DIRECT_EVAL: u8 = 1 << 0;
/// Bitflag: function body contains a `with (...)` statement.
pub const PREPARSE_FLAG_HAS_WITH: u8 = 1 << 1;
/// Bitflag: function body references `arguments` (or inherits from arrow body).
pub const PREPARSE_FLAG_USES_ARGUMENTS: u8 = 1 << 2;
/// Bitflag: function body references `this` (or inherits from arrow body).
pub const PREPARSE_FLAG_USES_THIS: u8 = 1 << 3;
/// Bitflag: function body references `super` (or inherits from arrow body).
pub const PREPARSE_FLAG_USES_SUPER: u8 = 1 << 4;
/// Bitflag: function body references `new.target` (or inherits from arrow body).
pub const PREPARSE_FLAG_USES_NEW_TARGET: u8 = 1 << 5;
/// Bitflag: function body contains a nested `function` declaration (at any depth).
pub const PREPARSE_FLAG_HAS_NESTED_FN_DECL: u8 = 1 << 6;
/// Bitflag: function body contains a private identifier (`#name`).
pub const PREPARSE_FLAG_HAS_PRIVATE: u8 = 1 << 7;

/// Syntax- and scope-checked function body deferred as a source byte range without an AST.
#[derive(Debug, Clone)]
pub struct PreparsedBody {
    /// Byte offset of the opening `{` in the script source.
    pub body_start: u32,
    /// Byte offset immediately after the closing `}` in the script source.
    pub body_end: u32,
    /// 1-based line number of the opening `{` in the script source.
    pub body_start_line: u32,
    /// 1-based column number of the opening `{` in the script source.
    pub body_start_col: u32,
    /// 1-based line number immediately after the closing `}`.
    pub body_end_line: u32,
    /// 1-based column number immediately after the closing `}`.
    pub body_end_col: u32,
    /// Whether the function body is strict mode (inherited or via `"use strict"`).
    pub is_strict: bool,
    /// Packed `PREPARSE_FLAG_*` bits summarizing dynamic/lexical features inside the body.
    pub flags: u8,
    /// Top-level `var`, lexical (`let`/`const`/`class`/`using`), and hoisted `function` names.
    pub declared_names: Box<[NameId]>,
    /// Free identifier names referenced inside the body (excluding local `var`/`let`/`const` and params).
    pub free_idents: Box<[NameId]>,
    /// Direct nested function bodies inside this body, sorted by `body_start` for O(1) cursor skipping.
    pub inner_functions: Box<[PreparsedBody]>,
    /// Private identifier names referenced inside the body (or nested functions) that were not
    /// declared by an inner class inside this body.
    pub private_refs: Box<[NameId]>,
    /// Number of top-level statements inside the body.
    pub stmt_count: u32,
}

/// Function or arrow-function body.
#[derive(Debug, Clone)]
pub struct FuncDecl {
    /// Optional function name.
    pub name: Option<NameId>,
    /// Parameter list.
    pub params: std::sync::Arc<[Param]>,
    /// Function body statements.
    pub body: std::sync::Arc<[Stmt]>,
    /// Whether the function is marked `async`.
    pub is_async: bool,
    /// Whether the function is a generator (`function*`).
    pub is_generator: bool,
    /// Whether the function is an arrow function (lexical `this`).
    pub is_arrow: bool,
    /// Whether the function is a concise method or accessor (non-constructor, no `.prototype`).
    pub is_method: bool,
    /// Byte offset span `(start, end)` in the original source text (`(0, 0)` if synthetic).
    pub source_span: (u32, u32),
    /// Optional preparsed source range when body AST construction was deferred.
    pub preparsed: Option<Box<PreparsedBody>>,
}

/// Kind of method declared inside a `class` body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MethodKind {
    /// Regular method or constructor.
    Normal,
    /// Getter accessor `get foo()`.
    Getter,
    /// Setter accessor `set foo(v)`.
    Setter,
}

/// Method definition inside a `class` body.
#[derive(Debug, Clone)]
pub struct ClassMethod {
    /// Method name (`"constructor"` for constructor; includes `#` if private).
    pub name: String,
    /// Optional computed key expression (`[Symbol.iterator]() {}`).
    pub computed_key: Option<Expr>,
    /// Underlying function definition.
    pub func: FuncDecl,
    /// Whether the method is marked `static`.
    pub is_static: bool,
    /// Whether the method is private (`#method`).
    pub is_private: bool,
    /// Method kind (normal, getter, or setter).
    pub kind: MethodKind,
}

/// Field initializer inside a `class` body.
#[derive(Debug, Clone)]
pub struct ClassField {
    /// Field name (includes leading `#` for private fields).
    pub name: String,
    /// Optional computed key expression (`[expr] = init`).
    pub computed_key: Option<Expr>,
    /// Optional initializer expression.
    pub init: Option<Expr>,
    /// Whether the field is marked `static`.
    pub is_static: bool,
    /// Whether the field is private (`#field`).
    pub is_private: bool,
}

/// `class` declaration or expression.
#[derive(Debug, Clone)]
pub struct ClassDecl {
    /// Optional class name.
    pub name: Option<String>,
    /// Optional superclass expression.
    pub super_class: Option<Box<Expr>>,
    /// Declared methods and constructor.
    pub methods: Vec<ClassMethod>,
    /// Declared public and private fields.
    pub fields: Vec<ClassField>,
    /// Declared `static { ... }` initializer blocks.
    pub static_blocks: Vec<Vec<Stmt>>,
    /// Source declaration order of static elements: `true` for the next static
    /// field in `fields`, `false` for the next block in `static_blocks`.
    pub static_order: Vec<bool>,
    /// Byte offset span `(start, end)` in the original source text (`(0, 0)` if synthetic).
    pub source_span: (u32, u32),
}

/// `case` or `default` clause inside a `switch` statement.
#[derive(Debug, Clone)]
pub struct SwitchCase {
    /// Case test expression (`None` for `default:`).
    pub test: Option<Expr>,
    /// Statements belonging to this case clause.
    pub body: Vec<Stmt>,
}

/// `try` / `catch` / `finally` statement.
#[derive(Debug, Clone)]
pub struct TryStmt {
    /// Statements executed inside the `try` block.
    pub block: Vec<Stmt>,
    /// Optional catch binding identifier.
    pub catch_param: Option<String>,
    /// Optional `catch` block body.
    pub catch_body: Option<Vec<Stmt>>,
    /// Optional `finally` block body.
    pub finally_body: Option<Vec<Stmt>>,
}

/// `switch (discriminant) { cases... }` statement.
#[derive(Debug, Clone)]
pub struct SwitchStmt {
    /// Discriminant expression evaluated once.
    pub discr: Expr,
    /// Case and default clauses in source order.
    pub cases: Vec<SwitchCase>,
}

/// C-style `for (init; cond; update) body` statement.
#[derive(Debug, Clone)]
pub struct ForStmt {
    /// Optional initializer.
    pub init: Option<ForInit>,
    /// Optional condition.
    pub cond: Option<Expr>,
    /// Optional update expression.
    pub update: Option<Expr>,
    /// Loop body.
    pub body: Box<Stmt>,
}

/// `for (x of iterable) body` or `for await (x of iterable) body` statement.
#[derive(Debug, Clone)]
pub struct ForOfStmt {
    /// Optional declaration kind.
    pub kind: Option<VarKind>,
    /// Loop binding pattern.
    pub pattern: Pattern,
    /// Iterable expression.
    pub iterable: Expr,
    /// Loop body.
    pub body: Box<Stmt>,
    /// Whether this is a `for await..of` loop.
    pub is_await: bool,
    /// Byte offset of the iterable expression in source (`u32::MAX` if synthetic).
    pub iterable_offset: u32,
    /// Byte offset of the binding pattern start in source (`u32::MAX` if synthetic).
    pub binding_offset: u32,
}

/// `for (k in object) body` statement.
#[derive(Debug, Clone)]
pub struct ForInStmt {
    /// Optional declaration kind.
    pub kind: Option<VarKind>,
    /// Loop binding pattern.
    pub pattern: Pattern,
    /// Object expression.
    pub object: Expr,
    /// Loop body.
    pub body: Box<Stmt>,
}

/// For-loop initializer.
#[derive(Debug, Clone)]
pub enum ForInit {
    /// Variable declaration(s) (`let i = 0, n = 10` or `let [a, b] = pair`).
    Vars(VarKind, Vec<(Pattern, Option<Expr>)>),
    /// Arbitrary expression (`i = 0`).
    Expr(Expr),
}

/// Statement AST node.
#[derive(Debug, Clone)]
pub enum Stmt {
    /// Empty statement `;`.
    Empty,
    /// Expression statement with start byte offset (`u32::MAX` if synthetic).
    Expr(Expr, u32),
    /// Block statement `{ ... }`.
    Block(Vec<Stmt>),
    /// Comma-separated variable declaration list in the enclosing scope (no block scope).
    VarDeclList(Vec<Stmt>),
    /// Single variable declaration or destructuring binding.
    VarDecl {
        /// `let`, `const`, or `var`.
        kind: VarKind,
        /// Binding pattern.
        pattern: Pattern,
        /// Optional initializer expression.
        init: Option<Box<Expr>>,
        /// Byte offset of the initializer expression (`u32::MAX` if absent or synthetic).
        init_offset: u32,
    },
    /// Function declaration.
    Function(Box<FuncDecl>),
    /// Class declaration.
    Class(Box<ClassDecl>),
    /// `return expr?` with keyword start byte offset (`u32::MAX` if synthetic).
    Return(Option<Expr>, u32),
    /// `throw expr`
    Throw(Expr),
    /// `break label?`
    Break(Option<NameId>),
    /// `continue label?`
    Continue(Option<NameId>),
    /// Labeled statement `label: stmt`.
    Labeled {
        /// Label identifier.
        label: NameId,
        /// Labeled body statement.
        body: Box<Stmt>,
    },
    /// `switch (discriminant) { cases... }`
    Switch(Box<SwitchStmt>),
    /// `if (cond) consequent else alternate?`
    If {
        /// Condition expression.
        cond: Expr,
        /// Then branch.
        then_branch: Box<Stmt>,
        /// Optional else branch.
        else_branch: Option<Box<Stmt>>,
    },
    /// `while (cond) body`
    While {
        /// Loop condition.
        cond: Expr,
        /// Loop body.
        body: Box<Stmt>,
    },
    /// `do body while (cond)`
    DoWhile {
        /// Loop body.
        body: Box<Stmt>,
        /// Loop condition.
        cond: Expr,
    },
    /// C-style `for (init; cond; update) body`.
    For(Box<ForStmt>),
    /// `for (x of iterable) body` or `for await (x of iterable) body`
    ForOf(Box<ForOfStmt>),
    /// `for (k in object) body`
    ForIn(Box<ForInStmt>),
    /// `try` / `catch` / `finally`.
    Try(Box<TryStmt>),
    /// `with (object) body`
    With {
        /// Object expression pushed onto the scope chain.
        object: Expr,
        /// Body statement executed with `object` in scope.
        body: Box<Stmt>,
    },
    /// ES module `import` declaration.
    Import(Box<ImportDecl>),
    /// ES module `export` declaration.
    Export(Box<ExportDecl>),
}

/// Named import specifier (`local` or `imported as local`).
#[derive(Debug, Clone)]
pub struct ImportSpec {
    /// Exported name from source module.
    pub imported: String,
    /// Local binding name.
    pub local: String,
}

/// ES module `import` declaration.
#[derive(Debug, Clone)]
pub struct ImportDecl {
    /// Default import binding (`import foo from "..."`).
    pub default_binding: Option<String>,
    /// Namespace import binding (`import * as ns from "..."`).
    pub namespace_binding: Option<String>,
    /// Named import specifiers (`import { a, b as c } from "..."`).
    pub named: Vec<ImportSpec>,
    /// Module specifier string.
    pub source: String,
    /// Optional import attribute `type` (e.g. `with { type: "json" }`).
    pub import_type: Option<String>,
    /// Whether this is a deferred namespace import (`import defer * as ns from "..."`).
    pub deferred: bool,
    /// Whether this is a source-phase import (`import source x from "..."`).
    pub source_phase: bool,
}

/// Named export specifier (`local` or `local as exported`).
#[derive(Debug, Clone)]
pub struct ExportSpec {
    /// Local or source exported name.
    pub local: String,
    /// External exported name.
    pub exported: String,
}

/// ES module `export` declaration.
#[derive(Debug, Clone)]
pub enum ExportDecl {
    /// `export default expr` / `export default function ...` / `export default class ...`.
    Default(Box<Expr>),
    /// `export const/let/var/function/class ...`.
    Decl(Box<Stmt>),
    /// `export { a, b as c } [from "mod"]`.
    Named {
        /// Exported specifiers.
        specs: Vec<ExportSpec>,
        /// Optional re-export source specifier.
        source: Option<String>,
        /// Optional import attribute `type`.
        import_type: Option<String>,
    },
    /// `export * [as ns] from "mod"`.
    All {
        /// Optional namespace alias (`export * as ns from "..."`).
        namespace: Option<String>,
        /// Re-export source specifier.
        source: String,
        /// Optional import attribute `type`.
        import_type: Option<String>,
    },
}

/// Binary operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
    /// `/`
    Div,
    /// `%`
    Mod,
    /// `**`
    Pow,
    /// `==`
    EqEq,
    /// `!=`
    BangEq,
    /// `===`
    StrictEq,
    /// `!==`
    StrictNe,
    /// `<`
    Lt,
    /// `<=`
    LtEq,
    /// `>`
    Gt,
    /// `>=`
    GtEq,
    /// `&&`
    And,
    /// `||`
    Or,
    /// `??`
    Nullish,
    /// `&`
    BitAnd,
    /// `|`
    BitOr,
    /// `^`
    BitXor,
    /// `<<`
    Shl,
    /// `>>`
    Shr,
    /// `>>>`
    UShr,
    /// `in`
    In,
    /// `instanceof`
    Instanceof,
}

/// Unary prefix operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    /// `-x`
    Neg,
    /// `+x`
    Pos,
    /// `!x`
    Not,
    /// `~x`
    BitNot,
    /// `typeof x`
    Typeof,
    /// `void x`
    Void,
    /// `delete x`
    Delete,
}

/// Assignment operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssignOp {
    /// `=`
    Assign,
    /// `+=`
    Add,
    /// `-=`
    Sub,
    /// `*=`
    Mul,
    /// `/=`
    Div,
    /// `%=`
    Mod,
    /// `**=`
    Pow,
    /// `&=`
    BitAnd,
    /// `|=`
    BitOr,
    /// `^=`
    BitXor,
    /// `<<=`
    Shl,
    /// `>>=`
    Shr,
    /// `>>>=`
    UShr,
    /// `&&=`
    And,
    /// `||=`
    Or,
    /// `??=`
    Nullish,
}

/// Entry inside an object literal `{ ... }`.
#[derive(Debug, Clone)]
pub enum ObjectProp {
    /// Named or computed key-value entry.
    KeyValue {
        /// Property key expression.
        key: Expr,
        /// Property value expression.
        value: Expr,
        /// Whether the key was computed (`[k]`).
        computed: bool,
        /// Whether this entry used shorthand syntax (`{ x }`).
        is_shorthand: bool,
    },
    /// Getter or setter accessor entry (`get prop() {}`, `set prop(v) {}`, `get [k]() {}`).
    Accessor {
        /// Property key expression.
        key: Expr,
        /// Whether the key was computed (`[k]`).
        computed: bool,
        /// Underlying accessor function definition.
        func: FuncDecl,
        /// `true` for setter, `false` for getter.
        is_setter: bool,
    },
    /// Spread entry `...expr`.
    Spread(Expr),
}

/// Entry inside an array literal `[...]`.
#[derive(Debug, Clone)]
pub enum ArrayElem {
    /// Regular element expression.
    Value(Expr),
    /// Spread element `...expr` with byte offset of the operand expression.
    Spread(Expr, u32),
    /// Elided sparse hole (e.g. `[, 1]`).
    Hole,
}

/// Argument entry in a call or `new` expression.
#[derive(Debug, Clone)]
pub enum CallArg {
    /// Regular positional argument.
    Value(Expr),
    /// Spread argument `...expr`.
    Spread(Expr),
}

/// Boxed child that extends an iteratively parsed chain: `a.b`, `a[b]`, `a()`, `a + b`.
///
/// The parser builds such chains in a loop, so their depth is unbounded.
/// `Clone` and `Drop` therefore walk the chain instead of recursing along it.
#[derive(Debug)]
pub struct Link(Box<Expr>);

impl Link {
    /// Boxes `expr` as a chain child.
    pub fn new(expr: Expr) -> Self {
        Self(Box::new(expr))
    }
}

impl std::ops::Deref for Link {
    type Target = Expr;

    fn deref(&self) -> &Expr {
        &self.0
    }
}

impl std::ops::DerefMut for Link {
    fn deref_mut(&mut self) -> &mut Expr {
        &mut self.0
    }
}

impl AsRef<Expr> for Link {
    fn as_ref(&self) -> &Expr {
        &self.0
    }
}

impl Clone for Link {
    fn clone(&self) -> Self {
        let mut spine = Vec::new();
        let mut base: &Expr = &self.0;
        while let Some(child) = base.spine_child() {
            spine.push(base);
            base = child;
        }
        // `base` has no chain child, so the derived clone cannot follow a spine.
        let mut out = base.clone();
        while let Some(node) = spine.pop() {
            out = node.with_spine_child(Self::new(out));
        }
        Self::new(out)
    }
}

impl Drop for Link {
    fn drop(&mut self) {
        // Detach the spine top-down, so every node drops with a leaf child.
        let mut next = self.0.take_spine_child();
        while let Some(mut node) = next {
            next = node.take_spine_child();
        }
    }
}

impl Expr {
    /// Returns the child that continues this node's chain.
    pub fn spine_child(&self) -> Option<&Self> {
        match self {
            Self::OptionalChain(inner) => Some(inner),
            Self::Member { object, .. } | Self::Index { object, .. } => Some(object),
            Self::Call { callee, .. } | Self::New { callee, .. } => Some(callee),
            Self::Binary { left, .. } => Some(left),
            _ => None,
        }
    }

    /// Returns `true` if `node` holds for this expression or any chain node below it.
    ///
    /// `node` must inspect only the children that are not the chain child.
    pub(crate) fn any_along_spine(&self, mut node: impl FnMut(&Self) -> bool) -> bool {
        let mut cur = self;
        loop {
            if node(cur) {
                return true;
            }
            match cur.spine_child() {
                Some(child) => cur = child,
                None => return false,
            }
        }
    }

    /// Returns `true` if `node` holds for every chain node, visited in evaluation order.
    ///
    /// The base comes first. `node` must inspect only the children that are not the chain child.
    pub(crate) fn all_along_spine<'a>(&'a self, mut node: impl FnMut(&'a Self) -> bool) -> bool {
        if self.spine_child().is_none() {
            return node(self);
        }
        let mut spine = vec![self];
        let mut cur = self;
        while let Some(child) = cur.spine_child() {
            spine.push(child);
            cur = child;
        }
        spine.into_iter().rev().all(node)
    }

    /// Returns `true` if more than `limit` chain nodes follow each other from here.
    pub(crate) fn spine_exceeds(&self, limit: usize) -> bool {
        let mut cur = self;
        for _ in 0..limit {
            match cur.spine_child() {
                Some(child) => cur = child,
                None => return false,
            }
        }
        cur.spine_child().is_some()
    }

    fn take_spine_child(&mut self) -> Option<Self> {
        match self {
            Self::OptionalChain(link)
            | Self::Member { object: link, .. }
            | Self::Index { object: link, .. }
            | Self::Call { callee: link, .. }
            | Self::New { callee: link, .. }
            | Self::Binary { left: link, .. } => {
                if matches!(*link.0, Self::Null) {
                    None
                } else {
                    Some(std::mem::replace(&mut *link.0, Self::Null))
                }
            }
            _ => None,
        }
    }

    /// Clones a chain node around an already cloned chain child.
    fn with_spine_child(&self, child: Link) -> Self {
        match self {
            Self::OptionalChain(_) => Self::OptionalChain(child),
            Self::Member {
                property,
                optional,
                offset,
                ..
            } => Self::Member {
                object: child,
                property: *property,
                optional: *optional,
                offset: *offset,
            },
            Self::Index {
                index,
                optional,
                offset,
                ..
            } => Self::Index {
                object: child,
                index: index.clone(),
                optional: *optional,
                offset: *offset,
            },
            Self::Call {
                args,
                optional,
                offset,
                ..
            } => Self::Call {
                callee: child,
                args: args.clone(),
                optional: *optional,
                offset: *offset,
            },
            Self::New { args, offset, .. } => Self::New {
                callee: child,
                args: args.clone(),
                offset: *offset,
            },
            Self::Binary {
                op, right, offset, ..
            } => Self::Binary {
                op: *op,
                left: child,
                right: right.clone(),
                offset: *offset,
            },
            other => other.clone(),
        }
    }
}

/// Regular expression literal `/pattern/flags`.
#[derive(Debug, Clone)]
pub struct RegExpLit {
    /// Pattern source string.
    pub pattern: String,
    /// Flags string.
    pub flags: String,
}

/// Template literal alternating string chunks and interpolated expressions.
#[derive(Debug, Clone)]
pub struct TemplateLit {
    /// Raw string segments (`parts.len() == exprs.len() + 1`).
    pub parts: Vec<String>,
    /// Interpolated expressions.
    pub exprs: Vec<Expr>,
}

/// Tagged template object literal cached per source site (ECMA-262 §13.2.8.4).
#[derive(Debug, Clone)]
pub struct TemplateObjectLit {
    /// Globally unique monotonic site identifier.
    pub site_id: u64,
    /// Cooked string segments (`None` for invalid escape sequences in tagged templates).
    pub cooked: Vec<Option<String>>,
    /// Raw string segments.
    pub raw: Vec<String>,
}

/// Expression AST node.
#[derive(Debug, Clone)]
pub enum Expr {
    /// Numeric literal.
    Number(f64),
    /// BigInt literal.
    BigInt(Box<crate::bigint::JsBigInt>),
    /// String literal.
    String(String),
    /// Regular expression literal `/pattern/flags`.
    RegExp(Box<RegExpLit>),
    /// Boolean literal.
    Bool(bool),
    /// `null`
    Null,
    /// `this`
    This,
    /// `new.target`
    NewTarget,
    /// `super`
    Super,
    /// Identifier reference.
    Ident(NameId),
    /// Array literal.
    Array(Vec<ArrayElem>),
    /// Object literal.
    Object(Vec<ObjectProp>),
    /// Template literal alternating string chunks and interpolated expressions.
    Template(Box<TemplateLit>),
    /// Tagged template object literal cached per source site (ECMA-262 §13.2.8.4).
    TemplateObject(Box<TemplateObjectLit>),
    /// Function expression or arrow function.
    Function(Box<FuncDecl>),
    /// Class expression.
    Class(Box<ClassDecl>),
    /// Unary prefix operation.
    Unary {
        /// Operator.
        op: UnaryOp,
        /// Operand expression.
        arg: Box<Expr>,
        /// Byte offset of the operator token in source (`u32::MAX` if synthetic).
        offset: u32,
    },
    /// Prefix/postfix increment or decrement.
    Update {
        /// Target l-value expression.
        target: Box<Expr>,
        /// `true` for `++`, `false` for `--`.
        increment: bool,
        /// `true` for prefix (`++x`), `false` for postfix (`x++`).
        prefix: bool,
        /// Byte offset of the operator or target start in source (`u32::MAX` if synthetic).
        offset: u32,
    },
    /// Binary expression.
    Binary {
        /// Operator.
        op: BinOp,
        /// Left-hand side.
        left: Link,
        /// Right-hand side.
        right: Box<Expr>,
        /// Byte offset of the operator token in source (`u32::MAX` if synthetic).
        offset: u32,
    },
    /// Private brand check `#name in object`.
    HasPrivate {
        /// Private member name (includes leading `#`).
        name: String,
        /// Target object expression.
        object: Box<Expr>,
    },
    /// Ternary conditional `cond ? then_expr : else_expr`.
    Conditional {
        /// Condition expression.
        cond: Box<Expr>,
        /// Expression evaluated when truthy.
        then_expr: Box<Expr>,
        /// Expression evaluated when falsy.
        else_expr: Box<Expr>,
    },
    /// Assignment or compound assignment.
    Assign {
        /// Assignment operator.
        op: AssignOp,
        /// Assignment target (`Ident`, `Member`, `Index`).
        target: Box<Expr>,
        /// Value expression.
        value: Box<Expr>,
        /// Byte offset of `=` (simple assign) or target start (compound assign) (`u32::MAX` if synthetic).
        offset: u32,
    },
    /// Optional chain wrapper (`a?.b.c()`, `delete a?.b.c`).
    ///
    /// Boundaries such as parentheses end the chain and keep the rest outside this node.
    OptionalChain(Link),
    /// Dot property access `obj.prop` (or `obj?.prop`).
    Member {
        /// Receiver object expression.
        object: Link,
        /// Property name.
        property: NameId,
        /// Whether this uses optional chaining (`?.`).
        optional: bool,
        /// Byte offset in the original source text (`u32::MAX` if synthetic).
        offset: u32,
    },
    /// Computed property access `obj[key]` (or `obj?.[key]`).
    Index {
        /// Receiver object expression.
        object: Link,
        /// Key expression.
        index: Box<Expr>,
        /// Whether this uses optional chaining (`?.`).
        optional: bool,
        /// Byte offset in the original source text (`u32::MAX` if synthetic).
        offset: u32,
    },
    /// Function or method call `callee(args...)`.
    Call {
        /// Callee expression.
        callee: Link,
        /// Call arguments.
        args: Vec<CallArg>,
        /// Whether this uses optional chaining (`?.()`).
        optional: bool,
        /// Byte offset in the original source text (`u32::MAX` if synthetic).
        offset: u32,
    },
    /// Constructor invocation `new callee(args...)`.
    New {
        /// Constructor expression.
        callee: Link,
        /// Constructor arguments.
        args: Vec<CallArg>,
        /// Byte offset in the original source text (`u32::MAX` if synthetic).
        offset: u32,
    },
    /// `await expr`.
    Await {
        /// Awaited operand expression.
        arg: Box<Expr>,
        /// Byte offset of the `await` keyword in source (`u32::MAX` if synthetic).
        offset: u32,
    },
    /// `yield expr` or `yield* expr`.
    Yield {
        /// Optional yielded expression.
        arg: Option<Box<Expr>>,
        /// `true` for delegating `yield*`.
        delegate: bool,
    },
    /// `import.meta`.
    ImportMeta,
    /// Dynamic `import(specifier)`, `import.source(specifier)`, or `import.defer(specifier)`.
    DynamicImport {
        /// Specifier expression.
        spec: Box<Expr>,
        /// Optional second-argument options expression (`import(spec, options)`).
        options: Option<Box<Expr>>,
        /// Import phase.
        phase: ImportPhase,
    },
    /// Comma sequence expression `(a, b)`.
    Sequence(Vec<Expr>),
}

/// Phase for a dynamic `import()` call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportPhase {
    /// Standard evaluation phase: `import(specifier)`.
    Evaluation,
    /// Source phase: `import.source(specifier)`.
    Source,
    /// Defer phase: `import.defer(specifier)`.
    Defer,
}
