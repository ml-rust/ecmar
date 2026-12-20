//! Abstract syntax tree definitions for ECMAScript programs.

/// Complete parsed ECMAScript program.
#[derive(Debug, Clone)]
pub struct Program {
    /// Top-level statements in source order.
    pub body: Vec<Stmt>,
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
}

/// Function parameter with optional default expression or rest flag.
#[derive(Debug, Clone)]
pub struct Param {
    /// Parameter identifier name.
    pub name: String,
    /// Optional default value expression.
    pub default: Option<Expr>,
    /// Whether this is a `...rest` parameter.
    pub is_rest: bool,
}

/// Function or arrow-function body.
#[derive(Debug, Clone)]
pub struct FuncDecl {
    /// Optional function name.
    pub name: Option<String>,
    /// Parameter list.
    pub params: Vec<Param>,
    /// Function body statements.
    pub body: Vec<Stmt>,
    /// Whether the function is marked `async`.
    pub is_async: bool,
    /// Whether the function is an arrow function (lexical `this`).
    pub is_arrow: bool,
}

/// Method definition inside a `class` body.
#[derive(Debug, Clone)]
pub struct ClassMethod {
    /// Method name (`"constructor"` for constructor).
    pub name: String,
    /// Underlying function definition.
    pub func: FuncDecl,
    /// Whether the method is marked `static`.
    pub is_static: bool,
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

/// For-loop initializer.
#[derive(Debug, Clone)]
pub enum ForInit {
    /// Variable declaration (`let i = 0`).
    Var(VarKind, String, Option<Expr>),
    /// Arbitrary expression (`i = 0`).
    Expr(Expr),
}

/// Statement AST node.
#[derive(Debug, Clone)]
pub enum Stmt {
    /// Empty statement `;`.
    Empty,
    /// Expression statement.
    Expr(Expr),
    /// Block statement `{ ... }`.
    Block(Vec<Stmt>),
    /// Single variable declaration.
    VarDecl {
        /// `let`, `const`, or `var`.
        kind: VarKind,
        /// Binding name.
        name: String,
        /// Optional initializer expression.
        init: Option<Expr>,
    },
    /// Function declaration.
    Function(FuncDecl),
    /// Class declaration.
    Class(ClassDecl),
    /// `return expr?`
    Return(Option<Expr>),
    /// `throw expr`
    Throw(Expr),
    /// `break`
    Break,
    /// `continue`
    Continue,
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
    For {
        /// Optional initializer.
        init: Option<ForInit>,
        /// Optional condition.
        cond: Option<Expr>,
        /// Optional update expression.
        update: Option<Expr>,
        /// Loop body.
        body: Box<Stmt>,
    },
    /// `for (x of iterable) body`
    ForOf {
        /// Optional declaration kind.
        kind: Option<VarKind>,
        /// Loop variable name.
        name: String,
        /// Iterable expression.
        iterable: Expr,
        /// Loop body.
        body: Box<Stmt>,
    },
    /// `for (k in object) body`
    ForIn {
        /// Optional declaration kind.
        kind: Option<VarKind>,
        /// Loop variable name.
        name: String,
        /// Object expression.
        object: Expr,
        /// Loop body.
        body: Box<Stmt>,
    },
    /// `try` / `catch` / `finally`.
    Try(TryStmt),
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
    },
    /// Spread entry `...expr`.
    Spread(Expr),
}

/// Entry inside an array literal `[...]`.
#[derive(Debug, Clone)]
pub enum ArrayElem {
    /// Regular element expression.
    Value(Expr),
    /// Spread element `...expr`.
    Spread(Expr),
}

/// Expression AST node.
#[derive(Debug, Clone)]
pub enum Expr {
    /// Numeric literal.
    Number(f64),
    /// String literal.
    String(String),
    /// Boolean literal.
    Bool(bool),
    /// `null`
    Null,
    /// `this`
    This,
    /// `super`
    Super,
    /// Identifier reference.
    Ident(String),
    /// Array literal.
    Array(Vec<ArrayElem>),
    /// Object literal.
    Object(Vec<ObjectProp>),
    /// Template literal alternating string chunks and interpolated expressions.
    Template {
        /// Raw string segments (`parts.len() == exprs.len() + 1`).
        parts: Vec<String>,
        /// Interpolated expressions.
        exprs: Vec<Expr>,
    },
    /// Function expression or arrow function.
    Function(FuncDecl),
    /// Class expression.
    Class(ClassDecl),
    /// Unary prefix operation.
    Unary {
        /// Operator.
        op: UnaryOp,
        /// Operand expression.
        arg: Box<Expr>,
    },
    /// Prefix/postfix increment or decrement.
    Update {
        /// Target l-value expression.
        target: Box<Expr>,
        /// `true` for `++`, `false` for `--`.
        increment: bool,
        /// `true` for prefix (`++x`), `false` for postfix (`x++`).
        prefix: bool,
    },
    /// Binary expression.
    Binary {
        /// Operator.
        op: BinOp,
        /// Left-hand side.
        left: Box<Expr>,
        /// Right-hand side.
        right: Box<Expr>,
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
    },
    /// Dot property access `obj.prop` (or `obj?.prop`).
    Member {
        /// Receiver object expression.
        object: Box<Expr>,
        /// Property name.
        property: String,
        /// Whether this uses optional chaining (`?.`).
        optional: bool,
    },
    /// Computed property access `obj[key]` (or `obj?.[key]`).
    Index {
        /// Receiver object expression.
        object: Box<Expr>,
        /// Key expression.
        index: Box<Expr>,
        /// Whether this uses optional chaining (`?.`).
        optional: bool,
    },
    /// Function or method call `callee(args...)`.
    Call {
        /// Callee expression.
        callee: Box<Expr>,
        /// Call arguments.
        args: Vec<Expr>,
        /// Whether this uses optional chaining (`?.()`).
        optional: bool,
    },
    /// Constructor invocation `new callee(args...)`.
    New {
        /// Constructor expression.
        callee: Box<Expr>,
        /// Constructor arguments.
        args: Vec<Expr>,
    },
    /// `await expr`.
    Await(Box<Expr>),
    /// Comma sequence expression `(a, b)`.
    Sequence(Vec<Expr>),
}
