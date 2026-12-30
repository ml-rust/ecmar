//! Regression tests for:
//! 1. Strict `eval` with objects/classes/fields/static-blocks that invoke direct `eval`
//!    (ensuring `__ecmar_home_*` is a hidden local binding, never a global and never visible
//!    to user code).
//! 2. `arguments` inside parameter default direct `eval` (including `var`/`function arguments`).
//! 3. `super.x` and `eval("super.x")` in computed keys of a class nested inside a `static` block.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::Realm;

fn eval_string(source: &str) -> String {
    let mut realm = Realm::new().expect("failed to create realm");
    realm.eval(source).expect("script should succeed");
    realm
        .console_output()
        .iter()
        .map(|entry| entry.message.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn strict_eval_cases_1_to_11() {
    let src = r#"
const out = [];
const t = (n, f) => {
    try {
        out.push(n + ":" + String(f()));
    } catch (e) {
        out.push(n + "!" + e.name);
    }
};
t(1, () => (function() { "use strict"; return eval("class Z{x=eval('1')};new Z().x"); })());
t(2, () => (function() { "use strict"; return eval("({m(){return eval('2')}}).m()"); })());
t(3, () => (function() { "use strict"; return eval("(function(){return eval('3')})()"); })());
t(4, () => (function() { return eval("'use strict';(function(){return eval('4')})()"); })());
t(5, () => (function() { "use strict"; return eval("(()=>eval('5'))()"); })());
t(6, () => (function() { "use strict"; return eval("let q=6;(function(){return eval('q')})()"); })());
t(7, () => (function() { "use strict"; return eval("(class{static m(){return eval('7')}}).m()"); })());
t(8, () => (function() { "use strict"; var k = 8; return eval("(function(){return eval('k')})()"); })());
t(9, () => (function(a = eval("arguments.length")) { return a; })());
t(10, () => (function(a = arguments.length) { return a; })());
t(11, () => (function(a, b = eval("a")) { return b; })(3));
console.log(out.join(","));
"#;
    assert_eq!(
        eval_string(src),
        "1:1,2:2,3:3,4:4,5:5,6:6,7:7,8:8,9:0,10:0,11:3"
    );
}

#[test]
fn strict_eval_matrix_method_static_block_field() {
    let src = r#"
const out = [];
const t = (n, f) => {
    try {
        out.push(n + ":" + String(f()));
    } catch (e) {
        out.push(n + "!" + e.name);
    }
};
const cs = [
    ["m", "({m(){return eval('super.toString')!==undefined}}).m()"],
    ["sb", "class Z{static{eval('arguments')}}"],
    ["fld", "class Z{x=eval('new.target')};new Z().x"],
];
for (const [k, c] of cs) {
    t("sfn:" + k, () => (function f() { "use strict"; return eval(c); })());
    t("field:" + k, () => new class A { x = eval(c); }().x);
    t("sfield:" + k, () => (class A { static x = eval(c); }).x);
    t("block:" + k, () => { let r; class A extends class { static x = 4; } { static { r = eval(c); } } return r; });
    t("blockarrow:" + k, () => { let r; class A extends class { static x = 4; } { static y = 1; static { r = (() => eval(c))(); } } return r; });
    t("blockfn:" + k, () => { let r; class A { static { r = (function() { return eval(c); })(1, 2); } } return r; });
    t("key:" + k, () => { let r; class A { static { class D { [r = eval(c)]() {} } } } return r; });
    t("ctor:" + k, () => { let r; new class A extends Object { constructor() { super(); r = eval(c); } }; return r; });
}
console.log(out.join("\n"));
"#;
    let expected = [
        "sfn:m:true",
        "field:m:true",
        "sfield:m:true",
        "block:m:true",
        "blockarrow:m:true",
        "blockfn:m:true",
        "key:m:true",
        "ctor:m:true",
        "sfn:sb!SyntaxError",
        "field:sb!SyntaxError",
        "sfield:sb!SyntaxError",
        "block:sb!SyntaxError",
        "blockarrow:sb!SyntaxError",
        "blockfn:sb!SyntaxError",
        "key:sb!SyntaxError",
        "ctor:sb!SyntaxError",
        "sfn:fld:undefined",
        "field:fld:undefined",
        "sfield:fld:undefined",
        "block:fld:undefined",
        "blockarrow:fld:undefined",
        "blockfn:fld:undefined",
        "key:fld:undefined",
        "ctor:fld:undefined",
    ]
    .join("\n");
    assert_eq!(eval_string(src), expected);
}

#[test]
fn param_default_eval_arguments() {
    let src = r#"
const out = [];
const N = x => x && x.length !== undefined && typeof x === "object" ? "args" + x.length : String(x);
const t = (n, f) => {
    try {
        out.push(n + ":" + N(f()));
    } catch (e) {
        out.push(n + "!" + e.name);
    }
};
t("len", () => (function(a = eval("arguments.length")) { return a; })());
t("obj", () => (function(a = eval("arguments")) { return a; })());
t("typeof", () => (function(a = eval("typeof arguments")) { return a; })());
t("arrow", () => (function(a = eval("(()=>eval('arguments'))()")) { return a; })());
t("var", () => (function(a = eval("var arguments=1")) { return a; })());
t("fn", () => (function(a = eval("function arguments(){}")) { return a; })());
console.log(out.join(","));
"#;
    assert_eq!(
        eval_string(src),
        "len:0,obj:args0,typeof:object,arrow:args0,var!SyntaxError,fn!SyntaxError"
    );
}

#[test]
fn computed_key_super_in_static_block() {
    let src = r#"
const out = [];
const t = (n, f) => {
    try {
        out.push(n + ":" + String(f()));
    } catch (e) {
        out.push(n + "!" + e.name);
    }
};
t("direct_undef", () => { let r; class A { static { class D { [r = super.x]() {} } } } return r; });
t("eval_undef", () => { let r; class A { static { class D { [r = eval("super.x")]() {} } } } return r; });
t("direct_val", () => { let r; class Base { static x = 42; } class A extends Base { static { class D { [r = super.x]() {} } } } return r; });
t("eval_val", () => { let r; class Base { static x = 42; } class A extends Base { static { class D { [r = eval("super.x")]() {} } } } return r; });
t("nested_eval", () => { let r; class Base { static x = 7; } class A extends Base { static { class D { [r = eval("eval('super.x')")]() {} } } } return r; });
t("field_key", () => { let r; class Base { static x = 9; } class A extends Base { static { class D { [r = eval("super.x")] = 1; } } } return r; });
console.log(out.join(","));
"#;
    assert_eq!(
        eval_string(src),
        "direct_undef:undefined,eval_undef:undefined,direct_val:42,eval_val:42,nested_eval:7,field_key:9"
    );
}

#[test]
fn internal_home_binding_hidden_from_user_code() {
    let src = r#"
const out = [];
const t = (n, f) => {
    try {
        out.push(n + ":" + String(f()));
    } catch (e) {
        out.push(n + "!" + e.name);
    }
};
t("strict_obj_typeof", () => (function() { "use strict"; return eval("({m(){return eval('typeof __ecmar_home_0')}}).m()"); })());
t("strict_obj_ref", () => (function() { "use strict"; return eval("({m(){return eval('__ecmar_home_0')}}).m()"); })());
t("strict_cls_typeof", () => (function() { "use strict"; return eval("(class{static m(){return eval('typeof __ecmar_home_0')}}).m()"); })());
t("strict_cls_ref", () => (function() { "use strict"; return eval("(class{static m(){return eval('__ecmar_home_0')}}).m()"); })());
t("global_absent", () => { ({ m() { return eval("1"); } }).m(); return typeof globalThis.__ecmar_home_0; });
console.log(out.join(","));
"#;
    assert_eq!(
        eval_string(src),
        "strict_obj_typeof:undefined,strict_obj_ref!ReferenceError,strict_cls_typeof:undefined,strict_cls_ref!ReferenceError,global_absent:undefined"
    );
}
