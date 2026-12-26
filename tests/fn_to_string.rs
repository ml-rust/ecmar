//! Regression tests for `Function.prototype.toString` exact source slices.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::*;

fn eval_str(src: &str) -> String {
    let mut r = Realm::new().unwrap();
    let v = r.eval(src).unwrap();
    r.format_value(v)
}

#[test]
fn to_string_repro_cases() {
    let src = r#"
var out = [];
var o={eq:(a,b)=>a==b};out.push("1 "+o.eq);
var f=(a,b)=>a==b;out.push("2 "+f);
function g(a){return a}out.push("3 "+g);
out.push("4 "+{m(a){return a}}.m);
out.push("5 "+(class Q{x=1}));
out.push("6 "+function(){return 1});
out.push("7 "+Object.getOwnPropertyDescriptor({get v(){return 1}},"v").get);
out.push("8 "+async function*z(){});
out.push("9 "+Math.max);
out.join("\n");
"#;
    let got = eval_str(src);
    let expected = [
        "1 (a,b)=>a==b",
        "2 (a,b)=>a==b",
        "3 function g(a){return a}",
        "4 m(a){return a}",
        "5 class Q{x=1}",
        "6 function(){return 1}",
        "7 get v(){return 1}",
        "8 async function*z(){}",
        "9 function max() { [native code] }",
    ]
    .join("\n");
    assert_eq!(got, expected);
}

#[test]
fn to_string_bound_function_is_native_code() {
    assert_eq!(
        eval_str("function add(a,b){return a+b}; add.bind(null, 1).toString();"),
        "function () { [native code] }"
    );
}

#[test]
fn to_string_lazy_never_called_function() {
    assert_eq!(
        eval_str("function neverCalled(x, y){ return x + y; } neverCalled.toString();"),
        "function neverCalled(x, y){ return x + y; }"
    );
}

#[test]
fn to_string_default_class_constructors() {
    assert_eq!(eval_str("class Base {}; Base.toString();"), "class Base {}");
    assert_eq!(
        eval_str("class Base {}; class Sub extends Base {}; Sub.toString();"),
        "class Sub extends Base {}"
    );
}

#[test]
fn to_string_async_arrows_and_static_method() {
    assert_eq!(eval_str("var a = async x=>x; a.toString();"), "async x=>x");
    assert_eq!(
        eval_str("var b = async (x, y) => { return x; }; b.toString();"),
        "async (x, y) => { return x; }"
    );
    assert_eq!(
        eval_str("class C { static s(a){return a} }; C.s.toString();"),
        "s(a){return a}"
    );
}

#[test]
fn to_string_dynamic_function() {
    assert_eq!(
        eval_str("new Function('a', 'b', 'return a + b').toString();"),
        "function anonymous(a,b\n) {\nreturn a + b\n}"
    );
}

#[test]
fn to_string_native_fn_digit_and_invalid_names() {
    let check = |name: &str, expected: &str| {
        let src = format!(
            "var f = Math.max; Object.defineProperty(f, 'name', {{ value: {name:?} }}); Function.prototype.toString.call(f);"
        );
        assert_eq!(eval_str(&src), expected, "name = {name:?}");
    };
    check("0", "function 0() { [native code] }");
    check("42", "function 42() { [native code] }");
    check("0foo", "function 0foo() { [native code] }");
    check("get 0", "function get 0() { [native code] }");
    check("set 0", "function set 0() { [native code] }");
    check("", "function () { [native code] }");
    check("get ", "function () { [native code] }");
    check("a\nb", "function () { [native code] }");
    check("a()b", "function () { [native code] }");
    check("a{}b", "function () { [native code] }");
    check("[Symbol.iterator]", "function () { [native code] }");
}
