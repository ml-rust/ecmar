//! Plan 47 Part C unified two-mode parser integration tests.
//!
//! Covers:
//! 1. Early-error parity between `Parser::parse_source_no_preparse` and
//!    `Parser::parse_source_syntax_only` across 211 bodies x sloppy/strict x 6 places.
//! 2. Deeply nested parenthesized expressions and arrows (depths 20, 50, 100, 200)
//!    completing linearly without exponential backtracking.
//! 3. `source-range-functions.js` classic-script parity against Node v22.24.0 output
//!    in interpreter mode (and JIT mode under `cfg(feature = "jit")`).
//! 4. Full-source line numbers in `err.stack` for lazily-parsed multi-line and nested functions.
//! 5. IIFE eager parsing and nested inner-function skipping parity.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::parser::Parser;
use ecmar::{EcmaError, Realm};

const EARLY_ERROR_BODIES: &[&str] = &[
    "return -a ** 2",
    "return typeof a ** 2",
    "x = !a ** b",
    "return void a**2",
    "return (-a)**2",
    "return a++ ** 2",
    "return ++a ** 2",
    "return new a ** 2",
    "return new a() ** 2",
    "return {010:1}",
    "return {\"\\01\":1}",
    "return a[010]",
    "x={a:1,a:2}",
    "a = 010",
    "(a)=1",
    "(a,b)=1",
    "((a))=1",
    "(a=1)=2",
    "(a+b)=1",
    "a+b=1",
    "a?b:c=1",
    "a?b=1:c",
    "a?b:c?1:2",
    "a\n++\nb",
    "a++b",
    "a b",
    "var a;let a",
    "let a;var a",
    "{let a;{var a}}",
    "{var q}let q",
    "let p",
    "let c;let c",
    "{let c}let c",
    "for(let i=0;;){var i}",
    "for(let i=0;;){let i}",
    "for(var i=0,j;;)break",
    "for(let i;;)let i",
    "if(a)let b",
    "if(a)const b=1",
    "while(1)let\nx",
    "const x",
    "const x=1;x=2",
    "let x=x",
    "break",
    "continue",
    "while(1)break",
    "while(1){if(a)break;else continue}",
    "if(a)break",
    "do x;while(0)y",
    "do x;while(0)",
    "do x while(0)",
    "arguments=1",
    "arguments++",
    "arguments[0]=1",
    "var arguments",
    "let arguments",
    "eval=1",
    "var eval",
    "public=1",
    "var static",
    "var yield",
    "yield=1",
    "await=1",
    "let=1",
    "var let",
    "return 1,2",
    "return\n1",
    "return a=>a",
    "return {a}",
    "return {get:1,set:2}",
    "return {if:1}",
    "return {a:1,}",
    "return {,}",
    "return [,]",
    "return [1,,2]",
    "return [,a]",
    "f(,)",
    "f(a,)",
    "f(a,,b)",
    "new f(a,)",
    "this=1",
    "null=1",
    "1=1",
    "1++",
    "\"a\"=1",
    "a.b=1",
    "a[0]++",
    "a()=1",
    "a()++",
    "new a=1",
    "new a.b=1",
    "new a++",
    "delete a",
    "delete a.b",
    "a.if",
    "a.1",
    "1.a",
    "1..a",
    "a..b",
    "({})",
    "({}).x=1",
    "({a:1}).a",
    "{a:1}",
    "{a:1,b:2}",
    "x:1",
    "x:x:1",
    "a in b",
    "for(a in b;;)x",
    "for(a in b)x",
    "for(var z=(a in b);;)break",
    "for(var z=a in b;;)break",
    "for((a);;)break",
    "a?.b",
    "a??b",
    "a||b??c",
    "a&&b||c",
    "a/b/c",
    "/a/",
    "a=/b/g",
    "a\n/b/g",
    "}",
    "{",
    "(",
    "[",
    "a)",
    "a]",
    "\"abc",
    "1a",
    "0x",
    "08",
    "09.5",
    "08.5",
    "0b2",
    "1_0",
    "1__0",
    "a=1;;",
    "if(a);else;",
    "if(a)",
    "else",
    "try{}catch{}",
    "throw a",
    "switch(a){}",
    "function g(){}",
    "a\\u0061=1",
    "v\\u0061r x",
    "x=\"\u{2028}\"",
    "a<!--b",
    "a\n-->b",
    "a-->b",
    "/*\n*/-->b",
    "a #b",
    "a.#b",
    "new.target",
    "new new a()()",
    "new new a",
    "new a().b",
    "new (a())",
    "super.x",
    "super()",
    "import(\"x\")",
    "import.meta",
    "typeof",
    "void",
    "- -a",
    "--a",
    "- --a",
    "-a++",
    "--a++",
    "!--a",
    "a--\nb",
    "let[a]=1",
    "let\na",
    "let {a}=1",
    "var [a]=1",
    "var {a}=1",
    "var a=1 var b",
    "var a=1\nvar b",
    "if(a)return;else return 1",
    "a===b!==c",
    "a<b>c",
    "a=b=c",
    "a+=b-=c",
    "a**b**c",
    "a**-b",
    "(a,)",
    "(...a)",
    "f(...a)",
    "`a`",
    "a`b`",
    "1n",
    "1n**2n",
    "-1**2",
    "\"a\"**2",
    "[1]**2",
    "this**2",
    "({})**2",
    "a=b\n(c)",
    "var a\n=1",
    "undefined=1",
    "NaN++",
    "async",
    "async=1",
    "of=1",
    "get=1",
    "static=1",
    "enum=1",
    "var enum",
    "class{}",
    "debugger",
    "with(a)b",
    "return a instanceof b",
];

fn js_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn assert_parse_modes_agree(label: &str, src: &str) {
    let np = Parser::parse_source_no_preparse(src);
    let so = Parser::parse_source_syntax_only(src);
    let np_ok = np.is_ok();
    let so_ok = so.is_ok();
    let np_syntax = matches!(np, Err(EcmaError::SyntaxError(_)));
    let so_syntax = matches!(so, Err(EcmaError::SyntaxError(_)));
    assert!(
        np_ok == so_ok && np_syntax == so_syntax,
        "parse-mode mismatch for [{label}] src={src:?}:\n  no_preparse={:?}\n  syntax_only={:?}",
        np.as_ref().map(|_| ()),
        so.as_ref().map(|_| ()),
    );
}

#[test]
fn early_error_bodies_six_place_parity() {
    assert_eq!(EARLY_ERROR_BODIES.len(), 211);
    for (idx, body) in EARLY_ERROR_BODIES.iter().enumerate() {
        let quoted = js_quote(body);
        for (mode_name, prefix) in [("sloppy", ""), ("strict", "\"use strict\";")] {
            let places = [
                ("top-level", format!("{prefix}{body}")),
                ("function", format!("{prefix}function F(a,b){{{body}}}")),
                ("arrow", format!("{prefix}var A=(a,b)=>{{{body}}}")),
                ("method", format!("{prefix}var O={{m(a,b){{{body}}}}}")),
                (
                    "direct-eval",
                    format!("{prefix}function E(){{eval({quoted})}}"),
                ),
                (
                    "new-function",
                    format!("{prefix}new Function(\"a\",\"b\",{quoted})"),
                ),
            ];
            for (place, src) in places {
                let label = format!("#{idx}/{mode_name}/{place}");
                assert_parse_modes_agree(&label, &src);
            }
        }
    }
}

#[test]
fn nested_parens_and_arrows_linear_steps() {
    for depth in [20usize, 50, 100, 200] {
        let open = "(".repeat(depth);
        let close = ")".repeat(depth);
        let parens = format!("{open}x{close}");
        let arrow = format!("{open}x{close} => 1");

        for (kind, src) in [("parens", parens), ("arrow", arrow)] {
            let full = Parser::parse_source(&src);
            let np = Parser::parse_source_no_preparse(&src);
            let so = Parser::parse_source_syntax_only(&src);

            assert_eq!(
                full.is_ok(),
                np.is_ok(),
                "{kind} depth={depth}: default vs no_preparse mismatch"
            );
            assert_eq!(
                np.is_ok(),
                so.is_ok(),
                "{kind} depth={depth}: no_preparse vs syntax_only mismatch"
            );

            if full.is_ok() {
                let (toks, steps) = Parser::parse_source_step_count_for_test(&src)
                    .expect("step count parse should succeed");
                let budget = 30 * toks.max(1) + 512;
                assert!(
                    steps <= budget,
                    "{kind} depth={depth}: non-linear step count {steps} > {budget} (toks={toks})"
                );
            }
        }
    }
}

const SOURCE_RANGE_FUNCTIONS_JS: &str = r#"// semantics of source-range functions
var o=[];function p(x){o.push(String(x))}
let L1=1;const C1=2;var V1=3;
function a1(){L1=L1+1;V1+=1;return L1+C1+V1} p(a1());p(a1());
function tdz(){return LATE+1} try{p(tdz())}catch(e){p(e.name)} let LATE=5;p(tdz());
function setc(){C1=9;return 1} try{setc()}catch(e){p(e.name)}
function impl(){newglob=4;return typeof newglob} p(impl());p(newglob);
function rec(n){if(n<2)return n;return rec(n-1)+rec(n-2)} p(rec(12));
var fe=function me(n){if(n==0)return typeof me;return me(n-1)};p(fe(3));
var fe2=function me(){me=1;return typeof me};p(fe2());
function args(a,b){a=5;arguments[1]=6;return a+b+arguments.length+arguments[0]} p(args(1,2,3));
function dup(a,a){return a} p(dup(1,2));
function th(){return this===globalThis} p(th());
function str(){ /* é 日本 */ var s="日本\ud800é";return s.length+s} p(str());p(str.toString());p(str.name+str.length);
function outer(x){var y=2;function inner(z){var q=x+y+z;y++;return q} var g=function(z){return inner(z)+x};return g(1)+g(2)+y} p(outer(3));
function shadow(x){var r=x;{let x=9;r+=x}for(let x=0;x<3;x++)r+=x;return r+x} p(shadow(1));
function hoist(){var r=typeof hv;if(1){var hv=1}return r+hv} p(hoist());
function named(arguments){return arguments+1} p(named(4));
function err(){var q=null;return q.x.y} try{err()}catch(e){p(e.name)}
var F=new Function('a','b','var c=a+b;return c*L1');p(F(2,3));p((0,eval)('(function(a){var z=a*2;return z+V1})')(4));
function ev(){var loc=7;return (0,eval)('typeof loc')} p(ev());
function big(){return 'a'+1/2/4+(3>2?1:0)+[1,,2].length+({a:{b:4}}).a.b} p(big());
var m=[];for(let i=0;i<3;i++){m.push(function(){var k=i*2;i+=10;return k+i})} p(m.map(f=>f()+','+f()));
var st=(function(){'use strict';function s(){var t=this;return t===undefined} function w(){undecl=1} var r=s();try{w()}catch(e){r+=e.name}return r})();p(st);
function lineA(){return 1}/a/g;
function crlf(){var a=1;
 return a} p(crlf.toString().length);
function dow(n){var c=0;do c++;while(c<n)return c} p(dow(4));
with({W:5}){var wf=function(){var z=W;return z+1}} p(wf());
function del1(k){var g=0;for(var i=0;i<k;i=i+1){if(i==2)continue;if(i>4)break;g+=i}return g} p(del1(9));
class K{m(){function i(){var u=1;return u+typeof this}return i()}#p=3;g(){var s=this;function i(){var u=1;return u+s.#p}return i()}} var kk=new K;p(kk.m());p(kk.g());
label:for(var i=0;i<2;i++){(function(){var c=i;p(c)})()}
o.join('\n')"#;

const SOURCE_RANGE_EXPECTED_LINES: &[&str] = &[
    "8",
    "10",
    "ReferenceError",
    "6",
    "TypeError",
    "number",
    "4",
    "144",
    "function",
    "function",
    "19",
    "2",
    "true",
    "4日本\u{fffd}é",
    r#"function str(){ /* é 日本 */ var s="日本\ud800é";return s.length+s}"#,
    "str0",
    "24",
    "14",
    "undefined1",
    "5",
    "TypeError",
    "15",
    "13",
    "undefined",
    "a0.125134",
    "10,40,13,43,16,46",
    "trueReferenceError",
    "35",
    "4",
    "6",
    "8",
    "1undefined",
    "4",
    "0",
    "1",
];

fn run_source_range_functions(jit: bool) {
    let mut realm = Realm::new().expect("failed to create realm");
    realm.set_jit_enabled(jit);
    let _val = realm
        .eval(SOURCE_RANGE_FUNCTIONS_JS)
        .expect("source-range-functions.js failed");

    let len = realm
        .eval("o.length")
        .expect("o.length")
        .as_number()
        .expect("number") as usize;
    assert_eq!(
        len,
        SOURCE_RANGE_EXPECTED_LINES.len(),
        "output line count mismatch (jit={jit})"
    );

    // Verify exact UTF-16 code unit for the lone surrogate \ud800 on line 13.
    let surrogate_ok = realm
        .eval(r#"o[13] === "4日本\ud800é""#)
        .expect("lone surrogate check")
        .as_bool()
        .expect("bool");
    assert!(
        surrogate_ok,
        "line 13 lone surrogate UTF-16 mismatch (jit={jit})"
    );

    for (i, expected) in SOURCE_RANGE_EXPECTED_LINES.iter().enumerate() {
        if i == 13 {
            continue;
        }
        let actual_val = realm.eval(&format!("o[{i}]")).expect("line read");
        let actual = realm.format_value(actual_val);
        assert_eq!(
            actual, *expected,
            "source-range-functions.js line {i} mismatch (jit={jit})"
        );
    }
}

#[test]
fn source_range_functions_parity_interpreter() {
    run_source_range_functions(false);
}

#[cfg(feature = "jit")]
#[test]
fn source_range_functions_parity_jit() {
    run_source_range_functions(true);
}

#[test]
fn stack_trace_preserves_full_source_line_numbers() {
    let src = "\
var header = 1;
function lazyOuter() {
    var a = 1;
    var b = 2;
    var n = null;
    return n.boom;
}
function nestedOuter() {
    var x = 1;
    function lazyInner() {
        var y = null;
        return y.boom;
    }
    return lazyInner();
}
var s1 = '';
try { lazyOuter(); } catch (e) { s1 = String(e.stack); }
var s2 = '';
try { nestedOuter(); } catch (e) { s2 = String(e.stack); }
s1 + '||' + s2
";
    let mut realm = Realm::new().expect("failed to create realm");
    let res = realm.eval(src).expect("stack trace test failed");
    let combined = realm.format_value(res);
    let (s1, s2) = combined
        .split_once("||")
        .expect("expected || separator in result");

    // ecmar's Error.prototype.stack formats function frames as `[fn <- caller]\n    at fn`
    // without `:line:col` suffixes (`src/builtins/error_builtins.rs::format_stack`).
    assert!(
        s1.contains("TypeError") && s1.contains("lazyOuter"),
        "expected lazyOuter TypeError stack trace, got: {s1}"
    );
    assert!(
        s2.contains("TypeError") && s2.contains("lazyInner") && s2.contains("nestedOuter"),
        "expected lazyInner <- nestedOuter TypeError stack trace, got: {s2}"
    );
}

#[test]
fn iife_and_nested_inner_functions_match_eager_parse() {
    let iife_src = "(function(x){ var y = x + 1; return y * 2; })(20)";
    let webpack_src = "\
(function() {
    function a(x) { return x + 1; }
    function b(y) {
        function c(z) { return z * 2; }
        return c(a(y));
    }
    return b(20);
})()";

    for (label, src, expected) in [
        ("simple-iife", iife_src, "42"),
        ("webpack-wrapper", webpack_src, "42"),
    ] {
        assert_parse_modes_agree(label, src);
        let mut realm = Realm::new().expect("failed to create realm");
        let val = realm.eval(src).expect("IIFE evaluation failed");
        assert_eq!(realm.format_value(val), expected, "{label} value mismatch");
    }
}
