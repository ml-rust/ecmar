//! Integration tests for optional chaining short-circuiting across all execution modes.
#![allow(clippy::panic, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

const CASES: &[(&str, &str)] = &[
    ("var e;e?.type.startsWith('a')", "undefined"),
    ("var e=null;e?.type.startsWith('a').length", "undefined"),
    ("var e;e?.a.b.c", "undefined"),
    ("var e;e?.a.b.c()", "undefined"),
    ("var e;e?.a.b().c()", "undefined"),
    ("var e;e?.[0].x()", "undefined"),
    ("var e;e?.a[0]()", "undefined"),
    ("var e;e?.a['x'](1)", "undefined"),
    ("var e;e?.().x()", "undefined"),
    ("var e;e?.a().b.c()", "undefined"),
    ("var e;delete e?.a.b", "true"),
    ("var e;delete e?.a.b().c", "true"),
    ("var e;(e?.a).b", "TypeError"),
    ("var e;(e?.a).b()", "TypeError"),
    ("var e;(e?.a.b)()", "TypeError"),
    ("var o={};o.x?.y.z()", "undefined"),
    ("var o={};o.x?.y.z(...[1])", "undefined"),
    ("var o={};o.f?.(1).g()", "undefined"),
    ("var o={a:{b(){return this===o.a}}};o?.a.b()", "true"),
    ("var o={a:{b(){return this===o.a}}};(o?.a.b)()", "true"),
    ("var o={a:{b:0}};o?.a.b?.c()", "TypeError"),
    ("var o={a:{}};o?.a.b?.c()", "undefined"),
    ("var o={a:{}};o?.a.b.c()", "TypeError"),
    ("var e;e?.a.b`x`", "SyntaxError"),
    ("var e;if(e?.type.startsWith('a'))1;else 2", "2"),
    ("var e;!e?.type.startsWith('a')", "true"),
    ("var e;e?.a.b()||7", "7"),
    ("var e;e?.a.b()??7", "7"),
    ("var e;typeof e?.a.b()", "undefined"),
    (
        "class C{#p={m(){return 1}};static t(x){return x?.#p.m()}};C.t(null)",
        "undefined",
    ),
    (
        "class C{#p={m(){return 1}};static t(x){return x?.#p.m()}};C.t(new C)",
        "1",
    ),
    ("(async()=>{})()?.then.call.name", "call"),
    ("var e;for(var k in e?.a.b())1;3", "3"),
    ("var e;var {a}=e?.a.b()||{a:5};a", "5"),
    ("var e;(function(...r){return r.length})(e?.a.b(),1)", "2"),
    ("var e;e?.a.b(c++);var c=1;c", "1"),
    (
        "function f(e){return e?.type.startsWith('a')} f();f({type:'abc'})",
        "true",
    ),
    (
        "var f=e=>e?.type.startsWith('a')&&1;[f(),f({type:'a'})].join()",
        ",1",
    ),
    // Parenthesized optional member call evaluates arguments before throwing TypeError.
    (
        "var c=0;try{(null?.a.b)(c++)}catch(e){e.name+':'+c}",
        "TypeError:1",
    ),
    // Delete on parenthesized optional chain throws when base is nullish.
    ("var e;delete (e?.a).b", "TypeError"),
    // Private field delete through optional chain is a SyntaxError.
    ("class C{#p;m(){delete this?.#p}}", "SyntaxError"),
    // Computed key and call arguments are skipped when short-circuiting.
    ("var c=0;var e;e?.[c++].x(c++);c", "0"),
    // Delete skips computed key and subsequent call arguments when short-circuiting.
    (
        "var c=0;var e;var d=delete e?.a[c++].b(c++);d+':'+c",
        "true:0",
    ),
    // Parenthesized computed member call keeps `this`.
    ("var o={a:{b(){return this===o.a}}};(o?.a['b'])()", "true"),
];

fn run_cases_with(name: &str, cfg: VmConfig, jit_enabled: bool, warm_twice: bool) {
    let mut src = String::from("var T=[\n");
    for &(code, _) in CASES {
        src.push_str(&format!("  {},\n", serde_escape(code)));
    }
    src.push_str(
        r#"];
var out = [];
for (var t of T) {
  var r;
  try {
    r = String((0, eval)("(function(){return eval(" + JSON.stringify(t) + ")})()"));
  } catch (e) {
    r = e.name;
  }
  out.push(r);
}
out.join("\n");
"#,
    );

    let mut realm = Realm::with_config(cfg).unwrap();
    realm.set_jit_enabled(jit_enabled);
    let actual = if warm_twice {
        let r1 = realm.create_realm().unwrap();
        let _ = realm.eval_in_realm(r1, &src).unwrap();
        let r2 = realm.create_realm().unwrap();
        let val = realm.eval_in_realm(r2, &src).unwrap();
        realm.format_value(val)
    } else {
        let val = realm.eval(&src).unwrap();
        realm.format_value(val)
    };
    let expected = CASES
        .iter()
        .map(|&(_, exp)| exp)
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(
        actual,
        expected,
        "mismatch in mode {name}:\n{}",
        CASES
            .iter()
            .zip(actual.lines())
            .filter(|&(&(_, exp), got)| exp != got)
            .map(|(&(code, exp), got)| format!("  {code}: want {exp}, got {got}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
}

fn serde_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(ch),
        }
    }
    out.push('"');
    out
}

#[test]
fn optional_chaining_short_circuits_all_modes() {
    run_cases_with("NOJIT", VmConfig::default(), false, false);
    run_cases_with(
        "HOT=4096",
        VmConfig {
            hot_threshold: 4096,
            ..VmConfig::default()
        },
        true,
        false,
    );
    run_cases_with(
        "BASE=1",
        VmConfig {
            baseline_threshold: 1,
            ..VmConfig::default()
        },
        true,
        false,
    );
    run_cases_with(
        "HOT=50_SYNC",
        VmConfig {
            hot_threshold: 50,
            sync_jit: true,
            ..VmConfig::default()
        },
        true,
        false,
    );
    run_cases_with(
        "HOT=8_SYNC",
        VmConfig {
            hot_threshold: 8,
            sync_jit: true,
            ..VmConfig::default()
        },
        true,
        false,
    );
    run_cases_with(
        "NOBASE_HOT=50_SYNC",
        VmConfig {
            baseline_threshold: u32::MAX,
            hot_threshold: 50,
            sync_jit: true,
            ..VmConfig::default()
        },
        true,
        false,
    );
    run_cases_with(
        "SECOND_REALM",
        VmConfig {
            hot_threshold: 8,
            sync_jit: true,
            ..VmConfig::default()
        },
        true,
        true,
    );
}
