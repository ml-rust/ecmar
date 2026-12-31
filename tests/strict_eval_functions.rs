//! Regression tests for hoisted `function` declarations inside strict `eval`
//! (both indirect and direct) and strict blocks, across interpreter and JIT tiers.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

#[derive(Clone, Copy, Debug)]
enum Mode {
    Interpreter,
    DefaultJit,
    SyncBaseline,
    SyncTier2,
}

impl Mode {
    const ALL: [Self; 4] = [
        Self::Interpreter,
        Self::DefaultJit,
        Self::SyncBaseline,
        Self::SyncTier2,
    ];
}

fn run_and_capture(mode: Mode, source: &str) -> String {
    let config = match mode {
        Mode::Interpreter | Mode::DefaultJit => VmConfig::default(),
        Mode::SyncBaseline => VmConfig {
            baseline_threshold: 2,
            hot_threshold: 1_000_000,
            sync_jit: true,
            ..VmConfig::default()
        },
        Mode::SyncTier2 => VmConfig {
            baseline_threshold: 2,
            hot_threshold: 8,
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..VmConfig::default()
        },
    };
    let mut realm = Realm::with_config(config).expect("failed to create realm");
    if matches!(mode, Mode::Interpreter) {
        realm.set_jit_enabled(false);
    }
    realm.eval(source).expect("eval failed");
    realm
        .console_output()
        .iter()
        .map(|entry| entry.message.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

const STRICT_EVAL_FUNCTIONS_JS: &str = r#"function t(n,s){var r;try{r=(0,eval)(s)}catch(e){r=e.name}console.log(n,String(r))}
t('strict eval, fn called by arrow','"use strict";(()=>{var r;r=qq(1);globalThis.R=r})();function qq(a){return a+1}globalThis.R');
t('strict eval, let + arrow','"use strict";(()=>{const o=1,s=q1("a")||"b";globalThis.R=s})();function q1(o,e){switch(o){case"a":try{return q2(e)}catch{return null}default:return null}}function q2(o){return 5}globalThis.R');
t('strict eval, inner fn call','"use strict";(function(){globalThis.R=q3()})();function q3(){return 7}globalThis.R');
t('strict eval, inner hoisted names','"use strict";(()=>{const o=1;let r=f();function f(){return g1x()}globalThis.R=r})();function g1x(){return 9}globalThis.R');
t('strict eval, sibling','"use strict";(()=>{globalThis.R=q4()})();function q4(){return q5()}function q5(){return 3}globalThis.R');
t('sloppy eval, same','(()=>{globalThis.R=q6()})();function q6(){return q7()}function q7(){return 3}globalThis.R');
t('direct','x');
console.log(function(){"use strict";return eval('(()=>{globalThis.R=z1()})();function z1(){return z2()}function z2(){return 3}globalThis.R')}());
t('getScript','var o={currentScript:function(){if("undefined"==typeof document)return null;return 5}};o.currentScript()');"#;

const EXPECTED: &str = "\
strict eval, fn called by arrow 2
strict eval, let + arrow 5
strict eval, inner fn call 7
strict eval, inner hoisted names 9
strict eval, sibling 3
sloppy eval, same 3
direct ReferenceError
3
getScript null";

#[test]
fn strict_eval_functions_parity() {
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, STRICT_EVAL_FUNCTIONS_JS);
        assert_eq!(actual, EXPECTED, "mismatch in mode {mode:?}");
    }
}

#[test]
fn strict_block_function_hoisting_identity() {
    let src = r#"
"use strict";
const out = [];
out.push((0, eval)('"use strict"; const a = f; function f() { return 1; } a === f;'));
out.push((0, eval)('"use strict"; f = 42; function f() {} f;'));
out.push((() => {
    {
        const a = g;
        function g() { return 2; }
        return a === g && g() === 2;
    }
})());
console.log(out.join(","));
"#;
    for mode in Mode::ALL {
        let actual = run_and_capture(mode, src);
        assert_eq!(actual, "true,42,true", "mismatch in mode {mode:?}");
    }
}
