//! Regression tests for `for-in` optimizing JIT control-flow correctness
//! and JIT compile-panic containment on main and background worker threads.

#![cfg(feature = "jit")]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use ecmar::{Realm, VmConfig, VmStats};

#[derive(Clone, Copy, Debug)]
enum Mode {
    Interpreter,
    DefaultAsync,
    SyncTier2,
    SyncOptOnly,
}

impl Mode {
    const ALL_PART_A: [Self; 4] = [
        Self::Interpreter,
        Self::DefaultAsync,
        Self::SyncTier2,
        Self::SyncOptOnly,
    ];

    const ALL_PART_C: [Self; 3] = [Self::Interpreter, Self::SyncTier2, Self::DefaultAsync];

    fn config(self) -> VmConfig {
        match self {
            Self::Interpreter => VmConfig::default(),
            Self::DefaultAsync => VmConfig {
                hot_threshold: 8,
                sync_jit: false,
                ..VmConfig::default()
            },
            Self::SyncTier2 => VmConfig {
                hot_threshold: 8,
                sync_jit: true,
                sync_tier2_budget_ns_per_sec: u64::MAX,
                ..VmConfig::default()
            },
            Self::SyncOptOnly => VmConfig {
                baseline_threshold: u32::MAX,
                hot_threshold: 8,
                sync_jit: true,
                sync_tier2_budget_ns_per_sec: u64::MAX,
                ..VmConfig::default()
            },
        }
    }
}

fn run_and_capture(mode: Mode, source: &str) -> (String, VmStats) {
    let mut realm = Realm::with_config(mode.config()).expect("failed to create realm");
    if matches!(mode, Mode::Interpreter) {
        realm.set_jit_enabled(false);
    }
    realm.eval(source).expect("eval failed");
    let out = realm
        .console_output()
        .iter()
        .map(|entry| entry.message.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let stats = realm.stats();
    (out, stats)
}

fn assert_modes_match_interpreter(name: &str, source: &str, modes: &[Mode]) {
    let (expected, interp_stats) = run_and_capture(Mode::Interpreter, source);
    assert_eq!(
        interp_stats.jit_compile_panics, 0,
        "[Interpreter] {name}: unexpected jit_compile_panics"
    );
    for &mode in modes {
        if matches!(mode, Mode::Interpreter) {
            continue;
        }
        let (actual, stats) = run_and_capture(mode, source);
        assert_eq!(
            stats.jit_compile_panics, 0,
            "[{mode:?}] {name}: expected 0 jit_compile_panics, got {}",
            stats.jit_compile_panics
        );
        assert_eq!(
            actual, expected,
            "[{mode:?}] {name}: output mismatch vs Interpreter"
        );
    }
}

// ============================================================================
// Part A: Inlined repro tests from .agents/prep/46-repro/
// ============================================================================

const REPRO_SWITCH_JS: &str = r#"
function sw(o, f) { var r = ''; switch (f) { case 0: for (var k in o) r += o[k]; break; case 1: for (var q in o) r += k + o[q]; break; } return r; }
var t = 0; for (var i = 0; i < 4000; i++) t += sw({ a: 1, b: 2 }, i & 1).length; console.log(t);
"#;

const REPRO_BRANCH_JS: &str = r#"
function branch(o, f) {
  var r = 0;
  if (f) { for (var k in o) r += o[k]; } else { for (var q in o) r -= o[q]; }
  for (var z in o) r += o[z];
  return r;
}
var t = 0;
for (var i = 0; i < 4000; i++) t += branch({ a: 1, b: 2 }, i & 1);
console.log(t);
"#;

const REPRO_ABORT_JS: &str = r#"
for (var j = 0; j < 6; j++) {
  var f = new Function('o', 'f', 'var r="",k="";switch(f){case 0:for(var k in o)r+=o[k]+' + j + ';break;case 1:for(var q in o)r+=k+o[q];break}return r');
  var t = 0;
  for (var i = 0; i < 4000; i++) t += f({ a: 1, b: 2 }, i & 1).length;
  console.log(j, t);
}
"#;

const REPRO_FOR_IN_VALUES_JS: &str = r#"
function sorted(o){var n=0;for(var k in o)n+=o[k];var ks=Object.keys(o);ks.reverse();var s='';for(var i=0;i<ks.length;i++)s+=ks[i]+o[ks[i]];return n+s}
function assign(o){var n=0;for(var k in o)n+=o[k];var ks=Object.keys(o);ks[0]='b';ks[1]='a';return n+':'+o[ks[0]]+o[ks[1]]}
function back(o){var r='';for(var k in o)r+=o[k];delete o.b;o.c=7;for(var q in o){if(q==='c'){delete o.c;o.b=9;r+='|'+o[q]}else r+='|'+o[q]}return r}
function branch(o,f){var r='';if(f){for(var k in o)r+=o[k]}else{for(var q in o)r+=o[q]+'-'}for(var z in o)r+=o[z]+'+';return r}
function nested(o){var r='';for(var k in o)for(var q in o)r+=o[k]+o[q];return r}
function twice(o,p){var r='';for(var k in o){var x=o[k];o[k]=x+1;r+=o[k];o[k]=x;if(k in p)r+=p[k]}return r}
function del(o){var r='';for(var k in o){r+=k+o[k];delete o.b}return r}
function add(o){var r='';for(var k in o){r+=k+o[k];o.zz=5}return r}
function swap(o,p){var r='';for(var k in o){r+=o[k];o=p;r+=o[k]}return r}
function prev(o){var r='',l;for(var k in o){if(l)r+=o[l]+',';l=k;r+=o[k]}return r+o[l]+o[k]}
function mutk(o){var r='';for(var k in o){k=k+'';r+=o[k];k='a';r+=o[k]}return r}
function acc(){var o={a:1};Object.defineProperty(o,'h',{value:5,enumerable:false});o.b=2;Object.defineProperty(o,'g',{get(){return 'G'+this.b},enumerable:true});o.c=3;return o}
function sym(){var o={a:1};o[Symbol.iterator]=9;o.b=2;return o}
function num(){var o={b:1,a:2};o[5]=5;o[1]=11;o.z=3;return o}
function big(){var o={};for(var i=0;i<14;i++)o['p'+i]=i;return o}
class P{#x=1;a=1;b=2;get(){return this.#x}}
function all(o){var r='';for(var k in o)r+=k+o[k];return r}
var par=Object.create({inh:4,a:0});par.a=1;par.b=2;
var out=[];
for(var t=0;t<400;t++){var l=[sorted({a:1,b:2,c:3}),assign({a:1,b:2}),back({a:1,b:2}),branch({a:1,b:2},t&1),nested({a:1,b:2}),twice({a:1,b:2},{a:5}),del({a:1,b:2,c:3}),add({a:1,b:2}),swap({a:1,b:2},{b:3,a:4}),prev({a:1,b:2,c:3}),mutk({a:1,b:2}),all(acc()),all(sym()),all(num()),all(big()),all(new P),all(par),all([4,5]),all('xy'),all({}),nested(acc())].join(' ');if(t&1)l=l;if(out[out.length-1]!==l&&out[out.length-2]!==l)out.push(l)}
console.log(out.join('\n'));
Object.prototype.EX=1;console.log(all({a:1}),nested({a:1}));delete Object.prototype.EX;console.log(all({a:1}),all(par));
Object.defineProperty(Object.prototype,'a',{value:1,enumerable:false,writable:true,configurable:true});console.log(all({a:1,b:2}),del({a:1,b:2,c:3}));delete Object.prototype.a;
"#;

const REPRO_SHAPE_CHANGES_JS: &str = r#"
function v1(o){var r='';for(var k in o)r+=o[k];delete o.b;o.c=7;for(var q in o){if(q==='c'){delete o.c;o.b=9}r+='|'+o[q]}return r}
function v2(o,n){var r='';for(var j=0;j<n;j++){for(var k in o){if(j==1&&k==='c'){delete o.c;o.b=9}r+=o[k]+','}if(j==0){delete o.b;o.c=7}}return r}
function mk(x){var o={};o.a=1;if(x){o.b=2}else{o.c=7}return o}
function v3(o,p){var r='';for(var k in o){r+=o[k]}for(var q in o){if(q==='c'){delete o.c;o.b=9}r+=o[q]+','}return r}
function v4(o){var r='';for(var k in o)r+=o[k];o.c=3;o.d=4;for(var q in o){if(q==='c'){delete o.d;delete o.c}r+=o[q]+','}return r}
function v5(o){var r='';o.c=3;for(var k in o)r+=o[k];delete o.c;o.d=5;for(var q in o){if(q==='d'){delete o.d;o.c=8}r+=o[q]+','}return r}
var S={};for(var t=0;t<600;t++){S['1 '+v1({a:1,b:2})]=1;S['1m '+v1(mk(1))]=1;S['2 '+v2({a:1,b:2},2)]=1;S['2m '+v2(mk(1),2)]=1;S['3 '+v3(mk(t&1))]=1;S['4 '+v4(mk(1))]=1;S['5 '+v5(mk(1))]=1}
console.log(Object.keys(S).join('\n'))
"#;

#[test]
fn repro_switch() {
    assert_modes_match_interpreter("repro_switch", REPRO_SWITCH_JS, &Mode::ALL_PART_A);
}

#[test]
fn repro_branch() {
    assert_modes_match_interpreter("repro_branch", REPRO_BRANCH_JS, &Mode::ALL_PART_A);
}

#[test]
fn repro_abort() {
    assert_modes_match_interpreter("repro_abort", REPRO_ABORT_JS, &Mode::ALL_PART_A);
}

#[test]
fn repro_for_in_values() {
    assert_modes_match_interpreter(
        "repro_for_in_values",
        REPRO_FOR_IN_VALUES_JS,
        &Mode::ALL_PART_A,
    );
}

#[test]
fn repro_shape_changes() {
    assert_modes_match_interpreter(
        "repro_shape_changes",
        REPRO_SHAPE_CHANGES_JS,
        &Mode::ALL_PART_A,
    );
}

// ============================================================================
// Part B: Compile-panic containment tests
// ============================================================================

static PANIC_HOOK_LOCK: Mutex<()> = Mutex::new(());

struct PanicHookGuard {
    _lock: MutexGuard<'static, ()>,
}

impl PanicHookGuard {
    fn arm(fn_name: &'static str) -> Self {
        let lock = PANIC_HOOK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        Realm::set_test_compile_panic_fn(Some(fn_name));
        Self { _lock: lock }
    }
}

impl Drop for PanicHookGuard {
    fn drop(&mut self) {
        Realm::set_test_compile_panic_fn(None);
    }
}

#[test]
fn compile_panic_on_main_thread_is_contained() {
    let _guard = PanicHookGuard::arm("boom_fn");

    let script = r#"
function boom_fn(n) {
    var s = 0;
    for (var i = 0; i < 4; i++) s += n + i;
    return s;
}
function ok_fn(n) {
    var s = 0;
    for (var i = 0; i < 4; i++) s += n * 2 + i;
    return s;
}
var a = 0;
var b = 0;
for (var j = 0; j < 200; j++) {
    a += boom_fn(j);
    b += ok_fn(j);
}
console.log(a + "," + b);
"#;

    let (expected, _) = run_and_capture(Mode::Interpreter, script);

    let cfg = VmConfig {
        sync_jit: true,
        hot_threshold: 8,
        jit_loop_free_threshold: 8,
        baseline_threshold: u32::MAX,
        sync_tier2_budget_ns_per_sec: u64::MAX,
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg).expect("failed to create realm");
    realm.eval(script).expect("eval failed");
    let actual = realm
        .console_output()
        .iter()
        .map(|entry| entry.message.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let stats = realm.stats();

    assert_eq!(actual, expected, "boom_fn/ok_fn output mismatch");
    assert!(
        stats.jit_compile_panics >= 1,
        "expected jit_compile_panics >= 1, got {}",
        stats.jit_compile_panics
    );
    assert!(
        stats.native_jit_compilations >= 1,
        "expected ok_fn to still compile (native_jit_compilations >= 1), got {}",
        stats.native_jit_compilations
    );
}

#[test]
fn compile_panic_on_worker_thread_is_contained() {
    let _guard = PanicHookGuard::arm("boom_fn");

    let script = r#"
function boom_fn(n) {
    var s = 0;
    for (var i = 0; i < 4; i++) s += n + i;
    return s;
}
function ok_fn(n) {
    var s = 0;
    for (var i = 0; i < 4; i++) s += n * 2 + i;
    return s;
}
function ok_fn2(n) {
    var s = 0;
    for (var i = 0; i < 4; i++) s += n * 3 + i;
    return s;
}
var a = 0;
var b = 0;
var c = 0;
for (var j = 0; j < 200; j++) {
    a += boom_fn(j);
}
for (var j = 0; j < 200; j++) {
    b += ok_fn(j);
    c += ok_fn2(j);
}
console.log(a + "," + b + "," + c);
"#;

    let (expected, _) = run_and_capture(Mode::Interpreter, script);

    let cfg = VmConfig {
        sync_jit: false,
        hot_threshold: 8,
        jit_loop_free_threshold: 8,
        baseline_threshold: u32::MAX,
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg).expect("failed to create realm");
    realm.eval(script).expect("first eval failed");

    // Allow background worker threads time to process queued jobs, then drive
    // a second wave so completed results are drained and installed.
    let followup = r#"
var x = 0;
for (var j = 0; j < 100; j++) {
    x += boom_fn(j) + ok_fn(j) + ok_fn2(j);
}
console.log(x);
"#;
    let mut stats = realm.stats();
    for _ in 0..200 {
        if stats.jit_compile_panics >= 1 && stats.native_jit_compilations >= 1 {
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
        realm
            .eval("boom_fn(1); ok_fn(1); ok_fn2(1);")
            .expect("poll eval failed");
        stats = realm.stats();
    }
    realm.eval(followup).expect("followup eval failed");
    let final_stats = realm.stats();

    let first_line = realm
        .console_output()
        .first()
        .map(|entry| entry.message.as_str())
        .unwrap_or("");
    assert_eq!(first_line, expected, "worker-thread boom_fn/ok_fn mismatch");
    assert!(
        final_stats.jit_compile_panics >= 1,
        "expected jit_compile_panics >= 1 on worker thread, got {} (native={}, bg_discarded={}, bg_unsupported={})",
        final_stats.jit_compile_panics,
        final_stats.native_jit_compilations,
        final_stats.jit_bg_discarded,
        final_stats.jit_bg_discard_unsupported
    );
    assert!(
        final_stats.native_jit_compilations >= 1,
        "expected worker thread to survive and compile ok_fn/ok_fn2 (native_jit_compilations >= 1), got {}",
        final_stats.native_jit_compilations
    );
}

// ============================================================================
// Part C: Seeded `for-in` control-flow differential generator (seeds 1..=120)
// ============================================================================

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn range(&mut self, max: u64) -> u64 {
        self.next() % max
    }

    fn pick<'a>(&mut self, items: &[&'a str]) -> &'a str {
        items[self.range(items.len() as u64) as usize]
    }
}

fn gen_for_in_body_snippet(rng: &mut Rng, key_var: &str, obj_var: &str, other_var: &str) -> String {
    match rng.range(10) {
        0 => format!("r += {key_var} + ':' + {obj_var}[{key_var}] + '|';"),
        1 => format!(
            "if ({key_var} === 'b') {{ delete {obj_var}.b; {obj_var}.d = 7; }} r += {obj_var}[{key_var}] + ',';"
        ),
        2 => format!("if ({key_var} === 'a') {{ {obj_var}.zz = 9; }} r += {key_var};"),
        3 => format!(
            "var tmp = {obj_var}; {obj_var} = {other_var}; {other_var} = tmp; r += String({obj_var}[{key_var}]);"
        ),
        4 => format!(
            "if ({key_var} === 'c') continue; r += {key_var} + String({obj_var}[{key_var}]);"
        ),
        5 => format!("if ({key_var} === 'b') break; r += String({obj_var}[{key_var}]);"),
        6 => format!(
            "try {{ r += String({obj_var}[{key_var}]); }} catch (e) {{ r += 'ERR:' + e.message; }}"
        ),
        7 => format!(
            "var ks = Object.keys({obj_var}); ks.sort(); if (t & 1) ks.reverse(); r += ks.join('');"
        ),
        8 => format!(
            "var ks2 = Object.keys({obj_var}); ks2.push('a'); if ({obj_var}[ks2[0]] !== undefined) r += {obj_var}[ks2[0]];"
        ),
        _ => format!("if ({key_var} in {other_var}) {{ r += String({other_var}[{key_var}]); }}"),
    }
}

fn gen_for_in_block(rng: &mut Rng, depth: u32, key_var: &str) -> String {
    let body_a = gen_for_in_body_snippet(rng, key_var, "o", "p");
    let body_b = gen_for_in_body_snippet(rng, key_var, "p", "o");
    let kind = if depth > 0 {
        rng.range(4)
    } else {
        rng.range(7)
    };
    match kind {
        0 => format!(
            "if (f & 1) {{ for (var {key_var} in o) {{ {body_a} }} }} else {{ for (var {key_var} in p) {{ {body_b} }} }}"
        ),
        1 => format!(
            "switch (f % 3) {{ \
                case 0: for (var {key_var} in o) {{ {body_a} }} break; \
                case 1: for (var {key_var} in p) {{ {body_b} }} break; \
                default: for (var {key_var} in o) {{ if ({key_var} === '0') continue; r += {key_var}; }} break; \
            }}"
        ),
        2 => format!(
            "try {{ for (var {key_var} in o) {{ {body_a} }} }} \
             catch (e) {{ r += 'C:' + e.message; }} \
             finally {{ for (var {key_var} in p) {{ r += {key_var}; }} }}"
        ),
        3 => format!(
            "var ks = Object.keys(o); ks.sort(); ks.reverse(); \
             for (var i = 0; i < ks.length; i++) {{ var lk = ks[i]; if (lk === 'b') delete o.c; r += lk + ':' + o[lk]; }} \
             for (var {key_var} in o) {{ {body_a} }}"
        ),
        4 => {
            let inner_key = if key_var == "k" { "q" } else { "z" };
            let inner_body = gen_for_in_body_snippet(rng, inner_key, "p", "o");
            format!(
                "for (var {key_var} in o) {{ \
                    try {{ r += String(o[{key_var}]); }} catch (e) {{ r += 'E'; }} \
                    for (var {inner_key} in p) {{ {inner_body} }} \
                }}"
            )
        }
        5 => format!(
            "for (var {key_var} in o) {{ \
                {body_a} \
                if (o.a === 1) {{ o.e = 11; delete o.a; }} \
                if ({key_var} === '5') break; \
            }}"
        ),
        _ => {
            let nested = gen_for_in_block(rng, depth + 1, "q");
            format!("for (var {key_var} in o) {{ {nested} }}")
        }
    }
}

fn generate_for_in_program(seed: u64) -> String {
    let mut rng = Rng::new(seed.wrapping_mul(0xD1B5_4A32_D192_ED03).wrapping_add(1));
    let iters = 16 + rng.range(9); // 16..=24 iterations (> 2x hot_threshold=8)
    let key_names = ["k", "q", "z"];
    let num_blocks = 2 + rng.range(3); // 2..=4 blocks inside the hot function

    let mut blocks = String::new();
    for _ in 0..num_blocks {
        let kv = rng.pick(&key_names);
        blocks.push_str(&gen_for_in_block(&mut rng, 0, kv));
        blocks.push('\n');
    }

    let getter_mode = rng.range(4);
    let getter_def = match getter_mode {
        0 => {
            "Object.defineProperty(o, 'g', { get: function() { return 'G' + this.a; }, enumerable: true, configurable: true });"
        }
        1 => {
            "Object.defineProperty(o, 'g', { get: function() { if (t % 3 === 0) throw new Error('boom' + t); return 'OK'; }, enumerable: true, configurable: true });"
        }
        2 => {
            "Object.defineProperty(o, 'g', { get: function() { delete this.c; return 42; }, enumerable: true, configurable: true });"
        }
        _ => {
            "Object.defineProperty(o, 'g', { get: function() { return this[0] + this[5]; }, enumerable: true, configurable: true });"
        }
    };

    let non_enum_def = match rng.range(2) {
        0 => {
            "Object.defineProperty(o, 'hidden', { value: 99, enumerable: false, configurable: true });"
        }
        _ => {
            "Object.defineProperty(p, 'hiddenP', { value: 77, enumerable: false, configurable: true });"
        }
    };

    let use_alias = if rng.range(2) == 0 {
        "var alias = o; if (t % 5 === 0) { var sw = o; o = p; p = sw; } alias.x = t & 3;"
    } else {
        "if (t % 4 === 0) { delete p.b; p.c = 8; }"
    };

    format!(
        r#"
function mkObj(t) {{
    var o = {{ a: 1, b: 2, c: 3 }};
    o[0] = 10 + (t & 7);
    o[5] = 20 + (t & 3);
    {getter_def}
    var p = {{ b: 4, a: 5, c: 6 }};
    p[0] = 30;
    p[5] = 40;
    {non_enum_def}
    return [o, p];
}}
function runOne(o, p, f, t) {{
    var r = '';
    {use_alias}
    {blocks}
    return r;
}}
var acc = 0;
var last = '';
for (var t = 0; t < {iters}; t++) {{
    var pair = mkObj(t);
    try {{
        var res = runOne(pair[0], pair[1], t, t);
        acc = (acc * 31 + res.length) | 0;
        if (t === {iters} - 1 || (t % 17 === 0)) {{
            last += res + ';';
        }}
    }} catch (e) {{
        acc = (acc * 31 + 7) | 0;
        if (t === {iters} - 1 || (t % 17 === 0)) {{
            last += 'THROW:' + e.message + ';';
        }}
    }}
}}
console.log(acc + ':' + last.length + ':' + last);
"#
    )
}

fn run_seed_range(start: u64, end: u64) {
    for seed in start..=end {
        let script = generate_for_in_program(seed);
        let name = format!("for_in_cf_seed_{seed}");
        assert_modes_match_interpreter(&name, &script, &Mode::ALL_PART_C);
    }
}

#[test]
fn for_in_cf_seeds_1_5() {
    run_seed_range(1, 5);
}

#[test]
fn for_in_cf_seeds_6_10() {
    run_seed_range(6, 10);
}

#[test]
fn for_in_cf_seeds_11_15() {
    run_seed_range(11, 15);
}

#[test]
fn for_in_cf_seeds_16_20() {
    run_seed_range(16, 20);
}

#[test]
fn for_in_cf_seeds_21_25() {
    run_seed_range(21, 25);
}

#[test]
fn for_in_cf_seeds_26_30() {
    run_seed_range(26, 30);
}

#[test]
fn for_in_cf_seeds_31_35() {
    run_seed_range(31, 35);
}

#[test]
fn for_in_cf_seeds_36_40() {
    run_seed_range(36, 40);
}
