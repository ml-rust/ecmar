//! Plan 31 required checks:
//! - Can-change table tests (one per `Effects` bit: `SHAPES`, `ELEMENTS`, `LENGTHS`,
//!   `GLOBALS`, `CALLS_JS`, `MAY_GC`), verifying that mutations inside hot loops are
//!   observed and match the interpreter.
//! - Seeded differential fuzzer generating 60 random arithmetic/array/object/branch/
//!   loop/call programs and asserting exact parity across:
//!   1. Interpreter (`NOJIT`: thresholds disabled)
//!   2. Legacy Tier-2 (`NOOPT=1`, `sync_jit: true`)
//!   3. New typed SSA optimiser (`opt` enabled, `sync_jit: true`)
#![cfg(feature = "jit")]
#![allow(clippy::expect_used, clippy::panic)]

use std::sync::Mutex;

use ecmar::{JsValue, Realm, VmConfig};

static ENV_LOCK: Mutex<()> = Mutex::new(());

fn eval_with_cfg(src: &str, cfg: VmConfig, label: &str) -> (String, ecmar::VmStats) {
    let mut realm = Realm::with_config(cfg).expect("realm init");
    let val: JsValue = realm.eval(src).unwrap_or_else(|e| panic!("{label}: {e:?}"));
    (realm.format_value(val), realm.stats())
}

fn sync_tier2_cfg() -> VmConfig {
    VmConfig {
        baseline_threshold: u32::MAX,
        hot_threshold: 16,
        sync_jit: true,
        ..VmConfig::default()
    }
}

fn nojit_cfg() -> VmConfig {
    VmConfig {
        baseline_threshold: u32::MAX,
        hot_threshold: u32::MAX,
        ..VmConfig::default()
    }
}

fn assert_can_change_matches_interp(src: &str, expected: &str) {
    let _guard = ENV_LOCK.lock().expect("env lock");
    // SAFETY: serialized by ENV_LOCK inside this integration test binary.
    unsafe {
        std::env::remove_var("NOOPT");
    }
    let (interp, _) = eval_with_cfg(src, nojit_cfg(), "NOJIT");
    let (opt, _) = eval_with_cfg(src, sync_tier2_cfg(), "Tier2-OPT");
    assert_eq!(interp, expected, "interpreter mismatch for:\n{src}");
    assert_eq!(opt, interp, "Tier-2 opt mismatch for:\n{src}");
}

// ---------------------------------------------------------------------------
// Can-change table tests (one per `Effects` bit)
// ---------------------------------------------------------------------------

#[test]
fn effects_shapes_mutation_observed_in_loop() {
    let src = r#"
        function f(o, addExtra) {
            let s = 0;
            for (let i = 0; i < 64; i++) {
                s = (s + o.x) | 0;
                if (i === 32) {
                    o.x = (o.x + 7) | 0;
                    if (addExtra) o.y = 99;
                }
            }
            return s;
        }
        let acc = 0;
        for (let k = 0; k < 40; k++) {
            const o = { x: k % 5 };
            acc = (acc + f(o, k === 35)) | 0;
        }
        acc;
    "#;
    assert_can_change_matches_interp(src, "13800");
}

#[test]
fn effects_elements_mutation_observed_in_loop() {
    let src = r#"
        function f(a) {
            let s = 0;
            for (let i = 0; i < 40; i++) {
                s = (s + a[2]) | 0;
                if (i === 20) a[2] = (a[2] + 10) | 0;
            }
            return s;
        }
        let acc = 0;
        for (let k = 0; k < 40; k++) {
            const arr = [1, 2, k, 4, 5];
            acc = (acc + f(arr)) | 0;
        }
        acc;
    "#;
    assert_can_change_matches_interp(src, "38800");
}

#[test]
fn effects_lengths_mutation_observed_in_loop() {
    let src = r#"
        function f(a) {
            let s = 0;
            for (let i = 0; i < a.length; i++) {
                s = (s + a[i]) | 0;
                if (i === 2 && a.length === 6) a.length = 4;
            }
            return s;
        }
        let acc = 0;
        for (let k = 0; k < 40; k++) {
            const arr = [1, 2, 3, 4, 5, 6];
            acc = (acc + f(arr)) | 0;
        }
        acc;
    "#;
    assert_can_change_matches_interp(src, "400");
}

#[test]
fn effects_globals_mutation_observed_in_loop() {
    let src = r#"
        var g = 3;
        function f(n) {
            let s = 0;
            for (let i = 0; i < n; i++) {
                s = (s + g) | 0;
                if (i === 15) g = (g + 1) | 0;
            }
            return s;
        }
        let acc = 0;
        for (let k = 0; k < 40; k++) {
            g = 3;
            acc = (acc + f(32)) | 0;
        }
        acc;
    "#;
    assert_can_change_matches_interp(src, "4480");
}

#[test]
fn effects_calls_js_mutation_observed_in_loop() {
    let src = r#"
        var state = { v: 2 };
        function bump(i) {
            if (i === 10) state.v = 9;
            return state.v;
        }
        function f(o) {
            let s = 0;
            for (let i = 0; i < 24; i++) {
                const a = o.v;
                const b = bump(i);
                s = (s + a + b) | 0;
            }
            return s;
        }
        let acc = 0;
        for (let k = 0; k < 40; k++) {
            state = { v: 2 };
            acc = (acc + f(state)) | 0;
        }
        acc;
    "#;
    assert_can_change_matches_interp(src, "11400");
}

#[test]
fn effects_may_gc_preserves_live_values_in_loop() {
    let src = r#"
        function f(base) {
            let s = 0;
            let keep = [base, base + 1, base + 2];
            for (let i = 0; i < 40; i++) {
                const tmp = [i, i + 1, i + 2, i + 3];
                s = (s + keep[1] + tmp[2]) | 0;
            }
            return s;
        }
        let acc = 0;
        for (let k = 0; k < 40; k++) {
            acc = (acc + f(k & 7)) | 0;
        }
        acc;
    "#;
    assert_can_change_matches_interp(src, "41600");
}

// ---------------------------------------------------------------------------
// Seeded random differential suite (60 programs × 3 execution modes)
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, max: usize) -> usize {
        (self.next() as usize) % max
    }
}

fn gen_program(seed: usize, rng: &mut Rng) -> String {
    let kind = seed % 6;
    let c1 = (rng.range(11) as i32) + 1;
    let c2 = (rng.range(7) as i32) + 2;
    let c3 = (rng.range(15) as i32) + 1;
    let n = (rng.range(24) + 8) as i32;
    let op = ["+", "-", "^", "|"][rng.range(4)];

    match kind {
        // Pure wrapping arithmetic + branch
        0 => format!(
            r#"
            function run(x, y) {{
                let s = {c1};
                for (let i = 0; i < {n}; i++) {{
                    const t = ((x {op} i) + (y - {c2})) | 0;
                    if ((t & 3) === 0) s = (s + t) | 0;
                    else s = (s ^ ((t + {c3}) | 0)) | 0;
                }}
                return s;
            }}
            let out = 0;
            for (let k = 0; k < 35; k++) out = (out + run(k, k + {c2})) | 0;
            out;
            "#
        ),
        // Dense int array read + conditional accumulate
        1 => format!(
            r#"
            const arr = [];
            for (let i = 0; i < {n}; i++) arr.push(((i * {c1}) + {c3}) % 29);
            function run(a) {{
                let s = 0;
                for (let i = 0; i < a.length; i++) {{
                    const v = a[i];
                    if (v >= {c2}) s = (s + v) | 0;
                    else s = (s - v) | 0;
                }}
                return s;
            }}
            let out = 0;
            for (let k = 0; k < 35; k++) out = (out + run(arr)) | 0;
            out;
            "#
        ),
        // Fixed-bound array read/write
        2 => format!(
            r#"
            const arr = [];
            for (let i = 0; i < {n}; i++) arr.push((i + {c1}) | 0);
            function run(a) {{
                const len = a.length;
                let s = 0;
                for (let i = 0; i < len; i++) {{
                    const v = (a[i] + {c2}) | 0;
                    a[i] = (v ^ {c3}) | 0;
                    s = (s + a[i]) | 0;
                }}
                return s;
            }}
            let out = 0;
            for (let k = 0; k < 35; k++) out = (out + run(arr)) | 0;
            out;
            "#
        ),
        // Object field reads and writes
        3 => format!(
            r#"
            const obj = {{ a: {c1}, b: {c2}, c: {c3} }};
            function run(o) {{
                let s = 0;
                for (let i = 0; i < {n}; i++) {{
                    o.a = ((o.a + o.b) ^ i) | 0;
                    if (o.a > o.c) s = (s + o.a) | 0;
                    else s = (s + o.b) | 0;
                }}
                return s;
            }}
            let out = 0;
            for (let k = 0; k < 35; k++) out = (out + run(obj)) | 0;
            out;
            "#
        ),
        // Small helper call inside loop
        4 => format!(
            r#"
            const mix = (x, y) => ((x {op} y) + {c1}) | 0;
            function run(base) {{
                let s = base;
                for (let i = 0; i < {n}; i++) {{
                    s = mix(s, (i + {c2}) | 0);
                }}
                return s;
            }}
            let out = 0;
            for (let k = 0; k < 35; k++) out = (out + run(k)) | 0;
            out;
            "#
        ),
        // Float64Array / double arithmetic
        _ => format!(
            r#"
            const fa = new Float64Array({n});
            for (let i = 0; i < fa.length; i++) fa[i] = (i % {c2}) + 0.5;
            function run(a) {{
                let s = 0;
                for (let i = 0; i < a.length; i++) {{
                    s += a[i];
                }}
                return s;
            }}
            let out = 0;
            for (let k = 0; k < 35; k++) out += run(fa);
            out;
            "#
        ),
    }
}

#[test]
fn random_differential_60_programs_three_modes() {
    let _guard = ENV_LOCK.lock().expect("env lock");
    let mut rng = Rng(0x31_D5_F0_22_20_26_12_27);

    for idx in 0..60 {
        let src = gen_program(idx, &mut rng);

        // Mode 1: Interpreter (NOJIT)
        // SAFETY: serialized by ENV_LOCK inside this integration test binary.
        unsafe {
            std::env::remove_var("NOOPT");
        }
        let (interp, _) = eval_with_cfg(&src, nojit_cfg(), &format!("interp#{idx}"));

        // Mode 2: Legacy Tier-2 (NOOPT=1, sync_jit: true)
        // SAFETY: serialized by ENV_LOCK inside this integration test binary.
        unsafe {
            std::env::set_var("NOOPT", "1");
        }
        let (legacy, _) = eval_with_cfg(&src, sync_tier2_cfg(), &format!("legacy-t2#{idx}"));

        // Mode 3: New typed SSA optimiser (opt enabled, sync_jit: true)
        // SAFETY: serialized by ENV_LOCK inside this integration test binary.
        unsafe {
            std::env::remove_var("NOOPT");
        }
        let (opt, _) = eval_with_cfg(&src, sync_tier2_cfg(), &format!("opt#{idx}"));

        assert_eq!(
            legacy, interp,
            "program #{idx} legacy Tier-2 mismatch against interpreter:\n{src}"
        );
        assert_eq!(
            opt, interp,
            "program #{idx} typed opt mismatch against interpreter:\n{src}"
        );
    }
}
