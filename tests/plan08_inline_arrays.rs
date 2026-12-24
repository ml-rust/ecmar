//! Integration tests for Plan 08 item H (short-lived inline arrays and promotion).

use ecmar::{EcmaError, EcmaResult, Realm, VmConfig};

fn run_with_config(source: &str, config: VmConfig, verify_edges: bool) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    #[cfg(feature = "gc-verify-edges")]
    if verify_edges {
        realm.set_verify_minor_gc_edges(true);
    }
    let _ = verify_edges;
    let value = realm.eval(source)?;
    Ok(realm.format_value(value))
}

fn modes() -> [(&'static str, VmConfig); 4] {
    [
        (
            "interpreter",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
        ),
        ("default", VmConfig::default()),
        (
            "sync_jit",
            VmConfig {
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "nobase_cranelift",
            VmConfig {
                sync_jit: true,
                hot_threshold: 50,
                baseline_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
    ]
}

fn assert_all_modes(script: &str, expected: &str, verify_edges: bool) -> EcmaResult<()> {
    for (mode, config) in modes() {
        let got = run_with_config(script, config, verify_edges)?;
        if got != expected {
            return Err(EcmaError::TypeError(format!(
                "mode {mode}: expected {expected:?}, got {got:?}"
            )));
        }
    }
    Ok(())
}

#[test]
fn inline_pair_literal_and_promote_on_push() -> EcmaResult<()> {
    let script = r#"
        function pairSum(n) {
            let total = 0;
            for (let i = 0; i < n; i++) {
                const a = [i, i + 1];
                a[0] = a[0] + 2;
                total += a.length + a[0] + a[1];
            }
            return total;
        }
        function grow() {
            const a = [1, 2];
            for (let i = 3; i <= 12; i++) {
                a.push(i);
            }
            return a.length + ":" + a[0] + ":" + a[7] + ":" + a[11] + ":" + a.pop();
        }
        const s = pairSum(200);
        const g = grow();
        s + "|" + g
    "#;
    assert_all_modes(script, "40800|12:1:8:12:12", false)
}

#[test]
fn inline_array_grows_during_iteration() -> EcmaResult<()> {
    let script = r#"
        function testForOf() {
            const a = [1, 2];
            let sum = 0;
            let count = 0;
            for (const x of a) {
                sum += x;
                count++;
                if (a.length < 12) {
                    a.push(a.length + 1);
                }
            }
            return count + ":" + sum + ":" + a.length;
        }
        function testForEach() {
            const a = [10, 20];
            let sum = 0;
            a.forEach(function (v, idx) {
                sum += v;
                if (idx === 0) {
                    for (let k = 0; k < 10; k++) {
                        a.push(k);
                    }
                }
            });
            return sum + ":" + a.length;
        }
        testForOf() + "|" + testForEach()
    "#;
    assert_all_modes(script, "12:78:12|30:12", false)
}

#[test]
fn inline_array_grows_during_sort_comparator() -> EcmaResult<()> {
    let script = r#"
        function run() {
            const a = [4, 2, 3, 1];
            let grew = false;
            a.sort(function (x, y) {
                if (!grew) {
                    grew = true;
                    for (let i = 10; i < 20; i++) {
                        a.push(i);
                    }
                }
                return x - y;
            });
            return a.length + ":" + a[0] + ":" + a[13];
        }
        let out = "";
        for (let i = 0; i < 60; i++) {
            out = run();
        }
        out
    "#;
    assert_all_modes(script, "14:1:19", false)
}

#[test]
fn inline_array_grows_during_spread() -> EcmaResult<()> {
    let script = r#"
        function run() {
            const a = [1, 2];
            const proto = Object.create(Array.prototype);
            proto[Symbol.iterator] = function () {
                    let i = 0;
                    const self = this;
                    return {
                        next: function () {
                            if (i === 1) {
                                for (let k = 3; k <= 12; k++) {
                                    self.push(k);
                                }
                            }
                            if (i < self.length) {
                                return { value: self[i++], done: false };
                            }
                            return { done: true };
                        }
                    };
            };
            Object.setPrototypeOf(a, proto);
            const b = [...a];
            return b.length + ":" + b[0] + ":" + b[11];
        }
        let out = "";
        for (let i = 0; i < 60; i++) {
            out = run();
        }
        out
    "#;
    assert_all_modes(script, "12:1:12", false)
}

#[test]
fn inline_array_grows_in_callback_with_minor_gc() -> EcmaResult<()> {
    let script = r#"
        function churn() {
            let last = null;
            for (let i = 0; i < 250; i++) {
                last = { v: i, p: [i, i + 1] };
            }
            return last.v;
        }
        function run() {
            const a = [{ k: 0 }, { k: 1 }];
            a.forEach(function (item, idx) {
                if (idx === 0) {
                    churn();
                    for (let j = 2; j < 12; j++) {
                        a.push({ k: j });
                    }
                    churn();
                }
                a[idx] = { k: item.k + 100 };
            });
            churn();
            return a.length + ":" + a[0].k + ":" + a[1].k + ":" + a[11].k;
        }
        run()
    "#;
    assert_all_modes(script, "12:100:101:11", true)
}

#[test]
fn old_inline_array_write_barrier_minor_gc() -> EcmaResult<()> {
    let script = r#"
        const holders = [];
        for (let i = 0; i < 200; i++) {
            holders.push([0, i]);
        }
        function makeChurn() {
            let sink = 0;
            for (let i = 0; i < 500; i++) {
                const tmp = [i, i * 2];
                sink += tmp[0] + tmp[1];
            }
            return sink;
        }
        makeChurn();
        for (let i = 0; i < holders.length; i++) {
            const h = holders[i];
            h[0] = { id: i + 1000, tag: "young" };
        }
        makeChurn();
        let sum = 0;
        for (let i = 0; i < holders.length; i++) {
            sum += holders[i][0].id + holders[i][1];
        }
        sum
    "#;
    assert_all_modes(script, "239800", true)
}
