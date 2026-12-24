//! Integration tests for Plan 10 item D (Array, Map, and Set iteration fast paths).

use ecmar::{EcmaError, EcmaResult, Realm, VmConfig};

fn run_with_config(source: &str, config: VmConfig) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    let value = realm.eval(source)?;
    Ok(realm.format_value(value))
}

fn modes() -> [(&'static str, VmConfig); 4] {
    [
        (
            "hot_50",
            VmConfig {
                hot_threshold: 50,
                ..VmConfig::default()
            },
        ),
        (
            "hot_50_sync",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "nojit",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
        ),
        (
            "nobase_sync_hot_50",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                baseline_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
    ]
}

fn assert_all_modes(source: &str, expected: &str) -> EcmaResult<()> {
    for (name, config) in modes() {
        let actual = run_with_config(source, config)?;
        if actual != expected {
            return Err(EcmaError::TypeError(format!(
                "mode {name}: expected {expected:?}, got {actual:?}"
            )));
        }
    }
    Ok(())
}

#[test]
fn for_of_inline_and_vec_arrays() -> EcmaResult<()> {
    let src = r#"
        function sumArr(a) {
            var s = 0;
            for (var x of a) s += x;
            return s;
        }
        var inline4 = [1, 2, 3, 4];
        var inline8 = [1, 2, 3, 4, 5, 6, 7, 8];
        var vec12 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        var total = 0;
        for (var i = 0; i < 120; i++) {
            total += sumArr(inline4) + sumArr(inline8) + sumArr(vec12);
        }
        total;
    "#;
    // (10 + 36 + 78) * 120 = 124 * 120 = 14880
    assert_all_modes(src, "14880")
}

#[test]
fn array_destructuring_inline_vec_rest_defaults_and_iterables() -> EcmaResult<()> {
    let src = r#"
        function pairSum(p) {
            var [c, d] = p;
            return c + d;
        }
        function withRest(a) {
            var [head, second = 10, ...rest] = a;
            var s = head + second;
            for (var x of rest) s += x;
            return s;
        }
        function fromGen() {
            var [a, b, c = 30] = new Set([5, 15]);
            return a + b + c;
        }
        var s = 0;
        var pair = [3, 7];
        var big = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        for (var i = 0; i < 120; i++) {
            s += pairSum(pair);
            s += pairSum(big);
            s += withRest(big);
            s += withRest([4]);
            s += fromGen();
        }
        // (10 + 3 + 55 + 14 + 50) * 120 = 132 * 120 = 15840
        s;
    "#;
    assert_all_modes(src, "15840")
}

#[test]
fn map_and_set_for_of_and_mutations() -> EcmaResult<()> {
    let src = r#"
        function runMap() {
            var m = new Map([[1, 10], [2, 20], [3, 30]]);
            var sum = 0;
            for (var [k, v] of m) {
                sum += k * 100 + v;
                if (k === 1) {
                    m.delete(2);
                    m.set(4, 40);
                }
            }
            var ks = 0;
            for (var k of m.keys()) ks += k;
            var vs = 0;
            for (var v of m.values()) vs += v;
            var cleared = 0;
            for (var e of m) {
                cleared += e[0];
                m.clear();
            }
            return sum + ":" + ks + ":" + vs + ":" + cleared;
        }
        function runSet() {
            var s = new Set([1, 2, 3]);
            var out = 0;
            for (var x of s) {
                out += x;
                if (x === 1) {
                    s.delete(2);
                    s.add(4);
                }
            }
            var cleared = 0;
            for (var y of s) {
                cleared += y;
                s.clear();
            }
            return out + ":" + cleared;
        }
        var last = "";
        for (var i = 0; i < 100; i++) {
            last = runMap() + "|" + runSet();
        }
        last;
    "#;
    // map visits (1,10), (3,30), (4,40) => 110 + 330 + 440 = 880; keys 1+3+4=8; vals 10+30+40=80; cleared=1
    // set visits 1, 3, 4 => 8; cleared=1
    assert_all_modes(src, "880:8:80:1|8:1")
}

#[test]
fn array_length_mutations_mid_loop() -> EcmaResult<()> {
    let src = r#"
        function runTrunc() {
            var a = [1, 2, 3, 4, 5];
            var out = [];
            for (var x of a) {
                out.push(x);
                if (x === 2) a.length = 0;
            }
            return out.join(",");
        }
        function runPushPop() {
            var a = [1, 2, 3];
            var out = [];
            var pushed = false;
            for (var x of a) {
                out.push(x);
                if (x === 1 && !pushed) {
                    pushed = true;
                    a.push(4);
                }
                if (x === 2) {
                    a.pop();
                }
            }
            return out.join(",");
        }
        var res = "";
        for (var i = 0; i < 80; i++) {
            res = runTrunc() + "|" + runPushPop();
        }
        res;
    "#;
    // runTrunc: 1,2
    // runPushPop: visits 1 (pushes 4 -> [1,2,3,4]), visits 2 (pops 4 -> [1,2,3]), visits 3 => 1,2,3
    assert_all_modes(src, "1,2|1,2,3")
}

#[test]
fn holes_read_prototype_getter() -> EcmaResult<()> {
    let src = r#"
        var hits = 0;
        Object.defineProperty(Array.prototype, 1, {
            configurable: true,
            get() {
                hits++;
                return 99;
            }
        });
        function sum(a) {
            var s = 0;
            for (var x of a) s += x;
            return s;
        }
        var arr = [1, , 3];
        var last = 0;
        for (var i = 0; i < 80; i++) {
            last = sum(arr);
        }
        delete Array.prototype[1];
        last + ":" + hits;
    "#;
    assert_all_modes(src, "103:80")
}

#[test]
fn patched_symbol_iterator_and_next_before_and_during_loop() -> EcmaResult<()> {
    let src = r#"
        var origSym = Array.prototype[Symbol.iterator];
        Array.prototype[Symbol.iterator] = function () {
            var i = 0;
            var self = this;
            return {
                next() {
                    if (i >= self.length) return { done: true, value: undefined };
                    return { done: false, value: self[i++] * 10 };
                }
            };
        };
        function sum(a) {
            var s = 0;
            for (var x of a) s += x;
            return s;
        }
        var before = 0;
        for (var i = 0; i < 80; i++) before = sum([1, 2, 3]);
        Array.prototype[Symbol.iterator] = origSym;

        var iterProto = Object.getPrototypeOf([][Symbol.iterator]());
        var origNext = iterProto.next;
        var patchedDuring = false;
        function sumPatchDuring(a) {
            var s = 0;
            for (var x of a) {
                s += x;
                if (!patchedDuring && x === 1) {
                    patchedDuring = true;
                    iterProto.next = function () {
                        return { done: true, value: undefined };
                    };
                }
            }
            return s;
        }
        // Per ES spec, next() is captured once at GetIterator, so the active loop finishes.
        var during = sumPatchDuring([1, 2, 3]);
        // Subsequent loops observe the patched %ArrayIteratorPrototype%.next.
        var after = sum([1, 2, 3]);
        iterProto.next = origNext;
        var restored = sum([1, 2, 3]);
        before + ":" + during + ":" + after + ":" + restored;
    "#;
    assert_all_modes(src, "60:6:0:6")
}

#[test]
fn custom_return_called_on_break_and_throw() -> EcmaResult<()> {
    let src = r#"
        var iterProto = Object.getPrototypeOf([][Symbol.iterator]());
        var baseProto = Object.getPrototypeOf(iterProto);
        var log = [];

        function breakLoop(a) {
            var s = 0;
            for (var x of a) {
                s += x;
                if (x === 2) break;
            }
            return s;
        }
        function throwLoop(a) {
            try {
                for (var x of a) {
                    if (x === 2) throw new Error("boom");
                }
            } catch (e) {
                return e.message;
            }
            return "ok";
        }
        var a = [1, 2, 3, 4];
        // Warm up with no custom return first.
        for (var i = 0; i < 80; i++) {
            breakLoop(a);
            throwLoop(a);
        }

        iterProto.return = function () {
            log.push("arr-ret");
            return { done: true, value: undefined };
        };
        var b1 = breakLoop(a);
        var t1 = throwLoop(a);
        delete iterProto.return;

        baseProto.return = function () {
            log.push("base-ret");
            return { done: true, value: undefined };
        };
        var b2 = breakLoop(a);
        var t2 = throwLoop(a);
        delete baseProto.return;

        b1 + ":" + t1 + ":" + b2 + ":" + t2 + ":" + log.join(",");
    "#;
    assert_all_modes(src, "3:boom:3:boom:arr-ret,arr-ret,base-ret,base-ret")
}

#[cfg(feature = "jit")]
#[test]
fn for_of_fast_path_low_slow_entries() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        hot_threshold: 50,
        sync_jit: true,
        ..VmConfig::default()
    })?;
    realm.eval(
        r#"
const arr = [1, 2, 3, 4];
function sumForOf(a) {
  let s = 0;
  for (const x of a) {
    s += x;
  }
  return s;
}
for (let w = 0; w < 1000; w++) {
  sumForOf(arr);
}
"#,
    )?;
    let before = realm.stats().jit_slow_iter_step;
    let out = realm.eval(
        r#"
let total = 0;
for (let i = 0; i < 500; i++) {
  total += sumForOf(arr);
}
total
"#,
    )?;
    let after = realm.stats().jit_slow_iter_step;
    let delta = after.saturating_sub(before);
    assert_eq!(realm.format_value(out), "5000");
    assert!(
        delta < 20,
        "expected < 20 slow iter_step entries (< 1% of 2000 steps), got {delta}"
    );
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn pair_destructure_low_slow_entries() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        hot_threshold: 50,
        sync_jit: true,
        ..VmConfig::default()
    })?;
    realm.eval(
        r#"
var p = [1, 2];
function row() {
  var s = 0;
  for (var i = 0; i < 30; i++) {
    var [c, d] = p;
    s += c + d;
  }
  return s;
}
for (var w = 0; w < 20; w++) {
  row();
}
"#,
    )?;
    let before = realm.stats().jit_slow_iter_step;
    let out = realm.eval(
        r#"
var total = 0;
for (var i = 0; i < 200; i++) {
  total += row();
}
total
"#,
    )?;
    let after = realm.stats().jit_slow_iter_step;
    let delta = after.saturating_sub(before);
    // 200 * 30 * (1 + 2) = 18000
    assert_eq!(realm.format_value(out), "18000");
    assert!(
        delta < 60,
        "expected < 60 slow iter_step entries (< 1% of 6000 destructures), got {delta}"
    );
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn osr_for_of_low_slow_entries() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        hot_threshold: 50,
        sync_jit: true,
        ..VmConfig::default()
    })?;
    let before = realm.stats().jit_slow_iter_step;
    let out = realm.eval(
        r#"
function osrSum() {
  var a = new Array(2000).fill(1);
  var s = 0;
  for (var x of a) {
    s += x;
  }
  return s;
}
osrSum()
"#,
    )?;
    let after = realm.stats().jit_slow_iter_step;
    let delta = after.saturating_sub(before);
    assert_eq!(realm.format_value(out), "2000");
    assert!(
        delta < 20,
        "expected < 20 slow iter_step entries (< 1% of 2000 steps), got {delta}"
    );
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn osr_for_of_exception_and_break_close_iterator() -> EcmaResult<()> {
    let src = r#"
        function runThrow() {
            var closed = 0;
            var it = {
                i: 0,
                [Symbol.iterator]() { return this; },
                next() {
                    if (this.i++ < 2000) return { value: this.i, done: false };
                    return { done: true };
                },
                return() {
                    closed++;
                    return { done: true };
                }
            };
            var threw = false;
            var sum = 0;
            try {
                for (var x of it) {
                    sum += x;
                    if (x === 1500) throw new Error("boom");
                }
            } catch (e) {
                threw = e.message === "boom";
            }
            return threw + ":" + closed + ":" + sum;
        }
        function runBreak() {
            var closed = 0;
            var it = {
                i: 0,
                [Symbol.iterator]() { return this; },
                next() {
                    if (this.i++ < 2000) return { value: this.i, done: false };
                    return { done: true };
                },
                return() {
                    closed++;
                    return { done: true };
                }
            };
            var sum = 0;
            for (var x of it) {
                sum += x;
                if (x === 1500) break;
            }
            return closed + ":" + sum;
        }
        runThrow() + "|" + runBreak();
    "#;
    // sum(1..=1500) = 1500 * 1501 / 2 = 1125750
    assert_all_modes(src, "true:1:1125750|1:1125750")
}
