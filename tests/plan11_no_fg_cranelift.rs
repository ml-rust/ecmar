//! Integration tests for Plan 11 Item E (no foreground Cranelift compiles outside `sync_jit`,
//! baseline support for `PushTry`/`EndFinally` used by `for..of`, and 100k-prototype validity
//! cell leak check).

#![cfg(feature = "jit")]

use ecmar::{EcmaResult, Realm, VmConfig};

#[test]
fn no_fg_cranelift_with_zero_budget() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        sync_jit: false,
        sync_tier2_budget_ns_per_sec: 0,
        hot_threshold: 32,
        baseline_threshold: 4,
        ..Default::default()
    })?;
    let src = r#"
        function small(x) {
            return x + 1;
        }
        function osrLoop(n) {
            let s = 0;
            for (let i = 0; i < n; i++) s += i;
            return s;
        }
        function tryCatchFn(n) {
            let s = 0;
            for (let i = 0; i < n; i++) {
                try {
                    if ((i & 31) === 0) throw 1;
                    s += 2;
                } catch (e) {
                    s += e;
                }
            }
            return s;
        }
        function forOfFn() {
            const s = new Set([1, 2, 3, 4, 5]);
            let t = 0;
            for (let r = 0; r < 200; r++) {
                for (const v of s) t += v;
            }
            return t;
        }
        function mapFn() {
            const m = new Map();
            for (let i = 0; i < 100; i++) m.set(i, i * 2);
            let t = 0;
            for (let i = 0; i < 100; i++) t += m.get(i);
            return t;
        }
        class Point {
            constructor(x, y) {
                this.x = x;
                this.y = y;
            }
            sum() {
                return this.x + this.y;
            }
        }
        let smallSum = 0;
        for (let i = 0; i < 1000; i++) smallSum += small(i % 10);
        let psum = 0;
        for (let i = 0; i < 200; i++) {
            const p = new Point(i, 1);
            psum += p.sum();
        }
        smallSum + osrLoop(1000) + tryCatchFn(1024) + forOfFn() + mapFn() + psum;
    "#;
    let val = realm.eval(src)?;
    assert_eq!(realm.format_value(val), "540016");
    let stats = realm.stats();
    assert_eq!(
        stats.jit_fg_cranelift_compiles, 0,
        "expected 0 foreground Cranelift compiles with sync_jit=false and budget=0, got {stats:?}"
    );
    Ok(())
}

#[test]
fn b26_and_b50_zero_fg_cranelift_and_baseline() -> EcmaResult<()> {
    let b26 = r#"
function run() {
  var m = new Map();
  var s = new Set();
  var sum = 0;
  for (var i = 0; i < 1000; i++) {
    m.set(i, i * 3 + 1);
    m.set("k" + (i & 127), i);
    if (m.has(i)) sum = (sum + m.get(i)) | 0;
    if (m.has("k" + (i & 127))) sum = (sum + m.get("k" + (i & 127))) | 0;
    if ((i & 3) === 0) m.delete(i - 1);
  }
  m.forEach(function(v) {
    sum = (sum + (v | 0)) | 0;
  });
  for (var j = 0; j < 1500; j++) {
    var val = j & 511;
    s.add(val);
    if (s.has(val)) sum = (sum + 1) | 0;
    if ((j & 3) === 0) s.delete((j - 2) & 511);
  }
  for (const v of s) {
    sum = (sum + v) | 0;
  }
  return (sum + m.size * 7 + s.size * 13) | 0;
}
run();
"#;
    let mut interp = Realm::with_config(VmConfig {
        sync_jit: false,
        hot_threshold: u32::MAX,
        baseline_threshold: u32::MAX,
        sync_tier2_budget_ns_per_sec: 0,
        ..Default::default()
    })?;
    let expected_b26_val = interp.eval(b26)?;
    let expected_b26 = interp.format_value(expected_b26_val);

    let mut realm26 = Realm::with_config(VmConfig {
        sync_jit: false,
        sync_tier2_budget_ns_per_sec: 0,
        hot_threshold: 64,
        baseline_threshold: 8,
        ..Default::default()
    })?;
    let got_b26_val = realm26.eval(b26)?;
    let got_b26 = realm26.format_value(got_b26_val);
    assert_eq!(got_b26, expected_b26);
    let stats26 = realm26.stats();
    assert_eq!(
        stats26.jit_fg_cranelift_compiles, 0,
        "B26 must have 0 foreground Cranelift compiles with budget=0, got {stats26:?}"
    );
    #[cfg(target_arch = "x86_64")]
    assert!(
        stats26.jit_baseline_compiles > 0,
        "B26 should compile with baseline on x86_64, got {stats26:?}"
    );

    let b50 = r#"
class LruCache {
  constructor(limit) {
    this.limit = limit;
    this.map = new Map();
  }
  get(key) {
    var v = this.map.get(key);
    if (v !== undefined) {
      this.map.delete(key);
      this.map.set(key, v);
    }
    return v;
  }
  set(key, value) {
    this.map.set(key, value);
    if (this.map.size > this.limit) {
      this.map.delete(this.map.keys().next().value);
    }
  }
}
function run() {
  var cache = new LruCache(256);
  var meta = new WeakMap();
  var nodes = [];
  for (var n = 0; n < 200; n++) {
    nodes.push({ id: n });
  }
  var sum = 0;
  var hits = 0;
  for (var i = 0; i < 30000; i++) {
    var key = "item:" + ((i * i + 3 * i) % 701);
    var v = cache.get(key);
    if (v === undefined) {
      cache.set(key, { key, len: key.length, at: i });
    } else {
      hits++;
      sum = (sum + v.at + v.len) | 0;
    }
    var node = nodes[(i * 7) % nodes.length];
    var info = meta.get(node);
    if (!info) meta.set(node, info = { seen: 0 });
    info.seen++;
    sum = (sum + info.seen) | 0;
  }
  var live = new Set(nodes);
  for (const node of live) {
    if (node.id % 3 === 0) live.delete(node);
    else if (node.id % 50 === 1) live.add({ id: node.id + 1000 });
  }
  for (const [k, val] of cache.map) {
    if (val.at & 1) cache.map.delete(k);
    else sum = (sum * 31 + val.at) | 0;
  }
  return (sum + hits * 3 + live.size * 5 + cache.map.size * 7) | 0;
}
run();
"#;
    let mut realm50 = Realm::with_config(VmConfig {
        sync_jit: false,
        sync_tier2_budget_ns_per_sec: 0,
        hot_threshold: 64,
        baseline_threshold: 8,
        ..Default::default()
    })?;
    let got_b50_val = realm50.eval(b50)?;
    let got_b50 = realm50.format_value(got_b50_val);
    assert_eq!(got_b50, "1924372361");
    let stats50 = realm50.stats();
    assert_eq!(
        stats50.jit_fg_cranelift_compiles, 0,
        "B50 must have 0 foreground Cranelift compiles with budget=0, got {stats50:?}"
    );
    #[cfg(target_arch = "x86_64")]
    assert!(
        stats50.jit_baseline_compiles > 0,
        "B50 should compile with baseline on x86_64, got {stats50:?}"
    );
    Ok(())
}

#[test]
fn proto_validity_cells_no_leak_100k() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        sync_jit: false,
        sync_tier2_budget_ns_per_sec: 0,
        hot_threshold: 32,
        baseline_threshold: 8,
        ..Default::default()
    })?;
    realm.eval(
        r#"
        function readHot(o) {
            let s = 0;
            for (let i = 0; i < 64; i++) s = (s + o.x) | 0;
            return s;
        }
        function churn(count) {
            let acc = 0;
            for (let i = 0; i < count; i++) {
                const proto = { x: i & 15 };
                const obj = Object.create(proto);
                acc = (acc + readHot(obj)) | 0;
            }
            return acc;
        }
        churn(100);
        "#,
    )?;
    realm.collect_garbage();
    let before = realm.validity_cell_bytes();
    for _ in 0..100 {
        realm.eval("churn(1000);")?;
        realm.collect_garbage();
    }
    realm.collect_garbage();
    let after = realm.validity_cell_bytes();
    assert!(
        after <= before + 4096,
        "validity cell memory leaked across 100k prototypes: before={before}, after={after}"
    );
    Ok(())
}
