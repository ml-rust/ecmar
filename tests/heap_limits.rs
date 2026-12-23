//! Heap-limit soundness regression tests (Plan 01).

use ecmar::{EcmaError, EcmaResult, JsValue, Realm, VmConfig};

const FLOOD_FILL_REPRO: &str = r#"
function editDistance(a, b) {
  var dp = [];
  for (var i = 0; i <= a.length; i++) dp.push([i]);
  for (var j = 1; j <= b.length; j++) dp[0][j] = j;
  for (var x = 1; x <= a.length; x++) {
    for (var y = 1; y <= b.length; y++) {
      var cost = a[x - 1] === b[y - 1] ? 0 : 1;
      dp[x][y] = Math.min(dp[x - 1][y] + 1, dp[x][y - 1] + 1, dp[x - 1][y - 1] + cost);
    }
  }
  return dp[a.length][b.length];
}
function floodFill(w, h) {
  var grid = [];
  for (var y = 0; y < h; y++) {
    var row = [];
    for (var x = 0; x < w; x++) row.push((x * 7 + y * 13) % 11 === 0 ? 1 : 0);
    grid.push(row);
  }
  var label = 2, filled = 0;
  for (var sy = 0; sy < h; sy++) {
    for (var sx = 0; sx < w; sx++) {
      if (grid[sy][sx] !== 0) continue;
      var stack = [[sx, sy]];
      grid[sy][sx] = label;
      while (stack.length) {
        var [cx, cy] = stack.pop();
        filled++;
        for (var [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          var nx = cx + dx, ny = cy + dy;
          if (nx >= 0 && ny >= 0 && nx < w && ny < h && grid[ny][nx] === 0) {
            grid[ny][nx] = label;
            stack.push([nx, ny]);
          }
        }
      }
      label++;
    }
  }
  return filled * 31 + label;
}
var wrong = 0;
for (var k = 0; k < 30; k++) {
  editDistance("the quick brown fox jumps over the lazy dog".repeat(3),
               "pack my box with five dozen liquor jugs".repeat(3));
  if (floodFill(120, 100) !== 338182) wrong++;
}
wrong;
"#;

#[test]
fn side_effects_run_once_under_heap_pressure() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        fuel: u64::MAX,
        ..VmConfig::default()
    })?;
    let val = realm.eval(FLOOD_FILL_REPRO)?;
    assert_eq!(
        val.as_number(),
        Some(0.0),
        "expected wrong == 0, got {val:?}"
    );
    Ok(())
}

#[test]
fn side_effects_run_once_under_heap_pressure_sync_jit() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        fuel: u64::MAX,
        sync_jit: true,
        ..VmConfig::default()
    })?;
    let val = realm.eval(FLOOD_FILL_REPRO)?;
    assert_eq!(
        val.as_number(),
        Some(0.0),
        "expected wrong == 0, got {val:?}"
    );
    Ok(())
}

#[test]
fn side_effects_run_once_under_heap_pressure_no_jit() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        fuel: u64::MAX,
        ..VmConfig::default()
    })?;
    realm.set_jit_enabled(false);
    let val = realm.eval(FLOOD_FILL_REPRO)?;
    assert_eq!(
        val.as_number(),
        Some(0.0),
        "expected wrong == 0, got {val:?}"
    );
    Ok(())
}

#[test]
fn garbage_buffers_never_exhaust_the_heap() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        fuel: u64::MAX,
        ..VmConfig::default()
    })?;
    let val = realm.eval(
        r#"
            var n = 0;
            for (; n < 400; n++) {
              new Uint8Array(320000);
            }
            n;
            "#,
    )?;
    assert_eq!(val.as_number(), Some(400.0), "expected 400, got {val:?}");
    Ok(())
}

#[test]
fn retained_buffers_still_throw_range_error() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        fuel: u64::MAX,
        ..VmConfig::default()
    })?;
    let val = realm.eval(
        r#"
            var keep = [];
            var caught = false;
            var count = 0;
            try {
              for (var i = 0; i < 100; i++) {
                keep.push(new Uint8Array(1000000));
                count++;
              }
            } catch (e) {
              caught = e instanceof RangeError;
            }
            caught && count < 100;
            "#,
    )?;
    assert_eq!(val, JsValue::from_bool(true));
    Ok(())
}

#[test]
fn retained_objects_still_run_out_of_memory() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        max_heap_bytes: 2 * 1024 * 1024,
        fuel: u64::MAX,
        ..VmConfig::default()
    })?;
    let res = realm.eval(
        r#"
        var keep = [];
        while (true) {
          keep.push({ a: 1, b: 2, c: 3, d: 4 });
        }
        "#,
    );
    assert!(
        matches!(res, Err(EcmaError::OutOfMemory)),
        "expected Err(OutOfMemory), got {res:?}"
    );
    Ok(())
}

fn assert_mem_repro_passes(name: &str, setup: &str, body: &str) {
    let init = Realm::with_config(VmConfig {
        max_heap_bytes: 2 * 1024 * 1024,
        fuel: u64::MAX,
        ..VmConfig::default()
    });
    assert!(init.is_ok(), "{name}: realm init failed: {:?}", init.err());
    let Ok(mut realm) = init else {
        return;
    };
    let res = realm.eval(setup);
    assert!(res.is_ok(), "{name}: setup failed: {res:?}");
    let res = realm.eval(body);
    assert!(res.is_ok(), "{name}: body failed: {res:?}");
    let res = realm.vm_mut().audit_side_bytes();
    assert!(res.is_ok(), "{name}: {res:?}");
}

#[test]
fn mem_repro_shape_objects_and_prototypes() {
    let cases = [
        (
            "new P1()",
            "function P1() { this.v = 1; }",
            "for (let i = 0; i < 350000; i++) new P1();",
        ),
        (
            "new P4()",
            "function P4() { this.a = 1; this.b = 2; this.c = 3; this.d = 4; }",
            "for (let i = 0; i < 100000; i++) new P4();",
        ),
        (
            "new A()",
            "class A { constructor() { this.x = 1; this.y = 2; } }",
            "for (let i = 0; i < 150000; i++) new A();",
        ),
        (
            "Object.create(p).v=1",
            "const p = { k: 0 };",
            "for (let i = 0; i < 350000; i++) Object.create(p).v = 1;",
        ),
        (
            "{__proto__:p,v:1}",
            "const p = { k: 0 };",
            "for (let i = 0; i < 350000; i++) { const o = { __proto__: p, v: 1 }; }",
        ),
        (
            "{...o3,d:1}",
            "const o3 = { a: 1, b: 2, c: 3 };",
            "for (let i = 0; i < 100000; i++) { const o = { ...o3, d: 1 }; }",
        ),
        (
            "{a,...r}=o3",
            "const o3 = { a: 1, b: 2, c: 3 };",
            "for (let i = 0; i < 100000; i++) { const { a, ...r } = o3; }",
        ),
        (
            "arrow fn own prop",
            "",
            "for (let i = 0; i < 350000; i++) { const f = () => 1; f.x = 1; }",
        ),
        (
            "new Error('x')",
            "",
            "for (let i = 0; i < 50000; i++) new Error('x');",
        ),
    ];
    for (name, setup, body) in cases {
        assert_mem_repro_passes(name, setup, body);
    }
}

#[test]
fn mem_repro_arrays_collections_and_dicts() {
    let cases = [
        (
            "arr push + length=0",
            "const arr = [];",
            "for (let i = 0; i < 350000; i++) { arr.push(1); if (arr.length > 100) arr.length = 0; }",
        ),
        (
            "arr push + splice",
            "const arr = [];",
            "for (let i = 0; i < 350000; i++) { arr.push(1); arr.splice(0, 1); }",
        ),
        (
            "[...g()]",
            "function* g() { yield 1; yield 2; yield 3; }",
            "for (let i = 0; i < 50000; i++) [...g()];",
        ),
        (
            "arr push + shift",
            "const arr = [];",
            "for (let i = 0; i < 350000; i++) { arr.push(1); arr.shift(); }",
        ),
        (
            "map set + delete",
            "const m = new Map();",
            "for (let i = 0; i < 200000; i++) { m.set(i, i); m.delete(i); }",
        ),
        (
            "obj add + delete",
            "const d = {};",
            "for (let i = 0; i < 350000; i++) { d.x = 1; delete d.x; }",
        ),
        (
            "weakmap ephemeral keys",
            "const w = new WeakMap();",
            "for (let i = 0; i < 150000; i++) w.set({}, i);",
        ),
        (
            "dict transition 40 keys",
            "",
            "for (let i = 0; i < 10000; i++) { const o = {}; for (let j = 0; j < 40; j++) o['k' + j] = j; }",
        ),
        (
            "dict transition 400 keys",
            "",
            "for (let i = 0; i < 1000; i++) { const o = {}; for (let j = 0; j < 400; j++) o['k' + j] = j; }",
        ),
    ];
    for (name, setup, body) in cases {
        assert_mem_repro_passes(name, setup, body);
    }
}

#[test]
fn real_leak_array_push_empty_objects_oom() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        max_heap_bytes: 2 * 1024 * 1024,
        fuel: u64::MAX,
        ..VmConfig::default()
    })?;
    let res = realm.eval("const a = []; for (;;) a.push({});");
    assert!(
        matches!(res, Err(EcmaError::OutOfMemory)),
        "expected OutOfMemory, got {res:?}"
    );
    Ok(())
}
