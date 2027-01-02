//! Plan 57 Part C: `WeakMap.prototype.get` inline flat table probe correctness.

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

const SCRIPT: &str = r#"
function assertEq(a, b, msg) {
  if (a !== b) throw new Error(msg + ": expected " + b + ", got " + a);
}

// 1. Hot loop hits, misses, and stored `undefined` vs missing key.
(function () {
  var m = new WeakMap();
  var objs = [];
  for (var i = 0; i < 64; i++) {
    var o = { id: i };
    objs.push(o);
    if (i % 4 === 0) {
      m.set(o, undefined);
    } else if (i % 2 === 0) {
      m.set(o, i * 2);
    }
  }
  var sum = 0;
  var undefCount = 0;
  for (var i = 0; i < 5000; i++) {
    var v = m.get(objs[i & 63]);
    if (v === undefined) {
      undefCount++;
    } else {
      sum += v;
    }
  }
  var expectedSum = 0;
  var expectedUndef = 0;
  for (var i = 0; i < 5000; i++) {
    var idx = i & 63;
    if (idx % 4 === 0 || idx % 2 !== 0) {
      expectedUndef++;
    } else {
      expectedSum += idx * 2;
    }
  }
  assertEq(sum, expectedSum, "hot loop hit sum");
  assertEq(undefCount, expectedUndef, "hot loop undef count");
  assertEq(m.has(objs[0]), true, "stored undefined still present");
  assertEq(m.has(objs[1]), false, "missing key absent");
})();

// 2. Non-object keys must return undefined.
(function () {
  var m = new WeakMap();
  var k = {};
  m.set(k, 42);
  var keys = [null, undefined, 0, 42, 3.14, true, false, "str", Symbol("s"), 10n];
  for (var i = 0; i < 2000; i++) {
    var key = i % 11 === 10 ? k : keys[i % keys.length];
    var got = m.get(key);
    assertEq(got, i % 11 === 10 ? 42 : undefined, "non-object key " + i);
  }
})();

// 3. Growth/rehash (64 -> 500), delete, and re-insert mid-loop.
(function () {
  var m = new WeakMap();
  var objs = [];
  for (var i = 0; i < 500; i++) {
    var o = { i: i };
    objs.push(o);
    if (i < 64) m.set(o, i + 1);
  }
  var total = 0;
  for (var i = 0; i < 2000; i++) {
    var idx = i % 500;
    if (i === 500) {
      for (var j = 64; j < 500; j++) m.set(objs[j], j + 1);
    }
    if (i === 1000) {
      for (var j = 0; j < 500; j += 2) m.delete(objs[j]);
    }
    if (i === 1500) {
      for (var j = 0; j < 500; j += 4) m.set(objs[j], (j + 1) * 10);
    }
    var v = m.get(objs[idx]);
    if (v !== undefined) total += v;
  }
  var expected = 0;
  for (var i = 0; i < 2000; i++) {
    var idx = i % 500;
    if (i < 500) {
      if (idx < 64) expected += idx + 1;
    } else if (i < 1000) {
      expected += idx + 1;
    } else if (i < 1500) {
      if (idx % 2 === 1) expected += idx + 1;
    } else {
      if (idx % 2 === 1) expected += idx + 1;
      else if (idx % 4 === 0) expected += (idx + 1) * 10;
    }
  }
  assertEq(total, expected, "rehash/delete/reinsert total");
})();

// 4. Replacing WeakMap.prototype.get mid-loop.
(function () {
  var origGet = WeakMap.prototype.get;
  try {
    var m = new WeakMap();
    var objs = [{ a: 1 }, { a: 2 }];
    m.set(objs[0], 10);
    m.set(objs[1], 20);
    var sum = 0;
    for (var i = 0; i < 2000; i++) {
      if (i === 1000) {
        WeakMap.prototype.get = function () {
          return 999;
        };
      }
      sum += m.get(objs[i & 1]);
    }
    assertEq(sum, 500 * 30 + 1000 * 999, "patched WeakMap.prototype.get");
  } finally {
    WeakMap.prototype.get = origGet;
  }
})();

// 5. Own m.get shadowing WeakMap.prototype.get.
(function () {
  var m = new WeakMap();
  var o = {};
  m.set(o, 1);
  var sum = 0;
  for (var i = 0; i < 2000; i++) {
    if (i === 1000) {
      m.get = function () {
        return 777;
      };
    }
    sum += m.get(o);
  }
  assertEq(sum, 1000 * 1 + 1000 * 777, "own m.get shadow");
})();

// 6. Replacing receiver with a non-WeakMap mid-loop.
(function () {
  var m = new WeakMap();
  var fake = { get: function () { return 555; } };
  var o = {};
  m.set(o, 2);
  var recv = m;
  var sum = 0;
  for (var i = 0; i < 2000; i++) {
    if (i === 1000) recv = fake;
    sum += recv.get(o);
  }
  assertEq(sum, 1000 * 2 + 1000 * 555, "replaced non-WeakMap receiver");
})();

// 7. Ephemeron sweep keeps live keys readable while dead keys are dropped.
(function () {
  var m = new WeakMap();
  var live = [];
  for (var i = 0; i < 32; i++) {
    var o = { live: i };
    live.push(o);
    m.set(o, i + 100);
  }
  for (var j = 0; j < 2000; j++) {
    var tmp = { garbage: j };
    m.set(tmp, j);
  }
  var sum = 0;
  for (var i = 0; i < 2000; i++) {
    sum += m.get(live[i & 31]);
  }
  var expected = 0;
  for (var i = 0; i < 2000; i++) {
    expected += (i & 31) + 100;
  }
  assertEq(sum, expected, "live keys after pressure/sweep");
})();
"#;

fn run(config: VmConfig, disable_jit: bool) {
    let mut realm = Realm::with_config(config).expect("failed to create realm");
    if disable_jit {
        realm.set_jit_enabled(false);
    }
    realm.eval(SCRIPT).expect("eval failed");
}

#[test]
fn plan57_op35_weakmap_interpreter() {
    run(VmConfig::default(), true);
}

#[cfg(feature = "jit")]
#[test]
fn plan57_op35_weakmap_default_jit() {
    run(VmConfig::default(), false);
}

#[cfg(feature = "jit")]
#[test]
fn plan57_op35_weakmap_hot8_sync() {
    run(
        VmConfig {
            hot_threshold: 8,
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..VmConfig::default()
        },
        false,
    );
}

#[cfg(feature = "jit")]
#[test]
fn plan57_op35_weakmap_nobase_hot50_sync() {
    run(
        VmConfig {
            baseline_threshold: 0,
            hot_threshold: 50,
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..VmConfig::default()
        },
        false,
    );
}
