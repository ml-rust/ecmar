//! Plan 57 Part C: `globalThis.x = v` loop-carried promotion correctness.

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

const SCRIPT: &str = r#"
function assertEq(a, b, msg) {
  if (a !== b) throw new Error(msg + ": expected " + b + ", got " + a);
}

// 1. Normal globalThis.zz = i in a hot loop (verifies both globalThis.zz and zz).
var zz = -1;
(function () {
  for (var i = 0; i < 2000; i++) {
    globalThis.zz = i;
  }
})();
assertEq(globalThis.zz, 1999, "normal globalThis.zz");
assertEq(zz, 1999, "normal zz");

// 2. Lexical `let lx = 10` must NOT be overwritten by `globalThis.lx = i`.
let lx = 10;
globalThis.lx = -1;
(function () {
  for (var i = 0; i < 2000; i++) {
    globalThis.lx = i;
  }
})();
assertEq(lx, 10, "lexical lx stays 10");
assertEq(globalThis.lx, 1999, "globalThis.lx updated");

// 3. Accessor setter on globalThis must run on every iteration.
var accLog = 0;
var accLast = -1;
Object.defineProperty(globalThis, "acc", {
  configurable: true,
  set: function (v) {
    accLog++;
    accLast = v;
  }
});
(function () {
  for (var i = 0; i < 500; i++) {
    globalThis.acc = i;
  }
})();
assertEq(accLog, 500, "accessor setter count");
assertEq(accLast, 499, "accessor setter last value");

// 4. Non-writable property on globalThis: sloppy ignores write, strict throws TypeError.
Object.defineProperty(globalThis, "ro", {
  value: 42,
  writable: false,
  configurable: true
});
(function () {
  for (var i = 0; i < 500; i++) {
    globalThis.ro = i;
  }
})();
assertEq(globalThis.ro, 42, "sloppy non-writable unchanged");

var strictThrew = false;
(function () {
  "use strict";
  try {
    for (var i = 0; i < 500; i++) {
      globalThis.ro = i;
    }
  } catch (e) {
    strictThrew = e instanceof TypeError;
  }
})();
assertEq(strictThrew, true, "strict non-writable threw TypeError");
assertEq(globalThis.ro, 42, "strict non-writable still 42");

// 5. Shadowed `var globalThis = {};` writes to local object, not real globalThis.
var realGlobal = Function("return this")();
realGlobal.shadowed = 777;
(function () {
  var globalThis = { shadowed: 0 };
  for (var i = 0; i < 1000; i++) {
    globalThis.shadowed = i;
  }
  assertEq(globalThis.shadowed, 999, "shadowed local updated");
})();
assertEq(realGlobal.shadowed, 777, "real globalThis untouched");

// 6. Zero-iteration loop must NOT overwrite globalThis.zz.
function writeLoop(k) {
  for (var i = 0; i < k; i++) {
    globalThis.zz = i;
  }
}
for (var w = 0; w < 20; w++) writeLoop(200);
globalThis.zz = 12345;
writeLoop(0);
assertEq(globalThis.zz, 12345, "0-iter loop leaves globalThis.zz untouched");
assertEq(zz, 12345, "0-iter loop leaves zz untouched");

// 7. Early break flushes the exact last written value.
function breakLoop(k, stop) {
  for (var i = 0; i < k; i++) {
    globalThis.zz = i;
    if (i === stop) break;
  }
}
for (var w2 = 0; w2 < 20; w2++) breakLoop(200, 150);
globalThis.zz = -99;
breakLoop(200, 7);
assertEq(globalThis.zz, 7, "early break flushes last written value");
assertEq(zz, 7, "early break zz synced");

// 8. Mid-loop throw flushes the exact last written value.
function throwLoop(k, boom) {
  for (var i = 0; i < k; i++) {
    globalThis.zz = i;
    if (i === boom) throw new Error("boom");
  }
}
for (var w3 = 0; w3 < 20; w3++) {
  try {
    throwLoop(200, 50);
  } catch (e) {}
}
globalThis.zz = -77;
var threw = false;
try {
  throwLoop(200, 13);
} catch (e) {
  threw = true;
}
assertEq(threw, true, "throwLoop threw");
assertEq(globalThis.zz, 13, "mid-loop throw flushes last written value");
assertEq(zz, 13, "mid-loop throw zz synced");
"#;

fn run(config: VmConfig, disable_jit: bool) {
    let mut realm = Realm::with_config(config).expect("failed to create realm");
    if disable_jit {
        realm.set_jit_enabled(false);
    }
    realm.eval(SCRIPT).expect("eval failed");
}

#[test]
fn plan57_op13_global_this_interpreter() {
    run(VmConfig::default(), true);
}

#[cfg(feature = "jit")]
#[test]
fn plan57_op13_global_this_default_jit() {
    run(VmConfig::default(), false);
}

#[cfg(feature = "jit")]
#[test]
fn plan57_op13_global_this_hot8_sync() {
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
fn plan57_op13_global_this_nobase_hot50_sync() {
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
