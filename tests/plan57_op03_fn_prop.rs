//! Plan 57 Part C (`03.js`): hoisting `GetGlobal` and own `GetPropPoly` on
//! function property bags across unrelated `SetGlobal` writes, while preserving
//! exact deopt/error semantics for mutations, accessors, and skipped branches.

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

const SCRIPT: &str = r#"
var out = [];

// 1. Plain function own properties read inside a loop writing an unrelated global.
(function () {
  globalThis.sink = 0;
  globalThis.Foo = function Foo() {};
  Foo.a = 1;
  Foo.b = 2;
  var run = function (k) {
    for (var i = 0; i < k; i++) {
      sink += Foo.a + Foo.b;
    }
  };
  run(200);
  out.push("plain:" + sink);
  // Zero-iteration call must be a no-op.
  run(0);
  out.push("plain0:" + sink);
})();

// 2. Foo replaced mid-loop.
(function () {
  globalThis.sink = 0;
  globalThis.Foo = function Foo() {};
  Foo.a = 1;
  Foo.b = 2;
  globalThis.Other = function Other() {};
  Other.a = 10;
  Other.b = 20;
  var run = function (k) {
    for (var i = 0; i < k; i++) {
      if (i === 50) Foo = Other;
      sink += Foo.a + Foo.b;
    }
  };
  run(120);
  out.push("replace:" + sink);
})();

// 3. Foo.a mutated mid-loop.
(function () {
  globalThis.sink = 0;
  globalThis.Foo = function Foo() {};
  Foo.a = 1;
  Foo.b = 2;
  var run = function (k) {
    for (var i = 0; i < k; i++) {
      if (i === 50) Foo.a = 99;
      sink += Foo.a + Foo.b;
    }
  };
  run(120);
  out.push("mutate:" + sink);
})();

// 4. Getter installed on Foo.a after warmup.
(function () {
  globalThis.sink = 0;
  globalThis.Foo = function Foo() {};
  Foo.a = 1;
  Foo.b = 2;
  var run = function (k) {
    for (var i = 0; i < k; i++) {
      sink += Foo.a + Foo.b;
    }
  };
  // Warm up with plain data properties.
  run(120);
  var before = sink;
  var calls = 0;
  Object.defineProperty(Foo, "a", {
    get: function () {
      calls++;
      return 5;
    },
    configurable: true,
  });
  run(10);
  out.push("getter:" + before + ":" + sink + ":" + calls);
})();

// 5. Setter installed on globalThis.sink that mutates Foo.a after warmup.
(function () {
  globalThis.sink = 0;
  globalThis.Foo = function Foo() {};
  Foo.a = 1;
  Foo.b = 2;
  var run = function (k) {
    for (var i = 0; i < k; i++) {
      sink += Foo.a + Foo.b;
    }
  };
  // Warm up with plain data global.
  run(120);
  var acc = 0;
  Object.defineProperty(globalThis, "sink", {
    get: function () {
      return acc;
    },
    set: function (v) {
      acc = v;
      if (Foo.a !== 10) {
        Foo.a = 10;
      }
    },
    configurable: true,
  });
  run(10);
  delete globalThis.sink;
  globalThis.sink = 0;
  out.push("setter:" + acc + ":" + Foo.a);
})();

// 6. Conditional branch skipping Foo.a when Foo is null or undeclared.
(function () {
  globalThis.sink = 0;
  globalThis.Foo = function Foo() {};
  Foo.a = 3;
  Foo.b = 4;
  var run = function (k, flag) {
    for (var i = 0; i < k; i++) {
      if (flag) {
        sink += Foo.a + Foo.b;
      }
    }
  };
  // Warm up with valid Foo.
  run(120, true);
  var afterWarmup = sink;

  // Null Foo with skipped branch must not throw TypeError.
  Foo = null;
  var nullErr = "ok";
  try {
    run(20, false);
  } catch (e) {
    nullErr = e.name;
  }
  out.push("null_skip:" + afterWarmup + ":" + sink + ":" + nullErr);

  // Undeclared Foo with skipped branch must not throw ReferenceError.
  delete globalThis.Foo;
  var undefErr = "ok";
  try {
    run(20, false);
  } catch (e) {
    undefErr = e.name;
  }
  out.push("undef_skip:" + sink + ":" + undefErr);
})();

// 7. Zero-iteration loop referencing an undeclared global must not throw.
(function () {
  var run = function (k) {
    for (var i = 0; i < k; i++) {
      sink += NeverDeclaredFoo.a + NeverDeclaredFoo.b;
    }
  };
  var err = "ok";
  try {
    for (var t = 0; t < 100; t++) {
      run(0);
    }
  } catch (e) {
    err = e.name;
  }
  out.push("zero_iter_undef:" + err);
})();

console.log(out.join("\n"));
"#;

fn run_script(config: VmConfig, disable_jit: bool) -> Vec<String> {
    let mut realm = Realm::with_config(config).expect("failed to create realm");
    if disable_jit {
        realm.set_jit_enabled(false);
    }
    realm.eval(SCRIPT).expect("eval failed");
    realm
        .console_output()
        .iter()
        .flat_map(|entry| entry.message.lines().map(str::to_owned))
        .collect()
}

#[cfg(feature = "jit")]
fn check_mode(label: &str, config: VmConfig) {
    let expected = run_script(VmConfig::default(), true);
    let actual = run_script(config, false);
    assert_eq!(actual, expected, "mismatch in {label}");
}

#[test]
fn op03_fn_prop_interpreter() {
    let lines = run_script(VmConfig::default(), true);
    assert_eq!(lines[0], "plain:600");
    assert_eq!(lines[1], "plain0:600");
    assert_eq!(lines[2], "replace:2250");
    assert_eq!(lines[3], "mutate:7220");
    assert_eq!(lines[4], "getter:360:430:10");
    assert_eq!(lines[5], "setter:111:10");
    assert_eq!(lines[6], "null_skip:840:840:ok");
    assert_eq!(lines[7], "undef_skip:840:ok");
    assert_eq!(lines[8], "zero_iter_undef:ok");
}

#[cfg(feature = "jit")]
#[test]
fn op03_fn_prop_default_jit() {
    check_mode("default_jit", VmConfig::default());
}

#[cfg(feature = "jit")]
#[test]
fn op03_fn_prop_hot8_sync() {
    check_mode(
        "HOT=8 SYNC=1",
        VmConfig {
            hot_threshold: 8,
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..VmConfig::default()
        },
    );
}

#[cfg(feature = "jit")]
#[test]
fn op03_fn_prop_nobase_hot50_sync() {
    check_mode(
        "NOBASE=1 HOT=50 SYNC=1",
        VmConfig {
            baseline_threshold: 0,
            hot_threshold: 50,
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..VmConfig::default()
        },
    );
}
