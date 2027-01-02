//! Plan 57 Part C: `Proxy` `get` trap inline compiled fast path and §10.5.8 invariant checks.

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

const SCRIPT: &str = r#"
function assertEq(a, b, msg) {
  if (a !== b) throw new Error(msg + ": expected " + b + ", got " + a);
}

function assertThrowsTypeError(fn, msg) {
  var threw = false;
  try {
    fn();
  } catch (e) {
    if (e instanceof TypeError) {
      threw = true;
    } else {
      throw new Error(msg + ": expected TypeError, got " + e);
    }
  }
  if (!threw) throw new Error(msg + ": expected TypeError to be thrown");
}

// 1. Normal Proxy get trap (t, q) => t[q].
(function () {
  var target = { a: 1 };
  var p = new Proxy(target, { get: function (t, q) { return t[q]; } });
  var sink = 0;
  for (var i = 0; i < 5000; i++) {
    sink += p.a;
  }
  assertEq(sink, 5000, "normal proxy get sum");
})();

// 2. Removed trap mid-loop (delete handler.get) falls back to target.a.
(function () {
  var target = { a: 7 };
  var handler = { get: function (t, q) { return t[q] + 10; } };
  var p = new Proxy(target, handler);
  var sum = 0;
  for (var i = 0; i < 2000; i++) {
    if (i === 1000) delete handler.get;
    sum += p.a;
  }
  assertEq(sum, 1000 * 17 + 1000 * 7, "deleted trap mid-loop");
})();

// 3. Replaced trap mid-loop (handler.get = () => 99).
(function () {
  var target = { a: 1 };
  var handler = { get: function (t, q) { return t[q]; } };
  var p = new Proxy(target, handler);
  var sum = 0;
  for (var i = 0; i < 2000; i++) {
    if (i === 1000) handler.get = function () { return 99; };
    sum += p.a;
  }
  assertEq(sum, 1000 * 1 + 1000 * 99, "replaced trap mid-loop");
})();

// 4. handler.get set to undefined / null mid-loop falls back to target.a.
(function () {
  var target = { a: 5 };
  var handler = { get: function () { return 42; } };
  var p = new Proxy(target, handler);
  var sum = 0;
  for (var i = 0; i < 3000; i++) {
    if (i === 1000) handler.get = undefined;
    if (i === 2000) handler.get = null;
    sum += p.a;
  }
  assertEq(sum, 1000 * 42 + 2000 * 5, "undefined/null trap mid-loop");
})();

// 5. handler.get changed to non-callable value throws TypeError.
(function () {
  var target = { a: 1 };
  var handler = { get: function (t, q) { return t[q]; } };
  var p = new Proxy(target, handler);
  var sum = 0;
  for (var i = 0; i < 1000; i++) sum += p.a;
  assertEq(sum, 1000, "warmup before non-callable trap");
  handler.get = 123;
  assertThrowsTypeError(function () { return p.a; }, "non-callable trap");
})();

// 6. Revoked Proxy throws TypeError mid-loop.
(function () {
  var rev = Proxy.revocable({ a: 3 }, { get: function (t, q) { return t[q]; } });
  var p = rev.proxy;
  var sum = 0;
  var caught = false;
  for (var i = 0; i < 2000; i++) {
    if (i === 1000) rev.revoke();
    try {
      sum += p.a;
    } catch (e) {
      if (!(e instanceof TypeError)) throw e;
      caught = true;
      break;
    }
  }
  assertEq(sum, 3000, "sum before revoke");
  assertEq(caught, true, "revoke threw TypeError");
})();

// 7. ES262 §10.5.8 invariant violation: non-configurable, non-writable data property.
(function () {
  var target = {};
  Object.defineProperty(target, "a", { value: 1, writable: false, configurable: false });
  var p = new Proxy(target, { get: function () { return 2; } });
  assertThrowsTypeError(function () {
    var x = 0;
    for (var i = 0; i < 1000; i++) x += p.a;
    return x;
  }, "non-configurable non-writable data invariant");
})();

// 8. ES262 §10.5.8 invariant violation: non-configurable accessor with get: undefined.
(function () {
  var target = {};
  Object.defineProperty(target, "a", { get: undefined, configurable: false });
  var p = new Proxy(target, { get: function () { return 1; } });
  assertThrowsTypeError(function () {
    var x = 0;
    for (var i = 0; i < 1000; i++) x += p.a;
    return x;
  }, "non-configurable getter-less accessor invariant");
})();

// 9. Target frozen mid-loop while trap returns wrong value must throw TypeError.
(function () {
  var target = { a: 1 };
  var p = new Proxy(target, { get: function () { return 2; } });
  var sum = 0;
  var caught = false;
  for (var i = 0; i < 2000; i++) {
    if (i === 1000) Object.freeze(target);
    try {
      sum += p.a;
    } catch (e) {
      if (!(e instanceof TypeError)) throw e;
      caught = true;
      break;
    }
  }
  assertEq(sum, 2000, "sum before freeze");
  assertEq(caught, true, "freeze invariant violation threw TypeError");
})();

// 10. Getter installed on handler.get must run the getter.
(function () {
  var target = { a: 1 };
  var getterCalls = 0;
  var handler = { get: function (t, q) { return t[q]; } };
  var p = new Proxy(target, handler);
  var sum = 0;
  for (var i = 0; i < 2000; i++) {
    if (i === 1000) {
      Object.defineProperty(handler, "get", {
        get: function () {
          getterCalls++;
          return function () { return 10; };
        },
        configurable: true,
      });
    }
    sum += p.a;
  }
  assertEq(getterCalls, 1000, "handler.get getter call count");
  assertEq(sum, 1000 * 1 + 1000 * 10, "handler.get getter result sum");
})();

// 11. Trap throwing an exception mid-loop propagates the exact exception.
(function () {
  var target = { a: 1 };
  var sentinel = new RangeError("boom");
  var count = 0;
  var p = new Proxy(target, {
    get: function (t, q) {
      if (++count === 1001) throw sentinel;
      return t[q];
    },
  });
  var sum = 0;
  var caught = null;
  for (var i = 0; i < 2000; i++) {
    try {
      sum += p.a;
    } catch (e) {
      caught = e;
      break;
    }
  }
  assertEq(sum, 1000, "sum before trap throw");
  assertEq(caught, sentinel, "exact exception propagated");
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
fn plan57_op33_proxy_get_interpreter() {
    run(VmConfig::default(), true);
}

#[cfg(feature = "jit")]
#[test]
fn plan57_op33_proxy_get_default_jit() {
    run(VmConfig::default(), false);
}

#[cfg(feature = "jit")]
#[test]
fn plan57_op33_proxy_get_hot8_sync() {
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
fn plan57_op33_proxy_get_nobase_hot50_sync() {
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
