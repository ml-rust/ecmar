//! Plan 57 Part C: `Object.assign` shape-plan cache (`assign_plan_cache`) correctness.

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

const SCRIPT: &str = r#"
function assertEq(actual, expected, msg) {
  if (actual !== expected) {
    throw new Error(msg + ": expected " + expected + ", got " + actual);
  }
}

function assertThrowsTypeError(fn, msg) {
  var threw = false;
  try {
    fn();
  } catch (e) {
    if (e instanceof TypeError) threw = true;
    else throw new Error(msg + ": expected TypeError, got " + e);
  }
  if (!threw) throw new Error(msg + ": did not throw TypeError");
}

// 1. Disjoint keys in hot loop ({x:1,y:2} + {z:3}).
(function () {
  var a = { x: 1, y: 2 }, b = { z: 3 };
  var sumX = 0, sumY = 0, sumZ = 0;
  for (var i = 0; i < 1000; i++) {
    var o = Object.assign({}, a, b);
    sumX += o.x;
    sumY += o.y;
    sumZ += o.z;
  }
  assertEq(sumX, 1000, "disjoint x");
  assertEq(sumY, 2000, "disjoint y");
  assertEq(sumZ, 3000, "disjoint z");
})();

// 2. Overlapping keys in hot loop ({x:1,y:2} + {y:9,z:3}).
(function () {
  var a = { x: 1, y: 2 }, b = { y: 9, z: 3 };
  var sumX = 0, sumY = 0, sumZ = 0;
  for (var i = 0; i < 1000; i++) {
    var o = Object.assign({}, a, b);
    sumX += o.x;
    sumY += o.y;
    sumZ += o.z;
  }
  assertEq(sumX, 1000, "overlap x");
  assertEq(sumY, 9000, "overlap y");
  assertEq(sumZ, 3000, "overlap z");
})();

// 3. Self-assign is a no-op for plain objects.
(function () {
  var a = { x: 10, y: 20 };
  var r = Object.assign(a, a);
  assertEq(r, a, "self-assign identity");
  assertEq(r.x, 10, "self-assign x");
  assertEq(r.y, 20, "self-assign y");
})();

// 4. Non-enumerable properties on source are skipped.
(function () {
  var a = { x: 1, y: 2 };
  var b = { z: 3 };
  Object.defineProperty(b, "hidden", { value: 99, enumerable: false, writable: true, configurable: true });
  for (var i = 0; i < 200; i++) {
    var o = Object.assign({}, a, b);
    assertEq(o.x, 1, "non-enum x");
    assertEq(o.y, 2, "non-enum y");
    assertEq(o.z, 3, "non-enum z");
    assertEq(Object.prototype.hasOwnProperty.call(o, "hidden"), false, "non-enum skipped");
  }
})();

// 5. Non-writable property on destination throws TypeError.
(function () {
  var a = { x: 1 };
  var dst = {};
  Object.defineProperty(dst, "y", { value: 2, writable: false, enumerable: true, configurable: true });
  var b = { y: 99, z: 3 };
  for (var i = 0; i < 50; i++) {
    assertThrowsTypeError(function () {
      Object.assign(dst, a, b);
    }, "readonly dst");
  }
  assertEq(dst.y, 2, "readonly dst unchanged");
})();

// 6. Getter on source invoked in order and may mutate later keys.
(function () {
  for (var i = 0; i < 50; i++) {
    var log = [];
    var a = { x: 1 };
    Object.defineProperty(a, "g", {
      enumerable: true,
      configurable: true,
      get: function () { log.push("g"); b.z = 42; return 7; }
    });
    var b = { z: 3 };
    Object.defineProperty(b, "h", {
      enumerable: true,
      configurable: true,
      get: function () { log.push("h"); return 8; }
    });
    var o = Object.assign({}, a, b);
    assertEq(log.join(","), "g,h", "getter order");
    assertEq(o.x, 1, "getter x");
    assertEq(o.g, 7, "getter g");
    assertEq(o.z, 42, "getter mutated z");
    assertEq(o.h, 8, "getter h");
  }
})();

// 7. Setter on Object.prototype for key z is invoked instead of cached plan.
(function () {
  var a = { x: 1, y: 2 }, b = { z: 3 };
  // Warm up assign_plan_cache first.
  for (var i = 0; i < 200; i++) {
    var w = Object.assign({}, a, b);
    assertEq(w.z, 3, "warmup z");
  }
  var captured = [];
  Object.defineProperty(Object.prototype, "z", {
    configurable: true,
    set: function (v) { captured.push(v); },
    get: function () { return -1; }
  });
  try {
    for (var j = 0; j < 50; j++) {
      var o = Object.assign({}, a, b);
      assertEq(Object.prototype.hasOwnProperty.call(o, "z"), false, "proto setter intercepted z");
    }
    assertEq(captured.length, 50, "proto setter call count");
    assertEq(captured[0], 3, "proto setter value");
  } finally {
    delete Object.prototype.z;
  }
  // Plan path works cleanly again after deleting setter.
  var after = Object.assign({}, a, b);
  assertEq(after.z, 3, "post-delete z");
  assertEq(Object.prototype.hasOwnProperty.call(after, "z"), true, "post-delete own z");
})();

// 8. Non-extensible destination throws TypeError when adding new key z.
(function () {
  var a = { x: 1, y: 2 }, b = { z: 3 };
  // Warm cache.
  Object.assign({}, a, b);
  var dst = Object.preventExtensions({ x: 10, y: 20 });
  assertThrowsTypeError(function () {
    Object.assign(dst, b);
  }, "non-extensible dst");
  assertEq(Object.prototype.hasOwnProperty.call(dst, "z"), false, "non-extensible no z");
})();

// 9. Proxy source.
(function () {
  var target = { y: 2, z: 3 };
  var p = new Proxy(target, {
    ownKeys: function () { return ["y", "z"]; },
    getOwnPropertyDescriptor: function (t, k) {
      return { value: t[k] * 10, enumerable: true, configurable: true, writable: true };
    },
    get: function (t, k) { return t[k] * 10; }
  });
  var a = { x: 1 };
  for (var i = 0; i < 50; i++) {
    var o = Object.assign({}, a, p);
    assertEq(o.x, 1, "proxy x");
    assertEq(o.y, 20, "proxy y");
    assertEq(o.z, 30, "proxy z");
  }
})();

// 10. Symbol keys.
(function () {
  var sym = Symbol("s");
  var a = { x: 1, y: 2 };
  var b = { z: 3 };
  b[sym] = 77;
  for (var i = 0; i < 200; i++) {
    var o = Object.assign({}, a, b);
    assertEq(o.x, 1, "sym x");
    assertEq(o.y, 2, "sym y");
    assertEq(o.z, 3, "sym z");
    assertEq(o[sym], 77, "sym value");
  }
})();

// 11. Overflow properties (> INLINE_PROP_SLOTS).
(function () {
  var a = { p0: 0, p1: 1, p2: 2, p3: 3, p4: 4 };
  var b = { p5: 5, p6: 6, p7: 7, p8: 8, p9: 9, p10: 10, p11: 11 };
  for (var i = 0; i < 200; i++) {
    var o = Object.assign({}, a, b);
    var sum = 0;
    for (var k = 0; k < 12; k++) {
      sum += o["p" + k];
    }
    assertEq(sum, 66, "overflow sum");
  }
})();

// 12. GC stress / young-to-old write barrier.
(function () {
  var oldTarget = { x: 1, y: 2 };
  // Promote oldTarget by allocating garbage.
  var garbage = [];
  for (var g = 0; g < 2000; g++) {
    garbage.push({ n: g, arr: [g, g + 1] });
  }
  garbage = null;
  // Assign freshly allocated young objects into oldTarget repeatedly.
  for (var i = 0; i < 500; i++) {
    var src = { z: { tag: i, val: i * 3 }, w: { nested: i + 1 } };
    Object.assign(oldTarget, src);
    // Trigger allocations to provoke minor GC.
    for (var j = 0; j < 20; j++) {
      var tmp = { a: j, b: j + 1, c: j + 2 };
      if (tmp.a < 0) garbage = tmp;
    }
    assertEq(oldTarget.z.tag, i, "gc barrier z.tag");
    assertEq(oldTarget.z.val, i * 3, "gc barrier z.val");
    assertEq(oldTarget.w.nested, i + 1, "gc barrier w.nested");
  }
})();

// 13. Replacing Object.assign mid-loop.
(function () {
  var origAssign = Object.assign;
  var customCalls = 0;
  var custom = function (t, a, b) {
    customCalls++;
    return { z: a.x + b.z + 1000 };
  };
  var a = { x: 1, y: 2 };
  var b = { z: 3 };
  var sink = 0;
  try {
    for (var i = 0; i < 200; i++) {
      if (i === 50) Object.assign = custom;
      sink += Object.assign({}, a, b).z;
    }
  } finally {
    Object.assign = origAssign;
  }
  assertEq(customCalls, 150, "replaced Object.assign call count");
  assertEq(sink, 50 * 3 + 150 * 1004, "replaced Object.assign sink");
})();

// 14. Replacing Object mid-loop.
(function () {
  var origObject = Object;
  var customCalls = 0;
  var customObj = {
    assign: function (t, a, b) {
      customCalls++;
      return { z: a.x + b.z + 2000 };
    }
  };
  var a = { x: 2, y: 4 };
  var b = { z: 5 };
  var sink = 0;
  try {
    for (var i = 0; i < 200; i++) {
      if (i === 50) Object = customObj;
      sink += Object.assign({}, a, b).z;
    }
  } finally {
    Object = origObject;
  }
  assertEq(customCalls, 150, "replaced Object call count");
  assertEq(sink, 50 * 5 + 150 * 2007, "replaced Object sink");
})();

// 15. Getter on `a` / `b` inside a hot opt loop.
(function () {
  var gaCalls = 0;
  var gbCalls = 0;
  var a = { x: 1 };
  Object.defineProperty(a, "y", {
    enumerable: true,
    get: function () {
      gaCalls++;
      return 10;
    }
  });
  var b = { w: 2 };
  Object.defineProperty(b, "z", {
    enumerable: true,
    get: function () {
      gbCalls++;
      return 20;
    }
  });
  var sink = 0;
  for (var i = 0; i < 300; i++) {
    sink += Object.assign({}, a, b).z;
  }
  assertEq(gaCalls, 300, "getter a.y calls in hot loop");
  assertEq(gbCalls, 300, "getter b.z calls in hot loop");
  assertEq(sink, 300 * 20, "getter sink in hot loop");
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
fn plan57_op16_assign_interpreter() {
    run(VmConfig::default(), true);
}

#[cfg(feature = "jit")]
#[test]
fn plan57_op16_assign_default_jit() {
    run(VmConfig::default(), false);
}

#[cfg(feature = "jit")]
#[test]
fn plan57_op16_assign_hot8_sync() {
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
fn plan57_op16_assign_nobase_hot50_sync() {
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
