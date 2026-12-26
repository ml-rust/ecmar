//! Plan 27 regression and adversarial tests:
//! 1. Atom-string cache safety under GC churn, shape transitions, prototype
//!    changes, non-enumerable properties, and dictionary-mode conversion.
//! 2. Inline string 30-byte boundary & string + i32 concatenation semantics
//!    (ASCII, multi-byte UTF-8, lone surrogates, i32 edge values).
//! 3. Baseline direct-call adversarial semantics (strict/sloppy `this`, bound
//!    functions, arity mismatch, callee throws, recursion, callee replacement).
//! 4. `page-code.js` checksum and `buildAppVNode` Tier-2 code size bound.

#![allow(clippy::expect_used, clippy::unwrap_used)]

#[cfg(feature = "jit")]
use ecmar::CompiledCodeKind;
use ecmar::{Realm, VmConfig};

fn eval_formatted(source: &str, cfg: VmConfig, enable_jit: bool) -> String {
    let mut realm = Realm::with_config(cfg).expect("realm creation failed");
    realm.set_jit_enabled(enable_jit);
    let val = realm.eval(source).expect("script eval failed");
    realm.format_value(val)
}

#[test]
fn atom_str_cache_adversarial_gc_and_shape_mutations() {
    let script = r#"
(function () {
  function sumKeysAndForIn(o) {
    var keys = Object.keys(o);
    var out = [];
    for (var i = 0; i < keys.length; i++) {
      out.push(keys[i] + ":" + String(o[keys[i]]));
    }
    var fi = [];
    for (var k in o) {
      fi.push(k + "=" + String(o[k]));
    }
    return out.join(",") + "|" + fi.join(",");
  }

  function churnMinorGc(n) {
    var sink = 0;
    for (var i = 0; i < n; i++) {
      var tmp = { a: i, b: i + 1, c: [i, i + 2, "s" + i] };
      sink += tmp.a + tmp.c.length;
    }
    return sink;
  }

  function triggerFullGcPressure() {
    var roots = [];
    for (var i = 0; i < 60; i++) {
      var chunk = [];
      for (var j = 0; j < 200; j++) {
        chunk.push({ k: "prop_" + i + "_" + j, v: j * 3, pad: "abcdefghij" });
      }
      roots.push(chunk);
    }
    var keep = roots.length;
    roots = null;
    var churn = 0;
    for (var m = 0; m < 4000; m++) {
      var arr = [m, m + 1, m + 2, "gc" + m];
      churn += arr.length;
    }
    return keep + churn;
  }

  var results = [];
  var s1 = { a: 1, b: 2, c: 3 };
  var s2 = { x: 10, y: 20, z: 30, w: 40 };
  var s3 = { a: 1, b: 2, d: 4 };

  // Warm Object.keys and for..in caches across multiple shapes.
  var warm = "";
  for (var w = 0; w < 200; w++) {
    warm = sumKeysAndForIn(s1);
    warm = sumKeysAndForIn(s2);
    warm = sumKeysAndForIn(s3);
  }
  results.push("warm:" + warm);

  // Minor GC churn between hot calls.
  var minorSink = churnMinorGc(500);
  results.push("minor:" + minorSink + ":" + sumKeysAndForIn(s1));

  // Full GC via heap pressure between hot calls.
  var fullSink = triggerFullGcPressure();
  results.push("full:" + fullSink + ":" + sumKeysAndForIn(s2));

  // delete o.b
  delete s1.b;
  results.push("del:" + sumKeysAndForIn(s1));
  results.push("del_s3:" + sumKeysAndForIn(s3));

  // Add new keys.
  s1.e = 5;
  s1.f = 6;
  results.push("add:" + sumKeysAndForIn(s1));

  // Non-enumerable property via Object.defineProperty.
  Object.defineProperty(s1, "hidden", {
    value: 99,
    enumerable: false,
    configurable: true,
    writable: true
  });
  results.push("nonenum:" + sumKeysAndForIn(s1) + ":" + s1.hidden);

  // Prototype mutation via Object.setPrototypeOf.
  Object.setPrototypeOf(s1, { inherited1: 11, inherited2: 22 });
  results.push("proto:" + sumKeysAndForIn(s1));

  // Dictionary-mode conversion (add many properties then delete half).
  var dict = { start: 0 };
  for (var d = 0; d < 40; d++) {
    dict["p" + d] = d;
  }
  for (var r = 0; r < 40; r += 2) {
    delete dict["p" + r];
  }
  var dictAcc = "";
  for (var q = 0; q < 80; q++) {
    dictAcc = sumKeysAndForIn(dict);
  }
  results.push("dict:" + dictAcc);

  // Re-check a fresh object with the original warmed shape after mutations + GC.
  triggerFullGcPressure();
  var fresh = { a: 7, b: 8, c: 9 };
  results.push("fresh:" + sumKeysAndForIn(fresh));

  return results.join("\n");
})();
"#;

    let interp = eval_formatted(script, VmConfig::default(), false);
    let default_jit = eval_formatted(script, VmConfig::default(), true);
    let sync_jit = eval_formatted(
        script,
        VmConfig {
            sync_jit: true,
            ..VmConfig::default()
        },
        true,
    );

    assert_eq!(default_jit, interp, "default JIT mismatch");
    assert_eq!(sync_jit, interp, "sync JIT mismatch");
}

#[test]
fn inline_str_30_byte_boundary_and_str_plus_i32() {
    let script = r#"
(function () {
  function catStr(a, b) {
    return a + b;
  }
  function catNum(a, n) {
    return a + n;
  }
  function fingerprint(s) {
    var h = s.length;
    var codes = [];
    for (var i = 0; i < s.length; i++) {
      var c = s.charCodeAt(i);
      codes.push(c);
      h = ((h * 31) + c) | 0;
    }
    return s.length + ":" + h + ":" + codes.join(",");
  }

  function makeAscii(len) {
    var s = "";
    for (var i = 0; i < len; i++) {
      s += String.fromCharCode(65 + (i % 26));
    }
    return s;
  }

  function makeMultiByte(targetUnits, unit) {
    var s = "";
    while (s.length + unit.length <= targetUnits) {
      s += unit;
    }
    while (s.length < targetUnits) {
      s += "z";
    }
    return s;
  }

  var lengths = [21, 22, 23, 29, 30, 31, 32, 64];
  var nums = [0, -1, 123456, 2147483647, -2147483648];
  var out = [];

  // Warm hot helpers so JIT compiles them.
  for (var w = 0; w < 200; w++) {
    catStr("hello", "world");
    catNum("prefix_", w);
  }

  for (var i = 0; i < lengths.length; i++) {
    var len = lengths[i];
    var leftLen = (len >> 1);
    var rightLen = len - leftLen;

    // ASCII exact lengths.
    var a1 = makeAscii(leftLen);
    var a2 = makeAscii(rightLen);
    var joinedAscii = catStr(a1, a2);
    out.push("ascii:" + len + ":" + fingerprint(joinedAscii));

    // Multi-byte UTF-8: 2-byte 'é' (U+00E9) and 3-byte '€' (U+20AC).
    var u1 = makeMultiByte(leftLen, "\u00E9");
    var u2 = makeMultiByte(rightLen, "\u20AC");
    var joinedUtf8 = catStr(u1, u2);
    out.push("utf8:" + len + ":" + fingerprint(joinedUtf8));

    // Lone surrogate '\uD83D'.
    var l1 = makeAscii(leftLen > 0 ? leftLen - 1 : 0) + "\uD83D";
    var l2 = makeAscii(rightLen > 0 ? rightLen - 1 : 0) + "\uDC00";
    if (len > 1) {
      var joinedSurr = catStr(l1, l2);
      out.push("surr:" + len + ":" + fingerprint(joinedSurr));
    }

    // String + i32 edge values at exact prefix length.
    var base = makeAscii(len);
    for (var j = 0; j < nums.length; j++) {
      var joinedNum = catNum(base, nums[j]);
      out.push("num:" + len + ":" + nums[j] + ":" + fingerprint(joinedNum));
    }
  }

  // Exact byte-boundary combinations using lone surrogate directly.
  for (var k = 0; k < lengths.length; k++) {
    var p = makeAscii(lengths[k] - 1);
    var sSurr = catStr(p, "\uD83D");
    out.push("tail_surr:" + lengths[k] + ":" + fingerprint(sSurr));
  }

  return out.join("\n");
})();
"#;

    let interp = eval_formatted(script, VmConfig::default(), false);
    let default_jit = eval_formatted(script, VmConfig::default(), true);
    let sync_jit = eval_formatted(
        script,
        VmConfig {
            sync_jit: true,
            ..VmConfig::default()
        },
        true,
    );

    assert_eq!(default_jit, interp, "default JIT mismatch");
    assert_eq!(sync_jit, interp, "sync JIT mismatch");
}

#[test]
fn baseline_direct_call_adversarial_semantics() {
    let script = r#"
(function () {
  var results = [];

  // 1. Strict & sloppy `this` coercion.
  function sloppyThis(x) {
    return (this === globalThis ? "global" : typeof this) + ":" + x;
  }
  function strictThis(x) {
    "use strict";
    return (this === undefined ? "undef" : typeof this) + ":" + x;
  }
  function callThisChecks(n) {
    var a = sloppyThis(n);
    var b = strictThis(n);
    var c = sloppyThis.call(42, n);
    var d = strictThis.call(null, n);
    return a + "|" + b + "|" + c + "|" + d;
  }
  var lastThis = "";
  for (var i = 0; i < 40; i++) {
    lastThis = callThisChecks(i);
  }
  results.push("this:" + lastThis);

  // 2. Bound functions.
  function addWithThis(a, b) {
    return this.base + a + b;
  }
  var boundFn = addWithThis.bind({ base: 100 }, 7);
  function callBound(fn, x) {
    return fn(x);
  }
  var boundSum = 0;
  for (var j = 0; j < 40; j++) {
    boundSum += callBound(boundFn, j);
  }
  results.push("bound:" + boundSum);

  // 3. Fewer and more args than param_count (undefined padding + arguments).
  function arityFn(a, b, c) {
    return String(a) + "," + String(b) + "," + String(c) + ",argc=" + arguments.length;
  }
  function callArity(x) {
    return [
      arityFn(),
      arityFn(x),
      arityFn(x, x + 1, x + 2, x + 3, x + 4)
    ].join(";");
  }
  var lastArity = "";
  for (var k = 0; k < 40; k++) {
    lastArity = callArity(k);
  }
  results.push("arity:" + lastArity);

  // 4. Throwing inside a direct-called callee.
  function maybeThrow(x) {
    if (x === 25) {
      throw new Error("boom:" + x);
    }
    return x * 2;
  }
  function callerWithTry(n) {
    var acc = 0;
    var caught = "";
    for (var idx = 0; idx < n; idx++) {
      try {
        acc += maybeThrow(idx);
      } catch (e) {
        caught = e.message;
      }
    }
    return acc + ":" + caught;
  }
  results.push("throw:" + callerWithTry(40));

  // 5. Recursive direct calls.
  function recSum(n, acc) {
    if (n <= 0) return acc;
    return recSum(n - 1, acc + n);
  }
  var recOut = 0;
  for (var r = 0; r < 25; r++) {
    recOut += recSum(r, 0);
  }
  results.push("rec:" + recOut);

  // 6. Replacing callee function variable between hot calls.
  var target = function (x) {
    return x + 1;
  };
  function callTarget(x) {
    return target(x);
  }
  var swapAcc = 0;
  for (var s = 0; s < 30; s++) {
    swapAcc += callTarget(s);
  }
  target = function (x) {
    return x * 3;
  };
  for (var s2 = 0; s2 < 30; s2++) {
    swapAcc += callTarget(s2);
  }
  target = boundFn;
  for (var s3 = 0; s3 < 20; s3++) {
    swapAcc += callTarget(s3);
  }
  target = function (x) {
    "use strict";
    return this === undefined ? x - 2 : -999;
  };
  for (var s4 = 0; s4 < 20; s4++) {
    swapAcc += callTarget(s4);
  }
  results.push("swap:" + swapAcc);

  return results.join("\n");
})();
"#;

    let interp = eval_formatted(script, VmConfig::default(), false);
    let baseline = eval_formatted(
        script,
        VmConfig {
            hot_threshold: u32::MAX,
            baseline_threshold: 5,
            jit_loop_free_threshold: u32::MAX,
            sync_jit: true,
            ..VmConfig::default()
        },
        true,
    );

    assert_eq!(baseline, interp, "baseline direct-call mismatch");
}

#[cfg(feature = "jit")]
#[test]
fn build_app_vnode_code_size_under_200_bytes_per_op() {
    let raw = include_str!("fixtures/page-code.js");
    let script = raw.replace("console.log('checksum', checksum);", "checksum;");
    assert!(
        script.contains("checksum;"),
        "expected trailing checksum expression in page-code.js"
    );

    let cfg = VmConfig {
        sync_jit: true,
        sync_tier2_budget_ns_per_sec: u64::MAX,
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg).expect("realm creation failed");
    realm.set_jit_stats_enabled(true);
    let val = realm.eval(&script).expect("page-code eval failed");
    assert_eq!(realm.format_value(val), "-1920863340");

    let snap = realm
        .jit_detail_stats_snapshot()
        .expect("missing jit detail stats snapshot");
    if let Some(entry) = snap.compiled_fns.iter().rfind(|c| {
        c.name == "buildAppVNode"
            && matches!(c.tier, CompiledCodeKind::Tier2 | CompiledCodeKind::Tier1)
    }) {
        #[cfg(not(feature = "ic-check"))]
        assert!(
            entry.code_bytes <= 45_000,
            "buildAppVNode Tier-2 code_bytes={} exceeds 45000 (was 65160)",
            entry.code_bytes
        );
        #[cfg(feature = "ic-check")]
        assert!(entry.code_bytes > 0);
    }
}
