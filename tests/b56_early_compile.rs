//! Regression test for Plan 25 Item A.1 (B56 early Tier-2 compile).
//!
//! When a large function compiles to Tier-2 during Loop 1 before Loop 2's
//! `CallIc`s have populated, the initial Tier-2 install must not consume its
//! single IC-driven recompile budget (`max_recompiles = 1`), so Loop 2's helper
//! calls still trigger a recompile and get inlined.

#![allow(clippy::expect_used, clippy::unwrap_used)]

#[cfg(feature = "jit")]
mod b56_early_compile_tests {
    use ecmar::{EcmaResult, Realm, VmConfig};

    const TWO_LOOP_SHA_LIKE: &str = r#"
function rotr(x, n) {
  return (x >>> n) | (x << (32 - n));
}
function hashTwoLoops(data, flag) {
  var len = data.length;
  var blocks = ((len + 8) >> 6) + 1;
  var words = new Uint32Array(blocks * 16);
  // Loop 1: no calls to rotr; warms up the function and triggers early compile.
  for (var i = 0; i < len; i++) {
    words[i >> 2] |= data[i] << (24 - (i & 3) * 8);
  }
  words[len >> 2] |= 0x80 << (24 - (len & 3) * 8);
  words[blocks * 16 - 1] = len * 8;
  var h0 = 0x6a09e667 | 0, h1 = 0xbb67ae85 | 0, h2 = 0x3c6ef372 | 0, h3 = 0xa54ff53a | 0;
  var h4 = 0x510e527f | 0, h5 = 0x9b05688c | 0, h6 = 0x1f83d9ab | 0, h7 = 0x5be0cd19 | 0;
  var w = new Int32Array(64);
  if (flag) {
    // Loop 2: calls rotr at multiple sites only after Loop 1 has run.
    for (var off = 0; off < words.length; off += 16) {
      var a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g = h6, hh = h7;
      for (var t = 0; t < 64; t++) {
        if (t < 16) {
          w[t] = words[off + t];
        } else {
          var x = w[t - 15], y = w[t - 2];
          var s0 = rotr(x, 7) ^ rotr(x, 18) ^ (x >>> 3);
          var s1 = rotr(y, 17) ^ rotr(y, 19) ^ (y >>> 10);
          w[t] = (w[t - 16] + s0 + w[t - 7] + s1) | 0;
        }
        var S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        var ch = (e & f) ^ (~e & g);
        var t1 = (hh + S1 + ch + w[t]) | 0;
        var S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        var maj = (a & b) ^ (a & c) ^ (b & c);
        hh = g; g = f; f = e; e = (d + t1) | 0;
        d = c; c = b; b = a; a = (t1 + S0 + maj) | 0;
      }
      h0 = (h0 + a) | 0; h1 = (h1 + b) | 0; h2 = (h2 + c) | 0; h3 = (h3 + d) | 0;
      h4 = (h4 + e) | 0; h5 = (h5 + f) | 0; h6 = (h6 + g) | 0; h7 = (h7 + hh) | 0;
    }
  }
  return (h0 ^ h1 ^ h2 ^ h3 ^ h4 ^ h5 ^ h6 ^ h7) | 0;
}
function makeData(size) {
  var data = new Uint8Array(size);
  for (var i = 0; i < size; i++) {
    data[i] = (i * 31 + (i >> 5)) & 255;
  }
  return data;
}
"#;

    #[test]
    fn two_loop_large_fn_recompiles_and_inlines_loop2_helper() -> EcmaResult<()> {
        let mut nojit = Realm::with_config(VmConfig {
            hot_threshold: u32::MAX,
            baseline_threshold: u32::MAX,
            jit_loop_free_threshold: u32::MAX,
            ..VmConfig::default()
        })?;
        nojit.eval(TWO_LOOP_SHA_LIKE)?;
        let expected = nojit.eval("hashTwoLoops(makeData(1024), true)")?;
        let expected_s = nojit.format_value(expected);

        let mut realm = Realm::with_config(VmConfig::default())?;
        realm.set_jit_stats_enabled(true);
        realm.eval(TWO_LOOP_SHA_LIKE)?;
        realm.eval("var data = makeData(4096);")?;

        // Phase 1: run Loop 1 only so hashTwoLoops compiles to Tier-2 with cold Loop 2 CallIcs.
        for _ in 0..8 {
            let _ = realm.eval("hashTwoLoops(data, false)")?;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
        // Poll background compilations via another Loop 1 call.
        let _ = realm.eval("hashTwoLoops(data, false)")?;

        // Phase 2: enable Loop 2 so rotr CallIcs populate and trigger an IC-driven recompile.
        for _ in 0..4 {
            let v = realm.eval("hashTwoLoops(data, true)")?;
            assert!(v.as_number().is_some());
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
        // Trigger install of the recompiled Tier-2 function with warm Loop 2 CallIcs.
        for _ in 0..4 {
            let _ = realm.eval("hashTwoLoops(data, true)")?;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
        let _ = realm.eval("hashTwoLoops(data, true)")?;

        // Phase 3: steady-state calls should have rotr inlined in Loop 2 (no cold IC exits).
        let before = realm.stats();
        for _ in 0..4 {
            let _ = realm.eval("hashTwoLoops(data, true)")?;
        }
        let after = realm.stats();
        let cold_ic_delta = after
            .jit_exit_call_cold_ic
            .saturating_sub(before.jit_exit_call_cold_ic);
        assert_eq!(
            cold_ic_delta, 0,
            "expected Loop 2 helper calls to be warm/inlined after recompile"
        );

        let actual = realm.eval("hashTwoLoops(makeData(1024), true)")?;
        assert_eq!(realm.format_value(actual), expected_s);

        // Verify sync_jit matches as well.
        let mut sync_realm = Realm::with_config(VmConfig {
            sync_jit: true,
            ..VmConfig::default()
        })?;
        sync_realm.eval(TWO_LOOP_SHA_LIKE)?;
        let sync_actual = sync_realm.eval("hashTwoLoops(makeData(1024), true)")?;
        assert_eq!(sync_realm.format_value(sync_actual), expected_s);

        Ok(())
    }
}
