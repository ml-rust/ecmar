//! Cross-process determinism test for optimized JIT machine code.
//!
//! Spawns 10 fresh worker processes with `sync_jit = true`, `hot_threshold = 8`,
//! and `baseline_threshold = u32::MAX`, compiles four representative programs,
//! normalizes canonical 48-bit user-space pointer immediates, and asserts that
//! every process emits byte-for-byte identical optimized machine code.

#![cfg(feature = "jit")]
#![allow(clippy::panic, clippy::unwrap_used, clippy::expect_used)]

use std::process::Command;

use ecmar::{Realm, VmConfig};

const WORKER_ENV: &str = "ECMAR_DET_WORKER";
const NUM_RUNS: usize = 10;

const PROGRAMS: [(&str, &str, &str); 4] = [
    (
        "min95_try_catch",
        r#"
function min95_try_catch(k) {
  var r = 1;
  if (k === 5) throw new Error("e17");
  try {
    for (var i = 0; i < 2; i++) {
      if (((k + i) & 1) !== 0) {
        r = (r + 1) | 0;
      } else {
        r = (r + 2) | 0;
      }
    }
  } catch (e) {}
  return r;
}
"#,
        "for (var w = 0; w < 200; w++) min95_try_catch(w % 4);",
    ),
    (
        "e2_multi_branch",
        r#"
function e2_multi_branch(k, t) {
  if (k === 5) {
    try {
      if (t) throw 1;
    } catch (e) {
      return (k + e) | 0;
    }
  } else if (k === 4) {
    try {
      if (t) throw 2;
    } catch (e) {
      return (k + e) | 0;
    }
  }
  if (t) throw 3;
  var acc = 0;
  for (var i = 0; i < 2; i++) acc = (acc + k + i) | 0;
  return acc;
}
"#,
        "for (var w = 0; w < 200; w++) e2_multi_branch(w % 6, false);",
    ),
    (
        "min155_nested_try_loop",
        r#"
var m155 = [0, 1, 0, 1, 0, 1];
function g3_155(t) {
  var r = 3;
  if (t & 1) return r + 1;
  r = r * 3 + 0 | 0;
  return r;
}
function min155_nested_try_loop(t) {
  var r = 4;
  try {
    try {
      if (m155[t & 3]) {
        try {
          r = (r + 1) | 0;
        } catch (e) {}
      }
      try {
        for (var i88 = 0; i88 < 3; i88++) {
          r = (r + g3_155(t)) | 0;
        }
      } catch (e) {}
    } catch (e) {}
  } catch (e) {}
  return r;
}
"#,
        "for (var w = 0; w < 2000; w++) min155_nested_try_loop(w);",
    ),
    (
        "esc_obj_loop",
        r#"
function esc_obj_loop(a, n) {
  let s = 0;
  for (let i = 0; i < n; i++) {
    let x = a[i];
    if ((i & 1) === 0) {
      s = (s + x) | 0;
    } else {
      s = (s ^ x) | 0;
    }
  }
  return s;
}
var arr_det = [1, 2, 3, 4, 5, 6, 7, 8];
"#,
        "for (let k = 0; k < 2000; k++) esc_obj_loop(arr_det, 8);",
    ),
];

const ITER_DESTRUCTURING: (&str, &str) = (
    r#"
function iter_destructuring(a) {
  let [x, y] = a;
  return x + y;
}
"#,
    "for (let k = 0; k < 300; k++) iter_destructuring([k, k + 1]);",
);

fn opt_sync_cfg() -> VmConfig {
    VmConfig {
        sync_jit: true,
        sync_tier2_budget_ns_per_sec: u64::MAX,
        baseline_threshold: u32::MAX,
        hot_threshold: 8,
        fuel: u64::MAX,
        ..VmConfig::default()
    }
}

/// Replaces canonical user-space 48-bit pointer immediates embedded in x86-64
/// `movabs r64, imm64` instructions with zeroes while leaving NaN-boxed JS tags
/// and small constants untouched.
fn normalize_code_bytes(bytes: &[u8]) -> Vec<u8> {
    let mut out = bytes.to_vec();
    #[cfg(target_arch = "x86_64")]
    {
        let mut i = 0;
        while i + 10 <= out.len() {
            let b0 = out[i];
            let b1 = out[i + 1];
            if (b0 == 0x48 || b0 == 0x49) && (0xB8..=0xBF).contains(&b1) {
                let mut imm_bytes = [0u8; 8];
                imm_bytes.copy_from_slice(&out[i + 2..i + 10]);
                let val = u64::from_le_bytes(imm_bytes);
                if (0x0000_0000_1000_0000..0x0000_8000_0000_0000).contains(&val) {
                    out[i + 2..i + 10].fill(0);
                    i += 10;
                    continue;
                }
            }
            i += 1;
        }
    }
    out
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn run_worker() {
    for (name, def_src, call_src) in PROGRAMS {
        let mut realm = Realm::with_config(opt_sync_cfg())
            .unwrap_or_else(|e| panic!("program `{name}` failed to create realm: {e:?}"));
        realm
            .eval(def_src)
            .unwrap_or_else(|e| panic!("program `{name}` failed to define: {e:?}"));
        for _ in 0..8 {
            realm
                .eval(call_src)
                .unwrap_or_else(|e| panic!("program `{name}` failed to evaluate: {e:?}"));
        }
        let bytes = realm
            .compiled_opt_bytes_for_test(name)
            .unwrap_or_else(|| panic!("program `{name}` did not compile with opt JIT"));
        assert!(
            !bytes.is_empty(),
            "program `{name}` emitted empty opt bytes"
        );
        let norm = normalize_code_bytes(&bytes);
        println!("DET:{name}:{}", encode_hex(&norm));
    }
    // Also exercise `iter_destructuring` (compiled via legacy Tier-2) in every worker
    // to ensure the old block-already-filled panic does not recur.
    let mut realm = Realm::with_config(opt_sync_cfg())
        .unwrap_or_else(|e| panic!("iter_destructuring failed to create realm: {e:?}"));
    realm
        .eval(ITER_DESTRUCTURING.0)
        .unwrap_or_else(|e| panic!("iter_destructuring failed to define: {e:?}"));
    for _ in 0..4 {
        realm
            .eval(ITER_DESTRUCTURING.1)
            .unwrap_or_else(|e| panic!("iter_destructuring failed to evaluate: {e:?}"));
    }
}

fn parse_worker_output(stdout: &str) -> Vec<(String, String)> {
    let mut entries = Vec::with_capacity(PROGRAMS.len());
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("DET:")
            && let Some((name, hex)) = rest.split_once(':')
        {
            entries.push((name.to_owned(), hex.to_owned()));
        }
    }
    entries
}

fn first_diff_offset(a: &str, b: &str) -> Option<usize> {
    a.bytes()
        .zip(b.bytes())
        .position(|(x, y)| x != y)
        .or((a.len() != b.len()).then(|| a.len().min(b.len())))
}

#[test]
fn opt_machine_code_identical_across_ten_processes() {
    if std::env::var_os(WORKER_ENV).is_some() {
        run_worker();
        return;
    }

    let exe = std::env::current_exe().expect("failed to locate test binary");
    let mut baseline: Option<Vec<(String, String)>> = None;

    for run in 0..NUM_RUNS {
        let output = Command::new(&exe)
            .args([
                "--exact",
                "opt_machine_code_identical_across_ten_processes",
                "--nocapture",
            ])
            .env(WORKER_ENV, "1")
            .output()
            .unwrap_or_else(|e| panic!("failed to spawn worker run {run}: {e}"));

        assert!(
            output.status.success(),
            "worker run {run} failed ({}):\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );

        let stdout = String::from_utf8_lossy(&output.stdout);
        let entries = parse_worker_output(&stdout);
        assert_eq!(
            entries.len(),
            PROGRAMS.len(),
            "worker run {run} emitted {} entries instead of {}:\n{stdout}",
            entries.len(),
            PROGRAMS.len()
        );
        for (name, hex) in &entries {
            assert!(
                !hex.is_empty(),
                "worker run {run} emitted empty hex for `{name}`"
            );
        }

        match &baseline {
            None => baseline = Some(entries),
            Some(base) => {
                for ((bname, bhex), (rname, rhex)) in base.iter().zip(entries.iter()) {
                    assert_eq!(bname, rname, "function order mismatch on run {run}");
                    if bhex != rhex {
                        let off = first_diff_offset(bhex, rhex).unwrap_or(0);
                        panic!(
                            "non-deterministic opt machine code for `{rname}` on run {run} \
                             (baseline len {} bytes, run len {} bytes, first diff at hex nibble {off})",
                            bhex.len() / 2,
                            rhex.len() / 2
                        );
                    }
                }
            }
        }
    }
}
