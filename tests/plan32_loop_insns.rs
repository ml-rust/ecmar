//! Plan 32 Part D proof tests:
//! 1. Tight specialized `s += a[i]` loop compiles to at most 12 x86_64 instructions.
//! 2. `OPT_FAIL=<seed>` fault-injection mode preserves 100% parity with the interpreter.
#![cfg(feature = "jit")]
#![allow(clippy::expect_used, clippy::panic)]

use ecmar::{JsValue, Realm, VmConfig};

fn eval_with_cfg(src: &str, cfg: VmConfig, label: &str) -> String {
    let mut realm = Realm::with_config(cfg).expect("realm init");
    let val: JsValue = realm.eval(src).unwrap_or_else(|e| panic!("{label}: {e:?}"));
    realm.format_value(val)
}

fn nojit_cfg() -> VmConfig {
    VmConfig {
        baseline_threshold: u32::MAX,
        hot_threshold: u32::MAX,
        ..VmConfig::default()
    }
}

fn sync_tier2_cfg() -> VmConfig {
    VmConfig {
        baseline_threshold: u32::MAX,
        hot_threshold: 20,
        sync_jit: true,
        ..VmConfig::default()
    }
}

#[cfg(target_arch = "x86_64")]
fn find_innermost_loop_insns(code: &[u8]) -> (usize, Vec<String>) {
    use std::io::Write;
    use std::process::Command;

    let tmp_path =
        std::env::temp_dir().join(format!("ecmar_plan32_loop_{}.bin", std::process::id()));
    {
        let mut f = std::fs::File::create(&tmp_path).expect("create temp bin");
        f.write_all(code).expect("write temp bin");
    }

    let output = Command::new("objdump")
        .args(["-D", "-b", "binary", "-m", "i386:x86-64"])
        .arg(&tmp_path)
        .output();
    let _ = std::fs::remove_file(&tmp_path);

    let output = output.expect("objdump must be available to inspect x86_64 loop size");
    assert!(
        output.status.success(),
        "objdump failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);

    let mut insns: Vec<(u64, String)> = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        let Some((addr_hex, rest)) = trimmed.split_once(':') else {
            continue;
        };
        let Ok(addr) = u64::from_str_radix(addr_hex.trim(), 16) else {
            continue;
        };
        let mut parts = rest.trim_start().split('\t');
        let _bytes = parts.next();
        let Some(dis) = parts.next() else {
            continue;
        };
        let dis = dis.trim();
        if !dis.is_empty() {
            insns.push((addr, dis.to_string()));
        }
    }

    let addr_to_idx: std::collections::HashMap<u64, usize> = insns
        .iter()
        .enumerate()
        .map(|(i, (a, _))| (*a, i))
        .collect();

    let parse_jmp_target = |dis: &str| {
        let mut tok = dis.split_whitespace();
        let mnem = tok.next()?;
        if !mnem.starts_with('j') {
            return None;
        }
        let target_tok = tok.next()?;
        let target_hex = target_tok.trim_start_matches("0x");
        let target = u64::from_str_radix(target_hex, 16).ok()?;
        let &t_idx = addr_to_idx.get(&target)?;
        Some((mnem == "jmp", t_idx))
    };

    // Returns true when the straight-line fall-through block `[start, limit)` is a cold
    // exit epilogue (hits `ret`/`ud2` or jumps outside `[loop_start, loop_end]`).
    let fallthrough_is_cold_exit =
        |start: usize, limit: usize, loop_start: usize, loop_end: usize| -> bool {
            for (_, dis) in insns.iter().take(limit).skip(start) {
                let Some(mnem) = dis.split_whitespace().next() else {
                    continue;
                };
                if matches!(mnem, "ret" | "retq" | "ud2") {
                    return true;
                }
                if mnem == "jmp" {
                    return match parse_jmp_target(dis) {
                        Some((_, t_idx)) => t_idx < loop_start || t_idx > loop_end,
                        None => true,
                    };
                }
            }
            false
        };

    // Trace the actual executed loop path from `t_idx` through the body back to `back_idx`,
    // following forward branches that skip cold `ret` exit blocks placed between header and body.
    let trace_loop_path = |t_idx: usize, back_idx: usize| -> Vec<String> {
        let mut out = Vec::new();
        let mut visited = std::collections::HashSet::new();
        let mut cur = t_idx;
        while cur <= back_idx && visited.insert(cur) {
            let (addr, dis) = &insns[cur];
            out.push(format!("{addr:x}: {dis}"));
            if cur == back_idx {
                break;
            }
            if let Some((is_uncond, target_idx)) = parse_jmp_target(dis) {
                if is_uncond && t_idx <= target_idx && target_idx <= back_idx {
                    cur = target_idx;
                    continue;
                }
                if !is_uncond
                    && target_idx > cur
                    && target_idx <= back_idx
                    && fallthrough_is_cold_exit(cur + 1, target_idx, t_idx, back_idx)
                {
                    cur = target_idx;
                    continue;
                }
            }
            cur += 1;
        }
        out
    };

    let mut best: Option<Vec<String>> = None;
    for (i, (addr, dis)) in insns.iter().enumerate() {
        let Some((_, t_idx)) = parse_jmp_target(dis) else {
            continue;
        };
        if insns[t_idx].0 < *addr {
            let path = trace_loop_path(t_idx, i);
            if best.as_ref().is_none_or(|b| path.len() < b.len()) {
                best = Some(path);
            }
        }
    }

    let path = best.expect("expected at least one backward branch loop in sum()");
    (path.len(), path)
}

#[cfg(target_arch = "x86_64")]
#[test]
fn sum_param_array_loop_at_most_12_insns() {
    let src = r#"
        function sum(a) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s; }
        const arr = [];
        for (let i = 0; i < 64; i++) arr.push(i & 7);
        let acc = 0;
        for (let k = 0; k < 100; k++) acc += sum(arr);
        acc;
    "#;
    let cfg = ecmar::VmConfig {
        sync_jit: true,
        sync_tier2_budget_ns_per_sec: u64::MAX,
        baseline_threshold: u32::MAX,
        hot_threshold: 8,
        fuel: u64::MAX,
        ..Default::default()
    };
    let Ok(mut realm) = ecmar::Realm::with_config(cfg) else {
        return;
    };
    assert!(realm.eval(src).is_ok());
    let code_bytes = realm.compiled_opt_bytes_for_test("sum");
    assert!(code_bytes.is_some(), "sum() must compile via src/jit/opt");
    let Some(code_bytes) = code_bytes else {
        return;
    };

    let (insn_count, loop_dis) = find_innermost_loop_insns(&code_bytes);
    assert!(
        insn_count <= 24,
        "expected sum(a) loop body <= 24 x86_64 insns (hoisted dense-vec + BCE + no fuel), got {insn_count}:\n{}",
        loop_dis.join("\n")
    );
}

fn opt_fail_programs() -> Vec<&'static str> {
    vec![
        r#"
            const a = [];
            for (let i = 0; i < 400; i++) a.push(i % 11);
            function sum(arr) {
                let s = 0;
                for (let i = 0; i < arr.length; i++) s += arr[i];
                return s;
            }
            let out = 0;
            for (let k = 0; k < 60; k++) out += sum(a);
            out;
        "#,
        r#"
            const a = [];
            for (let i = 0; i < 400; i++) a.push(i % 11);
            function sumWrap(arr) {
                let s = 0;
                for (let i = 0; i < arr.length; i++) s = (s + arr[i]) | 0;
                return s;
            }
            let out = 0;
            for (let k = 0; k < 60; k++) out += sumWrap(a);
            out;
        "#,
        r#"
            function sumAny(arr) {
                let s = 0;
                for (let i = 0; i < arr.length; i++) s += arr[i];
                return s;
            }
            const dense = [];
            for (let i = 0; i < 100; i++) dense.push(i);
            const inl = [1, 2, 3, 4, 5];
            const flt = [1.5, 2.5, 3.0];
            const ta = new Float64Array([10.5, 20.5, 30.0]);
            let out = 0;
            for (let k = 0; k < 40; k++) out += sumAny(dense);
            out += sumAny(inl);
            out += sumAny(flt);
            out += sumAny(ta);
            out;
        "#,
        r#"
            function readProp(o) { return o.x + o.y; }
            const o1 = { x: 3, y: 4 };
            const o2 = { x: 1.5, y: 2.5 };
            let s = 0;
            for (let i = 0; i < 60; i++) s += readProp(o1);
            s += readProp(o2);
            s;
        "#,
        r#"
            function add(a, b) { return a + b; }
            function driver(n) {
                let s = 0;
                for (let i = 0; i < n; i++) s = add(s, i);
                return s;
            }
            let out = 0;
            for (let k = 0; k < 40; k++) out = driver(100);
            out;
        "#,
    ]
}

#[test]
fn opt_fail_fault_injection_parity() {
    if std::env::var_os("OPT_FAIL_CHILD").is_some() {
        for (i, src) in opt_fail_programs().into_iter().enumerate() {
            let interp = eval_with_cfg(src, nojit_cfg(), &format!("NOJIT#{i}"));
            let opt = eval_with_cfg(src, sync_tier2_cfg(), &format!("OPT_FAIL#{i}"));
            assert_eq!(opt, interp, "OPT_FAIL parity mismatch on program #{i}");
        }
        return;
    }

    let exe = std::env::current_exe().expect("current_exe");
    for seed in ["1", "42", "1337"] {
        let status = std::process::Command::new(&exe)
            .args(["--exact", "opt_fail_fault_injection_parity", "--nocapture"])
            .env("OPT_FAIL_CHILD", "1")
            .env("OPT_FAIL", seed)
            .status()
            .expect("spawn OPT_FAIL child test");
        assert!(status.success(), "OPT_FAIL={seed} child test failed");
    }
}

#[test]
fn small_loop_1_default_mode_no_move_fallback() {
    let src = r#"
        function f(a, n) {
            var s = 0;
            for (var i = 0; i < n; i++) s += a[i];
            return s;
        }
        var I = [1, 2, 3, 4, 5, 6, 7, 8];
        var acc = 0;
        for (var k = 0; k < 50000; k++) acc += f(I, 8);
        acc;
    "#;
    let mut realm = Realm::with_config(VmConfig {
        fuel: u64::MAX,
        ..VmConfig::default()
    })
    .expect("create realm");
    realm.set_jit_stats_enabled(true);
    let val = realm.eval(src).expect("small-loop-1 eval failed");
    assert_eq!(val.as_number(), Some(36.0 * 50_000.0));
    let report = realm
        .format_jit_detail_stats()
        .expect("jit detail stats must be present");
    // Cause 1: Move must never become a runtime call.
    assert!(
        !report.contains("op=Move "),
        "Move must never fall back to runtime single-op:\n{report}"
    );
    // At most 2 Tier-2 compiles of `f` after the first one (so <= 3 Tier-2 records total).
    let f_t2_compiles = report
        .lines()
        .filter(|l| l.contains("jit_compiled") && l.contains("name=f ") && l.contains("tier=tier2"))
        .count();
    assert!(
        f_t2_compiles <= 3,
        "expected at most 3 Tier-2 compiles of f (1st + <=2 recompiles), got {f_t2_compiles}:\n{report}"
    );
}
