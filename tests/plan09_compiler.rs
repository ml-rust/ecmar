//! Plan 09 Item C (Check 3): linear scaling for large scopes and nested
//! functions, plus shadowing, TDZ, constant-pool deduplication, and lazy
//! function materialization tests.

use std::time::Instant;

use ecmar::compiler::Compiler;
use ecmar::parser::Parser;
use ecmar::{EcmaResult, Realm, VmConfig};

fn interp_config() -> VmConfig {
    VmConfig {
        hot_threshold: u32::MAX,
        baseline_threshold: u32::MAX,
        jit_loop_free_threshold: u32::MAX,
        max_jit_code_bytes: 0,
        ..VmConfig::default()
    }
}

fn modes() -> [(&'static str, VmConfig); 2] {
    [
        ("interpreter", interp_config()),
        ("default", VmConfig::default()),
    ]
}

fn eval_bool(code: &str, cfg: VmConfig) -> Result<(), String> {
    let mut realm = Realm::with_config(cfg).map_err(|e| format!("realm init failed: {e:?}"))?;
    let val = realm
        .eval(code)
        .map_err(|e| format!("eval failed: {e:?}"))?;
    if val.as_bool() == Some(true) {
        Ok(())
    } else {
        Err(format!("expected true, got {}", realm.format_value(val)))
    }
}

fn build_many_lets_script(n: usize) -> String {
    let mut s = String::with_capacity(n * 24 + 128);
    s.push_str("(function() {\n");
    for i in 0..n {
        s.push_str(&format!("let v{i} = {i};\n"));
    }
    s.push_str(&format!(
        "return v0 + v{} + v{};\n}})()",
        n / 2,
        n.saturating_sub(1)
    ));
    s
}

fn build_many_nested_fns_script(m: usize) -> String {
    let mut s = String::with_capacity(m * 48 + 128);
    s.push_str("(function() {\nlet acc = 0;\n");
    for i in 0..m {
        s.push_str(&format!(
            "function f{i}(x) {{ return (x + {i}) + (function g{i}(y) {{ return y; }})(1); }}\n"
        ));
    }
    s.push_str(&format!(
        "acc = f0(0) + f{}(0) + f{}(0);\nreturn acc;\n}})()",
        m / 2,
        m.saturating_sub(1)
    ));
    s
}

fn build_many_vars_script(n: usize) -> String {
    let mut s = String::with_capacity(n * 24 + 128);
    s.push_str("(function() {\n");
    for i in 0..n {
        s.push_str(&format!("var v{i} = {i};\n"));
    }
    s.push_str(&format!(
        "return v0 + v{} + v{};\n}})()",
        n / 2,
        n.saturating_sub(1)
    ));
    s
}

fn build_many_params_script(n: usize) -> String {
    let mut s = String::with_capacity(n * 8 + 128);
    s.push_str("(function f(");
    for i in 0..n {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&format!("p{i}"));
    }
    s.push_str(&format!(
        ") {{\nreturn (p0 || 0) + (p{} || 0) + (p{} || 0);\n}})(1, 2, 3)",
        n / 2,
        n.saturating_sub(1)
    ));
    s
}

fn build_many_annex_b_fns_script(n: usize) -> String {
    let mut s = String::with_capacity(n * 40 + 128);
    s.push_str("(function() {\n");
    for i in 0..n {
        s.push_str(&format!("{{ function f{i}() {{ return {i}; }} }}\n"));
    }
    s.push_str(&format!(
        "return f0() + f{}() + f{}();\n}})()",
        n / 2,
        n.saturating_sub(1)
    ));
    s
}

fn build_many_class_fields_script(n: usize) -> String {
    let mut s = String::with_capacity(n * 32 + 160);
    s.push_str("(function() {\nclass C {\n");
    for i in 0..n {
        s.push_str(&format!("p{i} = {i};\n#s{i} = {i};\n"));
    }
    s.push_str(&format!(
        "sum() {{ return this.p0 + this.p{} + this.#s{}; }}\n}}\nreturn new C().sum();\n}})()",
        n / 2,
        n.saturating_sub(1)
    ));
    s
}

fn total_work_steps(code: &str) -> Result<usize, String> {
    let (_, parse_steps) = Parser::parse_source_step_count_for_test(code)
        .map_err(|e| format!("parse step count failed: {e:?}"))?;
    let compile_steps = Compiler::compile_source_step_count_for_test(code)
        .map_err(|e| format!("compile step count failed: {e:?}"))?;
    Ok(parse_steps.saturating_add(compile_steps))
}

fn assert_linear_scaling(label: &str, small: &str, large: &str) -> Result<(), String> {
    let small_steps = total_work_steps(small)?;
    let large_steps = total_work_steps(large)?;
    if small_steps == 0 {
        return Err(format!("{label}: expected non-zero small step count"));
    }
    let ratio = large_steps as f64 / small_steps as f64;
    if ratio > 2.5 {
        return Err(format!(
            "{label} scaling looks superlinear: small={small_steps}, large={large_steps}, ratio={ratio:.2}"
        ));
    }
    Ok(())
}

fn timed_eval_number(code: &str) -> Result<(f64, std::time::Duration), String> {
    let mut realm =
        Realm::with_config(interp_config()).map_err(|e| format!("realm init failed: {e:?}"))?;
    let start = Instant::now();
    let val = realm
        .eval(code)
        .map_err(|e| format!("eval failed: {e:?}"))?;
    let elapsed = start.elapsed();
    let num = val
        .as_number()
        .ok_or_else(|| format!("expected number, got {}", realm.format_value(val)))?;
    Ok((num, elapsed))
}

#[test]
fn check3_many_lets_linear_scaling() -> Result<(), String> {
    let small = build_many_lets_script(2_000);
    let large = build_many_lets_script(4_000);

    assert_linear_scaling("many-lets", &small, &large)?;

    let (small_val, _) = timed_eval_number(&small)?;
    let (large_val, _) = timed_eval_number(&large)?;

    if (small_val - (0.0 + 1_000.0 + 1_999.0)).abs() > f64::EPSILON {
        return Err(format!("unexpected small sum: {small_val}"));
    }
    if (large_val - (0.0 + 2_000.0 + 3_999.0)).abs() > f64::EPSILON {
        return Err(format!("unexpected large sum: {large_val}"));
    }
    Ok(())
}

#[test]
fn check3_many_vars_linear_scaling() -> Result<(), String> {
    let small = build_many_vars_script(2_000);
    let large = build_many_vars_script(4_000);

    assert_linear_scaling("many-vars", &small, &large)?;

    let (large_val, _) = timed_eval_number(&large)?;
    if (large_val - (0.0 + 2_000.0 + 3_999.0)).abs() > f64::EPSILON {
        return Err(format!("unexpected large var sum: {large_val}"));
    }
    Ok(())
}

#[test]
fn check3_many_params_linear_scaling() -> Result<(), String> {
    let small = build_many_params_script(2_000);
    let large = build_many_params_script(4_000);

    assert_linear_scaling("many-params", &small, &large)?;

    let (large_val, _) = timed_eval_number(&large)?;
    if (large_val - 1.0).abs() > f64::EPSILON {
        return Err(format!("unexpected large param sum: {large_val}"));
    }
    Ok(())
}

#[test]
fn check3_many_annex_b_fns_linear_scaling() -> Result<(), String> {
    let small = build_many_annex_b_fns_script(2_000);
    let large = build_many_annex_b_fns_script(4_000);

    assert_linear_scaling("many-annex-b-fns", &small, &large)?;

    let (large_val, _) = timed_eval_number(&large)?;
    if (large_val - (0.0 + 2_000.0 + 3_999.0)).abs() > f64::EPSILON {
        return Err(format!("unexpected large annex-b sum: {large_val}"));
    }
    Ok(())
}

#[test]
fn check3_many_class_fields_linear_scaling() -> Result<(), String> {
    let small = build_many_class_fields_script(1_000);
    let large = build_many_class_fields_script(2_000);

    assert_linear_scaling("many-class-fields", &small, &large)?;

    let (large_val, _) = timed_eval_number(&large)?;
    if (large_val - (0.0 + 1_000.0 + 1_999.0)).abs() > f64::EPSILON {
        return Err(format!("unexpected large class-fields sum: {large_val}"));
    }
    Ok(())
}

#[test]
fn check3_many_nested_functions_linear_scaling() -> Result<(), String> {
    let small = build_many_nested_fns_script(400);
    let large = build_many_nested_fns_script(2_000);

    let (small_val, small_dur) = timed_eval_number(&small)?;
    let (large_val, large_dur) = timed_eval_number(&large)?;

    if (small_val - (1.0 + 201.0 + 400.0)).abs() > f64::EPSILON {
        return Err(format!("unexpected small fn sum: {small_val}"));
    }
    if (large_val - (1.0 + 1_001.0 + 2_000.0)).abs() > f64::EPSILON {
        return Err(format!("unexpected large fn sum: {large_val}"));
    }

    // 5x input should stay well below quadratic (25x). Allow headroom for CI jitter.
    let small_us = small_dur.as_micros().max(1) as f64;
    let large_us = large_dur.as_micros().max(1) as f64;
    let ratio = large_us / small_us;
    if ratio > 18.0 {
        return Err(format!(
            "nested-fn scaling looks superlinear: small={small_dur:?}, large={large_dur:?}, ratio={ratio:.2}"
        ));
    }
    Ok(())
}

#[test]
fn shadowing_and_tdz_with_large_scope() -> Result<(), String> {
    let script = r#"
    (function() {
        let a0 = 0, a1 = 1, a2 = 2, a3 = 3, a4 = 4, a5 = 5, a6 = 6, a7 = 7, a8 = 8, a9 = 9;
        const c0 = 10, c1 = 11, c2 = 12;
        var v0 = 100;
        let outerShadow = "outer";

        // Inner block shadowing across >8 names in outer scope.
        let innerOk = false;
        {
            let a0 = 20, a1 = 21, a2 = 22, a3 = 23, a4 = 24, a5 = 25, a6 = 26, a7 = 27, a8 = 28, a9 = 29;
            const outerShadow = "inner";
            let v0 = 200;
            innerOk = (a0 === 20 && a9 === 29 && outerShadow === "inner" && v0 === 200);
        }
        if (!innerOk) return false;
        if (a0 !== 0 || a9 !== 9 || outerShadow !== "outer" || v0 !== 100 || c0 !== 10 || c2 !== 12) {
            return false;
        }

        // TDZ inside a >8-name block scope.
        let tdzLet = false;
        {
            let b0 = 0, b1 = 1, b2 = 2, b3 = 3, b4 = 4, b5 = 5, b6 = 6, b7 = 7, b8 = 8;
            try {
                void target;
            } catch (err) {
                tdzLet = (err instanceof ReferenceError) && (b0 + b8 === 8);
            }
            let target = 42;
            if (target !== 42) return false;
        }
        if (!tdzLet) return false;

        // catch (e) shadowing an outer let e in a >8-name scope.
        let e = "outer-e";
        let catchShadow = "";
        try {
            throw "thrown-e";
        } catch (e) {
            catchShadow = e;
        }
        if (catchShadow !== "thrown-e" || e !== "outer-e") return false;

        // const TDZ check.
        let tdzConst = false;
        {
            let d0 = 0, d1 = 1, d2 = 2, d3 = 3, d4 = 4, d5 = 5, d6 = 6, d7 = 7, d8 = 8;
            try {
                void cTarget;
            } catch (err) {
                tdzConst = (err instanceof ReferenceError) && (d0 + d8 === 8);
            }
            const cTarget = 99;
            if (cTarget !== 99) return false;
        }
        return tdzConst;
    })()
    "#;

    for (name, cfg) in modes() {
        eval_bool(script, cfg).map_err(|e| format!("[{name}] {e}"))?;
    }
    Ok(())
}

#[test]
fn const_pool_dedup_semantics() -> Result<(), String> {
    let script = r#"
    (function() {
        let posZero = 0.0;
        let negZero = -0.0;
        let posZero2 = 0.0;
        let negZero2 = -0.0;
        if (!Object.is(posZero, posZero2)) return false;
        if (!Object.is(negZero, negZero2)) return false;
        if (Object.is(posZero, negZero)) return false;

        let n1 = NaN;
        let n2 = NaN;
        if (!Object.is(n1, n2)) return false;
        if (n1 === n2) return false;

        let s1 = "duplicate-const-key";
        let s2 = "duplicate-const-key";
        if (s1 !== s2) return false;

        let b1 = 123456789012345678901234567890n;
        let b2 = 123456789012345678901234567890n;
        let b3 = -123456789012345678901234567890n;
        if (b1 !== b2 || b1 === b3) return false;

        let i1 = 42;
        let i2 = 42;
        return i1 === i2;
    })()
    "#;

    for (name, cfg) in modes() {
        eval_bool(script, cfg).map_err(|e| format!("[{name}] {e}"))?;
    }
    Ok(())
}

#[test]
fn lazy_function_materialization_and_reinvocation() -> EcmaResult<()> {
    let script = r#"
    (function() {
        function makeCounter(start) {
            let count = start;
            return function inc(step = 1) {
                let s0 = 0, s1 = 1, s2 = 2, s3 = 3, s4 = 4, s5 = 5, s6 = 6, s7 = 7, s8 = 8;
                count += step + (s8 - s7 - 1) + (s0 + s1 + s2 + s3 + s4 + s5 + s6 - 21);
                return count;
            };
        }
        const c1 = makeCounter(10);
        const c2 = makeCounter(100);
        const r1 = c1() + c1(5);
        const r2 = c2(2) + c2(3);
        return r1 === 27 && r2 === 207;
    })()
    "#;

    for (_, cfg) in modes() {
        let mut realm = Realm::with_config(cfg)?;
        let val = realm.eval(script)?;
        assert_eq!(val.as_bool(), Some(true), "got {}", realm.format_value(val));
    }
    Ok(())
}
