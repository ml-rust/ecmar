//! Single-case Test262 execution engine with watchdog, fuel, phase checks, and panic catching.

use std::borrow::Cow;
use std::collections::HashSet;
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::time::{Duration, Instant};

use ecmar::{EcmaError, EvalPhase, JsValue, Realm, VmConfig};

use crate::expectations::{CaseKey, CaseResult, CaseStatus};
use crate::frontmatter::{Frontmatter, NegativeSpec, StrictMode, parse_frontmatter};
use crate::harness::{FsModuleLoader, HarnessCache, install_test262_host};

/// Execution configuration passed to [`run_case`].
#[derive(Debug, Clone)]
pub struct ExecOptions {
    /// Wall-clock timeout per test case in milliseconds (`0` disables the watchdog).
    pub timeout_ms: u64,
    /// Cooperative fuel budget per test case (`0` disables fuel limit if supported).
    pub fuel: u64,
    /// Maximum tracked heap bytes per test case.
    pub max_heap_bytes: usize,
    /// Enables JIT compilation when executing test cases.
    pub jit: bool,
    /// Enables GC stress mode (full GC at every collecting allocation).
    pub gc_stress: bool,
    /// Optional override for baseline/hot JIT threshold.
    pub jit_threshold: Option<u32>,
    /// Test262 feature names treated as unsupported (skipped).
    pub unsupported_features: HashSet<String>,
}

/// Executes a single Test262 file under the given strict mode and options.
pub fn run_case(
    test_root: &Path,
    rel_path: &str,
    mode: StrictMode,
    harness: &mut HarnessCache,
    opts: &ExecOptions,
) -> CaseResult {
    let start = Instant::now();
    let key = CaseKey {
        path: rel_path.to_string(),
        mode,
    };

    let full_path = test_root.join(rel_path);
    let source = match fs::read_to_string(&full_path) {
        Ok(s) => s,
        Err(err) => {
            return make_result(
                key,
                CaseStatus::Fail,
                start,
                Some(format!("read error: {err}")),
            );
        }
    };

    let (fm, body) = match parse_frontmatter(&source) {
        Ok(parsed) => parsed,
        Err(err) => {
            return make_result(
                key,
                CaseStatus::Fail,
                start,
                Some(format!("frontmatter error: {err}")),
            );
        }
    };

    if let Some(reason) = should_skip(&fm, opts) {
        return make_result(key, CaseStatus::Skip, start, Some(reason));
    }

    let panic_result = catch_unwind(AssertUnwindSafe(|| {
        execute_in_realm(&full_path, rel_path, mode, &fm, body, harness, opts)
    }));

    match panic_result {
        Ok((status, detail)) => make_result(key, status, start, detail),
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "unknown panic".to_string()
            };
            make_result(key, CaseStatus::Crash, start, Some(format!("panic: {msg}")))
        }
    }
}

/// Compares `Parser::parse_source_no_preparse` and `Parser::parse_source_syntax_only`
/// on a single Test262 file (accepted vs `SyntaxError`).
pub fn check_parse_modes_case(
    test_root: &Path,
    rel_path: &str,
    mode: StrictMode,
    opts: &ExecOptions,
) -> CaseResult {
    let start = Instant::now();
    let key = CaseKey {
        path: rel_path.to_string(),
        mode,
    };

    if mode == StrictMode::Module {
        return make_result(
            key,
            CaseStatus::Skip,
            start,
            Some("module mode skipped (parse_source_syntax_only is script-only)".to_string()),
        );
    }

    let full_path = test_root.join(rel_path);
    let source = match fs::read_to_string(&full_path) {
        Ok(s) => s,
        Err(err) => {
            return make_result(
                key,
                CaseStatus::Fail,
                start,
                Some(format!("read error: {err}")),
            );
        }
    };

    let (fm, body) = match parse_frontmatter(&source) {
        Ok(parsed) => parsed,
        Err(err) => {
            return make_result(
                key,
                CaseStatus::Fail,
                start,
                Some(format!("frontmatter error: {err}")),
            );
        }
    };

    if let Some(reason) = should_skip(&fm, opts) {
        return make_result(key, CaseStatus::Skip, start, Some(reason));
    }

    let prepared: Cow<'_, str> = match mode {
        StrictMode::Strict => Cow::Owned(format!("\"use strict\";\n{body}")),
        StrictMode::Sloppy => Cow::Borrowed(body),
        StrictMode::Module => {
            return make_result(
                key,
                CaseStatus::Skip,
                start,
                Some("module mode skipped (parse_source_syntax_only is script-only)".to_string()),
            );
        }
    };

    let panic_result = catch_unwind(AssertUnwindSafe(|| {
        let no_preparse = ecmar::parser::Parser::parse_source_no_preparse(&prepared);
        let syntax_only = ecmar::parser::Parser::parse_source_syntax_only(&prepared);
        let np_is_err = no_preparse.is_err();
        let so_is_err = syntax_only.is_err();
        let np_is_syntax = matches!(no_preparse, Err(EcmaError::SyntaxError(_)));
        let so_is_syntax = matches!(syntax_only, Err(EcmaError::SyntaxError(_)));
        if np_is_err == so_is_err && np_is_syntax == so_is_syntax {
            (CaseStatus::Pass, None)
        } else {
            (
                CaseStatus::Fail,
                Some(format!(
                    "parse-mode mismatch: no_preparse={:?}, syntax_only={:?}",
                    no_preparse.as_ref().map(|_| ()),
                    syntax_only.as_ref().map(|_| ()),
                )),
            )
        }
    }));

    match panic_result {
        Ok((status, detail)) => make_result(key, status, start, detail),
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "unknown panic".to_string()
            };
            make_result(key, CaseStatus::Crash, start, Some(format!("panic: {msg}")))
        }
    }
}

fn should_skip(fm: &Frontmatter, opts: &ExecOptions) -> Option<String> {
    if fm.has_flag("canBlockIsTrue") {
        return Some("flag canBlockIsTrue not supported".to_string());
    }
    for feat in &fm.features {
        if opts.unsupported_features.contains(feat.as_str()) {
            return Some(format!("unsupported feature: {feat}"));
        }
    }
    None
}

/// Returns the per-case timeout in milliseconds, applying stress-mode overrides
/// for known deep-chain tests that perform thousands of full GCs under `--gc-stress`.
pub fn effective_timeout_ms(rel_path: &str, opts: &ExecOptions) -> u64 {
    if opts.timeout_ms == 0 {
        return 0;
    }
    if opts.gc_stress {
        match rel_path {
            "staging/sm/regress/regress-1507322-deep-weakmap.js" => {
                return opts.timeout_ms.max(60_000);
            }
            "staging/sm/TypedArray/element-setting-converts-using-ToNumber.js" => {
                return opts.timeout_ms.max(120_000);
            }
            "built-ins/decodeURI/S15.1.3.1_A2.5_T1.js"
            | "built-ins/decodeURIComponent/S15.1.3.2_A2.5_T1.js"
            | "staging/sm/TypedArray/sort_large_countingsort.js"
                if opts.jit =>
            {
                return opts.timeout_ms.max(300_000);
            }
            "built-ins/ArrayBuffer/prototype/sliceToImmutable/argument-coercion.js"
            | "intl402/DateTimeFormat/prototype/formatToParts/compare-to-temporal.js"
            | "staging/sm/TypedArray/sort_sorted.js"
            | "staging/sm/expressions/nullish-coalescing.js"
            | "staging/sm/extensions/recursion.js"
                if opts.jit =>
            {
                return opts.timeout_ms.max(60_000);
            }
            _ => {}
        }
    }
    opts.timeout_ms
}

fn execute_in_realm(
    full_path: &Path,
    rel_path: &str,
    mode: StrictMode,
    fm: &Frontmatter,
    body: &str,
    harness: &mut HarnessCache,
    opts: &ExecOptions,
) -> (CaseStatus, Option<String>) {
    let mut cfg = VmConfig {
        max_heap_bytes: opts.max_heap_bytes,
        fuel: opts.fuel,
        shadow_realm: true,
        gc_stress: opts.gc_stress,
        ..Default::default()
    };
    if opts.gc_stress && rel_path == "staging/sm/regress/regress-1507322-deep-weakmap.js" {
        cfg.gc_stress_interval = 256;
    }

    if opts.jit
        && let Some(threshold) = opts.jit_threshold
    {
        cfg.baseline_threshold = threshold;
        cfg.hot_threshold = threshold;
    }

    let mut realm = match Realm::with_config(cfg) {
        Ok(r) => r,
        Err(err) => return classify_error(&err),
    };

    struct StopGuard {
        cancel: Option<std::sync::mpsc::Sender<()>>,
        join: Option<std::thread::JoinHandle<()>>,
    }
    impl Drop for StopGuard {
        fn drop(&mut self) {
            self.cancel.take();
            if let Some(h) = self.join.take() {
                let _ = h.join();
            }
        }
    }
    let case_timeout_ms = effective_timeout_ms(rel_path, opts);
    let _stop_guard = if case_timeout_ms > 0 {
        let stop_handle = realm.stop_handle();
        let stop_turn = realm.begin_turn();
        let timeout = Duration::from_millis(case_timeout_ms);
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let join = std::thread::spawn(move || {
            if matches!(
                rx.recv_timeout(timeout),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            ) {
                stop_handle.request_stop(stop_turn);
            }
        });
        Some(StopGuard {
            cancel: Some(tx),
            join: Some(join),
        })
    } else {
        None
    };

    realm.set_jit_enabled(opts.jit);

    let parent_dir = full_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| Path::new(".").to_path_buf());
    realm.set_module_loader(Some(Box::new(FsModuleLoader::new(parent_dir))));

    if !fm.is_raw() {
        if let Err(err) = install_test262_host(&mut realm) {
            return classify_setup_error("host install", &err);
        }
        for name in ["sta.js", "assert.js"] {
            let code = match harness.get(name) {
                Ok(c) => c,
                Err(err) => return (CaseStatus::Fail, Some(format!("harness load error: {err}"))),
            };
            if let Err(err) = realm.eval(code) {
                return classify_setup_error(name, &err);
            }
        }
        if fm.is_async() {
            let code = match harness.get("doneprintHandle.js") {
                Ok(c) => c,
                Err(err) => return (CaseStatus::Fail, Some(format!("harness load error: {err}"))),
            };
            if let Err(err) = realm.eval(code) {
                return classify_setup_error("doneprintHandle.js", &err);
            }
        }
        for include in &fm.includes {
            let code = match harness.get(include) {
                Ok(c) => c,
                Err(msg) => return (CaseStatus::Fail, Some(msg)),
            };
            if let Err(err) = realm.eval(code) {
                return classify_setup_error(include, &err);
            }
        }
    }

    let prepared: Cow<'_, str> = match mode {
        StrictMode::Strict => Cow::Owned(format!("\"use strict\";\n{body}")),
        StrictMode::Sloppy | StrictMode::Module => Cow::Borrowed(body),
    };

    let outcome = match mode {
        StrictMode::Module => {
            let url = full_path.to_string_lossy();
            realm.eval_module_with_phase(&url, &prepared)
        }
        StrictMode::Sloppy | StrictMode::Strict => realm.eval_with_phase(&prepared),
    };

    let result = if let Some(neg) = &fm.negative {
        evaluate_negative(neg, fm.is_async(), outcome, &mut realm)
    } else {
        match outcome {
            Ok(_) => {
                if let Err(err) = realm.drain_microtasks() {
                    classify_error(&err)
                } else if fm.is_async() {
                    check_async_done(&mut realm, rel_path)
                } else {
                    (CaseStatus::Pass, None)
                }
            }
            Err((_phase, err)) => classify_error(&err),
        }
    };

    if opts.jit && realm.stats().jit_compile_panics > 0 {
        return (
            CaseStatus::Crash,
            Some("JIT compile panic count > 0".to_string()),
        );
    }

    result
}

fn evaluate_negative(
    neg: &NegativeSpec,
    is_async: bool,
    outcome: Result<JsValue, (EvalPhase, EcmaError)>,
    realm: &mut Realm,
) -> (CaseStatus, Option<String>) {
    let expected_phase = match neg.phase.as_str() {
        "parse" => EvalPhase::Parse,
        "resolution" => EvalPhase::Resolution,
        "runtime" => EvalPhase::Runtime,
        other => {
            return (
                CaseStatus::Fail,
                Some(format!("unknown negative phase: {other}")),
            );
        }
    };

    let (actual_phase, err) = match outcome {
        Ok(_) => {
            if let Err(micro_err) = realm.drain_microtasks() {
                (EvalPhase::Runtime, micro_err)
            } else if is_async && neg.phase == "runtime" {
                if let Ok(err_val) = realm.eval("__ecmar_done_error")
                    && !err_val.is_undefined()
                {
                    let msg = realm.format_value(err_val);
                    if !msg.is_empty() && message_matches_type(&msg, &neg.error_type) {
                        return (CaseStatus::Pass, None);
                    }
                    return (
                        CaseStatus::Fail,
                        Some(format!(
                            "negative error type mismatch: expected {}, got {msg}",
                            neg.error_type
                        )),
                    );
                }
                return (
                    CaseStatus::Fail,
                    Some(format!(
                        "expected {} {} error, but execution succeeded",
                        neg.phase, neg.error_type
                    )),
                );
            } else {
                return (
                    CaseStatus::Fail,
                    Some(format!(
                        "expected {} {} error, but execution succeeded",
                        neg.phase, neg.error_type
                    )),
                );
            }
        }
        Err(pair) => pair,
    };

    match err {
        EcmaError::Timeout | EcmaError::FuelExhausted => {
            return (CaseStatus::Timeout, Some(err.to_string()));
        }
        EcmaError::OutOfMemory => return (CaseStatus::Oom, Some(err.to_string())),
        _ => {}
    }

    if actual_phase != expected_phase {
        return (
            CaseStatus::Fail,
            Some(format!(
                "negative phase mismatch: expected {expected_phase:?}, got {actual_phase:?} ({err})"
            )),
        );
    }

    if error_matches_type(&err, &neg.error_type, realm) {
        (CaseStatus::Pass, None)
    } else {
        (
            CaseStatus::Fail,
            Some(format!(
                "negative error type mismatch: expected {}, got {err}",
                neg.error_type
            )),
        )
    }
}

fn message_matches_type(msg: &str, expected: &str) -> bool {
    let msg = msg.trim();
    msg == expected
        || msg
            .strip_prefix(expected)
            .is_some_and(|rest| rest.starts_with(':') || rest.starts_with(' '))
}

fn error_matches_type(err: &EcmaError, expected: &str, realm: &mut Realm) -> bool {
    let variant_matches = match err {
        EcmaError::SyntaxError(_) => expected == "SyntaxError",
        EcmaError::ReferenceError(_) => expected == "ReferenceError",
        EcmaError::TypeError(_) => expected == "TypeError",
        EcmaError::RangeError(_) => expected == "RangeError",
        EcmaError::Host { name, .. } => name == expected,
        EcmaError::Thrown(msg) => message_matches_type(msg, expected),
        EcmaError::OutOfMemory | EcmaError::FuelExhausted | EcmaError::Timeout => false,
    };
    if variant_matches {
        return true;
    }

    if let Some(exc) = realm.take_pending_exception() {
        if let Ok(name_val) = realm.vm_mut().get_property(exc, "name")
            && !name_val.is_undefined()
            && realm.format_value(name_val) == expected
        {
            return true;
        }
        if let Ok(ctor) = realm.vm_mut().get_property(exc, "constructor")
            && !ctor.is_undefined()
            && !ctor.is_null()
            && let Ok(ctor_name) = realm.vm_mut().get_property(ctor, "name")
            && !ctor_name.is_undefined()
            && realm.format_value(ctor_name) == expected
        {
            return true;
        }
        let formatted = realm.format_value(exc);
        if message_matches_type(&formatted, expected) {
            return true;
        }
    }
    false
}

fn check_async_done(realm: &mut Realm, rel_path: &str) -> (CaseStatus, Option<String>) {
    let called = realm
        .eval("Boolean(__ecmar_done_called)")
        .ok()
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if !called {
        return (
            CaseStatus::Fail,
            Some(format!("async test did not call $DONE: {rel_path}")),
        );
    }

    let err_val = match realm.eval("__ecmar_done_error") {
        Ok(v) => v,
        Err(err) => return classify_error(&err),
    };
    if err_val.is_undefined() {
        (CaseStatus::Pass, None)
    } else {
        (
            CaseStatus::Fail,
            Some(format!(
                "async $DONE error: {}",
                realm.format_value(err_val)
            )),
        )
    }
}

fn classify_setup_error(label: &str, err: &EcmaError) -> (CaseStatus, Option<String>) {
    match err {
        EcmaError::Timeout | EcmaError::FuelExhausted => {
            (CaseStatus::Timeout, Some(format!("{label}: {err}")))
        }
        EcmaError::OutOfMemory => (CaseStatus::Oom, Some(format!("{label}: {err}"))),
        _ => (CaseStatus::Fail, Some(format!("{label}: {err}"))),
    }
}

fn classify_error(err: &EcmaError) -> (CaseStatus, Option<String>) {
    match err {
        EcmaError::Timeout | EcmaError::FuelExhausted => {
            (CaseStatus::Timeout, Some(err.to_string()))
        }
        EcmaError::OutOfMemory => (CaseStatus::Oom, Some(err.to_string())),
        _ => (CaseStatus::Fail, Some(err.to_string())),
    }
}

fn make_result(
    key: CaseKey,
    status: CaseStatus,
    start: Instant,
    detail: Option<String>,
) -> CaseResult {
    CaseResult {
        key,
        status,
        duration_ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
        detail,
    }
}
