//! Regression tests ensuring call-path allocations trigger GC instead of OOM.

use ecmar::{EcmaResult, Realm, VmConfig};

const SMALL_HEAP_BYTES: usize = 4 * 1024 * 1024;

#[derive(Clone, Copy)]
enum Mode {
    NoJit,
    #[cfg(feature = "jit")]
    Jit,
    #[cfg(feature = "jit")]
    SyncJit,
}

fn eval_with_mode(mode: Mode, src: &str) -> EcmaResult<f64> {
    let config = match mode {
        Mode::NoJit => VmConfig {
            fuel: u64::MAX,
            max_heap_bytes: SMALL_HEAP_BYTES,
            ..VmConfig::default()
        },
        #[cfg(feature = "jit")]
        Mode::Jit => VmConfig {
            fuel: u64::MAX,
            max_heap_bytes: SMALL_HEAP_BYTES,
            sync_jit: false,
            ..VmConfig::default()
        },
        #[cfg(feature = "jit")]
        Mode::SyncJit => VmConfig {
            fuel: u64::MAX,
            max_heap_bytes: SMALL_HEAP_BYTES,
            sync_jit: true,
            ..VmConfig::default()
        },
    };
    let mut realm = Realm::with_config(config)?;
    if matches!(mode, Mode::NoJit) {
        realm.set_jit_enabled(false);
    }
    let val = realm.eval(src)?;
    Ok(val.as_number().unwrap_or(f64::NAN))
}

fn assert_all_modes(src: &str, expected: f64) -> EcmaResult<()> {
    assert_eq!(eval_with_mode(Mode::NoJit, src)?, expected, "no-jit");
    #[cfg(feature = "jit")]
    {
        assert_eq!(eval_with_mode(Mode::Jit, src)?, expected, "jit");
        assert_eq!(eval_with_mode(Mode::SyncJit, src)?, expected, "sync-jit");
    }
    Ok(())
}

#[test]
fn rest_param_loop_does_not_oom() -> EcmaResult<()> {
    // 2M iterations * empty rest array far exceeds 4 MiB without GC.
    let src = r#"
        function g(a, ...r) { return a + r.length; }
        let s = 0;
        for (let i = 0; i < 2000000; i++) s = (s + g(i)) | 0;
        s;
    "#;
    let mut expected: i32 = 0;
    for i in 0..2_000_000i32 {
        expected = expected.wrapping_add(i);
    }
    assert_all_modes(src, expected as f64)
}

#[test]
fn nonempty_rest_param_loop_does_not_oom() -> EcmaResult<()> {
    let src = r#"
        function g(a, ...r) { return a + r.length + r[0]; }
        let s = 0;
        for (let i = 0; i < 500000; i++) s = (s + g(i, 1, 2)) | 0;
        s;
    "#;
    let mut expected: i32 = 0;
    for i in 0..500_000i32 {
        expected = expected.wrapping_add(i.wrapping_add(3));
    }
    assert_all_modes(src, expected as f64)
}

#[test]
fn arguments_length_loop_does_not_oom() -> EcmaResult<()> {
    let src = r#"
        function g(a) { return a + arguments.length; }
        let s = 0;
        for (let i = 0; i < 200000; i++) s = (s + g(i, 1)) | 0;
        s;
    "#;
    let mut expected: i32 = 0;
    for i in 0..200_000i32 {
        expected = expected.wrapping_add(i.wrapping_add(2));
    }
    assert_all_modes(src, expected as f64)
}

#[test]
fn object_rest_loop_does_not_oom() -> EcmaResult<()> {
    let src = r#"
        const obj = { a: 1, b: 2, c: 3 };
        let s = 0;
        for (let i = 0; i < 200000; i++) {
            const { a, ...r } = obj;
            s = (s + a + r.b + r.c) | 0;
        }
        s;
    "#;
    assert_all_modes(src, (200_000 * 6) as f64)
}

#[test]
fn array_spread_loop_does_not_oom() -> EcmaResult<()> {
    let src = r#"
        let s = 0;
        for (let i = 0; i < 200000; i++) {
            const arr = [...'ab'];
            s = (s + arr.length) | 0;
        }
        s;
    "#;
    assert_all_modes(src, (200_000 * 2) as f64)
}

#[test]
fn bound_fn_call_loop_does_not_oom() -> EcmaResult<()> {
    let src = r#"
        function add(a, b, c) { return a + b + c; }
        const f = add.bind(null, 1);
        let s = 0;
        for (let i = 0; i < 500000; i++) s = (s + f(i, 2)) | 0;
        s;
    "#;
    let mut expected: i32 = 0;
    for i in 0..500_000i32 {
        expected = expected.wrapping_add(i.wrapping_add(3));
    }
    assert_all_modes(src, expected as f64)
}

#[test]
fn closure_context_loop_does_not_oom() -> EcmaResult<()> {
    let src = r#"
        function make(x) {
            let y = x + 1;
            return () => y;
        }
        let s = 0;
        for (let i = 0; i < 200000; i++) s = (s + make(i)()) | 0;
        s;
    "#;
    let mut expected: i32 = 0;
    for i in 0..200_000i32 {
        expected = expected.wrapping_add(i.wrapping_add(1));
    }
    assert_all_modes(src, expected as f64)
}
