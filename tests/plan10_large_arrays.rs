//! Integration tests for Plan 10 item E (large dense arrays, sparse threshold, and bag promotion).

use ecmar::{EcmaError, EcmaResult, Realm, VmConfig};

fn run_with_config(source: &str, config: VmConfig) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    let value = realm.eval(source)?;
    Ok(realm.format_value(value))
}

fn modes() -> [(&'static str, VmConfig); 4] {
    [
        (
            "hot_50",
            VmConfig {
                hot_threshold: 50,
                ..VmConfig::default()
            },
        ),
        (
            "hot_50_sync",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "nojit",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
        ),
        (
            "nobase_sync_hot_50",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                baseline_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
    ]
}

fn assert_all_modes(source: &str, expected: &str) -> EcmaResult<()> {
    for (name, config) in modes() {
        let actual = run_with_config(source, config)?;
        if actual != expected {
            return Err(EcmaError::TypeError(format!(
                "mode {name}: expected {expected:?}, got {actual:?}"
            )));
        }
    }
    Ok(())
}

#[test]
fn filled_large_array_for_of_and_indexed_sum() -> EcmaResult<()> {
    let src = r#"
        function run() {
            const a = new Array(100000).fill(1);
            let s1 = 0;
            for (const x of a) s1 += x;
            let s2 = 0;
            for (let i = 0; i < a.length; i++) s2 += a[i];
            return a.length + "," + s1 + "," + s2;
        }
        run();
    "#;
    assert_all_modes(src, "100000,100000,100000")
}

#[test]
fn sequential_large_array_writes_stay_exact() -> EcmaResult<()> {
    let src = r#"
        const a = [];
        for (let i = 0; i < 100000; i++) a[i] = i;
        let sa = 0;
        for (const x of a) sa += x;

        const b = new Array(100000);
        for (let i = 0; i < 100000; i++) b[i] = i;
        let sb = 0;
        for (let i = 0; i < b.length; i++) sb += b[i];

        a.length + "," + sa + "," + b.length + "," + sb;
    "#;
    assert_all_modes(src, "100000,4999950000,100000,4999950000")
}

#[test]
fn huge_empty_array_and_truly_sparse_array_do_not_oom() -> EcmaResult<()> {
    let src = r#"
        const huge = new Array(1000000000);
        const s = [];
        s[500000] = 7;
        [
            huge.length,
            0 in huge,
            huge[0] === undefined,
            s.length,
            0 in s,
            500000 in s,
            s[500000],
        ].join(",");
    "#;
    assert_all_modes(src, "1000000000,false,true,500001,false,true,7")
}

#[test]
fn sparse_array_filling_past_threshold_preserves_values_and_holes() -> EcmaResult<()> {
    let src = r#"
        const s = [];
        s[100000] = 7;
        for (let i = 0; i < 13000; i++) s[i] = i;
        let low = 0;
        for (let i = 0; i < 13000; i++) low += s[i];

        const t = [];
        for (let i = 0; i < 16000; i++) t[100000 + i] = i;
        let high = 0;
        for (let i = 0; i < 16000; i++) high += t[100000 + i];

        [
            s.length,
            low,
            s[100000],
            50000 in s,
            t.length,
            high,
            0 in t,
            100000 in t,
            115999 in t,
        ].join(",");
    "#;
    assert_all_modes(
        src,
        "100001,84493500,7,false,116000,127992000,false,true,true",
    )
}

#[test]
fn large_array_length_zero_and_shrink_during_loop() -> EcmaResult<()> {
    let src = r#"
        const a = new Array(100000).fill(2);
        let seen = 0;
        let sum = 0;
        for (const x of a) {
            sum += x;
            seen++;
            if (seen === 100) a.length = 0;
        }

        const b = new Array(150000).fill(3);
        b.length = 100000;
        let bsum = 0;
        for (let i = 0; i < b.length; i++) bsum += b[i];

        [seen, sum, a.length, b.length, bsum].join(",");
    "#;
    assert_all_modes(src, "100,200,0,100000,300000")
}

#[test]
fn sparse_array_fill_preserves_non_default_index_descriptor() -> EcmaResult<()> {
    let src = r#"
        const a = new Array(80000);
        Object.defineProperty(a, 5, { value: 99, writable: false, enumerable: true, configurable: false });
        let threw = false;
        try {
            a.fill(1);
        } catch (e) {
            threw = e instanceof TypeError;
        }
        [threw, a[0], a[5], a.length].join(",");
    "#;
    assert_all_modes(src, "true,1,99,80000")
}
