//! Plan 09 Item A (Checks 1 & 2): counting-allocator verification for
//! `for-in` and `Object.keys` on cached shapes, plus order/mutation/proxy/dict
//! differential tests across interpreter, default JIT, sync JIT, and Cranelift-only modes.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use ecmar::{EcmaResult, Realm, VmConfig};

struct CountingAlloc;

thread_local! {
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

fn bump_thread_alloc_count() {
    let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
}

fn reset_thread_alloc_count() {
    ALLOC_COUNT.with(|c| c.set(0));
}

fn thread_alloc_count() -> usize {
    ALLOC_COUNT.with(Cell::get)
}

// SAFETY: forwards directly to `System` after incrementing a thread-local counter.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        bump_thread_alloc_count();
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        bump_thread_alloc_count();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn interp_config() -> VmConfig {
    VmConfig {
        hot_threshold: u32::MAX,
        baseline_threshold: u32::MAX,
        jit_loop_free_threshold: u32::MAX,
        max_jit_code_bytes: 0,
        ..VmConfig::default()
    }
}

fn modes() -> [(&'static str, VmConfig); 4] {
    [
        ("interpreter", interp_config()),
        ("default", VmConfig::default()),
        (
            "sync_jit",
            VmConfig {
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "nobase_cranelift",
            VmConfig {
                sync_jit: true,
                hot_threshold: 50,
                baseline_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
    ]
}

fn run_with_config(source: &str, config: VmConfig) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    let value = realm.eval(source)?;
    Ok(realm.format_value(value))
}

fn assert_all_modes(name: &str, source: &str, expected: &str) -> EcmaResult<()> {
    for (mode, config) in modes() {
        let actual = run_with_config(source, config)?;
        assert_eq!(actual, expected, "{name} mismatch in mode {mode}");
    }
    Ok(())
}

/// Check 1: cached-shape `for-in` and `Object.keys` perform 0 Rust heap allocations per key.
#[test]
fn cached_shape_for_in_and_object_keys_zero_alloc_per_key() -> EcmaResult<()> {
    let mut realm = Realm::with_config(interp_config())?;
    realm.eval(
        r#"
        var __obj = {
            k0: 0, k1: 1, k2: 2, k3: 3, k4: 4,
            k5: 5, k6: 6, k7: 7, k8: 8, k9: 9,
            k10: 10, k11: 11, k12: 12, k13: 13, k14: 14,
            k15: 15,
            long_property_key_name_exceeding_inline_cap_1: 16,
            long_property_key_name_exceeding_inline_cap_2: 17,
            "2": 18,
            "0": 19,
        };
        function __benchForIn(o, iters) {
            var count = 0;
            for (var i = 0; i < iters; i++) {
                for (var k in o) {
                    count++;
                }
            }
            return count;
        }
        function __benchObjectKeys(o, iters) {
            var count = 0;
            for (var i = 0; i < iters; i++) {
                count += Object.keys(o).length;
            }
            return count;
        }
        __benchForIn(__obj, 10);
        __benchObjectKeys(__obj, 10);
        "#,
    )?;
    // Warm up slab capacity without background threads.
    let _ = realm.collect_garbage();

    reset_thread_alloc_count();
    let for_in_count = realm.eval("__benchForIn(__obj, 200)")?;
    let for_in_allocs = thread_alloc_count();
    assert_eq!(realm.format_value(for_in_count), "4000");
    // 200 loops * 20 keys = 4,000 keys. Zero per-key allocs: at most ~1 array vec per loop.
    assert!(
        for_in_allocs <= 260,
        "expected 0 per-key Rust heap allocations during cached for-in, got {for_in_allocs} for 4000 keys (200 loops)"
    );

    let _ = realm.collect_garbage();

    reset_thread_alloc_count();
    let keys_count = realm.eval("__benchObjectKeys(__obj, 200)")?;
    let keys_allocs = thread_alloc_count();
    assert_eq!(realm.format_value(keys_count), "4000");
    assert!(
        keys_allocs <= 250,
        "expected 0 per-key Rust heap allocations during cached Object.keys, got {keys_allocs} for 4000 keys (200 calls)"
    );
    Ok(())
}

/// Check 2: key ordering, symbols, mutations during `for-in`, prototype inheritance,
/// shadowing (enumerable & non-enumerable), `Proxy`, and dictionary-mode objects.
#[test]
fn keys_and_forin_order_and_mutations_all_modes() -> EcmaResult<()> {
    // Integer keys ascending first, then insertion order; 4294967295 is a string key, not index.
    assert_all_modes(
        "index_order",
        r#"
        const o = {};
        o["a"] = 1;
        o["10"] = 2;
        o["4294967295"] = 3;
        o["2"] = 4;
        o["b"] = 5;
        o["0"] = 6;
        o["4294967294"] = 7;
        const fi = [];
        for (const k in o) fi.push(k);
        JSON.stringify([Object.keys(o), fi]);
        "#,
        r#"[["0","2","10","4294967294","a","4294967295","b"],["0","2","10","4294967294","a","4294967295","b"]]"#,
    )?;

    // Symbol keys are excluded from both Object.keys and for-in.
    assert_all_modes(
        "symbols_excluded",
        r#"
        const s = Symbol("hidden");
        const o = { a: 1, [s]: 2, b: 3 };
        const fi = [];
        for (const k in o) fi.push(k);
        JSON.stringify([Object.keys(o), fi]);
        "#,
        r#"[["a","b"],["a","b"]]"#,
    )?;

    // Deleted key during for-in MUST NOT appear.
    assert_all_modes(
        "delete_mid_loop",
        r#"
        const o = { a: 1, b: 2, c: 3, d: 4 };
        const fi = [];
        for (const k in o) {
            fi.push(k);
            if (k === "a") delete o.c;
        }
        JSON.stringify(fi);
        "#,
        r#"["a","b","d"]"#,
    )?;

    // Added key during for-in may be omitted (snapshot semantics).
    assert_all_modes(
        "add_mid_loop",
        r#"
        const o = { a: 1, b: 2 };
        const fi = [];
        for (const k in o) {
            fi.push(k);
            if (k === "a") o.c = 3;
        }
        JSON.stringify([fi.includes("a"), fi.includes("b"), o.c]);
        "#,
        r#"[true,true,3]"#,
    )?;

    // Inherited enumerable keys, enumerable shadowing, and non-enumerable shadowing.
    assert_all_modes(
        "inherited_and_shadowed",
        r#"
        const proto = { p1: 1, p2: 2, p3: 3 };
        const obj = Object.create(proto);
        obj.a = 10;
        obj.p1 = 20;
        Object.defineProperty(obj, "p2", { value: 30, enumerable: false });
        const fi = [];
        for (const k in obj) fi.push(k);
        JSON.stringify([Object.keys(obj), fi]);
        "#,
        r#"[["a","p1"],["a","p1","p3"]]"#,
    )?;

    // Proxy ownKeys + getOwnPropertyDescriptor traps.
    assert_all_modes(
        "proxy_traps",
        r#"
        const sym = Symbol("s");
        const target = { a: 1, b: 2, c: 3 };
        Object.defineProperty(target, "b", { value: 2, enumerable: false });
        const proxy = new Proxy(target, {
            ownKeys() {
                return ["c", sym, "b", "a"];
            },
            getOwnPropertyDescriptor(t, p) {
                return Object.getOwnPropertyDescriptor(t, p);
            }
        });
        const fi = [];
        for (const k in proxy) fi.push(k);
        JSON.stringify([Object.keys(proxy), fi]);
        "#,
        r#"[["c","a"],["c","a"]]"#,
    )?;

    // Dictionary-mode object (delete + re-add, and >64 properties).
    assert_all_modes(
        "dict_mode",
        r#"
        const d = { x: 1, y: 2, z: 3 };
        delete d.y;
        d.y = 4;
        d["2"] = 5;
        d["0"] = 6;
        const dfi = [];
        for (const k in d) dfi.push(k);

        const big = {};
        for (let i = 0; i < 80; i++) big["p" + i] = i;
        delete big.p10;
        let bcount = 0;
        for (const k in big) bcount++;
        JSON.stringify([Object.keys(d), dfi, Object.keys(big).length, bcount]);
        "#,
        r#"[["0","2","x","z","y"],["0","2","x","z","y"],79,79]"#,
    )?;

    Ok(())
}
