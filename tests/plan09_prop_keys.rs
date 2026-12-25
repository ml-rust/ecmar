//! Plan 09 Item B (Check 1): counting-allocator verification for zero-alloc
//! property key handling in `hasOwnProperty`, `Object.hasOwn`, `in`, `obj[i]`,
//! and `Array.prototype.push`, plus edge-case correctness tests across
//! interpreter, default JIT, sync JIT, and Cranelift-only modes.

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

/// Check 1: `hasOwnProperty`, `Object.hasOwn`, `in`, and `obj[i]` with interned strings
/// and integers perform 0 Rust heap allocations per call in steady state.
#[test]
fn has_own_property_in_get_index_zero_alloc() -> EcmaResult<()> {
    let mut realm = Realm::with_config(interp_config())?;
    let setup = r#"
        var o = { alpha: 1, beta: 2, gamma: 3, 0: 10, 7: 70 };
        var k = "beta";
        var miss = "missing";
        var hop = Object.prototype.hasOwnProperty;
        function run(iters) {
            var hits = 0;
            for (var i = 0; i < iters; i++) {
                if (hop.call(o, k)) hits++;
                if (o.hasOwnProperty(k)) hits++;
                if (o.hasOwnProperty(0)) hits++;
                if (Object.hasOwn(o, k)) hits++;
                if (Object.hasOwn(o, 7)) hits++;
                if (k in o) hits++;
                if (7 in o) hits++;
                if (miss in o) hits--;
                hits += o[k];
                hits += o[7];
            }
            return hits;
        }
        run(20);
    "#;
    let _ = realm.eval(setup)?;

    let before = thread_alloc_count();
    let res = realm.eval("run(2000)")?;
    let after = thread_alloc_count();
    let allocs = after.saturating_sub(before);

    assert_eq!(realm.format_value(res), "158000");
    assert!(
        allocs <= 64,
        "expected ~0 Rust heap allocations across 2,000 iterations of hasOwnProperty/hasOwn/in/obj[i], got {allocs}"
    );
    Ok(())
}

/// Check 1: `Array.prototype.push` on an ordinary dense array performs 0 Rust heap
/// allocations per push (apart from backing vector growth when resizing).
#[test]
fn array_push_ordinary_array_zero_alloc_per_push() -> EcmaResult<()> {
    let mut realm = Realm::with_config(interp_config())?;
    let setup = r#"
        var arr = new Array(2500);
        arr.length = 0;
        function runPush(n) {
            for (var i = 0; i < n; i++) {
                arr.push(i);
            }
            return arr.length;
        }
        runPush(10);
    "#;
    let _ = realm.eval(setup)?;

    let before = thread_alloc_count();
    let res = realm.eval("runPush(2000)")?;
    let after = thread_alloc_count();
    let allocs = after.saturating_sub(before);

    assert_eq!(realm.format_value(res), "2010");
    assert!(
        allocs <= 64,
        "expected ~0 Rust heap allocations across 2,000 pushes within capacity, got {allocs}"
    );
    Ok(())
}

#[test]
fn property_keys_edge_cases_all_modes() -> EcmaResult<()> {
    let src = r#"
        var sym = Symbol("k");
        var symMiss = Symbol("k");
        var o = { 0: "zero", 42: "fortytwo", "-1": "neg", "1.5": "frac", "true": "t", "null": "n", "undefined": "u" };
        o[sym] = "symval";
        var withToString = { toString: function () { return "42"; } };
        var withValueOf = { toString: {}, valueOf: function () { return 0; } };
        var withToPrim = {};
        withToPrim[Symbol.toPrimitive] = function (hint) { return hint === "string" ? "-1" : 0; };
        var results = [
            o.hasOwnProperty(0),
            o.hasOwnProperty("0"),
            o.hasOwnProperty(-1),
            o.hasOwnProperty(1.5),
            o.hasOwnProperty(true),
            o.hasOwnProperty(null),
            o.hasOwnProperty(undefined),
            o.hasOwnProperty(sym),
            o.hasOwnProperty(symMiss),
            o.hasOwnProperty(withToString),
            o.hasOwnProperty(withValueOf),
            o.hasOwnProperty(withToPrim),
            Object.hasOwn(o, 42),
            Object.hasOwn(o, -1),
            Object.hasOwn(o, sym),
            Object.hasOwn(o, symMiss),
            Object.hasOwn("abc", 0),
            Object.hasOwn("abc", 3),
            Object.hasOwn("abc", "length"),
            0 in o,
            -1 in o,
            1.5 in o,
            sym in o,
            symMiss in o,
            "never_seen_key_xyz" in o,
            o[0],
            o[-1],
            o[1.5],
            o[sym],
            o[withToString],
        ];
        results.join(",");
    "#;
    assert_all_modes(
        "property_keys_edge_cases",
        src,
        "true,true,true,true,true,true,true,true,false,true,true,true,true,true,true,false,true,false,true,true,true,true,true,false,false,zero,neg,frac,symval,fortytwo",
    )
}

#[test]
fn proxy_and_array_push_edge_cases_all_modes() -> EcmaResult<()> {
    let src = r#"
        var seen = [];
        var p = new Proxy({ a: 1 }, {
            getOwnPropertyDescriptor: function (t, k) {
                seen.push("gopd:" + String(k));
                return k === "virt" ? { value: 1, configurable: true } : Object.getOwnPropertyDescriptor(t, k);
            },
            has: function (t, k) {
                seen.push("has:" + String(k));
                return k === "virt" || (k in t);
            }
        });
        var pRes = [
            Object.hasOwn(p, "virt"),
            p.hasOwnProperty(7),
            7 in p,
            "virt" in p
        ];

        // Frozen array push throws TypeError
        var fa = Object.freeze([1, 2]);
        var frozenThrew = false;
        try { fa.push(3); } catch (e) { frozenThrew = e instanceof TypeError; }

        // Generic array-like push
        var like = { length: 1, 0: "a" };
        var newLen = Array.prototype.push.call(like, "b", "c");

        // Array.prototype indexed setter
        var setterCount = 0;
        var setterVal = -1;
        var arr = [];
        Object.defineProperty(Array.prototype, 0, {
            configurable: true,
            set: function (v) { setterCount++; setterVal = v; },
            get: function () { return undefined; }
        });
        try {
            arr.push(99);
        } finally {
            delete Array.prototype[0];
        }

        [
            pRes.join(","),
            seen.join("|"),
            frozenThrew,
            newLen,
            like[0],
            like[1],
            like[2],
            like.length,
            setterCount + ":" + setterVal
        ].join(";");
    "#;
    assert_all_modes(
        "proxy_and_array_push_edge_cases",
        src,
        "true,false,false,true;gopd:virt|gopd:7|has:7|has:virt;true;3;a;b;c;3;1:99",
    )
}
