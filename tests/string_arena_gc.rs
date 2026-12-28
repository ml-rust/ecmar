//! Plan 37 Part A integration tests for arena-backed strings, ropes, parts, and GC safety.

use ecmar::{EcmaResult, JsValue, Realm, VmConfig};

fn new_realm() -> EcmaResult<Realm> {
    let mut realm = Realm::new()?;
    #[cfg(feature = "gc-verify-edges")]
    realm.set_verify_minor_gc_edges(true);
    Ok(realm)
}

fn new_large_realm() -> EcmaResult<Realm> {
    let mut realm = Realm::with_config(VmConfig {
        max_heap_bytes: 96 * 1024 * 1024,
        ..VmConfig::default()
    })?;
    #[cfg(feature = "gc-verify-edges")]
    realm.set_verify_minor_gc_edges(true);
    Ok(realm)
}

#[test]
fn left_leaning_rope_million_parts_gc_flatten_and_index() -> EcmaResult<()> {
    let mut realm = new_large_realm()?;
    let script = r#"(() => {
        let s = "";
        for (let i = 0; i < 1000000; i++) {
            s = s + "a";
        }
        globalThis.__left_rope = s;
        return s.length;
    })()"#;
    let len = realm.eval(script)?;
    assert_eq!(len, JsValue::from_int(1_000_000));

    // Mark the unflattened left-leaning rope iteratively without overflowing the stack.
    let _ = realm.collect_garbage();

    let checked = realm.eval(
        r#"(() => {
            const s = globalThis.__left_rope;
            if (s.length !== 1000000) return false;
            if (s[0] !== "a" || s[500000] !== "a" || s[999999] !== "a") return false;
            if (s.slice(999995) !== "aaaaa") return false;
            if (s.charCodeAt(123456) !== 97) return false;
            return true;
        })()"#,
    )?;
    assert_eq!(checked, JsValue::from_bool(true));
    Ok(())
}

#[test]
fn right_leaning_rope_million_parts_gc_flatten_and_index() -> EcmaResult<()> {
    let mut realm = new_large_realm()?;
    let script = r#"(() => {
        let s = "";
        for (let i = 0; i < 1000000; i++) {
            s = "a" + s;
        }
        globalThis.__right_rope = s;
        return s.length;
    })()"#;
    let len = realm.eval(script)?;
    assert_eq!(len, JsValue::from_int(1_000_000));

    // Mark the unflattened right-leaning rope iteratively without overflowing the stack.
    let _ = realm.collect_garbage();

    let checked = realm.eval(
        r#"(() => {
            const s = globalThis.__right_rope;
            if (s.length !== 1000000) return false;
            if (s[0] !== "a" || s[500000] !== "a" || s[999999] !== "a") return false;
            if (s.slice(0, 5) !== "aaaaa") return false;
            if (s.charCodeAt(876543) !== 97) return false;
            return true;
        })()"#,
    )?;
    assert_eq!(checked, JsValue::from_bool(true));
    Ok(())
}

#[test]
fn mixed_encoding_surrogate_pair_joining_and_nested_parts() -> EcmaResult<()> {
    let mut realm = new_realm()?;
    let ok = realm.eval(
        r#"(() => {
            // ASCII joined with multi-byte UTF-8.
            const utf8 = "hello_" + "éàü_" + "日本語_" + "world";
            if (utf8.length !== 19) return false;
            if (utf8[6] !== "é" || utf8[10] !== "日" || utf8.slice(10, 13) !== "日本語") {
                return false;
            }

            // ASCII joined with lone surrogate (UTF-16).
            const withLone = "prefix_" + "\uD83D" + "_suffix";
            if (withLone.length !== 15) return false;
            if (withLone.charCodeAt(7) !== 0xD83D) return false;
            if (withLone.slice(7, 8).charCodeAt(0) !== 0xD83D) return false;

            // Lone surrogate pair joining into a valid astral code point (U+1F600).
            const hi = "\uD83D";
            const lo = "\uDE00";
            const joined = hi + lo;
            if (joined.length !== 2) return false;
            if (joined !== "\u{1F600}") return false;
            if (joined.codePointAt(0) !== 0x1F600) return false;
            if (joined.charCodeAt(0) !== 0xD83D || joined.charCodeAt(1) !== 0xDE00) return false;

            // Same pair across a longer rope.
            const padded = "0123456789abcdef_" + hi + lo + "_fedcba9876543210";
            if (padded.slice(17, 19) !== "\u{1F600}") return false;
            if (padded.codePointAt(17) !== 0x1F600) return false;

            // Parts of parts of rope and flat strings.
            const base = "abcdefghijklmnopqrstuvwxyz" + "0123456789" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
            const p1 = base.slice(5, 55);
            const p2 = p1.slice(10, 40);
            const p3 = p2.slice(5, 25);
            if (p3 !== "uvwxyz0123456789ABCD") return false;
            if (p3[0] !== "u" || p3[p3.length - 1] !== "D") return false;

            // Repeated equality on joined strings (flattens in place once).
            const lhs = "abc_def_ghi_" + "jkl_mno_pqr_" + "stu_vwx";
            const rhs = "abc_def_ghi_jkl_mno_pqr_stu_vwx";
            for (let i = 0; i < 64; i++) {
                if (lhs !== rhs) return false;
                if (lhs[12] !== "j") return false;
            }
            return true;
        })()"#,
    )?;
    assert_eq!(ok, JsValue::from_bool(true));
    Ok(())
}

#[test]
fn strings_alive_only_through_rope_or_part_survive_gc_pressure() -> EcmaResult<()> {
    let mut realm = new_realm()?;
    realm.eval(
        r#"(() => {
            function makeRope() {
                const a = "alpha_payload_" + "0123456789abcdef";
                const b = "_middle_" + "éééééééé";
                const c = "_tail_" + "\uD83D" + "\uDE00";
                return (a + b) + c;
            }
            function makeNestedPart() {
                const big = "HEAD_" + "x".repeat(400) + "_MARKER_SEGMENT_" + "y".repeat(400) + "_TAIL";
                const p1 = big.slice(400, 430);
                const p2 = p1.slice(5, 21);
                return p2;
            }
            globalThis.__keep_rope = makeRope();
            globalThis.__keep_part = makeNestedPart();
            // Allocate garbage to force nursery churn and GC cycles while only rope/part are rooted.
            for (let i = 0; i < 200; i++) {
                const trash = [];
                for (let j = 0; j < 64; j++) {
                    trash.push("junk_" + i + "_" + j + "_" + "z".repeat(20));
                }
            }
        })()"#,
    )?;

    for _ in 0..5 {
        let _ = realm.collect_garbage();
    }

    let ok = realm.eval(
        r#"(() => {
            const expectedRope = "alpha_payload_0123456789abcdef_middle_éééééééé_tail_\u{1F600}";
            if (globalThis.__keep_rope !== expectedRope) return false;
            if (globalThis.__keep_part !== "_MARKER_SEGMENT_") return false;
            return true;
        })()"#,
    )?;
    assert_eq!(ok, JsValue::from_bool(true));
    Ok(())
}

#[test]
fn ten_million_short_strings_bounded_under_default_16mib_limit() -> EcmaResult<()> {
    let config = VmConfig::default();
    assert_eq!(config.max_heap_bytes, 16 * 1024 * 1024);
    let mut realm = Realm::with_config(config)?;
    let ok = realm.eval(
        r#"(() => {
            let checksum = 0;
            for (let i = 0; i < 10000000; i++) {
                const s = "k" + (i & 1023) + "v";
                checksum = (checksum + s.charCodeAt(0) + s.length) | 0;
            }
            return checksum !== 0;
        })()"#,
    )?;
    assert_eq!(ok, JsValue::from_bool(true));
    let _ = realm.collect_garbage();
    let stats = realm.stats();
    assert!(
        stats.gc_runs > 0,
        "expected GC to reclaim short strings during 10M loop"
    );
    Ok(())
}
