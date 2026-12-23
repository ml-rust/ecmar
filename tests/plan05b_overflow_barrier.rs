//! Regression tests for Plan 05b: JIT write barriers on overflow property cells.
//!
//! When an old object holds a property in its overflow `KIND_SLOTS` cell (slot >= 4),
//! a minor GC only scans remembered old cells. The optimising JIT (Cranelift) must
//! execute the write barrier on the overflow cell itself, not on the owner object.

#![cfg(feature = "jit")]

use ecmar::{EcmaResult, Realm, VmConfig};

/// Builds a sync-JIT realm running Cranelift directly (baseline tier disabled)
/// so native compile stats prove the optimising tier compiled the setter.
fn cranelift_sync_realm() -> EcmaResult<Realm> {
    Realm::with_config(VmConfig {
        sync_jit: true,
        sync_tier2_budget_ns_per_sec: u64::MAX,
        baseline_threshold: u32::MAX,
        hot_threshold: 10,
        jit_loop_free_threshold: 20,
        ..VmConfig::default()
    })
}

/// Shared harness that:
/// 1. Executes `setup_js` (defines constructor/class, allocates 200 owners in `objs`,
///    defines `get` and `churn`, and promotes `objs` into the old generation).
/// 2. Records `native_jit_compilations`, then runs `warmup_set_js` (defines/invokes the
///    setter repeatedly) and asserts that Cranelift compiled the setter.
/// 3. Records `minor_gc_runs`, runs rounds of storing fresh young objects into `objs`
///    followed by young allocation churn to trigger minor GCs, asserts at least one
///    minor GC ran, and verifies every owner still reads back its exact `{ id, round }`.
fn assert_write_barrier_survives_minor_gc(
    label: &str,
    setup_js: &str,
    warmup_set_js: &str,
    store_round_js: &str,
) -> EcmaResult<()> {
    let mut realm = cranelift_sync_realm()?;
    realm.set_verify_minor_gc_edges(true);

    realm.eval(setup_js)?;

    let compiles_before = realm.stats().native_jit_compilations;
    realm.eval(warmup_set_js)?;
    let compiles_after = realm.stats().native_jit_compilations;
    assert!(
        compiles_after > compiles_before,
        "{label}: expected Cranelift to compile the setter (native_jit_compilations stayed at {compiles_before})"
    );

    let minor_before = realm.vm().heap.minor_gc_runs();
    let check_js = format!(
        r#"
        let badRound = -1;
        let badCount = 0;
        for (let round = 0; round < 40; round++) {{
            {store_round_js}
            churn(30000);
            for (let i = 0; i < objs.length; i++) {{
                const v = get(objs[i]);
                if (v === null || typeof v !== "object" || v.id !== i || v.round !== round) {{
                    badCount++;
                }}
            }}
            if (badCount > 0) {{
                badRound = round;
                break;
            }}
        }}
        badRound === -1 ? 0 : badCount;
        "#
    );
    let bad_count = realm.eval(&check_js)?;
    let minor_after = realm.vm().heap.minor_gc_runs();

    assert!(
        minor_after > minor_before,
        "{label}: expected at least one minor GC between store and read (minor_gc_runs stayed at {minor_before})"
    );
    assert_eq!(
        bad_count.as_number(),
        Some(0.0),
        "{label}: live young objects stored in old owners were lost across minor GC"
    );
    Ok(())
}

#[test]
fn inline_slot_write_barrier_survives_minor_gc() -> EcmaResult<()> {
    assert_write_barrier_survives_minor_gc(
        "inline",
        r#"
        function Holder() {
            this.p0 = 0;
            this.p1 = 1;
            this.p2 = 2;
            this.p3 = null;
            this.p4 = 4;
            this.p5 = 5;
            this.p6 = null;
        }
        const objs = [];
        for (let i = 0; i < 200; i++) objs.push(new Holder());
        const get = (o) => o.p3;
        let sink = null;
        function churn(n) {
            for (let i = 0; i < n; i++) sink = { x: i, y: [i], z: { i } };
        }
        // Promote `objs` into the old generation.
        churn(30000);
        "#,
        r#"
        function setInline(o, v) { o.p3 = v; }
        for (let k = 0; k < 20; k++) {
            for (let i = 0; i < objs.length; i++) setInline(objs[i], { id: i, round: -1 });
        }
        "#,
        r#"
        for (let i = 0; i < objs.length; i++) setInline(objs[i], { id: i, round });
        "#,
    )
}

#[test]
fn overflow_slot_write_barrier_survives_minor_gc() -> EcmaResult<()> {
    assert_write_barrier_survives_minor_gc(
        "overflow",
        r#"
        function Holder() {
            this.p0 = 0;
            this.p1 = 1;
            this.p2 = 2;
            this.p3 = 3;
            this.p4 = 4;
            this.p5 = null;
            this.p6 = 6;
        }
        const objs = [];
        for (let i = 0; i < 200; i++) objs.push(new Holder());
        const get = (o) => o.p5;
        let sink = null;
        function churn(n) {
            for (let i = 0; i < n; i++) sink = { x: i, y: [i], z: { i } };
        }
        // Promote `objs` and their overflow `KIND_SLOTS` cells into the old generation.
        churn(30000);
        "#,
        r#"
        function setOverflow(o, v) { o.p5 = v; }
        for (let k = 0; k < 20; k++) {
            for (let i = 0; i < objs.length; i++) setOverflow(objs[i], { id: i, round: -1 });
        }
        "#,
        r#"
        for (let i = 0; i < objs.length; i++) setOverflow(objs[i], { id: i, round });
        "#,
    )
}

#[test]
fn private_overflow_field_write_barrier_survives_minor_gc() -> EcmaResult<()> {
    assert_write_barrier_survives_minor_gc(
        "private",
        r#"
        class Priv {
            #p0 = 0;
            #p1 = 1;
            #p2 = 2;
            #p3 = 3;
            #p4 = 4;
            #p5 = null;
            set(v) { this.#p5 = v; }
            get() { return this.#p5; }
        }
        const objs = [];
        for (let i = 0; i < 200; i++) objs.push(new Priv());
        const get = (o) => o.get();
        let sink = null;
        function churn(n) {
            for (let i = 0; i < n; i++) sink = { x: i, y: [i], z: { i } };
        }
        // Promote `objs` and their overflow `KIND_SLOTS` cells into the old generation.
        churn(30000);
        "#,
        r#"
        for (let k = 0; k < 20; k++) {
            for (let i = 0; i < objs.length; i++) objs[i].set({ id: i, round: -1 });
        }
        "#,
        r#"
        for (let i = 0; i < objs.length; i++) objs[i].set({ id: i, round });
        "#,
    )
}

#[test]
fn many_properties_overflow_write_barrier_survives_minor_gc() -> EcmaResult<()> {
    assert_write_barrier_survives_minor_gc(
        "many_properties",
        r#"
        function Wide() {
            this.p0 = 0;
            this.p1 = 1;
            this.p2 = 2;
            this.p3 = 3;
            this.p4 = 4;
            this.p5 = 5;
            this.p6 = 6;
            this.p7 = 7;
            this.p8 = 8;
            this.p9 = 9;
            this.p10 = null;
            this.p11 = 11;
        }
        const objs = [];
        for (let i = 0; i < 200; i++) objs.push(new Wide());
        const get = (o) => o.p10;
        let sink = null;
        function churn(n) {
            for (let i = 0; i < n; i++) sink = { x: i, y: [i], z: { i } };
        }
        // Promote `objs` and their grown overflow `KIND_SLOTS` cells into the old generation.
        churn(30000);
        "#,
        r#"
        function setWide(o, v) { o.p10 = v; }
        for (let k = 0; k < 20; k++) {
            for (let i = 0; i < objs.length; i++) setWide(objs[i], { id: i, round: -1 });
        }
        "#,
        r#"
        for (let i = 0; i < objs.length; i++) setWide(objs[i], { id: i, round });
        "#,
    )
}
