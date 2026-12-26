//! Stress and soundness tests for incremental minor-GC scanning of `microtasks`
//! and `async_continuations` (Plan 24 B39/B40).

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{EcmaResult, JsValue, Realm};

fn new_verified_realm() -> EcmaResult<Realm> {
    let mut realm = Realm::new()?;
    #[cfg(feature = "gc-verify-edges")]
    realm.set_verify_minor_gc_edges(true);
    Ok(realm)
}

#[test]
fn minor_gc_promise_all_fanout_stress() -> EcmaResult<()> {
    let mut realm = new_verified_realm()?;
    let script = r#"
        globalThis.__b39_result = null;
        async function fetchRecord(id) {
            var header = await Promise.resolve({ id: id, size: (id * 13) & 255 });
            await null;
            return { id: header.id, size: header.size, tag: "r" + (id & 7) };
        }
        async function loadPage(page) {
            var jobs = [];
            for (var i = 0; i < 40; i++) {
                jobs.push(fetchRecord(page * 40 + i));
            }
            var records = await Promise.all(jobs);
            var total = 0;
            for (var j = 0; j < records.length; j++) {
                total = (total + records[j].size + records[j].tag.length + records[j].id) | 0;
            }
            return total;
        }
        async function run() {
            var pages = [];
            for (var p = 0; p < 32; p++) {
                pages.push(loadPage(p));
            }
            var totals = await Promise.all(pages);
            var settled = await Promise.allSettled(totals.map((t, i) =>
                i % 5 === 0 ? Promise.reject(new Error("x" + i)) : Promise.resolve(t)
            ));
            return settled.reduce((s, r) =>
                (s * 7 + (r.status === "fulfilled" ? r.value : r.reason.message.length)) | 0, 0);
        }
        run().then((v) => { globalThis.__b39_result = v; });
    "#;
    realm.eval(script)?;

    // Run repeated minor GCs while 1,280+ fetchRecord continuations and microtasks are queued.
    for round in 0..8 {
        let _ = realm.vm_mut().minor_gc_profile_once();
        if round == 4 {
            let _ = realm.vm_mut().collect_garbage();
        }
    }
    realm.vm_mut().drain_microtasks()?;

    let got = realm.eval("globalThis.__b39_result")?;
    let expected = {
        let mut s: i32 = 0;
        for p in 0..32i32 {
            let mut total: i32 = 0;
            for i in 0..40i32 {
                let id = p * 40 + i;
                let size = (id * 13) & 255;
                total = total.wrapping_add(size).wrapping_add(2).wrapping_add(id);
            }
            let contrib = if p % 5 == 0 {
                format!("x{p}").len() as i32
            } else {
                total
            };
            s = s.wrapping_mul(7).wrapping_add(contrib);
        }
        s
    };
    assert_eq!(got.as_number(), Some(f64::from(expected)));
    assert!(realm.vm_mut().take_unhandled_rejections().is_empty());
    Ok(())
}

#[test]
fn minor_gc_skips_scanned_microtasks_and_continuations() -> EcmaResult<()> {
    let mut realm = new_verified_realm()?;
    realm.eval(
        r#"
        globalThis.__resolvers = [];
        globalThis.__results = [];
        async function worker(id) {
            const local = { id: id, label: "w_" + id };
            const delta = await new Promise((res) => {
                globalThis.__resolvers.push(res);
            });
            globalThis.__results.push(local.id + delta + local.label.length);
        }
        for (let i = 0; i < 1200; i++) {
            worker(i);
        }
        "#,
    )?;

    // First minor GC scans all 1,200 newly suspended continuations and promotes them to Old.
    let first = realm
        .vm_mut()
        .minor_gc_profile_once()
        .expect("minor GC profile");
    // Second minor GC with no new continuations/microtasks must skip the scanned prefix.
    let second = realm
        .vm_mut()
        .minor_gc_profile_once()
        .expect("second minor GC profile");
    assert!(
        second.total_roots < first.total_roots,
        "expected skipped old async roots: first={} second={}",
        first.total_roots,
        second.total_roots
    );

    // Enqueue a fresh wave after the watermark advanced; both waves must survive GC intact.
    realm.eval(
        r#"
        for (let i = 1200; i < 1400; i++) {
            worker(i);
        }
        "#,
    )?;
    let _ = realm.vm_mut().minor_gc_profile_once();
    realm.eval(
        r#"
        for (let i = 0; i < globalThis.__resolvers.length; i++) {
            globalThis.__resolvers[i](i & 7);
        }
        "#,
    )?;
    let _ = realm.vm_mut().minor_gc_profile_once();
    realm.vm_mut().drain_microtasks()?;

    let ok = realm.eval(
        r#"(() => {
            if (globalThis.__results.length !== 1400) return false;
            for (let i = 0; i < 1400; i++) {
                const expected = i + (i & 7) + ("w_" + i).length;
                if (globalThis.__results[i] !== expected) return false;
            }
            return true;
        })()"#,
    )?;
    assert_eq!(ok, JsValue::from_bool(true));
    assert!(realm.vm_mut().take_unhandled_rejections().is_empty());
    Ok(())
}

#[test]
fn minor_gc_interleaved_async_generators_stress() -> EcmaResult<()> {
    let mut realm = new_verified_realm()?;
    realm.eval(
        r#"
        globalThis.__b40_results = [];
        async function* source(n) {
            for (var i = 0; i < n; i++) {
                yield { seq: i, value: (i * 37) & 1023 };
            }
        }
        async function* onlyOdd(input) {
            for await (const item of input) {
                if (item.value & 1) yield item;
            }
        }
        async function* batched(input, size) {
            var batch = [];
            for await (const item of input) {
                batch.push(item);
                if (batch.length === size) {
                    yield batch;
                    batch = [];
                }
            }
            if (batch.length) yield batch;
        }
        async function run(limit) {
            var sum = 0;
            for await (const batch of batched(onlyOdd(source(limit)), 16)) {
                for (const item of batch) {
                    sum = (sum + item.value + item.seq) | 0;
                }
                sum = (sum * 3 + batch.length) | 0;
            }
            for await (const v of [1, Promise.resolve(2), 3, Promise.resolve(4)]) {
                sum = (sum + v) | 0;
            }
            return sum;
        }
        for (var k = 0; k < 6; k++) {
            run(400).then((v) => globalThis.__b40_results.push(v));
        }
        "#,
    )?;

    for round in 0..6 {
        let _ = realm.vm_mut().minor_gc_profile_once();
        if round == 3 {
            let _ = realm.vm_mut().collect_garbage();
        }
    }
    realm.vm_mut().drain_microtasks()?;

    let expected = {
        let mut sum: i32 = 0;
        let mut batch: Vec<(i32, i32)> = Vec::new();
        for i in 0..400i32 {
            let val = (i * 37) & 1023;
            if (val & 1) != 0 {
                batch.push((i, val));
                if batch.len() == 16 {
                    for &(seq, v) in &batch {
                        sum = sum.wrapping_add(v).wrapping_add(seq);
                    }
                    sum = sum.wrapping_mul(3).wrapping_add(batch.len() as i32);
                    batch.clear();
                }
            }
        }
        if !batch.is_empty() {
            for &(seq, v) in &batch {
                sum = sum.wrapping_add(v).wrapping_add(seq);
            }
            sum = sum.wrapping_mul(3).wrapping_add(batch.len() as i32);
        }
        sum.wrapping_add(1 + 2 + 3 + 4)
    };

    let got_len = realm.eval("globalThis.__b40_results.length")?;
    assert_eq!(got_len.as_number(), Some(6.0));
    for idx in 0..6 {
        let v = realm.eval(&format!("globalThis.__b40_results[{idx}]"))?;
        assert_eq!(v.as_number(), Some(f64::from(expected)));
    }
    assert!(realm.vm_mut().take_unhandled_rejections().is_empty());
    Ok(())
}
