//! Regression tests for Plan 07 §7: `instance_protos` must not keep dead
//! custom-prototype cycles alive across full GC, and minor GC must keep young
//! prototypes written onto old keys alive.

use ecmar::{EcmaResult, JsValue, Realm};

fn new_verified_realm(jit_enabled: bool) -> EcmaResult<Realm> {
    let mut realm = Realm::new()?;
    realm.set_jit_enabled(jit_enabled);
    #[cfg(feature = "gc-verify-edges")]
    realm.set_verify_minor_gc_edges(true);
    Ok(realm)
}

fn run_proto_table_leak_cases(jit_enabled: bool) -> EcmaResult<()> {
    let mut realm = new_verified_realm(jit_enabled)?;
    let setup = r#"
        const cases = {
            "plain closure cycle": () => { const big = { n: 1 }; const f = () => [big, f]; big.f = f; return big; },
            "class extends class": () => { const big = { n: 1 }; class A { m() { return big; } } class B extends A {} big.b = B; return big; },
            "class extends Map": () => { const big = { n: 1 }; class M extends Map { m() { return big; } } big.b = new M(); return big; },
            "class extends Array": () => { const big = { n: 1 }; class M extends Array { m() { return big; } } big.b = new M(); return big; },
            "class extends Promise": () => { const big = { n: 1 }; class M extends Promise { m() { return big; } } big.b = new M(() => {}); return big; },
            "setPrototypeOf function": () => { const big = { n: 1 }; const p = () => big; big.f = Object.setPrototypeOf(function () {}, p); return big; },
            "setPrototypeOf object": () => { const big = { n: 1 }; const p = { m: () => big }; big.o = Object.setPrototypeOf({}, p); return big; },
            "bound method": () => { const big = { n: 1 }; big.g = function () { return big; }.bind(big); return big; },
        };
        const refs = {};
        for (const k in cases) refs[k] = [];
        for (let i = 0; i < 10; i++) {
            for (const k in cases) {
                refs[k].push(new WeakRef(cases[k]()));
            }
        }
        globalThis.__proto_leak_refs = refs;
    "#;
    let _ = realm.eval(setup)?;

    // Run two full GCs to break any ephemeron/finalizer/prototype cycles.
    let _ = realm.vm_mut().collect_garbage();
    let _ = realm.vm_mut().collect_garbage();

    let check = r#"
        (() => {
            const refs = globalThis.__proto_leak_refs;
            let alive = 0;
            for (const k in refs) {
                for (let i = 0; i < refs[k].length; i++) {
                    if (refs[k][i].deref() !== undefined) alive++;
                }
            }
            return alive;
        })()
    "#;
    let alive = realm.eval(check)?;
    assert_eq!(alive.as_number(), Some(0.0));
    Ok(())
}

#[test]
fn proto_table_leak_cases_jit() -> EcmaResult<()> {
    run_proto_table_leak_cases(true)
}

#[test]
fn proto_table_leak_cases_nojit() -> EcmaResult<()> {
    run_proto_table_leak_cases(false)
}

fn run_old_key_young_proto_stress(jit_enabled: bool) -> EcmaResult<()> {
    let mut realm = new_verified_realm(jit_enabled)?;
    let setup = r#"
        const arrs = [];
        const maps = [];
        const promises = [];
        const fns = [];
        for (let i = 0; i < 64; i++) {
            arrs.push([i]);
            maps.push(new Map([["k", i]]));
            promises.push(new Promise(() => {}));
            fns.push(function () { return i; });
        }
        globalThis.__old_arrs = arrs;
        globalThis.__old_maps = maps;
        globalThis.__old_promises = promises;
        globalThis.__old_fns = fns;
    "#;
    let _ = realm.eval(setup)?;

    // Promote keys to Old generation via minor GC.
    let _ = realm.vm_mut().minor_gc_profile_once();
    let _ = realm.vm_mut().minor_gc_profile_once();

    // Assign brand-new young custom prototypes onto the old keys.
    let assign = r#"
        for (let i = 0; i < globalThis.__old_arrs.length; i++) {
            const ap = Object.create(Array.prototype);
            ap.tag = "arr_" + i;
            Object.setPrototypeOf(globalThis.__old_arrs[i], ap);

            const mp = Object.create(Map.prototype);
            mp.tag = "map_" + i;
            Object.setPrototypeOf(globalThis.__old_maps[i], mp);

            const pp = Object.create(Promise.prototype);
            pp.tag = "prom_" + i;
            Object.setPrototypeOf(globalThis.__old_promises[i], pp);

            const fp = Object.create(Function.prototype);
            fp.tag = "fn_" + i;
            Object.setPrototypeOf(globalThis.__old_fns[i], fp);
        }
        // Explicitly clear one function prototype to null to verify removal/null handling.
        Object.setPrototypeOf(globalThis.__old_fns[0], null);
    "#;
    let _ = realm.eval(assign)?;

    // Churn nursery and trigger repeated minor GCs (verifies edges under gc-verify-edges).
    for round in 0..40 {
        let churn = format!(
            "(() => {{ let acc = []; for (let j = 0; j < 200; j++) acc.push({{ r: {round}, j }}); return acc.length; }})()"
        );
        let _ = realm.eval(&churn)?;
        let _ = realm.vm_mut().minor_gc_profile_once();
    }

    let verify = r#"
        (() => {
            const arrs = globalThis.__old_arrs;
            const maps = globalThis.__old_maps;
            const promises = globalThis.__old_promises;
            const fns = globalThis.__old_fns;
            for (let i = 0; i < arrs.length; i++) {
                if (arrs[i].tag !== "arr_" + i || arrs[i][0] !== i) return false;
                if (maps[i].tag !== "map_" + i || maps[i].get("k") !== i) return false;
                if (promises[i].tag !== "prom_" + i) return false;
                if (i === 0) {
                    if (Object.getPrototypeOf(fns[0]) !== null) return false;
                } else if (fns[i].tag !== "fn_" + i) {
                    return false;
                }
            }
            return true;
        })()
    "#;
    assert_eq!(realm.eval(verify)?, JsValue::from_bool(true));
    Ok(())
}

#[test]
fn old_key_young_proto_minor_gc_stress_jit() -> EcmaResult<()> {
    run_old_key_young_proto_stress(true)
}

#[test]
fn old_key_young_proto_minor_gc_stress_nojit() -> EcmaResult<()> {
    run_old_key_young_proto_stress(false)
}
