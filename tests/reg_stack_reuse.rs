//! Regression tests for Plan 29 Part B (keeping `reg_stack` initialized between entries).

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{EcmaResult, Realm};

#[test]
fn stale_reg_stack_slots_do_not_retain_objects() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    realm.eval(
        r#"
var finalized = [];
var fr = new FinalizationRegistry(function(held) {
    finalized.push(held);
});
var wr = null;
function allocateAndLeaveInRegs() {
    var a = { tag: "temp-a", payload: [1, 2, 3, 4] };
    var b = { tag: "temp-b", ref: a };
    var c = { tag: "temp-c", ref: b };
    var d = { tag: "temp-d", ref: c };
    fr.register(a, "temp-a");
    wr = new WeakRef(a);
    return d.ref.ref.ref.tag;
}
allocateAndLeaveInRegs();
"#,
    )?;

    // Exit to host and force full GC cycles; stale slots above `reg_top` must not root `a`.
    let _ = realm.collect_garbage();
    realm.drain_microtasks()?;
    let _ = realm.collect_garbage();
    realm.drain_microtasks()?;

    let deref_is_undef = realm.eval("wr.deref() === undefined")?;
    assert_eq!(
        deref_is_undef.as_bool(),
        Some(true),
        "WeakRef target must be collected even when reg_stack is kept initialized"
    );
    let finalized_len = realm.eval("finalized.length")?;
    assert_eq!(
        finalized_len.as_number(),
        Some(1.0),
        "FinalizationRegistry callback must fire after GC"
    );
    let finalized_tag = realm.eval("finalized[0]")?;
    assert_eq!(realm.format_value(finalized_tag), "temp-a");
    Ok(())
}

#[test]
fn fresh_entry_sees_undefined_in_uninitialized_locals() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    realm.eval(
        r#"
function poisonRegs() {
    var r0 = 101, r1 = 202, r2 = 303, r3 = 404;
    var r4 = "secret", r5 = { k: 1 }, r6 = true, r7 = 808;
    var r8 = 909, r9 = 1010, r10 = 1111, r11 = 1212;
    var r12 = 1313, r13 = 1414, r14 = 1515, r15 = 1616;
    return r0 + r1 + r2 + r3 + r7 + r8 + r9 + r10 + r11 + r12 + r13 + r14 + r15 + r4.length + r5.k + (r6 ? 1 : 0);
}
poisonRegs();
"#,
    )?;

    let check = realm.eval(
        r#"
function checkFresh() {
    var a, b, c, d, e, f, g, h;
    var i, j, k, l, m, n, o, p;
    return a === undefined && b === undefined && c === undefined && d === undefined
        && e === undefined && f === undefined && g === undefined && h === undefined
        && i === undefined && j === undefined && k === undefined && l === undefined
        && m === undefined && n === undefined && o === undefined && p === undefined;
}
checkFresh();
"#,
    )?;
    assert_eq!(
        check.as_bool(),
        Some(true),
        "subsequent entry must observe undefined in fresh registers"
    );
    Ok(())
}
