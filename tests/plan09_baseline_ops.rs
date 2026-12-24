//! Plan 09 Item E: baseline JIT fast-path correctness across default JIT,
//! baseline-only, Cranelift-only (`NOBASE`), and interpreter (`NOJIT`) modes
//! for `Mod`, `PrepareIndexKey`, `BitNot`, `Shl`, `Shr`, `UShr`, `BitOr`,
//! `BitAnd`, `BitXor`, `StrictEq`, `StrictNe`, `Neg`, and `Instanceof`.

use ecmar::{EcmaResult, Realm, VmConfig};

fn modes() -> [(&'static str, VmConfig); 4] {
    [
        ("default", VmConfig::default()),
        (
            "baseline_only",
            VmConfig {
                sync_jit: true,
                baseline_threshold: 1,
                hot_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
        (
            "nobase_cranelift",
            VmConfig {
                sync_jit: true,
                baseline_threshold: u32::MAX,
                hot_threshold: 50,
                ..VmConfig::default()
            },
        ),
        (
            "interpreter",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
        ),
    ]
}

fn eval_bool(src: &str) -> EcmaResult<()> {
    for (name, cfg) in modes() {
        let mut realm = Realm::with_config(cfg)?;
        let val = realm.eval(src)?;
        assert_eq!(
            val.as_bool(),
            Some(true),
            "mode={name} returned {val:?} for:\n{src}"
        );
    }
    Ok(())
}

#[test]
fn mod_edge_cases() -> EcmaResult<()> {
    eval_bool(
        r#"
        function rem(a, b) { return a % b; }
        let ok = true;
        for (let i = 0; i < 120; i++) {
            if (rem(7, 3) !== 1) throw new Error("c1 i=" + i);
            if (rem(-7, 3) !== -1) throw new Error("c2 i=" + i);
            if (rem(7, -3) !== 1) throw new Error("c3 i=" + i);
            if (rem(-7, -3) !== -1) throw new Error("c4 i=" + i);
            if (!Object.is(rem(-4, 2), -0)) throw new Error("c5 i=" + i + " inv=" + (1 / rem(-4, 2)));
            if (!Object.is(rem(0, -2), 0)) throw new Error("c6 i=" + i + " inv=" + (1 / rem(0, -2)));
            if (!Object.is(rem(-2147483648, -1), -0)) throw new Error("c7 i=" + i + " inv=" + (1 / rem(-2147483648, -1)));
            if (!Number.isNaN(rem(5, 0))) throw new Error("c8 i=" + i);
            if (!Number.isNaN(rem(0, 0))) throw new Error("c9 i=" + i);
            if (rem(5.5, 2) !== 1.5) throw new Error("c10 i=" + i);
        }
        ok;
        "#,
    )
}

#[test]
fn prepare_index_key_all_kinds() -> EcmaResult<()> {
    eval_bool(
        r#"
        const sym = Symbol("s");
        const obj = { 1: "int", "1.5": "flt", "true": "bool", "null": "nul", "undefined": "und", "k": "str", "objk": "toPrim" };
        obj[sym] = "sym";
        const keyObj = { toString() { return "objk"; } };
        function getAt(o, k) { return o[k]; }
        function getThrows(o, k) {
            try { o[k]; return false; } catch (e) { return e instanceof TypeError; }
        }
        let ok = true;
        for (let i = 0; i < 120; i++) {
            ok = ok && getAt(obj, 1) === "int";
            ok = ok && getAt(obj, 1.5) === "flt";
            ok = ok && getAt(obj, true) === "bool";
            ok = ok && getAt(obj, null) === "nul";
            ok = ok && getAt(obj, undefined) === "und";
            ok = ok && getAt(obj, "k") === "str";
            ok = ok && getAt(obj, sym) === "sym";
            ok = ok && getAt(obj, keyObj) === "toPrim";
            ok = ok && getThrows(null, "k");
            ok = ok && getThrows(undefined, 0);
        }
        ok;
        "#,
    )
}

#[test]
fn bitwise_and_shift_u32_floats() -> EcmaResult<()> {
    eval_bool(
        r#"
        function bnot(x) { return ~x; }
        function shl(a, b) { return a << b; }
        function shr(a, b) { return a >> b; }
        function ushr(a, b) { return a >>> b; }
        function bor(a, b) { return a | b; }
        function band(a, b) { return a & b; }
        function bxor(a, b) { return a ^ b; }
        let ok = true;
        for (let i = 0; i < 120; i++) {
            ok = ok && bnot(0) === -1;
            ok = ok && bnot(-1) === 0;
            ok = ok && bnot(-2147483648) === 2147483647;
            ok = ok && bnot(3000000000) === 1294967295;
            ok = ok && bnot(NaN) === -1;
            ok = ok && bnot(Infinity) === -1;

            ok = ok && shl(1, 31) === -2147483648;
            ok = ok && shl(1, 32) === 1;
            ok = ok && shl(3000000000, 1) === 1705032704;
            ok = ok && shr(-1, 1) === -1;
            ok = ok && shr(3000000000, 1) === -647483648;
            ok = ok && shr(-2147483648, 31) === -1;

            ok = ok && ushr(-1, 0) === 4294967295;
            ok = ok && ushr(-1, 1) === 2147483647;
            ok = ok && ushr(-2147483648, 0) === 2147483648;
            ok = ok && ushr(3000000000, 0) === 3000000000;
            ok = ok && ushr(3000000000, 1) === 1500000000;

            ok = ok && bor(3000000000, 0) === -1294967296;
            ok = ok && bor(0x80000000, 0x00000001) === -2147483647;
            ok = ok && band(4294967295, 0x7fffffff) === 2147483647;
            ok = ok && band(3000000000, -1) === -1294967296;
            ok = ok && bxor(3000000000, 3000000000) === 0;
            ok = ok && bor(NaN, 5) === 5;
            ok = ok && band(Infinity, 5) === 0;
        }
        ok;
        "#,
    )
}

#[test]
fn strict_eq_and_ne_all_types() -> EcmaResult<()> {
    eval_bool(
        r#"
        function eq(a, b) { return a === b; }
        function ne(a, b) { return a !== b; }
        const o1 = { a: 1 };
        const o2 = { a: 1 };
        const s1 = Symbol("x");
        const s2 = Symbol("x");
        const strA = "hel" + "lo";
        const strB = "he" + "llo";
        const strC = "world";
        let ok = true;
        for (let i = 0; i < 120; i++) {
            ok = ok && eq(NaN, NaN) === false && ne(NaN, NaN) === true;
            ok = ok && eq(-0, 0) === true && ne(-0, 0) === false;
            ok = ok && eq(1, 1.0) === true && ne(1, 1.0) === false;
            ok = ok && eq(null, undefined) === false && ne(null, undefined) === true;
            ok = ok && eq(null, null) === true && ne(null, null) === false;
            ok = ok && eq(undefined, undefined) === true;
            ok = ok && eq(o1, o1) === true && ne(o1, o1) === false;
            ok = ok && eq(o1, o2) === false && ne(o1, o2) === true;
            ok = ok && eq(o1, null) === false && ne(o1, null) === true;
            ok = ok && eq(o1, undefined) === false && ne(o1, undefined) === true;
            ok = ok && eq(o1, 1) === false && ne(o1, 1) === true;
            ok = ok && eq(strA, strB) === true && ne(strA, strB) === false;
            ok = ok && eq(strA, strC) === false && ne(strA, strC) === true;
            ok = ok && eq(strA, null) === false && eq(strA, o1) === false;
            ok = ok && eq(s1, s1) === true && eq(s1, s2) === false;
            ok = ok && eq(1n, 1n) === true && eq(1n, 2n) === false;
            ok = ok && eq(1n, 1) === false && ne(1n, 1) === true;
            ok = ok && eq(true, 1) === false && eq(false, 0) === false;
        }
        ok;
        "#,
    )
}

#[test]
fn neg_edge_cases() -> EcmaResult<()> {
    eval_bool(
        r#"
        function neg(x) { return -x; }
        let ok = true;
        for (let i = 0; i < 120; i++) {
            ok = ok && neg(42) === -42;
            ok = ok && neg(-42) === 42;
            ok = ok && Object.is(neg(0), -0);
            ok = ok && Object.is(neg(-0), 0);
            ok = ok && neg(-2147483648) === 2147483648;
            ok = ok && neg(1.5) === -1.5;
            ok = ok && neg(-Infinity) === Infinity;
            ok = ok && neg(Infinity) === -Infinity;
            ok = ok && Number.isNaN(neg(NaN));
            ok = ok && neg(5n) === -5n;
        }
        ok;
        "#,
    )
}

#[test]
fn instanceof_and_has_instance() -> EcmaResult<()> {
    eval_bool(
        r#"
        class Base {}
        class Sub extends Base {}
        const sub = new Sub();
        const Custom = {
            [Symbol.hasInstance](x) { return typeof x === "number" && x > 10; }
        };
        function isInst(a, b) { return a instanceof b; }
        function isInstThrows(a, b) {
            try { a instanceof b; return false; } catch (e) { return e instanceof TypeError; }
        }
        let ok = true;
        for (let i = 0; i < 120; i++) {
            ok = ok && isInst(sub, Sub) === true;
            ok = ok && isInst(sub, Base) === true;
            ok = ok && isInst(new Base(), Sub) === false;
            ok = ok && isInst(1, Base) === false;
            ok = ok && isInst(20, Custom) === true;
            ok = ok && isInst(5, Custom) === false;
            ok = ok && isInstThrows({}, 123);
        }
        ok;
        "#,
    )
}
