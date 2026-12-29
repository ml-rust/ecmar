//! Regression tests for runtime fast paths and their slow/deopt fallbacks.
//!
//! Covers:
//! 1. Non-ASCII UTF-16 strings (20 KB rope, flat non-ASCII, astral pairs, lone surrogates)
//! 2. `globalThis` writes (`var` sync, non-writable, setter, multi-realm isolation)
//! 3. Missing properties (`FLAG_CHAIN_ABSENT`: 64-shape loop, mid-loop data/getter install, Proxy proto)
//! 4. Array builtins (`indexOf`, `splice`, `concat`, `slice` on `arguments`, holes, getters, species, spreadable, Proxy, throwing getter)
//! 5. String builtins (`toLowerCase`, `trim`, `split`, `indexOf`, monkey-patch, non-ASCII Unicode, throwing `toString`)
//! 6. `hasOwnProperty.call`, `apply(this, arguments)`, `...rest` (monkey-patched `call`/`apply`, Proxy, symbol keys, modified `Symbol.iterator`)

use ecmar::{EcmaResult, Realm, VmConfig};

fn eval_with_cfg(src: &str, cfg: VmConfig) -> EcmaResult<String> {
    let mut realm = Realm::with_config(cfg)?;
    let val = realm.eval(src)?;
    Ok(realm.format_value(val))
}

fn interp_cfg() -> VmConfig {
    VmConfig {
        baseline_threshold: u32::MAX,
        hot_threshold: u32::MAX,
        ..VmConfig::default()
    }
}

#[cfg(feature = "jit")]
fn sync_jit_cfg() -> VmConfig {
    VmConfig {
        baseline_threshold: u32::MAX,
        hot_threshold: 20,
        sync_jit: true,
        ..VmConfig::default()
    }
}

fn assert_all_modes(src: &str, expected: &str) -> EcmaResult<()> {
    let interp = eval_with_cfg(src, interp_cfg())?;
    assert_eq!(interp, expected, "interpreter mismatch:\n{src}");

    #[cfg(feature = "jit")]
    {
        let sync = eval_with_cfg(src, sync_jit_cfg())?;
        assert_eq!(sync, expected, "sync_jit mismatch:\n{src}");

        let default = eval_with_cfg(src, VmConfig::default())?;
        assert_eq!(default, expected, "default jit mismatch:\n{src}");
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// 1. Non-ASCII UTF-16 strings
// ---------------------------------------------------------------------------

#[test]
fn non_ascii_rope_utf16_ops() -> EcmaResult<()> {
    let src = r#"
        function check(s) {
            return [
                s.length,
                s.charCodeAt(0),
                s.charCodeAt(1),
                s.charCodeAt(20000),
                s[0],
                s[1],
                s[20000],
                s[20001] === undefined,
                s.slice(0, 4),
                s.slice(-3),
                s.indexOf('def'),
                s.indexOf('é'),
                s.indexOf('zzz'),
                s.lastIndexOf('hij'),
                s.lastIndexOf('é'),
                s.startsWith('éabc'),
                s.startsWith('abc', 1),
                s.startsWith('abc'),
            ].join('|');
        }
        const rope = 'é' + 'abcdefghij'.repeat(2000);
        let out = '';
        for (let i = 0; i < 60; i++) {
            out = check(rope);
        }
        out;
    "#;
    assert_all_modes(
        src,
        "20001|233|97|106|é|a|j|true|éabc|hij|4|0|-1|19998|0|true|true|false",
    )
}

#[test]
fn flat_non_ascii_astral_and_lone_surrogates() -> EcmaResult<()> {
    let src = r#"
        function checkFlat() {
            const s = 'éàüößαβγ漢字';
            return [
                s.length,
                s.charCodeAt(0),
                s.charCodeAt(8),
                s[8],
                s.slice(5, 8),
                s.indexOf('αβγ'),
                s.lastIndexOf('字'),
                s.startsWith('éàü'),
            ].join('|');
        }
        function checkAstral() {
            const e = '😀';
            const s = 'a' + e + 'b' + e + 'c';
            return [
                e.length,
                e.charCodeAt(0),
                e.charCodeAt(1),
                s.length,
                s.slice(1, 3) === e,
                s.indexOf(e),
                s.indexOf('b'),
                s.lastIndexOf(e),
                s.startsWith('a\uD83D'),
                s.startsWith('\uDE00', 2),
            ].join('|');
        }
        function checkLone() {
            const hi = '\uD800';
            const s = 'x' + hi + 'y' + hi;
            return [
                s.length,
                s.charCodeAt(1),
                s.slice(1, 2).charCodeAt(0),
                s.indexOf(hi),
                s.lastIndexOf(hi),
                ('\uD800abc').startsWith(hi),
            ].join('|');
        }
        let r1 = '', r2 = '', r3 = '';
        for (let i = 0; i < 60; i++) {
            r1 = checkFlat();
            r2 = checkAstral();
            r3 = checkLone();
        }
        [r1, r2, r3].join('#');
    "#;
    assert_all_modes(
        src,
        "10|233|28450|漢|αβγ|5|9|true#2|55357|56832|7|true|1|3|4|true|true#4|55296|55296|1|3|true",
    )
}

// ---------------------------------------------------------------------------
// 2. globalThis writes & slow cases
// ---------------------------------------------------------------------------

#[test]
fn global_this_writes_hot_and_var_sync() -> EcmaResult<()> {
    let src = r#"
        var zz = 0;
        function writeHot(n) {
            for (let i = 0; i < n; i++) {
                globalThis.zz = i;
            }
            return zz;
        }
        let sum = 0;
        for (let k = 0; k < 40; k++) {
            sum += writeHot(25);
        }
        sum + '|' + globalThis.zz + '|' + zz;
    "#;
    assert_all_modes(src, "960|24|24")
}

#[test]
fn global_this_non_writable_and_setter() -> EcmaResult<()> {
    let src = r#"
        Object.defineProperty(globalThis, 'ro', {
            value: 42,
            writable: false,
            configurable: true,
        });
        function writeSloppy() {
            globalThis.ro = 99;
            return globalThis.ro;
        }
        function writeStrict() {
            'use strict';
            try {
                globalThis.ro = 99;
                return 'no-throw';
            } catch (e) {
                return e.name;
            }
        }
        let calls = 0;
        let lastSet = 0;
        Object.defineProperty(globalThis, 'acc', {
            get() { return lastSet; },
            set(v) { calls++; lastSet = v * 2; },
            configurable: true,
        });
        function writeSetter(n) {
            for (let i = 1; i <= n; i++) {
                globalThis.acc = i;
            }
            return globalThis.acc;
        }
        let sloppyVal = 0;
        let strictVal = '';
        let accVal = 0;
        for (let k = 0; k < 40; k++) {
            sloppyVal = writeSloppy();
            strictVal = writeStrict();
            accVal = writeSetter(5);
        }
        [sloppyVal, strictVal, accVal, calls].join('|');
    "#;
    assert_all_modes(src, "42|TypeError|10|200")
}

fn run_multi_realm_global_this(cfg: VmConfig) -> EcmaResult<()> {
    let mut realm = Realm::with_config(cfg)?;
    let second = realm.create_realm()?;
    let r1 = realm.eval("var zz = 11; for (let i = 0; i < 60; i++) globalThis.zz = i; zz;")?;
    let r2 = realm.eval_in_realm(
        second,
        "var zz = 222; for (let i = 0; i < 60; i++) globalThis.zz = i + 100; globalThis.zz;",
    )?;
    let r1_after = realm.eval("globalThis.zz;")?;
    let r2_after = realm.eval_in_realm(second, "zz;")?;
    assert_eq!(realm.format_value(r1), "59");
    assert_eq!(realm.format_value(r2), "159");
    assert_eq!(realm.format_value(r1_after), "59");
    assert_eq!(realm.format_value(r2_after), "159");
    Ok(())
}

#[test]
fn global_this_multi_realm_isolation() -> EcmaResult<()> {
    run_multi_realm_global_this(interp_cfg())?;
    #[cfg(feature = "jit")]
    {
        run_multi_realm_global_this(sync_jit_cfg())?;
        run_multi_realm_global_this(VmConfig::default())?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 3. Missing properties (FLAG_CHAIN_ABSENT)
// ---------------------------------------------------------------------------

#[test]
fn missing_property_64_shapes_and_proto_mutations() -> EcmaResult<()> {
    let src = r#"
        const objs = [];
        for (let i = 0; i < 64; i++) {
            const o = {};
            o['p' + i] = i;
            objs.push(o);
        }
        function readMissing(list) {
            let undefs = 0;
            let acc = 0;
            for (let i = 0; i < list.length; i++) {
                const v = list[i].__absentProp__;
                if (v === undefined) undefs++;
                else acc += v;
            }
            return undefs * 100000 + acc;
        }
        let before = 0;
        for (let k = 0; k < 25; k++) {
            before = readMissing(objs);
        }
        let afterData = 0;
        let afterGetter = 0;
        let getterHits = 0;
        try {
            Object.defineProperty(Object.prototype, '__absentProp__', {
                value: 3,
                writable: true,
                configurable: true,
            });
            afterData = readMissing(objs);
            Object.defineProperty(Object.prototype, '__absentProp__', {
                get() { getterHits++; return 5; },
                configurable: true,
            });
            afterGetter = readMissing(objs);
        } finally {
            delete Object.prototype.__absentProp__;
        }
        const afterDelete = readMissing(objs);
        [before, afterData, afterGetter, getterHits, afterDelete].join('|');
    "#;
    assert_all_modes(src, "6400000|192|320|64|6400000")
}

#[test]
fn missing_property_proxy_on_prototype_chain() -> EcmaResult<()> {
    let src = r#"
        let trapCalls = 0;
        const protoProxy = new Proxy({}, {
            get(target, prop, receiver) {
                if (prop === '__missing__') {
                    trapCalls++;
                    return 77;
                }
                return Reflect.get(target, prop, receiver);
            }
        });
        const plain = { a: 1 };
        const withProxyProto = Object.create(protoProxy);
        withProxyProto.a = 2;

        function read(o) {
            return o.__missing__;
        }
        let plainHits = 0;
        let proxySum = 0;
        for (let i = 0; i < 60; i++) {
            if (read(plain) === undefined) plainHits++;
            if (i >= 40) proxySum += read(withProxyProto);
        }
        [plainHits, proxySum, trapCalls].join('|');
    "#;
    assert_all_modes(src, "60|1540|20")
}

// ---------------------------------------------------------------------------
// 4. Array builtins (indexOf, splice, concat, slice on arguments)
// ---------------------------------------------------------------------------

#[test]
fn array_builtins_dense_fast_paths() -> EcmaResult<()> {
    let src = r#"
        function runDense(a, b) {
            const i1 = a.indexOf(30);
            const i2 = a.indexOf(999);
            const c = a.concat(b, 70);
            const copy = c.slice();
            const removed = copy.splice(1, 2, 100, 101);
            return [i1, i2, c.length, removed.join(','), copy.join(',')].join(';');
        }
        function sliceArgs() {
            return Array.prototype.slice.call(arguments, 1, 4).join(',');
        }
        let out = '';
        let argsOut = '';
        for (let i = 0; i < 50; i++) {
            out = runDense([10, 20, 30, 40], [50, 60]);
            argsOut = sliceArgs('a', 'b', 'c', 'd', 'e');
        }
        out + '|' + argsOut;
    "#;
    assert_all_modes(src, "2;-1;7;20,30;10,100,101,40,50,60,70|b,c,d")
}

#[test]
fn array_builtins_sparse_holes_and_inherited_getter() -> EcmaResult<()> {
    let src = r#"
        function testHoles() {
            const s = [1, , 3];
            return [
                s.indexOf(undefined),
                s.indexOf(3),
                s.concat([4]).hasOwnProperty(1),
                s.slice().splice(1, 1).hasOwnProperty(0),
            ].join(',');
        }
        const before = testHoles();
        let getterCalls = 0;
        let withGetter = '';
        try {
            Object.defineProperty(Array.prototype, 1, {
                get() { getterCalls++; return 888; },
                configurable: true,
            });
            const sparse = [1, , 3];
            const idx = sparse.indexOf(888);
            const cc = sparse.concat([4]);
            const sp = sparse.splice(1, 2);
            withGetter = [idx, cc[1], sp[0], getterCalls > 0].join(',');
        } finally {
            delete Array.prototype[1];
        }
        before + '|' + withGetter;
    "#;
    assert_all_modes(src, "-1,2,false,false|1,888,888,true")
}

#[test]
fn array_builtins_species_spreadable_proxy_and_throwing_getter() -> EcmaResult<()> {
    let src = r#"
        // 1. Symbol.species
        class CustomArr extends Array {}
        class SpeciesArr extends Array {
            static get [Symbol.species]() { return CustomArr; }
        }
        const sp = new SpeciesArr(1, 2, 3);
        const spliced = sp.splice(0, 1);
        const concatted = sp.concat([4]);
        const speciesOk = (spliced instanceof CustomArr) && (concatted instanceof CustomArr);

        // 2. Symbol.isConcatSpreadable
        const notSpreadable = [1, 2];
        notSpreadable[Symbol.isConcatSpreadable] = false;
        const arrayLike = { 0: 'x', 1: 'y', length: 2, [Symbol.isConcatSpreadable]: true };
        const spreadRes = [].concat(notSpreadable, arrayLike);
        const spreadOk = spreadRes.length === 3 && Array.isArray(spreadRes[0]) && spreadRes[1] === 'x' && spreadRes[2] === 'y';

        // 3. Proxy receiver
        let proxyGets = 0;
        const px = new Proxy([10, 20, 30], {
            get(t, k, r) {
                if (k === '1') proxyGets++;
                return Reflect.get(t, k, r);
            }
        });
        const pxIdx = Array.prototype.indexOf.call(px, 20);

        // 4. Throwing getter
        const bad = [1, 2, 3];
        Object.defineProperty(bad, 1, {
            get() { throw new RangeError('boom'); },
            configurable: true,
        });
        let errIndexOf = '';
        let errConcat = '';
        let errSplice = '';
        try { bad.indexOf(2); } catch (e) { errIndexOf = e.name + ':' + e.message; }
        try { bad.concat([4]); } catch (e) { errConcat = e.name + ':' + e.message; }
        try { bad.splice(1, 1); } catch (e) { errSplice = e.name + ':' + e.message; }

        [speciesOk, spreadOk, pxIdx, proxyGets > 0, errIndexOf, errConcat, errSplice].join('|');
    "#;
    assert_all_modes(
        src,
        "true|true|1|true|RangeError:boom|RangeError:boom|RangeError:boom",
    )
}

// ---------------------------------------------------------------------------
// 5. String builtins (toLowerCase, trim, split, indexOf)
// ---------------------------------------------------------------------------

#[test]
fn string_builtins_ascii_and_unicode() -> EcmaResult<()> {
    let src = r#"
        function runStrings(unchanged, upper, padded, csv) {
            const u1 = unchanged.toLowerCase();
            const u2 = upper.toLowerCase();
            const t = padded.trim();
            const parts = csv.split(',');
            const idx = csv.indexOf('cc');
            return [u1 === unchanged, u2, t, parts.length, parts[2], idx].join(',');
        }
        let ascii = '';
        for (let i = 0; i < 60; i++) {
            ascii = runStrings('hello_world', 'AbC', '  hi  ', 'aa,bb,cc,dd');
        }
        const dotted = 'İ'.toLowerCase();
        const dottedCodes = dotted.length + ':' + dotted.charCodeAt(0) + ':' + dotted.charCodeAt(1);
        const uniTrim = '\uFEFF  hello \u00A0'.trim();
        [ascii, dottedCodes, uniTrim].join('|');
    "#;
    assert_all_modes(src, "true,abc,hi,4,cc,6|2:105:775|hello")
}

#[test]
fn string_builtins_monkey_patch_and_throwing_to_string() -> EcmaResult<()> {
    let src = r#"
        const origLower = String.prototype.toLowerCase;
        const origTrim = String.prototype.trim;
        const origIndexOf = String.prototype.indexOf;
        let patched = '';
        try {
            String.prototype.toLowerCase = function() { return 'LOW:' + this; };
            String.prototype.trim = function() { return 'TRIM:' + this; };
            String.prototype.indexOf = function() { return 12345; };
            patched = [
                'ABC'.toLowerCase(),
                ' x '.trim(),
                'abc'.indexOf('a'),
            ].join(',');
        } finally {
            String.prototype.toLowerCase = origLower;
            String.prototype.trim = origTrim;
            String.prototype.indexOf = origIndexOf;
        }
        const evil = { toString() { throw new TypeError('bad-str'); } };
        let e1 = '', e2 = '', e3 = '', e4 = '';
        try { String.prototype.toLowerCase.call(evil); } catch (e) { e1 = e.message; }
        try { String.prototype.trim.call(evil); } catch (e) { e2 = e.message; }
        try { String.prototype.split.call(evil, ','); } catch (e) { e3 = e.message; }
        try { String.prototype.indexOf.call(evil, 'a'); } catch (e) { e4 = e.message; }
        [patched, e1, e2, e3, e4].join('|');
    "#;
    assert_all_modes(
        src,
        "LOW:ABC,TRIM: x ,12345|bad-str|bad-str|bad-str|bad-str",
    )
}

// ---------------------------------------------------------------------------
// 6. hasOwnProperty.call / apply(this, arguments) / ...rest
// ---------------------------------------------------------------------------

#[test]
fn has_own_apply_arguments_and_rest_fast_paths() -> EcmaResult<()> {
    let src = r#"
        const sym = Symbol('k');
        const hop = Object.prototype.hasOwnProperty;
        function checkOwn(o, k) {
            return hop.call(o, k);
        }
        function target(a, b, c) {
            return this.base + a + b + c;
        }
        function forwarder() {
            return target.apply(this, arguments);
        }
        function collect(first, ...rest) {
            return first * 100 + rest.length * 10 + (rest[0] || 0);
        }
        const ctx = { base: 1000 };
        const obj = { x: 1, [sym]: 2 };
        let r = '';
        for (let i = 0; i < 60; i++) {
            r = [
                checkOwn(obj, 'x'),
                checkOwn(obj, 'toString'),
                checkOwn(obj, sym),
                forwarder.call(ctx, 1, 2, 3),
                collect(5, 7, 8, 9),
            ].join(',');
        }
        r;
    "#;
    assert_all_modes(src, "true,false,true,1006,537")
}

#[test]
fn has_own_apply_rest_slow_cases() -> EcmaResult<()> {
    let src = r#"
        // 1. Monkey-patched Function.prototype.call
        const origCall = Function.prototype.call;
        let callRes = '';
        try {
            Function.prototype.call = function() { return 'patched-call'; };
            callRes = Object.prototype.hasOwnProperty.call({ a: 1 }, 'a');
        } finally {
            Function.prototype.call = origCall;
        }

        // 2. Monkey-patched Function.prototype.apply
        const origApply = Function.prototype.apply;
        function target(a, b) { return a + b; }
        function fwd() { return target.apply(this, arguments); }
        let applyRes = '';
        try {
            Function.prototype.apply = function() { return 'patched-apply'; };
            applyRes = fwd(3, 4);
        } finally {
            Function.prototype.apply = origApply;
        }

        // 3. Proxy target with hasOwnProperty.call & apply
        let ownTrap = 0;
        const pxObj = new Proxy({ a: 1 }, {
            getOwnPropertyDescriptor(t, k) {
                ownTrap++;
                return Reflect.getOwnPropertyDescriptor(t, k);
            }
        });
        const pxOwn = Object.prototype.hasOwnProperty.call(pxObj, 'a');

        let applyTrap = 0;
        const pxFn = new Proxy(target, {
            apply(t, thisArg, argList) {
                applyTrap++;
                return Reflect.apply(t, thisArg, argList) * 10;
            }
        });
        function fwdPx() { return pxFn.apply(null, arguments); }
        const pxApply = fwdPx(2, 5);

        // 4. Modified Array.prototype[Symbol.iterator]
        const origIter = Array.prototype[Symbol.iterator];
        let spreadWithCustomIter = '';
        try {
            Array.prototype[Symbol.iterator] = function() {
                let i = 0;
                const self = this;
                return {
                    next() {
                        if (i >= self.length) return { done: true };
                        return { value: self[i++] * 2, done: false };
                    }
                };
            };
            spreadWithCustomIter = [...[1, 2, 3]].join(',');
        } finally {
            Array.prototype[Symbol.iterator] = origIter;
        }

        [callRes, applyRes, pxOwn, ownTrap > 0, pxApply, applyTrap, spreadWithCustomIter].join('|');
    "#;
    assert_all_modes(src, "patched-call|patched-apply|true|true|70|1|2,4,6")
}

#[test]
fn sticky_and_global_regexp_on_large_non_ascii_is_linear() -> EcmaResult<()> {
    let src = r#"
        const doc = "function foo(x) { return x + 1; } // café — naïve\n".repeat(200);
        function run(flags) {
            const re = new RegExp("[a-zA-Z0-9_]+|\\s+|.", flags);
            let count = 0;
            let cafe = 0;
            let dash = 0;
            let naive = 0;
            let badIndex = false;
            let m;
            while ((m = re.exec(doc)) !== null) {
                count++;
                if (flags.includes('d')) {
                    const pair = m.indices[0];
                    if (pair[0] !== m.index || pair[1] !== m.index + m[0].length) {
                        badIndex = true;
                    }
                }
                if (m[0] === "caf") {
                    const next = re.exec(doc);
                    count++;
                    if (next && next[0] === "é") {
                        cafe++;
                    }
                    if (flags.includes('d') && next) {
                        const pair = next.indices[0];
                        if (pair[0] !== next.index || pair[1] !== next.index + next[0].length) {
                            badIndex = true;
                        }
                    }
                } else if (m[0] === "—") {
                    dash++;
                } else if (m[0] === "na") {
                    const next = re.exec(doc);
                    count++;
                    if (next && next[0] === "ï") {
                        naive++;
                    }
                }
            }
            return [count, cafe, dash, naive, badIndex].join(',');
        }
        [run("gy"), run("gyu"), run("gyd"), run("gyud")].join('|');
    "#;
    assert_all_modes(
        src,
        "6400,200,200,200,false|6400,200,200,200,false|6400,200,200,200,false|6400,200,200,200,false",
    )
}
