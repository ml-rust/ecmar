//! Regression tests for Plan 18 Item B1: cached `Atom` on `HeapKind::String`
//! cells, single-walk `lookup_for_set`, and `PropertyKey` fast paths.

use ecmar::{EcmaError, EcmaResult, Realm, VmConfig};

fn modes() -> [(&'static str, VmConfig); 2] {
    [
        ("default", VmConfig::default()),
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

fn assert_eval_str(src: &str, expected: &str) -> EcmaResult<()> {
    for (name, cfg) in modes() {
        let mut realm = Realm::with_config(cfg)?;
        let val = realm.eval(src)?;
        let got = realm.format_value(val);
        assert_eq!(got, expected, "mode={name} for:\n{src}");
    }
    Ok(())
}

fn assert_eval_type_error(src: &str) -> EcmaResult<()> {
    for (name, cfg) in modes() {
        let mut realm = Realm::with_config(cfg)?;
        match realm.eval(src) {
            Err(EcmaError::TypeError(_)) => {}
            Ok(v) => {
                let got = realm.format_value(v);
                assert_eq!(got, "<TypeError>", "mode={name} expected TypeError:\n{src}");
            }
            Err(other) => return Err(other),
        }
    }
    Ok(())
}

#[test]
fn cached_atom_read_has_own_in_and_for_in() -> EcmaResult<()> {
    assert_eval_str(
        r#"
        var o = {};
        var ks = [];
        for (var i = 0; i < 40; i++) {
            ks.push("key" + i);
            o["key" + i] = i;
        }
        var dyn = [];
        for (var i = 0; i < 80; i++) {
            dyn.push(("key" + (i % 40) + "!").slice(0, -1));
        }
        var r1 = 0, r2 = 0, ho = 0, inp = 0, fi = 0;
        for (var j = 0; j < 10; j++) {
            for (var i = 0; i < 40; i++) {
                r1 += o[ks[i]];
                if (o.hasOwnProperty(ks[i])) ho++;
                if (ks[i] in o) inp++;
            }
            for (var i = 0; i < 80; i++) r2 += o[dyn[i]];
            for (var k in o) fi += o[k];
        }
        var ok = Object.keys(o);
        var okSum = 0;
        for (var i = 0; i < ok.length; i++) okSum += o[ok[i]];
        [r1, r2, ho, inp, fi, okSum].join(",");
        "#,
        "7800,15600,400,400,7800,780",
    )
}

#[test]
fn cached_atom_does_not_confuse_array_indices_or_miss() -> EcmaResult<()> {
    assert_eval_str(
        r#"
        var o = { "0": 10, "1": 20, missing: undefined };
        var k0 = ("0!").slice(0, -1);
        var k1 = ("1!").slice(0, -1);
        var km = ("nope!").slice(0, -1);
        [
            o[k0], o[k0],
            o[k1], o[k1],
            o.hasOwnProperty(k0), o.hasOwnProperty(km),
            (k0 in o), (km in o)
        ].join(",");
        "#,
        "10,10,20,20,true,false,true,false",
    )
}

#[test]
fn set_own_and_inherited_non_writable() -> EcmaResult<()> {
    // Sloppy no-op on own non-writable.
    assert_eval_str(
        r#"
        var o = {};
        Object.defineProperty(o, "x", { value: 1, writable: false });
        o["x"] = 2;
        o.x;
        "#,
        "1",
    )?;
    // Strict TypeError on own non-writable.
    assert_eval_type_error(
        r#"
        "use strict";
        var o = {};
        Object.defineProperty(o, "x", { value: 1, writable: false });
        var k = "x";
        o[k] = 2;
        "#,
    )?;
    // Sloppy no-op on inherited non-writable.
    assert_eval_str(
        r#"
        var p = {};
        Object.defineProperty(p, "y", { value: 7, writable: false });
        var c = Object.create(p);
        var k = "y";
        c[k] = 99;
        [c.y, Object.prototype.hasOwnProperty.call(c, "y")].join(",");
        "#,
        "7,false",
    )?;
    // Strict TypeError on inherited non-writable.
    assert_eval_type_error(
        r#"
        "use strict";
        var p = {};
        Object.defineProperty(p, "y", { value: 7, writable: false });
        var c = Object.create(p);
        var k = "y";
        c[k] = 99;
        "#,
    )
}

#[test]
fn set_own_and_inherited_accessors() -> EcmaResult<()> {
    assert_eval_str(
        r#"
        var log = [];
        var p = {};
        Object.defineProperty(p, "a", {
            get: function() { return 1; },
            set: function(v) { log.push("proto:" + v); }
        });
        var c = Object.create(p);
        var ka = "a";
        c[ka] = 42;
        Object.defineProperty(c, "b", {
            get: function() { return 2; },
            set: function(v) { log.push("own:" + v); }
        });
        var kb = "b";
        c[kb] = 99;
        log.join(",");
        "#,
        "proto:42,own:99",
    )?;
    // Strict TypeError on getter-only own accessor.
    assert_eval_type_error(
        r#"
        "use strict";
        var o = {};
        Object.defineProperty(o, "g", { get: function() { return 5; } });
        var k = "g";
        o[k] = 1;
        "#,
    )?;
    // Strict TypeError on getter-only inherited accessor.
    assert_eval_type_error(
        r#"
        "use strict";
        var p = {};
        Object.defineProperty(p, "g", { get: function() { return 5; } });
        var c = Object.create(p);
        var k = "g";
        c[k] = 1;
        "#,
    )?;
    // Sloppy no-op on getter-only inherited accessor.
    assert_eval_str(
        r#"
        var p = {};
        Object.defineProperty(p, "g", { get: function() { return 5; } });
        var c = Object.create(p);
        var k = "g";
        c[k] = 1;
        [c.g, Object.prototype.hasOwnProperty.call(c, "g")].join(",");
        "#,
        "5,false",
    )
}

#[test]
fn set_proto_proxy_trap() -> EcmaResult<()> {
    assert_eval_str(
        r#"
        var hits = [];
        var p = new Proxy({}, {
            set: function(t, k, v, r) {
                hits.push(k + "=" + v + ":" + (r === c));
                return true;
            }
        });
        var c = Object.create(p);
        var key = "prop";
        c[key] = 123;
        hits.join(",");
        "#,
        "prop=123:true",
    )?;
    assert_eval_type_error(
        r#"
        "use strict";
        var p = new Proxy({}, {
            set: function() { return false; }
        });
        var c = Object.create(p);
        var key = "prop";
        c[key] = 123;
        "#,
    )
}

#[test]
fn global_this_virtual_readonly_properties() -> EcmaResult<()> {
    assert_eval_type_error(r#""use strict"; globalThis["NaN"] = 1;"#)?;
    assert_eval_type_error(r#""use strict"; globalThis["Infinity"] = 1;"#)?;
    assert_eval_type_error(r#""use strict"; globalThis["undefined"] = 1;"#)?;
    assert_eval_str(
        r#"
        globalThis["NaN"] = 1;
        globalThis["Infinity"] = 2;
        globalThis["undefined"] = 3;
        [Number.isNaN(NaN), Infinity === 1 / 0, undefined === void 0].join(",");
        "#,
        "true,true,true",
    )
}

#[test]
fn object_assign_accessors_readonly_and_plain_fast_path() -> EcmaResult<()> {
    assert_eval_str(
        r#"
        var saved = 0;
        var dst = {};
        Object.defineProperty(dst, "a", {
            set: function(v) { saved = v * 2; }
        });
        Object.assign(dst, { a: 21, b: 5 });
        var plainDst = { x: 1 };
        Object.assign(plainDst, { y: 2, z: 3 });
        [saved, dst.b, plainDst.x, plainDst.y, plainDst.z].join(",");
        "#,
        "42,5,1,2,3",
    )?;
    assert_eval_type_error(
        r#"
        var dst = {};
        Object.defineProperty(dst, "ro", { value: 1, writable: false });
        Object.assign(dst, { ro: 2 });
        "#,
    )?;
    assert_eval_type_error(
        r#"
        var p = {};
        Object.defineProperty(p, "ro", { value: 1, writable: false });
        var dst = Object.create(p);
        Object.assign(dst, { ro: 2 });
        "#,
    )?;
    assert_eval_type_error(
        r#"
        var dst = {};
        Object.defineProperty(dst, "g", { get: function() { return 1; } });
        Object.assign(dst, { g: 2 });
        "#,
    )
}

#[test]
fn keys_repro_sums_match_node() -> EcmaResult<()> {
    assert_eval_str(
        r#"
        var o = {}, ks = [];
        for (var i = 0; i < 40; i++) {
            ks.push("key" + i);
            o["key" + i] = i;
        }
        var dyn = [];
        for (var i = 0; i < 4000; i++) dyn.push(("key" + (i % 40) + "!").slice(0, -1));
        function kr(n){var s=0;for(var j=0;j<n;j++)for(var i=0;i<40;i++)s+=o[ks[i]];return s}
        function kd(n){var s=0;for(var j=0;j<n;j++){var b=(j%100)*40;for(var i=0;i<40;i++)s+=o[dyn[b+i]]}return s}
        function ho(n){var s=0;for(var j=0;j<n;j++)for(var i=0;i<40;i++)if(o.hasOwnProperty(ks[i]))s++;return s}
        function fi(n){var s=0;for(var j=0;j<n;j++)for(var k in o)s+=o[k];return s}
        [kr(25), kd(25), ho(25), fi(25)].join(",");
        "#,
        "19500,19500,1000,19500",
    )
}

#[test]
fn mega_prop_40_shapes_inline_and_overflow_read() -> EcmaResult<()> {
    assert_eval_str(
        r#"
        var objs = [];
        var expected = 0;
        for (var i = 0; i < 40; i++) {
            var o = {};
            var pad = i % 10;
            for (var p = 0; p < pad; p++) {
                o["p" + i + "_" + p] = p;
            }
            o.v = i + 1;
            objs.push(o);
            expected += i + 1;
        }
        function sumV(arr) {
            var s = 0;
            for (var i = 0; i < arr.length; i++) s += arr[i].v;
            return s;
        }
        var total = 0;
        for (var r = 0; r < 200; r++) total += sumV(objs);
        String(total === expected * 200);
        "#,
        "true",
    )
}

#[test]
fn mega_prop_index_read_write_overflow_and_write_barrier() -> EcmaResult<()> {
    assert_eval_str(
        r#"
        var o = { a: 1, b: 2, c: 3, d: 4, e: 5, f: 6, g: 7, h: 8 };
        var keys = ["a", "b", "c", "d", "e", "f", "g", "h"];
        function bump(obj, ks, iter) {
            for (var i = 0; i < ks.length; i++) {
                var k = ks[i];
                var prev = obj[k];
                var next = typeof prev === "number" ? prev + 1 : prev.n + 1;
                if (iter % 10 === 0) {
                    obj[k] = { n: next, tag: "iter_" + iter };
                } else {
                    obj[k] = next;
                }
            }
        }
        for (var j = 0; j < 200; j++) {
            bump(o, keys, j);
            if (j % 25 === 0) {
                var trash = [];
                for (var t = 0; t < 200; t++) trash.push({ x: t, y: "s" + t });
            }
        }
        var out = [];
        for (var i = 0; i < keys.length; i++) {
            var v = o[keys[i]];
            out.push(typeof v === "number" ? v : v.n);
        }
        out.join(",");
        "#,
        "201,202,203,204,205,206,207,208",
    )
}

#[test]
fn mega_prop_guards_readonly_accessor_global_dict_and_delete() -> EcmaResult<()> {
    assert_eval_str(
        r#"
        "use strict";
        // 1. Non-writable property must never be overwritten via mega_prop_cache.
        var ro = { x: 1 };
        Object.defineProperty(ro, "x", { value: 42, writable: false, enumerable: true, configurable: false });
        function writeKey(o, k, v) { o[k] = v; }
        var roErr = 0;
        var roKey = "x";
        for (var i = 0; i < 60; i++) {
            try { writeKey(ro, roKey, i); } catch (e) { roErr++; }
        }

        // 2. Accessor property must invoke getter/setter, never raw slot load/store.
        var accLog = 0;
        var acc = { _v: 10 };
        Object.defineProperty(acc, "x", {
            get: function () { accLog++; return this._v; },
            set: function (v) { accLog += 10; this._v = v; },
            enumerable: true,
            configurable: true
        });
        function readKey(o, k) { return o[k]; }
        var accSum = 0;
        for (var i = 0; i < 60; i++) {
            accSum += readKey(acc, roKey);
            writeKey(acc, roKey, 10 + (i % 2));
        }

        // 3. globalThis writes must remain visible as global bindings.
        globalThis.megaGlobal = 1;
        var gKey = "megaGlobal";
        for (var i = 0; i < 60; i++) {
            writeKey(globalThis, gKey, i);
        }
        var gOk = (megaGlobal === 59 && readKey(globalThis, gKey) === 59);

        // 4. Frozen object sharing shape must reject writes.
        var f1 = { m: 1, n: 2 };
        var f2 = { m: 1, n: 2 };
        Object.freeze(f2);
        var mKey = "m";
        var fErr = 0;
        for (var i = 0; i < 60; i++) {
            writeKey(f1, mKey, i);
            try { writeKey(f2, mKey, i); } catch (e) { fErr++; }
        }

        // 5. Delete and re-add (dict mode) must stay accurate.
        var d = { p: 1, q: 2, r: 3 };
        delete d.p;
        d.p = 99;
        var pKey = "p";
        var dSum = 0;
        for (var i = 0; i < 60; i++) {
            dSum += readKey(d, pKey);
        }

        [ro.x, roErr, accLog, accSum, gOk, f1.m, f2.m, fErr, dSum].join(",");
        "#,
        "42,60,660,629,true,59,1,60,5940",
    )
}

#[test]
fn mega_prop_transition_new_keys_inline_and_overflow() -> EcmaResult<()> {
    assert_eval_str(
        r#"
        function fill(ks, n) {
            var o = {};
            for (var i = 0; i < n; i++) {
                o[ks[i]] = i + 1;
            }
            return o;
        }
        var k4 = ["a", "b", "c", "d"];
        var k20 = [];
        for (var i = 0; i < 20; i++) k20.push("p" + i);
        var k50 = [];
        for (var i = 0; i < 50; i++) k50.push("q" + i);

        var o4, o20, o50;
        for (var r = 0; r < 120; r++) {
            o4 = fill(k4, 4);
            o20 = fill(k20, 20);
            o50 = fill(k50, 50);
        }
        var ok4 = Object.keys(o4).join(",") === k4.join(",") && o4.a === 1 && o4.d === 4;
        var ok20 = Object.keys(o20).join(",") === k20.join(",") && o20.p0 === 1 && o20.p19 === 20;
        var ok50 = Object.keys(o50).join(",") === k50.join(",") && o50.q0 === 1 && o50.q49 === 50;
        var sum50 = 0;
        for (var i = 0; i < 50; i++) sum50 += o50[k50[i]];
        [ok4, ok20, ok50, sum50].join(",");
        "#,
        "true,true,true,1275",
    )
}

#[test]
fn mega_prop_transition_guards_extensibility_and_proto() -> EcmaResult<()> {
    assert_eval_str(
        r#"
        "use strict";
        function addKey(o, k, v) { o[k] = v; }
        var k = "txProp";
        // Warm transition from ShapeId::ROOT -> { txProp }
        for (var i = 0; i < 80; i++) {
            var tmp = {};
            addKey(tmp, k, i);
        }

        var ne = Object.preventExtensions({});
        var s = Object.seal({});
        var f = Object.freeze({});
        var errs = 0;
        for (var i = 0; i < 20; i++) {
            try { addKey(ne, k, 1); } catch (e) { errs++; }
            try { addKey(s, k, 1); } catch (e) { errs++; }
            try { addKey(f, k, 1); } catch (e) { errs++; }
        }
        var noneAdded = !(k in ne) && !(k in s) && !(k in f);

        // Setter installed on Object.prototype must invalidate transition immediately.
        var setCalls = 0;
        Object.defineProperty(Object.prototype, k, {
            set: function (v) { setCalls += v; },
            configurable: true
        });
        var fresh1 = {};
        addKey(fresh1, k, 7);
        var hasOwn1 = Object.prototype.hasOwnProperty.call(fresh1, k);
        delete Object.prototype[k];

        // Non-writable data property on Object.prototype must throw in strict mode.
        Object.defineProperty(Object.prototype, k, {
            value: 123,
            writable: false,
            configurable: true
        });
        var nwErr = 0;
        var fresh2 = {};
        try { addKey(fresh2, k, 99); } catch (e) { nwErr++; }
        var hasOwn2 = Object.prototype.hasOwnProperty.call(fresh2, k);
        delete Object.prototype[k];

        [errs, noneAdded, setCalls, hasOwn1, nwErr, hasOwn2].join(",");
        "#,
        "60,true,7,false,1,false",
    )
}

#[test]
fn mega_prop_transition_custom_proto_and_has_own() -> EcmaResult<()> {
    assert_eval_str(
        r#"
        function hasKey(o, k) { return o.hasOwnProperty(k); }
        function hasKeyCall(o, k) { return Object.prototype.hasOwnProperty.call(o, k); }

        var proto = { inherited: 1 };
        var o = Object.create(proto);
        o.ownData = 2;
        Object.defineProperty(o, "ownAcc", {
            get: function () { return 3; },
            enumerable: true,
            configurable: true
        });

        var ownDataOk = true, ownAccOk = true, inhOk = true, missOk = true;
        for (var i = 0; i < 80; i++) {
            ownDataOk = ownDataOk && hasKey(o, "ownData") && hasKeyCall(o, "ownData");
            ownAccOk = ownAccOk && hasKey(o, "ownAcc") && hasKeyCall(o, "ownAcc");
            inhOk = inhOk && !hasKey(o, "inherited") && !hasKeyCall(o, "inherited");
            missOk = missOk && !hasKey(o, "missing") && !hasKeyCall(o, "missing");
        }

        // Adding property after cached miss must return true.
        o.missing = 42;
        var afterAdd = hasKey(o, "missing") && hasKeyCall(o, "missing");

        // Deleting property after cached hit must return false.
        delete o.ownData;
        var afterDel = !hasKey(o, "ownData") && !hasKeyCall(o, "ownData");

        // Overridden own hasOwnProperty method.
        var custom = { x: 1, hasOwnProperty: function () { return false; } };
        var ovrOk = true;
        for (var i = 0; i < 40; i++) {
            ovrOk = ovrOk && (hasKey(custom, "x") === false) && (hasKeyCall(custom, "x") === true);
        }

        // Lazy builtin on globalThis must still report true.
        var globalMapOk = true;
        for (var i = 0; i < 40; i++) {
            globalMapOk = globalMapOk && hasKey(globalThis, "Map") && hasKeyCall(globalThis, "Map");
        }

        // Mutated Object.prototype.hasOwnProperty must take effect immediately.
        var saved = Object.prototype.hasOwnProperty;
        Object.prototype.hasOwnProperty = function () { return "mutated"; };
        var mutOk = hasKey(o, "missing") === "mutated";
        Object.prototype.hasOwnProperty = saved;
        var restoreOk = hasKey(o, "missing") === true;

        [ownDataOk, ownAccOk, inhOk, missOk, afterAdd, afterDel, ovrOk, globalMapOk, mutOk, restoreOk].join(",");
        "#,
        "true,true,true,true,true,true,true,true,true,true",
    )
}

#[test]
fn mega_prop_cross_realm_isolation() -> EcmaResult<()> {
    for ((name, cfg1), (_, cfg2)) in modes().into_iter().zip(modes()) {
        let mut r1 = Realm::with_config(cfg1)?;
        let mut r2 = Realm::with_config(cfg2)?;
        let res1 = r1.eval(
            r#"
            function addK(o, k, v) { o[k] = v; }
            for (var i = 0; i < 80; i++) { var t = {}; addK(t, "xr", i); }
            var obj = {};
            addK(obj, "xr", 10);
            obj.hasOwnProperty("xr") + "," + obj.hasOwnProperty("nope");
            "#,
        )?;
        let res2 = r2.eval(
            r#"
            var hits = 0;
            Object.defineProperty(Object.prototype, "xr", {
                set: function (v) { hits += v; },
                configurable: true
            });
            function addK(o, k, v) { o[k] = v; }
            var obj = {};
            for (var i = 0; i < 80; i++) { addK(obj, "xr", 1); }
            hits + "," + obj.hasOwnProperty("xr");
            "#,
        )?;
        assert_eq!(r1.format_value(res1), "true,false", "mode={name} r1");
        assert_eq!(r2.format_value(res2), "80,false", "mode={name} r2");
    }
    Ok(())
}
