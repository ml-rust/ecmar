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
