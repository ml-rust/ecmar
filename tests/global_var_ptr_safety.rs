//! Safety tests for cached direct `globalThis` variable slot pointers.

#![allow(clippy::panic, clippy::unwrap_used)]

use ecmar::{EcmaResult, Realm, VmConfig};

const GLOBAL_GROW_JS: &str = include_str!("fixtures/global-grow.js");
const GLOBAL_GROW_THEN_ALLOC_JS: &str = include_str!("fixtures/global-grow-then-allocate.js");
const GLOBAL_DICT_GROW_JS: &str = include_str!("fixtures/global-dictionary-grow.js");
const GLOBAL_VARIABLES_JS: &str = include_str!("fixtures/global-variables.js");

fn run_console(source: &str, config: VmConfig, jit_enabled: bool) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    if !jit_enabled {
        realm.set_jit_enabled(false);
    }
    realm.eval(source)?;
    let lines: Vec<&str> = realm
        .console_output()
        .iter()
        .map(|entry| entry.message.as_str())
        .collect();
    Ok(lines.join("\n"))
}

fn nojit_config() -> VmConfig {
    VmConfig {
        hot_threshold: u32::MAX,
        baseline_threshold: u32::MAX,
        jit_loop_free_threshold: u32::MAX,
        max_jit_code_bytes: 0,
        ..VmConfig::default()
    }
}

fn jit_modes() -> [(&'static str, VmConfig); 3] {
    [
        ("default", VmConfig::default()),
        (
            "sync",
            VmConfig {
                hot_threshold: 20,
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "baseline",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: 10,
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
    ]
}

fn assert_fixture_matches_interp(
    name: &str,
    source: &str,
    expected_substr: Option<&str>,
) -> EcmaResult<()> {
    let interp = run_console(source, nojit_config(), false)?;
    if let Some(sub) = expected_substr {
        assert!(
            interp.contains(sub),
            "{name} interpreter output missing {sub:?}: {interp:?}"
        );
    }
    for (mode, cfg) in jit_modes() {
        let got = run_console(source, cfg, true)?;
        assert_eq!(got, interp, "{name} mismatch in mode {mode}");
    }
    Ok(())
}

#[test]
fn global_grow_fixture() -> EcmaResult<()> {
    assert_fixture_matches_interp("global-grow", GLOBAL_GROW_JS, Some("bad 0 first -1"))
}

#[test]
fn global_grow_then_allocate_fixture() -> EcmaResult<()> {
    assert_fixture_matches_interp(
        "global-grow-then-allocate",
        GLOBAL_GROW_THEN_ALLOC_JS,
        Some("ok"),
    )
}

#[test]
fn global_dictionary_grow_fixture() -> EcmaResult<()> {
    assert_fixture_matches_interp(
        "global-dictionary-grow",
        GLOBAL_DICT_GROW_JS,
        Some("dict bad 0 first -1"),
    )
}

#[test]
fn global_variables_fixture() -> EcmaResult<()> {
    assert_fixture_matches_interp("global-variables", GLOBAL_VARIABLES_JS, None)
}

fn seeded_global_stress_js(seed: u32) -> String {
    format!(
        r#"
(function(seed) {{
    var s = seed >>> 0;
    function next() {{
        s = (s + 0x6D2B79F5) >>> 0;
        var t = Math.imul(s ^ (s >>> 15), 1 | s);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return (t ^ (t >>> 14)) >>> 0;
    }}
    var G = globalThis;
    var out = [];
    var accLog = 0;
    var dynCount = 0;
    var names = ["v0", "v1", "v2", "v3"];
    var readers = [
        function() {{ return v0; }},
        function() {{ return v1; }},
        function() {{ return v2; }},
        function() {{ return v3; }},
    ];
    var writers = [
        function(x) {{ v0 = x; }},
        function(x) {{ v1 = x; }},
        function(x) {{ v2 = x; }},
        function(x) {{ v3 = x; }},
    ];
    var strictWriters = [
        function(x) {{ "use strict"; v0 = x; }},
        function(x) {{ "use strict"; v1 = x; }},
        function(x) {{ "use strict"; v2 = x; }},
        function(x) {{ "use strict"; v3 = x; }},
    ];
    function safeCall(f, x) {{
        try {{ return String(f(x)); }} catch (e) {{ return e.name; }}
    }}
    function churn() {{
        var arr = [];
        for (var j = 0; j < 80; j++) {{
            arr.push({{ a: j, b: [j, j + 1] }});
        }}
        return arr.length;
    }}

    G.v0 = 10;
    G.v1 = 20;
    G.v2 = 30;
    G.v3 = 40;
    for (var w = 0; w < 2500; w++) {{
        for (var i = 0; i < 4; i++) {{
            writers[i](w + i);
            readers[i]();
            strictWriters[i](w + i + 1);
        }}
    }}

    for (var step = 0; step < 260; step++) {{
        var op = next() % 13;
        var idx = next() % 4;
        var key = names[idx];
        var val = (next() % 1000) + 0.25;
        try {{
            if (op === 0) {{
                var k = "dyn_" + seed + "_" + (dynCount++);
                G[k] = {{ v: val }};
            }} else if (op === 1) {{
                var o = {{}};
                o["oa_" + seed + "_" + (dynCount++)] = step;
                Object.assign(G, o);
            }} else if (op === 2) {{
                Reflect.set(G, "rf_" + seed + "_" + (dynCount++), step);
            }} else if (op === 3) {{
                var dkey = "dp_" + seed + "_" + (dynCount++);
                Object.defineProperty(G, dkey, {{ value: step, writable: true, enumerable: true, configurable: true }});
            }} else if (op === 4) {{
                var evkey = "ev_" + seed + "_" + (dynCount++);
                (0, eval)("var " + evkey + " = " + step + ";");
            }} else if (op === 5) {{
                var fkey = "fn_" + seed + "_" + (dynCount++);
                (0, eval)("function " + fkey + "() {{ return " + step + "; }}");
            }} else if (op === 6) {{
                delete G[key];
                if (dynCount > 2) {{
                    var rm = "dyn_" + seed + "_" + (next() % dynCount);
                    delete G[rm];
                }}
            }} else if (op === 7) {{
                Object.defineProperty(G, key, {{ value: val, writable: false, configurable: true, enumerable: true }});
            }} else if (op === 8) {{
                Object.defineProperty(G, key, {{ value: val, writable: true, configurable: true, enumerable: true }});
            }} else if (op === 9) {{
                Object.defineProperty(G, key, {{
                    get: function() {{ accLog++; return 77 + step; }},
                    set: function(x) {{ accLog += 100; }},
                    configurable: true,
                    enumerable: true
                }});
            }} else if (op === 10) {{
                Object.prototype["pp_" + idx] = step;
                delete Object.prototype["pp_" + idx];
            }} else if (op === 11) {{
                Reflect.set(G, key, val);
                Object.assign(G, {{ [key]: val + 1 }});
            }} else {{
                churn();
            }}
        }} catch (e) {{
            if (step % 4 === 0) out.push("op_err:" + step + ":" + e.name);
        }}

        var r1 = safeCall(readers[idx]);
        var w1 = safeCall(writers[idx], val);
        var sw1 = safeCall(strictWriters[idx], val + 2);
        var r2 = safeCall(readers[idx]);
        if (step % 4 === 0) {{
            out.push(step + ":" + idx + ":" + r1 + ":" + w1 + ":" + sw1 + ":" + r2 + ":" + accLog);
        }}
        if (step === 180) {{
            Object.seal(G);
        }}
        if (step === 220) {{
            Object.preventExtensions(G);
        }}
    }}
    console.log(out.join("|"));
}})({seed});
"#
    )
}

#[test]
fn seeded_global_var_ptr_stress_matches_interp() -> EcmaResult<()> {
    let seeds = [
        0x1234_5678,
        0x9E37_79B9,
        0xDEAD_BEEF,
        0xCAFE_BABE,
        0x00C0_FFEE,
        0x55AA_55AA,
        0x2468_ACE0,
        0x7F4A_7C15,
    ];
    for seed in seeds {
        let script = seeded_global_stress_js(seed);
        let interp = run_console(&script, nojit_config(), false)?;
        for (mode, cfg) in [
            ("default", VmConfig::default()),
            (
                "sync",
                VmConfig {
                    hot_threshold: 20,
                    sync_jit: true,
                    ..VmConfig::default()
                },
            ),
        ] {
            let got = run_console(&script, cfg, true)?;
            assert_eq!(got, interp, "seed {seed:#x} mismatch in mode {mode}");
        }
    }
    Ok(())
}

#[test]
fn multi_realm_global_var_ptr_isolation() -> EcmaResult<()> {
    let script = r#"
var x = 100;
function rx() { return x; }
function wx(v) { x = v; }
for (var i = 0; i < 4000; i++) { wx(i); rx(); }
for (var k = 0; k < 500; k++) { globalThis["mr_" + k] = k; }
wx(42.5);
rx();
"#;
    let mut host = Realm::with_config(VmConfig {
        hot_threshold: 20,
        sync_jit: true,
        ..VmConfig::default()
    })?;
    let r1 = host.create_realm()?;
    let v0 = host.eval(script)?;
    let v1 = host.eval_in_realm(
        r1,
        r#"
var x = 900;
function rx() { return x; }
function wx(v) { x = v; }
for (var i = 0; i < 4000; i++) { wx(i + 1000); rx(); }
for (var k = 0; k < 500; k++) { globalThis["mr_" + k] = k; }
wx(999.5);
rx();
"#,
    )?;
    assert_eq!(v0.as_number(), Some(42.5));
    assert_eq!(v1.as_number(), Some(999.5));

    // Mutate realm 0 and verify realm 1 is unaffected, and vice versa.
    host.eval("wx(123.25);")?;
    assert_eq!(host.eval("rx()")?.as_number(), Some(123.25));
    assert_eq!(host.eval_in_realm(r1, "rx()")?.as_number(), Some(999.5));
    host.eval_in_realm(r1, "wx(777.75);")?;
    assert_eq!(host.eval("rx()")?.as_number(), Some(123.25));
    assert_eq!(host.eval_in_realm(r1, "rx()")?.as_number(), Some(777.75));
    Ok(())
}
