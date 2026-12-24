//! Integration tests for Plan 10 item H (template strings via `OpCode::ConcatN`).

use ecmar::{EcmaResult, Realm, VmConfig};

fn run_with_config(source: &str, config: VmConfig) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    let value = realm.eval(source)?;
    realm.drain_microtasks()?;
    Ok(realm.format_value(value))
}

fn modes() -> [(&'static str, VmConfig); 4] {
    [
        (
            "hot_50",
            VmConfig {
                hot_threshold: 50,
                ..VmConfig::default()
            },
        ),
        (
            "hot_50_sync",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "nojit",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
        ),
        (
            "nobase_sync_hot_50",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                baseline_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
    ]
}

fn assert_all_modes(source: &str, expected: &str) -> EcmaResult<()> {
    for (name, cfg) in modes() {
        let got = run_with_config(source, cfg)?;
        assert_eq!(got, expected, "mode {name} mismatch");
    }
    Ok(())
}

#[test]
fn hot_template_ints_floats_primitives() -> EcmaResult<()> {
    let src = r#"
        function fmt(a, b, c, d, e, f, g) {
            return `${a}|${b}|${c}|${d}|${e}|${f}|${g}`;
        }
        let last = "";
        let total = 0;
        for (let i = 0; i < 200; i++) {
            const s = fmt(0, i, -i, -2147483648, 1.5, i % 2 === 0, i % 3 === 0 ? null : undefined);
            total += s.length;
            if (i === 199) last = s;
        }
        const short = `<li class="${1}">${2}</li>`;
        `${last}::${total}::${short}`
    "#;
    let [(_, first_cfg), ..] = modes();
    let first = run_with_config(src, first_cfg)?;
    assert!(first.starts_with("0|199|-199|-2147483648|1.5|false|undefined::"));
    assert!(first.ends_with("::<li class=\"1\">2</li>"));
    assert_all_modes(src, &first)
}

#[test]
fn template_left_to_right_side_effects_and_throws() -> EcmaResult<()> {
    let src = r#"
        const log = [];
        function mk(label, val, shouldThrow) {
            return {
                toString() {
                    log.push(label);
                    if (shouldThrow) throw new Error("boom:" + label);
                    return val;
                }
            };
        }
        function render(a, b, c) {
            return `[${a},${b},${c}]`;
        }
        let last = "";
        for (let i = 0; i < 120; i++) {
            log.length = 0;
            last = render(mk("A", "1", false), mk("B", "2", false), mk("C", "3", false));
        }
        const order = log.join("");

        log.length = 0;
        let caught = "";
        try {
            render(mk("X", "1", false), mk("Y", "2", true), mk("Z", "3", false));
        } catch (e) {
            caught = e.message;
        }
        const throwOrder = log.join("");

        let symMulti = "";
        try {
            const sym = Symbol("s");
            `${"p"}${sym}${"q"}`;
        } catch (e) {
            symMulti = e.name;
        }

        let symSingle = "";
        try {
            const sym = Symbol("s");
            `${sym}`;
        } catch (e) {
            symSingle = e.name;
        }

        `${last}|${order}|${caught}|${throwOrder}|${symMulti}|${symSingle}`
    "#;
    assert_all_modes(src, "[1,2,3]|ABC|boom:Y|XY|TypeError|TypeError")
}

#[test]
fn template_utf8_and_lone_surrogates() -> EcmaResult<()> {
    let src = r#"
        function combine(a, b, c) {
            return `${a}:${b}:${c}`;
        }
        let s = "";
        let total = 0;
        for (let i = 0; i < 120; i++) {
            s = combine("héllo", "\uD800", "\uDC00");
            total += s.length;
        }
        const u0 = s.charCodeAt(6).toString(16);
        const u1 = s.charCodeAt(8).toString(16);
        const nonAscii = `日本語-${42}-🚀`;
        `${s.length}|${u0}|${u1}|${total}|${nonAscii}`
    "#;
    assert_all_modes(src, "9|d800|dc00|1080|日本語-42-🚀")
}

#[test]
fn template_short_medium_long_sizes() -> EcmaResult<()> {
    let src = r#"
        function build(tag, body, n) {
            return `<${tag}>${body}:${n}</${tag}>`;
        }
        const medBody = "x".repeat(120);
        const longBody = "y".repeat(320);
        let shortS = "";
        let medS = "";
        let longS = "";
        for (let i = 0; i < 150; i++) {
            shortS = build("a", "b", i);
            medS = build("div", medBody, i);
            longS = build("section", longBody, i);
        }
        const checkMed = medS.length === 135 && medS.startsWith("<div>") && medS.endsWith(":149</div>");
        const checkLong = longS.length === 343 && longS.startsWith("<section>") && longS.endsWith(":149</section>");
        `${shortS}|${shortS.length}|${checkMed}|${medS.length}|${checkLong}|${longS.length}`
    "#;
    assert_all_modes(src, "<a>b:149</a>|12|true|135|true|343")
}

#[test]
fn template_repro_12_hot_loop() -> EcmaResult<()> {
    let src = r#"
        let n = 0;
        for (let i = 0; i < 500; i++) {
            n += `<li class="${i & 3}">${i}</li>`.length;
        }
        n
    "#;
    let [(_, first_cfg), ..] = modes();
    let first = run_with_config(src, first_cfg)?;
    assert_all_modes(src, &first)
}

#[cfg(feature = "jit")]
#[test]
fn concat_n_fast_path_low_slow_entries() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        hot_threshold: 50,
        sync_jit: true,
        ..VmConfig::default()
    })?;
    realm.eval(
        r#"
function fmt(i, s) {
  return `a=${i}&b=${s}`;
}
for (let w = 0; w < 100; w++) {
  fmt(w, "ok");
}
"#,
    )?;
    let before = realm.stats().jit_slow_concat_n;
    let out = realm.eval(
        r#"
let last = "";
for (let i = 0; i < 2000; i++) {
  last = fmt(i, "ok");
}
last
"#,
    )?;
    let after = realm.stats().jit_slow_concat_n;
    let delta = after.saturating_sub(before);
    assert_eq!(realm.format_value(out), "a=1999&b=ok");
    assert!(
        delta < 20,
        "expected < 20 slow concat_n entries (< 1% of 2000), got {delta}"
    );
    Ok(())
}
