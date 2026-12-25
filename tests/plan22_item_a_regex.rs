//! Regression tests for Plan 22 Item A1: preserve lone surrogates and avoid
//! `U+FDD0` marker collisions when running `u`/`v`-flag RegExp operations.

use ecmar::{EcmaResult, Realm, VmConfig};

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

#[test]
fn lone_surrogate_repro_exact_utf16_units() -> EcmaResult<()> {
    let src = r#"
function h(s) {
  return Array.from({ length: s.length }, (_, i) => s.charCodeAt(i).toString(16)).join();
}
[
  h("\ud83dx".replace(/x/u, "y")),
  h("\ud83d-a".split(/-/u)[0]),
  h(/./u.exec("\ud83d")[0]),
  h("\ufdd0a".replace(/a/u, "b")),
  h("\ud83da".match(/.a/u)[0]),
].join(" | ")
"#;
    assert_eval_str(src, "d83d,79 | d83d | d83d | fdd0,62 | d83d,61")
}

#[test]
fn match_all_statics_groups_callbacks_and_v_flag() -> EcmaResult<()> {
    let src = r#"
function h(s) {
  return Array.from({ length: s.length }, (_, i) => s.charCodeAt(i).toString(16)).join();
}
const all = Array.from("\ud83da\ud83db".matchAll(/(?<ch>.)(?<t>[ab])/gu));
const allHex = all.map(m => [h(m[0]), h(m[1]), h(m.groups.ch), m.groups.t, m.index].join(":")).join(",");

const re = /(?<lead>.)x/u;
const execRes = re.exec("\ud83dx\udc00");
const staticCheck = [
  h(execRes[0]),
  h(execRes[1]),
  h(execRes.groups.lead),
  h(RegExp.lastMatch),
  h(RegExp.$1),
  h(RegExp.rightContext),
].join(",");

const cbParts = [];
const cbOut = "\ud83d-a".replace(/(?<lead>.)-/u, (m, g1, off, s, groups) => {
  cbParts.push([h(m), h(g1), h(groups.lead), off, h(s)].join(":"));
  return g1 + "!";
});

const repSubst = "\ud83dx\udc00".replace(/(.)x/u, "$`|$&|$1|$'");

const vMatch = "\ud83dx".match(/./gv);
const vHex = vMatch.map(h).join(",");

[allHex, staticCheck, cbParts.join(","), h(cbOut), h(repSubst), vHex].join(" | ")
"#;
    assert_eval_str(
        src,
        "d83d,61:d83d:d83d:a:0,d83d,62:d83d:d83d:b:2 | d83d,78,d83d,d83d,d83d,78,d83d,dc00 | d83d,2d:d83d:d83d:0:d83d,2d,61 | d83d,21,61 | 7c,d83d,78,7c,d83d,7c,dc00,dc00 | d83d,78",
    )
}

#[test]
fn u_fdd0_and_lone_surrogates_do_not_collide() -> EcmaResult<()> {
    let src = r#"
function h(s) {
  return Array.from({ length: s.length }, (_, i) => s.charCodeAt(i).toString(16)).join();
}
const fdd0VsLone = /\ufdd0/u.exec("\ud83d");
const fdd0InMixed = Array.from("\ufdd0\ud83d\ufdd0".matchAll(/\ufdd0/gu)).map(m => m.index + ":" + h(m[0])).join(",");
const loneVsFdd0 = /\ud83d/u.exec("\ufdd0");
const dotOnFdd0 = h(/./u.exec("\ufdd0")[0]);
const rangeOnFdd0 = /[\ud800-\udfff]/u.exec("\ufdd0");
const fdd0Direct = h(/\ufdd0/u.exec("\ufdd0")[0]);
const plane16Offset = /x/u.exec("\u{100000}\ud83dx").index;

[
  String(fdd0VsLone),
  fdd0InMixed,
  String(loneVsFdd0),
  dotOnFdd0,
  String(rangeOnFdd0),
  fdd0Direct,
  String(plane16Offset),
].join(" | ")
"#;
    assert_eval_str(src, "null | 0:fdd0,2:fdd0 | null | fdd0 | null | fdd0 | 3")
}
