//! Integration tests for Plan 08 item G (inline reads from dictionary-mode objects).

use ecmar::{EcmaResult, Realm, VmConfig};

fn run_with_config(source: &str, config: VmConfig) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    let value = realm.eval(source)?;
    Ok(realm.format_value(value))
}

fn modes() -> [(&'static str, VmConfig); 4] {
    [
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
        ("default", VmConfig::default()),
        (
            "sync_jit",
            VmConfig {
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "nobase_cranelift",
            VmConfig {
                sync_jit: true,
                hot_threshold: 50,
                baseline_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
    ]
}

fn assert_all_modes(script: &str, expected: &str) -> EcmaResult<()> {
    for (mode, config) in modes() {
        let got = run_with_config(script, config)?;
        if got != expected {
            return Err(ecmar::EcmaError::TypeError(format!(
                "mode {mode}: expected {expected:?}, got {got:?}"
            )));
        }
    }
    Ok(())
}

fn make_ns_preamble() -> &'static str {
    r#"
function makeDict(base, count) {
  const o = {};
  for (let i = 0; i < count; i++) {
    o["p" + i] = base + i;
  }
  return o;
}
"#
}

#[test]
fn dict_hot_read_and_value_overwrite() -> EcmaResult<()> {
    let script = format!(
        r#"{}
const NS = makeDict(0, 300);
function read42(o) {{
  return o.p42;
}}
let sum = 0;
for (let i = 0; i < 400; i++) {{
  sum += read42(NS);
}}
NS.p42 = 999;
let after = 0;
for (let i = 0; i < 400; i++) {{
  after += read42(NS);
}}
sum + "," + after;
"#,
        make_ns_preamble()
    );
    assert_all_modes(&script, "16800,399600")
}

#[test]
fn dict_delete_invalidates_inline_read() -> EcmaResult<()> {
    let script = format!(
        r#"{}
const NS = makeDict(0, 300);
function read42(o) {{
  return o.p42;
}}
function read200(o) {{
  return o.p200;
}}
let before = 0;
for (let i = 0; i < 400; i++) {{
  before += read42(NS) + read200(NS);
}}
delete NS.p42;
let undefCount = 0;
let p200After = 0;
for (let i = 0; i < 400; i++) {{
  if (read42(NS) === undefined) undefCount++;
  p200After += read200(NS);
}}
before + "," + undefCount + "," + p200After;
"#,
        make_ns_preamble()
    );
    assert_all_modes(&script, "96800,400,80000")
}

#[test]
fn dict_readd_and_convert_to_getter() -> EcmaResult<()> {
    let script = format!(
        r#"{}
const NS = makeDict(0, 300);
function read42(o) {{
  return o.p42;
}}
let warm = 0;
for (let i = 0; i < 400; i++) {{
  warm += read42(NS);
}}
delete NS.p42;
let calls = 0;
Object.defineProperty(NS, "p42", {{
  get() {{
    calls++;
    return 777;
  }},
  configurable: true,
  enumerable: true,
}});
let got = 0;
for (let i = 0; i < 200; i++) {{
  got += read42(NS);
}}
warm + "," + calls + "," + got;
"#,
        make_ns_preamble()
    );
    assert_all_modes(&script, "16800,200,155400")
}

#[test]
fn dict_growth_reallocation_stays_exact() -> EcmaResult<()> {
    let script = format!(
        r#"{}
const NS = makeDict(10, 300);
function readPair(o) {{
  return o.p42 + o.p299;
}}
let before = 0;
for (let i = 0; i < 400; i++) {{
  before += readPair(NS);
}}
for (let i = 300; i < 600; i++) {{
  NS["p" + i] = i * 2;
}}
let after = 0;
for (let i = 0; i < 400; i++) {{
  after += readPair(NS);
}}
before + "," + after + "," + NS.p599;
"#,
        make_ns_preamble()
    );
    assert_all_modes(&script, "144400,144400,1198")
}

#[test]
fn dict_object_identity_guard_handles_second_dict() -> EcmaResult<()> {
    let script = format!(
        r#"{}
const NS1 = makeDict(0, 300);
const NS2 = makeDict(1000, 300);
function read42(o) {{
  return o.p42;
}}
let s1 = 0;
for (let i = 0; i < 300; i++) {{
  s1 += read42(NS1);
}}
const v2 = read42(NS2);
const v1 = read42(NS1);
s1 + "," + v2 + "," + v1;
"#,
        make_ns_preamble()
    );
    assert_all_modes(&script, "12600,1042,42")
}

#[test]
fn dict_freeze_keeps_reads_exact() -> EcmaResult<()> {
    let script = format!(
        r#"{}
const NS = makeDict(1, 300);
function read42(o) {{
  return o.p42;
}}
let before = 0;
for (let i = 0; i < 300; i++) {{
  before += read42(NS);
}}
Object.freeze(NS);
let after = 0;
for (let i = 0; i < 300; i++) {{
  after += read42(NS);
}}
before + "," + after;
"#,
        make_ns_preamble()
    );
    assert_all_modes(&script, "12900,12900")
}

#[test]
fn dict_ic_survives_gc_of_dead_dict() -> EcmaResult<()> {
    let script = format!(
        r#"{}
function read42(o) {{
  return o.p42;
}}
let wr;
(function () {{
  const tmp = makeDict(5, 300);
  wr = new WeakRef(tmp);
  let s = 0;
  for (let i = 0; i < 400; i++) {{
    s += read42(tmp);
  }}
  if (s !== 18800) throw new Error("bad warm sum: " + s);
}})();
let garbage = [];
for (let i = 0; i < 400; i++) {{
  garbage.push(makeDict(100, 120));
  if (i % 50 === 0) garbage.length = 0;
}}
const fresh = makeDict(500, 300);
let out = 0;
for (let i = 0; i < 400; i++) {{
  out += read42(fresh);
}}
out + "," + (typeof wr.deref() === "object" || wr.deref() === undefined);
"#,
        make_ns_preamble()
    );
    assert_all_modes(&script, "216800,true")
}
