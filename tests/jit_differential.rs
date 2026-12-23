//! Differential stress test: generated programs must give the same result
//! interpreted and under every JIT configuration.

use ecmar::{Realm, VmConfig};

/// Number of generated programs.
const PROGRAMS: u64 = 64;

/// Small deterministic generator (SplitMix64).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn pick<'a>(&mut self, items: &[&'a str]) -> &'a str {
        items[(self.next() % items.len() as u64) as usize]
    }
}

/// Loop body statements. `@i` is the loop variable and `@n` the loop bound.
const STATEMENTS: &[&str] = &[
    "r0 = (r0 + helper0(@i)) | 0;",
    "r1 = r1 + @i * 0.5;",
    "var key = 'k' + (@i % 5); dict[key] = 1;",
    "var key = 'n' + @i % 3; dict[key] = (dict[key] || 0) + 1;",
    "r2 = 'x' + @i;",
    "r2 = @i + 'y' + r0;",
    "r2 = r2.length + @i;",
    "log += @i % 10;",
    "r3.a = (r3.a + @i) | 0;",
    "r3 = {a: @i, b: r0};",
    "r3.b = 'b' + @i;",
    "r0 = (r0 + helper1(r3).length) | 0;",
    "r0 = (r0 + r3.a) | 0; r2 = typeof r3.b;",
    "r4[@i % 4] = r0 + @i;",
    "if (r4.length < 20) r4.push(@i); else r4.pop();",
    "r0 = (r0 + r4[@i % r4.length]) | 0;",
    "ta[@i % 16] = @i * 1000003 * 3000;",
    "ta[@i % 16] = r1 * 4294967296.5 + @i;",
    "tu[@i % 16] = -@i - 1;",
    "tu[(@i + 3) % 16] = @i * 4000000000;",
    "tb[@i % 16] = @i * 999999999999;",
    "tb[3] = -@i * 100.5; ta[2] = 2147483648 + @i;",
    "tf[@i % 16] = r1 / 3;",
    "td[@i % 16] = r0 + 0.25;",
    "r0 = (r0 + ta[@i % 16] + tu[(@i + 1) % 16] + tb[2]) | 0;",
    "r1 = r1 + tf[@i % 16] + td[5];",
    "try { r0 = (r0 + thrower(@i)) | 0; } catch (e) { r1 = r1 + e; log += 'c'; }",
    "var u = 'before'; try { u = 'in' + @i; thrower(@i); u = @i; } catch (e) { u = u + '!'; } r2 = u;",
    "if (@i % 97 === 96) continue;",
    "if (@i === @n - 5) break;",
    "var t = @i * 2 + 1; r0 = (r0 ^ t) | 0;",
    "r1 = -r1; r1 = r1 + 1;",
    "r0 = r0 + 2000000000; r5 = r0; r0 = r0 | 0;",
    "var x = [@i, r0]; r0 = (x[0] + x[1]) | 0;",
    "var o = {p: 'p' + @i, q: @i}; r2 = o.p; r0 = (r0 + o.q) | 0;",
    "var o = {p: @i + 0.5, q: r1}; r5 = o.p + o.q;",
    "if (@i > (@n >> 1)) r5 = 's' + @i; else r5 = @i;",
    "r5 = r5 + 1;",
    "r0 += (@i & 1) ? 1 : 2;",
    "var w = @i; w = 'w' + w; dict[w.length] = w;",
    "r0 = (r0 + (r2 === 'x1' ? 1 : 0) + (@i < r1 ? 1 : 0)) | 0;",
    "for (var k = 0; k < 3; k++) { r0 = (r0 + k + @i) | 0; }",
    "r0 = (r0 + Math.floor(r1 % 7) + Math.imul(@i, 3)) | 0;",
];

/// Builds program `seed`: two or three loops over shared, reused variables.
fn program(seed: u64) -> String {
    let mut rng = Rng(seed);
    let mut body = String::new();
    let loops = 2 + rng.next() % 2;
    for l in 0..loops {
        // A few programs run a first loop long enough for a background OSR.
        let bound = if l == 0 && seed % 16 == 7 {
            "40000"
        } else {
            rng.pick(&["5", "90", "1100", "2500"])
        };
        let var = format!("i{l}");
        body.push_str(&format!(
            "for (var {var} = 0; {var} < {bound}; {var}++) {{\n"
        ));
        let statements = 1 + rng.next() % 4;
        for _ in 0..statements {
            let s = rng
                .pick(STATEMENTS)
                .replace("@i", &var)
                .replace("@n", bound);
            body.push_str("  ");
            body.push_str(&s);
            body.push('\n');
        }
        body.push_str("}\n");
    }
    format!(
        "function helper0(x) {{ return (x * 3 + 1) | 0; }}
function helper1(o) {{ return '' + o.a + o.b; }}
function thrower(i) {{ if (i % 37 === 36) throw i; return i; }}
function run() {{
var r0 = 0, r1 = 1.5, r2 = 's', r3 = {{a: 1, b: 2}}, r4 = [1, 2, 3], r5 = 0, dict = {{}}, log = '';
var ta = new Int32Array(16), tu = new Uint32Array(16), tb = new Uint8Array(16);
var tf = new Float32Array(16), td = new Float64Array(16);
{body}return JSON.stringify([r0, r1, r2, r3, r4, r5, dict, log.length, log.slice(-40),
  Array.from(ta).join(), Array.from(tu).join(), Array.from(tb).join(),
  Array.from(tf).join(), Array.from(td).join()]);
}}
var first = run(), second = run(), third = run();
first + '|' + (second === first) + '|' + (third === first);
"
    )
}

fn outcome(source: &str, config: VmConfig) -> String {
    let mut realm = match Realm::with_config(config) {
        Ok(realm) => realm,
        Err(err) => return format!("realm: {err}"),
    };
    match realm.eval(source) {
        Ok(value) => realm.format_value(value),
        Err(err) => format!("error: {err}"),
    }
}

fn interpreter() -> VmConfig {
    VmConfig {
        hot_threshold: u32::MAX,
        baseline_threshold: u32::MAX,
        jit_loop_free_threshold: u32::MAX,
        max_jit_code_bytes: 0,
        ..VmConfig::default()
    }
}

fn jit_configs() -> [(&'static str, VmConfig); 4] {
    [
        (
            "sync",
            VmConfig {
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "low thresholds",
            VmConfig {
                sync_jit: true,
                hot_threshold: 2,
                baseline_threshold: 1,
                jit_loop_free_threshold: 2,
                ..VmConfig::default()
            },
        ),
        (
            "optimizing only",
            VmConfig {
                sync_jit: true,
                hot_threshold: 50,
                baseline_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
        ("default", VmConfig::default()),
    ]
}

#[test]
fn generated_programs_match_the_interpreter() {
    let mut mismatches = Vec::new();
    for seed in 0..PROGRAMS {
        let source = program(seed);
        let want = outcome(&source, interpreter());
        for (name, config) in jit_configs() {
            let got = outcome(&source, config);
            if got != want {
                mismatches.push(format!(
                    "seed {seed} [{name}]\n want {want:.300}\n got  {got:.300}\n{source}"
                ));
                break;
            }
        }
    }
    assert!(
        mismatches.is_empty(),
        "{} mismatching programs:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
}

#[test]
fn string_key_after_a_hot_loop_survives_osr() {
    let source = "function area(o) { return (o.w * o.h + o.kind) | 0; }
var shapes = [];
for (var i = 0; i < 48; i++) shapes.push({w: i + 1, h: (i * 3) % 17, kind: i % 5});
function run() {
  var sum = 0;
  for (var i = 0; i < 100000; i++) sum = (sum + area(shapes[(i * 7) % 48])) | 0;
  var dict = {};
  for (var j = 0; j < 4; j++) { var key = 'k' + j; dict[key] = 1; }
  return JSON.stringify(dict);
}
run();";
    let want = r#"{"k0":1,"k1":1,"k2":1,"k3":1}"#;
    for (name, config) in jit_configs() {
        assert_eq!(outcome(source, config), want, "{name}");
    }
}
