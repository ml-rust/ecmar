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
    realm.set_verify_minor_gc_edges(true);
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

fn check_generated_program_range(range: std::ops::Range<u64>) {
    let mut mismatches = Vec::new();
    for seed in range {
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
fn generated_programs_match_the_interpreter_00_07() {
    check_generated_program_range(0..8);
}

#[test]
fn generated_programs_match_the_interpreter_08_15() {
    check_generated_program_range(8..16);
}

#[test]
fn generated_programs_match_the_interpreter_16_23() {
    check_generated_program_range(16..24);
}

#[test]
fn generated_programs_match_the_interpreter_24_31() {
    check_generated_program_range(24..32);
}

#[test]
fn generated_programs_match_the_interpreter_32_39() {
    check_generated_program_range(32..40);
}

#[test]
fn generated_programs_match_the_interpreter_40_47() {
    check_generated_program_range(40..48);
}

#[test]
fn generated_programs_match_the_interpreter_48_55() {
    check_generated_program_range(48..56);
}

#[test]
fn generated_programs_match_the_interpreter_56_63() {
    check_generated_program_range(56..PROGRAMS);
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

fn assert_matches_expected(label: &str, source: &str, expected: &str) {
    let interp = outcome(source, interpreter());
    assert_eq!(interp, expected, "{label} [interpreter]");
    for (name, config) in jit_configs() {
        let got = outcome(source, config);
        assert_eq!(got, expected, "{label} [{name}]");
    }
}

#[test]
fn repro_getters_match_expected() {
    let cases: &[(&str, &str, &str)] = &[
        (
            "g_call",
            "function h(){return 5} var o={get v(){return h()}};
var bad=0,first=-1;function t(o){return o.v}
for(var i=0;i<300;i++){var v=t(o);if(v!==5){bad++;if(first<0)first=i}}
'call: bad='+bad+' first='+first;",
            "call: bad=0 first=-1",
        ),
        (
            "g_clos",
            "var z=5;var o={get v(){return z}};
var bad=0,first=-1;function t(o){return o.v}
for(var i=0;i<300;i++){var v=t(o);if(v!==5){bad++;if(first<0)first=i}}
'clos: bad='+bad+' first='+first;",
            "clos: bad=0 first=-1",
        ),
        (
            "g_cls",
            "class C{get v(){return 5}} var o=new C();
var bad=0,first=-1;function t(o){return o.v}
for(var i=0;i<300;i++){var v=t(o);if(v!==5){bad++;if(first<0)first=i}}
'cls: bad='+bad+' first='+first;",
            "cls: bad=0 first=-1",
        ),
        (
            "g_clsthis",
            "class C{constructor(){this.x=5} get v(){return this.x}} var o=new C();
var bad=0,first=-1;function t(o){return o.v}
for(var i=0;i<300;i++){var v=t(o);if(v!==5){bad++;if(first<0)first=i}}
'clsthis: bad='+bad+' first='+first;",
            "clsthis: bad=0 first=-1",
        ),
        (
            "g_clswrite",
            "class C{constructor(){this.n=0} get v(){this.n++;return 5}} var o=new C();
var bad=0,first=-1;function t(o){return o.v}
for(var i=0;i<300;i++){var v=t(o);if(v!==5){bad++;if(first<0)first=i}}
'clswrite: bad='+bad+' first='+first+' n='+o.n;",
            "clswrite: bad=0 first=-1 n=300",
        ),
        (
            "g_def",
            "var o={};Object.defineProperty(o,'v',{get:function(){return 5}});
var bad=0,first=-1;function t(o){return o.v}
for(var i=0;i<300;i++){var v=t(o);if(v!==5){bad++;if(first<0)first=i}}
'def: bad='+bad+' first='+first;",
            "def: bad=0 first=-1",
        ),
        (
            "g_globval",
            "var o=this;o.v=5;
var bad=0,first=-1;function t(o){return o.v}
for(var i=0;i<300;i++){var v=t(o);if(v!==5){bad++;if(first<0)first=i}}
'globval: bad='+bad+' first='+first;",
            "globval: bad=0 first=-1",
        ),
        (
            "g_lit",
            "var o={get v(){return 5}};
var bad=0,first=-1;function t(o){return o.v}
for(var i=0;i<300;i++){var v=t(o);if(v!==5){bad++;if(first<0)first=i}}
'lit: bad='+bad+' first='+first;",
            "lit: bad=0 first=-1",
        ),
        (
            "g_lit_calc",
            "var o={x:4,get v(){return this.x+1}};
var bad=0,first=-1;function t(o){return o.v}
for(var i=0;i<300;i++){var v=t(o);if(v!==5){bad++;if(first<0)first=i}}
'lit_calc: bad='+bad+' first='+first;",
            "lit_calc: bad=0 first=-1",
        ),
        (
            "g_lit_this",
            "var o={x:5,get v(){return this.x}};
var bad=0,first=-1;function t(o){return o.v}
for(var i=0;i<300;i++){var v=t(o);if(v!==5){bad++;if(first<0)first=i}}
'lit_this: bad='+bad+' first='+first;",
            "lit_this: bad=0 first=-1",
        ),
        (
            "g_lit_write",
            "var o={n:0,get v(){this.n++;return 5}};
var bad=0,first=-1;function t(o){return o.v}
for(var i=0;i<300;i++){var v=t(o);if(v!==5){bad++;if(first<0)first=i}}
'lit_write: bad='+bad+' first='+first+' n='+o.n;",
            "lit_write: bad=0 first=-1 n=300",
        ),
        (
            "g_priv",
            "class C{#x=5;get v(){return this.#x}} var o=new C();
var bad=0,first=-1;function t(o){return o.v}
for(var i=0;i<300;i++){var v=t(o);if(v!==5){bad++;if(first<0)first=i}}
'priv: bad='+bad+' first='+first;",
            "priv: bad=0 first=-1",
        ),
        (
            "g_proto",
            "var o=Object.create({get v(){return 5}});
var bad=0,first=-1;function t(o){return o.v}
for(var i=0;i<300;i++){var v=t(o);if(v!==5){bad++;if(first<0)first=i}}
'proto: bad='+bad+' first='+first;",
            "proto: bad=0 first=-1",
        ),
        (
            "glob",
            "var w=this;Object.defineProperty(w,'foo',{get:function(){return 5},configurable:true});
var bad=0,first=-1;for(var i=0;i<100;++i){if(w.foo!==5){bad++;if(first<0)first=i}}
var top='top-level bad='+bad+' first='+first;
var fn=(function(){var bad=0,first=-1;for(var i=0;i<3000;++i){if(w.foo!==5){bad++;if(first<0)first=i}}return 'fn bad='+bad+' first='+first})();
top+' | '+fn;",
            "top-level bad=0 first=-1 | fn bad=0 first=-1",
        ),
        (
            "iter",
            "var obj={[Symbol.iterator](){return{index:0,next(){return{value:this.val,done:this.isDone}},isDone:false,get val(){this.index++;if(this.index>7){this.isDone=true}return 1<<this.index}}}};
var it=obj[Symbol.iterator](),n=0,log=[];
while(n<40){var r=it.next();n++;log.push(r.value+':'+r.done);if(r.done)break}
n+' '+log.join(' ');",
            "8 2:false 4:false 8:false 16:false 32:false 64:false 128:false 256:true",
        ),
        (
            "setg",
            "var hits=0,o={set v(x){hits++}};function s(o,i){o.v=i} for(var i=0;i<300;i++)s(o,i);var a='setter literal hits='+hits;
hits=0;var p=this;Object.defineProperty(p,'q',{set:function(x){hits++}});function s2(o,i){o.q=i} for(var i=0;i<300;i++)s2(p,i);
a+' | setter global hits='+hits;",
            "setter literal hits=300 | setter global hits=300",
        ),
    ];

    for (label, source, expected) in cases {
        assert_matches_expected(label, source, expected);
    }
}

#[test]
fn repro_arrays_and_addobj_match_expected() {
    assert_matches_expected(
        "frz",
        "function s(o,i){o[0]=i} function g(o){return o[0]}
var f=Object.freeze([1,2]);for(var i=0;i<6000;i++)s(f,i);
var a=[1,2];Object.defineProperty(a,0,{value:5,writable:false});for(var i=0;i<6000;i++)s(a,i);
var h=[1,2];Object.defineProperty(h,0,{get(){return 'e'}});var b=0;for(var i=0;i<6000;i++)if(g(h)!=='e')b++;
var q=Object.preventExtensions([1]);function p(o){try{o.push(1)}catch(e){}}for(var i=0;i<6000;i++)p(q);
'frozen after '+f[0]+' | readonly elem '+a[0]+' | getter elem bad='+b+' | nonext push len '+q.length;",
        "frozen after 1 | readonly elem 5 | getter elem bad=0 | nonext push len 1",
    );

    assert_matches_expected(
        "addobj",
        "function add(a,b){return a+b}
function run(n,mk){var bad=0,first=-1,ex;for(var i=0;i<6000;i++){var r=mk(i);if(r!==n){bad++;if(first<0){first=i;ex=String(r)}}}return 'bad='+bad+' first='+first+' got='+ex}
var o={valueOf(){return 3}},d=[1],e={};
'obj+1 '+run(4,function(){return add(o,1)})+' | arr+1 '+run('11',function(){return add(d,1)})+' | {}+1 '+run('[object Object]1',function(){return add(e,1)})+' | und+1 '+run(true,function(){return add(undefined,1)!==add(undefined,1)});",
        "obj+1 bad=0 first=-1 got=undefined | arr+1 bad=0 first=-1 got=undefined | {}+1 bad=0 first=-1 got=undefined | und+1 bad=0 first=-1 got=undefined",
    );
}

#[test]
fn repro_numbers_match_expected() {
    let source = "var out=[];function t(n,f){var r;try{r=String(f())}catch(e){r='!'+e.name}out.push(n+'='+r)}
var fns=Object.getOwnPropertyNames(Math).filter(function(k){return typeof Math[k]==='function'&&k!=='random'&&k!=='sumPrecise'&&k!=='f16round'}).sort();
var mathBad=[];fns.forEach(function(k){var a,b;try{a=String(Math[k](10n,2))}catch(e){a='!'+e.name}try{b=String(Math[k](Symbol(),2))}catch(e){b='!'+e.name}if(a!=='!TypeError')mathBad.push(k+':bigint='+a);if(b!=='!TypeError')mathBad.push(k+':symbol='+b)});
out.push('mathBad='+mathBad.join(','));
t('1.45p3',function(){return (1.45).toPrecision(3)});
t('1.45f3',function(){return (1.45).toFixed(3)});
t('1.45e3',function(){return (1.45).toExponential(3)});
t('8.345p2',function(){return (8.345).toPrecision(2)});
t('8.345f2',function(){return (8.345).toFixed(2)});
t('8.345e2',function(){return (8.345).toExponential(2)});
t('8.345p3',function(){return (8.345).toPrecision(3)});
t('1.005f2',function(){return (1.005).toFixed(2)});
t('1**NaN',function(){return 1**NaN});
t('(-1)**Infinity',function(){var a=-1,b=Infinity;return a**b});
out.join(' | ');";
    assert_matches_expected(
        "num",
        source,
        "mathBad= | 1.45p3=1.45 | 1.45f3=1.450 | 1.45e3=1.450e+0 | 8.345p2=8.3 | 8.345f2=8.35 | 8.345e2=8.35e+0 | 8.345p3=8.35 | 1.005f2=1.00 | 1**NaN=NaN | (-1)**Infinity=NaN",
    );
}

const GENERATED_CASES: &[(&str, &str, &str, &str)] = &[
    (
        "readonly_set",
        "var o=Object.defineProperty({},'v',{value:1,writable:false})",
        "o.v=i;return o.v",
        "749690560 1 | 1 | 1 | 1 | 1 | 1 | 1",
    ),
    (
        "readonly_inc",
        "var o=Object.defineProperty({},'v',{value:1,writable:false})",
        "o.v++;return o.v",
        "749690560 1 | 1 | 1 | 1 | 1 | 1 | 1",
    ),
    (
        "readonly_strict",
        "var o=Object.defineProperty({},'v',{value:1,writable:false})",
        "'use strict';try{o.v=i;return 'no throw'}catch(e){return e.name}",
        "1359477376 TypeError | TypeError | TypeError | TypeError | TypeError | TypeError | TypeError",
    ),
    (
        "frozen_set",
        "var o=Object.freeze({v:1})",
        "o.v=i;return o.v",
        "749690560 1 | 1 | 1 | 1 | 1 | 1 | 1",
    ),
    (
        "frozen_add",
        "var o=Object.freeze({v:1})",
        "o.w=i;return o.w",
        "2079194112 undefined | undefined | undefined | undefined | undefined | undefined | undefined",
    ),
    (
        "freeze_mid",
        "var o={v:0}",
        "if(i===150)Object.freeze(o);o.v=i;return o.v",
        "-173529711 0 | 1 | 2 | 20 | 149 | 149 | 149",
    ),
    (
        "nonext_add",
        "var o=Object.preventExtensions({v:1})",
        "o.w=i;return o.w",
        "2079194112 undefined | undefined | undefined | undefined | undefined | undefined | undefined",
    ),
    (
        "getter_inc",
        "var n=0;var o={get v(){return n},set v(x){n=x}}",
        "o.v++;return o.v",
        "-1507420537 1 | 2 | 3 | 21 | 150 | 152 | 300",
    ),
    (
        "getter_plus",
        "var n=0;var o={get v(){return n},set v(x){n=x}}",
        "o.v+=2;return n",
        "-729565224 2 | 4 | 6 | 42 | 300 | 304 | 600",
    ),
    (
        "getter_only_set",
        "var o={get v(){return 7}}",
        "o.v=i;return o.v",
        "-1700430016 7 | 7 | 7 | 7 | 7 | 7 | 7",
    ),
    (
        "data_to_getter",
        "var o={v:1}",
        "if(i===150)Object.defineProperty(o,'v',{get(){return 'g'}});return o.v",
        "-525367040 1 | 1 | 1 | 1 | 1 | g | g",
    ),
    (
        "getter_to_data",
        "var o={get v(){return 'g'}}; Object.defineProperty(o,'v',{configurable:true})",
        "if(i===150)Object.defineProperty(o,'v',{value:9,configurable:true});return o.v",
        "-649272320 g | g | g | g | g | 9 | 9",
    ),
    (
        "delete_mid",
        "var o={a:1,v:2,b:3}",
        "if(i===150)delete o.v;return o.v",
        "-321219904 2 | 2 | 2 | 2 | 2 | undefined | undefined",
    ),
    (
        "delete_readd",
        "var o={a:1,v:2}",
        "delete o.v;o.v=i;return o.v",
        "1056105788 0 | 1 | 2 | 20 | 149 | 151 | 299",
    ),
    (
        "proto_shadow",
        "var p={v:'p'};var o=Object.create(p)",
        "if(i===150)o.v='own';return o.v",
        "144952000 p | p | p | p | p | own | own",
    ),
    (
        "proto_change",
        "var p={v:'p'};var o=Object.create(p)",
        "if(i===150)p.v='q';return o.v",
        "-1616476832 p | p | p | p | p | q | q",
    ),
    (
        "proto_getter",
        "var p={v:'p'};var o=Object.create(p)",
        "if(i===150)Object.defineProperty(p,'v',{get(){return 'pg'}});return o.v",
        "-723729286 p | p | p | p | p | pg | pg",
    ),
    (
        "proto_swap",
        "var o=Object.create({v:1})",
        "if(i===150)Object.setPrototypeOf(o,{v:2});return o.v",
        "487469088 1 | 1 | 1 | 1 | 1 | 2 | 2",
    ),
    (
        "proto_setter",
        "var h=0;var o=Object.create({set v(x){h+=x}})",
        "o.v=1;return h+','+Object.keys(o).length",
        "-1492049641 1,0 | 78293,0 | 1957783451,0 | -662662608,0 | 1354346383,0 | -2037843057,0 | -1492810569,0",
    ),
    (
        "proto_readonly",
        "var o=Object.create(Object.defineProperty({},'v',{value:1}))",
        "o.v=i;return o.v",
        "749690560 1 | 1 | 1 | 1 | 1 | 1 | 1",
    ),
    (
        "proto_delete",
        "var p={v:1};var o=Object.create(p)",
        "if(i===150)delete p.v;return o.v",
        "-1998763680 1 | 1 | 1 | 1 | 1 | undefined | undefined",
    ),
    (
        "class_getter_replaced",
        "class K{get v(){return 1}};var o=new K",
        "if(i===150)Object.defineProperty(K.prototype,'v',{get(){return 2}});return o.v",
        "487469088 1 | 1 | 1 | 1 | 1 | 2 | 2",
    ),
    (
        "arr_len_set",
        "var o=[1,2,3,4]",
        "o.length=2;o.push(i);return o.join()+o.length",
        "-1584088886 1,2,03 | 1,2,13 | 1,2,23 | 1,2,203 | 1,2,1493 | 1,2,1513 | 1,2,2993",
    ),
    (
        "arr_hole_proto",
        "var o=[1,,3];Array.prototype[1]='h'",
        "return o[1]",
        "-950739456 h | h | h | h | h | h | h",
    ),
    (
        "arr_oob",
        "var o=[1,2,3]",
        "return o[i%5]",
        "2113073536 1 | 2 | 3 | 1 | undefined | 2 | undefined",
    ),
    (
        "arr_neg",
        "var o=[1,2,3];o[-1]='n'",
        "return o[-1]",
        "894107264 n | n | n | n | n | n | n",
    ),
    (
        "arr_frozen",
        "var o=Object.freeze([1,2,3])",
        "o[0]=i;return o[0]",
        "749690560 1 | 1 | 1 | 1 | 1 | 1 | 1",
    ),
    (
        "arr_frozen_push",
        "var o=Object.freeze([1])",
        "try{o.push(i)}catch(e){return e.name}return o.length",
        "1359477376 TypeError | TypeError | TypeError | TypeError | TypeError | TypeError | TypeError",
    ),
    (
        "arr_getter_elem",
        "var o=[1,2];Object.defineProperty(o,0,{get(){return 'e'}})",
        "return o[0]",
        "-1873162816 e | e | e | e | e | e | e",
    ),
    (
        "arr_getter_method",
        "var o=[3];Object.defineProperty(o,'v',{get(){return this.length}})",
        "return o.v",
        "749690560 1 | 1 | 1 | 1 | 1 | 1 | 1",
    ),
    (
        "fn_props",
        "var o=function(){};Object.defineProperty(o,'v',{get(){return 'f'}})",
        "return o.v",
        "1297623168 f | f | f | f | f | f | f",
    ),
    (
        "fn_name_len",
        "var o=function zz(a,b){}",
        "return o.name+o.length",
        "1710632064 zz2 | zz2 | zz2 | zz2 | zz2 | zz2 | zz2",
    ),
    (
        "str_idx",
        "var o='héllo'",
        "return o[i%7]+o.length+o.charCodeAt(i%7)",
        "-328388658 h5104 | é5233 | l5108 | NaN | l5108 | o5111 | NaN",
    ),
    (
        "neg_zero",
        "var o={v:0}",
        "return 1/(o.v*-1)+','+1/(-o.v)+','+Object.is(-0,o.v*-i)",
        "-1096365744 -Infinity,-Infinity,true | -Infinity,-Infinity,true | -Infinity,-Infinity,true | -Infinity,-Infinity,true | -Infinity,-Infinity,true | -Infinity,-Infinity,true | -Infinity,-Infinity,true",
    ),
    (
        "int_ovf",
        "var o={v:2147483647}",
        "return (o.v+i)+','+(o.v*i)+','+((o.v+i)|0)",
        "848099600 2147483647,0,2147483647 | 2147483648,2147483647,-2147483648 | 2147483649,4294967294,-2147483647 | 2147483667,42949672940,-2147483629 | 2147483796,319975063403,-2147483500 | 2147483798,324270030697,-2147483498 | 2147483946,642097610453,-2147483350",
    ),
    (
        "mod_neg",
        "var o={v:-7}",
        "return (o.v%7)+','+1/(o.v%7)+','+(o.v%(i-150))",
        "1864698187 0,-Infinity,-7 | 0,-Infinity,-7 | 0,-Infinity,-7 | 0,-Infinity,-7 | 0,-Infinity,0 | 0,-Infinity,0 | 0,-Infinity,-7",
    ),
    (
        "shifts",
        "var o={v:-1}",
        "return (o.v>>>i)+','+(o.v<<i)+','+(o.v>>i)",
        "614902014 4294967295,-1,-1 | 2147483647,-2,-1 | 1073741823,-4,-1 | 4095,-1048576,-1 | 2047,-2097152,-1 | 511,-8388608,-1 | 2097151,-2048,-1",
    ),
    (
        "div",
        "var o={v:7}",
        "return (o.v/(i-150))+','+(i/2)",
        "-1828451739 -0.04666666666666667,0 | -0.04697986577181208,0.5 | -0.0472972972972973,1 | -0.05384615384615385,10 | -7,74.5 | 7,75.5 | 0.04697986577181208,149.5",
    ),
    (
        "nan_cmp",
        "var o={v:NaN}",
        "return (o.v<i)+''+(o.v>=i)+(o.v==o.v)+(o.v!==o.v)",
        "-2069088192 falsefalsefalsetrue | falsefalsefalsetrue | falsefalsefalsetrue | falsefalsefalsetrue | falsefalsefalsetrue | falsefalsefalsetrue | falsefalsefalsetrue",
    ),
    (
        "undef_arith",
        "var o={v:1}",
        "return o.zz+i",
        "-1942708544 NaN | NaN | NaN | NaN | NaN | NaN | NaN",
    ),
    (
        "str_num_add",
        "var o={v:'5'}",
        "return o.v+i+','+(o.v*i)+','+(o.v-i)",
        "-55787455 50,0,5 | 51,5,4 | 52,10,3 | 520,100,-15 | 5149,745,-144 | 5151,755,-146 | 5299,1495,-294",
    ),
    (
        "null_eq",
        "var o={v:null}",
        "return (o.v==undefined)+''+(o.v===undefined)+(o.v==0)",
        "-995304984 truefalsefalse | truefalsefalse | truefalsefalse | truefalsefalse | truefalsefalse | truefalsefalse | truefalsefalse",
    ),
    (
        "type_flip",
        "var o={v:1}",
        "if(i>150)o.v='s';if(i>200)o.v=1.5;if(i>250)o.v={valueOf(){return 3}};return o.v+1",
        "-110702266 2 | 2 | 2 | 2 | 2 | s1 | 4",
    ),
    (
        "bool_arith",
        "var o={v:true}",
        "return o.v+i+(o.v|0)",
        "-1878787940 2 | 3 | 4 | 22 | 151 | 153 | 301",
    ),
    (
        "valueof_order",
        "var l='';var o={v:{valueOf(){l+='a';return 1}},w:{valueOf(){l+='b';return 2}}}",
        "l='';var r=o.v+o.w;return l+r",
        "-1550582656 ab3 | ab3 | ab3 | ab3 | ab3 | ab3 | ab3",
    ),
    (
        "closure_loop",
        "var o=0",
        "var f=[];for(let k=0;k<3;k++)f.push(()=>k++);f[0]();return f[0]()+','+f[1]()+','+f[2]()",
        "741460224 1,1,2 | 1,1,2 | 1,1,2 | 1,1,2 | 1,1,2 | 1,1,2 | 1,1,2",
    ),
    (
        "tdz",
        "var o=0",
        "try{if(i>=0){x;let x=1}}catch(e){return e.name}",
        "-843341188 ReferenceError | ReferenceError | ReferenceError | ReferenceError | ReferenceError | ReferenceError | ReferenceError",
    ),
    (
        "try_finally",
        "var o=0",
        "var s='';for(var k=0;k<3;k++){try{if(k==1)continue;s+=k}finally{s+='f'}}return s",
        "1523793664 0ff2f | 0ff2f | 0ff2f | 0ff2f | 0ff2f | 0ff2f | 0ff2f",
    ),
    (
        "try_return",
        "var o={v:0}",
        "try{return o.v}finally{o.v=0;}",
        "1873871872 0 | 0 | 0 | 0 | 0 | 0 | 0",
    ),
    (
        "throw_catch",
        "var o={v:null}",
        "try{return o.v.x}catch(e){return e.name}",
        "1359477376 TypeError | TypeError | TypeError | TypeError | TypeError | TypeError | TypeError",
    ),
    (
        "switch_",
        "var o=0",
        "switch(i%4){case 0:return 'a';case 1:case 2:return 'b';default:return 'd'}",
        "-2017334335 a | b | b | a | b | d | d",
    ),
    (
        "spread_call",
        "function g(){return arguments.length+[].slice.call(arguments).join('')}var o=[1,2,3]",
        "return g(...o,i)",
        "1913692360 41230 | 41231 | 41232 | 412320 | 4123149 | 4123151 | 4123299",
    ),
    (
        "default_param",
        "function g(a,b=a+1){return a+','+b}var o=0",
        "return g(i)+g(i,undefined)+g(i,0)",
        "-878641270 0,10,10,0 | 1,21,21,0 | 2,32,32,0 | 20,2120,2120,0 | 149,150149,150149,0 | 151,152151,152151,0 | 299,300299,300299,0",
    ),
    (
        "destruct",
        "var o={a:1,b:{c:2}}",
        "var {a,b:{c},d=9}=o;return a+c+d",
        "657218092 12 | 12 | 12 | 12 | 12 | 12 | 12",
    ),
    (
        "opt_chain",
        "var o={v:null}",
        "return o.v?.x+','+(o.w??'n')",
        "-431128448 undefined,n | undefined,n | undefined,n | undefined,n | undefined,n | undefined,n | undefined,n",
    ),
    (
        "super_get",
        "class A{get v(){return this.k}}class B extends A{get v(){return super.v+1}}var o=new B;o.k=1",
        "return o.v",
        "-374490752 2 | 2 | 2 | 2 | 2 | 2 | 2",
    ),
    (
        "static_priv",
        "class A{static #c=0;static inc(){return ++A.#c}}var o=A",
        "return o.inc()",
        "-1507420537 1 | 2 | 3 | 21 | 150 | 152 | 300",
    ),
    (
        "instanceof_",
        "class A{}class B extends A{}var o=new B",
        "if(i===150)Object.setPrototypeOf(B.prototype,{});return (o instanceof A)+''+(o instanceof B)",
        "1151202504 truetrue | truetrue | truetrue | truetrue | truetrue | falsetrue | falsetrue",
    ),
    (
        "has_instance",
        "class A{static [Symbol.hasInstance](x){return x===1}}var o=A",
        "return (1 instanceof o)+''+(2 instanceof o)",
        "-463761472 truefalse | truefalse | truefalse | truefalse | truefalse | truefalse | truefalse",
    ),
    (
        "gen",
        "function*g(){var x=yield 1;yield x*2}var o=0",
        "var it=g();it.next();return it.next(i).value",
        "1706488910 0 | 2 | 4 | 40 | 298 | 302 | 598",
    ),
    (
        "ta_store",
        "var o=new Uint8Array(4)",
        "o[0]=i*3;o[1]=-i;o[9]=1;return o.join()+o[9]",
        "-2032851955 0,0,0,0undefined | 3,255,0,0undefined | 6,254,0,0undefined | 60,236,0,0undefined | 191,107,0,0undefined | 197,105,0,0undefined | 129,213,0,0undefined",
    ),
    (
        "ta_clamped",
        "var o=new Uint8ClampedArray(2)",
        "o[0]=i*2;o[1]=0.5+i;return o.join()",
        "1788954247 0,0 | 2,2 | 4,2 | 40,20 | 255,150 | 255,152 | 255,255",
    ),
    (
        "ta_float",
        "var o=new Float32Array(1)",
        "o[0]=i+0.1;return o[0].toPrecision(9)",
        "1781278951 0.100000001 | 1.10000002 | 2.09999990 | 20.1000004 | 149.100006 | 151.100006 | 299.100006",
    ),
    (
        "ta_u32",
        "var o=new Uint32Array(1)",
        "o[0]=-i;return o[0]",
        "-346680454 0 | 4294967295 | 4294967294 | 4294967276 | 4294967147 | 4294967145 | 4294966997",
    ),
    (
        "bigint",
        "var o={v:10n}",
        "return (o.v**20n+BigInt(i))+''",
        "-2031020426 100000000000000000000 | 100000000000000000001 | 100000000000000000002 | 100000000000000000020 | 100000000000000000149 | 100000000000000000151 | 100000000000000000299",
    ),
    (
        "proxy_get",
        "var o=new Proxy({},{get(t,k){return k}})",
        "return o.v",
        "490591360 v | v | v | v | v | v | v",
    ),
    (
        "symbol_key",
        "var y=Symbol();var o={[y]:1}",
        "o[y]++;return o[y]",
        "-1878787940 2 | 3 | 4 | 22 | 151 | 153 | 301",
    ),
    (
        "num_key",
        "var o={}",
        "o[i%3]=i;return Object.keys(o).join()+o[1]",
        "836592934 0undefined | 0,11 | 0,1,21 | 0,1,219 | 0,1,2148 | 0,1,2151 | 0,1,2298",
    ),
    (
        "global_var",
        "globalThis.gg=0;var o=0",
        "gg++;return gg",
        "-1507420537 1 | 2 | 3 | 21 | 150 | 152 | 300",
    ),
    (
        "global_getter",
        "Object.defineProperty(globalThis,'gt',{get(){return 'G'},configurable:true});var o=0",
        "return gt",
        "1787505472 G | G | G | G | G | G | G",
    ),
    (
        "call_change",
        "var o={m(){return 1}}",
        "if(i===150)o.m=function(){return 2};return o.m()",
        "487469088 1 | 1 | 1 | 1 | 1 | 2 | 2",
    ),
    (
        "new_target",
        "function F(){return new.target===F?{k:1}:{k:0}}var o=0",
        "return (new F).k+''+F().k",
        "735764692 10 | 10 | 10 | 10 | 10 | 10 | 10",
    ),
    (
        "derived_ret",
        "class A{constructor(){this.a=1}}class B extends A{constructor(){super();this.b=2}}var o=0",
        "var q=new B;return q.a+q.b",
        "-1498672064 3 | 3 | 3 | 3 | 3 | 3 | 3",
    ),
    (
        "getter_throws",
        "var o={get v(){throw new RangeError('x')}}",
        "try{return o.v}catch(e){return e.name}",
        "1459930084 RangeError | RangeError | RangeError | RangeError | RangeError | RangeError | RangeError",
    ),
    (
        "regexp_last",
        "var o=/a/g",
        "o.lastIndex=0;var r=o.exec('ba');return r.index+','+o.lastIndex",
        "478406080 1,2 | 1,2 | 1,2 | 1,2 | 1,2 | 1,2 | 1,2",
    ),
    (
        "lastidx_throws",
        "var h=0;var o=/a/g",
        "h=0;o.lastIndex={valueOf(){h++;throw new RangeError('x')}};try{o.exec('a')}catch(e){return h+e.name}return h+' no throw'",
        "-1867866309 1RangeError | 1RangeError | 1RangeError | 1RangeError | 1RangeError | 1RangeError | 1RangeError",
    ),
    (
        "test_throws",
        "var h=0;var o=/a/g",
        "h=0;o.lastIndex={valueOf(){h++;throw new RangeError('x')}};try{o.test('a')}catch(e){return h+e.name}return h+' no throw'",
        "-1867866309 1RangeError | 1RangeError | 1RangeError | 1RangeError | 1RangeError | 1RangeError | 1RangeError",
    ),
    (
        "lastidx_valueof",
        "var h=0;var o=/a/g",
        "o.lastIndex={valueOf(){h++;return 0}};o.exec('a');return h",
        "1821091510 1 | 81 | 79627 | -1712478191 | -1592752544 | 1239971415 | 1963078862",
    ),
];

fn run_generated_cases(cases: &[(&str, &str, &str, &str)]) {
    for (name, setup, body, expected) in cases {
        let source = format!(
            "(function(){{{setup};function t(o,i){{{body}}}
var h=0,log=[];for(var i=0;i<300;i++){{var r;try{{r=String(t(o,i))}}catch(e){{r='!'+e.name}}for(var c=0;c<r.length;c++)h=(h*31+r.codePointAt(c))|0;if(i<3||i===20||i===149||i===151||i===299)log[log.length]=r}}
return h+' '+log.join(' | ')}})()"
        );
        assert_matches_expected(name, &source, expected);
    }
}

#[test]
fn repro_generated_cases_part1() {
    run_generated_cases(&GENERATED_CASES[..20]);
}

#[test]
fn repro_generated_cases_part2() {
    run_generated_cases(&GENERATED_CASES[20..40]);
}

#[test]
fn repro_generated_cases_part3() {
    run_generated_cases(&GENERATED_CASES[40..60]);
}

#[test]
fn repro_generated_cases_part4() {
    run_generated_cases(&GENERATED_CASES[60..]);
}

#[test]
fn repro03_mis_and_ext_match_expected() {
    assert_matches_expected(
        "03_mis",
        r#"(function(){var __out=[];var console={log:function(){__out.push(Array.prototype.join.call(arguments,' '))}};
function t(n,f){var r;try{r=String(f())}catch(e){r="!"+(e&&e.name)}console.log(n+" = "+r)}
t("null idx",function(){return null[0]});t("undef idx var",function(){var a;var i=0;return a[i]});t("null str idx",function(){var a=null,k='x';return a[k]});
t("null idx set",function(){var a=null,i=0;a[i]=1;return 'no throw'});
t("null idx call",function(){var a=null,i=0;return a[i]()});
t("10n=='10'",function(){return 10n=='10'});t("10n=='x'",function(){return 10n=='x'});t("'10'==10n",function(){return '10'==10n});t("10n<'11'",function(){return 10n<'11'});t("10n==true",function(){return 1n==true});
t("bigint obj eq",function(){return 10n=={valueOf(){return 10n}}});
t("spread patched",function(){var s=Array.prototype[Symbol.iterator];Array.prototype[Symbol.iterator]=function*(){yield 9};try{return [...[1,2]].join()+Math.max(...[1,2])}finally{Array.prototype[Symbol.iterator]=s}});
t("forin del",function(){var q={a:1,b:2,c:3},s='';for(var k in q){delete q.b;s+=k}return s});
return __out.join('\n')})()"#,
        "null idx = !TypeError\nundef idx var = !TypeError\nnull str idx = !TypeError\nnull idx set = !TypeError\nnull idx call = !TypeError\n10n=='10' = true\n10n=='x' = false\n'10'==10n = true\n10n<'11' = true\n10n==true = true\nbigint obj eq = true\nspread patched = 99\nforin del = ac",
    );
    assert_matches_expected(
        "03_ext",
        r#"(function(){var __out=[];var console={log:function(){__out.push(Array.prototype.join.call(arguments,' '))}};
function f(o){return o.v} var n=0;
var a=[1,2,3];a.foo=1;function sum(a){var s=0;for(var i=0;i<a.length;i++)s+=a[i];return s}
for(var i=0;i<3000;i++)n+=sum(a);console.log("named arr "+n);
function lex(){try{return zz}catch(e){return e.name}}var r;for(var i=0;i<3000;i++)r=lex();console.log("undef global "+r);
globalThis.zz=4;console.log("defined later "+lex());delete globalThis.zz;console.log("deleted "+lex());
Object.defineProperty(globalThis,"gg",{get(){return 7},configurable:true});function g(){return gg}for(var i=0;i<3000;i++)r=g();console.log("getter global "+r);
Object.defineProperty(globalThis,"ro",{value:1,writable:false,configurable:true});function w(){ro=5}for(var i=0;i<3000;i++)w();console.log("ro global "+ro);
var hs=0;Object.defineProperty(globalThis,"st",{get(){return 1},set(x){hs++},configurable:true});function ws(){st=5}for(var i=0;i<3000;i++)ws();console.log("setter global "+hs);
return __out.join('\n')})()"#,
        "named arr 18000\nundef global ReferenceError\ndefined later 4\ndeleted ReferenceError\ngetter global 7\nro global 1\nsetter global 3000",
    );
}

#[test]
fn repro03_sym_and_tab_match_expected() {
    assert_matches_expected(
        "03_sym",
        r#"(function(){var __out=[];var console={log:function(){__out.push(Array.prototype.join.call(arguments,' '))}};
function same(a,b){if(a===b){return a!==0||1/a===1/b}return a!==a&&b!==b}
function cmp(a,b){for(var i=0;i<a.length;i++)if(!same(a[i],b[i]))return i;return -1}
var s1=Symbol("1"),s2=Symbol("2"),bad=0,first=-1;
for(var k=0;k<3000;k++){var o=new Float64Array([42,42,42]);o[s1]=42;o[s2]=42;o.x=1;var r=Reflect.ownKeys(o);var c=cmp(r,["0","1","2","x",s1,s2]);if(c!==-1){bad++;if(first<0)first=k+":"+c}}
console.log("symkeys bad="+bad+" first="+first);
function eq(a,b){return a===b}var b2=0;for(var i=0;i<5000;i++){var o={};o[s1]=1;var q=Object.getOwnPropertySymbols(o)[0];if(!eq(q,s1))b2++}console.log("eq bad="+b2);
return __out.join('\n')})()"#,
        "symkeys bad=0 first=-1\neq bad=0",
    );
    assert_matches_expected(
        "03_tab",
        r#"(function(){var __out=[];var console={log:function(){__out.push(Array.prototype.join.call(arguments,' '))}};
function len(a){return a.length}
var rb=new ArrayBuffer(8,{maxByteLength:64}),t=new Uint8Array(rb),bad=0;for(var i=0;i<5000;i++){var n=1+i%60;rb.resize(n);if(len(t)!==n)bad++}console.log("resizable len bad="+bad);
var bad2=0;for(var i=0;i<3000;i++){var a=[1,2,3];a.length=i%4;if(len(a)!==i%4)bad2++}console.log("arr len bad="+bad2);
return __out.join('\n')})()"#,
        "resizable len bad=0\narr len bad=0",
    );
}

const REPRO03_GENERATED_CASES: &[(&str, &str, &str, &str)] = &[
    (
        "patch_push",
        "var o=0,sv=Array.prototype.push",
        "if(i===150)Array.prototype.push=function(){return 'P'};var r=[1].push(2);if(i===299)Array.prototype.push=sv;return r",
        "348799680 2 | 2 | 2 | 2 | 2 | P | P",
    ),
    (
        "patch_abs",
        "var o=0,sv=Math.abs",
        "if(i===150)Math.abs=function(){return 'A'};return Math.abs(-i)",
        "215307697 0 | 1 | 2 | 20 | 149 | A | A",
    ),
    (
        "patch_floor",
        "var o=0",
        "if(i===150)Math.floor=function(){return 'F'};return Math.floor(i+.5)",
        "-1095799663 0 | 1 | 2 | 20 | 149 | F | F",
    ),
    (
        "patch_charcode",
        "var o='abc'",
        "if(i===150)String.prototype.charCodeAt=function(){return 'C'};return o.charCodeAt(1)",
        "-1493581174 98 | 98 | 98 | 98 | 98 | C | C",
    ),
    (
        "patch_mapget",
        "var o=new Map([[1,2]])",
        "if(i===150)Map.prototype.get=function(){return 'M'};return o.get(1)",
        "1135464096 2 | 2 | 2 | 2 | 2 | M | M",
    ),
    (
        "patch_own",
        "var o=new Map([[1,2]])",
        "if(i===150)o.get=function(){return 'own'};return o.get(1)",
        "-586455680 2 | 2 | 2 | 2 | 2 | own | own",
    ),
    (
        "patch_arr_own",
        "var o=[1,2]",
        "if(i===150)o.indexOf=function(){return 'own'};return o.indexOf(2)",
        "1618504736 1 | 1 | 1 | 1 | 1 | own | own",
    ),
    (
        "patch_call",
        "function g(){return this.k}var o={k:1}",
        "if(i===150)g.call=function(){return 'c'};return g.call(o)",
        "523518848 1 | 1 | 1 | 1 | 1 | c | c",
    ),
    (
        "patch_apply",
        "function g(a,b){return a+b}var o=0",
        "return g.apply(null,[i,1])+g.apply(null,{length:2,0:1,1:2})",
        "-228383492 4 | 5 | 6 | 24 | 153 | 155 | 303",
    ),
    (
        "patch_iter",
        "var o=[1,2,3]",
        "if(i===150)Array.prototype[Symbol.iterator]=function*(){yield 9};var s=0;for(var x of o)s+=x;return s",
        "-1362913120 6 | 6 | 6 | 6 | 6 | 9 | 9",
    ),
    (
        "patch_iter_spread",
        "var o=[1,2,3]",
        "if(i===150)Array.prototype[Symbol.iterator]=function*(){yield 9};return [...o].join()",
        "711461024 1,2,3 | 1,2,3 | 1,2,3 | 1,2,3 | 1,2,3 | 9 | 9",
    ),
    (
        "patch_iter_destr",
        "var o=[1,2,3]",
        "if(i===150)Array.prototype[Symbol.iterator]=function*(){yield 9};var [a,b]=o;return a+','+b",
        "447281536 1,2 | 1,2 | 1,2 | 1,2 | 1,2 | 9,undefined | 9,undefined",
    ),
    (
        "patch_objproto",
        "var o={}",
        "if(i===150)Object.prototype.zork=5;return o.zork",
        "-591325472 undefined | undefined | undefined | undefined | undefined | 5 | 5",
    ),
    (
        "patch_objproto_get",
        "var o={}",
        "if(i===150)Object.defineProperty(Object.prototype,'zork',{get(){return this===o},configurable:true});return o.zork",
        "1959624244 undefined | undefined | undefined | undefined | undefined | true | true",
    ),
    (
        "patch_tostring",
        "var o={}",
        "if(i===150)Object.prototype.toString=function(){return 'T'};return ''+o",
        "1511621248 [object Object] | [object Object] | [object Object] | [object Object] | [object Object] | T | T",
    ),
    (
        "patch_numproto",
        "var o=5",
        "if(i===150)Number.prototype.v=function(){'use strict';return typeof this};return o.v&&o.v()",
        "746293126 undefined | undefined | undefined | undefined | undefined | number | number",
    ),
    (
        "str_getter",
        "Object.defineProperty(String.prototype,'gx',{get(){'use strict';return typeof this}});var o='s'",
        "return o.gx",
        "1423167084 string | string | string | string | string | string | string",
    ),
    (
        "num_getter",
        "Object.defineProperty(Number.prototype,'gx',{get(){'use strict';return typeof this}});var o=1",
        "return o.gx",
        "-752893940 number | number | number | number | number | number | number",
    ),
    (
        "this_sloppy",
        "function g(){return typeof this}var o=0",
        "return g.call(1)+g.call('s')+g.call(null)+g.call(undefined)",
        "-216730288 objectobjectobjectobject | objectobjectobjectobject | objectobjectobjectobject | objectobjectobjectobject | objectobjectobjectobject | objectobjectobjectobject | objectobjectobjectobject",
    ),
    (
        "this_strict",
        "function g(){'use strict';return typeof this}var o=0",
        "return g.call(1)+g.call('s')+g.call(null)+g.call(undefined)",
        "-2098242624 numberstringobjectundefined | numberstringobjectundefined | numberstringobjectundefined | numberstringobjectundefined | numberstringobjectundefined | numberstringobjectundefined | numberstringobjectundefined",
    ),
    (
        "sym_eq",
        "var y=Symbol('q');var o={[y]:1}",
        "return Object.getOwnPropertySymbols(o)[0]===y",
        "-2006875032 true | true | true | true | true | true | true",
    ),
    (
        "sym_ne",
        "var y=Symbol('q');var o={[y]:1}",
        "return Object.getOwnPropertySymbols(o)[0]!==y",
        "351295808 false | false | false | false | false | false | false",
    ),
    (
        "sym_looseeq",
        "var y=Symbol('q');var o={[y]:1}",
        "return Object.getOwnPropertySymbols(o)[0]==y",
        "-2006875032 true | true | true | true | true | true | true",
    ),
    (
        "sym_switch",
        "var y=Symbol('q');var o={[y]:1}",
        "switch(Reflect.ownKeys(o)[0]){case y:return 'hit';default:return 'miss'}",
        "-1686532928 hit | hit | hit | hit | hit | hit | hit",
    ),
    (
        "sym_map",
        "var y=Symbol('q');var o={[y]:1};var m=new Map([[y,1]]),st=new Set([y])",
        "var k=Reflect.ownKeys(o)[0];return m.get(k)+','+st.has(k)+','+[y].indexOf(k)+','+[y].includes(k)+','+Object.is(y,k)",
        "1092689212 1,true,0,true,true | 1,true,0,true,true | 1,true,0,true,true | 1,true,0,true,true | 1,true,0,true,true | 1,true,0,true,true | 1,true,0,true,true",
    ),
    (
        "sym_weak",
        "var y=Symbol('q');var o={[y]:1};var m=new WeakMap([[y,1]])",
        "return m.get(Reflect.ownKeys(o)[0])",
        "749690560 1 | 1 | 1 | 1 | 1 | 1 | 1",
    ),
    (
        "sym_for",
        "var o=Symbol.for('z')",
        "return Symbol.for('z')===o",
        "-2006875032 true | true | true | true | true | true | true",
    ),
    (
        "sym_desc",
        "var y=Symbol.iterator;var o=0",
        "return y===Symbol.iterator&&y.description",
        "1247935744 Symbol.iterator | Symbol.iterator | Symbol.iterator | Symbol.iterator | Symbol.iterator | Symbol.iterator | Symbol.iterator",
    ),
    (
        "big_eq",
        "var o=10n",
        "return (o===5n+5n)+''+(o!==5n+5n)+(o==10)+(o==='10')+(o=='10')",
        "-2117292824 truefalsetruefalsetrue | truefalsetruefalsetrue | truefalsetruefalsetrue | truefalsetruefalsetrue | truefalsetruefalsetrue | truefalsetruefalsetrue | truefalsetruefalsetrue",
    ),
    (
        "big_map",
        "var o=new Map([[10n,1]])",
        "return o.get(5n+5n)",
        "749690560 1 | 1 | 1 | 1 | 1 | 1 | 1",
    ),
    (
        "big_if",
        "var o=0n",
        "if(o)return 1;return (5n-5n)?1:2",
        "-374490752 2 | 2 | 2 | 2 | 2 | 2 | 2",
    ),
    (
        "str_eq",
        "var o='ab'",
        "var q='a'+String.fromCharCode(98);return (o===q)+''+(o!==q)+(o==q)",
        "-1205359808 truefalsetrue | truefalsetrue | truefalsetrue | truefalsetrue | truefalsetrue | truefalsetrue | truefalsetrue",
    ),
    (
        "str_switch",
        "var o=['a','bb','ccc']",
        "switch('x'+o[i%3]){case 'xa':return 1;case 'xbb':return 2;default:return 3}",
        "491743616 1 | 2 | 3 | 3 | 3 | 2 | 3",
    ),
    (
        "str_cmp",
        "var o='b'",
        "return ('a'+i<o)+''+('b'+i>o)+('10'<9)+('10'<'9')",
        "1398582720 truetruefalsetrue | truetruefalsetrue | truetruefalsetrue | truetruefalsetrue | truetruefalsetrue | truetruefalsetrue | truetruefalsetrue",
    ),
    (
        "undef_global",
        "var o=0",
        "try{return nope1}catch(e){return e.name}",
        "-843341188 ReferenceError | ReferenceError | ReferenceError | ReferenceError | ReferenceError | ReferenceError | ReferenceError",
    ),
    (
        "undef_typeof",
        "var o=0",
        "return typeof nope2",
        "2079194112 undefined | undefined | undefined | undefined | undefined | undefined | undefined",
    ),
    (
        "undef_call",
        "var o=0",
        "try{nope3()}catch(e){return e.name}",
        "-843341188 ReferenceError | ReferenceError | ReferenceError | ReferenceError | ReferenceError | ReferenceError | ReferenceError",
    ),
    (
        "undef_strict_set",
        "var o=0",
        "'use strict';try{nope4=1}catch(e){return e.name}",
        "-843341188 ReferenceError | ReferenceError | ReferenceError | ReferenceError | ReferenceError | ReferenceError | ReferenceError",
    ),
    (
        "global_del",
        "globalThis.gd=1;var o=0",
        "if(i===150)delete globalThis.gd;try{return gd}catch(e){return e.name}",
        "169121310 1 | 1 | 1 | 1 | 1 | ReferenceError | ReferenceError",
    ),
    (
        "global_setter",
        "var h=0;Object.defineProperty(globalThis,'gs',{set(x){h+=x},get(){return h},configurable:true});var o=0",
        "gs=1;return h",
        "1821091510 1 | 81 | 79627 | -1712478191 | -1592752544 | 1239971415 | 1963078862",
    ),
    (
        "global_readonly",
        "Object.defineProperty(globalThis,'gr',{value:1,configurable:true});var o=0",
        "gr=5;return gr",
        "749690560 1 | 1 | 1 | 1 | 1 | 1 | 1",
    ),
    (
        "global_proto",
        "Object.prototype.gpp=3;var o=0",
        "return gpp",
        "-1498672064 3 | 3 | 3 | 3 | 3 | 3 | 3",
    ),
    (
        "global_strict_ro",
        "Object.defineProperty(globalThis,'gq',{value:1,configurable:true});var o=0",
        "'use strict';try{gq=5;return 'no'}catch(e){return e.name}",
        "1359477376 TypeError | TypeError | TypeError | TypeError | TypeError | TypeError | TypeError",
    ),
    (
        "null_prop",
        "var o=null",
        "try{return o.x}catch(e){return e.name}",
        "1359477376 TypeError | TypeError | TypeError | TypeError | TypeError | TypeError | TypeError",
    ),
    (
        "null_set",
        "var o=undefined",
        "try{o.x=1}catch(e){return e.name}",
        "1359477376 TypeError | TypeError | TypeError | TypeError | TypeError | TypeError | TypeError",
    ),
    (
        "null_call",
        "var o={}",
        "try{o.x()}catch(e){return e.name}",
        "1359477376 TypeError | TypeError | TypeError | TypeError | TypeError | TypeError | TypeError",
    ),
    (
        "null_idx",
        "var o=null",
        "try{return o[i]}catch(e){return e.name}",
        "1359477376 TypeError | TypeError | TypeError | TypeError | TypeError | TypeError | TypeError",
    ),
    (
        "const_assign",
        "var o=0",
        "const k=1;try{k=2}catch(e){return e.name+k}",
        "-5744252 TypeError1 | TypeError1 | TypeError1 | TypeError1 | TypeError1 | TypeError1 | TypeError1",
    ),
    (
        "tdz_fn",
        "var o=0",
        "try{return f()}catch(e){return e.name}let z=1;function f(){return z}",
        "-843341188 ReferenceError | ReferenceError | ReferenceError | ReferenceError | ReferenceError | ReferenceError | ReferenceError",
    ),
    (
        "class_nocall",
        "class A{}var o=A",
        "try{o()}catch(e){return e.name}",
        "1359477376 TypeError | TypeError | TypeError | TypeError | TypeError | TypeError | TypeError",
    ),
    (
        "class_tdz_this",
        "class A{}class B extends A{constructor(){try{this.x=1}catch(e){r=e.name}super()}}var r;var o=B",
        "new o;return r",
        "-843341188 ReferenceError | ReferenceError | ReferenceError | ReferenceError | ReferenceError | ReferenceError | ReferenceError",
    ),
    (
        "priv_brand",
        "class A{#x=1;static g(o){return o.#x}}var o=new A",
        "try{return A.g(i<150?o:{})}catch(e){return e.name}",
        "1511424160 1 | 1 | 1 | 1 | 1 | TypeError | TypeError",
    ),
    (
        "priv_method",
        "class A{#m(){return this.k}k=4;g(){return this.#m()}}var o=new A",
        "return o.g()",
        "1672113920 4 | 4 | 4 | 4 | 4 | 4 | 4",
    ),
    (
        "priv_acc",
        "class A{#v=0;get #a(){return this.#v}set #a(x){this.#v=x*2}g(x){this.#a=x;return this.#a}}var o=new A",
        "return o.g(i)",
        "1706488910 0 | 2 | 4 | 40 | 298 | 302 | 598",
    ),
    (
        "priv_in",
        "class A{#x;static h(o){return #x in o}}var o=new A",
        "return A.h(o)+''+A.h({})",
        "-463761472 truefalse | truefalse | truefalse | truefalse | truefalse | truefalse | truefalse",
    ),
    (
        "super_method",
        "class A{m(){return 'A'+this.k}}class B extends A{k=1;m(){return super.m()+'B'}}var o=new B",
        "if(i===150)A.prototype.m=function(){return 'Z'};return o.m()",
        "-1747301968 A1B | A1B | A1B | A1B | A1B | ZB | ZB",
    ),
    (
        "super_set",
        "class A{}class B extends A{f(x){super.q=x;return this.q}}var o=new B",
        "return o.f(i)",
        "1056105788 0 | 1 | 2 | 20 | 149 | 151 | 299",
    ),
    (
        "static_inherit",
        "class A{static s(){return this.n}}class B extends A{static n=7}var o=B",
        "return o.s()",
        "-1700430016 7 | 7 | 7 | 7 | 7 | 7 | 7",
    ),
    (
        "fields_init",
        "var c=0;class A{a=c++;b=this.a+1}var o=A",
        "var q=new o;return q.b-q.a",
        "749690560 1 | 1 | 1 | 1 | 1 | 1 | 1",
    ),
    (
        "acc_class",
        "class A{constructor(){this._v=0}get v(){return this._v}set v(x){this._v=x+1}}var o=new A",
        "o.v=i;o.v++;return o.v",
        "-584788441 3 | 4 | 5 | 23 | 152 | 154 | 302",
    ),
    (
        "new_proto_swap",
        "function F(){}F.prototype.a=1;var o=0",
        "if(i===150)F.prototype={a:2};return (new F).a",
        "487469088 1 | 1 | 1 | 1 | 1 | 2 | 2",
    ),
    (
        "new_ret_obj",
        "function F(){this.a=1;return i%2?{a:2}:5}var i=0;var o=0",
        "return new F().a+''+(new F() instanceof F)",
        "-2015668736 1true | 2false | 1true | 1true | 2false | 2false | 2false",
    ),
    (
        "arr_idx_str",
        "var o=[1,2,3]",
        "return o['1']+''+o['01']+o[1.5]+o[-0]",
        "-961422124 2undefinedundefined1 | 2undefinedundefined1 | 2undefinedundefined1 | 2undefinedundefined1 | 2undefinedundefined1 | 2undefinedundefined1 | 2undefinedundefined1",
    ),
    (
        "arr_idx_big",
        "var o=[1]",
        "o[4294967295]='x';return o.length+o[4294967295]",
        "-2091912908 1x | 1x | 1x | 1x | 1x | 1x | 1x",
    ),
    (
        "arr_grow",
        "var o=[]",
        "o[i]=i;return o.length+','+o[i]",
        "-1469604281 1,0 | 2,1 | 3,2 | 21,20 | 150,149 | 152,151 | 300,299",
    ),
    (
        "arr_sparse",
        "var o=[]",
        "o[i*1000]=1;return o.length+','+o[i*1000-1]+','+(5 in o)",
        "-1165520446 1,undefined,false | 1001,undefined,false | 2001,undefined,false | 20001,undefined,false | 149001,undefined,false | 151001,undefined,false | 299001,undefined,false",
    ),
    (
        "arr_len_neg",
        "var o=[]",
        "try{o.length=-1}catch(e){return e.name}",
        "1459930084 RangeError | RangeError | RangeError | RangeError | RangeError | RangeError | RangeError",
    ),
    (
        "arr_pop_empty",
        "var o=[]",
        "return o.pop()+''+o.length",
        "982759040 undefined0 | undefined0 | undefined0 | undefined0 | undefined0 | undefined0 | undefined0",
    ),
    (
        "arr_hole_iter",
        "var o=[1,,3]",
        "var s='';for(var x of o)s+=x;o.forEach(function(x){s+=x});return s",
        "420940416 1undefined313 | 1undefined313 | 1undefined313 | 1undefined313 | 1undefined313 | 1undefined313 | 1undefined313",
    ),
    (
        "arr_hole_in",
        "var o=[1,,3]",
        "return (1 in o)+''+(0 in o)+o.indexOf(undefined)+o.includes(undefined)",
        "-636689472 falsetrue-1true | falsetrue-1true | falsetrue-1true | falsetrue-1true | falsetrue-1true | falsetrue-1true | falsetrue-1true",
    ),
    (
        "arr_cb_mutate",
        "var o=0",
        "var a=[1,2,3,4],s='';a.forEach(function(x){if(x===2)a.pop();s+=x});return s",
        "1135967360 123 | 123 | 123 | 123 | 123 | 123 | 123",
    ),
    (
        "arr_cb_grow",
        "var o=0",
        "var a=[1,2],s=0;a.map(function(x){a.push(x);s++});return s+','+a.length",
        "258735744 2,4 | 2,4 | 2,4 | 2,4 | 2,4 | 2,4 | 2,4",
    ),
    (
        "arr_cb_throw",
        "var o=[1,2,3]",
        "try{o.map(function(x){if(x===2)throw new RangeError('q');return x})}catch(e){return e.name}",
        "1459930084 RangeError | RangeError | RangeError | RangeError | RangeError | RangeError | RangeError",
    ),
    (
        "arr_cb_this",
        "var o=[1,2]",
        "return o.map(function(x){return this.k*x},{k:3}).join()",
        "39065408 3,6 | 3,6 | 3,6 | 3,6 | 3,6 | 3,6 | 3,6",
    ),
    (
        "arr_cb_arrow_this",
        "class K{constructor(){this.k=3}f(a){return a.map(x=>x*this.k).join()}}var o=new K",
        "return o.f([1,2])",
        "39065408 3,6 | 3,6 | 3,6 | 3,6 | 3,6 | 3,6 | 3,6",
    ),
    (
        "arr_cb_args",
        "var o=[5,6]",
        "var s='';o.forEach(function(){s+=arguments.length+typeof arguments[2]});return s",
        "353223936 3object3object | 3object3object | 3object3object | 3object3object | 3object3object | 3object3object | 3object3object",
    ),
    (
        "arr_cb_rest",
        "var o=[5,6]",
        "return o.map((...r)=>r.length+r[1]).join()",
        "1823516352 3,4 | 3,4 | 3,4 | 3,4 | 3,4 | 3,4 | 3,4",
    ),
    (
        "arr_cb_default",
        "var o=[5,undefined]",
        "return o.map((x=9,ix)=>x+ix).join()",
        "-360148408 5,10 | 5,10 | 5,10 | 5,10 | 5,10 | 5,10 | 5,10",
    ),
    (
        "arr_cb_bound",
        "function g(a,b){return this.k+a+b}var o=[1,2]",
        "return o.map(g.bind({k:1},2)).join()",
        "-1798895808 4,5 | 4,5 | 4,5 | 4,5 | 4,5 | 4,5 | 4,5",
    ),
    (
        "arr_cb_native",
        "var o=['1','2','3']",
        "return o.map(parseInt).join()+o.map(Number).join()",
        "1461825300 1,NaN,NaN1,2,3 | 1,NaN,NaN1,2,3 | 1,NaN,NaN1,2,3 | 1,NaN,NaN1,2,3 | 1,NaN,NaN1,2,3 | 1,NaN,NaN1,2,3 | 1,NaN,NaN1,2,3",
    ),
    (
        "arr_cb_gen",
        "var o=[1,2]",
        "return o.map(function*(x){yield x}).map(g=>g.next().value).join()",
        "478406080 1,2 | 1,2 | 1,2 | 1,2 | 1,2 | 1,2 | 1,2",
    ),
    (
        "arr_cb_async",
        "var o=[1]",
        "return o.map(async x=>x)[0] instanceof Promise",
        "-2006875032 true | true | true | true | true | true | true",
    ),
    (
        "arr_cb_class",
        "class Q{}var o=[1]",
        "try{o.map(Q)}catch(e){return e.name}",
        "1359477376 TypeError | TypeError | TypeError | TypeError | TypeError | TypeError | TypeError",
    ),
    (
        "arr_cb_nested",
        "var o=[1,2]",
        "return o.map(x=>o.reduce((a,b)=>a+b*x,0)).join()",
        "39065408 3,6 | 3,6 | 3,6 | 3,6 | 3,6 | 3,6 | 3,6",
    ),
    (
        "arr_cb_recur",
        "function w(d){return d?[1,2].map(()=>w(d-1)).length:0}var o=0",
        "return w(3)",
        "-374490752 2 | 2 | 2 | 2 | 2 | 2 | 2",
    ),
    (
        "arr_cb_deep",
        "function w(d){return [1].map(()=>w(d+1))}var o=0",
        "if(i>3)return 0;try{w(0)}catch(e){return e instanceof RangeError}",
        "963374136 true | true | true | 0 | 0 | 0 | 0",
    ),
    (
        "sort_cb",
        "var o=0",
        "return [3,1,2].sort((a,b)=>b-a).join()+[3,1,10].sort().join()",
        "1259479488 3,2,11,10,3 | 3,2,11,10,3 | 3,2,11,10,3 | 3,2,11,10,3 | 3,2,11,10,3 | 3,2,11,10,3 | 3,2,11,10,3",
    ),
    (
        "sort_throw",
        "var o=0",
        "try{[3,1,2].sort(()=>{throw new TypeError})}catch(e){return e.name}",
        "1359477376 TypeError | TypeError | TypeError | TypeError | TypeError | TypeError | TypeError",
    ),
    (
        "sort_undef",
        "var o=0",
        "return [3,undefined,1].sort((a,b)=>a-b).join()",
        "-1030067472 1,3, | 1,3, | 1,3, | 1,3, | 1,3, | 1,3, | 1,3,",
    ),
    (
        "replace_cb",
        "var o='aXbX'",
        "return o.replace(/X/g,(m,p)=>m+p)",
        "-1871733500 aX1bX3 | aX1bX3 | aX1bX3 | aX1bX3 | aX1bX3 | aX1bX3 | aX1bX3",
    ),
    (
        "map_foreach",
        "var o=new Map([[1,2],[3,4]])",
        "var s=0;o.forEach((v,k)=>s+=v*k);return s",
        "578671492 14 | 14 | 14 | 14 | 14 | 14 | 14",
    ),
    (
        "map_nan",
        "var o=new Map([[NaN,1],[0,2]])",
        "return o.get(NaN)+''+o.get(-0)",
        "657218092 12 | 12 | 12 | 12 | 12 | 12 | 12",
    ),
    (
        "map_del_iter",
        "var o=0",
        "var m=new Map([[1,1],[2,2],[3,3]]),s='';for(var [k] of m){m.delete(2);s+=k}return s",
        "-1529538856 13 | 13 | 13 | 13 | 13 | 13 | 13",
    ),
    (
        "json_getter",
        "var o={get v(){return 1},toJSON:undefined}",
        "return JSON.stringify(o)",
        "-1403335232 {\"v\":1} | {\"v\":1} | {\"v\":1} | {\"v\":1} | {\"v\":1} | {\"v\":1} | {\"v\":1}",
    ),
    (
        "spread_obj",
        "var o={get v(){return 1},w:2}",
        "var c={...o};return c.v+c.w",
        "-1498672064 3 | 3 | 3 | 3 | 3 | 3 | 3",
    ),
    (
        "assign_getter",
        "var h=0;var o={get v(){return ++h}}",
        "return Object.assign({},o).v===h",
        "453093012 true | true | true | true | true | true | true",
    ),
    (
        "keys_order",
        "var o={b:1,2:1,a:1,1:1}",
        "return Object.keys(o).join()",
        "-230965632 1,2,b,a | 1,2,b,a | 1,2,b,a | 1,2,b,a | 1,2,b,a | 1,2,b,a | 1,2,b,a",
    ),
    (
        "forin_shadow",
        "var o=Object.create({a:1,b:2});o.a=3",
        "var s='';for(var k in o)s+=k;return s",
        "462971436 ab | ab | ab | ab | ab | ab | ab",
    ),
    (
        "forin_del",
        "var o=0",
        "var q={a:1,b:2,c:3},s='';for(var k in q){delete q.b;s+=k}return s",
        "-1723785512 ac | ac | ac | ac | ac | ac | ac",
    ),
    (
        "delete_ret",
        "var o=Object.freeze({a:1})",
        "return delete o.a",
        "351295808 false | false | false | false | false | false | false",
    ),
    (
        "in_op",
        "var o={a:undefined}",
        "return ('a' in o)+''+('b' in o)+('toString' in o)",
        "-1205359808 truefalsetrue | truefalsetrue | truefalsetrue | truefalsetrue | truefalsetrue | truefalsetrue | truefalsetrue",
    ),
    (
        "typeof_all",
        "var o=[1,'',true,null,undefined,Symbol(),1n,{},function(){},class{}]",
        "return typeof o[i%10]",
        "-406979346 number | string | boolean | number | function | string | function",
    ),
    (
        "comma_seq",
        "var o=0",
        "return (o++,o++,o)",
        "-374490752 2 | 2 | 2 | 2 | 2 | 2 | 2",
    ),
    (
        "postfix_str",
        "var o={v:'5'}",
        "var r=o.v++;var t=typeof r;o.v='5';return t+r",
        "-424515840 number5 | number5 | number5 | number5 | number5 | number5 | number5",
    ),
    (
        "prefix_undef",
        "var o={}",
        "o.c=undefined;return ++o.c",
        "-1942708544 NaN | NaN | NaN | NaN | NaN | NaN | NaN",
    ),
    (
        "int_neg_zero",
        "var o=0",
        "return 1/(0*-i)+','+1/(-0+0)+','+1/Math.round(-0.2)",
        "805960928 -Infinity,Infinity,-Infinity | -Infinity,Infinity,-Infinity | -Infinity,Infinity,-Infinity | -Infinity,Infinity,-Infinity | -Infinity,Infinity,-Infinity | -Infinity,Infinity,-Infinity | -Infinity,Infinity,-Infinity",
    ),
    (
        "int_min",
        "var o={v:-2147483648}",
        "return (-o.v)+','+Math.abs(o.v)+','+(o.v-1)+','+(o.v/-1)+','+(o.v%-1)",
        "-954198184 2147483648,2147483648,-2147483649,2147483648,0 | 2147483648,2147483648,-2147483649,2147483648,0 | 2147483648,2147483648,-2147483649,2147483648,0 | 2147483648,2147483648,-2147483649,2147483648,0 | 2147483648,2147483648,-2147483649,2147483648,0 | 2147483648,2147483648,-2147483649,2147483648,0 | 2147483648,2147483648,-2147483649,2147483648,0",
    ),
    (
        "imul",
        "var o=0x7fffffff",
        "return Math.imul(o,i)+','+Math.clz32(i)+','+Math.fround(i/3)",
        "-1276745347 0,32,0 | 2147483647,31,0.3333333432674408 | -2,30,0.6666666865348816 | -20,27,6.666666507720947 | 2147483499,24,49.66666793823242 | 2147483497,24,50.33333206176758 | 2147483349,23,99.66666412353516",
    ),
    (
        "minmax",
        "var o=0",
        "return Math.min(0,-0,i)+','+1/Math.min(0,-0)+','+Math.max()+','+Math.max(NaN,1)+','+Math.min('3',2)",
        "1023398848 0,-Infinity,-Infinity,NaN,2 | 0,-Infinity,-Infinity,NaN,2 | 0,-Infinity,-Infinity,NaN,2 | 0,-Infinity,-Infinity,NaN,2 | 0,-Infinity,-Infinity,NaN,2 | 0,-Infinity,-Infinity,NaN,2 | 0,-Infinity,-Infinity,NaN,2",
    ),
    (
        "round",
        "var o=0",
        "return Math.round(i-2.5)+','+Math.round(0.49999999999999994)+','+Math.trunc(-i/2)+','+Math.sign(-i)",
        "1646429700 -2,0,0,0 | -1,0,0,-1 | 0,0,-1,-1 | 18,0,-10,-1 | 147,0,-74,-1 | 149,0,-75,-1 | 297,0,-149,-1",
    ),
    (
        "parse_nums",
        "var o=0",
        "return +'0x1f'+ +''+ +' 5 '+Number('1e3')+(+'1_0')",
        "-1942708544 NaN | NaN | NaN | NaN | NaN | NaN | NaN",
    ),
    (
        "dv",
        "var o=new DataView(new ArrayBuffer(8))",
        "o.setInt16(0,i*300);o.setFloat32(4,i/3,true);return o.getInt16(0)+','+o.getUint8(1)+','+o.getFloat32(4,true)",
        "-590411001 0,0,0 | 300,44,0.3333333432674408 | 600,88,0.6666666865348816 | 6000,112,6.666666507720947 | -20836,156,49.66666793823242 | -20236,244,50.33333206176758 | 24164,100,99.66666412353516",
    ),
    (
        "dv_oob",
        "var o=new DataView(new ArrayBuffer(2))",
        "try{o.getInt32(0)}catch(e){return e.name}",
        "1459930084 RangeError | RangeError | RangeError | RangeError | RangeError | RangeError | RangeError",
    ),
    (
        "ta_types",
        "var o=[new Int8Array(1),new Uint8Array(1),new Int16Array(1),new Uint16Array(1),new Int32Array(1),new Uint32Array(1),new Float32Array(1),new Float64Array(1),new Uint8ClampedArray(1)]",
        "var a=o[i%9];a[0]=i*1e8+.5;return a[0]",
        "-391031492 0 | 0 | -15872 | -27648 | 2015098112 | 15100000000.5 | -13568",
    ),
    (
        "ta_nan",
        "var o=new Int32Array(1)",
        "o[0]=NaN;var a=o[0];o[0]=Infinity;var b=o[0];o[0]='7';return a+','+b+','+o[0]",
        "-46466496 0,0,7 | 0,0,7 | 0,0,7 | 0,0,7 | 0,0,7 | 0,0,7 | 0,0,7",
    ),
    (
        "ta_undef",
        "var o=new Float64Array(1)",
        "o[0]=undefined;return o[0]",
        "-1942708544 NaN | NaN | NaN | NaN | NaN | NaN | NaN",
    ),
    (
        "ta_obj",
        "var h=0;var o=new Uint8Array(1)",
        "o[0]={valueOf(){h++;return 300}};return o[0]+h",
        "771640142 45 | 2671 | -1867334386 | 973198457 | 139299685 | -137524750 | -806697018",
    ),
    (
        "ta_oob_set",
        "var h=0;var o=new Uint8Array(1)",
        "o[5]={valueOf(){h++;return 1}};return h+','+o[5]",
        "-1401238529 1,undefined | 1177988853,undefined | -828342505,undefined | -1683892570,undefined | -761305292,undefined | 589489725,undefined | 2001813822,undefined",
    ),
    (
        "ta_neg_idx",
        "var o=new Uint8Array(2)",
        "o[-1]=5;o['1.5']=3;return o[-1]+','+o['1.5']+Object.keys(o)",
        "-1271269716 undefined,undefined0,1 | undefined,undefined0,1 | undefined,undefined0,1 | undefined,undefined0,1 | undefined,undefined0,1 | undefined,undefined0,1 | undefined,undefined0,1",
    ),
    (
        "ta_big",
        "var o=new BigInt64Array(1)",
        "o[0]=BigInt(i)-5n;return o[0]+''",
        "-562237226 -5 | -4 | -3 | 15 | 144 | 146 | 294",
    ),
    (
        "ta_big_err",
        "var o=new BigInt64Array(1)",
        "try{o[0]=1}catch(e){return e.name}",
        "1359477376 TypeError | TypeError | TypeError | TypeError | TypeError | TypeError | TypeError",
    ),
    (
        "ta_resize_len",
        "var b=new ArrayBuffer(8,{maxByteLength:64});var o=new Uint8Array(b)",
        "b.resize(1+i%60);return o.length+','+o[i%60]",
        "-1916511926 1,0 | 2,0 | 3,0 | 21,0 | 30,0 | 32,0 | 60,0",
    ),
    (
        "ta_resize_set",
        "var b=new ArrayBuffer(8,{maxByteLength:64});var o=new Uint8Array(b)",
        "b.resize(1+i%60);o[i%60]=7;return o[i%60]",
        "-1700430016 7 | 7 | 7 | 7 | 7 | 7 | 7",
    ),
    (
        "ta_sub",
        "var o=new Uint8Array([1,2,3,4])",
        "return o.subarray(1,3).join()+o.slice(-2).join()",
        "-664708904 2,33,4 | 2,33,4 | 2,33,4 | 2,33,4 | 2,33,4 | 2,33,4 | 2,33,4",
    ),
    (
        "opt_call",
        "var o={m(){return this===o}}",
        "return o.m?.()+''+o.n?.()+o?.m()",
        "669019136 trueundefinedtrue | trueundefinedtrue | trueundefinedtrue | trueundefinedtrue | trueundefinedtrue | trueundefinedtrue | trueundefinedtrue",
    ),
    (
        "nullish_assign",
        "var o={}",
        "o.a=null;o.a??=i;o.b=0;o.b||=5;o.c=1;o.c&&=6;return o.a+','+o.b+','+o.c",
        "-1594542710 0,5,6 | 1,5,6 | 2,5,6 | 20,5,6 | 149,5,6 | 151,5,6 | 299,5,6",
    ),
    (
        "label_break",
        "var o=0",
        "var s=0;out:for(var a=0;a<3;a++)for(var b=0;b<3;b++){if(b==1)continue out;if(a==2)break out;s+=a*10+b+1}return s",
        "657218092 12 | 12 | 12 | 12 | 12 | 12 | 12",
    ),
    (
        "finally_override",
        "var o=0",
        "return (function(){try{return 1}finally{return 2}})()+''+(function(){for(;;){try{return 1}finally{break}}return 3})()",
        "-599527508 23 | 23 | 23 | 23 | 23 | 23 | 23",
    ),
    (
        "finally_throw",
        "var o=0",
        "try{try{throw 1}finally{throw 2}}catch(e){return e}",
        "-374490752 2 | 2 | 2 | 2 | 2 | 2 | 2",
    ),
    (
        "catch_scope",
        "var o=0",
        "var e=1;try{throw 2}catch(e){var e=3}return e",
        "749690560 1 | 1 | 1 | 1 | 1 | 1 | 1",
    ),
    (
        "closure_var",
        "var o=0",
        "var f=[];for(var k=0;k<3;k++)f.push(()=>k);return f[0]()",
        "-1498672064 3 | 3 | 3 | 3 | 3 | 3 | 3",
    ),
    (
        "args_strict",
        "function g(a){'use strict';arguments[0]=9;return a}var o=0",
        "return g(i)",
        "1056105788 0 | 1 | 2 | 20 | 149 | 151 | 299",
    ),
    (
        "args_len",
        "function g(a,b){return arguments.length+','+b}var o=0",
        "return g()+g(1)+g(1,2,3)",
        "-312479232 0,undefined1,undefined3,2 | 0,undefined1,undefined3,2 | 0,undefined1,undefined3,2 | 0,undefined1,undefined3,2 | 0,undefined1,undefined3,2 | 0,undefined1,undefined3,2 | 0,undefined1,undefined3,2",
    ),
    (
        "args_leak",
        "function g(){return arguments}var o=0",
        "var a=g(i,2);a[1]=5;return a.length+a[0]+a[1]",
        "262033511 7 | 8 | 9 | 27 | 156 | 158 | 306",
    ),
    (
        "rest_fn",
        "function g(a,...r){return r.length+','+r[0]}var o=0",
        "return g()+g(1)+g(1,2,3)",
        "1133210112 0,undefined0,undefined2,2 | 0,undefined0,undefined2,2 | 0,undefined0,undefined2,2 | 0,undefined0,undefined2,2 | 0,undefined0,undefined2,2 | 0,undefined0,undefined2,2 | 0,undefined0,undefined2,2",
    ),
    (
        "tagged",
        "var o=null;function g(s){var r=o===s;o=s;return s.raw[0]+r}",
        "var r=g`a\\n${i}`;return i<2?0:r",
        "1467284576 0 | 0 | a\\ntrue | a\\ntrue | a\\ntrue | a\\ntrue | a\\ntrue",
    ),
    (
        "template_obj",
        "var o={toString(){return 't'},valueOf(){return 'v'}}",
        "return `${o}`+(o+'')",
        "167851864 tv | tv | tv | tv | tv | tv | tv",
    ),
    (
        "gen_loop",
        "function*g(n){for(var k=0;k<n;k++){var r=yield k;if(r)k+=r}}var o=0",
        "var s=0,it=g(6),x=it.next();while(!x.done){s+=x.value;x=it.next(1)}return s",
        "-576248704 6 | 6 | 6 | 6 | 6 | 6 | 6",
    ),
    (
        "gen_return",
        "var l;function*g(){try{yield 1;yield 2}finally{l='f'}}var o=0",
        "l='';for(var x of g())break;return l+x",
        "594968932 f1 | f1 | f1 | f1 | f1 | f1 | f1",
    ),
    (
        "iter_close_throw",
        "var l;var o={[Symbol.iterator](){return{next(){return{value:1,done:false}},return(){l='r';return{}}}}}",
        "l='';try{for(var x of o)throw 5}catch(e){return l+e}",
        "-1286889980 r5 | r5 | r5 | r5 | r5 | r5 | r5",
    ),
    (
        "proxy_has",
        "var o=new Proxy({},{has(t,k){return k==='a'},set(t,k,v){t[k]=v*2;return true}})",
        "o.z=i;return ('a' in o)+''+('b' in o)+o.z",
        "-1016450168 truefalse0 | truefalse2 | truefalse4 | truefalse40 | truefalse298 | truefalse302 | truefalse598",
    ),
    (
        "date_sub",
        "var o=new Date(5)",
        "return new Date(9)-o+','+(+o)+typeof (o+1)",
        "1858873984 4,5string | 4,5string | 4,5string | 4,5string | 4,5string | 4,5string | 4,5string",
    ),
    (
        "with_",
        "var o={wx:1}",
        "return Function('o','i','with(o){wx=i;return wx}')(o,i)",
        "1056105788 0 | 1 | 2 | 20 | 149 | 151 | 299",
    ),
    (
        "wrap_obj",
        "var o=new Number(5)",
        "return o+1+','+(o==5)+(o===5)+(o?1:0)+(-o)",
        "-1272093576 6,truefalse1-5 | 6,truefalse1-5 | 6,truefalse1-5 | 6,truefalse1-5 | 6,truefalse1-5 | 6,truefalse1-5 | 6,truefalse1-5",
    ),
    (
        "bool_ops",
        "var o=[0,-0,NaN,'','0',null,undefined,[],{},0n]",
        "var v=o[i%10];return (!v)+''+(v?1:2)+typeof (v||'x')+typeof (v&&'y')",
        "982915262 true2stringnumber | true2stringnumber | true2stringnumber | true2stringnumber | true2stringbigint | true2stringnumber | true2stringbigint",
    ),
];

#[test]
fn repro03_generated_cases_part1() {
    run_generated_cases(&REPRO03_GENERATED_CASES[..29]);
}

#[test]
fn repro03_generated_cases_part2() {
    run_generated_cases(&REPRO03_GENERATED_CASES[29..58]);
}

#[test]
fn repro03_generated_cases_part3() {
    run_generated_cases(&REPRO03_GENERATED_CASES[58..87]);
}

#[test]
fn repro03_generated_cases_part4() {
    run_generated_cases(&REPRO03_GENERATED_CASES[87..116]);
}

#[test]
fn repro03_generated_cases_part5() {
    run_generated_cases(&REPRO03_GENERATED_CASES[116..]);
}

#[test]
fn operator_matrix_fresh_and_warm() {
    let source = r#"
var vals = [
  3,
  -2,
  0,
  -0,
  1.5,
  NaN,
  Infinity,
  "5",
  true,
  null,
  undefined,
  {},
  {valueOf(){return 3}},
  {toString(){return "4"}},
  [1],
  1n,
  Symbol(),
  {[Symbol.toPrimitive](){return 2}}
];
var ops = [
  ["+", function(a,b){return a+b}],
  ["-", function(a,b){return a-b}],
  ["*", function(a,b){return a*b}],
  ["/", function(a,b){return a/b}],
  ["%", function(a,b){return a%b}],
  ["**", function(a,b){return a**b}],
  ["&", function(a,b){return a&b}],
  ["|", function(a,b){return a|b}],
  ["^", function(a,b){return a^b}],
  ["<<", function(a,b){return a<<b}],
  [">>", function(a,b){return a>>b}],
  [">>>", function(a,b){return a>>>b}],
  ["==", function(a,b){return a==b}],
  ["!=", function(a,b){return a!=b}],
  ["===", function(a,b){return a===b}],
  ["!==", function(a,b){return a!==b}],
  ["<", function(a,b){return a<b}],
  ["<=", function(a,b){return a<=b}],
  [">", function(a,b){return a>b}],
  [">=", function(a,b){return a>=b}]
];
function runMatrix(warm) {
  var h = 0;
  for (var oi = 0; oi < ops.length; oi++) {
    var fn = ops[oi][1];
    if (warm) {
      for (var w = 0; w < 200; w++) fn(2, 3);
    }
    for (var i = 0; i < vals.length; i++) {
      for (var j = 0; j < vals.length; j++) {
        var r;
        try {
          var v = fn(vals[i], vals[j]);
          r = Object.is(v, -0) ? "-0" : (typeof v === "number" && Number.isFinite(v) && !Number.isInteger(v) ? "number:" + v.toPrecision(14) : (typeof v + ":" + String(v)));
        } catch (e) {
          r = "!" + e.name;
        }
        for (var c = 0; c < r.length; c++) h = (h * 31 + r.charCodeAt(c)) | 0;
      }
    }
  }
  return h;
}
var freshHash = runMatrix(false);
var warmHash = runMatrix(true);
var checks = [];
function chk(name, got, want) { if (got !== want) checks.push(name + ":" + got + "!=" + want); }
var addFn = ops[0][1];
var powFn = ops[5][1];
chk("arr+1", addFn([1], 1), "11");
chk("valueOf+1", addFn({valueOf(){return 3}}, 1), 4);
chk("1**NaN", Number.isNaN(powFn(1, NaN)), true);
chk("(-1)**Inf", Number.isNaN(powFn(-1, Infinity)), true);
try { addFn(1n, 1); checks.push("1n+1:no-throw"); } catch (e) { chk("1n+1", e.name, "TypeError"); }
try { addFn(Symbol(), 1); checks.push("sym+1:no-throw"); } catch (e) { chk("sym+1", e.name, "TypeError"); }
(freshHash === warmHash) + "|" + freshHash + "|" + checks.join(",");
"#;

    assert_matches_expected("operator matrix", source, "true|2081212743|");
}

#[test]
fn resizable_buffer_typed_array_length_in_hot_loop() {
    let source = r#"
function readLen(ta) {
  var s = 0;
  for (var i = 0; i < 200; i++) s += ta.length;
  return s;
}
var fixed = new Int32Array(4);
var rab = new ArrayBuffer(16, { maxByteLength: 64 });
var tracking = new Int32Array(rab);
var fixedView = new Int32Array(rab, 0, 2);
var r0 = readLen(fixed);
rab.resize(32);
var r1 = readLen(tracking);
rab.resize(4);
var r2 = readLen(tracking);
var r3 = readLen(fixedView);
rab.resize(16);
var r4 = readLen(tracking);
var r5 = readLen(fixedView);
[r0, r1, r2, r3, r4, r5].join(',');
"#;
    assert_matches_expected("resizable length", source, "800,1600,200,0,800,400");
}

#[test]
fn resizable_buffer_resized_inside_hot_loop() {
    let source = r#"
function run() {
  var rab = new ArrayBuffer(16, { maxByteLength: 64 });
  var ta = new Int32Array(rab);
  for (var i = 0; i < ta.length; i++) ta[i] = i + 1;
  var out = [];
  var sum = 0;
  for (var i = 0; i < 300; i++) {
    if (i === 100) {
      rab.resize(32);
      ta[6] = 77;
    } else if (i === 200) {
      rab.resize(8);
    }
    var len = ta.length;
    var v = ta[6];
    sum += len + (v === undefined ? -1 : v);
    if (i === 0 || i === 99 || i === 100 || i === 199 || i === 200 || i === 299) {
      out.push(len + ':' + v + ':' + ta[0]);
    }
  }
  return sum + '|' + out.join(',');
}
run();
"#;
    assert_matches_expected(
        "resizable in loop",
        source,
        "8900|4:undefined:1,4:undefined:1,8:77:1,8:77:1,2:undefined:1,2:undefined:1",
    );
}

#[test]
fn detachable_buffer_detached_inside_hot_loop() {
    let source = r#"
function run() {
  var ab = new ArrayBuffer(16);
  var ta = new Int32Array(ab);
  for (var i = 0; i < ta.length; i++) ta[i] = i + 10;
  var out = [];
  var sum = 0;
  for (var i = 0; i < 300; i++) {
    if (i === 150) {
      ab.transfer();
    }
    var len = ta.length;
    var v = ta[1];
    sum += len + (v === undefined ? -1 : v);
    if (i === 0 || i === 149 || i === 150 || i === 299) {
      out.push(len + ':' + v);
    }
  }
  return sum + '|' + out.join(',');
}
run();
"#;
    assert_matches_expected(
        "detach in loop",
        source,
        "2100|4:11,4:11,0:undefined,0:undefined",
    );
}

#[test]
fn global_setter_mutates_state() {
    let source = r#"
var h = 0;
Object.defineProperty(globalThis, 'gsMut', {
  set(x) { h += x; },
  get() { return h; },
  configurable: true
});
function step(i) {
  gsMut = i;
  return gsMut;
}
var sum = 0;
for (var i = 0; i < 300; i++) {
  sum += step(i);
}
sum + ':' + h;
"#;
    assert_matches_expected("global setter mutates", source, "4499950:44850");
}

#[test]
fn global_setter_throws_caught_and_uncaught() {
    let caught = r#"
Object.defineProperty(globalThis, 'gsThrow', {
  set(x) { if (x >= 150) throw new RangeError('boom:' + x); },
  configurable: true
});
function step(i) {
  try {
    gsThrow = i;
    return 'ok';
  } catch (e) {
    return e.name + ':' + e.message;
  }
}
var log = [];
for (var i = 0; i < 300; i++) {
  var r = step(i);
  if (i === 0 || i === 149 || i === 150 || i === 299) log.push(r);
}
log.join('|');
"#;
    assert_matches_expected(
        "global setter caught throw",
        caught,
        "ok|ok|RangeError:boom:150|RangeError:boom:299",
    );

    let uncaught = r#"
Object.defineProperty(globalThis, 'gsUncaught', {
  set(x) { if (x === 200) throw new TypeError('fatal'); },
  configurable: true
});
function step(i) {
  gsUncaught = i;
}
for (var i = 0; i < 300; i++) {
  step(i);
}
'unreachable';
"#;
    assert_matches_expected(
        "global setter uncaught throw",
        uncaught,
        "error: TypeError: fatal",
    );
}

#[test]
fn global_setter_defines_another_global() {
    let source = r#"
Object.defineProperty(globalThis, 'gsDef', {
  set(x) { globalThis.gsOther = x * 2; },
  configurable: true
});
function step(i) {
  gsDef = i;
  return gsOther;
}
var sum = 0;
for (var i = 0; i < 300; i++) {
  sum += step(i);
}
sum;
"#;
    assert_matches_expected("global setter defines global", source, "89700");
}

#[test]
fn global_typeof_vs_bare_undeclared_hot() {
    let source = r#"
function tTypeof() {
  return typeof nopeTypeofGlobal;
}
function tBare() {
  try {
    return nopeBareGlobal;
  } catch (e) {
    return e.name;
  }
}
var out = [];
for (var i = 0; i < 300; i++) {
  var a = tTypeof();
  var b = tBare();
  if (i === 0 || i === 150 || i === 299) out.push(a + ':' + b);
}
out.join('|');
"#;
    assert_matches_expected(
        "typeof vs bare undeclared",
        source,
        "undefined:ReferenceError|undefined:ReferenceError|undefined:ReferenceError",
    );
}

#[test]
fn global_delete_read_redefine_hot() {
    let source = r#"
globalThis.gdHot = 10;
function readGd() {
  try {
    return gdHot;
  } catch (e) {
    return e.name;
  }
}
var out = [];
for (var i = 0; i < 300; i++) {
  if (i === 100) delete globalThis.gdHot;
  if (i === 200) globalThis.gdHot = 42;
  var r = readGd();
  if (i === 0 || i === 99 || i === 100 || i === 199 || i === 200 || i === 299) {
    out.push(String(r));
  }
}
out.join('|');
"#;
    assert_matches_expected(
        "global delete read redefine",
        source,
        "10|10|ReferenceError|ReferenceError|42|42",
    );
}

#[test]
fn global_readonly_strict_vs_sloppy_hot() {
    let source = r#"
Object.defineProperty(globalThis, 'gRoSloppy', { value: 1, configurable: true });
Object.defineProperty(globalThis, 'gRoStrict', { value: 2, configurable: true });
function writeSloppy() {
  gRoSloppy = 99;
  return gRoSloppy;
}
function writeStrict() {
  'use strict';
  try {
    gRoStrict = 99;
    return 'no';
  } catch (e) {
    return e.name + ':' + gRoStrict;
  }
}
var out = [];
for (var i = 0; i < 300; i++) {
  var a = writeSloppy();
  var b = writeStrict();
  if (i === 0 || i === 150 || i === 299) out.push(a + '|' + b);
}
out.join(',');
"#;
    assert_matches_expected(
        "global readonly strict vs sloppy",
        source,
        "1|TypeError:2,1|TypeError:2,1|TypeError:2",
    );
}

#[test]
fn to_numeric_inc_dec_edges() {
    let source = r#"
function runUpdates(v) {
  var a = v, b = v, c = v, d = v;
  var r1 = a++;
  var r2 = ++b;
  var r3 = c--;
  var r4 = --d;
  return [
    Object.is(r1, -0) ? '-0' : String(r1),
    Object.is(a, -0) ? '-0' : String(a),
    Object.is(r2, -0) ? '-0' : String(r2),
    Object.is(b, -0) ? '-0' : String(b),
    Object.is(r3, -0) ? '-0' : String(r3),
    Object.is(c, -0) ? '-0' : String(c),
    Object.is(r4, -0) ? '-0' : String(r4),
    Object.is(d, -0) ? '-0' : String(d),
  ].join(',');
}
function runObj(tag) {
  var calls = 0;
  var o = { valueOf: function() { calls++; return 7; } };
  var x = o;
  var r = tag === 0 ? x++ : tag === 1 ? ++x : tag === 2 ? x-- : --x;
  return r + ':' + x + ':' + calls;
}
var vals = [0, -0, 2147483647, -2147483648, 1.5, -2.5, 10n, 0n, "5", "", NaN, undefined];
var out = [];
for (var iter = 0; iter < 150; iter++) {
  var snap = [];
  for (var i = 0; i < vals.length; i++) {
    snap.push(runUpdates(vals[i]));
  }
  for (var t = 0; t < 4; t++) {
    snap.push(runObj(t));
  }
  if (iter === 0 || iter === 149) out.push(snap.join('|'));
}
out.join('||');
"#;
    let half = "0,1,1,1,0,-1,-1,-1|-0,1,1,1,-0,-1,-1,-1|2147483647,2147483648,2147483648,2147483648,2147483647,2147483646,2147483646,2147483646|-2147483648,-2147483647,-2147483647,-2147483647,-2147483648,-2147483649,-2147483649,-2147483649|1.5,2.5,2.5,2.5,1.5,0.5,0.5,0.5|-2.5,-1.5,-1.5,-1.5,-2.5,-3.5,-3.5,-3.5|10,11,11,11,10,9,9,9|0,1,1,1,0,-1,-1,-1|5,6,6,6,5,4,4,4|0,1,1,1,0,-1,-1,-1|NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN|NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN|7:8:1|8:8:1|7:6:1|6:6:1";
    let expected = format!("{half}||{half}");
    assert_matches_expected("to_numeric inc/dec edges", source, &expected);
}

#[test]
fn postfix_counter_typed_array_and_array() {
    let source = r#"
function writeU8Postfix(o, n) {
  var p = 0;
  for (var i = 0; i < n; i++) {
    o[p++] = i & 255;
  }
  return p;
}
function writeU8Stmt(o, n) {
  var p = 0;
  for (var i = 0; i < n; i++) {
    o[p] = (i * 3) & 255;
    p++;
  }
  return p;
}
function readU8Postfix(s, n) {
  var p = 0, sum = 0;
  for (var i = 0; i < n; i++) {
    sum += s[p++];
  }
  return sum;
}
function writeArrPostfix(a, n) {
  var p = 0;
  for (var i = 0; i < n; i++) {
    a[p++] = i;
  }
  return p;
}
function writeArrStmt(a, n) {
  var p = 0;
  for (var i = 0; i < n; i++) {
    a[p] = i * 2;
    p++;
  }
  return p;
}
function readArrPostfix(a, n) {
  var p = 0, sum = 0;
  for (var i = 0; i < n; i++) {
    sum += a[p++];
  }
  return sum;
}
var u1 = new Uint8Array(64);
var u2 = new Uint8Array(64);
var a1 = new Array(64);
var a2 = new Array(64);
var out = 0;
for (var k = 0; k < 200; k++) {
  out += writeU8Postfix(u1, 64);
  out += writeU8Stmt(u2, 64);
  out += readU8Postfix(u1, 64) + readU8Postfix(u2, 64);
  out += writeArrPostfix(a1, 64);
  out += writeArrStmt(a2, 64);
  out += readArrPostfix(a1, 64) + readArrPostfix(a2, 64);
}
out;
"#;
    assert_matches_expected("postfix counter TA and Array", source, "2873600");
}

#[test]
fn integral_double_index_array_and_typed_array() {
    let source = r#"
function readAt(c, k) {
  return c[k];
}
function writeAt(c, k, v) {
  c[k] = v;
}
var arr = [10, 20, 30, 40];
arr[1.5] = 99;
var ta = new Uint8Array([5, 6, 7, 8]);
var out = [];
for (var i = 0; i < 200; i++) {
  var k2 = 2.0;
  var kf = 1.5;
  var kz = -0.0;
  var kn = NaN;
  writeAt(arr, k2, i);
  writeAt(ta, k2, i & 255);
  if (i === 0 || i === 199) {
    out.push([
      readAt(arr, k2),
      readAt(arr, kf),
      readAt(arr, kz),
      String(readAt(arr, kn)),
      readAt(ta, k2),
      String(readAt(ta, kf)),
      readAt(ta, kz),
      String(readAt(ta, kn)),
    ].join(','));
  }
}
out.join('|');
"#;
    assert_matches_expected(
        "integral double index",
        source,
        "0,99,10,undefined,0,undefined,5,undefined|199,99,10,undefined,199,undefined,5,undefined",
    );
}

#[test]
fn arrow_callback_throws_mid_iteration() {
    let caught = r#"
function run() {
  var obj = {
    limit: 3,
    count: 0,
    filterThrow(arr) {
      return arr.filter((x) => {
        this.count += 1;
        if (x === this.limit) {
          throw new Error("boom:" + this.count);
        }
        return x > 0;
      });
    },
    mapThrow(arr) {
      return arr.map((x) => {
        this.count += 1;
        if (x === this.limit) {
          throw new RangeError("map:" + this.count);
        }
        return x + this.limit;
      });
    },
    forEachThrow(arr) {
      arr.forEach((x) => {
        this.count += 1;
        if (x === this.limit) {
          throw "fe:" + this.count;
        }
      });
    }
  };
  var arr = [1, 2, 3, 4, 5, 6, 7, 8];
  var out = [];
  for (var i = 0; i < 40; i++) {
    obj.limit = (i === 39) ? 5 : 99;
    try {
      out.push(obj.filterThrow(arr).length);
    } catch (e) {
      out.push(e.message);
    }
    try {
      out.push(obj.mapThrow(arr).length);
    } catch (e) {
      out.push(e.name + ":" + e.message);
    }
    try {
      obj.forEachThrow(arr);
      out.push("ok");
    } catch (e) {
      out.push(e);
    }
  }
  return out.join("|");
}
run();
"#;
    let want_caught = format!("{}boom:941|RangeError:map:946|fe:951", "8|8|ok|".repeat(39));
    assert_matches_expected("arrow callback throws caught", caught, &want_caught);

    let uncaught = r#"
var obj = {
  boomAt: 40,
  run(arr) {
    return arr.map((x) => {
      if (x === this.boomAt) {
        throw new TypeError("uncaught:" + this.boomAt);
      }
      return x * 2;
    });
  }
};
var arr = [];
for (var i = 0; i < 64; i++) arr.push(i);
obj.run(arr);
"#;
    assert_matches_expected(
        "arrow callback throws uncaught",
        uncaught,
        "error: TypeError: uncaught:40",
    );
}

#[test]
fn arrow_callback_bailout_mid_iteration() {
    let source = r#"
var obj = {
  scale: 2,
  acc: 0,
  computeMap(arr) {
    return arr.map((x) => {
      var v = x * this.scale;
      this.acc += v;
      return v;
    });
  },
  computeFilter(arr) {
    return arr.filter((x) => (x + this.scale) > 20);
  },
  computeForEach(arr) {
    arr.forEach((x) => {
      this.acc += x + this.scale;
    });
  }
};
var arr = [];
for (var i = 0; i < 64; i++) arr.push(i);
var out = [];
for (var r = 0; r < 60; r++) {
  if (r === 40) {
    obj.scale = 1.5;
    arr[50] = "7";
  } else if (r === 50) {
    obj.scale = 3;
    arr[10] = 2.25;
  }
  var m = obj.computeMap(arr);
  var f = obj.computeFilter(arr);
  obj.computeForEach(arr);
  if (r === 39 || r === 40 || r === 50 || r === 59) {
    out.push([m[10], m[50], f.length, obj.acc].join(","));
  }
}
out.join("|");
"#;
    let check = |label: &str, got: &str| {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in got.bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        assert_eq!(
            got.len(),
            11_114,
            "arrow callback bailout mid-iteration [{label}] len"
        );
        assert!(
            got.starts_with(
                "20,100,45,247040|15,10.5,45,251299.571.552.553.554.555.556.557.558.559.560.561.562.563.564"
            ),
            "arrow callback bailout mid-iteration [{label}] prefix"
        );
        assert!(
            got.ends_with("373839404142434445464748495051527354555657585960616263646566"),
            "arrow callback bailout mid-iteration [{label}] suffix"
        );
        assert_eq!(
            h, 0x7177_b250_75c3_edfe,
            "arrow callback bailout mid-iteration [{label}] fnv1a"
        );
    };
    check("interpreter", &outcome(source, interpreter()));
    for (name, config) in jit_configs() {
        check(name, &outcome(source, config));
    }
}

#[test]
fn arrow_callback_mutates_array() {
    let source = r#"
var obj = {
  tag: 100,
  runFilter(arr) {
    return arr.filter((x, i, a) => {
      if (i === 1) a.push(this.tag + i);
      if (i === 3) a[5] = this.tag + 50;
      if (i === 4) a.pop();
      if (i === 6) a.length = 8;
      return x >= 2;
    });
  },
  runMap(arr) {
    return arr.map((x, i, a) => {
      if (i === 0) a.push(this.tag);
      if (i === 2) a[4] = x + this.tag;
      if (i === 5) a.length = 6;
      return x + this.tag;
    });
  },
  runForEach(arr) {
    var seen = [];
    arr.forEach((x, i, a) => {
      seen.push(x);
      if (i === 1) a[2] = this.tag;
      if (i === 2) a.push(this.tag + 1);
      if (i === 4) a.pop();
      if (i === 5) a.length = 6;
    });
    return seen;
  }
};
var out = [];
for (var k = 0; k < 20; k++) {
  obj.tag = 100 + k;
  var a1 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
  var a2 = [1, 2, 3, 4, 5, 6, 7, 8, 9];
  var a3 = [10, 20, 30, 40, 50, 60, 70, 80];
  var r1 = obj.runFilter(a1);
  var r2 = obj.runMap(a2);
  var r3 = obj.runForEach(a3);
  if (k === 0 || k === 19) {
    out.push([
      r1.join(","),
      a1.join(","),
      r2.join(","),
      a2.join(","),
      r3.join(","),
      a3.join(","),
    ].join(";"));
  }
}
out.join("|");
"#;
    assert_matches_expected(
        "arrow callback mutates array",
        source,
        "2,3,4,150,6,7;0,1,2,3,4,150,6,7;101,102,103,104,203,106,,,;1,2,3,4,103,6;10,20,100,40,50,60;10,20,100,40,50,60|2,3,4,169,6,7;0,1,2,3,4,169,6,7;120,121,122,123,241,125,,,;1,2,3,4,122,6;10,20,119,40,50,60;10,20,119,40,50,60",
    );
}

#[test]
fn arrow_callback_nested_builtin() {
    let source = r#"
var obj = {
  offset: 1,
  min: 2,
  nestedMap(matrix) {
    return matrix.map((row) => {
      return row.map((cell) => cell + this.offset);
    });
  },
  nestedFilter(matrix) {
    return matrix.filter((row) => {
      return row.filter((cell) => cell >= this.min).length >= 2;
    });
  },
  nestedForEach(matrix) {
    var sum = 0;
    matrix.forEach((row) => {
      row.forEach((cell) => {
        sum += cell * this.offset;
      });
    });
    return sum;
  }
};
var matrix = [
  [1, 2, 3, 4],
  [0, 1, 0, 1],
  [2, 2, 2, 2],
  [5, 0, 6, 0],
  [1, 1, 1, 1],
  [3, 4, 5, 6]
];
var out = [];
for (var i = 0; i < 40; i++) {
  obj.offset = (i % 5) + 1;
  obj.min = (i % 3) + 1;
  var m = obj.nestedMap(matrix);
  var f = obj.nestedFilter(matrix);
  var s = obj.nestedForEach(matrix);
  if (i === 0 || i === 39) {
    out.push([
      m.map((r) => r.join(".")).join("/"),
      f.length,
      s,
    ].join(","));
  }
}
out.join("|");
"#;
    assert_matches_expected(
        "arrow callback nested builtin",
        source,
        "2.3.4.5/1.2.1.2/3.3.3.3/6.1.7.1/2.2.2.2/4.5.6.7,6,53|6.7.8.9/5.6.5.6/7.7.7.7/10.5.11.5/6.6.6.6/8.9.10.11,6,265",
    );
}

#[test]
fn self_reentrant_recompile_and_disable_returns_cleanly() {
    let source = r#"
function selfMutate(depth, obj, mode) {
  var before = obj.a + depth;
  var inner = 0;
  if (depth > 0) {
    if (mode === 1) {
      // Trigger nested calls that cross tier-up thresholds while outer frame stays live.
      for (var i = 0; i < 60; i++) {
        inner += selfMutate(0, { a: i }, 0);
      }
    } else if (mode === 2) {
      // Change feedback/shape repeatedly in nested calls to force bailout/recompile/disable.
      inner += selfMutate(depth - 1, { a: "str" + depth, b: depth }, 2);
      inner += selfMutate(depth - 1, { x: depth, a: depth * 2 }, 2);
    } else {
      inner += selfMutate(depth - 1, obj, 0);
    }
  }
  var after = (typeof obj.a === "number" ? obj.a : obj.a.length) + depth;
  return before + String(inner).length + after;
}

var acc = [];
// Warm up the monomorphic numeric shape first.
for (var w = 0; w < 80; w++) {
  acc.push(selfMutate(1, { a: w }, 0));
}
// Re-enter with nested loop that drives tier-up/recompilation inside outer call.
acc.push(selfMutate(1, { a: 7 }, 1));
// Re-enter with nested calls that change shapes/types to force bailouts/disabling.
for (var k = 0; k < 20; k++) {
  acc.push(selfMutate(2, { a: k }, 2));
}
// Continue calling after self-disable/recompile.
acc.push(selfMutate(2, { a: 11 }, 0));
acc.join(",");
"#;
    assert_matches_expected(
        "self re-entrant recompile and disable",
        source,
        "3,5,7,9,11,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42,44,46,48,50,52,54,56,58,60,62,64,66,68,70,72,74,76,78,80,82,84,86,88,90,92,94,96,98,100,102,105,107,109,111,113,115,117,119,121,123,125,127,129,131,133,135,137,139,141,143,145,147,149,151,153,155,157,159,161,163,20,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42,44,46,48,50,52,28",
    );
}

#[test]
fn for_in_snapshot_outer_loop_and_exits() {
    let source = r#"
function many(o, n) {
  let c = 0;
  for (let i = 0; i < n; i++) {
    for (const k in o) {
      c += k.length;
    }
  }
  return c;
}

function exits(o, p) {
  let out = [];
  outer: for (const a in o) {
    for (const b in p) {
      if (a === "bb" && b === "y") continue outer;
      if (a === "ccc" && b === "y") break outer;
      out.push(a + ":" + b);
    }
  }
  let ret = function () {
    for (const a in o) {
      for (const b in p) {
        if (a === "bb" && b === "y") return a + b;
      }
    }
    return "none";
  }();
  let caught = "none";
  try {
    for (const a in o) {
      for (const b in p) {
        if (a === "ccc" && b === "x") throw a + b;
      }
    }
  } catch (e) {
    caught = e;
  }
  return out.join(",") + "|" + ret + "|" + caught;
}

function deleteDuringLoop(make) {
  const o = make();
  const seen = [];
  for (const k in o) {
    seen.push(k);
    if (k === "a") delete o.c;
  }
  return seen.join(",");
}

function protoMutateDuringLoop() {
  const proto = { p1: 1, p2: 2 };
  const o = Object.create(proto);
  o.a = 1;
  o.b = 2;
  const seen = [];
  for (const k in o) {
    seen.push(k);
    if (k === "a") delete proto.p2;
  }
  return seen.join(",");
}

function* genForIn(o) {
  for (const k in o) {
    yield k;
  }
}

function runGen() {
  const o = { a: 1, b: 2, c: 3, d: 4 };
  const g = genForIn(o);
  const seen = [];
  seen.push(g.next().value);
  delete o.c;
  for (const v of g) {
    seen.push(v);
  }
  return seen.join(",");
}

const o = { a: 1, bb: 2, ccc: 3, dddd: 4 };
const p = { x: 1, y: 2, z: 3 };
let r = 0;
for (let i = 0; i < 60; i++) {
  r += many(o, 40);
}
const del = [];
for (let i = 0; i < 80; i++) {
  del.push(deleteDuringLoop(() => ({ a: 1, b: 2, c: 3, d: 4 })));
}
[
  r,
  exits(o, p),
  del[0],
  del[del.length - 1],
  protoMutateDuringLoop(),
  runGen(),
].join("||");
"#;
    assert_matches_expected(
        "for..in snapshot outer loop and exits",
        source,
        "24000||a:x,a:y,a:z,bb:x,ccc:x|bby|cccx||a,b,d||a,b,d||a,b,p1||a,b,d",
    );
}

#[test]
fn iterator_guard_replace_restore_and_spread() {
    let source = r#"
function sumForOf(arr) {
  let s = 0;
  for (const x of arr) s += x;
  return s;
}

function spreadAll(arr) {
  const f = (a, b, c) => a + b + c;
  return [...arr].join(",") + "|" + f(...arr);
}

const arr = [1, 2, 3];
const arrIterProto = Object.getPrototypeOf(arr[Symbol.iterator]());
const origArrNext = arrIterProto.next;
const iterProto = Object.getPrototypeOf(arrIterProto);
const origBaseNext = iterProto.next;

// Warm up fast path
let warm = 0;
for (let i = 0; i < 60; i++) warm += sumForOf(arr);

// 1. Replace ArrayIteratorPrototype.next before loop and between two spreads
const s1 = spreadAll(arr);
let calls = 0;
arrIterProto.next = function () {
  calls++;
  if (calls === 1) return { value: 10, done: false };
  if (calls === 2) return { value: 20, done: false };
  if (calls === 3) return { value: 30, done: false };
  calls = 0;
  return { value: undefined, done: true };
};
const s2 = spreadAll(arr);
const beforeLoop = sumForOf(arr);

// Restore
arrIterProto.next = origArrNext;
const s3 = spreadAll(arr);
const restoredSum = sumForOf(arr);

// 2. Replace ArrayIteratorPrototype.next inside a hot loop
function mutateInsideLoop(a) {
  let out = [];
  for (const x of a) {
    out.push(x);
    if (x === 2) {
      let n = 0;
      arrIterProto.next = function () {
        n++;
        if (n === 1) return { value: 99, done: false };
        return { value: undefined, done: true };
      };
    }
  }
  arrIterProto.next = origArrNext;
  return out.join(",");
}
const inside = mutateInsideLoop([1, 2, 3, 4]);

// 3. Map iterator override & restore
const m = new Map([["a", 1], ["b", 2]]);
const mapIterProto = Object.getPrototypeOf(m[Symbol.iterator]());
const origMapNext = mapIterProto.next;
const mapBefore = [...m].map(e => e[0] + e[1]).join(",");
let mCalls = 0;
mapIterProto.next = function () {
  mCalls++;
  if (mCalls === 1) return { value: ["z", 9], done: false };
  mCalls = 0;
  return { value: undefined, done: true };
};
const mapOverridden = [...m].map(e => e[0] + e[1]).join(",");
mapIterProto.next = origMapNext;
const mapRestored = [...m].map(e => e[0] + e[1]).join(",");

// 4. Set iterator override & restore
const st = new Set([5, 6]);
const setIterProto = Object.getPrototypeOf(st[Symbol.iterator]());
const origSetNext = setIterProto.next;
const setBefore = [...st].join(",");
let stCalls = 0;
setIterProto.next = function () {
  stCalls++;
  if (stCalls === 1) return { value: 42, done: false };
  stCalls = 0;
  return { value: undefined, done: true };
};
const setOverridden = [...st].join(",");
setIterProto.next = origSetNext;
const setRestored = [...st].join(",");

// 5. String iterator override via %IteratorPrototype%.next & restore
const strBefore = [..."ab"].join(",");
let strCalls = 0;
iterProto.next = function () {
  strCalls++;
  if (strCalls === 1) return { value: "X", done: false };
  strCalls = 0;
  return { value: undefined, done: true };
};
const strOverridden = [..."ab"].join(",");
iterProto.next = origBaseNext;
const strRestored = [..."ab"].join(",");

// 6. Single array with own [Symbol.iterator] and custom prototype
const own = [1, 2, 3];
own[Symbol.iterator] = function* () { yield 7; yield 8; };
const customProtoArr = [1, 2];
Object.setPrototypeOf(customProtoArr, {
  [Symbol.iterator]: function* () { yield 11; yield 12; }
});

[
  warm,
  s1,
  s2,
  beforeLoop,
  s3,
  restoredSum,
  inside,
  mapBefore,
  mapOverridden,
  mapRestored,
  setBefore,
  setOverridden,
  setRestored,
  strBefore,
  strOverridden,
  strRestored,
  [...own].join(","),
  [...customProtoArr].join(","),
].join("||");
"#;
    assert_matches_expected(
        "iterator guard replace/restore/spread",
        source,
        "360||1,2,3|6||10,20,30|60||60||1,2,3|6||6||1,2,3,4||a1,b2||z9||a1,b2||5,6||42||5,6||a,b||a,b||a,b||7,8||11,12",
    );
}

#[test]
fn array_destructuring_fast_path_and_overrides() {
    let source = r#"
function destr(arr) {
  const [a = 10, b = 20, c = 30] = arr;
  return a + ":" + b + ":" + c;
}

function destrShort(arr) {
  const [a, b, c] = arr;
  return String(a) + ":" + String(b) + ":" + String(c);
}

let acc = [];
for (let i = 0; i < 60; i++) {
  acc.push(destr([1, 2, 3]));
}
const missing = destrShort([4, 5]);
const defaults = destr([undefined, 6]);
const holes = destr([1, , 3]);

const arrIterProto = Object.getPrototypeOf([][Symbol.iterator]());
const origArrNext = arrIterProto.next;
let n = 0;
arrIterProto.next = function () {
  n++;
  if (n === 1) return { value: 100, done: false };
  if (n === 2) return { value: 200, done: false };
  n = 0;
  return { value: undefined, done: true };
};
const overridden = destr([1, 2, 3]);
arrIterProto.next = origArrNext;
const restored = destr([1, 2, 3]);

[
  acc[0],
  acc[acc.length - 1],
  missing,
  defaults,
  holes,
  overridden,
  restored,
].join("||");
"#;
    assert_matches_expected(
        "array destructuring fast path",
        source,
        "1:2:3||1:2:3||4:5:undefined||10:6:30||1:20:3||100:200:30||1:2:3",
    );
}

#[test]
fn checked_ctx_slots_counter_tdz_and_gc_barrier() {
    let source = r#"
function makeCounter() {
  let c = 0;
  return () => {
    c = c + 1;
    return c;
  };
}
const counter = makeCounter();
let lastCount = 0;
for (let i = 0; i < 200; i++) {
  lastCount = counter();
}

function makeTdzRead() {
  const read = () => x;
  let results = [];
  for (let i = 0; i < 80; i++) {
    try {
      results.push(read());
    } catch (e) {
      results.push(e.name);
    }
  }
  let x = 42;
  for (let i = 0; i < 80; i++) {
    results.push(read());
  }
  return results[0] + ":" + results[79] + ":" + results[80] + ":" + results[159];
}

function makeTdzWrite() {
  const write = (v) => { y = v; };
  let results = [];
  for (let i = 0; i < 80; i++) {
    try {
      write(i);
      results.push("ok");
    } catch (e) {
      results.push(e.name);
    }
  }
  let y = 0;
  for (let i = 0; i < 80; i++) {
    write(i + 10);
    results.push(y);
  }
  return results[0] + ":" + results[79] + ":" + results[80] + ":" + results[159];
}

function makeGcHolder() {
  let slot = { n: 0 };
  const set = (v) => { slot = v; };
  const get = () => slot;
  for (let i = 0; i < 250; i++) {
    let fresh = { n: i, arr: [i, i + 1, i + 2] };
    set(fresh);
    if (i % 50 === 0) {
      let churn = [];
      for (let j = 0; j < 200; j++) churn.push({ j });
    }
  }
  return get().n + ":" + get().arr[2];
}

[lastCount, makeTdzRead(), makeTdzWrite(), makeGcHolder()].join("||");
"#;
    assert_matches_expected(
        "checked ctx slots",
        source,
        "200||ReferenceError:ReferenceError:42:42||ReferenceError:ReferenceError:10:89||249:251",
    );
}

#[test]
fn shared_jit_ctx_deep_recursion_range_error() {
    let source = r#"
function boom(n) {
  return boom(n + 1) + 1;
}
function run() {
  try {
    return boom(0);
  } catch (e) {
    return e.name;
  }
}
let out = [];
for (let i = 0; i < 4; i++) {
  out.push(run());
}
out.join("|");
"#;
    let want = outcome(source, interpreter());
    assert_eq!(want, "RangeError|RangeError|RangeError|RangeError");
    for (name, config) in jit_configs() {
        let got = outcome(source, config);
        assert_eq!(got, want, "shared JitContext deep recursion [{name}]");
    }
}

#[test]
fn shared_jit_ctx_throw_through_50_direct_frames() {
    let source = r#"
function dive(n, shouldThrow) {
  let tag = n * 3 + 1;
  if (n === 0) {
    if (shouldThrow) {
      throw new Error("boom:" + tag);
    }
    return tag;
  }
  let res = dive(n - 1, shouldThrow);
  return res + tag;
}
let warm = 0;
for (let i = 0; i < 60; i++) {
  warm += dive(5, false);
}
let caught = "";
try {
  dive(50, true);
} catch (e) {
  caught = e.name + ":" + e.message;
}
let after = dive(50, false);
warm + "|" + caught + "|" + after;
"#;
    assert_matches_expected(
        "shared JitContext throw 50 frames",
        source,
        "3060|Error:boom:1|3876",
    );
}

#[test]
fn shared_jit_ctx_deopt_innermost_of_5_frames() {
    let source = r#"
function f5(o) {
  return o.x + o.x;
}
function f4(o, k) {
  let keep = k + 4;
  return f5(o) + keep;
}
function f3(o, k) {
  let keep = k + 3;
  return f4(o, keep) + keep;
}
function f2(o, k) {
  let keep = k + 2;
  return f3(o, keep) + keep;
}
function f1(o, k) {
  let keep = k + 1;
  return f2(o, keep) + keep;
}
let base = { x: 10 };
let sum = 0;
for (let i = 0; i < 80; i++) {
  sum += f1(base, i);
}
let alt = { y: 1, x: 25 };
let deopt1 = f1(alt, 7);
let deopt2 = f1({ x: "hi" }, 2);
let deopt3 = f1(base, 9);
[sum, deopt1, deopt2, deopt3].join("|");
"#;
    assert_matches_expected(
        "shared JitContext deopt inner 5",
        source,
        "15840|98|hihi12853|76",
    );
}

#[test]
fn shared_jit_ctx_gc_inside_nested_direct_call() {
    let source = r#"
function leaf(n, box) {
  let acc = [];
  for (let i = 0; i < 60; i++) {
    acc.push({ v: n + i, inner: [i, i + 1, i + 2, i + 3] });
  }
  return acc[59].v + acc[59].inner[3] + box.id;
}
function f4(n) {
  let box = { id: n * 4 };
  let r = leaf(n, box);
  return r + box.id;
}
function f3(n) {
  let box = { id: n * 3 };
  let r = f4(n + 1);
  return r + box.id;
}
function f2(n) {
  let box = { id: n * 2 };
  let r = f3(n + 1);
  return r + box.id;
}
function f1(n) {
  let box = { id: n };
  let r = f2(n + 1);
  return r + box.id;
}
let total = 0;
for (let i = 0; i < 120; i++) {
  total += f1(i);
}
total;
"#;
    let run_with_gc = |mut config: VmConfig| -> (String, u64) {
        config.max_heap_bytes = 2 * 1024 * 1024;
        let mut realm = match Realm::with_config(config) {
            Ok(realm) => realm,
            Err(err) => return (format!("realm: {err}"), 0),
        };
        realm.set_verify_minor_gc_edges(true);
        let out = match realm.eval(source) {
            Ok(v) => realm.format_value(v),
            Err(e) => format!("error: {e}"),
        };
        (out, realm.stats().gc_runs)
    };
    let expected = "125820";
    let (interp, interp_gc) = run_with_gc(interpreter());
    assert!(
        interp_gc > 0,
        "expected GC to run during nested direct calls"
    );
    assert_eq!(
        interp, expected,
        "shared JitContext gc nested [interpreter]"
    );
    for (name, config) in jit_configs() {
        let (got, got_gc) = run_with_gc(config);
        assert!(got_gc > 0, "expected GC to run [{name}]");
        assert_eq!(got, expected, "shared JitContext gc nested [{name}]");
    }
}

#[test]
fn shared_jit_ctx_callee_grows_reg_stack() {
    let source = r#"
function bigFrame(x) {
  let a0 = x + 0, a1 = x + 1, a2 = x + 2, a3 = x + 3;
  let a4 = x + 4, a5 = x + 5, a6 = x + 6, a7 = x + 7;
  let a8 = x + 8, a9 = x + 9, a10 = x + 10, a11 = x + 11;
  let a12 = x + 12, a13 = x + 13, a14 = x + 14, a15 = x + 15;
  let a16 = x + 16, a17 = x + 17, a18 = x + 18, a19 = x + 19;
  let a20 = x + 20, a21 = x + 21, a22 = x + 22, a23 = x + 23;
  let a24 = x + 24, a25 = x + 25, a26 = x + 26, a27 = x + 27;
  let a28 = x + 28, a29 = x + 29, a30 = x + 30, a31 = x + 31;
  return a0 + a7 + a15 + a23 + a31;
}
function recurse(depth, x) {
  let keep1 = depth * 2 + 1;
  let keep2 = x + 5;
  if (depth === 0) {
    return bigFrame(keep2) + keep1;
  }
  let inner = recurse(depth - 1, keep2);
  return inner + keep1 + keep2;
}
let acc = 0;
for (let i = 0; i < 40; i++) {
  acc += recurse(120, i);
}
acc;
"#;
    assert_matches_expected("shared JitContext grow reg_stack", source, "2259180");
}

#[test]
fn shared_jit_ctx_fuel_exhausted_in_nested_call() {
    let source = r#"
function inner(n, spin) {
  if (n <= 0) {
    let s = 0;
    for (let i = 0; i < spin; i++) s += i;
    return s;
  }
  return inner(n - 1, spin) + 1;
}
function outer(n, spin) {
  return inner(n, spin) + 10;
}
let warm = 0;
for (let i = 0; i < 60; i++) {
  warm += outer(5, 5);
}
outer(5, 10000);
"#;
    let run_with_fuel = |config: VmConfig| -> String {
        let mut realm = match Realm::with_config(config) {
            Ok(realm) => realm,
            Err(err) => return format!("realm: {err}"),
        };
        realm.set_verify_minor_gc_edges(true);
        realm.set_fuel(5_000);
        match realm.eval(source) {
            Ok(v) => realm.format_value(v),
            Err(e) => format!("error: {e}"),
        }
    };
    let expected = "error: FuelExhausted: instruction budget depleted";
    assert_eq!(
        run_with_fuel(interpreter()),
        expected,
        "shared JitContext fuel exhausted [interpreter]"
    );
    for (name, config) in jit_configs() {
        let got = run_with_fuel(config);
        assert_eq!(got, expected, "shared JitContext fuel exhausted [{name}]");
    }
}

#[test]
fn shared_jit_ctx_disable_jit_mid_chain() {
    let source = r#"
function leaf(flag, v) {
  if (flag) {
    disableJitNow();
  }
  return v + 7;
}
function mid(flag, v) {
  let keep = v * 2;
  return leaf(flag, v + 1) + keep;
}
function top(flag, v) {
  let keep = v + 100;
  return mid(flag, v + 1) + keep;
}
let warm = 0;
for (let i = 0; i < 60; i++) {
  warm += top(false, i);
}
let crossed = top(true, 10);
let after = top(false, 20);
[warm, crossed, after].join("|");
"#;
    let run_with_hook = |config: VmConfig| -> String {
        let mut realm = match Realm::with_config(config) {
            Ok(realm) => realm,
            Err(err) => return format!("realm: {err}"),
        };
        realm.set_verify_minor_gc_edges(true);
        if let Err(err) = realm.register_host_fn(
            "disableJitNow",
            Box::new(|vm, _args| {
                vm.set_jit_enabled(false);
                Ok(ecmar::JsValue::undefined())
            }),
        ) {
            return format!("register host fn: {err}");
        }
        match realm.eval(source) {
            Ok(v) => realm.format_value(v),
            Err(e) => format!("error: {e}"),
        }
    };
    let expected = "13740|151|191";
    assert_eq!(
        run_with_hook(interpreter()),
        expected,
        "shared JitContext disable jit mid-chain [interpreter]"
    );
    for (name, config) in jit_configs() {
        let got = run_with_hook(config);
        assert_eq!(
            got, expected,
            "shared JitContext disable jit mid-chain [{name}]"
        );
    }
}

#[test]
fn direct_call_private_methods() {
    let source = r#"
class P {
  #x = 1;
  #m(a) { return a + this.#x; }
  pm(a) { return this.#m(a); }
  inc() { this.#x++; return this.#x; }
}
class Other {
  pm(a) { return a; }
}
const p = new P();
let sum = 0;
for (let i = 0; i < 400; i++) {
  sum += p.pm(i & 7);
}
const afterInc = p.inc();
const afterPm = p.pm(10);
let bad = "ok";
try {
  p.pm.call(new Other(), 1);
} catch (e) {
  bad = e.name;
}
[sum, afterInc, afterPm, bad].join("|");
"#;
    assert_matches_expected("direct_call_private_methods", source, "1800|2|12|TypeError");
}

#[test]
fn direct_call_class_constructors() {
    let source = r#"
class Point {
  constructor(x, y) {
    this.x = x;
    this.y = y;
  }
}
class ReturnsObj {
  constructor(v) {
    this.v = v;
    return { custom: v * 2 };
  }
}
class ReturnsPrim {
  constructor(v) {
    this.v = v;
    return 42;
  }
}
class Base {
  constructor(a) {
    this.a = a;
  }
}
class Sub extends Base {
  constructor(a, b) {
    super(a);
    this.b = b;
  }
}
let s = 0;
let ro = 0;
let rp = 0;
let sub = 0;
for (let i = 0; i < 300; i++) {
  const p = new Point(i & 3, (i + 1) & 3);
  s += p.x + p.y;
  ro += new ReturnsObj(i & 3).custom;
  rp += new ReturnsPrim(i & 3).v;
  const q = new Sub(1, i & 3);
  sub += q.a + q.b;
}
let noNew = "ok";
try {
  Point(1, 2);
} catch (e) {
  noNew = e.name;
}
[s, ro, rp, sub, noNew].join("|");
"#;
    assert_matches_expected(
        "direct_call_class_constructors",
        source,
        "900|900|450|750|TypeError",
    );
}

#[test]
fn direct_call_fn_call() {
    let source = r#"
function sloppy(a, b) { return [typeof this, this && this.v, a + b].join(":"); }
function strictFn(a, b) { "use strict"; return [this === null ? "null" : this === undefined ? "undef" : typeof this, a + b].join(":"); }
function add(a, b) { return a + b; }
let sum = 0;
for (let i = 0; i < 400; i++) {
  sum += add.call(null, i & 7, 1);
}
const obj = { v: 99 };
const s1 = sloppy.call(obj, 2, 3);
const s2 = sloppy.call(null, 2, 3);
const s3 = sloppy.call(undefined, 2, 3);
const st1 = strictFn.call(null, 4, 5);
const st2 = strictFn.call(undefined, 4, 5);
const origCall = Function.prototype.call;
Function.prototype.call = function(thisArg, a, b) { return origCall.apply(this, [thisArg, a, b]) + 1000; };
let patched = 0;
for (let i = 0; i < 10; i++) {
  patched += add.call(null, 1, 2);
}
Function.prototype.call = origCall;
[sum, s1, s2, s3, st1, st2, patched].join("|");
"#;
    assert_matches_expected(
        "direct_call_fn_call",
        source,
        "1800|object:99:5|object::5|object::5|null:9|undef:9|10030",
    );
}

#[test]
fn direct_call_fn_apply_and_spread() {
    let source = r#"
function sumAll(a, b, c, d, e, f, g, h) {
  return (a || 0) + (b || 0) + (c || 0) + (d || 0) + (e || 0) + (f || 0) + (g || 0) + (h || 0);
}
const a0 = [];
const a2 = [1, 2];
const a8 = [1, 2, 3, 4, 5, 6, 7, 8];
const a9 = [1, 2, 3, 4, 5, 6, 7, 8, 9];
const holey = [1, , 3];
let total = 0;
for (let i = 0; i < 300; i++) {
  total += sumAll.apply(null, a0);
  total += sumAll.apply(null, a2);
  total += sumAll.apply(null, a8);
  total += sumAll(...a0);
  total += sumAll(...a2);
  total += sumAll(...a8);
}
const bigApply = sumAll.apply(null, a9);
const bigSpread = sumAll(...a9);
const holeApply = sumAll.apply(null, holey);
const holeSpread = sumAll(...holey);

const iterProto = Object.getPrototypeOf([][Symbol.iterator]());
const origNext = iterProto.next;
let calls = 0;
iterProto.next = function() {
  calls++;
  if (calls <= 2) return { value: 10, done: false };
  return { value: undefined, done: true };
};
const patchedSpread = sumAll(...a2);
iterProto.next = origNext;

[total, bigApply, bigSpread, holeApply, holeSpread, patchedSpread].join("|");
"#;
    assert_matches_expected(
        "direct_call_fn_apply_and_spread",
        source,
        "23400|36|36|4|4|20",
    );
}

#[test]
fn direct_call_rest_parameters() {
    let source = r#"
function f(a, ...rest) {
  let s = a === undefined ? -1 : a;
  for (let i = 0; i < rest.length; i++) s += rest[i];
  return s + rest.length * 100;
}
function nested(x, y, z) {
  return f(x) + f(x, y) + f(x, y, z);
}
let total = 0;
for (let i = 0; i < 300; i++) {
  total += f();
  total += f(1);
  total += f(1, 2);
  total += f(1, 2, 3, 4, 5);
  total += nested(1, 2, 3);
}
[total, f(), f(1), f(1, 2), f(1, 2, 3, 4, 5)].join("|");
"#;
    assert_matches_expected("direct_call_rest_parameters", source, "248400|-1|1|103|415");
}

#[test]
fn hot_mutation_map_prototype_get() {
    let source = r#"
const origGet = Map.prototype.get;
const m = new Map();
m.set(1, 10);
let sum = 0;
for (let i = 0; i < 600; i++) {
  if (i === 300) {
    Map.prototype.get = function(k) { return origGet.call(this, k) + 5; };
  }
  sum += m.get(1);
}
Map.prototype.get = origGet;
sum + "|" + m.get(1);
"#;
    assert_matches_expected("hot_mutation_map_prototype_get", source, "7500|10");
}

#[test]
fn hot_mutation_map_own_get() {
    let source = r#"
const m1 = new Map();
m1.set(1, 10);
const m2 = new Map();
m2.set(1, 20);
function read(m) {
  return m.get(1);
}
let s1 = 0;
let s2 = 0;
for (let i = 0; i < 600; i++) {
  if (i === 300) {
    m2.get = function(k) { return 99 + k; };
  }
  s1 += read(m1);
  s2 += read(m2);
}
s1 + "|" + s2;
"#;
    assert_matches_expected("hot_mutation_map_own_get", source, "6000|36000");
}

#[test]
fn hot_mutation_static_method_replace() {
    let source = r#"
class A {
  static m(x) { return x + 1; }
}
function callM(x) {
  return A.m(x);
}
let sum = 0;
for (let i = 0; i < 600; i++) {
  if (i === 300) {
    A.m = function(x) { return x + 10; };
  }
  sum += callM(2);
}
String(sum);
"#;
    assert_matches_expected("hot_mutation_static_method_replace", source, "4500");
}

#[test]
fn hot_mutation_static_method_delete() {
    let source = r#"
class Base {
  static m() { return 7; }
}
class Sub extends Base {
  static m() { return 3; }
}
class Solo {
  static m() { return 5; }
}
function readSub() {
  return Sub.m();
}
function readSolo() {
  return Solo.m;
}
let sSub = 0;
let sSolo = 0;
for (let i = 0; i < 600; i++) {
  if (i === 300) {
    delete Sub.m;
    delete Solo.m;
  }
  sSub += readSub();
  const fn = readSolo();
  sSolo += fn === undefined ? 1 : fn();
}
sSub + "|" + sSolo;
"#;
    assert_matches_expected("hot_mutation_static_method_delete", source, "3000|1800");
}

#[test]
fn hot_mutation_static_getter() {
    let source = r#"
class G {
  static m() { return 4; }
}
function callG() {
  return G.m();
}
let gets = 0;
let sum = 0;
for (let i = 0; i < 600; i++) {
  if (i === 300) {
    Object.defineProperty(G, "m", {
      configurable: true,
      get() { gets++; return () => 9; }
    });
  }
  sum += callG();
}
sum + "|" + gets;
"#;
    assert_matches_expected("hot_mutation_static_getter", source, "3900|300");
}

#[test]
fn hot_mutation_class_set_prototype_of() {
    let source = r#"
class BaseA {
  static m() { return 2; }
}
class BaseB {
  static m() { return 8; }
}
class Sub extends BaseA {}
function callSub() {
  return Sub.m();
}
let sum = 0;
for (let i = 0; i < 600; i++) {
  if (i === 300) {
    Object.setPrototypeOf(Sub, BaseB);
  }
  sum += callSub();
}
String(sum);
"#;
    assert_matches_expected("hot_mutation_class_set_prototype_of", source, "3000");
}

#[test]
fn hot_mutation_super_method_replace() {
    let source = r#"
class Base {
  m(x) { return x + 1; }
}
class Sub extends Base {
  m(x) { return super.m(x) + 2; }
}
const s = new Sub();
let sum = 0;
for (let i = 0; i < 600; i++) {
  if (i === 300) {
    Base.prototype.m = function(x) { return x + 20; };
  }
  sum += s.m(1);
}
String(sum);
"#;
    assert_matches_expected("hot_mutation_super_method_replace", source, "8100");
}

#[test]
fn strings_index_ascii_non_ascii_surrogates_and_equality() {
    let source = r#"
const ascii = "hello_world_abcdefghijklmnopqrstuvwxyz_0123456789_ABCDEFGHIJKLMNO";
const inline = "hello";
const nonAscii = "héllo 🌍";
const smile = "😀";
const rope = ("left_part_" + "0123456789_abcdef_") + ("right_part_" + "0123456789_abcdef");
const sliced = ascii.slice(0, 5);
const slicedChar = ascii.slice(4, 5);
const ropeEq = "left_part_0123456789_abcdef_right_part_0123456789_abcdef";
const emptyA = "";
const emptyB = inline.slice(2, 2);

function run() {
  let hits = 0;
  let oob = 0;
  let nonAsciiHits = 0;
  let surrOk = 0;
  let eqOk = 0;
  for (let i = 0; i < 600; i++) {
    const ch = ascii[i & 63];
    if (ch === "o") hits++;
    if (ascii[-1] === undefined && ascii[ascii.length] === undefined && ascii[ascii.length + 5] === undefined) oob++;
    if (inline[4] === "o" && inline[4] === ch || inline[4] === slicedChar) {
      if (nonAscii[1] === "é" && nonAscii.length === 8) nonAsciiHits++;
    }
    if (smile.length === 2 && smile.charCodeAt(0) === 0xD83D && smile.charCodeAt(1) === 0xDE00 && smile[0].charCodeAt(0) === 0xD83D) surrOk++;
    if (
      inline === sliced &&
      inline !== rope &&
      rope === ropeEq &&
      !(rope !== ropeEq) &&
      ascii[4] === slicedChar &&
      emptyA === emptyB &&
      inline.slice(4, 5) === "o" &&
      inline.slice(0, 4) !== inline
    ) {
      eqOk++;
    }
  }
  return [hits, oob, nonAsciiHits, surrOk, eqOk].join("|");
}
run();
"#;
    assert_matches_expected(
        "strings_index_ascii_non_ascii_surrogates_and_equality",
        source,
        "29|600|600|600|600",
    );
}

#[test]
fn typeof_literal_comparisons_all_types() {
    let source = r#"
const sym = Symbol("s");
const fnProxy = new Proxy(() => 1, {});
const objProxy = new Proxy({}, {});
const vals = [
  undefined,
  null,
  true,
  42,
  3.14,
  "hi",
  sym,
  10n,
  () => {},
  {},
  [],
  fnProxy,
  objProxy,
];

function checkAll() {
  let counts = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let i = 0; i < 600; i++) {
    const v = vals[i % vals.length];
    if (typeof v === "undefined") counts[0]++;
    if (typeof v === "boolean") counts[1]++;
    if (typeof v === "number") counts[2]++;
    if (typeof v === "string") counts[3]++;
    if (typeof v === "symbol") counts[4]++;
    if (typeof v === "bigint") counts[5]++;
    if (typeof v === "function") counts[6]++;
    if (typeof v === "object") counts[7]++;
    if (typeof v === "bogus") counts[8]++;
    if (typeof v !== "bogus" && typeof v == "number" && !(typeof v != "number")) counts[9]++;
  }
  return counts.join(",");
}
checkAll();
"#;
    assert_matches_expected(
        "typeof_literal_comparisons_all_types",
        source,
        "47,46,92,46,46,46,92,185,0,92",
    );
}

#[test]
fn plan04_sem_symbols_and_weak_collections() {
    let source = r#"
const out = [];
const T = (n, f) => {
  let r;
  try {
    r = f();
    r = typeof r === "bigint" ? r + "n" : typeof r === "symbol" ? r.toString() : JSON.stringify(r) ?? "undefined";
  } catch (e) {
    r = "throw " + (e && e.name);
  }
  out.push(n + ": " + r);
};
const churn = () => {
  let k = 0;
  for (let i = 0; i < 20000; i++) {
    k += [i, { i }].length;
  }
  return k;
};
T("weakmap symbol key only on object", () => {
  const o = {}, w = new WeakMap();
  (() => { const s = Symbol("q"); o[s] = 1; w.set(s, 42); })();
  churn();
  churn();
  return w.get(Object.getOwnPropertySymbols(o)[0]);
});
T("weakset symbol", () => {
  const o = {}, w = new WeakSet();
  (() => { const s = Symbol("q"); o[s] = 1; w.add(s); })();
  churn();
  churn();
  return w.has(Object.getOwnPropertySymbols(o)[0]);
});
T("symbol desc after gc", () => {
  const o = {};
  (() => { o[Symbol("desc")] = 1; })();
  churn();
  churn();
  return Object.getOwnPropertySymbols(o)[0].description;
});
T("Symbol.for weak", () => {
  try { new WeakMap().set(Symbol.for("a"), 1); return "ok"; } catch (e) { return e.name; }
});
out.join("\n");
"#;
    assert_matches_expected(
        "plan04_sem_symbols_and_weak_collections",
        source,
        "weakmap symbol key only on object: 42\n\
weakset symbol: true\n\
symbol desc after gc: \"desc\"\n\
Symbol.for weak: \"TypeError\"",
    );
}

#[test]
fn plan04_sem_global_accessors_and_mutations() {
    let source = r#"
const out = [];
const T = (n, f) => {
  let r;
  try {
    r = f();
    r = typeof r === "bigint" ? r + "n" : typeof r === "symbol" ? r.toString() : JSON.stringify(r) ?? "undefined";
  } catch (e) {
    r = "throw " + (e && e.name);
  }
  out.push(n + ": " + r);
};
const G = globalThis;
T("reflect setter", () => {
  let s = 0;
  Reflect.defineProperty(G, "g1", { configurable: true, get() { return 7; }, set(v) { s += v; } });
  for (let i = 0; i < 3000; i++) g1 = 1;
  return [s, g1];
});
T("defineProperties setter", () => {
  let s = 0;
  Object.defineProperties(G, { g2: { configurable: true, get() { return 7; }, set(v) { s += v; } } });
  for (let i = 0; i < 3000; i++) g2 = 1;
  return [s, g2];
});
T("__defineSetter__", () => {
  let s = 0;
  G.__defineSetter__("g3", v => { s += v; });
  for (let i = 0; i < 3000; i++) g3 = 1;
  return [s, g3];
});
T("plain to setter while hot", () => {
  let s = 0;
  G.g4 = 0;
  for (let i = 0; i < 6000; i++) {
    g4 = 1;
    if (i === 3000) Object.defineProperty(G, "g4", { configurable: true, get() { return 9; }, set(v) { s += v; } });
  }
  return [s, g4];
});
T("setter to plain while hot", () => {
  let s = 0;
  Object.defineProperty(G, "g5", { configurable: true, get() { return 9; }, set(v) { s += v; } });
  for (let i = 0; i < 6000; i++) {
    g5 = i;
    if (i === 3000) Object.defineProperty(G, "g5", { value: 1, writable: true, configurable: true });
  }
  return [s, g5, G.g5];
});
T("delete while hot", () => {
  G.g6 = 1;
  let n = 0;
  for (let i = 0; i < 6000; i++) {
    try { n += g6; } catch (e) { n += 1000; }
    if (i === 5990) delete G.g6;
  }
  return n;
});
T("writable off while hot", () => {
  G.g7 = 1;
  for (let i = 0; i < 6000; i++) {
    g7 = i;
    if (i === 3000) Object.defineProperty(G, "g7", { writable: false });
  }
  return [g7, G.g7];
});
T("writable strict", () => {
  "use strict";
  G.g8 = 1;
  let e = 0;
  for (let i = 0; i < 6000; i++) {
    try { g8 = i; } catch (x) { e++; }
    if (i === 3000) Object.defineProperty(G, "g8", { writable: false });
  }
  return [g8, e];
});
T("alias write", () => {
  G.g9 = 1;
  let s = 0;
  for (let i = 0; i < 6000; i++) { G.g9 = i; s += g9; }
  return s;
});
T("alias read", () => {
  G.g10 = 1;
  let s = 0;
  for (let i = 0; i < 6000; i++) { g10 = i; s += G.g10; }
  return s;
});
T("proto global", () => {
  Object.prototype.gp = 5;
  let s = 0;
  for (let i = 0; i < 5000; i++) s += gp;
  delete Object.prototype.gp;
  return s;
});
out.join("\n");
"#;
    assert_matches_expected(
        "plan04_sem_global_accessors_and_mutations",
        source,
        "reflect setter: [3000,7]\n\
defineProperties setter: [3000,7]\n\
__defineSetter__: [3000,null]\n\
plain to setter while hot: [2999,9]\n\
setter to plain while hot: [4501500,5999,5999]\n\
delete while hot: 14991\n\
writable off while hot: [3000,3000]\n\
writable strict: [3000,2999]\n\
alias write: 17997000\n\
alias read: 17997000\n\
proto global: 25000",
    );
}

#[test]
fn plan04_sem_for_in_semantics() {
    let source = r#"
const out = [];
const T = (n, f) => {
  let r;
  try {
    r = f();
    r = typeof r === "bigint" ? r + "n" : typeof r === "symbol" ? r.toString() : JSON.stringify(r) ?? "undefined";
  } catch (e) {
    r = "throw " + (e && e.name);
  }
  out.push(n + ": " + r);
};
T("forin delete", () => {
  const r = [];
  for (let j = 0; j < 50; j++) {
    const o = { a: 1, b: 2, c: 3 };
    for (const k in o) { delete o.b; if (j === 49) r.push(k); }
  }
  return r;
});
T("forin add", () => {
  const o = { a: 1 };
  const r = [];
  for (const k in o) { o.z = 1; r.push(k); }
  return r;
});
T("forin array shrink", () => {
  const a = [1, 2, 3, 4];
  const r = [];
  for (const k in a) { a.length = 2; r.push(k); }
  return r;
});
T("forin nested same", () => {
  const o = { a: 1, b: 2, c: 3 };
  const r = [];
  for (const k in o) for (const j in o) { if (k === "a" && j === "a") delete o.c; r.push(k + j); }
  return r;
});
T("forin shadow nonenum", () => {
  const p = { x: 1, y: 2 };
  const o = Object.create(p);
  Object.defineProperty(o, "x", { value: 1, enumerable: false });
  const r = [];
  for (const k in o) r.push(k);
  return r;
});
T("forin becomes nonenum", () => {
  const o = { a: 1, b: 2 };
  const r = [];
  for (const k in o) { Object.defineProperty(o, "b", { enumerable: false }); r.push(k); }
  return r;
});
T("forin proto delete", () => {
  const p = { x: 1, y: 2 };
  const o = Object.create(p);
  o.a = 1;
  const r = [];
  for (const k in o) { delete p.y; r.push(k); }
  return r;
});
T("forin closure let", () => {
  const f = [];
  for (let k in { a: 1, b: 2 }) f.push(() => k);
  return f.map(g => g());
});
T("forin generator", () => {
  function* g(o) { for (const k in o) yield k; }
  const o = { a: 1, b: 2, c: 3 };
  const r = [];
  for (const k of g(o)) { r.push(k); if (k === "a") delete o.b; }
  return r;
});
T("forin var continue", () => {
  const r = [];
  l: for (var k in { a: 1, b: 2, c: 3 }) { for (;;) { r.push(k); continue l; } }
  return [r, k];
});
out.join("\n");
"#;
    assert_matches_expected(
        "plan04_sem_for_in_semantics",
        source,
        "forin delete: [\"a\",\"c\"]\n\
forin add: [\"a\"]\n\
forin array shrink: [\"0\",\"1\"]\n\
forin nested same: [\"aa\",\"ab\",\"ba\",\"bb\"]\n\
forin shadow nonenum: [\"y\"]\n\
forin becomes nonenum: [\"a\",\"b\"]\n\
forin proto delete: [\"a\",\"x\"]\n\
forin closure let: [\"a\",\"b\"]\n\
forin generator: [\"a\",\"c\"]\n\
forin var continue: [[\"a\",\"b\",\"c\"],\"c\"]",
    );
}

#[test]
fn plan04_sem_spread_mod_dec_update() {
    let source = r#"
const out = [];
const T = (n, f) => {
  let r;
  try {
    r = f();
    r = typeof r === "bigint" ? r + "n" : typeof r === "symbol" ? r.toString() : JSON.stringify(r) ?? "undefined";
  } catch (e) {
    r = "throw " + (e && e.name);
  }
  out.push(n + ": " + r);
};
T("spread iter next replaced", () => {
  const P = Object.getPrototypeOf([][Symbol.iterator]());
  const n = P.next;
  let r;
  P.next = function() { const x = n.call(this); if (!x.done) x.value *= 2; return x; };
  try { r = [[...[1, 2, 3]], Math.max(...[1, 2, 3])]; } finally { P.next = n; }
  return r;
});
T("mod", () => {
  const r = [];
  const v = [-2147483648, -5, -1, 0, 1, 5, 2147483647, 2.5, NaN, -0];
  const m = (a, b) => a % b;
  for (let i = 0; i < 3000; i++) m(i, 7);
  for (const a of v) for (const b of v) { const x = m(a, b); r.push(Object.is(x, -0) ? "-0" : String(x)); }
  return r.join();
});
T("dec chain", () => {
  const r = [];
  for (const s of [-2147483648, 0, -0, 1.5, "5", null, undefined, true, 2n, NaN, { valueOf() { return 3; } }]) {
    let a = s, b = s, q = s;
    const f = x => x--;
    for (let i = 0; i < 2000; i++) f(i);
    const u = a--;
    --b;
    const w = q++;
    r.push([a, b, q, u, w, f(s)].map(x => typeof x + (Object.is(x, -0) ? "-0" : String(x))).join());
  }
  return r;
});
T("dec symbol", () => { let s = Symbol(); s--; });
T("update order", () => {
  const l = [];
  const o = { get a() { l.push("get"); return { valueOf() { l.push("vo"); return 1; } }; }, set a(v) { l.push("set" + v); } };
  const r = o.a--;
  return [r, l];
});
out.join("\n");
"#;
    assert_matches_expected(
        "plan04_sem_spread_mod_dec_update",
        source,
        "spread iter next replaced: [[2,4,6],6]\n\
mod: \"-0,-3,-0,NaN,-0,-3,-1,-0.5,NaN,NaN,-5,-0,-0,NaN,-0,-0,-5,-0,NaN,NaN,-1,-1,-0,NaN,-0,-1,-1,-1,NaN,NaN,0,0,0,NaN,0,0,0,0,NaN,NaN,1,1,0,NaN,0,1,1,1,NaN,NaN,5,0,0,NaN,0,0,5,0,NaN,NaN,2147483647,2,0,NaN,0,2,0,2,NaN,NaN,2.5,2.5,0.5,NaN,0.5,2.5,2.5,0,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,-0,-0,-0,NaN,-0,-0,-0,-0,NaN,NaN\"\n\
dec chain: [\"number-2147483649,number-2147483649,number-2147483647,number-2147483648,number-2147483648,number-2147483648\",\"number-1,number-1,number1,number0,number0,number0\",\"number-1,number-1,number1,number-0,number-0,number-0\",\"number0.5,number0.5,number2.5,number1.5,number1.5,number1.5\",\"number4,number4,number6,number5,number5,number5\",\"number-1,number-1,number1,number0,number0,number0\",\"numberNaN,numberNaN,numberNaN,numberNaN,numberNaN,numberNaN\",\"number0,number0,number2,number1,number1,number1\",\"bigint1,bigint1,bigint3,bigint2,bigint2,bigint2\",\"numberNaN,numberNaN,numberNaN,numberNaN,numberNaN,numberNaN\",\"number2,number2,number4,number3,number3,number3\"]\n\
dec symbol: throw TypeError\n\
update order: [1,[\"get\",\"vo\",\"set0\"]]",
    );
}

#[test]
fn plan04_sem_typed_arrays() {
    let source = r#"
const out = [];
const T = (n, f) => {
  let r;
  try {
    r = f();
    r = typeof r === "bigint" ? r + "n" : typeof r === "symbol" ? r.toString() : JSON.stringify(r) ?? "undefined";
  } catch (e) {
    r = "throw " + (e && e.name);
  }
  out.push(n + ": " + r);
};
for (const K of [Int8Array, Uint8Array, Uint8ClampedArray, Int16Array, Uint16Array, Int32Array, Uint32Array, Float32Array, Float64Array]) {
  T("ta " + K.name, () => {
    const vs = [0, 1, -1, 127, 128, 255, 256, -128, -129, 32767, 32768, 65535, 65536, -32769, 2147483647, -2147483648, 4294967295, 4294967296, -4294967297, 0.5, 1.5, 2.5, 254.5, 255.5, -0.5, -0, NaN, Infinity, -Infinity, 1e20, "7", null, undefined, true, { valueOf() { return 300; } }];
    const t = new K(4);
    const w = (a, i, v) => { a[i] = v; };
    const g = (a, i) => a[i];
    for (let i = 0; i < 4000; i++) { w(t, i & 3, i); g(t, i & 3); }
    const res = [];
    for (const v of vs) { w(t, 1, v); const x = g(t, 1); res.push(Object.is(x, -0) ? "-0" : String(x)); }
    w(t, 1.5, 9); w(t, -1, 9); w(t, 4, 9); w(t, -0, 3);
    res.push(String(g(t, 1.5)), String(g(t, -1)), String(g(t, 4)), String(g(t, -0)), String(g(t, "1")));
    return res.join();
  });
}
out.join("\n");
"#;
    assert_matches_expected(
        "plan04_sem_typed_arrays",
        source,
        "ta Int8Array: \"0,1,-1,127,-128,-1,0,-128,127,-1,0,-1,0,-1,-1,0,-1,0,-1,0,1,2,-2,-1,0,0,0,0,0,0,7,0,0,1,44,undefined,undefined,undefined,3,44\"\n\
ta Uint8Array: \"0,1,255,127,128,255,0,128,127,255,0,255,0,255,255,0,255,0,255,0,1,2,254,255,0,0,0,0,0,0,7,0,0,1,44,undefined,undefined,undefined,3,44\"\n\
ta Uint8ClampedArray: \"0,1,0,127,128,255,255,0,0,255,255,255,255,0,255,0,255,255,0,0,2,2,254,255,0,0,0,255,0,255,7,0,0,1,255,undefined,undefined,undefined,3,255\"\n\
ta Int16Array: \"0,1,-1,127,128,255,256,-128,-129,32767,-32768,-1,0,32767,-1,0,-1,0,-1,0,1,2,254,255,0,0,0,0,0,0,7,0,0,1,300,undefined,undefined,undefined,3,300\"\n\
ta Uint16Array: \"0,1,65535,127,128,255,256,65408,65407,32767,32768,65535,0,32767,65535,0,65535,0,65535,0,1,2,254,255,0,0,0,0,0,0,7,0,0,1,300,undefined,undefined,undefined,3,300\"\n\
ta Int32Array: \"0,1,-1,127,128,255,256,-128,-129,32767,32768,65535,65536,-32769,2147483647,-2147483648,-1,0,-1,0,1,2,254,255,0,0,0,0,0,1661992960,7,0,0,1,300,undefined,undefined,undefined,3,300\"\n\
ta Uint32Array: \"0,1,4294967295,127,128,255,256,4294967168,4294967167,32767,32768,65535,65536,4294934527,2147483647,2147483648,4294967295,0,4294967295,0,1,2,254,255,0,0,0,0,0,1661992960,7,0,0,1,300,undefined,undefined,undefined,3,300\"\n\
ta Float32Array: \"0,1,-1,127,128,255,256,-128,-129,32767,32768,65535,65536,-32769,2147483648,-2147483648,4294967296,4294967296,-4294967296,0.5,1.5,2.5,254.5,255.5,-0.5,-0,NaN,Infinity,-Infinity,100000002004087730000,7,0,NaN,1,300,undefined,undefined,undefined,3,300\"\n\
ta Float64Array: \"0,1,-1,127,128,255,256,-128,-129,32767,32768,65535,65536,-32769,2147483647,-2147483648,4294967295,4294967296,-4294967297,0.5,1.5,2.5,254.5,255.5,-0.5,-0,NaN,Infinity,-Infinity,100000000000000000000,7,0,NaN,1,300,undefined,undefined,undefined,3,300\"",
    );
}

#[test]
fn plan04_sem_keys_arrows_undeclared_tdz() {
    let source = r#"
const out = [];
const T = (n, f) => {
  let r;
  try {
    r = f();
    r = typeof r === "bigint" ? r + "n" : typeof r === "symbol" ? r.toString() : JSON.stringify(r) ?? "undefined";
  } catch (e) {
    r = "throw " + (e && e.name);
  }
  out.push(n + ": " + r);
};
T("float key array", () => {
  const a = [1, 2, 3];
  const g = (o, k) => o[k];
  for (let i = 0; i < 4000; i++) g(a, (i % 3) * 1.0);
  let k = 0.5;
  return [g(a, k + 0.5), g(a, -0), g(a, 1.5) ?? null, g(a, NaN) ?? null, g(a, 4294967296) ?? null, g("abc", k * 2)];
});
T("float key store", () => {
  const a = [1, 2, 3];
  const s = (o, k, v) => { o[k] = v; };
  for (let i = 0; i < 4000; i++) s(a, i % 3, i);
  let k = 0.5;
  s(a, k + 0.5, "x");
  s(a, k, "y");
  s(a, k * 6, "z");
  return [a.length, a, a[0.5]];
});
T("arrow this callbacks", () => {
  class C {
    constructor() { this.m = 3; this.n = 0; }
    run(a) { return a.filter(x => x > this.m).map(x => x * this.m).reduce((s, x) => s + x + this.m, 0); }
    bump(a) { a.forEach(x => { this.n += x; if (this.n > 50) this.m = 0; }); return [this.n, this.m]; }
  }
  const c = new C();
  let r;
  for (let i = 0; i < 500; i++) r = c.run([1, 2, 3, 4, 5, 6]);
  return [r, c.bump([10, 20, 30])];
});
T("arrow new.target", () => {
  function F() { this.r = [1, 2].map(() => new.target === F); }
  let r;
  for (let i = 0; i < 500; i++) r = new F().r;
  return r;
});
T("undeclared hot", () => {
  let n = 0;
  const f = i => { if (i < 4990) return 1; return nope; };
  for (let i = 0; i < 5000; i++) try { n += f(i); } catch (e) { n += 100; }
  return n;
});
T("typeof undeclared inline", () => {
  let n = 0;
  const f = () => typeof nope2;
  for (let i = 0; i < 5000; i++) if (f() === "undefined") n++;
  return n;
});
T("let tdz hot", () => {
  let n = 0;
  for (let i = 0; i < 4000; i++) { try { (() => { q; let q = 1; })(); } catch (e) { n++; } }
  return n;
});
out.join("\n");
"#;
    assert_matches_expected(
        "plan04_sem_keys_arrows_undeclared_tdz",
        source,
        "float key array: [2,1,null,null,null,\"b\"]\n\
float key store: [4,[3999,\"x\",3998,\"z\"],\"y\"]\n\
arrow this callbacks: [54,[60,0]]\n\
arrow new.target: [true,true]\n\
undeclared hot: 5990\n\
typeof undeclared inline: 5000\n\
let tdz hot: 4000",
    );
}

#[test]
fn plan04_forin_semantics() {
    let source = r#"
function inner(o) { let c = 0; for (const k in o) c += k.length; return c; }
function many(o, n) { let c = 0; for (let i = 0; i < n; i++) { for (const k in o) c += k.length; } return c; }
const o = { a: 1, bb: 2, ccc: 3, dddd: 4 };
const a = many(o, 200);
let b = 0;
for (let i = 0; i < 200; i++) b += inner(o);
const big = {};
for (let i = 0; i < 200; i++) big["key" + i] = i;
let c = 0;
for (let i = 0; i < 20; i++) c += inner(big);
let d = 0;
for (let i = 0; i < 500; i++) d += Object.keys(o).length;
[a, b, c, d].join(",");
"#;
    assert_matches_expected("plan04_forin_semantics", source, "2000,2000,21800,2000");
}
