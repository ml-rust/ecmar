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
var h=0,log=[];for(var i=0;i<300;i++){{var r;try{{r=String(t(o,i))}}catch(e){{r='!'+e.name}}for(var c=0;c<r.length;c++)h=(h*31+r.charCodeAt(c))|0;if(i<3||i===20||i===149||i===151||i===299)log.push(r)}}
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
          r = Object.is(v, -0) ? "-0" : (typeof v + ":" + String(v));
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

    let want = outcome(source, interpreter());
    assert!(
        want.starts_with("true|") && want.ends_with('|'),
        "operator matrix interpreter self-check failed: {want}"
    );
    for (name, config) in jit_configs() {
        let got = outcome(source, config);
        assert_eq!(got, want, "operator matrix [{name}]");
    }
}
