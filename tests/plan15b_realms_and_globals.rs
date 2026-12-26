//! Plan 15b regression tests for multi-realm isolation, built-in result
//! prototypes, thrown-error realms, sloppy `this` realms, and lazy globals.

use ecmar::{EcmaResult, JsValue, PropertyAttributes, Realm, VmConfig};

#[derive(Clone, Copy, Debug)]
enum Mode {
    Interp,
    #[cfg(feature = "jit")]
    Baseline,
    #[cfg(feature = "jit")]
    CraneliftSync,
    #[cfg(feature = "jit")]
    DefaultJit,
}

const MODES: &[Mode] = &[
    Mode::Interp,
    #[cfg(feature = "jit")]
    Mode::Baseline,
    #[cfg(feature = "jit")]
    Mode::CraneliftSync,
    #[cfg(feature = "jit")]
    Mode::DefaultJit,
];

fn run_script(source: &str, mode: Mode) -> EcmaResult<Vec<String>> {
    #[cfg_attr(not(feature = "jit"), allow(unused_mut))]
    let mut cfg = VmConfig::default();
    match mode {
        Mode::Interp => {}
        #[cfg(feature = "jit")]
        Mode::Baseline => {
            cfg.baseline_threshold = 1;
            cfg.hot_threshold = u32::MAX;
        }
        #[cfg(feature = "jit")]
        Mode::CraneliftSync => {
            cfg.baseline_threshold = u32::MAX;
            cfg.sync_jit = true;
            cfg.hot_threshold = 50;
        }
        #[cfg(feature = "jit")]
        Mode::DefaultJit => {}
    }

    let mut realm = Realm::with_config(cfg)?;
    if matches!(mode, Mode::Interp) {
        realm.set_jit_enabled(false);
    }

    realm.register_host_fn(
        "__createRealm",
        Box::new(|vm, _args| {
            let id = vm.create_realm()?;
            let g = vm.realm_global(id).unwrap_or_else(JsValue::undefined);
            let obj = vm.heap.alloc_object(vm.object_proto())?;
            vm.define_property(obj, "global", g, PropertyAttributes::DATA_DEFAULT)?;
            let eval_fn = vm.alloc_host_fn(Box::new(move |vm, args| {
                let src = args
                    .first()
                    .copied()
                    .map(|v| vm.format_value(v))
                    .unwrap_or_default();
                vm.eval_in_realm(id, &src)
            }))?;
            vm.define_property(obj, "eval", eval_fn, PropertyAttributes::DATA_DEFAULT)?;
            Ok(JsValue::from_handle(obj))
        }),
    )?;

    let _ = realm.eval(source)?;
    realm.drain_microtasks()?;

    Ok(realm
        .console_output()
        .iter()
        .flat_map(|entry| entry.message.lines().map(String::from))
        .collect())
}

fn assert_matches_expected(
    name: &str,
    source: &str,
    expected: &str,
    ignore_prefixes: &[&str],
) -> EcmaResult<()> {
    let expected_lines: Vec<&str> = expected
        .lines()
        .filter(|line| !ignore_prefixes.iter().any(|p| line.starts_with(p)))
        .collect();

    for &mode in MODES {
        let actual = run_script(source, mode)?;
        let actual_lines: Vec<&str> = actual
            .iter()
            .map(String::as_str)
            .filter(|line| !ignore_prefixes.iter().any(|p| line.starts_with(p)))
            .collect();
        assert_eq!(
            actual_lines, expected_lines,
            "{name} mismatch in mode {mode:?}"
        );
    }
    Ok(())
}

#[test]
fn plan15b_realms() -> EcmaResult<()> {
    const SRC: &str = r#"var N = 5, R = [], out = [];
for (var i = 0; i < N; i++) R.push(__createRealm());
var SRC = `(function(){
 var tag = globalThis.tag, count = 0, total = 0;
 class P { #v; static made = 0; constructor(v){ this.#v = v; P.made++; count++; } get v(){ return this.#v; } set v(x){ this.#v = x; count++; } add(o){ return new P(this.#v + o.v); } #h(){ return tag; } h(){ return this.#h(); } }
 class Q extends P { constructor(v){ super(v); this.w = [v, tag]; } add(o){ return super.add(o).v + tag; } }
 function lit(i){ return {a:i, b:[i,i+1], r:/x(\\d)/, f:()=>i+tag}; }
 function hot(i){ var p = new P(i), q = new Q(i); p.v = p.v + 1; total += tag; var o = lit(i); return (p.add(q).v + q.add(p) + o.f() + o.b.length + tag + globalThis.tag) | 0; }
 function thrower(i){ if (i % 7 === 3) null.x; if (i % 7 === 5) throw new RangeError("r"+tag); return i; }
 function* gen(n){ for (var i=0;i<n;i++) { try { yield [i, tag]; } finally { total++; } } }
 async function as(x){ var y = await x; await null; return [y, tag, [] instanceof Array]; }
 function tpl(s){ return s; } function getT(){ return tpl\`a\${1}b\`; }
 function protos(){ var o = lit(1); return [Object.getPrototypeOf(o)===Object.prototype, o.b instanceof Array, o.r instanceof RegExp, o.f instanceof Function, Object.getPrototypeOf(gen(1).next())===Object.prototype, "x1".match(o.r) instanceof Array, "a,b".split(",") instanceof Array, JSON.parse("[1]") instanceof Array, (function(){return arguments})(1) instanceof Object, [1].map(x=>x) instanceof Array, [...gen(1)][0] instanceof Array, Object.keys({a:1}) instanceof Array, as(1) instanceof Promise].map(Number).join(""); }
 function sloppy(){ return this.tag; }
 function cb(a){ return [3,1,2].map(a); }
 return {hot, thrower, gen, as, getT, protos, sloppy, cb, P, Q, st: ()=>[count,total,P.made].join("/"), G: globalThis, apply: (f,...a)=>f(...a), TE: TypeError, RE: RangeError, A: Array};
})()`;
var M = R.map((r, i) => { r.eval("var tag = " + (i + 1) * 100); return r.eval(SRC); });
var tag = 7;
var s = 0;
for (var k = 0; k < 6000; k++) { var m = M[k % N]; s = (s * 3 + m.hot(k & 255)) | 0; if (k % 5 === 0) s = (s + M[(k * 7 + 1) % N].apply(M[(k * 3) % N].hot, k & 63)) | 0; }
out.push("hot " + s + " " + M.map(m => m.st()).join(" "));
out.push("protos " + M.map(m => m.protos()).join(" "));
var e = [];
for (var k = 0; k < 4000; k++) { var a = M[k % N], b = M[(k * 3 + 1) % N]; try { a.apply(b.thrower, k); } catch (x) { var q = (x instanceof b.TE ? 1 : x instanceof b.RE ? 2 : x instanceof TypeError ? 8 : 9); e[q] = (e[q] | 0) + 1; } if (tag !== 7 || [] .constructor !== Array) { out.push("LOST REALM " + k); break; } }
out.push("throw " + JSON.stringify(e));
out.push("sloppy " + M.map(m => m.sloppy.call(undefined) + "," + (0, m.sloppy)()).join(" ") + " " + (function () { return this.tag; })());
out.push("tpl " + M.map((m, i) => (m.getT() === m.getT()) + "" + (m.getT() === M[(i + 1) % N].getT()) + (m.getT() instanceof m.A)).join(" "));
var gs = M.map(m => m.gen(400)), gsum = 0;
for (var k = 0; k < 1500; k++) { var g = gs[k % N].next(); if (!g.done) gsum = (gsum + g.value[0] * g.value[1]) | 0; if (k === 1200) for (var g2 of gs) try { g2.throw(new Error("x")); } catch (x) { } }
out.push("gen " + gsum + " " + M.map(m => m.st()).join(" "));
out.push("cb " + M.map((m, i) => { var r; try { r = m.cb(M[(i + 1) % N].thrower); } catch (x) { r = x.message.length > 0; } return r + "" + (r instanceof m.A); }).join(" "));
class X extends M[0].P { constructor(v) { super(v); } zz() { return this.h() + tag; } }
var xs = 0; for (var k = 0; k < 3000; k++) { var x = new X(k); x.v = x.v + 1; xs += x.v + x.zz(); } out.push("sub " + xs + (x instanceof M[0].P) + (x instanceof M[1].P));
out.push("brand " + [0, 1].map(i => { try { return Object.getOwnPropertyDescriptor(M[0].P.prototype, "v").get.call(new M[i].P(4)); } catch (x) { return (x instanceof M[0].TE) + x.name; } }));
out.push("newt " + M.map((m, i) => Object.getPrototypeOf(Reflect.construct(Array, [], M[(i + 1) % N].P)) === M[(i + 1) % N].P.prototype).join());
Object.getPrototypeOf(M[2].G.Array.prototype); M[2].G.eval("Array.prototype.map=function(){return 'patched'}; Object.prototype.leak=1");
out.push("patch " + M.map(m => String(m.cb(x => x))).join() + " " + M.map(m => ({}).leak + "" + m.G.eval("({}).leak")).join());
s = 0; for (var k = 0; k < 6000; k++) { M[k % N].G.tag = k % 11; s = (s * 3 + M[(k * 3) % N].hot(k & 127)) | 0; } out.push("glob " + s + " " + tag);
Promise.all(M.map((m, i) => M[(i + 2) % N].apply(m.as, Promise.resolve(i)))).then(v => { out.push("async " + JSON.stringify(v) + tag); console.log(out.join("\n")); });"#;

    const EXPECTED: &str = "\
hot -673486160 12000/240000/9600 6000/240000/4800 6000/360000/4800 6000/480000/4800 6000/600000/4800
protos 1111111111111 1111111111111 1111111111111 1111111111111 1111111111111
throw [null,571,571]
sloppy 100,100 200,200 300,300 400,400 500,500 7
tpl truefalsetrue truefalsetrue truefalsetrue truefalsetrue truefalsetrue
gen 43044000 12000/240242/9600 6000/240241/4800 6000/360241/4800 6000/480241/4800 6000/600241/4800
cb truefalse truefalse truefalse truefalse truefalse
sub 4822500truefalse
brand 4,trueTypeError
newt true,true,true,true,true
patch 3,1,2,3,1,2,patched,3,1,2,3,1,2 undefinedundefined,undefinedundefined,undefined1,undefinedundefined,undefinedundefined
glob -704906202 7
async [[0,100,true],[1,200,true],[2,300,true],[3,400,true],[4,500,true]]7";

    assert_matches_expected("realms.js", SRC, EXPECTED, &[])
}

#[test]
fn plan15b_builtin_realm() -> EcmaResult<()> {
    const SRC: &str = r#"var r=__createRealm(), o=[];
o.push(r.eval("'a,b'.split(',') instanceof Array"), r.eval("JSON.parse('[1]') instanceof Array"), r.eval("Object.keys({a:1}) instanceof Array"), r.eval("(async()=>1)() instanceof Promise"),r.eval("'x1'.match(/x/) instanceof Array"));
var f=r.eval("(function(){return ['a,b'.split(',') instanceof Array,JSON.parse('[1]') instanceof Array,Object.keys({a:1}) instanceof Array,(async()=>1)() instanceof Promise,'x1'.match(/x/) instanceof Array, Object.keys({a:1}) .constructor===Array, Array.from([1]) instanceof Array, new Error('q') instanceof Error, Object.entries({a:1})[0] instanceof Array, Reflect.ownKeys({}) instanceof Array, Array.of(1) instanceof Array,[1].concat([2]) instanceof Array, Object.create({}) instanceof Object, Object.assign({}) instanceof Object, 'a'.matchAll(/a/g) instanceof Object, new Map([[1,2]]).entries().next() instanceof Object,Promise.resolve(1) instanceof Promise, Object.fromEntries([]) instanceof Object, structuredCloneOK()].join();function structuredCloneOK(){return 1}})");
console.log(o.join()); console.log(f());
var host=[].map.call([1],f)[0]; console.log(host);
var g=r.eval("(function(){try{null.x}catch(e){return e instanceof TypeError}})"),h=r.eval("(function(){null.x})"),T=r.eval("TypeError");
var bad=0;for(var i=0;i<3000;i++){try{h()}catch(e){if(!(e instanceof T))bad++}} console.log(g(),"badthrow",bad);
var sl=r.eval("(function(){return this===globalThis})");bad=0;for(var i=0;i<3000;i++)if(!sl())bad++;console.log("sloppybad",bad);
var ap=r.eval("(function(f){return f()})");var mine=function(){return this===globalThis};bad=0;for(var i=0;i<3000;i++)if(!ap(mine))bad++;console.log("sloppybad2",bad);"#;

    const EXPECTED: &str = "\
true,true,true,true,true
true,true,true,true,true,true,true,true,true,true,true,true,true,true,true,true,true,true,1
true,true,true,true,true,true,true,true,true,true,true,true,true,true,true,true,true,true,1
true badthrow 0
sloppybad 0
sloppybad2 0";

    assert_matches_expected("builtin-realm.js", SRC, EXPECTED, &[])
}

#[test]
fn plan15b_result_proto() -> EcmaResult<()> {
    const SRC: &str = r#"var r=__createRealm(); r.eval("Array.prototype.who='child';Promise.prototype.who='child';Object.prototype.w2='child'"); Array.prototype.who='root';Promise.prototype.who='root';Object.prototype.w2='root';
function show(n,s){var v=r.eval(s);console.log(n, r.eval("(function(v){return [v.who,v.w2,Object.getPrototypeOf(v)===Array.prototype,v instanceof Array, v.map&&v.map===Array.prototype.map].join()})")(v),"| from root:",v.who,v.w2,Object.getPrototypeOf(v)===Array.prototype,v instanceof Array)}
show("literal","[1]");show("keys","Object.keys({a:1})");show("split","'a,b'.split(',')");show("json","JSON.parse('[1]')");show("jsonobj","JSON.parse('{}')");show("map","[1].map(x=>x)");show("slice","[1].slice()");show("concat","[1].concat(2)");show("from","Array.from([1])");show("spread","[...'ab']");show("rest","(function(...a){return a})(1)");show("destr","(function(){var [a,...b]=[1,2];return b})()");show("async","(async()=>1)()");show("then","Promise.resolve(1).then()");show("newarr","new Array(3)");show("match","'x'.match(/x/)");show("sort","[2,1].sort()");"#;

    const EXPECTED: &str = "\
literal child,child,true,true,true | from root: child child false false
keys child,child,true,true,true | from root: child child false false
split child,child,true,true,true | from root: child child false false
json child,child,true,true,true | from root: child child false false
jsonobj ,child,false,false, | from root: undefined child false false
map child,child,true,true,true | from root: child child false false
slice child,child,true,true,true | from root: child child false false
concat child,child,true,true,true | from root: child child false false
from child,child,true,true,true | from root: child child false false
spread child,child,true,true,true | from root: child child false false
rest child,child,true,true,true | from root: child child false false
destr child,child,true,true,true | from root: child child false false
async child,child,false,false, | from root: child child false false
then child,child,false,false, | from root: child child false false
newarr child,child,true,true,true | from root: child child false false
match child,child,true,true,true | from root: child child false false
sort child,child,true,true,true | from root: child child false false";

    assert_matches_expected("result-proto.js", SRC, EXPECTED, &[])
}

#[test]
fn plan15b_lazy() -> EcmaResult<()> {
    const SRC: &str = r#"var G = globalThis, out = [];
function t(n, f) { var r; try { r = f(); } catch (e) { r = e.name + ":" + (e.name==="ReferenceError"||e.name==="TypeError"||e.name==="SyntaxError"? "" : e.message); } out.push(n + "=" + String(r)); }
t("bigproto", () => Object.getPrototypeOf(1n) === BigInt.prototype);
t("bigstr", () => (255n).toString(16) + (1n).constructor.name);
t("desc", () => ["Date","Proxy","Reflect","WeakMap","WeakRef","BigInt","Uint8Array","ArrayBuffer","DataView","Atomics","Intl","FinalizationRegistry","SharedArrayBuffer"].map(k => { var d = Object.getOwnPropertyDescriptor(G, k); return k + (d ? typeof d.value + d.writable + d.enumerable + d.configurable : "none"); }).join());
t("names", () => ["Date","Proxy","Reflect","WeakMap","Uint8Array","Intl"].map(k => Object.getOwnPropertyNames(G).includes(k) + "" + (k in G) + G.hasOwnProperty(k)).join());
t("forin", () => { var c = []; for (var k in G) if (/^[A-Z]/.test(k) && k !== "G") c.push(k); return c.join(); });
t("del", () => delete G.WeakRef && typeof WeakRef + ("WeakRef" in G));
t("over", () => { G.Proxy = 5; return Proxy + typeof Reflect; });
t("vardecl", () => (0, eval)("var DataView = DataView; typeof DataView"));
t("fndecl", () => (0, eval)("function WeakSet(){return 7}; WeakSet()"));
t("reinst", () => { new WeakMap(); new Uint8Array(2); return typeof WeakSet + WeakSet() + Proxy; });
t("assignIntl", () => { var n = (1234.5).toLocaleString("en-US"); G.Intl = undefined; return n + typeof Intl + (1234.5).toLocaleString("en-US") + new Date(0).toLocaleDateString("en-US", {timeZone:"UTC"}); });
t("dateproto", () => { Date.prototype.zz = 3; return new Date(0).zz + JSON.stringify({d: new Date(0)}); });
t("ta", () => { var a = new Float64Array([3,1,2]); a.sort(); return a.join() + Object.getPrototypeOf(Uint8Array).name + (Object.getPrototypeOf(Uint8Array) === Object.getPrototypeOf(Int8Array)); });
t("ctor", () => { class D extends Date { x() { return this.getTime(); } } return new D(9).x() + "" + (new D(1) instanceof Date); });
t("tag", () => [new Date(0), new WeakMap, new ArrayBuffer(1), new Uint8Array(1), 1n].map(v => Object.prototype.toString.call(v)).join());
t("species", () => ArrayBuffer[Symbol.species] === ArrayBuffer);
t("reflect", () => Reflect.ownKeys(Reflect).length > 10 && Reflect.construct(Date, [5]).getTime());
t("structget", () => { var g = Object.getOwnPropertyDescriptors(G); return typeof g.Date.value + typeof g.Float32Array.value; });
t("spread", () => Object.keys(G).filter(k => /^(Date|Intl|Temporal|Proxy|Weak|Big)/.test(k)).join());
t("setproto", () => { var o = Object.create(G); return typeof o.Float64Array + typeof o.BigInt64Array; });
console.log(out.join("\n"));"#;

    const EXPECTED: &str = "\
bigproto=true
bigstr=ffBigInt
desc=Datefunctiontruefalsetrue,Proxyfunctiontruefalsetrue,Reflectobjecttruefalsetrue,WeakMapfunctiontruefalsetrue,WeakReffunctiontruefalsetrue,BigIntfunctiontruefalsetrue,Uint8Arrayfunctiontruefalsetrue,ArrayBufferfunctiontruefalsetrue,DataViewfunctiontruefalsetrue,Atomicsobjecttruefalsetrue,Intlobjecttruefalsetrue,FinalizationRegistryfunctiontruefalsetrue,SharedArrayBufferfunctiontruefalsetrue
names=truetruetrue,truetruetrue,truetruetrue,truetruetrue,truetruetrue,truetruetrue
forin=
del=undefinedfalse
over=5object
vardecl=function
fndecl=7
reinst=function75
assignIntl=1,234.5undefined1,234.51/1/1970
dateproto=3{\"d\":\"1970-01-01T00:00:00.000Z\"}
ta=1,2,3TypedArraytrue
ctor=9true
tag=[object Date],[object WeakMap],[object ArrayBuffer],[object Uint8Array],[object BigInt]
species=true
reflect=5
spread=WeakSet
setproto=functionfunction";

    assert_matches_expected("lazy.js", SRC, EXPECTED, &["structget="])
}

#[test]
fn plan15b_lazy2() -> EcmaResult<()> {
    const SRC: &str = r#"var out = [];
function t(n, f) { var r; try { r = f(); } catch (e) { r = e.name; } out.push(n + "=" + String(r)); }
t("defget", () => { Object.defineProperty(globalThis, "Date", { get() { return 42; }, configurable: true }); return Date; });
t("lexical", () => (0, eval)("let q = typeof BigInt64Array; q"));
t("hot", () => { var s = 0; function f(i) { return typeof WeakMap === "function" ? i & 3 : 9; } for (var i = 0; i < 30000; i++) s += f(i); return s; });
t("hot2", () => { var s = 0; for (var i = 0; i < 30000; i++) { if (i === 20000) globalThis.Reflect = { ownKeys() { return [1]; } }; s += Reflect.ownKeys({ a: 1, b: 2 }).length; } return s; });
t("own", () => Object.hasOwn(globalThis, "Atomics") + "" + Object.getOwnPropertyDescriptor(globalThis, "Atomics").enumerable);
t("lit", () => { var o = 3n; return o * 4n + "" + (5n).toLocaleString("en-US"); });
Object.freeze(globalThis);
t("frozen", () => typeof ArrayBuffer + typeof Intl + new Uint16Array(3).length + typeof WeakRef + Object.isFrozen(globalThis));
t("frozenset", () => { "use strict"; globalThis.Proxy = 1; return typeof Proxy; });
console.log(out.join("\n"));"#;

    const EXPECTED: &str = "\
defget=42
lexical=function
hot=45000
hot2=50000
own=truefalse
lit=125
frozenset=TypeError";

    assert_matches_expected("lazy2.js", SRC, EXPECTED, &["frozen="])
}

#[test]
fn plan15b_lazy3() -> EcmaResult<()> {
    const SRC: &str = r#"console.log(Object.getPrototypeOf(1n)!==undefined, Object.getPrototypeOf(1n)===Object.getPrototypeOf(2n), Object.getPrototypeOf(1n)===BigInt.prototype);
var c=Object.create(globalThis);console.log(typeof c.Float64Array, typeof c.Date, "Date" in c, typeof c.Map);
var d=Object.getOwnPropertyDescriptors(globalThis);console.log(typeof d.Uint8Array, typeof d.Date, d.Date&&typeof d.Date.value, typeof d.Map);
var W=__createRealm().global;console.log(typeof W.Date, typeof W.Uint8Array, typeof W.Intl, "Proxy" in W, typeof W["Weak"+"Map"], W.Date!==Date);
var P=new Proxy(globalThis,{});console.log(typeof P.WeakRef, typeof Reflect.get(globalThis,"DataView"));
with(globalThis){console.log(typeof ArrayBuffer)}"#;

    const EXPECTED: &str = "\
true true true
function function true function
object object function object
function function object true function true
function function
function";

    assert_matches_expected("lazy3.js", SRC, EXPECTED, &[])
}

#[test]
fn plan15b_large_radix_literals() -> EcmaResult<()> {
    let mut src = String::from(
        r#"console.log("hex_eq", 0x10000000000000000 === 18446744073709551616, 0X10000000000000000 === 18446744073709551616);
console.log("oct_eq", 0o7777777777777777777777777 === Number("0o7777777777777777777777777"), 0O7777777777777777777777777 === 0o7777777777777777777777777);
console.log("bin_eq", 0b10000000000000000000000000000000000000000000000000000000000000000 === 18446744073709551616, 0B10000000000000000000000000000000000000000000000000000000000000000 === 18446744073709551616);
console.log("sep_eq", 0x1_0000_0000_0000_0000 === 18446744073709551616, 0o7_777_777_777_777_777_777_777_777 === 0o7777777777777777777777777, 0b1_00000000_00000000_00000000_00000000_00000000_00000000_00000000_00000000 === 18446744073709551616);
console.log("tie_hex", 0x10000000000000800 === 18446744073709551616, 0x10000000000000801 === 18446744073709555712, String(0x10000000000000801), 0x10000000000001800 === 18446744073709559808, 0x100000000000017ff === 18446744073709555712);
console.log("tie_oct", 0o2000000000000000004000 === 18446744073709551616, 0o2000000000000000004001 === 18446744073709555712, 0o2000000000000000014000 === 18446744073709559808, 0o2000000000000000013777 === 18446744073709555712);
console.log("tie_bin", 0b10000000000000000000000000000000000000000000000000000100000000000 === 18446744073709551616, 0b10000000000000000000000000000000000000000000000000000100000000001 === 18446744073709555712, 0b10000000000000000000000000000000000000000000000000001100000000000 === 18446744073709559808, 0b10000000000000000000000000000000000000000000000000001011111111111 === 18446744073709555712);
console.log("bigint", 0x10000000000000000n === 18446744073709551616n, 0x10000000000000801n === 18446744073709553665n);
"#,
    );
    let zeros_242 = "0".repeat(242);
    let zeros_256 = "0".repeat(256);
    let zeros_341 = "0".repeat(341);
    let zeros_1024 = "0".repeat(1024);
    src.push_str(&format!(
        "console.log(\"bounds\", 0xfffffffffffff8{zeros_242} === Number.MAX_VALUE, 0xfffffffffffffc{zeros_242} === Infinity, 0x1{zeros_256} === Infinity, 0o2{zeros_341} === Infinity, 0b1{zeros_1024} === Infinity);\n"
    ));
    src.push_str(&format!(
        "console.log(\"num_fn\", Number(\"0x10000000000000801\") === 18446744073709555712, Number(\"0xfffffffffffffc{zeros_242}\") === Infinity, Number(\"0x1{zeros_256}\") === Infinity);\n"
    ));
    src.push_str(
        r#"var bad = ["0x", "0x_1", "0x1_", "0x1__0", "0o", "0o8", "0b", "0b2"];
var errs = bad.map(function (code) {
    try { (0, eval)(code); return "NOERR"; } catch (e) { return e.name; }
});
console.log("bad", errs.join(","));"#,
    );

    const EXPECTED: &str = "\
hex_eq true true
oct_eq true true
bin_eq true true
sep_eq true true true
tie_hex true true 18446744073709556000 true true
tie_oct true true true true
tie_bin true true true true
bigint true true
bounds true true true true true
num_fn true true true
bad SyntaxError,SyntaxError,SyntaxError,SyntaxError,SyntaxError,SyntaxError,SyntaxError,SyntaxError";

    assert_matches_expected("large_radix_literals.js", &src, EXPECTED, &[])
}

/// `Temporal` constructors accept a `newTarget` of another realm and use its default
/// prototype, but still need `new`.
#[test]
fn temporal_constructors_accept_new_target_of_another_realm() -> EcmaResult<()> {
    const SRC: &str = r#"
var A = __createRealm().global, B = __createRealm().global;
var cases = { Instant: [0n], Duration: [0, 1], PlainDate: [2024, 1, 2], PlainTime: [1], PlainDateTime: [2024, 1, 2],
  PlainYearMonth: [2024, 1], PlainMonthDay: [1, 2], ZonedDateTime: [0n, "UTC"] };
for (var from of [globalThis, B]) {
  var bad = [];
  for (var n in cases) {
    var C = from.Temporal[n], nt = new A.Function(); nt.prototype = null;
    var o = Reflect.construct(C, cases[n], nt);
    if (Object.getPrototypeOf(o) !== A.Temporal[n].prototype) bad.push(n + " default");
    if (o.toString() !== new C(...cases[n]).toString()) bad.push(n + " value");
    var own = nt.prototype = {};
    if (Object.getPrototypeOf(Reflect.construct(C, cases[n], nt)) !== own) bad.push(n + " own");
    class D extends C {}
    if (!(new D(...cases[n]) instanceof D)) bad.push(n + " subclass");
    for (var self of [undefined, {}, new C(...cases[n]), Object.create(C.prototype)])
      try { C.apply(self, cases[n]); bad.push(n + " call"); } catch (e) { if (!(e instanceof from.TypeError)) bad.push(n + " error"); }
  }
  console.log(bad.join() || "ok");
}
"#;
    assert_matches_expected("temporal_new_target_realm", SRC, "ok\nok", &[])
}

/// Without an object in `newTarget.prototype`, the default comes from the realm of
/// `newTarget`, even for a built-in that realm has not used yet.
#[test]
fn default_prototype_comes_from_new_target_realm() -> EcmaResult<()> {
    const SRC: &str = r#"
var A = __createRealm().global, B = __createRealm().global;
var proto = Object.getPrototypeOf, get = (g, n) => n.split(".").reduce((o, k) => o[k], g);
var cases = { Object: [], Array: [], Date: [0], Map: [], WeakMap: [], WeakRef: [{}], Error: [], RangeError: [], RegExp: ["x"],
  Function: [], Promise: [() => {}], ArrayBuffer: [1], Uint8Array: [1], DataView: [new ArrayBuffer(1)], DisposableStack: [],
  AsyncDisposableStack: [], "Intl.Collator": [], "Intl.NumberFormat": [] };
for (var from of [globalThis, B]) {
  var bad = [];
  for (var n in cases) {
    var nt = new A.Function(); nt.prototype = null;
    var o = Reflect.construct(get(from, n), cases[n], nt);
    if (proto(o) !== get(A, n).prototype) bad.push(n);
  }
  console.log("builtins", bad.join() || "ok");
}
var nt = new A.Function(); nt.prototype = 1;
console.log(proto(Reflect.construct(function () {}, [], nt)) === A.Object.prototype, proto(new nt()) === A.Object.prototype);
var arr = []; nt.prototype = arr;
console.log(proto(Reflect.construct(function () {}, [], nt)) === arr);
var f = function () {}; f.prototype = null;
console.log(proto(Reflect.construct(f, [], Object)) === Object.prototype, proto(Reflect.construct(f, [], f)) === Object.prototype);
console.log(proto(A.eval("(function* () {})").prototype) === proto(A.eval("(function* () {})").prototype), proto(A.eval("(function () {})").prototype) === A.Object.prototype);
var g = A.eval("(0, function* () {})"), gp = proto(g.prototype); g.prototype = null;
console.log(proto(g()) === gp, gp !== proto((function* () {}).prototype));
var p = Proxy.revocable(function () {}, {}), revoked = new Proxy(p.proxy, { get: (t, k) => { if (k === "prototype") p.revoke(); } });
try { Reflect.construct(Map, [], revoked); console.log("no error"); } catch (e) { console.log(e instanceof TypeError); }
"#;
    const EXPECTED: &str = "builtins ok
builtins ok
true true
true
true true
true true
true true
true";
    assert_matches_expected("default_proto_realm", SRC, EXPECTED, &[])
}

/// A function finds inherited properties through the prototype of its own realm, whichever
/// realm is running, also once a property site has cached another realm's prototype.
#[test]
fn functions_inherit_from_their_own_realm() -> EcmaResult<()> {
    const SRC: &str = r#"
var A = __createRealm().global, proto = Object.getPrototypeOf, bad = [];
A.root = globalThis;
var kinds = ["function () {}", "() => {}", "class {}", "function* () {}", "async () => {}", "async function* () {}"];
Function.prototype.who = "root"; A.Function.prototype.who = "A";
Object.defineProperty(Function.prototype, "set", { set(v) { log.push("root" + v); }, configurable: true });
Object.defineProperty(A.Function.prototype, "set", { set(v) { log.push("A" + v); }, configurable: true });
var log = [], src = "(function (f) { return [f.constructor, f.who, 'who' in f, f.call]; })";
var mine = eval(src), theirs = A.eval(src);
function check(name, f, G, who) {
  for (var read of [mine, theirs]) {
    var r = read(f);
    if (r[0] !== proto(f).constructor || r[1] !== who || !r[2] || r[3] !== G.Function.prototype.call) bad.push(name + " " + who);
  }
}
for (var k of kinds) {
  check(k, eval("(" + k + ")"), globalThis, "root");
  check(k, A.eval("(" + k + ")"), A, "A");
}
check("native", Map, globalThis, "root"); check("native", A.Map, A, "A");
console.log(bad.join() || "ok", A.eval("(function* () {})").constructor !== (function* () {}).constructor);
(function () {}).set = 1; A.eval("(function () {})").set = 2; Map.set = 3; A.Map.set = 4; A.eval("root.eval('(function () {})').set = 5");
console.log(log.join());
delete A.Function.prototype.who; A.Function.prototype.onlyA = 1; Function.prototype.onlyRoot = 1;
var fa = A.eval("(function () {})");
console.log("who" in fa, "onlyA" in fa, "onlyRoot" in fa, "onlyRoot" in A.Map, "onlyA" in Map);
function hot(f) { return f.who; }
var f0 = function () {}, n = 0;
A.Function.prototype.who = "A";
for (var i = 0; i < 20000; i++) { if (hot(f0) !== "root") n++; if (i % 100 === 99 && hot(fa) !== "A") n++; }
console.log(n);
var gen = A.eval("(function* () {})").constructor, nt = new (__createRealm().global.Function)(); nt.prototype = null;
console.log(proto(proto(Reflect.construct(gen, [], nt).prototype)) === proto(A.eval("(function* () {})").prototype).__proto__);
"#;
    const EXPECTED: &str = "ok true
root1,A2,root3,A4,root5
false true false false false
0
true";
    assert_matches_expected("functions_inherit_own_realm", SRC, EXPECTED, &[])
}
