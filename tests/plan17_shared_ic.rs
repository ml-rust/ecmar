//! Plan 17 Fix 2 — Cross-realm shared ICs & prototype guards tests.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{EcmaResult, JsValue, PropertyAttributes, Realm, VmConfig};

fn install_create_realm(realm: &mut Realm) -> EcmaResult<()> {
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
    )
}

fn mode_configs() -> Vec<(&'static str, VmConfig)> {
    vec![
        ("default", VmConfig::default()),
        (
            "hot50_sync",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                sync_tier2_budget_ns_per_sec: u64::MAX,
                ..VmConfig::default()
            },
        ),
        (
            "hot8_sync",
            VmConfig {
                hot_threshold: 8,
                sync_jit: true,
                sync_tier2_budget_ns_per_sec: u64::MAX,
                ..VmConfig::default()
            },
        ),
        (
            "nobase_hot50_sync",
            VmConfig {
                baseline_threshold: u32::MAX,
                hot_threshold: 50,
                sync_jit: true,
                sync_tier2_budget_ns_per_sec: u64::MAX,
                ..VmConfig::default()
            },
        ),
        (
            "nojit",
            VmConfig {
                baseline_threshold: u32::MAX,
                hot_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
        (
            "base_only",
            VmConfig {
                hot_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
    ]
}

const SHARED_IC_IDENTITY_SRC: &str = r#"(function(){
    var out='';
    function s(x){return x.trim}
    function f(g){return g.call}
    function n(x){return x.toFixed}
    function b(x){return x.valueOf}
    function y(x){return x.toString}
    function q(x){return x.sort}
    async function af(){}
    function* gf(){}
    var np = function(){};
    Object.setPrototypeOf(np, null);
    for(var i=0;i<300;i++){
        out=[
            s('a')===String.prototype.trim,
            f(s)===Function.prototype.call,
            f(af)===Function.prototype.call,
            f(gf)===Function.prototype.call,
            f(np)===undefined,
            Object.getPrototypeOf(af)===Object.getPrototypeOf(async function(){}),
            Object.getPrototypeOf(gf)===Object.getPrototypeOf(function*(){}),
            Object.getPrototypeOf(np)===null,
            n(1)===Number.prototype.toFixed,
            n(1.5)===Number.prototype.toFixed,
            b(true)===Boolean.prototype.valueOf,
            y(Symbol.iterator)===Symbol.prototype.toString,
            y(1n)===BigInt.prototype.toString,
            q([])===Array.prototype.sort
        ].join();
    }
    return out;
})()"#;

#[test]
fn shared_ic_identity_all_modes() -> EcmaResult<()> {
    let expected = vec!["true"; 14].join(",");
    for (name, cfg) in mode_configs() {
        let mut vm = Realm::with_config(cfg)?;
        let a = vm.create_realm()?;
        let b = vm.create_realm()?;

        if name == "nojit" {
            vm.set_jit_enabled(false);
        }
        let v_a1 = vm.eval_in_realm(a, SHARED_IC_IDENTITY_SRC)?;
        let r_a1 = vm.format_value(v_a1);
        let v_b = vm.eval_in_realm(b, SHARED_IC_IDENTITY_SRC)?;
        let r_b = vm.format_value(v_b);
        let v_root = vm.eval(SHARED_IC_IDENTITY_SRC)?;
        let r_root = vm.format_value(v_root);
        let v_a2 = vm.eval_in_realm(a, SHARED_IC_IDENTITY_SRC)?;
        let r_a2 = vm.format_value(v_a2);

        assert_eq!(r_a1, expected, "mode {name} realm A (1)");
        assert_eq!(r_b, expected, "mode {name} realm B");
        assert_eq!(r_root, expected, "mode {name} root realm");
        assert_eq!(r_a2, expected, "mode {name} realm A (2)");
    }
    Ok(())
}

#[test]
fn shared_ic_function_proto_transitions_all_modes() -> EcmaResult<()> {
    let src = r#"(function(){
        function getCall(g){ return g.call; }
        function plain(){}
        async function af(){}
        function* gf(){}
        var np = function(){};
        Object.setPrototypeOf(np, null);
        var ok = true;
        for (var i = 0; i < 300; i++) {
            var fnObj = (i % 4 === 0) ? plain : (i % 4 === 1) ? af : (i % 4 === 2) ? gf : np;
            var got = getCall(fnObj);
            var want = (i % 4 === 3) ? undefined : Function.prototype.call;
            if (got !== want) ok = false;
        }
        return ok;
    })()"#;

    for (name, cfg) in mode_configs() {
        let mut vm = Realm::with_config(cfg)?;
        let a = vm.create_realm()?;
        let b = vm.create_realm()?;
        if name == "nojit" {
            vm.set_jit_enabled(false);
        }
        let va = vm.eval_in_realm(a, src)?;
        assert_eq!(vm.format_value(va), "true", "mode {name} realm A");
        let vb = vm.eval_in_realm(b, src)?;
        assert_eq!(vm.format_value(vb), "true", "mode {name} realm B");
    }
    Ok(())
}

const PATCHED_BUILTINS_SCRIPT: &str = r#"
var C={trim:["String.prototype","' b '.trim()"],charAt:["String.prototype","'abc'.charAt(1)"],charCodeAt:["String.prototype","'abc'.charCodeAt(1)"],indexOfS:["String.prototype.indexOf","'abc'.indexOf('b')"],slice:["String.prototype","'abc'.slice(1)"],substring:["String.prototype","'abc'.substring(1)"],toLowerCase:["String.prototype","'ABC'.toLowerCase()"],toUpperCase:["String.prototype","'abc'.toUpperCase()"],startsWith:["String.prototype","'abc'.startsWith('a')"],endsWith:["String.prototype","'abc'.endsWith('c')"],includesS:["String.prototype.includes","'abc'.includes('c')"],split:["String.prototype","'a,b'.split(',')"],replace:["String.prototype","'a,b'.replace('a','')"],concatS:["String.prototype.concat","'a'.concat('b')"],trimStart:["String.prototype","' a'.trimStart()"],trimEnd:["String.prototype","'a '.trimEnd()"],codePointAt:["String.prototype","'abc'.codePointAt(1)"],at:["String.prototype","'abc'.at(1)"],repeat:["String.prototype","'a'.repeat(2)"],padStart:["String.prototype","'a'.padStart(3)"],toStringS:["String.prototype.toString","'a'.toString()"],
push:["Array.prototype","[1].push(2)"],pop:["Array.prototype","[1].pop()"],shift:["Array.prototype","[1].shift()"],indexOf:["Array.prototype","[1].indexOf(1)"],includes:["Array.prototype","[1].includes(1)"],sliceA:["Array.prototype.slice","[1].slice()"],mapA:["Array.prototype.map","[1].map(x=>x)"],forEach:["Array.prototype","[1].forEach(x=>x)"],joinA:["Array.prototype.join","[1,2].join()"],concatA:["Array.prototype.concat","[1].concat([2])"],filter:["Array.prototype","[1].filter(x=>x)"],keysA:["Array.prototype.keys","[1].keys()"],
get:["Map.prototype","M.get(1)"],has:["Map.prototype","M.has(1)"],set:["Map.prototype","M.set(1,2)"],hasS:["Set.prototype.has","SS.has(1)"],add:["Set.prototype","SS.add(1)"],getW:["WeakMap.prototype.get","W.get(M)"],test:["RegExp.prototype","/a/.test('a')"],exec:["RegExp.prototype","/a/.exec('a')"],toFixed:["Number.prototype","(5).toFixed(1)"],toStringN:["Number.prototype.toString","(5).toString()"],hasOwnProperty:["Object.prototype","({a:1}).hasOwnProperty('a')"],call:["Function.prototype","F.call(null,1)"],apply:["Function.prototype","F.apply(null,[1])"],bind:["Function.prototype","F.bind(null)"],getTime:["Date.prototype","DD.getTime()"],
abs:["Math","Math.abs(-1)"],floor:["Math","Math.floor(1.5)"],max:["Math","Math.max(1,2)"],random:["Math","Math.random()"],sqrt:["Math","Math.sqrt(4)"],imul:["Math","Math.imul(2,3)"],keysO:["Object.keys","Object.keys({a:1})"],assign:["Object","Object.assign({},{a:1})"],create:["Object","Object.create(null)"],isArray:["Array","Array.isArray([])"],fromCharCode:["String","String.fromCharCode(65)"],stringify:["JSON","JSON.stringify(1)"],now:["Date","Date.now()"]};
"#;

fn mode_config_by_name(name: &str) -> VmConfig {
    let (_, cfg) = mode_configs()
        .into_iter()
        .find(|(n, _)| *n == name)
        .unwrap();
    cfg
}

#[test]
fn patched_builtins_all_parts_isolated_across_modes() -> EcmaResult<()> {
    for (name, _) in mode_configs() {
        for part in 0..12 {
            let mut vm = Realm::with_config(VmConfig {
                max_heap_bytes: 256 * 1024 * 1024,
                ..mode_config_by_name(name)
            })?;
            if name == "nojit" {
                vm.set_jit_enabled(false);
            }
            install_create_realm(&mut vm)?;
            let script = format!(
                r#"
{PATCHED_BUILTINS_SCRIPT}
var setup="var M=new Map([[1,2]]),SS=new Set([1]),W=new WeakMap([[M,1]]),F=function(x){{return x}},DD=new Date(0),s1=' a,b ',a1=[1,2];",bad=[];
var ix=0,PART={part};
for(var k in C){{if(ix++%12!==PART)continue;var h=C[k][0].split("."),n=k,path=C[k][0];
 if(!/^[A-Z][A-Za-z]*(\.prototype)?$/.test(path)){{n=h.pop();path=h.join(".")}}
 for(var v of [0,1]){{
  var ex=C[k][1]; if(v)ex=ex.replace(/^'[^']*'/,"s1").replace(/^\[[^\]]*\]/,"a1");
  var src="(function(n){{var r=0;for(var i=0;i<n;i++){{if((typeof "+ex+")==='symbol')r++}}return r}})";
  var drive="var f="+src+";var t=0;for(var j=0;j<80;j++)t+=f(60);t";
  var patch="(function(){{var S1=Symbol();"+path+"."+n+"=function(){{return S1}}}})()";
  var A=__createRealm(),B=__createRealm(),D=__createRealm();A.eval(setup);B.eval(setup);D.eval(setup);
  var a0=A.eval(drive); B.eval(patch); var b=B.eval(drive); var a=A.eval(drive); var d=D.eval(drive); D.eval(patch); var d2=D.eval(drive); var a2=A.eval(drive);
  if(a0||a||a2||d||b!==4800||d2!==4800)bad.push(k+(v?"/var":"")+"="+[a0,b,a,d,d2,a2]);
 }}}}
"bad "+bad.length+" "+bad.join(" ");
"#
            );
            let v = vm.eval(&script)?;
            let res = vm.format_value(v);
            assert_eq!(res, "bad 0 ", "mode {name} part {part}: {res}");
        }
    }
    Ok(())
}

#[test]
fn guards_isolated_across_modes() -> EcmaResult<()> {
    let script = r#"
var src=`(function(){ function hot(a){var s=0;for(var i=0;i<a.length;i++)s+=(a[i]===undefined?100:a[i]);for(var x of a)s+=(x===undefined?1000:x);return s}
 function mk(){return [1,,3]} function m(a){return a.map(function(x){return x*2}).length+a.indexOf(3)+a.slice(1).length}
 function sp(a){return [...a].length+Math.max(...[1,2,3])} function mp(){var q=new Map([[1,2]]);return q.get(1)+new Set([1,2]).size} function st(x){return x.trim().length+('a'+x).charAt(0)}
 function own(o){var c=0;for(var k in o)c++;return c}
 var r='';function t(f){try{return f()}catch(e){return e.name}} for(var k=0;k<400;k++)r=[t(()=>hot(mk())),t(()=>m([1,2,3])),t(()=>sp([4,5])),t(mp),t(()=>st(' b ')),own({a:1,b:2}),([]).constructor===Array,Object.getPrototypeOf(mk())===Array.prototype,/a/.test('cat'),new Date(0).getTime(),new Uint8Array(3).fill(2).join()].join();return r})()`;
var muts={idx:"Array.prototype[1]=50",iter:"Array.prototype[Symbol.iterator]=function*(){yield 7}",aiter:"Object.getPrototypeOf([][Symbol.iterator]()).next=function(){return {done:true}}",map:"Array.prototype.map=function(){return {length:77}}",get:"Map.prototype.get=function(){return 40}",trim:"String.prototype.trim=function(){return 'zzzzz'}",objenum:"Object.prototype.zz=1",test:"RegExp.prototype.exec=function(){return null}",idxo:"Object.prototype[1]=9",ctor:"Array.prototype.constructor=1",species:"Object.defineProperty(Array,Symbol.species,{value:function(){return {length:0}}})",setproto:"Object.setPrototypeOf(Array.prototype,{1:33})",join:"Array.prototype.join=function(){return 'J'}"};
var base=__createRealm().eval(src),bad=0,badKeys=[];
for(var k in muts){var a=__createRealm(),b=__createRealm();
 var a0=a.eval(src),b0=b.eval(src);a.eval(muts[k]);var a1=a.eval(src),b1=b.eval(src),a2=a.eval(src);
 var c=__createRealm();c.eval(muts[k]);var c1=c.eval(src),d=__createRealm().eval(src);
 if(a0!==base||b0!==base||b1!==base||d!==base||a1!==a2||a1!==c1||eval(src)!==base){bad++;badKeys.push(k);}
}
"bad "+bad+" "+badKeys.join(",");
"#;
    for (name, cfg) in mode_configs() {
        let mut vm = Realm::with_config(cfg)?;
        if name == "nojit" {
            vm.set_jit_enabled(false);
        }
        install_create_realm(&mut vm)?;
        let v = vm.eval(script)?;
        let res = vm.format_value(v);
        assert_eq!(res, "bad 0 ", "mode {name}: {res}");
    }
    Ok(())
}
