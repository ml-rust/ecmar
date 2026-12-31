//! Plan 50 Part F.3 tests: unified own-property descriptors, `Object.freeze` on functions/classes,
//! `Proxy` `getOwnPropertyDescriptor` completion & invariants, and `ownKeys` fixed keys.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{Realm, ScriptOrigin};

fn eval_lines(source: &str) -> Vec<String> {
    let mut realm = Realm::new().expect("failed to create realm");
    realm
        .eval_with_origin(source, ScriptOrigin::new("<anonymous>"))
        .expect("eval_with_origin failed");
    realm
        .console_output()
        .iter()
        .map(|entry| entry.message.clone())
        .collect()
}

#[test]
fn frozen_function_and_class_own_descriptors() {
    let src = r#"
const f = Object.freeze(function z(a, b) {});
console.log(JSON.stringify(Object.getOwnPropertyDescriptor(f, 'prototype')));
console.log(JSON.stringify(Object.getOwnPropertyDescriptor(f, 'name')));
console.log(JSON.stringify(Object.getOwnPropertyDescriptor(f, 'length')));
const c = Object.freeze(class Z { constructor(x) {} });
console.log(JSON.stringify(Object.getOwnPropertyDescriptor(c, 'prototype')));
console.log(JSON.stringify(Object.getOwnPropertyDescriptor(c, 'name')));
console.log(JSON.stringify(Object.getOwnPropertyDescriptor(c, 'length')));
"#;
    let lines = eval_lines(src);
    assert_eq!(lines.len(), 6);
    assert!(lines[0].contains("\"writable\":false"));
    assert!(lines[0].contains("\"enumerable\":false"));
    assert!(lines[0].contains("\"configurable\":false"));
    assert_eq!(
        lines[1],
        r#"{"value":"z","writable":false,"enumerable":false,"configurable":false}"#
    );
    assert_eq!(
        lines[2],
        r#"{"value":2,"writable":false,"enumerable":false,"configurable":false}"#
    );
    assert!(lines[3].contains("\"writable\":false"));
    assert!(lines[3].contains("\"enumerable\":false"));
    assert!(lines[3].contains("\"configurable\":false"));
    assert_eq!(
        lines[4],
        r#"{"value":"Z","writable":false,"enumerable":false,"configurable":false}"#
    );
    assert_eq!(
        lines[5],
        r#"{"value":1,"writable":false,"enumerable":false,"configurable":false}"#
    );
}

#[test]
fn proxy_gopd_completes_fields_and_checks_non_configurable_writable() {
    let src = r#"
const gopd2 = new Proxy({}, {
  getOwnPropertyDescriptor: () => ({ value: 3, configurable: true })
});
console.log('gopd2 ' + JSON.stringify(Reflect.getOwnPropertyDescriptor(gopd2, 'a')));

function checkThrow(label, fn) {
  try {
    fn();
    console.log(label + ' NO_THROW');
  } catch (e) {
    console.log(label + ' ' + e.name);
  }
}

const gopd3Fn = new Proxy(function f() {}, {
  getOwnPropertyDescriptor: () => ({ value: 3, configurable: false })
});
checkThrow('fn.prototype', () => Reflect.getOwnPropertyDescriptor(gopd3Fn, 'prototype'));

const gopd3Arr = new Proxy([1, 2], {
  getOwnPropertyDescriptor: () => ({ value: 2, configurable: false })
});
checkThrow('arr.length', () => Reflect.getOwnPropertyDescriptor(gopd3Arr, 'length'));

const gopd3Re = new Proxy(/a/g, {
  getOwnPropertyDescriptor: () => ({ value: 0, configurable: false })
});
checkThrow('re.lastIndex', () => Reflect.getOwnPropertyDescriptor(gopd3Re, 'lastIndex'));

const gopd3Cls = new Proxy(class K {}, {
  getOwnPropertyDescriptor: () => ({ value: 3, configurable: false })
});
checkThrow('cls.prototype', () => Reflect.getOwnPropertyDescriptor(gopd3Cls, 'prototype'));

const gopd3Obj = new Proxy({ a: 1 }, {
  getOwnPropertyDescriptor: () => ({ value: 1, configurable: false })
});
checkThrow('obj.a', () => Reflect.getOwnPropertyDescriptor(gopd3Obj, 'a'));
"#;
    let lines = eval_lines(src);
    assert_eq!(
        lines,
        vec![
            r#"gopd2 {"value":3,"writable":false,"enumerable":false,"configurable":true}"#,
            "fn.prototype TypeError",
            "arr.length TypeError",
            "re.lastIndex TypeError",
            "cls.prototype TypeError",
            "obj.a TypeError",
        ]
    );
}

#[test]
fn proxy_own_keys_requires_fixed_keys() {
    let src = r#"
function checkThrow(label, fn) {
  try {
    fn();
    console.log(label + ' NO_THROW');
  } catch (e) {
    console.log(label + ' ' + e.name);
  }
}

checkThrow('fn', () => Reflect.ownKeys(new Proxy(function f() {}, { ownKeys: () => [] })));
checkThrow('cls', () => Reflect.ownKeys(new Proxy(class K {}, { ownKeys: () => [] })));
checkThrow('natc', () => Reflect.ownKeys(new Proxy(Map, { ownKeys: () => [] })));
checkThrow('re', () => Reflect.ownKeys(new Proxy(/a/g, { ownKeys: () => [] })));
checkThrow('arr', () => Reflect.ownKeys(new Proxy([1], { ownKeys: () => [] })));
checkThrow('str', () => Reflect.ownKeys(new Proxy(Object('ab'), { ownKeys: () => [] })));
checkThrow('froz', () => Reflect.ownKeys(new Proxy(Object.freeze(function z() {}), { ownKeys: () => ['length', 'name'] })));
"#;
    let lines = eval_lines(src);
    assert_eq!(
        lines,
        vec![
            "fn TypeError",
            "cls TypeError",
            "natc TypeError",
            "re TypeError",
            "arr TypeError",
            "str TypeError",
            "froz TypeError",
        ]
    );
}

#[test]
fn proxy_frozen_function_invariants() {
    let src = r#"
function checkThrow(label, fn) {
  try {
    fn();
    console.log(label + ' NO_THROW');
  } catch (e) {
    console.log(label + ' ' + e.name);
  }
}

const fz = Object.freeze(function z() {});
const cz = Object.freeze(class Z {});

for (const [name, target] of [['froz', fz], ['fcls', cz]]) {
  for (const k of ['prototype', 'name', 'length']) {
    checkThrow(name + '.get.' + k, () => new Proxy(target, { get: () => 7 })[k]);
    checkThrow(name + '.set.' + k, () => Reflect.set(new Proxy(target, { set: () => true }), k, 9));
    checkThrow(name + '.gopd.' + k, () => Reflect.getOwnPropertyDescriptor(new Proxy(target, { getOwnPropertyDescriptor: () => undefined }), k));
    checkThrow(name + '.def.' + k, () => Reflect.defineProperty(new Proxy(target, { defineProperty: () => true }), k, { value: 4, configurable: false }));
  }
}
"#;
    let lines = eval_lines(src);
    let expected: Vec<String> = ["froz", "fcls"]
        .into_iter()
        .flat_map(|name| {
            ["prototype", "name", "length"]
                .into_iter()
                .flat_map(move |k| {
                    ["get", "set", "gopd", "def"]
                        .into_iter()
                        .map(move |op| format!("{name}.{op}.{k} TypeError"))
                })
        })
        .collect();
    assert_eq!(lines, expected);
}

#[test]
fn proxy_matrix_repro() {
    let src = r#"
const out=[];const T={fn:()=>function f(a){},arrow:()=>a=>1,cls:()=>class K{static q=1},froz:()=>Object.freeze(function z(){}),fcls:()=>Object.freeze(class Z{}),nat:()=>Math.max,natc:()=>Map,bound:()=>(function(){}).bind(1),arr:()=>[1,2],farr:()=>Object.freeze([1]),u8:()=>new Uint8Array(2),str:()=>Object('ab'),args:()=>(function(){return arguments})(1),re:()=>/a/g,map:()=>new Map,err:()=>new Error('m'),prox:()=>new Proxy(Object.freeze({a:1}),{}),pfn:()=>new Proxy(Object.freeze(function(){}),{}),gen:()=>function*(){},asy:()=>async()=>1,obj:()=>Object.defineProperty({},'a',{value:1}),sym:()=>Object.freeze({[Symbol.iterator]:1})};
const K=['prototype','name','length','a','0','lastIndex','q','stack',Symbol.iterator,'constructor'];
const tr={get:[()=>({get:()=>7}),(p,k)=>p[k]],get2:[()=>({get:()=>undefined}),(p,k)=>p[k]],set:[()=>({set:()=>true}),(p,k)=>Reflect.set(p,k,9)],has:[()=>({has:()=>false}),(p,k)=>k in p],del:[()=>({deleteProperty:()=>true}),(p,k)=>Reflect.deleteProperty(p,k)],gopd:[()=>({getOwnPropertyDescriptor:()=>undefined}),(p,k)=>Reflect.getOwnPropertyDescriptor(p,k)],gopd2:[()=>({getOwnPropertyDescriptor:()=>({value:3,configurable:true})}),(p,k)=>JSON.stringify(Reflect.getOwnPropertyDescriptor(p,k))],gopd3:[()=>({getOwnPropertyDescriptor:()=>({value:3,configurable:false})}),(p,k)=>JSON.stringify(Reflect.getOwnPropertyDescriptor(p,k))],def:[()=>({defineProperty:()=>true}),(p,k)=>Reflect.defineProperty(p,k,{value:4,configurable:false})],def2:[()=>({defineProperty:()=>true}),(p,k)=>Reflect.defineProperty(p,k,{value:4,configurable:true})],keys:[()=>({ownKeys:()=>[]}),(p)=>Reflect.ownKeys(p).length],ext:[()=>({isExtensible:()=>false}),p=>Reflect.isExtensible(p)],pe:[()=>({preventExtensions:()=>true}),p=>Reflect.preventExtensions(p)],gpo:[()=>({getPrototypeOf:()=>null}),p=>Reflect.getPrototypeOf(p)],spo:[()=>({setPrototypeOf:()=>true}),p=>Reflect.setPrototypeOf(p,null)],none:[()=>({}),(p,k)=>JSON.stringify(Reflect.getOwnPropertyDescriptor(p,k))]};
for(const t in T)for(const h in tr){const l=[];for(const k of K){let r;try{r=String(tr[h][1](new Proxy(T[t](),tr[h][0]()),k)).slice(0,60)}catch(e){r='!'+e.name}l.push(String(k)+'='+r)}out.push(t+' '+h+' '+l.join(' '))}
for(const line of out)console.log(line);
"#;
    let lines = eval_lines(src);
    assert_eq!(lines.len(), 22 * 16);
    let find = |prefix: &str| {
        lines
            .iter()
            .find(|l| l.starts_with(prefix))
            .expect("missing expected output line")
    };
    assert!(find("fn keys ").contains("prototype=!TypeError"));
    assert!(find("cls keys ").contains("prototype=!TypeError"));
    assert!(find("natc keys ").contains("prototype=!TypeError"));
    assert!(find("re keys ").contains("lastIndex=!TypeError"));
    assert!(find("froz get ").contains("prototype=!TypeError name=!TypeError length=!TypeError"));
    assert!(find("fcls get ").contains("prototype=!TypeError name=!TypeError length=!TypeError"));
    assert!(find("fn gopd3 ").contains("prototype=!TypeError"));
    assert!(find("arr gopd3 ").contains("length=!TypeError"));
    assert!(find("re gopd3 ").contains("lastIndex=!TypeError"));
    assert!(
        find("obj gopd2 ")
            .contains(r#"prototype={"value":3,"writable":false,"enumerable":false,"configurable"#)
    );
}
