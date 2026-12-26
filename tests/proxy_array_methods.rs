//! Regression tests for array methods on Proxy and Proxy-prototype array-likes.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::*;

fn run_script_mode(name: &str, cfg: VmConfig, jit_enabled: bool, src: &str, expected: &str) {
    let mut realm = Realm::with_config(cfg).unwrap();
    realm.set_jit_enabled(jit_enabled);
    let val = realm.eval(src).unwrap();
    let got = realm.format_value(val);
    assert_eq!(got, expected, "mismatch in mode {name}");
}

fn run_all_modes(src: &str, expected: &str) {
    run_script_mode("NOJIT", VmConfig::default(), false, src, expected);
    run_script_mode(
        "BASE=1",
        VmConfig {
            baseline_threshold: 1,
            ..VmConfig::default()
        },
        true,
        src,
        expected,
    );
    run_script_mode(
        "HOT=50_SYNC",
        VmConfig {
            hot_threshold: 50,
            sync_jit: true,
            ..VmConfig::default()
        },
        true,
        src,
        expected,
    );
    run_script_mode("DEFAULT_JIT", VmConfig::default(), true, src, expected);
}

#[test]
fn proxy_and_inherited_proxy_array_methods() {
    let src = r#"
var out = [];
function L() {
  var a = ['x', 'y', 'z'];
  return new Proxy({}, {
    get(t, k) { return k === 'length' ? 3 : (k in a ? a[k] : t[k]); },
    has(t, k) { return k === 'length' || k in a; },
    getOwnPropertyDescriptor(t, k) {
      return k in a && k !== 'length'
        ? { value: a[k], writable: false, enumerable: true, configurable: true }
        : undefined;
    },
    ownKeys() { return ['0', '1', '2']; }
  });
}
var A = Array.prototype;
var c = {
  filter: p => A.filter.call(p, x => 1),
  map: p => A.map.call(p, x => x),
  forEach: p => { var s = ''; A.forEach.call(p, x => s += x); return s; },
  some: p => A.some.call(p, x => x == 'y'),
  every: p => A.every.call(p, x => x == 'x'),
  reduce: p => A.reduce.call(p, (a, b) => a + b, ''),
  reduceRight: p => A.reduceRight.call(p, (a, b) => a + b, ''),
  indexOf: p => A.indexOf.call(p, 'y'),
  lastIndexOf: p => A.lastIndexOf.call(p, 'y'),
  slice: p => A.slice.call(p, 1),
  concat: p => [].concat([1], A.slice.call(p)),
  find: p => A.find.call(p, x => x == 'y'),
  includes: p => A.includes.call(p, 'z'),
  join: p => A.join.call(p),
  flatMap: p => A.flatMap.call(p, x => [x, x]),
  from: p => Array.from(p),
  apply: p => Math.max.apply(null, p) + String.prototype.concat.apply('', p),
  keys: p => [...A.keys.call(p)],
  entries: p => [...A.entries.call(p)].join(';'),
  toSorted: p => A.toSorted.call(p),
  flat: p => A.flat.call(p),
  at: p => A.at.call(p, -1),
};
for (var k in c) {
  var r;
  try { r = JSON.stringify(c[k](L())); } catch (e) { r = e.name; }
  out.push(k + '=' + r);
}
var q = Object.create(L());
for (var k in c) {
  var r;
  try { r = JSON.stringify(c[k](q)); } catch (e) { r = e.name; }
  out.push('inh ' + k + '=' + r);
}
out.join('\n');
"#;

    let expected = [
        r#"filter=["x","y","z"]"#,
        r#"map=["x","y","z"]"#,
        r#"forEach="xyz""#,
        r#"some=true"#,
        r#"every=false"#,
        r#"reduce="xyz""#,
        r#"reduceRight="zyx""#,
        r#"indexOf=1"#,
        r#"lastIndexOf=1"#,
        r#"slice=["y","z"]"#,
        r#"concat=[1,"x","y","z"]"#,
        r#"find="y""#,
        r#"includes=true"#,
        r#"join="x,y,z""#,
        r#"flatMap=["x","x","y","y","z","z"]"#,
        r#"from=["x","y","z"]"#,
        r#"apply="NaNxyz""#,
        r#"keys=[0,1,2]"#,
        r#"entries="0,x;1,y;2,z""#,
        r#"toSorted=["x","y","z"]"#,
        r#"flat=["x","y","z"]"#,
        r#"at="z""#,
        r#"inh filter=["x","y","z"]"#,
        r#"inh map=["x","y","z"]"#,
        r#"inh forEach="xyz""#,
        r#"inh some=true"#,
        r#"inh every=false"#,
        r#"inh reduce="xyz""#,
        r#"inh reduceRight="zyx""#,
        r#"inh indexOf=1"#,
        r#"inh lastIndexOf=1"#,
        r#"inh slice=["y","z"]"#,
        r#"inh concat=[1,"x","y","z"]"#,
        r#"inh find="y""#,
        r#"inh includes=true"#,
        r#"inh join="x,y,z""#,
        r#"inh flatMap=["x","x","y","y","z","z"]"#,
        r#"inh from=["x","y","z"]"#,
        r#"inh apply="NaNxyz""#,
        r#"inh keys=[0,1,2]"#,
        r#"inh entries="0,x;1,y;2,z""#,
        r#"inh toSorted=["x","y","z"]"#,
        r#"inh flat=["x","y","z"]"#,
        r#"inh at="z""#,
    ]
    .join("\n");

    run_all_modes(src, &expected);
}

#[test]
fn sparse_proxy_respects_has_trap() {
    let src = r#"
function makeSparseProxy() {
  var data = { 0: 'a', 2: 'c' };
  var hasCalls = [];
  var p = new Proxy({}, {
    get(t, k) {
      if (k === 'length') return 3;
      return k in data ? data[k] : undefined;
    },
    has(t, k) {
      hasCalls.push(String(k));
      return k === 'length' || k in data;
    }
  });
  return { p, hasCalls };
}

function runSuite(wrap) {
  var A = Array.prototype;
  var res = [];
  var s;

  s = makeSparseProxy();
  var o = wrap(s.p);
  res.push('filter=' + JSON.stringify(A.filter.call(o, () => true)));
  res.push('map=' + JSON.stringify(A.map.call(o, x => x + '!')));
  var seen = [];
  A.forEach.call(o, (x, i) => seen.push(i + ':' + x));
  res.push('forEach=' + seen.join(','));
  res.push('some=' + A.some.call(o, x => x === undefined));
  res.push('every=' + A.every.call(o, x => typeof x === 'string'));
  res.push('reduce=' + A.reduce.call(o, (a, b) => a + b));
  res.push('reduceRight=' + A.reduceRight.call(o, (a, b) => a + b));
  res.push('indexOf=' + A.indexOf.call(o, undefined));
  res.push('lastIndexOf=' + A.lastIndexOf.call(o, 'c'));
  res.push('flatMap=' + JSON.stringify(A.flatMap.call(o, x => [x])));
  res.push('hasSeen=' + (s.hasCalls.indexOf('1') !== -1));
  return res.join(';');
}

[
  'direct:' + runSuite(p => p),
  'inh:' + runSuite(p => Object.create(p)),
  'nested:' + runSuite(p => new Proxy(Object.create(p), {})),
].join('\n');
"#;

    let expected = [
        r#"direct:filter=["a","c"];map=["a!",null,"c!"];forEach=0:a,2:c;some=false;every=true;reduce=ac;reduceRight=ca;indexOf=-1;lastIndexOf=2;flatMap=["a","c"];hasSeen=true"#,
        r#"inh:filter=["a","c"];map=["a!",null,"c!"];forEach=0:a,2:c;some=false;every=true;reduce=ac;reduceRight=ca;indexOf=-1;lastIndexOf=2;flatMap=["a","c"];hasSeen=true"#,
        r#"nested:filter=["a","c"];map=["a!",null,"c!"];forEach=0:a,2:c;some=false;every=true;reduce=ac;reduceRight=ca;indexOf=-1;lastIndexOf=2;flatMap=["a","c"];hasSeen=true"#,
    ]
    .join("\n");

    run_all_modes(src, &expected);
}

#[test]
fn copy_within_and_array_hole_consult_proto_proxy_has() {
    let src = r#"
var p = new Proxy({}, {
  get(t, k) {
    if (k === '0') return 'P';
    return t[k];
  },
  has(t, k) {
    return k === '0' || k in t;
  }
});
var obj = Object.create(p);
obj.length = 2;
Array.prototype.copyWithin.call(obj, 1, 0, 1);

var arr = new Array(2);
arr[1] = 'A';
Object.setPrototypeOf(arr, p);
var mapped = Array.prototype.map.call(arr, x => x);
JSON.stringify([obj[1], mapped]);
"#;

    run_all_modes(src, r#"["P",["P","A"]]"#);
}
