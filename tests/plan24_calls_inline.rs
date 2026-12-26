//! Plan 24 Item C — Inlined getters, setters, private fields/methods, nested calls,
//! `super.method()` polymorphism, deopt safety, and stack-trace preservation.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{EcmaResult, Realm, VmConfig};

fn eval_with_configs(src: &str) -> EcmaResult<String> {
    let configs = [
        (
            "nojit",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
        (
            "base",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: 10,
                jit_loop_free_threshold: u32::MAX,
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "sync",
            VmConfig {
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        ("default", VmConfig::default()),
    ];

    let mut expected: Option<String> = None;
    for (name, cfg) in configs {
        let mut realm = Realm::with_config(cfg)?;
        let val = realm.eval(src)?;
        let formatted = realm.format_value(val);
        match &expected {
            None => expected = Some(formatted),
            Some(exp) => assert_eq!(&formatted, exp, "mismatch in config {name}"),
        }
    }
    Ok(expected.unwrap_or_default())
}

#[test]
fn class_operations_inline_correctness() -> EcmaResult<()> {
    let src = r#"
(function() {
  class A {
    #s = 1;
    #h = 0;
    p = 1;
    constructor(s) { this.#s = s; }
    get size() { return this.#s; }
    set size(v) { this.#s = v > 100 ? 1 : v; }
    #t() { this.#h++; }
    t2() { this.p++; }
    rd() { return this.#s; }
    wr() { this.#h = this.#h + 1; }
    callp() { this.#t(); return 1; }
    callq() { this.t2(); return 1; }
    area() { return this.#s; }
    getH() { return this.#h; }
  }
  class B extends A { area() { return super.area() + 1; } }
  class C extends A { area() { return super.area() + 2; } }
  class D extends B { #f = 6; area() { return super.area() + this.#f; } }

  var a = [], b = [], d = [];
  for (var i = 0; i < 60; i++) {
    a.push(new A(i % 50));
    b.push(new B(i % 50));
    d.push(i % 3 === 0 ? new B(i % 50) : i % 3 === 1 ? new C(i % 50) : new D(i % 50));
  }

  var N = 80;
  var sField = 0, sRd = 0, sGet = 0, sCallp = 0, sCallq = 0, sSup1 = 0, sSup3 = 0;
  for (var r = 0; r < N; r++) {
    for (var j = 0; j < 60; j++) {
      sField = (sField + a[j].p) | 0;
      sRd = (sRd + a[j].rd()) | 0;
      a[j].wr();
      sCallp = (sCallp + a[j].callp()) | 0;
      sCallq = (sCallq + a[j].callq()) | 0;
      sGet = (sGet + a[j].size) | 0;
      a[j].size = (j + r) & 127;
      var x = d[j];
      x.size = x.size + 1;
      sSup1 = (sSup1 + b[j].area()) | 0;
      sSup3 = (sSup3 + d[j].area()) | 0;
    }
  }
  var hSum = 0, pSum = 0, dSum = 0;
  for (var k = 0; k < 60; k++) {
    hSum = (hSum + a[k].getH()) | 0;
    pSum = (pSum + a[k].p) | 0;
    dSum = (dSum + d[k].size) | 0;
  }
  return [sField, sRd, sGet, sCallp, sCallq, sSup1, sSup3, hSum, pSum, dSum].join(',');
})()
"#;
    let out = eval_with_configs(src)?;
    assert!(!out.is_empty());
    Ok(())
}

#[test]
fn inlined_getter_setter_method_super_deopt_mid_loop() -> EcmaResult<()> {
    let src = r#"
(function() {
  class Base {
    #v = 0;
    p = 1;
    constructor(v) { this.#v = v; }
    get val() { return this.#v; }
    set val(x) { this.#v = x > 100 ? 1 : x; }
    area() { return this.#v; }
    #bump() { this.#v++; }
    callBump() { this.#bump(); return this.#v; }
  }
  class Sub extends Base {
    area() { return super.area() + 10; }
  }

  var objs = [];
  for (var i = 0; i < 16; i++) {
    objs.push(i % 2 === 0 ? new Base(i) : new Sub(i));
  }

  var sum = 0;
  for (var r = 0; r < 800; r++) {
    if (r === 500) {
      // Trigger shape transition and prototype mutation mid-loop.
      objs[0].extra = 42;
      Base.prototype.area = function() { return this.val + 1000; };
    }
    for (var j = 0; j < objs.length; j++) {
      var o = objs[j];
      o.val = o.val + 1;
      sum = (sum + o.area() + o.callBump()) | 0;
    }
  }
  return sum;
})()
"#;
    let out = eval_with_configs(src)?;
    assert!(out.parse::<i64>().is_ok());
    Ok(())
}

#[test]
fn inlined_throw_preserves_error_and_stack() -> EcmaResult<()> {
    let src = r#"
(function() {
  class A {
    #s = 0;
    constructor(s) { this.#s = s; }
    get size() {
      if (this.#s < 0) throw new RangeError('neg');
      return this.#s;
    }
    set size(v) {
      if (v === 999) throw new RangeError('badset');
      this.#s = v > 100 ? 1 : v;
    }
    area() { return this.size; }
  }
  class B extends A {
    area() { return super.area() + 1; }
  }
  var ok = new B(5);
  var bad = new B(-1);
  var s = 0;
  for (var i = 0; i < 500; i++) {
    s += ok.area();
    ok.size = i & 63;
  }
  var e1 = '', e2 = '';
  try {
    bad.area();
  } catch (e) {
    e1 = e.name + ':' + e.message + ':' + (typeof e.stack === 'string' && e.stack.length > 0);
  }
  try {
    ok.size = 999;
  } catch (e) {
    e2 = e.name + ':' + e.message + ':' + (typeof e.stack === 'string' && e.stack.length > 0);
  }
  return s + '|' + e1 + '|' + e2;
})()
"#;
    let out = eval_with_configs(src)?;
    assert!(out.contains("RangeError:neg:true"), "got {out}");
    assert!(out.contains("RangeError:badset:true"), "got {out}");
    Ok(())
}
