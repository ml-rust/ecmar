//! Integration tests for Plan 05 item B (`super()` and `super.x` / C1, C2).

use ecmar::{EcmaResult, Realm, VmConfig};

fn run_with_config(source: &str, config: VmConfig) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    let value = realm.eval(source)?;
    Ok(realm.format_value(value))
}

fn modes() -> [(&'static str, VmConfig); 3] {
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
    ]
}

fn assert_all_modes(source: &str, expected: &str) -> EcmaResult<()> {
    for (name, config) in modes() {
        let got = run_with_config(source, config)?;
        assert_eq!(got, expected, "mode={name}");
    }
    Ok(())
}

#[test]
fn sem_mixins_cases() -> EcmaResult<()> {
    let script = r#"
const out = [];
const P = (n, f) => {
  let r;
  try { r = f(); } catch (e) { r = 'throw ' + e.name; }
  out.push(n + '=' + (typeof r === 'string' ? r : JSON.stringify(r)));
};
class A { h() { return 'A'; } static s() { return 'sA'; } }
P('mix1', () => { const M = B => class extends B { h() { return 'M' + super.h(); } }; return new (M(A))().h(); });
P('mix2', () => { const M = B => class extends B { h() { return 'M' + super.h(); } }; return new (M(M(A)))().h(); });
P('mix2 named', () => { const M = B => class Z extends B { h() { return 'M' + super.h(); } }; return new (M(M(A)))().h(); });
P('two mixins', () => { const M = B => class extends B { h() { return 'M' + super.h(); } }, K = B => class extends B { h() { return 'K' + super.h(); } }; return new (K(M(A)))().h(); });
P('two instances', () => { const M = B => class extends B { h() { return 'M' + super.h(); } }; class Z { h() { return 'Z'; } } const x = M(A), y = M(Z); return new x().h() + new y().h() + new x().h(); });
P('mix ctor', () => { const M = B => class extends B { constructor() { super(); this.n = (this.n || 0) + 1; } }; return new (M(M(A)))().n; });
P('mix fields', () => { const M = B => class extends B { x = (super.h ? 1 : 0); }; return new (M(M(A)))().x; });
P('loop classes', () => { let C = A; for (let i = 0; i < 3; i++) { const B = C; C = class extends B { h() { return i + super.h(); } }; } return new C().h(); });
P('loop classes2', () => { let C = A; for (let i = 0; i < 3; i++) { C = class extends C { h() { return i + super.h(); } }; } return new C().h(); });
P('reassigned base', () => { let B = class { h() { return 1; } }; class C extends B { h() { return super.h(); } } B = class { h() { return 2; } }; return new C().h(); });
P('derived chain', () => { class B extends A { h() { return 'B' + super.h(); } } class C extends B { h() { return 'C' + super.h(); } } return new C().h(); });
P('method moved', () => { class B extends A { h() { return super.h(); } } const o = { h: B.prototype.h, __proto__: { h: () => 'no' } }; return o.h(); });
P('ctor super reproto', () => { class B extends A { constructor() { super(); } } Object.setPrototypeOf(B, function () { this.k = 1; }); return new B().k; });
P('d:B captured', () => { const M = (B, n) => class extends B { static nm = n; h() { return n + (B.nm || 'root'); } }; const X = M(A, 1), Y = M(X, 2); return new Y().h() + new X().h(); });
P('d:B.prototype', () => { const M = (B, n) => class extends B { h() { return n + B.prototype.h.call(this); } }; return new (M(M(A, 1), 2))().h(); });
P('d:gpo', () => { const M = (B, n) => class extends B {}; const X = M(A, 1), Y = M(X, 2); return [Object.getPrototypeOf(Y) === X, Object.getPrototypeOf(X) === A, Object.getPrototypeOf(Y.prototype) === X.prototype]; });
P('d:super static', () => { const M = (B, n) => class extends B { static s() { return n + super.s(); } }; return M(M(A, 1), 2).s(); });
P('d:super.h once', () => { const M = (B, n) => class extends B { h() { return n + super.h(); } }; const X = M(A, 1); const Y = M(X, 2); return new X().h(); });
P('d:super.h order', () => { const M = (B, n) => class extends B { h() { return n + super.h(); } }; const X = M(A, 1); const x = new X().h(); const Y = M(X, 2); return x + new X().h() + new Y().h(); });
P('d:computed', () => { const M = (B, n) => class extends B { h() { return n + super['h'](); } }; return new (M(M(A, 1), 2))().h(); });
P('d:arrow in', () => { const M = (B, n) => class extends B { h() { return n + (() => super.h())(); } }; return new (M(M(A, 1), 2))().h(); });
P('d:fnexpr', () => { function M(B, n) { return class extends B { h() { return n + super.h(); } }; } return new (M(M(A, 1), 2))().h(); });
P('d:stmt', () => { function M(B, n) { class Q extends B { h() { return n + super.h(); } } return Q; } return new (M(M(A, 1), 2))().h(); });
P('d:call expr heritage', () => { const id = x => x; const M = (B, n) => class extends id(B) { h() { return n + super.h(); } }; return new (M(M(A, 1), 2))().h(); });
P('d:two-arg ctor', () => { const M = (B, n) => class extends B { constructor() { super(); this.l = (this.l || '') + n; } }; return new (M(M(A, 1), 2))().l; });
out.join('|');
"#;
    let expected = [
        "mix1=MA",
        "mix2=MMA",
        "mix2 named=MMA",
        "two mixins=KMA",
        "two instances=MAMZMA",
        "mix ctor=2",
        "mix fields=1",
        "loop classes=210A",
        "loop classes2=210A",
        "reassigned base=1",
        "derived chain=CBA",
        "method moved=A",
        "ctor super reproto=1",
        "d:B captured=31root",
        "d:B.prototype=21A",
        "d:gpo=[true,true,true]",
        "d:super static=21sA",
        "d:super.h once=1A",
        "d:super.h order=1A1A21A",
        "d:computed=21A",
        "d:arrow in=21A",
        "d:fnexpr=21A",
        "d:stmt=21A",
        "d:call expr heritage=21A",
        "d:two-arg ctor=12",
    ]
    .join("|");
    assert_all_modes(script, &expected)
}

#[test]
fn sem_iter_super_cases() -> EcmaResult<()> {
    let script = r#"
const out = [];
const P = (n, f) => {
  let r;
  try { r = f(); } catch (e) { r = 'throw ' + e.name; }
  out.push(n + '=' + (typeof r === 'string' ? r : JSON.stringify(r)));
};
const E = f => { try { return String(f()); } catch (e) { return e.name; } };
P('super 1', () => { class A { m() { return 1; } } class B extends A { m() { return super.m(); } } const b = new B(); b.m(); Object.setPrototypeOf(B.prototype, { m: () => 3 }); return b.m(); });
P('super 1b', () => { class A { m() { return 1; } } class B extends A { m() { return super.m(); } } Object.setPrototypeOf(B.prototype, { m: () => 3 }); return new B().m(); });
P('super missing', () => { class A {} class B extends A { get p() { return super.zz; } } return String(new B().p); });
P('super after setproto null', () => { class A {} class B extends A { p() { return super.zz; } } Object.setPrototypeOf(B.prototype, null); const o = Object.create(B.prototype); return E(() => o.p()); });
P('super static', () => { class A { static f() { return 1; } } class B extends A { static f() { return super.f(); } } B.f(); Object.setPrototypeOf(B, { f: () => 3 }); return B.f(); });
P('super ctor reproto', () => { class A { constructor() { this.k = 'A'; } } class B extends A { constructor() { super(); } } new B(); Object.setPrototypeOf(B, class C { constructor() { this.k = 'C'; } }); return new B().k; });
P('super set', () => { class A {} class B extends A { s() { super.q = 1; } } const o = { set q(v) { this.got = v; } }; Object.setPrototypeOf(B.prototype, o); const b = new B(); b.s(); return b; });
out.join('|');
"#;
    let expected = [
        "super 1=3",
        "super 1b=3",
        "super missing=undefined",
        "super after setproto null=TypeError",
        "super static=3",
        "super ctor reproto=C",
        "super set={\"got\":1}",
    ]
    .join("|");
    assert_all_modes(script, &expected)
}

#[test]
fn super_arrow_eval_spread_and_mixins() -> EcmaResult<()> {
    let script = r#"
const out = [];
class Base {
  constructor(...xs) { this.xs = xs; }
  h() { return 'A'; }
}
class ArrowCtor extends Base {
  constructor(a, b) {
    const go = () => (() => super(a, b))();
    go();
    this.ok = true;
  }
}
const ac = new ArrowCtor(1, 2);
out.push(ac.xs.join(',') + ':' + ac.ok);

class EvalCtor extends Base {
  constructor() {
    eval('super(3, 4)');
    this.ev = true;
  }
}
const ec = new EvalCtor();
out.push(ec.xs.join(',') + ':' + ec.ev);

class ArrowEvalCtor extends Base {
  constructor() {
    const go = () => eval('super(5, 9)');
    go();
  }
}
out.push(new ArrowEvalCtor().xs.join(','));

class SpreadCtor extends Base {
  constructor(...args) {
    super(...args);
  }
}
out.push(new SpreadCtor('x', 'y', 'z').xs.join(','));

const M = B => class extends B {
  constructor() {
    super();
    this.depth = (this.depth || 0) + 1;
  }
  h() { return 'M' + super.h(); }
};
const m3 = new (M(M(M(Base))))();
out.push(m3.depth + ':' + m3.h());

out.join('|');
"#;
    assert_all_modes(script, "1,2:true|3,4:true|5,9|x,y,z|3:MMMA")
}

#[test]
fn super_extends_null_proxy_bound_and_object_literal() -> EcmaResult<()> {
    let script = r#"
const out = [];

class NullSuper extends null {
  constructor() { super(); }
}
try {
  new NullSuper();
  out.push('no-throw');
} catch (e) {
  out.push(e.name);
}

class NullRet extends null {
  constructor() { return Object.create(new.target.prototype); }
}
out.push(Object.getPrototypeOf(new NullRet()) === NullRet.prototype);

class Base {
  constructor(a, b) { this.sum = a + b; }
}
const log = [];
const P = new Proxy(Base, {
  construct(target, args, newTarget) {
    log.push(newTarget.name + ':' + args.join(','));
    return Reflect.construct(target, args, newTarget);
  },
});
class SubProxy extends P {
  constructor(x) { super(x, 10); }
}
out.push(new SubProxy(5).sum + ':' + log.join(';'));

const Bound = Base.bind(null, 20);
class SubBound extends Base {
  constructor(y) { super(y); }
}
Object.setPrototypeOf(SubBound, Bound);
out.push(new SubBound(7).sum);

class SubReprotoNull extends Base {
  constructor() { super(); }
}
Object.setPrototypeOf(SubReprotoNull, null);
try {
  new SubReprotoNull();
  out.push('no-throw-null');
} catch (e) {
  out.push(e.name);
}

const p1 = { m() { return 'p1'; } };
const p2 = { m() { return 'p2'; } };
const obj = {
  m() { return 'o>' + super.m(); },
};
Object.setPrototypeOf(obj, p1);
const r1 = obj.m();
Object.setPrototypeOf(obj, p2);
const r2 = obj.m();
out.push(r1 + ',' + r2);

out.join('|');
"#;
    assert_all_modes(
        script,
        "TypeError|true|15:SubProxy:5,10|27|TypeError|o>p1,o>p2",
    )
}

#[test]
fn super_ignores_replaced_object_and_reflect_globals() -> EcmaResult<()> {
    let script = r#"
class A {
  m() { return 'A'; }
  static f() { return 'sA'; }
}
class B extends A {
  m() { return 'B>' + super.m(); }
  setQ(v) { super.q = v; }
  static f() { return 'sB>' + super.f(); }
}
const b = new B();
const r0 = b.m() + ',' + B.f();

const origGpo = Object.getPrototypeOf;
const origSetProto = Object.setPrototypeOf;
Object.getPrototypeOf = () => { throw new Error('hijacked gpo'); };
Reflect.get = () => { throw new Error('hijacked Reflect.get'); };
Reflect.set = () => { throw new Error('hijacked Reflect.set'); };

origSetProto(B.prototype, {
  m() { return 'A2'; },
  set q(v) { this.qval = v; },
});
origSetProto(B, {
  f() { return 'sA2'; },
});

const r1 = b.m() + ',' + B.f();
b.setQ(42);
const r2 = String(b.qval);

Object.getPrototypeOf = origGpo;
r0 + '|' + r1 + '|' + r2;
"#;
    assert_all_modes(script, "B>A,sB>sA|B>A2,sB>sA2|42")
}
