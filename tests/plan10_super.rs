//! Integration tests for Plan 10 item B (`super(...)`, direct derived construction, and invalidation).

use ecmar::{EcmaError, EcmaResult, Realm, VmConfig};

fn run_with_config(source: &str, config: VmConfig) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    let value = realm.eval(source)?;
    Ok(realm.format_value(value))
}

fn modes() -> [(&'static str, VmConfig); 4] {
    [
        (
            "hot_50",
            VmConfig {
                hot_threshold: 50,
                ..VmConfig::default()
            },
        ),
        (
            "hot_50_sync",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
        (
            "nojit",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
        ),
        (
            "nobase_sync_hot_50",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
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
            return Err(EcmaError::TypeError(format!(
                "mode {mode}: expected {expected:?}, got {got:?}"
            )));
        }
    }
    Ok(())
}

#[test]
fn derived_two_and_three_level_with_new_target() -> EcmaResult<()> {
    let script = r#"
        class A {
            constructor(x, y) {
                this.x = x;
                this.y = y;
            }
        }
        class B extends A {
            constructor(x) {
                super(x, 1);
                this.z = x + 2;
            }
        }
        class C extends B {
            constructor(x) {
                super(x);
                this.w = new.target === C;
            }
        }
        let sum = 0;
        let protoOk = 0;
        for (let i = 0; i < 400; i++) {
            const b = new B(i);
            const c = new C(i);
            sum += b.x + b.y + b.z + c.x + c.z;
            if ((b instanceof A) && (b instanceof B) && (c instanceof C) && c.w) protoOk++;
        }
        sum + "," + protoOk
    "#;
    assert_all_modes(script, "321200,400")
}

#[test]
fn reflect_construct_other_target() -> EcmaResult<()> {
    let script = r#"
        class Base {
            constructor(x) {
                this.x = x;
            }
        }
        class Derived extends Base {
            constructor(x) {
                super(x);
                this.y = x * 2;
            }
        }
        function OtherTarget() {}
        OtherTarget.prototype.tag = 7;
        let sum = 0;
        let protoOk = 0;
        for (let i = 0; i < 300; i++) {
            const d = Reflect.construct(Derived, [i], OtherTarget);
            sum += d.x + d.y + d.tag;
            if (Object.getPrototypeOf(d) === OtherTarget.prototype) protoOk++;
        }
        sum + "," + protoOk
    "#;
    assert_all_modes(script, "136650,300")
}

#[test]
fn this_before_super_throws_reference_error() -> EcmaResult<()> {
    let script = r#"
        class Base {
            constructor(x) { this.x = x; }
        }
        class Bad extends Base {
            constructor(flag) {
                if (flag) {
                    const _ = this.x;
                }
                super(1);
            }
        }
        class NoSuper extends Base {
            constructor(flag) {
                if (flag) return;
                super(1);
            }
        }
        let errs = 0;
        for (let i = 0; i < 200; i++) {
            if (i < 150) {
                const ok1 = new Bad(false);
                const ok2 = new NoSuper(false);
                if (ok1.x !== 1 || ok2.x !== 1) throw new Error("unexpected");
            } else {
                try { new Bad(true); } catch (e) { if (e instanceof ReferenceError) errs++; }
                try { new NoSuper(true); } catch (e) { if (e instanceof ReferenceError) errs++; }
            }
        }
        errs
    "#;
    assert_all_modes(script, "100")
}

#[test]
fn class_fields_and_private_getter_after_super() -> EcmaResult<()> {
    let script = r#"
        class Base {
            constructor(v) {
                this.base = v;
            }
        }
        class Sub extends Base {
            a = 1;
            b = this.base + 2;
            #c = 3;
            get c() { return this.#c; }
            constructor(v) {
                super(v);
                this.d = this.a + this.b + this.c;
            }
        }
        let sum = 0;
        for (let i = 0; i < 300; i++) {
            const s = new Sub(i);
            sum += s.d + s.c;
        }
        sum
    "#;
    assert_all_modes(script, "47550")
}

#[test]
fn changed_parent_constructor_before_and_mid_loop() -> EcmaResult<()> {
    let script = r#"
        class Base1 {
            constructor(x) { this.v = x + 1; }
        }
        class Base2 {
            constructor(x) { this.v = x + 100; }
        }
        class Sub extends Base1 {
            constructor(x) {
                super(x);
                this.out = this.v * 2;
            }
        }
        let sum = 0;
        for (let i = 0; i < 300; i++) {
            if (i === 150) {
                Object.setPrototypeOf(Sub, Base2);
            }
            sum += new Sub(i).out;
        }
        sum
    "#;
    assert_all_modes(script, "120000")
}

#[test]
fn parent_returning_object_override() -> EcmaResult<()> {
    let script = r#"
        class Base {
            constructor(x) {
                if (x >= 150) return { custom: true, x: x + 10 };
                this.x = x;
            }
        }
        class Sub extends Base {
            constructor(x) {
                super(x);
                this.y = this.x + 1;
            }
        }
        let sum = 0;
        let customCount = 0;
        for (let i = 0; i < 300; i++) {
            const s = new Sub(i);
            sum += s.y;
            if (s.custom) customCount++;
        }
        sum + "," + customCount
    "#;
    assert_all_modes(script, "46650,150")
}

#[test]
fn subclass_of_builtins() -> EcmaResult<()> {
    let script = r#"
        class MyArray extends Array {
            constructor(a, b) {
                super(a, b);
                this.tag = "arr";
            }
        }
        class MyMap extends Map {
            constructor(entries) {
                super(entries);
                this.tag = "map";
            }
        }
        class MyError extends Error {
            constructor(msg) {
                super(msg);
                this.code = 42;
            }
        }
        let ok = 0;
        for (let i = 0; i < 200; i++) {
            const a = new MyArray(i, i + 1);
            const m = new MyMap([["k", i]]);
            const e = new MyError("boom");
            if (
                Array.isArray(a) &&
                a instanceof MyArray &&
                a.length === 2 &&
                a[0] === i &&
                a.tag === "arr" &&
                m instanceof MyMap &&
                m.get("k") === i &&
                m.tag === "map" &&
                e instanceof MyError &&
                e instanceof Error &&
                e.message === "boom" &&
                e.code === 42
            ) {
                ok++;
            }
        }
        ok
    "#;
    assert_all_modes(script, "200")
}

#[test]
fn arrow_calling_super_inside_derived_constructor() -> EcmaResult<()> {
    let script = r#"
        class Base {
            constructor(x) {
                this.x = x;
            }
        }
        class Sub extends Base {
            constructor(x) {
                const init = () => super(x);
                init();
                this.y = this.x + 5;
            }
        }
        let sum = 0;
        for (let i = 0; i < 200; i++) {
            sum += new Sub(i).y;
        }
        sum
    "#;
    assert_all_modes(script, "20900")
}

#[cfg(feature = "jit")]
#[test]
fn super_fast_path_low_slow_entries() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        hot_threshold: 50,
        sync_jit: true,
        ..VmConfig::default()
    })?;
    realm.eval(
        r#"
class Base {
  constructor(x) {
    this.x = x;
  }
}
class Derived extends Base {
  constructor(x) {
    super(x);
    this.y = x + 1;
  }
}
function run(n) {
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const d = new Derived(i);
    sum += d.x + d.y;
  }
  return sum;
}
for (let w = 0; w < 100; w++) {
  run(20);
}
"#,
    )?;
    let before = realm.stats();
    let out = realm.eval("run(2000)")?;
    let after = realm.stats();
    let construct_delta = after
        .jit_slow_construct
        .saturating_sub(before.jit_slow_construct);
    let super_delta = after
        .jit_slow_super_call
        .saturating_sub(before.jit_slow_super_call);
    assert_eq!(realm.format_value(out), "4000000");
    assert!(
        construct_delta < 20,
        "expected < 20 slow construct entries (< 1% of 2000), got {construct_delta}"
    );
    assert!(
        super_delta < 20,
        "expected < 20 slow super_call entries (< 1% of 2000), got {super_delta}"
    );
    Ok(())
}
