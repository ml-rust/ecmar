//! Regression tests for optimizing JIT correctness across all execution modes:
//! - Closure-capturing callbacks and nested callbacks across all 8 array HOFs.
//! - Prototype replacement and same-prototype different-closure methods.
//! - Mid-callback deopt and side-effect non-reexecution (`+=`, `= +`, `o.n +=`,
//!   `this.#n +=`, `c++`).
//! - `JSON.stringify` of TypedArrays (plain, nested, extra property, replacer,
//!   and `BigInt64Array` throwing `TypeError`).

use ecmar::{EcmaResult, Realm, VmConfig};

#[cfg(feature = "jit")]
static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(feature = "jit")]
struct NoOptGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
    prev: Option<std::ffi::OsString>,
}

#[cfg(feature = "jit")]
impl NoOptGuard {
    fn enter(enable_noopt: bool) -> Self {
        let lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = std::env::var_os("NOOPT");
        // SAFETY: serialized by ENV_LOCK within this integration test binary.
        unsafe {
            if enable_noopt {
                std::env::set_var("NOOPT", "1");
            } else {
                std::env::remove_var("NOOPT");
            }
        }
        Self { _lock: lock, prev }
    }
}

#[cfg(feature = "jit")]
impl Drop for NoOptGuard {
    fn drop(&mut self) {
        // SAFETY: serialized by ENV_LOCK held until `_lock` drops after this method.
        unsafe {
            match self.prev.take() {
                Some(v) => std::env::set_var("NOOPT", v),
                None => std::env::remove_var("NOOPT"),
            }
        }
    }
}

struct Mode {
    name: &'static str,
    cfg: VmConfig,
    #[cfg(feature = "jit")]
    noopt_env: bool,
}

fn modes() -> Vec<Mode> {
    #[allow(unused_mut)]
    let mut out = vec![Mode {
        name: "nojit",
        cfg: VmConfig {
            hot_threshold: u32::MAX,
            baseline_threshold: u32::MAX,
            jit_loop_free_threshold: u32::MAX,
            max_jit_code_bytes: 0,
            ..VmConfig::default()
        },
        #[cfg(feature = "jit")]
        noopt_env: false,
    }];
    #[cfg(feature = "jit")]
    {
        out.push(Mode {
            name: "noopt",
            cfg: VmConfig {
                sync_jit: true,
                ..VmConfig::default()
            },
            noopt_env: true,
        });
        out.push(Mode {
            name: "default",
            cfg: VmConfig::default(),
            noopt_env: false,
        });
        out.push(Mode {
            name: "sync",
            cfg: VmConfig {
                sync_jit: true,
                ..VmConfig::default()
            },
            noopt_env: false,
        });
        out.push(Mode {
            name: "nobase_sync",
            cfg: VmConfig {
                sync_jit: true,
                baseline_threshold: u32::MAX,
                ..VmConfig::default()
            },
            noopt_env: false,
        });
        out.push(Mode {
            name: "nobase_hot8_sync",
            cfg: VmConfig {
                sync_jit: true,
                baseline_threshold: u32::MAX,
                hot_threshold: 8,
                ..VmConfig::default()
            },
            noopt_env: false,
        });
    }
    out
}

fn eval_captured(mode: Mode, script: &str) -> EcmaResult<String> {
    #[cfg(feature = "jit")]
    let _guard = NoOptGuard::enter(mode.noopt_env);
    let wrapped = format!(
        "var __plan35_out = [];\n\
         var console = {{ log: function () {{\n\
             var parts = [];\n\
             for (var i = 0; i < arguments.length; i++) parts.push(String(arguments[i]));\n\
             __plan35_out.push(parts.join(' '));\n\
         }} }};\n\
         {script}\n\
         __plan35_out.join('\\n');"
    );
    let mut realm = Realm::with_config(mode.cfg)?;
    let val = realm.eval(&wrapped)?;
    Ok(realm.format_value(val))
}

fn assert_parity(name: &str, script: &str) -> EcmaResult<String> {
    let mut iter = modes().into_iter();
    let Some(interp) = iter.next() else {
        return Ok(String::new());
    };
    let interp_out = eval_captured(interp, script)?;
    for mode in iter {
        let mode_name = mode.name;
        let out = eval_captured(mode, script)?;
        assert_eq!(
            out, interp_out,
            "case={name} mode={mode_name} diverged from nojit"
        );
    }
    Ok(interp_out)
}

#[test]
fn closure_capturing_callbacks_all_hofs_parity() -> EcmaResult<()> {
    let script = r##"
function capForEach(a) {
    const L = [];
    a.forEach(v => L.push(() => v));
    return L.map(f => f()).join(',');
}
function capMap(a) {
    return a.map(v => () => v).map(f => f()).join(',');
}
function capFilter(a) {
    const L = [];
    a.filter(v => { L.push(() => v); return v !== 2; });
    return L.map(f => f()).join(',');
}
function capReduce(a) {
    const L = [];
    const acc = a.reduce((s, v) => { L.push(() => v); return s + v; }, '');
    return L.map(f => f()).join(',') + '|' + acc;
}
function capSome(a) {
    const L = [];
    a.some(v => { L.push(() => v); return false; });
    return L.map(f => f()).join(',');
}
function capEvery(a) {
    const L = [];
    a.every(v => { L.push(() => v); return true; });
    return L.map(f => f()).join(',');
}
function capFind(a) {
    const L = [];
    a.find(v => { L.push(() => v); return false; });
    return L.map(f => f()).join(',');
}
function capFindIndex(a) {
    const L = [];
    a.findIndex(v => { L.push(() => v); return false; });
    return L.map(f => f()).join(',');
}
function nestedMap(a, b) {
    return a.map(v => b.map(w => () => v + w))
        .map(row => row.map(f => f()).join(','))
        .join(';');
}

const a1 = [1, 2, 3];
const a2 = ['a', 2.5];
const b1 = [10, 20];
const b2 = [1, 2];

for (let i = 0; i < 400; i++) {
    capForEach(a1);
    capMap(a1);
    capFilter(a1);
    capReduce(a1);
    capSome(a1);
    capEvery(a1);
    capFind(a1);
    capFindIndex(a1);
    nestedMap(a1, b1);
}

console.log([
    capForEach(a1), capForEach(a2),
    capMap(a1), capMap(a2),
    capFilter(a1), capFilter(a2),
    capReduce(a1), capReduce(a2),
    capSome(a1), capSome(a2),
    capEvery(a1), capEvery(a2),
    capFind(a1), capFind(a2),
    capFindIndex(a1), capFindIndex(a2),
    nestedMap(a1, b1), nestedMap(a2, b2),
].join('\n'));
"##;
    let out = assert_parity("closure_capturing_callbacks_all_hofs", script)?;
    let expected = [
        "1,2,3",
        "a,2.5",
        "1,2,3",
        "a,2.5",
        "1,2,3",
        "a,2.5",
        "1,2,3|123",
        "a,2.5|a2.5",
        "1,2,3",
        "a,2.5",
        "1,2,3",
        "a,2.5",
        "1,2,3",
        "a,2.5",
        "1,2,3",
        "a,2.5",
        "11,21;12,22;13,23",
        "a1,a2;3.5,4.5",
    ]
    .join("\n");
    assert_eq!(out, expected);
    Ok(())
}

#[test]
fn prototype_replacement_same_proto_diff_closure_parity() -> EcmaResult<()> {
    let script = r##"
function mk(k) {
    function N(x) { this.x = x; }
    N.prototype.g = function () { return this.x + k; };
    function run(n) {
        let s = 0;
        for (let i = 0; i < n; i++) {
            const o = new N(i);
            s += o.g();
        }
        return s;
    }
    return { N, run };
}

const B = [mk(1), mk(2), mk(3)];
for (let i = 0; i < 400; i++) {
    B[0].run(10);
    B[1].run(10);
    B[2].run(10);
}

B[1].N.prototype = { g() { return 7; } };
B[2].N.prototype = B[0].N.prototype;

console.log(B[0].run(300), B[1].run(300), B[2].run(300));
"##;
    let out = assert_parity("prototype_replacement_same_proto_diff_closure", script)?;
    assert_eq!(out, "45150 2100 45150");
    Ok(())
}

#[test]
fn mid_callback_deopt_no_side_effect_reexec_parity() -> EcmaResult<()> {
    let script = r##"
function w1(a) {
    let s = 0;
    try {
        a.forEach(v => {
            s += v;
            if (v > 2) throw new Error('q');
        });
    } catch (e) {
        return s;
    }
    return s;
}

function w1b(a) {
    let s = 0;
    a.forEach(v => {
        s += v;
        if (v > 2) s += 1;
    });
    return s;
}

function patAssignAdd(a, kind) {
    let s = 0;
    const cb = v => { s = s + v; if (v > 2) s = s + 1; return s; };
    if (kind === 0) a.forEach(cb);
    else if (kind === 1) a.map(cb);
    else if (kind === 2) a.filter(v => { s = s + v; if (v > 2) s = s + 1; return true; });
    else a.reduce((acc, v) => { s = s + v; if (v > 2) s = s + 1; return acc + v; }, 0);
    return s;
}

function patObjField(a, kind) {
    const o = { n: 0 };
    const cb = v => { o.n += v; if (v > 2) o.n += 1; return o.n; };
    if (kind === 0) a.forEach(cb);
    else if (kind === 1) a.map(cb);
    else if (kind === 2) a.filter(v => { o.n += v; if (v > 2) o.n += 1; return true; });
    else a.reduce((acc, v) => { o.n += v; if (v > 2) o.n += 1; return acc + v; }, 0);
    return o.n;
}

class Acc {
    #n = 0;
    run(a, kind) {
        const cb = v => { this.#n += v; if (v > 2) this.#n += 1; return this.#n; };
        if (kind === 0) a.forEach(cb);
        else if (kind === 1) a.map(cb);
        else if (kind === 2) a.filter(v => { this.#n += v; if (v > 2) this.#n += 1; return true; });
        else a.reduce((acc, v) => { this.#n += v; if (v > 2) this.#n += 1; return acc + v; }, 0);
        return this.#n;
    }
}

function patCounter(a, kind) {
    let c = 0;
    let hits = 0;
    const cb = v => { c++; if (v > 2) hits++; return c; };
    if (kind === 0) a.forEach(cb);
    else if (kind === 1) a.map(cb);
    else if (kind === 2) a.filter(v => { c++; if (v > 2) hits++; return true; });
    else a.reduce((acc, v) => { c++; if (v > 2) hits++; return acc + v; }, 0);
    return c + ':' + hits;
}

for (let i = 0; i < 40000; i++) {
    w1([1, 2]);
    w1b([1, 2, 3]);
}
for (let i = 0; i < 400; i++) {
    for (let k = 0; k < 4; k++) {
        patAssignAdd([1, 2, 3], k);
        patObjField([1, 2, 3], k);
        new Acc().run([1, 2, 3], k);
        patCounter([1, 2, 3], k);
    }
}

const inputs = [[1, 'x', 2], ['a', 'b'], [1, 'x', 'y', 3]];
const out = [];
out.push('w1=' + inputs.map(w1).join(','));
out.push('w1b=' + inputs.map(w1b).join(','));
for (let k = 0; k < 4; k++) {
    out.push('s=' + k + ':' + inputs.map(a => patAssignAdd(a, k)).join(','));
    out.push('o=' + k + ':' + inputs.map(a => patObjField(a, k)).join(','));
    out.push('p=' + k + ':' + inputs.map(a => new Acc().run(a, k)).join(','));
    out.push('c=' + k + ':' + inputs.map(a => patCounter(a, k)).join(','));
}
console.log(out.join('\n'));
"##;
    let out = assert_parity("mid_callback_deopt_no_side_effect_reexec", script)?;
    let expected = [
        "w1=1x2,0ab,1xy3",
        "w1b=1x2,0ab,1xy31",
        "s=0:1x2,0ab,1xy31",
        "o=0:1x2,0ab,1xy31",
        "p=0:1x2,0ab,1xy31",
        "c=0:3:0,2:0,4:1",
        "s=1:1x2,0ab,1xy31",
        "o=1:1x2,0ab,1xy31",
        "p=1:1x2,0ab,1xy31",
        "c=1:3:0,2:0,4:1",
        "s=2:1x2,0ab,1xy31",
        "o=2:1x2,0ab,1xy31",
        "p=2:1x2,0ab,1xy31",
        "c=2:3:0,2:0,4:1",
        "s=3:1x2,0ab,1xy31",
        "o=3:1x2,0ab,1xy31",
        "p=3:1x2,0ab,1xy31",
        "c=3:3:0,2:0,4:1",
    ]
    .join("\n");
    assert_eq!(out, expected);
    Ok(())
}

#[test]
fn json_stringify_typed_arrays_parity() -> EcmaResult<()> {
    let script = r##"
function run() {
    const out = [];
    out.push(JSON.stringify(new Float64Array([1, 2])));
    out.push(JSON.stringify({ a: new Uint8Array(2) }));
    const ta = new Int32Array([10, 20]);
    ta.extra = 9;
    out.push(JSON.stringify(ta));
    out.push(JSON.stringify(new Uint8Array([4, 5, 6]), ["1"]));
    out.push(JSON.stringify(new Uint16Array([2, 3]), (k, v) => (k === '' ? v : v * 10)));
    let errName = 'no-error';
    try {
        JSON.stringify(new BigInt64Array([1n]));
    } catch (e) {
        errName = e.name;
    }
    out.push(errName);
    return out.join('\n');
}
for (let i = 0; i < 400; i++) {
    run();
}
console.log(run());
"##;
    let out = assert_parity("json_stringify_typed_arrays", script)?;
    let expected = [
        r#"{"0":1,"1":2}"#,
        r#"{"a":{"0":0,"1":0}}"#,
        r#"{"0":10,"1":20,"extra":9}"#,
        r#"{"1":5}"#,
        r#"{"0":20,"1":30}"#,
        "TypeError",
    ]
    .join("\n");
    assert_eq!(out, expected);
    Ok(())
}

#[test]
fn sparse_array_length_matches_the_interpreter() -> EcmaResult<()> {
    let script = r##"
function len(a) {
    return a.length;
}
function wrong(a, expected) {
    let n = 0;
    for (let i = 0; i < 2000; i++) {
        if (len(a) !== expected) n++;
    }
    return n;
}
function fill(a) {
    let i = 0;
    for (; i < a.length; i++) a[i] = i;
    return i + ' ' + a.length + ' ' + a[a.length - 1];
}
const written = Array(70000);
written[0] = 1;
const grown = [];
grown.length = 70000;
const far = [];
far[5000000] = 1;
console.log(wrong(Array(70000), 70000));
console.log(wrong(written, 70000));
console.log(wrong(grown, 70000));
console.log(wrong(far, 5000001));
console.log(fill(Array(70000)));
"##;
    let out = assert_parity("sparse_array_length", script)?;
    assert_eq!(out, "0\n0\n0\n0\n70000 70000 69999");
    Ok(())
}
