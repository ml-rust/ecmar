//! Negative/guard regression tests for Plan 39 fast paths across interpreter
//! and JIT tiers:
//! 1. `fn.apply(this, arguments)` (`CallApplyArgs`)
//! 2. `sp(...r)` (`CallSpreadArgs`)
//! 3. Dictionary-mode `Object` `GetIndex` with string key (`cache[id]`)

#![cfg(feature = "jit")]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

#[derive(Clone, Copy, Debug)]
enum Mode {
    Interpreter,
    DefaultJit,
    SyncBaseline,
    SyncTier2,
    NoBaselineTier2,
}

impl Mode {
    const ALL: [Self; 5] = [
        Self::Interpreter,
        Self::DefaultJit,
        Self::SyncBaseline,
        Self::SyncTier2,
        Self::NoBaselineTier2,
    ];
}

fn run_and_capture(mode: Mode, source: &str) -> String {
    let config = match mode {
        Mode::Interpreter => VmConfig::default(),
        Mode::DefaultJit => VmConfig {
            baseline_threshold: 8,
            hot_threshold: 50,
            sync_jit: false,
            ..VmConfig::default()
        },
        Mode::SyncBaseline => VmConfig {
            baseline_threshold: 8,
            hot_threshold: u32::MAX,
            sync_jit: true,
            ..VmConfig::default()
        },
        Mode::SyncTier2 => VmConfig {
            baseline_threshold: 8,
            hot_threshold: 8,
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..VmConfig::default()
        },
        Mode::NoBaselineTier2 => VmConfig {
            baseline_threshold: u32::MAX,
            hot_threshold: 8,
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..VmConfig::default()
        },
    };
    let mut realm = Realm::with_config(config).expect("failed to create realm");
    if matches!(mode, Mode::Interpreter) {
        realm.set_jit_enabled(false);
    }
    realm.eval(source).expect("eval failed");
    realm
        .console_output()
        .iter()
        .map(|entry| entry.message.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

fn assert_matches_expected(mode: Mode, name: &str, actual: &str, expected: &str) {
    if actual != expected {
        let a_lines: Vec<&str> = actual.lines().collect();
        let e_lines: Vec<&str> = expected.lines().collect();
        let mut diff = String::new();
        for i in 0..a_lines.len().max(e_lines.len()) {
            let a = a_lines.get(i).copied().unwrap_or("<missing>");
            let e = e_lines.get(i).copied().unwrap_or("<missing>");
            if a != e {
                diff.push_str(&format!("  line {}: expected {e:?}, got {a:?}\n", i + 1));
            }
        }
        assert_eq!(actual, expected, "[{mode:?}] {name} mismatch:\n{diff}");
    }
}

fn assert_all_modes(name: &str, source: &str, expected: &str) {
    let interp = run_and_capture(Mode::Interpreter, source);
    assert_matches_expected(Mode::Interpreter, name, &interp, expected);
    for mode in Mode::ALL.into_iter().skip(1) {
        let actual = run_and_capture(mode, source);
        assert_matches_expected(mode, name, &actual, expected);
    }
}

const CALL_APPLY_ARGS_JS: &str = r#"var log = (typeof print === 'function') ? print : console.log;
function check(name, fn) {
    var out;
    try {
        out = fn();
        if (typeof out === 'object' && out !== null) {
            out = JSON.stringify(out);
        } else {
            out = String(out);
        }
    } catch (e) {
        out = 'ERR:' + e.name + ':' + e.message;
    }
    log(name + ' ' + out);
}

// 1. Patching Function.prototype.apply after warmup, then restoring
check('patch_proto_apply', function() {
    function add(f, a, b) { return a + b; }
    function ap(fn) { return fn.apply(this, arguments); }
    for (var i = 0; i < 200; i++) ap(add, 2, 3);
    var before = ap(add, 10, 20);
    var orig = Function.prototype.apply;
    Function.prototype.apply = function(thisArg, args) {
        return 'patched:' + args.length + ':' + args[1] + ':' + args[2];
    };
    var patched = ap(add, 10, 20);
    Function.prototype.apply = orig;
    var after = ap(add, 10, 20);
    return [before, patched, after];
});

// 2. Defining own .apply on target function after warmup, then deleting
check('own_apply', function() {
    function ad(f, a, b) { return a + b; }
    function ap(fn) { return fn.apply(this, arguments); }
    for (var i = 0; i < 200; i++) ap(ad, 1, 2);
    var before = ap(ad, 4, 5);
    ad.apply = function(thisArg, args) {
        return 'own:' + args.length + ':' + args[1] + ':' + args[2];
    };
    var withOwn = ap(ad, 4, 5);
    delete ad.apply;
    var after = ap(ad, 4, 5);
    return [before, withOwn, after];
});

// 3. Changing target function's prototype after warmup, then restoring
check('set_proto_apply', function() {
    function ad(f, a, b) { return a * b; }
    function ap(fn) { return fn.apply(this, arguments); }
    for (var i = 0; i < 200; i++) ap(ad, 3, 4);
    var before = ap(ad, 3, 4);
    Object.setPrototypeOf(ad, {
        apply: function(thisArg, args) {
            return 'proto:' + args.length + ':' + args[1] + ':' + args[2];
        }
    });
    var withProto = ap(ad, 3, 4);
    Object.setPrototypeOf(ad, Function.prototype);
    var after = ap(ad, 3, 4);
    return [before, withProto, after];
});

// 4. Polymorphic callee: JS, native Math.max / Array.of, bound, Proxy, non-callable
check('poly_callee', function() {
    function ap(fn) { return fn.apply(this, arguments); }
    function jsFn(f, a, b) { return 'js:' + arguments.length + ':' + (typeof a === 'function' ? 'fn' : a) + ':' + b; }
    for (var i = 0; i < 200; i++) ap(jsFn, 1, 2);
    var rJs = ap(jsFn, 10, 20);
    var rMax = String(ap(Math.max, 3, 7));
    var rArrOf = ap(Array.of, 3, 7);
    var rArrOfSummary = rArrOf.length + ':' + (rArrOf[0] === Array.of) + ':' + rArrOf[1] + ':' + rArrOf[2];
    var bound = jsFn.bind(null, 'b0');
    var rBound = ap(bound, 10, 20);
    var proxy = new Proxy(jsFn, {
        apply: function(target, thisArg, argArray) {
            return 'proxy:' + argArray.length + ':' + argArray[1] + ':' + argArray[2];
        }
    });
    var rProxy = ap(proxy, 10, 20);
    var errNum;
    try { ap(42, 1, 2); errNum = 'noerr'; } catch (e) { errNum = e.name; }
    var errObj;
    try { ap({}, 1, 2); errObj = 'noerr'; } catch (e) { errObj = e.name; }
    var rJsAfter = ap(jsFn, 5, 6);
    return [rJs, rMax, rArrOfSummary, rBound, rProxy, errNum, errObj, rJsAfter];
});

// 5. Fewer params than passed args (locals not clobbered, arguments preserved)
check('fewer_params', function() {
    function callee(f, a) {
        var l1 = 100;
        var l2 = 200;
        var l3 = 300;
        return [a, arguments.length, arguments[2], arguments[3], arguments[4], l1, l2, l3];
    }
    function ap(fn) { return fn.apply(this, arguments); }
    for (var i = 0; i < 200; i++) ap(callee, 10, 20, 30, 40);
    return ap(callee, 11, 22, 33, 44);
});

// 6. More params than passed args (missing params are undefined)
check('more_params', function() {
    function callee(f, a, b, c, d) {
        return [a, b === undefined, c === undefined, d === undefined, arguments.length];
    }
    function ap(fn) { return fn.apply(this, arguments); }
    for (var i = 0; i < 200; i++) ap(callee, 7);
    return ap(callee, 9);
});

// 7. Strict vs sloppy mode `this` handling
check('this_strict_sloppy', function() {
    function sloppy() {
        return this === globalThis ? 'global' : (typeof this === 'object' ? 'boxed:' + this.valueOf() : typeof this);
    }
    function strictFn() {
        'use strict';
        if (this === undefined) return 'undef';
        if (this === null) return 'null';
        return typeof this + ':' + (this && this.tag ? this.tag : String(this));
    }
    function apSloppy(fn) { return fn.apply(this, arguments); }
    function apStrict(fn) { 'use strict'; return fn.apply(this, arguments); }
    for (var i = 0; i < 200; i++) {
        apSloppy.call(null, sloppy);
        apStrict.call(null, strictFn);
    }
    var obj = { tag: 'obj' };
    return [
        apSloppy.call(null, sloppy),
        apSloppy.call(undefined, sloppy),
        apSloppy.call(42, sloppy),
        apSloppy.call(obj, sloppy),
        apStrict.call(null, strictFn),
        apStrict.call(undefined, strictFn),
        apStrict.call(42, strictFn),
        apStrict.call(obj, strictFn)
    ];
});

// 8. Throwing callee propagates error and hot path stays healthy
check('throwing_callee', function() {
    var shouldThrow = false;
    function callee(f, x) {
        if (shouldThrow) throw new RangeError('boom');
        return x * 2;
    }
    function ap(fn) { return fn.apply(this, arguments); }
    for (var i = 0; i < 200; i++) ap(callee, 5);
    var before = ap(callee, 6);
    shouldThrow = true;
    var err;
    try { ap(callee, 6); err = 'noerr'; } catch (e) { err = e.name + ':' + e.message; }
    shouldThrow = false;
    var after = ap(callee, 7);
    return [before, err, after];
});
"#;

const CALL_APPLY_ARGS_EXPECTED: &str = "\
patch_proto_apply [30,\"patched:3:10:20\",30]
own_apply [9,\"own:3:4:5\",9]
set_proto_apply [12,\"proto:3:3:4\",12]
poly_callee [\"js:3:10:20\",\"NaN\",\"3:true:3:7\",\"js:4:fn:10\",\"proxy:3:10:20\",\"TypeError\",\"TypeError\",\"js:3:5:6\"]
fewer_params [11,5,22,33,44,100,200,300]
more_params [9,true,true,true,2]
this_strict_sloppy [\"global\",\"global\",\"boxed:42\",\"boxed:[object Object]\",\"null\",\"undef\",\"number:42\",\"object:obj\"]
throwing_callee [12,\"RangeError:boom\",14]";

const CALL_SPREAD_ARGS_JS: &str = r#"var log = (typeof print === 'function') ? print : console.log;
function check(name, fn) {
    var out;
    try {
        out = fn();
        if (typeof out === 'object' && out !== null) {
            out = JSON.stringify(out);
        } else {
            out = String(out);
        }
    } catch (e) {
        out = 'ERR:' + e.name + ':' + e.message;
    }
    log(name + ' ' + out);
}

// 1. Patching Array.prototype[Symbol.iterator] after warmup, then restoring
check('patch_array_iterator', function() {
    function g(a, b, c) { return [arguments.length, a, b, c]; }
    function sp(...r) { return g(...r); }
    for (var i = 0; i < 200; i++) sp(1, 2, 3);
    var before = sp(1, 2, 3);
    var orig = Array.prototype[Symbol.iterator];
    var origCalls = 0;
    Array.prototype[Symbol.iterator] = function() {
        origCalls++;
        var arr = [90, 91];
        var idx = 0;
        return {
            next: function() {
                if (idx < arr.length) return { value: arr[idx++], done: false };
                return { value: undefined, done: true };
            }
        };
    };
    var patched = sp(1, 2, 3);
    Array.prototype[Symbol.iterator] = orig;
    var after = sp(4, 5, 6);
    return [before, origCalls, patched, after];
});

// 2. Deleting Array.prototype[Symbol.iterator] after warmup -> TypeError, then restore
check('delete_array_iterator', function() {
    function g(a, b) { return a + b; }
    function sp(...r) { return g(...r); }
    for (var i = 0; i < 200; i++) sp(1, 2);
    var before = sp(10, 20);
    var orig = Array.prototype[Symbol.iterator];
    delete Array.prototype[Symbol.iterator];
    var err;
    try {
        sp(10, 20);
        err = 'noerr';
    } catch (e) {
        err = e.name;
    }
    Array.prototype[Symbol.iterator] = orig;
    var after = sp(30, 40);
    return [before, err, after];
});

// 3. Patching %ArrayIteratorPrototype%.next after warmup, then restoring
check('patch_array_iter_next', function() {
    function g() { return [].slice.call(arguments); }
    function sp(...r) { return g(...r); }
    for (var i = 0; i < 200; i++) sp(1, 2);
    var before = sp(1, 2);
    var iterProto = Object.getPrototypeOf([][Symbol.iterator]());
    var origNext = iterProto.next;
    var nextCalls = 0;
    iterProto.next = function() {
        nextCalls++;
        var res = origNext.call(this);
        if (!res.done) return { value: res.value + 100, done: false };
        return res;
    };
    var patched = sp(1, 2);
    iterProto.next = origNext;
    var after = sp(1, 2);
    return [before, nextCalls > 0, patched, after];
});

// 4. Polymorphic callee: JS, native Math.max, bound, Proxy, non-callable
check('poly_callee', function() {
    var target;
    function sp(...r) { return target(...r); }
    function jsFn(a, b, c) { return 'js:' + (a + b + c); }
    target = jsFn;
    for (var i = 0; i < 200; i++) sp(1, 2, 3);
    var rJs = sp(1, 2, 3);
    target = Math.max;
    var rMax = sp(3, 9, 5);
    target = jsFn.bind(null, 10);
    var rBound = sp(2, 3);
    target = new Proxy(jsFn, {
        apply: function(t, thisArg, args) {
            return 'proxy:' + args.join(',');
        }
    });
    var rProxy = sp(4, 5, 6);
    target = 123;
    var errNum;
    try { sp(1, 2); errNum = 'noerr'; } catch (e) { errNum = e.name; }
    target = null;
    var errNull;
    try { sp(1, 2); errNull = 'noerr'; } catch (e) { errNull = e.name; }
    target = jsFn;
    var rJsAfter = sp(7, 8, 9);
    return [rJs, rMax, rBound, rProxy, errNum, errNull, rJsAfter];
});

// 5. Method receiver preservation, shape/method change, throwing getter
check('method_receiver', function() {
    var o = {
        id: 'o',
        g: function(...args) { return this.id + ':' + args.join(','); }
    };
    function sp(...r) { return o.g(...r); }
    for (var i = 0; i < 200; i++) sp(1, 2);
    var before = sp(3, 4);
    // Shape transition
    o.extra1 = 1;
    o.extra2 = 2;
    o.id = 'o2';
    var afterShape = sp(5, 6);
    // Replace method
    o.g = function(...args) { return 'rep:' + this.id + ':' + args.length; };
    var afterReplace = sp(7, 8, 9);
    // Delete method
    delete o.g;
    var errDeleted;
    try { sp(1); errDeleted = 'noerr'; } catch (e) { errDeleted = e.name; }
    // Throwing getter
    Object.defineProperty(o, 'g', {
        get: function() { throw new RangeError('getter_boom'); },
        configurable: true
    });
    var errGetter;
    try { sp(1); errGetter = 'noerr'; } catch (e) { errGetter = e.name + ':' + e.message; }
    // Restore method
    Object.defineProperty(o, 'g', {
        value: function(...args) { return 'restored:' + this.id + ':' + args.join('-'); },
        writable: true,
        configurable: true
    });
    var afterRestore = sp(10, 11);
    return [before, afterShape, afterReplace, errDeleted, errGetter, afterRestore];
});

// 6. Zero args, more args than param_count, fewer args than param_count, recursion, throwing
check('arity_recurse_throw', function() {
    function zeroCallee() { return arguments.length; }
    function spZero(...r) { return zeroCallee(...r); }
    for (var i = 0; i < 200; i++) spZero();
    var rZero = spZero();

    function fewParams(a) {
        var l1 = 11, l2 = 22;
        return [a, arguments.length, arguments[1], arguments[2], l1, l2];
    }
    function spFew(...r) { return fewParams(...r); }
    for (var i = 0; i < 200; i++) spFew(1, 2, 3);
    var rFew = spFew(4, 5, 6);

    function manyParams(a, b, c, d) {
        return [a, b === undefined, c === undefined, d === undefined, arguments.length];
    }
    function spMany(...r) { return manyParams(...r); }
    for (var i = 0; i < 200; i++) spMany(8);
    var rMany = spMany(9);

    function spRec(n, acc) {
        if (n <= 0) return acc;
        var next = [n - 1, acc + n];
        return spRec(...next);
    }
    for (var i = 0; i < 200; i++) spRec(5, 0);
    var rRec = spRec(6, 0);

    var shouldThrow = false;
    function throwCallee(x) {
        if (shouldThrow) throw new URIError('bad');
        return x + 1;
    }
    function spThrow(...r) { return throwCallee(...r); }
    for (var i = 0; i < 200; i++) spThrow(10);
    shouldThrow = true;
    var err;
    try { spThrow(10); err = 'noerr'; } catch (e) { err = e.name + ':' + e.message; }
    shouldThrow = false;
    var rAfter = spThrow(20);

    return [rZero, rFew, rMany, rRec, err, rAfter];
});
"#;

const CALL_SPREAD_ARGS_EXPECTED: &str = "\
patch_array_iterator [[3,1,2,3],1,[2,90,91,null],[3,4,5,6]]
delete_array_iterator [30,\"TypeError\",70]
patch_array_iter_next [[1,2],true,[101,102],[1,2]]
poly_callee [\"js:6\",9,\"js:15\",\"proxy:4,5,6\",\"TypeError\",\"TypeError\",\"js:24\"]
method_receiver [\"o:3,4\",\"o2:5,6\",\"rep:o2:3\",\"TypeError\",\"RangeError:getter_boom\",\"restored:o2:10-11\"]
arity_recurse_throw [0,[4,3,5,6,11,22],[9,true,true,true,1],21,\"URIError:bad\",21]";

const DICT_GET_INDEX_JS: &str = r#"var log = (typeof print === 'function') ? print : console.log;
function check(name, fn) {
    var out;
    try {
        out = fn();
        if (typeof out === 'object' && out !== null) {
            out = JSON.stringify(out);
        } else {
            out = String(out);
        }
    } catch (e) {
        out = 'ERR:' + e.name + ':' + e.message;
    }
    log(name + ' ' + out);
}

function makeDict() {
    var d = {};
    for (var i = 0; i < 500; i++) {
        d['id' + i] = 'v' + i;
    }
    return d;
}

// 1. Missing key, undefined value, deleted key (no proto and with proto)
check('missing_undef_delete', function() {
    var cache = makeDict();
    function getKey(obj, k) { return obj[k]; }
    for (var i = 0; i < 600; i++) getKey(cache, 'id' + (i % 500));
    var rHit = getKey(cache, 'id42');
    var rMissing = getKey(cache, 'nope') === undefined;
    cache.id7 = undefined;
    var rUndefVal = getKey(cache, 'id7') === undefined;
    delete cache.id8;
    var rDeletedNoProto = getKey(cache, 'id8') === undefined;
    Object.setPrototypeOf(cache, { id8: 'proto_val' });
    var rDeletedWithProto = getKey(cache, 'id8');
    Object.setPrototypeOf(cache, Object.prototype);
    var rDeletedAfterRestore = getKey(cache, 'id8') === undefined;
    return [rHit, rMissing, rUndefVal, rDeletedNoProto, rDeletedWithProto, rDeletedAfterRestore];
});

// 2. Own accessor getter, setter-only accessor, inherited property
check('accessors_and_inherited', function() {
    var cache = makeDict();
    function getKey(obj, k) { return obj[k]; }
    for (var i = 0; i < 600; i++) getKey(cache, 'id' + (i % 500));
    Object.defineProperty(cache, 'id9', {
        get: function() { return 'G'; },
        configurable: true
    });
    var rGetter = getKey(cache, 'id9');
    Object.defineProperty(cache, 'id10', {
        set: function() {},
        configurable: true
    });
    var rSetterOnly = getKey(cache, 'id10') === undefined;
    var rInherited = getKey(cache, 'toString') === Object.prototype.toString;
    return [rGetter, rSetterOnly, rInherited];
});

// 3. Non-string keys on the same hot site
check('non_string_keys', function() {
    var cache = makeDict();
    function getKey(obj, k) { return obj[k]; }
    for (var i = 0; i < 600; i++) getKey(cache, 'id' + (i % 500));

    var sym = Symbol('s');
    var symAbsent = Symbol('absent');
    cache[sym] = 'sym_val';
    var rSym = getKey(cache, sym);
    var rSymAbsent = getKey(cache, symAbsent) === undefined;

    var throwKey = {
        toString: function() { throw new RangeError('key_boom'); }
    };
    var rThrowKey;
    try { getKey(cache, throwKey); rThrowKey = 'noerr'; } catch (e) { rThrowKey = e.name + ':' + e.message; }

    var sideEffectCount = 0;
    var seKey = {
        toString: function() { sideEffectCount++; return 'id15'; }
    };
    var rSeVal = getKey(cache, seKey);

    var rIntAbsent = getKey(cache, 0) === undefined;
    cache[0] = 'zero';
    var rIntPresent = getKey(cache, 0);

    var rNullAbsent = getKey(cache, null) === undefined;
    cache['null'] = 'N';
    var rNullPresent = getKey(cache, null);

    var rUndefAbsent = getKey(cache, undefined) === undefined;
    cache['undefined'] = 'U';
    var rUndefPresent = getKey(cache, undefined);

    return [
        rSym, rSymAbsent, rThrowKey,
        rSeVal, sideEffectCount,
        rIntAbsent, rIntPresent,
        rNullAbsent, rNullPresent,
        rUndefAbsent, rUndefPresent
    ];
});

// 4. Non-dict objects on the same hot site
check('non_dict_objects', function() {
    var cache = makeDict();
    function getKey(obj, k) { return obj[k]; }
    for (var i = 0; i < 600; i++) getKey(cache, 'id' + (i % 500));

    var rDict = getKey(cache, 'id1');
    var shapeObj = { id1: 'shape_v1' };
    var rShape = getKey(shapeObj, 'id1');
    var arr = ['a0', 'a1'];
    var rArr = [getKey(arr, '0'), getKey(arr, '1'), getKey(arr, 'length')];
    var proxy = new Proxy({ id1: 'real' }, {
        get: function(target, prop) { return 'proxy:' + String(prop); }
    });
    var rProxy = getKey(proxy, 'id1');
    var gKey = '__plan39_global_probe__';
    globalThis[gKey] = 'glob_val';
    var rGlobal = getKey(globalThis, gKey);
    delete globalThis[gKey];
    var rStr = [getKey('abc', '0'), getKey('abc', 'length')];
    var errNull;
    try { getKey(null, 'id1'); errNull = 'noerr'; } catch (e) { errNull = e.name; }
    var errUndef;
    try { getKey(undefined, 'id1'); errUndef = 'noerr'; } catch (e) { errUndef = e.name; }
    var rDictAfter = getKey(cache, 'id2');
    return [rDict, rShape, rArr, rProxy, rGlobal, rStr, errNull, errUndef, rDictAfter];
});

// 5. Dynamic / non-interned / rope / slice string keys
check('dynamic_rope_slice_keys', function() {
    var cache = makeDict();
    function getKey(obj, k) { return obj[k]; }
    for (var i = 0; i < 600; i++) getKey(cache, 'id' + (i % 500));

    var n = 12;
    var rConcat = getKey(cache, 'id' + n);
    var rConcatExpr = getKey(cache, 'id' + (50 + 6));
    var rSlice1 = getKey(cache, 'xid5'.slice(1));
    var rSlice2 = getKey(cache, 'zzzid499yyy'.slice(3, 8));
    var parts = ['i', 'd', '3', '2', '1'];
    var rope = '';
    for (var j = 0; j < parts.length; j++) rope = rope + parts[j];
    var rRope = getKey(cache, rope);
    return [rConcat, rConcatExpr, rSlice1, rSlice2, rRope];
});

// 6. Hot key redefined data -> getter, overwritten in-place, deleted exposing proto
check('redefine_overwrite_delete_proto', function() {
    var d = {};
    for (var i = 0; i < 80; i++) d['k' + i] = i;
    function getKey(obj, k) { return obj[k]; }
    for (var i = 0; i < 600; i++) getKey(d, 'k' + (i % 80));

    var rBefore = getKey(d, 'k5');
    var hits = 0;
    Object.defineProperty(d, 'k5', {
        get: function() { return ++hits; },
        configurable: true
    });
    var rGet1 = getKey(d, 'k5');
    var rGet2 = getKey(d, 'k5');
    Object.defineProperty(d, 'k5', {
        value: 'back_to_data',
        writable: true,
        enumerable: true,
        configurable: true
    });
    var rBack = getKey(d, 'k5');

    d['k10'] = 'updated10';
    var rUpdated = getKey(d, 'k10');
    var rOther = getKey(d, 'k11');

    var proto = { k20: 'from_custom_proto' };
    Object.setPrototypeOf(d, proto);
    var rOwnBeforeDel = getKey(d, 'k20');
    delete d['k20'];
    var rCustomProto = getKey(d, 'k20');

    Object.prototype.__plan39_dprop__ = 'from_obj_proto';
    d['__plan39_dprop__'] = 'own_shadow';
    var rShadow = getKey(d, '__plan39_dprop__');
    delete d['__plan39_dprop__'];
    Object.setPrototypeOf(d, Object.prototype);
    var rObjProto = getKey(d, '__plan39_dprop__');
    delete Object.prototype.__plan39_dprop__;

    return [rBefore, rGet1, rGet2, hits, rBack, rUpdated, rOther, rOwnBeforeDel, rCustomProto, rShadow, rObjProto];
});

// 7. globalThis forced into dictionary mode (>70 globals) with getters and delete
check('global_dict_getter_delete', function() {
    for (var i = 0; i < 80; i++) {
        globalThis['__p39g_' + i] = i * 2;
    }
    function getKey(obj, k) { return obj[k]; }
    for (var i = 0; i < 600; i++) getKey(globalThis, '__p39g_' + (i % 80));

    var rBefore = getKey(globalThis, '__p39g_5');
    var gHits = 0;
    Object.defineProperty(globalThis, '__p39g_5', {
        get: function() { return 100 + (++gHits); },
        configurable: true
    });
    var rGet1 = getKey(globalThis, '__p39g_5');
    var rGet2 = getKey(globalThis, '__p39g_5');
    globalThis['__p39g_6'] = 'g_updated';
    var rUpdated = getKey(globalThis, '__p39g_6');
    delete globalThis['__p39g_7'];
    var rDeleted = getKey(globalThis, '__p39g_7') === undefined;
    for (var i = 0; i < 80; i++) delete globalThis['__p39g_' + i];
    return [rBefore, rGet1, rGet2, gHits, rUpdated, rDeleted];
});

// 8. Array-index string keys ("0", "12") and >500 keys (multiple resizes + probe chains)
check('array_index_and_resize', function() {
    var d = {};
    for (var i = 0; i < 550; i++) d[String(i)] = 'n' + i;
    function getKey(obj, k) { return obj[k]; }
    for (var i = 0; i < 600; i++) getKey(d, String(i % 550));

    var r0 = getKey(d, '0');
    var r12 = getKey(d, '12');
    var r549 = getKey(d, '549');
    d['0'] = 'n0_new';
    var r0New = getKey(d, '0');
    delete d['12'];
    var r12Del = getKey(d, '12') === undefined;

    for (var i = 550; i < 1100; i++) d['k' + i] = 'x' + i;
    var rOld = getKey(d, '333');
    var rNew = getKey(d, 'k' + 1099);
    var rDyn = getKey(d, 'k' + (700 + 77));
    return [r0, r12, r549, r0New, r12Del, rOld, rNew, rDyn];
});
"#;

const DICT_GET_INDEX_EXPECTED: &str = "\
missing_undef_delete [\"v42\",true,true,true,\"proto_val\",true]
accessors_and_inherited [\"G\",true,true]
non_string_keys [\"sym_val\",true,\"RangeError:key_boom\",\"v15\",1,true,\"zero\",true,\"N\",true,\"U\"]
non_dict_objects [\"v1\",\"shape_v1\",[\"a0\",\"a1\",2],\"proxy:id1\",\"glob_val\",[\"a\",3],\"TypeError\",\"TypeError\",\"v2\"]
dynamic_rope_slice_keys [\"v12\",\"v56\",\"v5\",\"v499\",\"v321\"]
redefine_overwrite_delete_proto [5,1,2,2,\"back_to_data\",\"updated10\",11,20,\"from_custom_proto\",\"own_shadow\",\"from_obj_proto\"]
global_dict_getter_delete [10,101,102,2,\"g_updated\",true]
array_index_and_resize [\"n0\",\"n12\",\"n549\",\"n0_new\",true,\"n333\",\"x1099\",\"x777\"]";

#[test]
fn plan39_call_apply_args_guards() {
    assert_all_modes(
        "call_apply_args_guards",
        CALL_APPLY_ARGS_JS,
        CALL_APPLY_ARGS_EXPECTED,
    );
}

#[test]
fn plan39_call_spread_args_guards() {
    assert_all_modes(
        "call_spread_args_guards",
        CALL_SPREAD_ARGS_JS,
        CALL_SPREAD_ARGS_EXPECTED,
    );
}

#[test]
fn plan39_dict_get_index_guards() {
    assert_all_modes(
        "dict_get_index_guards",
        DICT_GET_INDEX_JS,
        DICT_GET_INDEX_EXPECTED,
    );
}

const FN_PROP_AND_PROXY_GET_JS: &str = r#"var log = (typeof print === 'function') ? print : console.log;
function check(name, fn) {
    var out;
    try {
        out = fn();
        if (typeof out === 'object' && out !== null) {
            out = JSON.stringify(out);
        } else {
            out = String(out);
        }
    } catch (e) {
        out = 'ERR:' + e.name + ':' + e.message;
    }
    log(name + ' ' + out);
}

check('fn_own_props', function() {
    function Foo() {}
    Foo.a = 10;
    Foo.b = 20;
    function readAB(f) { return f.a + f.b; }
    var r1 = 0;
    for (var i = 0; i < 300; i++) r1 = readAB(Foo);
    Foo.a = 100;
    var r2 = readAB(Foo);
    return [r1, r2];
});

check('fn_no_own_props', function() {
    function Bar(x, y) { return x + y; }
    function readMeta(f) { return [f.name, f.length, typeof f.call]; }
    var out;
    for (var i = 0; i < 300; i++) out = readMeta(Bar);
    return out;
});

check('fn_getter', function() {
    function Baz() {}
    Baz.x = 7;
    Object.defineProperty(Baz, 'g', {
        get: function() { return this.x * 2; },
        configurable: true
    });
    function readG(f) { return f.g; }
    var r1 = 0;
    for (var i = 0; i < 300; i++) r1 = readG(Baz);
    Baz.x = 21;
    var r2 = readG(Baz);
    return [r1, r2];
});

check('fn_dict_mode', function() {
    function Big() {}
    for (var i = 0; i < 75; i++) Big['p' + i] = i;
    function readBig(f) { return [f.p0, f.p70, f.p74]; }
    var out;
    for (var j = 0; j < 300; j++) out = readBig(Big);
    return out;
});

check('fn_null_proto', function() {
    function Qux() {}
    Qux.a = 5;
    Object.setPrototypeOf(Qux, null);
    function readQ(f) { return [f.a, f.call === undefined]; }
    var out;
    for (var i = 0; i < 300; i++) out = readQ(Qux);
    return out;
});

check('fn_mixed_obj_and_fn', function() {
    function Fn() {}
    Fn.a = 10;
    Fn.b = 20;
    var obj = { a: 1, b: 2 };
    function readAB(x) { return x.a + x.b; }
    var r1 = 0, r2 = 0;
    for (var i = 0; i < 300; i++) {
        r1 = readAB(Fn);
        r2 = readAB(obj);
    }
    return [r1, r2];
});

check('proxy_get_string_and_symbol', function() {
    var sym = Symbol('s');
    var target = { a: 1, b: 2 };
    target[sym] = 99;
    var p = new Proxy(target, {
        get: function(t, q) { return t[q]; }
    });
    function readAll(x) { return [x.a, x.b, x[sym]]; }
    var out;
    for (var i = 0; i < 300; i++) out = readAll(p);
    return out;
});

check('proxy_get_invariant', function() {
    var target = {};
    Object.defineProperty(target, 'c', {
        value: 42,
        writable: false,
        configurable: false
    });
    var p = new Proxy(target, {
        get: function() { return 43; }
    });
    try {
        return p.c;
    } catch (e) {
        return e.name;
    }
});

check('proxy_get_mutate_target', function() {
    var target = { x: 0 };
    var p = new Proxy(target, {
        get: function(t, q) {
            t[q] = t[q] + 1;
            return t[q];
        }
    });
    function readX(o) { return o.x; }
    var r = 0;
    for (var i = 0; i < 300; i++) r = readX(p);
    return r;
});
"#;

const FN_PROP_AND_PROXY_GET_EXPECTED: &str = "\
fn_own_props [30,120]
fn_no_own_props [\"Bar\",2,\"function\"]
fn_getter [14,42]
fn_dict_mode [0,70,74]
fn_null_proto [5,true]
fn_mixed_obj_and_fn [30,3]
proxy_get_string_and_symbol [1,2,99]
proxy_get_invariant TypeError
proxy_get_mutate_target 300";

const OBJECT_ASSIGN_AND_STRING_BUILTIN_JS: &str = r#"var log = (typeof print === 'function') ? print : console.log;
function check(name, fn) {
    var out;
    try {
        out = fn();
        if (typeof out === 'object' && out !== null) {
            out = JSON.stringify(out);
        } else {
            out = String(out);
        }
    } catch (e) {
        out = 'ERR:' + e.name + ':' + e.message;
    }
    log(name + ' ' + out);
}

check('assign_basic_and_overlap', function() {
    var a = { x: 1, y: 2 };
    var b = { y: 20, z: 30 };
    function run(o1, o2) { return Object.assign({}, o1, o2); }
    var r;
    for (var i = 0; i < 300; i++) r = run(a, b);
    return [r.x, r.y, r.z];
});

check('assign_getter', function() {
    var a = { get x() { return 7; }, y: 2 };
    var b = { get z() { return 9; } };
    function run(o1, o2) { return Object.assign({}, o1, o2); }
    var r;
    for (var i = 0; i < 300; i++) r = run(a, b);
    return [r.x, r.y, r.z];
});

check('assign_proto_setter', function() {
    var fired = 0;
    Object.defineProperty(Object.prototype, '__p39_s', {
        set: function(v) { fired += v; },
        configurable: true
    });
    try {
        var r = Object.assign({}, { __p39_s: 5 }, { __p39_s: 10 });
        return [fired, r.__p39_s === undefined];
    } finally {
        delete Object.prototype.__p39_s;
    }
});

check('assign_frozen_and_non_ext', function() {
    var r1, r2;
    try {
        Object.assign(Object.freeze({ x: 1 }), { y: 2 });
    } catch (e) {
        r1 = e.name;
    }
    try {
        Object.assign(Object.preventExtensions({ x: 1 }), { y: 2 });
    } catch (e) {
        r2 = e.name;
    }
    return [r1, r2];
});

check('assign_null_undef_sources', function() {
    var r1 = Object.assign({}, null, undefined);
    var r2 = Object.assign({ a: 1 }, null, { b: 2 });
    return [Object.keys(r1).length, r2.a, r2.b];
});

check('assign_proxy_source', function() {
    var src = new Proxy({ p: 11, q: 22 }, {
        ownKeys: function(t) { return Object.keys(t); },
        getOwnPropertyDescriptor: function(t, k) {
            return Object.getOwnPropertyDescriptor(t, k);
        },
        get: function(t, k) { return t[k]; }
    });
    var r = Object.assign({}, { a: 1 }, src);
    return [r.a, r.p, r.q];
});

check('assign_symbol_keys', function() {
    var s1 = Symbol('s1');
    var s2 = Symbol('s2');
    var a = {};
    a[s1] = 3;
    var b = {};
    b[s2] = 4;
    var r = Object.assign({}, a, b);
    return [r[s1], r[s2]];
});

check('assign_overwritten', function() {
    var orig = Object.assign;
    function run(a, b) { return Object.assign({}, a, b); }
    for (var i = 0; i < 300; i++) run({ x: 1 }, { y: 2 });
    var r1;
    try {
        Object.assign = function() { return { custom: 99 }; };
        r1 = run({ x: 1 }, { y: 2 }).custom;
    } finally {
        Object.assign = orig;
    }
    var r2 = run({ x: 1 }, { y: 2 }).x;
    return [r1, r2];
});

check('str_lower_ascii_and_unicode', function() {
    function low(s) { return s.toLowerCase(); }
    var a, b, c, d;
    for (var i = 0; i < 300; i++) {
        a = low('DIV');
        b = low('already');
        c = low('\u00c9');
        d = low('\u0130');
    }
    return [a, b, c, d];
});

check('str_lower_lone_surrogate', function() {
    function low(s) { return s.toLowerCase(); }
    var r;
    for (var i = 0; i < 300; i++) r = low('\uD800A');
    return [r.length, r.charCodeAt(0), r.charCodeAt(1)];
});

check('str_lower_non_string_recv', function() {
    return String.prototype.toLowerCase.call(123);
});

check('str_lower_overwritten', function() {
    var orig = String.prototype.toLowerCase;
    function low(s) { return s.toLowerCase(); }
    for (var i = 0; i < 300; i++) low('XYZ');
    var r1;
    try {
        String.prototype.toLowerCase = function() { return 'PATCHED'; };
        r1 = low('ABC');
    } finally {
        String.prototype.toLowerCase = orig;
    }
    var r2 = low('ABC');
    return [r1, r2];
});

check('str_index_of_guards', function() {
    function idx(s, q) { return s.indexOf(q); }
    var r1, r2, r3, r4, r5;
    for (var i = 0; i < 300; i++) {
        r1 = idx(' completed editing ', ' editing ');
        r2 = idx(' completed editing ', 'missing');
        r3 = idx('\u00e9abc', 'b');
        r4 = idx('\uD800A', 'A');
        r5 = idx('abc', '');
    }
    var orig = String.prototype.indexOf;
    var r6;
    try {
        String.prototype.indexOf = function() { return 777; };
        r6 = idx('abc', 'b');
    } finally {
        String.prototype.indexOf = orig;
    }
    var r7 = idx('abc', 'b');
    return [r1, r2, r3, r4, r5, r6, r7];
});
"#;

const OBJECT_ASSIGN_AND_STRING_BUILTIN_EXPECTED: &str = "\
assign_basic_and_overlap [1,20,30]
assign_getter [7,2,9]
assign_proto_setter [15,true]
assign_frozen_and_non_ext [\"TypeError\",\"TypeError\"]
assign_null_undef_sources [0,1,2]
assign_proxy_source [1,11,22]
assign_symbol_keys [3,4]
assign_overwritten [99,1]
str_lower_ascii_and_unicode [\"div\",\"already\",\"\u{00e9}\",\"i\u{0307}\"]
str_lower_lone_surrogate [2,55296,97]
str_lower_non_string_recv 123
str_lower_overwritten [\"PATCHED\",\"abc\"]
str_index_of_guards [10,-1,2,1,0,777,1]";

#[test]
fn plan39_fn_prop_and_proxy_get_guards() {
    assert_all_modes(
        "fn_prop_and_proxy_get_guards",
        FN_PROP_AND_PROXY_GET_JS,
        FN_PROP_AND_PROXY_GET_EXPECTED,
    );
}

#[test]
fn plan39_object_assign_and_string_builtin_guards() {
    assert_all_modes(
        "object_assign_and_string_builtin_guards",
        OBJECT_ASSIGN_AND_STRING_BUILTIN_JS,
        OBJECT_ASSIGN_AND_STRING_BUILTIN_EXPECTED,
    );
}
