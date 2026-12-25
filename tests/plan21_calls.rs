//! Plan 21 Item D1 — Unescaped `arguments` escape analysis, frame-arg opcodes
//! (`GetArgCount`, `GetArgIndex`, `CallApplyArgs`), monkey-patch guards, and GC rooting.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{EcmaResult, Realm, VmConfig};

fn eval_str(src: &str) -> EcmaResult<String> {
    let mut realm = Realm::with_config(VmConfig::default())?;
    let val = realm.eval(src)?;
    Ok(realm.format_value(val))
}

#[test]
fn unescaped_arguments_length_index_and_apply() -> EcmaResult<()> {
    let src = r#"
        (function() {
            function add(a, b, c) {
                return (a || 0) + (b || 0) + (c || 0);
            }
            function readArgs() {
                var len = arguments.length;
                var a0 = arguments[0];
                var a1 = arguments[1];
                var oob = arguments[5] === undefined ? 0 : 1000;
                var neg = arguments[-1] === undefined ? 0 : 2000;
                var strIdx = arguments['0'];
                var lenKey = arguments['length'];
                return len * 10 + (a0 || 0) + (a1 || 0) + oob + neg + (strIdx || 0) + lenKey;
            }
            function wrapApply() {
                var local = 1;
                return add.apply(this, arguments) + local;
            }
            function chainA() { return chainB.apply(this, arguments); }
            function chainB() { return add.apply(this, arguments); }
            function useThis(x) { return this.base + x; }
            function forwardThis() { return useThis.apply({ base: 10 }, arguments); }

            var sum = 0;
            for (var i = 0; i < 400; i++) {
                sum += readArgs(i & 7, (i + 1) & 3);
                sum += wrapApply(i & 7, 2, 3);
                sum += chainA(1, i & 3, 2);
                sum += forwardThis(i & 5);
            }
            // Zero-arg and >param_count cases.
            var z = readArgs() + wrapApply() + chainA();
            var many = wrapApply(1, 2, 3, 4, 5, 6, 7, 8, 9, 10);
            return sum + ',' + z + ',' + many;
        })()
    "#;
    let out = eval_str(src)?;
    // Verify exact deterministic value computed manually from formula:
    // readArgs(a, b) = 20 + a + b + a + 2 = 22 + 2a + b
    // wrapApply(a, 2, 3) = a + 5 + 1 = a + 6
    // chainA(1, b, 2) = b + 3
    // forwardThis(c) = 10 + c
    let mut sum: i64 = 0;
    for i in 0..400_i64 {
        sum += 22 + 2 * (i & 7) + ((i + 1) & 3);
        sum += (i & 7) + 6;
        sum += (i & 3) + 3;
        sum += 10 + (i & 5);
    }
    // z: readArgs() = 0 + 0 + 0 + 0 + 0 + 0 + 0 = 0; wrapApply() = 1; chainA() = 0 => 1
    // many: add(1, 2, 3) + 1 = 7
    assert_eq!(out, format!("{sum},1,7"));
    Ok(())
}

#[test]
fn escaped_arguments_still_allocate_object() -> EcmaResult<()> {
    let src = r#"
        (function() {
            function retArgs() { return arguments; }
            function storeVar() { var a = arguments; return a.length + a[0]; }
            function storeArr() { return [arguments][0][1]; }
            function storeObj() { return ({ a: arguments }).a[0]; }
            function passFn(x) { return id(arguments)[0] + x; }
            function id(v) { return v; }
            function captureArrow() { var f = () => arguments[0]; return f(); }
            function withEval() { eval('1'); return arguments[0]; }
            function mutateArgSlot() { arguments[0] = 99; return arguments[0]; }
            function sloppyAlias(a) { a = 42; return arguments[0]; }
            function strictNoAlias(a) { 'use strict'; a = 42; return arguments[0]; }
            function defaultParam(a = 10) { return arguments.length + ',' + arguments[0]; }

            var r = retArgs(7, 8);
            var out = [
                r.length, r[0], r[1],
                storeVar(5, 6),
                storeArr(1, 22),
                storeObj(33),
                passFn(4),
                captureArrow(55),
                withEval(66),
                mutateArgSlot(1),
                sloppyAlias(1),
                strictNoAlias(1),
                defaultParam(),
            ];
            return out.join('|');
        })()
    "#;
    assert_eq!(eval_str(src)?, "2|7|8|7|22|33|8|55|66|99|42|1|0,undefined");
    Ok(())
}

#[test]
fn monkey_patched_apply_is_respected() -> EcmaResult<()> {
    let src = r#"
        (function() {
            function add(a, b) { return a + b; }
            function wrap() { return add.apply(this, arguments); }

            // Warm up fast path first.
            var warm = 0;
            for (var i = 0; i < 200; i++) warm += wrap(1, 2);

            // Own `callee.apply` override.
            add.apply = function(t, args) { return args.length * 100 + args[0] + args[1]; };
            var ownPatched = wrap(3, 4);
            delete add.apply;

            // Global `Function.prototype.apply` override.
            var origApply = Function.prototype.apply;
            Function.prototype.apply = function(t, args) { return args[0] * 1000 + args[1]; };
            var protoPatched = wrap(5, 6);
            Function.prototype.apply = origApply;

            var restored = wrap(7, 8);
            return [warm, ownPatched, protoPatched, restored].join(',');
        })()
    "#;
    assert_eq!(eval_str(src)?, "600,207,5006,15");
    Ok(())
}

#[test]
fn unescaped_apply_arguments_roots_args_across_gc() -> EcmaResult<()> {
    let src = r#"
        (function() {
            function allocPressure() {
                var arr = [];
                for (var j = 0; j < 200; j++) {
                    arr.push({ k: j, s: 'str_' + j });
                }
                return arr.length;
            }
            function target(a, b, c, d) {
                allocPressure();
                return a.v + b.v + c.v + d.v;
            }
            function forward() {
                allocPressure();
                return target.apply(this, arguments);
            }
            var total = 0;
            for (var i = 0; i < 150; i++) {
                total += forward({ v: i }, { v: 1 }, { v: 2 }, { v: 3 });
            }
            return total;
        })()
    "#;
    // sum_{i=0}^{149} (i + 6) = 149*150/2 + 150*6 = 11175 + 900 = 12075
    assert_eq!(eval_str(src)?, "12075");
    Ok(())
}
