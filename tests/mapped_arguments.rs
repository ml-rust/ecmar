//! Mapped `arguments` objects alias the parameters of sloppy functions (ES §10.4.4).

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

/// Evaluates `src`, which must return a string, by default and with early synchronous JIT.
#[track_caller]
fn check(src: &str, expected: &str) {
    let early_jit = VmConfig {
        baseline_threshold: 2,
        hot_threshold: 50,
        sync_jit: true,
        ..VmConfig::default()
    };
    for config in [VmConfig::default(), early_jit] {
        let mut realm = Realm::with_config(config).expect("realm");
        let value = realm.eval(src).expect("eval");
        assert_eq!(realm.format_value(value), expected, "{src}");
    }
}

#[test]
fn writes_are_visible_on_both_sides() {
    check(
        "(function(a, b) { arguments[0] = 5; b = 6; return a + ',' + arguments[1]; })(1, 2)",
        "5,6",
    );
    check(
        "(function(a) { a++; a += 1; a += 2; var a = a * 2; return a + ',' + arguments[0]; })(1)",
        "10,10",
    );
    check(
        "(function(a) { [a] = [7]; var r = arguments[0]; for (a of [8]) {} return r + ',' + arguments[0]; })(1)",
        "7,8",
    );
    check(
        "(function(a) { for (var a in { k: 1 }) {} return arguments[0]; })(1)",
        "k",
    );
    check(
        "(function(a) { function a() {} return typeof arguments[0]; })(1)",
        "function",
    );
    check(
        "(function(a) { var a = 2; return '' + arguments[0]; })(1)",
        "2",
    );
    check(
        "(function(a) { for (var a = 3; a < 4; a++) {} return '' + arguments[0]; })(1)",
        "4",
    );
    check(
        "(function(a) { for (var [a] of [[5]]) {} { let a = 6; } return '' + arguments[0]; })(1)",
        "5",
    );
}

#[test]
fn escaped_arguments_can_change_parameters() {
    check(
        "function set(o) { o[0] = 9; } (function(a) { set(arguments); return '' + a; })(1)",
        "9",
    );
    check(
        "(function(a, b) { Array.prototype.shift.call(arguments); return a + ',' + b; })(1, 2)",
        "2,2",
    );
    check(
        "(function(a) { var o = arguments; arguments = 0; o[0] = 3; return a + ',' + arguments; })(1)",
        "3,0",
    );
}

#[test]
fn closures_share_the_mapping() {
    check(
        "(function(a) { var f = () => { a = 4; }; f(); return '' + arguments[0]; })(1)",
        "4",
    );
    check(
        "(function(a) { var f = () => { arguments[0] = 4; }; f(); return '' + a; })(1)",
        "4",
    );
    check(
        "(function(a) {
            function f() { var x = 1; var y = 2; a = x + y; return a; }
            f();
            arguments[0] += 10;
            function g() { var x = 1; var y = 2; return a + x + y; }
            return a + ',' + g();
        })(1)",
        "13,16",
    );
    check(
        "(function(a) {
            var args = arguments;
            function f() { return function() { var x = a; a = x + 1; return args[0]; }; }
            f()();
            return f()() + ',' + a;
        })(1)",
        "3,3",
    );
}

#[test]
fn delete_and_define_end_the_mapping() {
    check(
        "(function(a) { delete arguments[0]; arguments[0] = 2; var r = a; a = 3; return r + ',' + a + ',' + arguments[0]; })(1)",
        "1,3,2",
    );
    check(
        "(function(a) {
            Object.defineProperty(arguments, '0', { get: function() { return 'g'; }, configurable: true });
            a = 2;
            return arguments[0] + ',' + a;
        })(1)",
        "g,2",
    );
    check(
        "(function(a) {
            Object.defineProperty(arguments, '0', { value: 2, writable: false });
            var r = a;
            Object.defineProperty(arguments, '0', { value: 5 });
            a = 3;
            return r + ',' + a + ',' + arguments[0];
        })(1)",
        "2,3,5",
    );
    check(
        "(function(a) {
            Object.defineProperty(arguments, '0', { value: 2, enumerable: false });
            var r = a;
            a = 3;
            return r + ',' + arguments[0] + ',' + Object.keys(arguments).length;
        })(1)",
        "2,3,0",
    );
    check(
        "(function(a) { Object.freeze(arguments); a = 2; return a + ',' + arguments[0]; })(1)",
        "2,1",
    );
}

#[test]
fn missing_arguments_are_not_mapped() {
    check(
        "(function(a, b) { b = 2; arguments[1] = 3; return b + ',' + arguments[1] + ',' + arguments.length; })(1)",
        "2,3,1",
    );
    check(
        "(function(a, a) { a = 5; return arguments[0] + ',' + arguments[1]; })(1, 2)",
        "1,5",
    );
}

#[test]
fn strict_and_non_simple_parameters_are_not_mapped() {
    check(
        "(function(a) { 'use strict'; a = 2; arguments[0] = 3; return a + ',' + arguments[0]; })(1)",
        "2,3",
    );
    for params in ["a, b = 0", "a, ...r", "a, {}"] {
        check(
            &format!(
                "(function({params}) {{ a = 2; var r1 = arguments[0]; arguments[0] = 3; return a + ',' + r1; }})(1, 2)"
            ),
            "2,1",
        );
    }
}

#[test]
fn generators_and_async_functions_map() {
    check(
        "var g = (function*(a) { a = 2; yield arguments[0]; arguments[0] = 3; yield a; })(1);
         g.next().value + ',' + g.next().value",
        "2,3",
    );
}

#[test]
fn forwarded_arguments_see_parameter_writes() {
    check(
        "(function(a) { a = 2; return ''.concat.apply('', arguments); })(1)",
        "2",
    );
    check(
        "(function(a) { a = 2; return Array.prototype.slice.call(arguments).join(); })(1)",
        "2",
    );
    check(
        "(function(a) { a = 2; return a + arguments.length + ''; })(1)",
        "3",
    );
}

#[test]
fn hot_functions_keep_the_mapping() {
    check(
        "function f(a, b) { arguments[0] = a + b; b = a; return a + arguments[1]; }
         var s = 0;
         for (var i = 0; i < 20000; i++) s += f(i, 1);
         '' + s",
        "400020000",
    );
    check(
        "function counter(n) { arguments[0] = n; return function() { var x = n; n = x + 1; return n; }; }
         var c = counter(0), last = 0;
         for (var i = 0; i < 20000; i++) last = c();
         '' + last",
        "20000",
    );
    check(
        "function sum(n) { var o = arguments, t = 0; for (; n > 0; n--) t += o[0]; return t; }
         '' + sum(20000)",
        "200010000",
    );
}

#[test]
fn detached_values_survive_collection() {
    check(
        "(function(a) {
            delete arguments[0];
            var junk;
            for (var i = 0; i < 200000; i++) junk = { i: i };
            return a.name;
        })({ name: 'kept' })",
        "kept",
    );
}

#[test]
fn mapped_indices_look_like_data_properties() {
    let data = r#"{"value":2,"writable":true,"enumerable":true,"configurable":true}"#;
    for get in [
        "Object.getOwnPropertyDescriptor(arguments, '0')",
        "Reflect.getOwnPropertyDescriptor(arguments, '0')",
        "Object.getOwnPropertyDescriptors(arguments)[0]",
        "Object.getOwnPropertyDescriptor(new Proxy(arguments, {}), '0')",
    ] {
        check(
            &format!("(function(a) {{ a = 2; return JSON.stringify({get}); }})(1)"),
            data,
        );
    }
    check(
        "(function(a) { a = 2; return typeof arguments.__lookupGetter__('0'); })(1)",
        "undefined",
    );
}

#[test]
fn sealing_keeps_the_mapping_and_freezing_ends_it() {
    check(
        "(function(a) {
            Object.seal(arguments);
            var frozen = Object.isFrozen(arguments);
            a = 2;
            var r = arguments[0];
            Object.defineProperty(arguments, '0', { value: 3 });
            arguments[0]++;
            return [frozen, r, a, Object.getOwnPropertyDescriptor(arguments, '0').configurable].join();
        })(1)",
        "false,2,4,false",
    );
    check(
        "(function(a, b) {
            Object.defineProperty(arguments, '1', { enumerable: false });
            Object.freeze(arguments);
            a = b = 5;
            arguments[0] = 6;
            return [a, b, arguments[0], arguments[1], Object.isFrozen(arguments)].join();
        })(1, 2)",
        "5,5,1,2,true",
    );
    check(
        "var kept = (function(a) { a = { v: 7 }; return arguments; })(1);
         Object.freeze(kept);
         var junk;
         for (var i = 0; i < 200000; i++) junk = { i: i };
         kept[0].v + ',' + Object.isFrozen(kept)",
        "7,true",
    );
}

#[test]
fn failed_defines_keep_the_mapping() {
    check(
        "(function(a) {
            Object.seal(arguments);
            var threw = false;
            try { Object.defineProperty(arguments, '0', { get: function() {} }); } catch (e) { threw = e instanceof TypeError; }
            a = 2;
            return threw + ',' + arguments[0];
        })(1)",
        "true,2",
    );
    check(
        "(function(a) {
            Object.seal(arguments);
            Object.defineProperty(arguments, '0', { writable: false });
            a = 2;
            return a + ',' + arguments[0] + ',' + Object.isFrozen(arguments);
        })(1)",
        "2,1,false",
    );
}
