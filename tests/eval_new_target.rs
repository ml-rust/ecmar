//! Nested direct `eval` calls keep what the calling function allows in its code.

#![allow(clippy::panic, clippy::unwrap_used)]

use ecmar::Realm;

fn check(src: &str, expected: &str) {
    let mut realm = Realm::new().unwrap();
    let v = realm.eval(src).unwrap_or_else(|e| panic!("{src}: {e}"));
    assert_eq!(realm.format_value(v), expected, "{src}");
}

#[test]
fn nested_eval_reads_new_target() {
    for code in [
        "eval('new.target')",
        "eval('eval(\"new.target\")')",
        "(() => eval('new.target'))()",
        "eval('(() => new.target)()')",
        "'use strict'; eval('new.target')",
    ] {
        check(
            &format!(
                "function F(s) {{ this.r = eval(s); }}
                 var s = `{code}`, o = {{}};
                 F.call(o, s);
                 [new F(s).r === F, o.r === undefined].join()"
            ),
            "true,true",
        );
        check(
            &format!(
                "class B {{}}
                 class C extends B {{ constructor(s) {{ super(); this.r = eval(s); }} }}
                 class D extends C {{}}
                 new D(`{code}`).r === D"
            ),
            "true",
        );
    }
}

#[test]
fn nested_eval_outside_functions_rejects_new_target() {
    for code in [
        "eval('eval(\"new.target\")')",
        "(() => eval('eval(\"new.target\")'))()",
        "(function () { return (0, eval)('eval(\"new.target\")'); })()",
    ] {
        check(
            &format!("var r; try {{ {code}; }} catch (e) {{ r = e.name; }} r"),
            "SyntaxError",
        );
    }
}

#[test]
fn nested_eval_in_a_field_initializer() {
    check(
        "new class { x = eval('eval(\"new.target\")'); }().x",
        "undefined",
    );
    for field in ["x", "static x", "#p"] {
        for code in [
            "eval('eval(\"arguments\")')",
            "eval('(() => eval(\"arguments\"))()')",
        ] {
            check(
                &format!(
                    "var r; try {{ new class {{ {field} = {code}; }}; }} catch (e) {{ r = e.name; }} r"
                ),
                "SyntaxError",
            );
        }
    }
    check(
        "new class { x = eval('(function () { return eval(\"arguments.length\"); })(1, 2)'); }().x",
        "2",
    );
}
