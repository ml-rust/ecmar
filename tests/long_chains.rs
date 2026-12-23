//! Chains built by the parser in a loop must not use stack in proportion to their length.

use ecmar::{EcmaError, EcmaResult, Realm};

/// Stack size of a default spawned thread.
const STACK_BYTES: usize = 2 * 1024 * 1024;

fn on_small_stack(test: fn()) {
    let joined = std::thread::Builder::new()
        .stack_size(STACK_BYTES)
        .spawn(test)
        .map(std::thread::JoinHandle::join);
    assert!(matches!(joined, Ok(Ok(()))));
}

fn check(source: &str) {
    let run = || -> EcmaResult<bool> {
        let mut realm = Realm::new()?;
        Ok(realm.eval(source)?.as_bool() == Some(true))
    };
    assert_eq!(run(), Ok(true));
}

#[test]
fn long_method_and_property_chains() {
    on_small_stack(|| {
        let calls = ".inc()".repeat(5000);
        check(&format!(
            "const o = {{ n: 0, inc() {{ this.n++; return this; }} }}; o{calls}.n === 5000;"
        ));
        let reads = ".next".repeat(5000);
        check(&format!(
            "const p = {{ v: 7 }}; p.next = p; p{reads}.v === 7;"
        ));
        // The chain also sits inside a function, which the capture analysis walks.
        check(&format!(
            "function f() {{ const p = {{ v: 3 }}; p.next = p; return () => p{reads}.v; }} f()() === 3;"
        ));
    });
}

#[test]
fn long_mixed_optional_chain() {
    on_small_stack(|| {
        let links = "?.next['next'].self()?.['self']?.()".repeat(1000);
        check(&format!(
            "const p = {{ v: 9, self() {{ return this; }} }}; p.next = p; \
             p{links}.v === 9 && p{links}.missing?.x === undefined;"
        ));
    });
}

#[test]
fn long_binary_chains_keep_order() {
    on_small_stack(|| {
        let sum = vec!["1"; 10_000].join(" + ");
        check(&format!("{sum} === 10000;"));
        let logged: Vec<String> = (0..200).map(|i| format!("t({i})")).collect();
        let chain = logged.join(" + ");
        check(&format!(
            "const seen = []; const t = (i) => {{ seen.push(i); return 1; }}; \
             ({chain}) === 200 && seen.every((v, i) => v === i) && seen.length === 200;"
        ));
        let all = vec!["true"; 5000].join(" && ");
        check(&format!("({all}) === true;"));
    });
}

#[test]
fn nesting_beyond_the_limit_is_a_syntax_error() {
    on_small_stack(|| {
        let source = format!("{}{}", "(".repeat(300), ")".repeat(300));
        let result = Realm::new().and_then(|mut realm| realm.eval(&source));
        assert!(matches!(result, Err(EcmaError::SyntaxError(_))));
    });
}
