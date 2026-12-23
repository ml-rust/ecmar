//! Compiled code reads the length and element pointer cached in an array cell.
//! `push` and `pop` must refresh both, including when the element store moves.

use ecmar::{JsValue, Realm};

const LEN: u32 = 2000;

/// Returns the value `run(LEN)` must compute.
fn expected() -> f64 {
    let n = u64::from(LEN);
    let mut sum = 0;
    for i in 0..n {
        sum += i + i / 2;
    }
    for v in 0..n {
        sum += v + v.saturating_sub(1);
    }
    sum as f64
}

#[test]
fn compiled_push_and_pop_see_the_current_elements() -> Result<(), Box<dyn std::error::Error>> {
    let mut realm = Realm::new()?;
    let source = format!(
        r#"
        function run(n) {{
            const a = [];
            let sum = 0;
            for (let i = 0; i < n; i++) {{
                a.push(i);
                sum += a[a.length - 1] + a[0] + a[i >> 1];
            }}
            while (a.length > 0) {{
                sum += a.pop();
                if (a.length > 0) sum += a[a.length - 1];
            }}
            return sum + a.length;
        }}
        let result = 0;
        for (let k = 0; k < 100; k++) result = run({LEN});
        result;
        "#
    );
    let result: JsValue = realm.eval(&source)?;
    assert_eq!(result.as_number(), Some(expected()));
    Ok(())
}
