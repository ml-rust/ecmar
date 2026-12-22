//! Evaluate an expression and print its result from Rust.
use ecmar::{EcmaResult, Realm};

fn main() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let greeting = realm.eval("const name = 'ecmar'; `Hello, ${name}!`")?;
    println!("{}", realm.format_value(greeting));
    Ok(())
}
