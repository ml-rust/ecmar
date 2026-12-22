//! Run one trusted JavaScript file, print its console messages and its last value.
use ecmar::Realm;
use std::{env, error::Error, fs};

fn main() -> Result<(), Box<dyn Error>> {
    let path = env::args_os()
        .nth(1)
        .ok_or("usage: cargo run --example run_file -- path/to/script.js")?;
    let source = fs::read_to_string(path)?;
    let mut realm = Realm::new()?;
    let result = realm.eval(&source).map(|value| realm.format_value(value));
    let outcome = result.and_then(|value| {
        realm.drain_microtasks()?;
        Ok(value)
    });
    for entry in realm.console_output() {
        println!("{}", entry.message);
    }
    println!("Result: {}", outcome?);
    Ok(())
}
