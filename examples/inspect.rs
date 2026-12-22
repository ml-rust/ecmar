//! Inspect execution counters for a trusted script or a built-in hot loop.
use ecmar::Realm;
use std::{env, error::Error, fs};

fn main() -> Result<(), Box<dyn Error>> {
    let source = match env::args_os().nth(1) {
        Some(path) => fs::read_to_string(path)?,
        None => String::from(
            r#"
            function sum(n) {
                let total = 0;
                for (let i = 0; i < n; i++) total += i;
                return total;
            }
            sum(100000);
            "#,
        ),
    };
    let mut realm = Realm::new()?;
    let value = realm.eval(&source)?;
    println!("Result: {}", realm.format_value(value));
    realm.drain_microtasks()?;
    let stats = realm.stats();
    println!("Bytecode instructions: {}", stats.instructions_executed);
    println!("Tier 1 compilations: {}", stats.tier1_compilations);
    println!("Native compilations: {}", stats.native_jit_compilations);
    println!("Native executions: {}", stats.native_jit_executions);
    println!("Garbage collections: {}", stats.gc_runs);
    println!("Tracked heap bytes: {}", realm.live_bytes());
    Ok(())
}
