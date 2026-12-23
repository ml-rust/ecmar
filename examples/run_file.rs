//! Run one trusted JavaScript file, print its console messages and its last value.
use ecmar::{Realm, VmConfig};
use std::{env, error::Error, fs};

fn main() -> Result<(), Box<dyn Error>> {
    let path = env::args_os()
        .nth(1)
        .ok_or("usage: cargo run --example run_file -- path/to/script.js")?;
    let source = fs::read_to_string(path)?;
    let mut cfg = VmConfig::default();
    if env::var_os("SYNC").is_some() {
        cfg.sync_jit = true;
    }
    if env::var_os("NOBASE").is_some() {
        cfg.baseline_threshold = u32::MAX;
    }
    if let Ok(v) = env::var("BASE") {
        cfg.baseline_threshold = v.parse()?;
    }
    if let Ok(v) = env::var("HOT") {
        cfg.hot_threshold = v.parse()?;
    }
    if env::var_os("NOJIT").is_some() {
        cfg.max_jit_code_bytes = 0;
        cfg.hot_threshold = u32::MAX;
        cfg.baseline_threshold = u32::MAX;
    }
    let mut realm = Realm::with_config(cfg)?;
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
