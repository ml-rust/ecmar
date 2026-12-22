//! Handle cooperative preemption separately from JavaScript errors.
use ecmar::{EcmaError, EcmaResult, Realm, VmConfig};

fn main() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        fuel: 100,
        ..VmConfig::default()
    })?;
    match realm.eval("let i = 0; while (i < 10000) { i++; }") {
        Err(EcmaError::FuelExhausted) => println!("Script exhausted its budget"),
        Err(error) => return Err(error),
        Ok(_) => return Err(EcmaError::RangeError("expected fuel exhaustion".into())),
    }
    Ok(())
}
