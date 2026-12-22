//! Let JavaScript ask the Rust application how much room a gallery has.
use ecmar::{EcmaResult, JsValue, Realm};

fn main() -> EcmaResult<()> {
    for width in [1024, 640] {
        let mut realm = Realm::new()?;
        realm.register_host_fn(
            "pageWidth",
            Box::new(move |_, _| Ok(JsValue::from_int(width))),
        )?;
        let rows = realm.eval(
            r#"
            const columns = Math.max(1, Math.floor((pageWidth() + 16) / (240 + 16)));
            Math.ceil(14 / columns);
            "#,
        )?;
        println!("{width}px needs {} rows", realm.format_value(rows));
    }
    Ok(())
}
