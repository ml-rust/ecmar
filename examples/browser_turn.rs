//! Simulate a viewport snapshot and one microtask checkpoint without a DOM.
use ecmar::{EcmaResult, JsValue, Realm};

fn main() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let width = 1280;
    realm.register_host_fn(
        "viewportWidth",
        Box::new(move |_, _| Ok(JsValue::from_int(width))),
    )?;

    realm.eval(
        r#"
        Promise.resolve(viewportWidth()).then(w => console.log("width", w));
        console.log("script finished");
    "#,
    )?;
    assert_eq!(realm.console_output().len(), 1);
    realm.drain_microtasks()?;
    let messages: Vec<_> = realm
        .console_output()
        .iter()
        .map(|entry| entry.message.as_str())
        .collect();
    assert_eq!(messages, ["script finished", "width 1280"]);
    for message in messages {
        println!("{message}");
    }
    Ok(())
}
