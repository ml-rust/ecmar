//! Expose one Rust-backed element to JavaScript without a browser or DOM library.
use ecmar::{EcmaError, EcmaResult, JsValue, PropertyAttributes, Realm};
use std::{cell::RefCell, rc::Rc};

fn main() -> EcmaResult<()> {
    let text = Rc::new(RefCell::new(String::from("Loading")));
    let mut js = Realm::new()?;
    let element = js.eval(
        r##"
        const document = (() => {
            const status = {};
            return { querySelector(selector) { return selector === "#status" ? status : null; } };
        })();
        document.querySelector("#status");
        "##,
    )?;
    let handle = element
        .as_handle()
        .ok_or_else(|| EcmaError::TypeError("Expected an element".into()))?;
    let read = Rc::clone(&text);
    let getter = js.alloc_host_method(Box::new(move |vm, _, _| {
        vm.heap.alloc_str(&read.borrow()).map(JsValue::from_handle)
    }))?;
    let write = Rc::clone(&text);
    let setter = js.alloc_host_method_rooted(
        Box::new(move |vm, _, args| {
            let value = args
                .first()
                .and_then(|v| vm.heap.as_str(*v))
                .ok_or_else(|| EcmaError::TypeError("Expected a string".into()))?;
            *write.borrow_mut() = value.into_owned();
            Ok(JsValue::undefined())
        }),
        &[getter],
    )?;
    js.define_accessor(
        handle,
        "textContent",
        Some(getter),
        Some(setter),
        PropertyAttributes::ACCESSOR_DEFAULT,
    )?;
    println!("Before: {}", text.borrow());
    js.eval(include_str!("document.js"))?;
    js.drain_microtasks()?;
    assert_eq!(text.borrow().as_str(), "Ready");
    println!("After: {}", text.borrow());
    Ok(())
}
