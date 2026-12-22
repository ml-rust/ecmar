# ecmar · Embeddable JavaScript engine for Rust

Run ECMAScript inside a Rust application. ecmar combines a register-based bytecode interpreter with an optional Cranelift JIT. It is being developed for the [browsr.live](https://browsr.live) browser.

## Evaluate JavaScript from Rust

Add `ecmar` to your Rust application with `cargo add ecmar` when using a published release. For a local checkout, use `cargo add --path ../ecmar` from a neighboring project.

Put the following in `src/main.rs` and run `cargo run`. A `Realm` keeps JavaScript variables between calls, so the second line of JavaScript can read the point created by the first.

```rust
use ecmar::{EcmaResult, Realm};

fn main() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    realm.eval("const point = { x: 41 }")?;
    let answer = realm.eval("point.x + 1")?;
    println!("Answer: {}", realm.format_value(answer));
    Ok(())
}
```

The program prints `Answer: 42`. If you want to calculate with the result in Rust, `answer.as_number()` returns `Some(42.0)`. A string like `"42"` would return `None`.

## Let a script call Rust

A photo viewer can tell JavaScript how much space it has. The application supplies the width and the script decides how many columns to use.

```rust
use ecmar::{EcmaResult, JsValue, Realm};

fn main() -> EcmaResult<()> {
    let width = 640;
    let mut page = Realm::new()?;
    page.register_host_fn(
        "pageWidth",
        Box::new(move |_, _| Ok(JsValue::from_int(width))),
    )?;
    let columns = page.eval("Math.max(1, Math.floor((pageWidth() + 16) / 256))")?;
    assert_eq!(columns.as_number(), Some(2.0));
    Ok(())
}
```

The calculation fits two 240-pixel photos and a 16-pixel gap. The [gallery example](https://github.com/ml-rust/ecmar/blob/main/examples/gallery.rs) compares two window sizes.

## Choose what your application controls

- Register only the functions your script needs. The host supplies browser services and file access.
- Call `Realm::drain_microtasks` when the host is ready to run queued Promise jobs.
- Set `VmConfig` fuel and tracked heap limits to budget script execution.

The default build targets Rust 1.95 and enables just-in-time compilation for regular expressions through `regexr`. The optional `jit` feature lets Cranelift compile frequently used JavaScript to machine code and requires Rust 1.97 or later with the current lockfile.

**Experimental.** ECMAScript support is incomplete. Execution limits alone cannot isolate untrusted scripts. Review the [security policy](https://github.com/ml-rust/ecmar/blob/main/SECURITY.md) before embedding.

[Embedding guide](https://github.com/ml-rust/ecmar/blob/main/docs/embedding.md) · [Examples](https://github.com/ml-rust/ecmar/tree/main/examples) · [Conformance](https://github.com/ml-rust/ecmar/blob/main/docs/conformance.md) · [Benchmarks](https://github.com/ml-rust/ecmar/blob/main/docs/performance.md)

<sub>ecmar is an independent project and is not affiliated with or endorsed by Ecma International.</sub>
