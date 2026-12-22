# ecmar

ecmar is an independent JavaScript engine written in Rust for the upcoming [browsr](https://browsr.live) browser. Rust applications can embed the same engine without installing a browser or Node.js.

The engine runs scripts in your application's process. Your application chooses which functions JavaScript can call, where modules come from and when Promise callbacks run.

## Evaluate JavaScript

```rust
use ecmar::{EcmaResult, Realm};

fn main() -> EcmaResult<()> {
    let mut js = Realm::new()?;
    js.eval("let count = 0; function next() { return ++count; }")?;
    assert_eq!(js.eval("next()")?.as_number(), Some(1.0));
    assert_eq!(js.eval("next()")?.as_number(), Some(2.0));
    Ok(())
}
```

A `Realm` keeps its variables and functions between calls. Create a separate realm for independent state.

## Rust API

| Task | API |
| --- | --- |
| Run a script | `Realm::eval` |
| Register a Rust callback | `Realm::register_host_fn` |
| Load ES modules | `Realm::set_module_loader` and `Realm::eval_module` |
| Run pending Promise callbacks | `Realm::drain_microtasks` |
| Read captured console messages | `Realm::console_output` |
| Set execution and memory limits | `Realm::with_config` and `VmConfig` |
| Read compilation and collection counters | `Realm::stats` |

## Build features

The default interpreter runs JavaScript bytecode. The optional `jit` feature enables native compilation through Cranelift. Both builds enable native compilation for regular expressions through `regexr`.

**Experimental.** ECMAScript support is incomplete. A realm shares the host process. Read the [security guide](https://github.com/ml-rust/ecmar/blob/main/SECURITY.md) before running untrusted scripts.

[Embedding guide](https://github.com/ml-rust/ecmar/blob/main/docs/embedding.md) · [Examples](https://github.com/ml-rust/ecmar/tree/main/examples) · [Compatibility](https://github.com/ml-rust/ecmar/blob/main/docs/conformance.md) · [Apache License 2.0](https://github.com/ml-rust/ecmar/blob/main/LICENSE)

<sub>ecmar is an independent project and is not affiliated with or endorsed by Ecma International.</sub>
