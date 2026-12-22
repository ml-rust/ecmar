![ecmar — JavaScript, engineered in Rust.](docs/assets/ecmar.svg)

# ecmar

**ecmar is an embeddable JavaScript engine written in Rust, built for the upcoming [browsr.live](https://browsr.live) browser.** Run a script, expose a Rust function to JavaScript, and decide when queued Promise callbacks get their turn.

[Quick start](#quick-start) · [Embedding guide](docs/embedding.md) · [Architecture](docs/architecture.md) · [Benchmarks](docs/performance.md) · [Roadmap](ROADMAP.md)

> [!IMPORTANT]
> **Experimental.** Language support is incomplete and the API can change. Use trusted scripts while exploring. Review the [security policy](SECURITY.md) before working with untrusted input.

## Quick start

With a recent stable Rust toolchain installed, run the first example from a checkout.

```sh
git clone https://github.com/ml-rust/ecmar.git
cd ecmar
cargo run --locked --example hello_world
```

You should see `Hello, ecmar!`. Here’s the [complete program](examples/hello_world.rs).

```rust
use ecmar::{EcmaResult, Realm};

fn main() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let greeting = realm.eval("const name = 'ecmar'; `Hello, ${name}!`")?;
    println!("{}", realm.format_value(greeting));
    Ok(())
}
```

A `Realm` keeps its globals between calls. Try a second call to `realm.eval("name.toUpperCase()")`, or [embed ecmar in your own crate](docs/embedding.md).

## One turn in a browser

Imagine a page reading the width of its viewport. The browser owns that measurement. JavaScript decides what to do with it.

In [`browser_turn`](examples/browser_turn.rs), Rust exposes a simulated viewport width of 1280 pixels. The script queues a Promise callback, then prints a message.

```js
Promise.resolve(viewportWidth()).then(w => console.log("width", w));
console.log("script finished");
```

![Rust enters JavaScript and supplies the viewport width. The script logs “script finished” before Rust drains microtasks and the Promise logs “width 1280”.](docs/assets/turn.svg)

Run `cargo run --locked --example browser_turn` to see the order for yourself. The host calls `drain_microtasks()` after evaluation. That choice of timing is one of the first decisions a browser has to make when embedding an engine.

The [browsr.live integration plan](docs/browser.md) explores what comes next, from DOM object identity to navigation and cleanup.

## Inside the engine

| Question | Where to look |
| --- | --- |
| How does a script become executable? | The [compiler](src/compiler/) turns syntax trees into register bytecode for the [interpreter](src/vm/exec.rs). |
| Why can repeated reads of `point.x` get cheaper? | [Object shapes](src/shape.rs) describe layouts. An [inline cache](src/ic.rs) remembers where a property lives for a given layout. |
| What happens when a loop gets hot? | [Tier 1](src/tier1.rs) specializes bytecode. The optional [Cranelift JIT](src/jit/) can compile hot code to native instructions. |
| How does Rust regain control? | The host can budget execution with fuel and limit tracked heap allocations. Run [`cargo run --example fuel`](examples/fuel.rs) to handle exhaustion. |

[Follow a single expression through the engine →](docs/architecture.md)

## How far along is it?

Our goal is to give browser developers a competitive Rust alternative to V8 and JavaScriptCore. The useful questions today are which scripts run correctly, how much work startup takes, and what happens when a page calls back into Rust thousands of times.

- **Language support** · The [conformance report](docs/conformance.md) separates the small built-in suite from the external Test262 corpus and lists known gaps.
- **Speed** · The [benchmark guide](docs/performance.md) explains how to compare selected workloads with Node.js/V8 and how to interpret the timings.
- **Browser readiness** · The [roadmap](ROADMAP.md) and [readiness review](docs/readiness.md) list the evidence we need before recommending ecmar for production browsing.

## Build and contribute

The default build targets Rust 1.95 and enables the regular expression JIT in `regexr`. The separate `jit` feature adds JavaScript native compilation and requires Rust 1.97 or newer with the current lockfile.

```sh
# Give the deep-recursion regression test room in debug builds.
RUST_MIN_STACK=33554432 cargo test --locked
RUST_MIN_STACK=33554432 cargo test --locked --features jit
cargo doc --locked --no-deps --open
```

A small script that behaves differently across engines makes a useful first contribution. Include the expected result and the smallest example that reproduces the difference. See [Contributing](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md).

[Apache License 2.0](LICENSE) · [Report a security issue](SECURITY.md)

---

<sub>ecmar is an independent project and is not affiliated with or endorsed by Ecma International.</sub>
