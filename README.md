![ecmar — JavaScript, engineered in Rust.](docs/assets/ecmar.svg)

# ecmar · A JavaScript engine in Rust

**Run JavaScript inside your Rust application.** Give a script a value from Rust, let it make a decision, and use the answer in your program. You can do all three without starting Node.js or opening a browser.

We're building ecmar for the upcoming [browsr.live](https://browsr.live) browser. A browser knows how wide a page is, which button someone clicked, and when the next frame is due. A page brings its own JavaScript. The interesting part is how the two work together.

[Run a script](#run-a-script) · [Use ecmar in Rust](#use-ecmar-in-rust) · [Explore the engine](docs/architecture.md) · [Check compatibility](docs/conformance.md)

> **Experimental.** Start with scripts you trust. JavaScript support is incomplete, and a script runs inside your application's process. Read the [security guide](SECURITY.md) before accepting code from other people.

## Run a script

Suppose you have 14 photos and want to know how many rows the gallery needs. With a recent stable Rust toolchain and Git installed, try this from a terminal.

```sh
git clone https://github.com/ml-rust/ecmar.git
cd ecmar
cargo run --locked --example run_file -- examples/gallery.js
```

Cargo builds the engine on the first run. The [gallery script](examples/gallery.js) fits four photos across a 1024-pixel page, allowing a 16-pixel gap between photos. The last row has two photos.

```text
Columns 4
Result: 4
```

Those two fours mean different things. JavaScript printed the number of columns with `console.log`. Rust printed the value of the last expression, the number of rows.

**Try changing the width.** Set `pageWidth` to `640` in [gallery.js](examples/gallery.js) and rerun the last command. You'll get two columns and seven rows. At widths below one photo, the script keeps one column so the page can shrink the image to fit.

To try your own JavaScript, replace `examples/gallery.js` with the path to a trusted script. The [file runner](examples/run_file.rs) reads one file, runs it, processes pending Promise callbacks after a successful evaluation and prints the result. Each invocation starts fresh.

## Use ecmar in Rust

If you already have a Rust project, [add ecmar as a local dependency](docs/embedding.md#add-ecmar-to-an-application). Here's a complete program that runs two pieces of JavaScript in the same environment.

```rust
use ecmar::{EcmaResult, Realm};

fn main() -> EcmaResult<()> {
    let mut page = Realm::new()?;
    page.eval("const photos = 14;")?;
    let rows = page.eval("Math.ceil(photos / 4)")?;
    println!("Rows needed: {}", page.format_value(rows));
    Ok(())
}
```

A `Realm` is the JavaScript environment your application owns. The second call to `eval` remembers `photos` because it uses the same realm. Create another realm when a different document should start with its own variables.

### Let JavaScript ask Rust for the width

Editing a file every time a window changes size would get old quickly. In [the Rust gallery example](examples/gallery.rs), the application supplies a function called `pageWidth`. The same JavaScript can now run against two different windows.

```sh
cargo run --locked --example gallery
```

```text
1024px needs 4 rows
640px needs 7 rows
```

The [embedding guide](docs/embedding.md) shows how to register that function, read a number back into Rust, handle errors and stop a loop that runs too long.

## What happens when a page schedules work?

A script can ask for the width now and use it later. Which line appears first here?

```js
Promise.resolve(viewportWidth()).then(w => console.log("width", w));
console.log("script finished");
```

Run `cargo run --locked --example browser_turn` to find out.

```text
script finished
width 1280
```

The width is available immediately. The function inside `.then(...)` waits until Rust asks ecmar to run queued callbacks. That gives the browser a place to finish the current script before handling follow-up work.

![Rust supplies the width during evaluation. After the script finishes, Rust runs the queued callback that prints the width.](docs/assets/turn.svg)

The [browser walkthrough](docs/browser.md) explains where the width comes from, how the host captures console messages and what should happen if someone navigates away.

## Is ecmar a fit for my project?

| What you want to do | Where to start |
| --- | --- |
| Experiment with JavaScript expressions or run a small script | Try [the file runner](examples/run_file.rs). It accepts plain scripts without a package manager. |
| Add scripting to a Rust tool | [Expose a Rust function](docs/embedding.md#let-javascript-call-rust) and decide which application data a script can read. |
| Run code that uses `document`, timers or network requests | Your application supplies those services. The [browser example](examples/browser_turn.rs) simulates one browser function. |
| Load JavaScript modules | Use the [module loader interface](docs/embedding.md#load-modules) to choose how imports resolve and where source code comes from. |
| Run an existing Node.js application | Check its dependencies first. ecmar does not provide Node's filesystem, package loader or process APIs. |
| Run other people's code | Read about [isolation and resource limits](SECURITY.md). A separate realm still shares the Rust process. |

## How the engine works

JavaScript follows a language standard called ECMAScript. ecmar reads your source and translates it into small instructions called **bytecode**. By default an interpreter runs those instructions. When the same operations repeat, the engine can reuse information it learned on earlier runs, such as where an object stores its width.

The optional **just-in-time compiler** (JIT) uses Cranelift to turn frequently executed JavaScript into native machine code. Whether that pays off depends on how often your application repeats the work.

- [Follow a calculation through the engine](docs/architecture.md) to see how ecmar stores values and reuses earlier decisions.
- [Check a language feature](docs/conformance.md) with a small script and learn what the automated tests cover.
- [Measure a workload](docs/performance.md) to compare first runs and repeated calls against Node.js and V8.

## Get involved

Found a script that behaves differently in another engine? A short example, the result you expected and the result you saw are enough to start a conversation. The [contribution guide](CONTRIBUTING.md) explains how to reproduce a problem and run the test suite.

[Apache License 2.0](LICENSE) · [Code of conduct](CODE_OF_CONDUCT.md) · [Report a security issue privately](SECURITY.md)

---

<sub>ecmar is an independent project and is not affiliated with or endorsed by Ecma International.</sub>
