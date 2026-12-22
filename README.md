![ecmar — An independent JavaScript engine for the web](docs/assets/ecmar.svg)

<p align="center">
  <a href="#inside-ecmar">Inside ecmar</a> ·
  <a href="#ecmar-and-browsr">browsr</a> ·
  <a href="#try-ecmar">Try ecmar</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="CONTRIBUTING.md">Contribute</a>
</p>

# ecmar

Chrome has [V8](https://v8.dev/). Safari has [JavaScriptCore](https://docs.webkit.org/Deep%20Dive/JSC/JavaScriptCore.html). Firefox has [SpiderMonkey](https://spidermonkey.dev/).

**ecmar is an independent JavaScript engine for the web.** Developed alongside the upcoming [browsr](https://browsr.live) browser, it aims to become a credible alternative to the engines that power today’s browsers.

## Why another JavaScript engine?

There are dozens of browsers to choose from, yet many run JavaScript on the same engine. A new browser can change how you use the web. A new engine can change how the web runs.

That choice shapes how quickly a page becomes interactive, how smoothly an application responds, and how much memory a tab occupies. A phone opening a news article and a laptop running a web editor for hours place very different demands on the same engine.

ecmar’s goal is to start quickly, keep memory use low and sustain the speed that demanding web applications need. The challenge is to do all three while running the JavaScript that websites already ship.

There’s another reason to keep JavaScript engines independent. If every browser inherits the same bug, websites can start to depend on it. Implementing the [language standard](https://tc39.es/ecma262/) independently helps uncover those assumptions and keeps the web portable.

## Inside ecmar

ecmar implements JavaScript in Rust, from parsing source code to managing memory. It runs independently of V8, JavaScriptCore and SpiderMonkey.

| Design | What it does |
| --- | --- |
| Bytecode interpreter | Starts running a script without waiting for native compilation. |
| Tiered compilation | Optimizes frequently used code. The optional just-in-time compiler uses Cranelift to generate machine code. |
| Object shapes and inline caches | Reuses property locations when scripts repeatedly access objects with the same layout. |
| Garbage collection | Reclaims memory when a script can no longer reach an object. |
| Execution limits | Lets the host interrupt long-running scripts and limit tracked heap allocations. |

[Explore the engine architecture](docs/architecture.md)

## ecmar and browsr

[browsr](https://browsr.live) is the first browser ecmar targets. The engine runs JavaScript. The browser supplies the document, handles input and draws the page.

The two meet in familiar web code.

```js
const status = document.querySelector("#status");
Promise.resolve("Ready").then(message => {
    status.textContent = message;
});
```

In the [document example](examples/document.rs), that assignment changes text held by Rust. The example implements one selector and a text property. It shows how a browser can expose its own objects to JavaScript.

**Current status.** ecmar runs standalone scripts and supports features including ES modules, classes, promises, async functions and typed arrays. ECMAScript support is incomplete. Running entire websites in browsr remains a development goal.

[Browser integration](docs/browser.md) · [JavaScript compatibility](docs/conformance.md)

## Try ecmar

With Git and Rust installed, run the document example from source.

```sh
git clone https://github.com/ml-rust/ecmar.git
cd ecmar
cargo run --quiet --locked --example document
```

```text
Before: Loading
After: Ready
```

### Run a JavaScript file

```sh
cargo run --quiet --locked --example run_file -- examples/counter.js
```

Replace `examples/counter.js` with the path to your script. The standalone runner provides JavaScript without the browser or Node.js APIs. Use trusted scripts. See [Security](SECURITY.md) for isolation requirements.

### Embed ecmar in an application

ecmar also works as a standalone Rust library. Applications can expose native functions, load modules and control when Promise callbacks run.

[Embedding guide](docs/embedding.md) · [Rust examples](examples/)

## Documentation

| Guide | Topics |
| --- | --- |
| [Architecture](docs/architecture.md) | From JavaScript source to bytecode and machine code |
| [Browser integration](docs/browser.md) | Document objects, events and Promise callbacks |
| [Embedding](docs/embedding.md) | Installation, Rust APIs and execution limits |
| [Compatibility](docs/conformance.md) | ECMAScript behavior and Test262 |
| [Performance](docs/performance.md) | Profiling and comparing workloads |

## Contributing

Contributions are welcome across the engine, from language support to native compilation. If a script behaves differently in ecmar, [share a small example](https://github.com/ml-rust/ecmar/issues/new) with the expected result.

[Contribution guide](CONTRIBUTING.md) · [Code of conduct](CODE_OF_CONDUCT.md) · [Apache License 2.0](LICENSE)

---

<sub>ecmar is an independent project and is not affiliated with or endorsed by Ecma International.</sub>
