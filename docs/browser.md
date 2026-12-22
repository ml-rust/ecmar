# JavaScript in browsr

ecmar is the JavaScript engine under development for [browsr](https://browsr.live). The browser owns the page. ecmar runs the scripts that read and change it.

That distinction explains why a script can run in ecmar while the website that contains it still needs a browser.

| ecmar | Browser |
| --- | --- |
| Evaluates JavaScript expressions and calls functions | Parses HTML and maintains the document tree |
| Exposes native functions and properties to scripts | Connects those properties to elements, styles and layout |
| Queues Promise callbacks | Schedules events and decides when to process the queue |
| Manages JavaScript object lifetimes | Manages documents, navigation and access across origins |

## How a script changes the page

The [document example](../examples/document.rs) exposes a single element to JavaScript. Its text lives in Rust. The [script](../examples/document.js) uses familiar browser syntax to change it.

```js
const status = document.querySelector("#status");
Promise.resolve("Ready").then(message => {
    status.textContent = message;
});
```

The example implements one selector and one property. It runs without an HTML parser or rendering engine.

```sh
cargo run --quiet --locked --example document
```

```text
Before: Loading
After: Ready
```

The assignment to `textContent` looks like an ordinary JavaScript write. Rust registered a setter for that property, so the write calls Rust and changes the underlying string. In a browser, the corresponding operation changes a document node. The browser decides when to draw the updated page.

## Why object identity matters

A page can look up an element several times. Code that stores state on the element expects each lookup to return the same JavaScript object.

```js
const first = document.querySelector("#status");
first.pending = true;

const second = document.querySelector("#status");
first === second;  // true
second.pending;    // true
```

Creating a fresh wrapper on every lookup loses the `pending` property, even if both wrappers refer to the same node. The example keeps one object for `#status`. A full browser needs to preserve that relationship across the document tree.

## When Promise callbacks run

A Promise can already have a result while its callback still waits in the queue. The [viewport example](../examples/browser_turn.rs) makes the order visible.

```js
Promise.resolve(viewportWidth()).then(w => console.log("width", w));
console.log("script finished");
```

![Rust supplies the width immediately. The script finishes before Rust runs the queued Promise callback.](assets/turn.svg)

```sh
cargo run --quiet --locked --example browser_turn
```

```text
script finished
width 1280
```

The script calls `viewportWidth()` immediately. Rust supplies the width before the first console message. The function passed to `.then()` runs later, when Rust calls `drain_microtasks()`.

A *microtask* is a queued job such as a Promise callback. Draining the queue can run jobs added by earlier callbacks. It does not advance timers or wait for network responses.

## What changes on navigation

A network request can finish after the browser replaces the document that started it. The browser needs to identify the original document before delivering the response. Otherwise a callback from one page could run against another page's state.

Separate JavaScript environments keep global variables independent. The browser remains responsible for origin checks and [process isolation](../SECURITY.md).

[Embedding API](embedding.md) · [JavaScript compatibility](conformance.md)
