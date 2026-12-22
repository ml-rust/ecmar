# How a browser and JavaScript share a page

When a script asks how wide the page is, where does the answer come from? The browser measures the space available for content, called the **viewport**. The JavaScript engine knows how to call a function and work with the number it returns. A small piece of Rust connects them.

The [browser example](../examples/browser_turn.rs) uses a fixed width so you can follow the exchange without installing a browser. The integration with [browsr.live](https://browsr.live) is under development.

## Watch a page read its width

From the ecmar checkout, run `cargo run --locked --example browser_turn`. The Rust program registers a function called `viewportWidth` and evaluates this script.

```js
Promise.resolve(viewportWidth()).then(w => console.log("width", w));
console.log("script finished");
```

```text
script finished
width 1280
```

![Rust supplies the width during evaluation, then calls drain_microtasks after the script prints its first message.](assets/turn.svg)

1. **Read the width.** JavaScript calls Rust immediately. The example returns 1280.
2. **Arrange follow-up work.** A Promise represents a result that may arrive later. Even though this one already has its answer, JavaScript queues the function passed to `.then`. This small piece of deferred work is called a *microtask*.
3. **Finish the script.** The next line logs `script finished`. When `eval` returns, the example checks that the engine has captured exactly one message.
4. **Run the queue.** Rust calls `drain_microtasks()`. The queued function prints the width. Rust then reads both messages through `console_output()` and prints them in order.

Try moving the width lookup inside the callback.

```js
Promise.resolve().then(() => console.log("width", viewportWidth()));
console.log("script finished");
```

The example prints the same number because its width is fixed. In a host that changes the width between evaluation and the callback, the first version remembers the earlier measurement. The second asks for the latest one.

## Where the rest of the browser comes from

A page usually reads `window.innerWidth` and changes elements through `document`. These objects are supplied by a browser. The example registers just one function so you can see exactly what the application contributes.

A browser keeps a tree of page elements called the **Document Object Model** (DOM). To expose an element to JavaScript, the host can create a JavaScript object that refers to the corresponding tree node. Two lookups of the same element should produce the same object while the script can still observe it. Otherwise an equality check could fail or a property saved during the first lookup could disappear.

For a Rust implementation, `define_accessor` lets a property read call a Rust function. A host can store a node identifier with `set_embedder_slot`, verify that the object belongs to the document on each read, and then look up the node. The [embedding guide](embedding.md#choose-what-to-keep-between-calls) explains how to keep references alive.

## When someone follows a link

Imagine a request for a photo caption completes just after the user opens another album. Delivering the old callback to the new page could put the wrong caption under a photo.

One approach is to give each document its own realm and tag pending requests with the document's identity. When a response arrives, the browser checks that the request still belongs to the active document before delivering it. The browser also controls which network requests are allowed and when to draw the next frame.

Draining the Promise queue runs work that is already waiting. It doesn't wait for a network response or advance a timer. A callback can also queue another callback, so include this work in the page's execution budget. For pages from unknown sources, the host needs [process isolation](../SECURITY.md) as well.
