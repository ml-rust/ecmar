# From a Rust library to a browser engine

The first browser milestone is a page whose script reads a real viewport, updates a DOM node in a Promise callback and survives navigation without retaining the old document. The [current example](examples/browser_turn.rs) covers the callback order with a simulated viewport.

## Before the first page

- Fix [lexical shadowing](docs/conformance.md) and remove the known-failure exception. Cover nested scopes, closures and reassignment in both builds.
- Make deep recursion return an engine error on ordinary test threads. Reproduce the debug stack overflow described in the [readiness review](docs/readiness.md) before changing the guards.
- Run a pinned upstream Test262 revision with correct harness includes, strict variants, module resolution and isolated timeouts. Publish failures, skips and crashes alongside passes.

## Connect browsr.live

- Expose a real viewport through a Rust callback. Verify that repeated reads of the same DOM node preserve wrapper identity through garbage collection.
- Integrate microtask checkpoints into the host event loop. Exercise pending callbacks, exceptions and navigation with two documents.
- Agree on process isolation, cancellation and memory budgets before loading third-party pages. See the [browser guide](docs/browser.md).

## Earn a performance claim

Measure fresh startup, time spent crossing the Rust boundary, peak memory and pauses on real pages. Repeat the [synthetic benchmarks](docs/performance.md) on an idle machine with the interpreter and JIT. Compare against pinned Lumen, V8 and JavaScriptCore builds using equivalent work and validated outputs. Publish individual results and variance, including slower cases.

## Before a stable release

Document the supported host API and target platforms. Add continuous fuzzing and differential tests, review unsafe code and executable memory handling, and rehearse a security release through a verified private reporting channel.
