# A proposed integration for browsr.live

This guide sketches a future browser host. The runnable
[browser turn](../examples/browser_turn.rs) uses a fixed viewport width.
It needs no network, layout engine or DOM.

```console
$ cargo run --example browser_turn
script finished
width 1280
```

The script calls Rust synchronously to read the width. Its Promise handler
waits in the VM queue while the script logs the first line. The example
checks the log before and after the host calls `drain_microtasks()`.

## Give each document a lifetime

Start with one `Realm` per active document. Give each document a generation
ID and include it in pending host work. On navigation, cancel outstanding
work, drop the old realm and reject late completions whose generation no
longer matches. Keep the DOM tree, layout and I/O in the browser.

For a first DOM binding, expose a read-only property on a wrapper using
`define_accessor`. Store a nonzero node ID with `set_embedder_slot` (zero
means unset). In the getter, validate the receiver, document and node
before reading the host tree. Preserve wrapper identity when the same node
is returned twice. Keep cached wrappers reachable through traced storage
and release them when the cache expires. See [embedding](embedding.md)
for the lifetime of JavaScript handles.

## Schedule one turn

1. Select a task for the current document. Assign fuel and install a
   watchdog with a deadline covering the task and its microtasks.
2. Run the script or dispatch the host event. Record any exception. A
   normal script exception can leave pending Promise reactions.
3. At the microtask checkpoint, drain the queue with the remaining budget.
   A reaction may enqueue more work. If a resource limit aborts execution,
   stop the turn and apply the host's recovery policy.
4. Forward new console entries and process pending rendering work at the
   browser's rendering opportunity. Deliver timer and network completions
   as later tasks.

## Load module graphs

Use `eval` for classic scripts. For modules, install a
[`ModuleLoader`](../src/modules.rs) with `set_module_loader` and call
`eval_module(url, source)` for the entry point. The result is a live
namespace object.

The loader API is synchronous. A browser can fetch sources ahead of time,
resolve specifiers against the referrer in `resolve`, then serve approved
source text from a document cache in `load`. Check the requested import
type, including `Some("json")`. Define how to report cache misses for
dynamic imports before enabling them.

## Integration checks

- Verify that two documents can define the same global independently.
- Navigate while a fetch is pending and verify that the next document
  receives no stale callback.
- Test a borrowed getter with an invalid receiver and a removed node.
- Exercise a self-scheduling Promise chain under a deadline.
- Check that denied module requests never reach the source cache.

These examples use trusted scripts. A browser running arbitrary sites
needs separate isolation, origin enforcement and resource controls in
the host. A realm alone provides no process boundary.
