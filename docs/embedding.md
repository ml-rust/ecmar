# Embed ecmar in Rust

From the checkout, run `cargo run --example hello_world`. You should see
`Hello, ecmar!`. To try the same code in a sibling Cargo project, add
`ecmar = { path = "../ecmar" }` under `[dependencies]` and copy
[hello_world.rs](../examples/hello_world.rs) to `src/main.rs`.

## Evaluate a script

```rust
use ecmar::{EcmaResult, Realm};

fn main() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let result = realm.eval("6 * 7")?;
    assert_eq!(result.as_number(), Some(42.0));
    Ok(())
}
```

Reuse the realm when scripts should share globals. Create a fresh realm for
independent state. Use `as_number()` for either numeric representation and
`realm.format_value(result)` for display. Copy data into Rust-owned values
before handing it to another realm. Heap handles are local to their VM.

## Let JavaScript call Rust

[Run a simulated browser turn](../examples/browser_turn.rs) with
`cargo run --example browser_turn`. The host registers a global function
using `register_host_fn`. Its boxed closure receives the VM and a slice of
arguments. It captures a Rust integer and returns `JsValue::from_int(width)`.

For callbacks with parameters, check for missing arguments with `args.first()`
and return `EcmaError::TypeError` for unsupported input. For methods that
need a receiver, use `register_host_method`. If native state keeps JavaScript
values, attach it to a reachable object with `set_host_data` and visit those
values in `HostData::trace`. Copying a handle into a Rust closure alone does
not keep its target alive during garbage collection.

At the host's microtask checkpoint, call `realm.drain_microtasks()?`. It
processes the FIFO queue until empty or an error occurs. Read captured
console entries via `realm.console_output()`. Each entry has a level and
formatted message. The [browser guide](browser.md) covers scheduling.

## Budget a turn

Run `cargo run --example fuel` to exercise [fuel exhaustion](../examples/fuel.rs).
Set the initial budget in `VmConfig` and pass it to `Realm::with_config`.

| Control | What to plan for |
| --- | --- |
| `fuel` | Calls and loop back-edges consume fuel. Use `set_fuel` to assign a fresh budget at a host-defined boundary. |
| `watchdog` | Return `true` when the host deadline expires. A blocking Rust callback needs its own cancellation mechanism. |
| `max_heap_bytes` | The realm adds this allowance to the heap usage measured after installing built-ins. Account separately for host allocations and process memory. |
| `max_call_depth` | Deep JavaScript calls can produce a `RangeError`. |

Handle errors from evaluation and microtask draining separately. Earlier
side effects can survive an error. Replenishing fuel does not resume the
interrupted script. If partial state is unacceptable, discard the realm and
reconcile any host-side changes before starting again.
