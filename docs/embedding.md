# Embed JavaScript in Rust

Rust applications use `Realm` to run scripts and retain JavaScript state between calls.

## Installation

Clone the repository beside your Rust project. From the project directory, register the local dependency.

```sh
git clone https://github.com/ml-rust/ecmar.git ../ecmar
cargo add --path ../ecmar
```

If you already have a checkout, use its path in the second command. Run the example commands below from the ecmar checkout.

| Build | Rust toolchain | JavaScript execution |
| --- | --- | --- |
| Default | Rust 1.95 or later | Bytecode interpreter |
| `jit` feature | Rust 1.97 or later with the repository lockfile | Native compilation on supported systems |

Both builds enable native compilation for regular expressions through `regexr`.

## Evaluate a script

```rust
use ecmar::{EcmaResult, Realm};

fn main() -> EcmaResult<()> {
    let mut js = Realm::new()?;
    js.eval("const config = JSON.parse('{\"enabled\":true}')")?;
    let enabled = js.eval("config.enabled")?;
    assert_eq!(enabled.as_bool(), Some(true));
    Ok(())
}
```

Each call to `eval` runs a script in the same environment. The second script can read `config` because the first declared it there.

| Result | Rust API | Behavior |
| --- | --- | --- |
| Number | `value.as_number()` | Returns `Some(f64)` for JavaScript numbers. |
| Boolean | `value.as_bool()` | Returns `Some(true)` or `Some(false)` for Booleans. |
| Display text | `js.format_value(value)` | Formats the value for output. |
| Console messages | `js.console_output()` | Returns messages captured across calls in this realm. |

The typed accessors return `None` for other types. For example, `as_number()` distinguishes the number `42` from the string `"42"`.

## Register a Rust callback

The host is the Rust application that embeds ecmar. A host function receives the engine and the arguments from JavaScript.

```rust
use ecmar::{EcmaError, EcmaResult, JsValue, Realm};

fn main() -> EcmaResult<()> {
    let mut js = Realm::new()?;
    js.register_host_fn("supportsVersion", Box::new(|_, args| {
        let version = args.first()
            .and_then(|value| value.as_number())
            .ok_or_else(|| EcmaError::TypeError("Expected a version number".into()))?;
        Ok(JsValue::from_bool(version == 1.0))
    }))?;
    assert_eq!(js.eval("supportsVersion(1)")?.as_bool(), Some(true));
    assert!(js.eval("supportsVersion('1')").is_err());
    Ok(())
}
```

The callback checks the argument before using it. A missing argument or a string raises a JavaScript error. Register each function in every realm that needs it.

## Load modules

```sh
cargo run --quiet --locked --example modules
```

The [module example](../examples/modules.rs) prints `ecmar`. It serves the imported module from memory.

```js
import { name } from './version.js';
console.log(name);
```

1. Rust registers a `ModuleLoader` with `set_module_loader`.
2. Rust calls `eval_module` with the entry name `main.js` and its source.
3. The engine calls `resolve` with the import path and the importing module's name.
4. The loader maps `./version.js` to `version.js`. Its `load` function returns the source for that identifier.
5. The engine runs the module and returns its exports as a namespace object.

The [loader interface](../src/modules.rs) runs synchronously. For network imports, fetch approved sources before evaluation and serve them from a local cache.

## Object lifetime

JavaScript objects belong to one realm. Copy primitive data into Rust before passing it to another realm.

A Rust closure that stores a JavaScript handle does not keep the referenced object alive. For native objects, attach data with `set_host_data`. Report stored JavaScript references through [HostData::trace](../src/property.rs) so the garbage collector can find them.

## Execution limits

```sh
cargo run --quiet --locked --example fuel
```

The [fuel example](../examples/fuel.rs) prints `Script exhausted its budget`. It assigns a small work budget to a loop.

| Control | What it limits |
| --- | --- |
| `VmConfig::fuel` | Work such as function calls and loop repetitions. Fuel has no fixed conversion to time. |
| `Realm::set_watchdog` | The host checks a deadline when the engine calls the watchdog. Blocking callbacks need separate cancellation. |
| `VmConfig::max_heap_bytes` | Tracked heap allocations above the cost of built-in objects. Check total process memory separately. |
| `VmConfig::max_call_depth` | Nested JavaScript calls. Deep recursion can also exhaust the native thread stack. |

## Errors

| Input | Why it stops | What to do |
| --- | --- | --- |
| Script with static imports | `eval` expects a classic script. | Use `eval_module` and install a loader. |
| Unknown function name | The realm lacks the requested binding. | Check the registered name and the realm. |
| Long loop | The engine returns `FuelExhausted`. | Check the loop and assign a budget for the next call with `set_fuel`. |
| Allocation over the configured limit | The engine returns `OutOfMemory`. | Compare `live_bytes()` with `max_heap_bytes()`. |

An error can leave earlier changes in place. Restoring fuel cannot resume an interrupted script. For independent retries, create a new realm and account for any changes the script made through Rust callbacks.

See [Promise callbacks](browser.md) for asynchronous work and [Security](../SECURITY.md) for process isolation.
