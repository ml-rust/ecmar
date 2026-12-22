# Add JavaScript to a Rust application

Imagine a photo viewer that lets a designer change how a gallery lays out its photos. Rust knows the window width. The designer can change a JavaScript formula without rebuilding the viewer. We'll pass the width into JavaScript, read the answer as a Rust number and decide what to do when a script fails.

## Add ecmar to an application

Start in the directory containing your ecmar checkout. These commands create a new application beside it.

```sh
cargo new photo-viewer
cd photo-viewer
cargo add --path ../ecmar
```

If you already have an application, run only the last command from that project, adjusting the path to your checkout. Cargo records the path in your application's `Cargo.toml`. Anyone building the project will need the library at that location.

## Let JavaScript call Rust

Replace `src/main.rs` in the new application with this program.

```rust
use ecmar::{JsValue, Realm};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let width = 640;
    let mut page = Realm::new()?;
    page.register_host_fn(
        "pageWidth",
        Box::new(move |_, _| Ok(JsValue::from_int(width))),
    )?;

    let result = page.eval("Math.max(1, Math.floor((pageWidth() + 16) / 256))")?;
    match result.as_number() {
        Some(columns) => println!("Columns: {columns}"),
        None => println!("Expected a number, got {}", page.format_value(result)),
    }
    Ok(())
}
```

Run `cargo run`. You should see `Columns: 2`. Change `width` to `1024` and the same calculation returns four.

The calculation reserves 240 pixels per photo and 16 pixels between neighbors. Dividing by 256 counts one gap too many at the end of the row, so the formula adds 16 pixels back first. Rounding down keeps partial photos out of the count.

The Rust program is the **host**. It chooses the name `pageWidth` and supplies the code that runs when JavaScript calls it. The two underscores stand for the engine and the list of arguments. This function needs neither. The closure captures a copy of the width, so it always returns the same value for this window.

For a function that accepts input, check that the argument exists and has the expected type. For example, use `args.first().and_then(|value| value.as_number())` and return `EcmaError::TypeError` for a missing or nonnumeric argument. Decide separately whether zero, negative numbers or infinity make sense for your application.

## Keep the script in a file

In the example above, replace the line starting with `let result` with these two lines.

```rust,ignore
let source = std::fs::read_to_string("layout.js")?;
let result = page.eval(&source)?;
```

Create `layout.js` next to the application's `Cargo.toml`.

```js
const photoWidth = 240;
const gap = 16;
Math.max(1, Math.floor((pageWidth() + gap) / (photoWidth + gap)));
```

Run the application from the project directory. Change the photo width to 320 and run again. At 640 pixels, the second photo now needs an extra 16 pixels for the gap, so the answer becomes one. For an application that reports file and script errors separately, see [the file runner](../examples/run_file.rs).

## Choose what to keep between calls

A realm remembers global declarations. Evaluate setup code once, then call a function repeatedly with different inputs. This avoids declaring the same constant each time.

```rust
use ecmar::{EcmaResult, Realm};

fn main() -> EcmaResult<()> {
    let mut page = Realm::new()?;
    page.eval("function rows(count) { return Math.ceil(count / 4); }")?;
    assert_eq!(page.eval("rows(14)")?.as_number(), Some(4.0));
    assert_eq!(page.eval("rows(20)")?.as_number(), Some(5.0));
    Ok(())
}
```

Use `as_number()` and `as_bool()` when your application needs a specific type. Use `format_value` for human-readable output. A string containing `"4"` and the number `4` can look identical when printed.

JavaScript objects belong to their original realm. Copy the data you need into Rust values before switching realms. If you build native objects that retain JavaScript references, attach their data with `set_host_data` and tell the collector about those references through [HostData::trace](../src/property.rs). Keeping a copy of an object handle in a Rust closure alone cannot keep the object alive.

## Load modules

Use `eval` for an ordinary script. For a file with `import` or `export`, use `eval_module`. Its result is an object containing the module's exports.

For example, if `app/main.js` imports `./layout.js`, your application decides where to find that file. Implement [ModuleLoader](../src/modules.rs) and install it with `set_module_loader`. The engine asks `resolve` to turn the import and its referring file into one identifier, then asks `load` for the source. An application that ships two scripts can serve both from a fixed map and reject every other name. The loader runs synchronously, so a slow read delays the script.

## Handle an error or a runaway loop

Run `cargo run --locked --example fuel` from the ecmar checkout. The [example](../examples/fuel.rs) gives a long loop a small allowance and prints `Script exhausted its budget` when it runs out.

| What you observe | What to check |
| --- | --- |
| A syntax error | Inspect the source passed to `eval`. If it contains imports, use the module API. |
| A function name is unknown | Register the function in the same realm before evaluating the script. |
| A console message is missing | Read `console_output()`. For Promise callbacks, [run pending jobs](browser.md) first. |
| The script runs too long | Set `VmConfig::fuel` for a work budget or use `set_watchdog` to check a deadline. A blocking Rust function needs its own cancellation mechanism. |
| The engine reports `OutOfMemory` | Check `live_bytes()` and `max_heap_bytes()`. The configured allowance is added after the built-in objects are created. It covers tracked heap usage, only part of the process's memory. |

A budget counts work such as calls and loop repetitions. It has no fixed conversion to milliseconds. Restoring fuel with `set_fuel` lets you start another evaluation. It cannot resume the one that stopped.

Changes a script made before an error may survive. If a half-finished operation would be harmful, collect proposed changes in Rust and apply them only after the script and any required callbacks succeed. See the [security guide](../SECURITY.md) for the limits of this approach.
