# ECMAScript compatibility

ecmar runs JavaScript independently of a browser. Language tests cover syntax and behavior defined by [ECMAScript](https://tc39.es/ecma262/). Browser tests also need a document, events and other web APIs.

## Language features

| Feature | Example or test |
| --- | --- |
| Closures and independent state | [Two counters](../examples/counter.js) |
| ES modules | [Imports from memory](../examples/modules.rs) |
| Promise callbacks | [Browser scheduling](browser.md) |
| Typed arrays and numeric loops | [Typed array implementation](../src/builtins/typed_array.rs) |
| Classes, generators and built-in objects | [Integration tests](../tests/all.rs) |

## Which environment does a script need?

A script can use standard JavaScript and still depend on a particular runtime.

| Script dependency | Where it comes from |
| --- | --- |
| Arrays, promises and regular expressions | JavaScript engine |
| `document`, browser events and layout | Browser |
| Module paths and source files | Application's module loader |
| Node.js packages and built-in modules | A compatible runtime |

If a script fails on a missing global, check which environment supplies it. The [browser guide](browser.md) shows how to expose an application function.

For example, the standalone runner can evaluate a Promise. A script that calls `fetch()` also needs a host that supplies network access. Calling `drain_microtasks()` processes pending Promise callbacks without providing that network service.

## Known language differences

Block-scoped declarations have a known limitation. A nested `let` can incorrectly overwrite an outer binding with the same name. See `language/statements/let-const-block-scope` in the [local suite](../tests/test262.rs).

## Test262

[Test262](https://github.com/tc39/test262) is the upstream ECMAScript test suite. The [bundled cases](../tests/test262.rs) cover a small selection of language behavior. Their pass rate does not measure full Test262 coverage.

For instructions, see [Run the language tests](../CONTRIBUTING.md#run-the-language-tests). For a difference between engines, [report a minimal script](../CONTRIBUTING.md#share-a-script-that-behaves-unexpectedly) with both outputs.
