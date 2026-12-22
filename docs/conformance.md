# Will my JavaScript run in ecmar?

Start with the smallest part of your script that matters to your application. A calculator might depend on rounding. A page might depend on the order of Promise callbacks. Testing that behavior directly tells you more about your use case than a single compatibility percentage.

## Check a language feature

Save this example as `scope.js` in the ecmar checkout.

```js
let width = 640;
{
    let width = 320;
    console.log("inside", width);
}
console.log("outside", width);
```

Run `cargo run --locked --example run_file -- scope.js`. If you have Node.js installed, compare the two console messages with `node scope.js`. The ecmar example also prints the final expression's value.

JavaScript gives each `let` declaration its own scope. The inner width should be 320 and the outer width should remain 640. The inner name temporarily hiding the outer one is called *shadowing*. If both lines print 320, the engine has incorrectly changed the outer value.

The [local test suite](../tests/test262.rs) exercises this case under `language/statements/let-const-block-scope`. It reports a specific known failure separately, so a successful Cargo test run alone doesn't tell you whether this case passed. Run the following command to see the details for your checkout.

```sh
cargo test --locked --release --test test262 test262_embedded_conformance_suite -- --exact --nocapture
```

## Check what the script expects from its surroundings

If a script works in a browser but fails in ecmar, look at the first failing line. A missing `document` means the script expects a browser to supply page elements. A missing `require` may mean it expects Node.js module loading. A missing Promise message may mean your application still needs to [run queued callbacks](browser.md).

When reporting a language difference, include the smallest script that shows it, both outputs, the engine versions and whether you enabled the `jit` feature. The [contribution guide](../CONTRIBUTING.md) explains where to send it.

## What Test262 measures

ECMAScript is the standard behind JavaScript. [Test262](https://github.com/tc39/test262) is a collection of small programs that check behavior specified by that standard. The cases bundled with ecmar are a small local selection in the same style. Their results describe only those cases.

If you're comparing engines, record the upstream revision, the set of files attempted, any skipped cases and how each file ran. Two percentages based on different sets of tests can be misleading.

### Run the external tests

Set `TEST262_DIR` to a trusted checkout containing the upstream `test/` directory. Run these commands from the ecmar repository.

```sh
export TEST262_DIR=/path/to/test262
git -C "$TEST262_DIR" rev-parse HEAD
cargo test --locked --release --test test262 test262_external_suite -- --ignored --exact --nocapture
```

The runner prints totals by directory and details for up to 20 failures. It skips files ending in `_FIXTURE.js`, which provide inputs to other tests. Missing files, an empty suite or failed cases cause the command to fail. Each test gets a fresh JavaScript environment, but the tests share a process and have no per-file timeout. A crash or hang can interrupt the run.

Treat the output as a diagnostic. The runner reads only part of each test's instructions. It supplies its own assertion helpers, omits requested helper files and runs ordinary scripts once instead of testing both strict and non-strict modes. It can also miss the distinction between an error while parsing and one during execution. These differences can produce false successes and failures.
