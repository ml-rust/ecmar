# ECMAScript conformance checks

Run the local regression cases with output visible.

```sh
cargo test --locked --release --test test262 -- --nocapture
```

The local suite contains 86 hand-selected Test262-style cases. A default-feature release run passed 85, including 23/24 language, 40/40 built-ins, 16/16 intl402 and 6/6 annexB cases. These counts describe local coverage only. No upstream Test262 pass rate has been measured here.

The known failure is `language/statements/let-const-block-scope`. The outer binding reads as 2 where the case expects 1. The harness reports that specific failure in the totals and fails on any other unexpected result. Remove the exception in `tests/test262.rs` when fixing lexical shadowing.

## External diagnostic run

Use a trusted local checkout and record its revision alongside the engine commit and build flags. The ignored test expects a checkout containing a `test/` directory.

```sh
export TEST262_DIR=/path/to/test262
git -C "$TEST262_DIR" rev-parse HEAD
cargo test --locked --release --test test262 test262_external_suite -- --ignored --exact --nocapture
```

The runner sorts JavaScript paths, excludes `_FIXTURE.js` files and evaluates each file once in a fresh realm. It prints directory totals and up to 20 failures. Missing inputs, read errors, empty discovery and case failures fail the command. There is no per-file process isolation or timeout. A crash or hang can prevent a complete report.

Interpret results as diagnostics. The frontmatter parser supports a subset of YAML. The runner uses a small assertion preamble, ignores requested harness includes and feature lists, and omits the usual strict and non-strict pair for ordinary scripts. Module resolution and host hooks are limited. Negative cases rely on error matching with incomplete phase checks. Async checks drain microtasks and inspect completion flags. These differences can cause both false passes and false failures.
