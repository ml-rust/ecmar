# Contributing to ecmar

## Share a script that behaves unexpectedly

Save the smallest example you can as `case.js`. Remove any private information. In the ecmar checkout, run it with the file runner.

```sh
cargo run --locked --example run_file -- case.js
```

[Open an issue](https://github.com/ml-rust/ecmar/issues/new) with the script, the output you saw and the output you expected. Include the operating system, `rustc --version`, the revision from `git rev-parse HEAD` and any features you enabled. If the result differs in another engine, include the command and version you used there.

For possible security issues, [report privately](SECURITY.md) and leave sensitive details out of public issues.

## Find the right part of the code

- For a script that fails to parse, start with the [parser](src/parser/).
- For an unexpected value, follow the [execution guide](docs/architecture.md) from source to execution.
- For a missing Promise callback, compare your code with [the browser example](examples/browser_turn.rs).
- For a documentation fix, run the instructions from the perspective of a new reader. The [GitHub introduction](README.md) and [crate overview](CRATE.md) serve different audiences.

## Test a change

Use stable Rust with rustfmt and Clippy. Run `cargo test --locked --test all test_name` to select an integration test by part of its name. For a change to JavaScript behavior, add a small test that would have caught the problem.

The deep recursion test can overflow a debug test thread's default stack. These shell commands give test threads 32 MiB for this session. The setting does not fix recursion limits in an application that embeds ecmar.

```sh
export RUST_MIN_STACK=33554432
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps
```

To exercise the optional JavaScript compiler, repeat the checks with the `jit` feature.

```sh
cargo clippy --locked --all-targets --features jit -- -D warnings
cargo test --locked --features jit
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --features jit
```

## Run the language tests

The local cases run without a separate Test262 checkout. Use this command to see the individual discrepancies and totals.

```sh
cargo test --locked --release --test test262 test262_embedded_conformance_suite -- --exact --nocapture
```

## Send a pull request

Describe the observable change and how you checked it. For a speed improvement, include the [benchmark command](docs/performance.md), hardware and before-and-after results. For changes to unsafe Rust or generated machine code, explain what keeps the operation valid and how you tested error paths.

Please follow the [code of conduct](CODE_OF_CONDUCT.md). Contributions are accepted under the project's [Apache License 2.0](LICENSE).
