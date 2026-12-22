# Contributing to ecmar

For bugs, include a minimal script, expected and actual results, platform, Rust version and enabled features. Follow [the security policy](SECURITY.md) for sensitive reports.

The default build targets Rust 1.95. The locked Cranelift dependencies for `jit` require Rust 1.97 or newer. Use stable Rust with rustfmt and Clippy for development.

```sh
# The recursion guard test needs a larger thread stack in debug builds.
export RUST_MIN_STACK=33554432
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps
cargo clippy --locked --all-targets --features jit -- -D warnings
cargo test --locked --features jit
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --features jit
```

Keep pull requests focused. Add regression coverage for observable changes and describe the checks you ran. For engine optimizations, compare results with and without the JIT and include the benchmark command and hardware. Explain safety invariants when changing native code generation or unsafe code.

Please follow the [code of conduct](CODE_OF_CONDUCT.md). Contributions are accepted under the project's [Apache License 2.0](LICENSE).
