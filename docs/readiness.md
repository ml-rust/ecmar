# Public readiness review

Development snapshot based on `a98c750`, including the public documentation and harness changes. The repository is suitable for experimental evaluation. Production browser use needs additional correctness, isolation and reliability work.

## Findings to address

| Priority | Observation | Next check |
| --- | --- | --- |
| High | The default debug test process aborted in `recursion_depth_and_json_guards` on Linux x64. A 32 MiB test stack let it complete. | Run `cargo test --locked --test all recursion_depth_and_json_guards -- --exact` with the default stack. Isolate the recursive path and verify graceful errors before dropping the workaround. |
| High | The local block-scoping case returns 2 instead of 1. | Fix lexical binding resolution and remove the [specific exception](../tests/test262.rs). |
| High | Native boundaries exist in both feature configurations. | Review the safety invariants below and test callback reentry, GC and cancellation before executing untrusted pages. |
| Medium | The external conformance adapter implements only a subset of the upstream harness. | Follow the [conformance notes](conformance.md) before publishing a percentage. |
| Medium | A shared host and different warm-call paths limit performance comparisons. | Repeat the [baseline](performance.md) with matched call paths and JIT counters. |

## Native boundaries

The crate denies unsafe code by default and permits local exceptions. Start with [realm callbacks](../src/runtime.rs), [VM state](../src/vm/state.rs), [execution](../src/vm/exec.rs) and [operations](../src/vm/ops.rs). Check pointer lifetimes across nested calls, collection and register storage growth. The default dependency graph also enables native code in regexr.

With `jit`, review [executable mappings](../src/jit/exec_mem.rs), [background compilation](../src/jit/bg.rs) and [runtime helpers](../src/jit/runtime.rs) together. Confirm that code and referenced data outlive every call and that fallback restores interpreter state. This inventory is a starting point for a safety review.

## Verification scope

- On Linux x64 with Rust 1.100.1, formatting, Clippy with warnings denied, rustdoc with warnings denied and both [test configurations](../CONTRIBUTING.md) passed with the larger stack. The external Test262 test is ignored by default. Minimum Rust versions remain for CI.
- A scan of 190 commits found no common secret patterns. Review public author metadata before publishing. Local credentials and workspace settings are excluded from the package.
- A cached RustSec check reported no known advisories. Refresh the database before release. The local check could not confirm current advisory coverage.
- No production browser integration, independent security assessment or cross-platform qualification is claimed.
