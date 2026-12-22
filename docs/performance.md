# Benchmark JavaScript execution

The Rust benchmark runs JavaScript workloads in ecmar. The comparison script runs shared workloads in Node.js using V8.

Run the commands from the ecmar checkout in a Unix shell. The Rust benchmark requires Cargo. Only the comparison script requires Node.js.

## Compare the interpreter and JIT

Run both modes with the same release executable.

```sh
cargo build --locked --release --features jit --example perf_bench
bench="${CARGO_TARGET_DIR:-target}/release/examples/perf_bench"
node scripts/bench_vs_v8.mjs --bin "$bench" --no-jit --no-jsc --no-lumen
node scripts/bench_vs_v8.mjs --bin "$bench" --jit --no-jsc --no-lumen
```

## Browser workload

B25 measures the cost of repeatedly creating JavaScript environments and calling Rust functions.

```sh
cargo run --locked --release --example perf_bench -- --no-jit --filter B25
```

Each sample creates 20 realms. Rust registers functions that simulate document queries and changes to elements. JavaScript calls those functions during the timed run.

The reported time includes realm creation, function registration and script execution. The functions perform arithmetic instead of accessing a document. The measurement excludes layout and painting. B25 has no V8 counterpart in the comparison script.

## Compare a JavaScript loop with V8

Build the release executable and run B01.

```sh
cargo build --locked --release --example perf_bench
bench="${CARGO_TARGET_DIR:-target}/release/examples/perf_bench"
node scripts/bench_vs_v8.mjs --bin "$bench" --filter B01 --no-jit --no-jsc --no-lumen
```

If Cargo uses a custom target directory, set `bench` to the executable there.

| Column | Interpretation |
| --- | --- |
| Checksum | The script's numeric result. Check mismatches before comparing times. |
| Fresh | Evaluation in a new environment. The timer excludes environment creation for shared workloads. |
| Warm | Repeated calls in the same environment. |
| Ratio | ecmar time divided by V8 time. A value of 2 means ecmar took twice as long. |

Each case runs once before timing. The table reports the median of five timed samples. V8 can reuse compiled code across contexts in one process.

Warm runs include different call overheads. ecmar evaluates `run();` for each sample. V8 calls the function directly. This difference matters most for short calls.

## Inspect a running script

The [inspection example](../examples/inspect.rs) reports how the engine ran a script. Without a file argument, it runs the same loop in both builds.

```sh
cargo run --quiet --locked --example inspect
cargo run --quiet --locked --features jit --example inspect
```

| Counter | What it tells you |
| --- | --- |
| Bytecode instructions | Work the interpreter performed. Native processor instructions do not count here. |
| Tier 1 compilations | Functions that reached optimized bytecode. |
| Native compilations | Functions the JIT compiled to machine code. |
| Native executions | How often the engine entered native code. A compiled function can remain unused. |
| Garbage collections | Completed collection cycles. |
| Tracked heap bytes | Memory the engine accounts for at the end of the run. Total process memory includes other allocations. |

To inspect an individual script, pass its path after `--`.

```sh
cargo run --quiet --locked --features jit --example inspect -- examples/counter.js
```

A lower bytecode count can mean the processor ran more native code. Compare elapsed times separately.

## Benchmark options

| Option | Effect |
| --- | --- |
| `--filter B01` | Select workloads by identifier or part of a name. Omit the filter for the full suite. |
| `--no-jit` | Run JavaScript through the interpreter. |
| `--jit` | Request native execution in a build with the `jit` feature. |
| `--sync-jit` | Compile synchronously instead of using background compilation. |
| `--profile` | Print execution counters in the Rust benchmark. |
| `--lumen /path/to/lumen-cli` | Supply a compatible Lumen executable to the Node.js script. |
| `--jsc /path/to/jsc` | Supply a JavaScriptCore shell to the Node.js script. |
| `--no-lumen`, `--no-jsc` | Disable automatic discovery of the corresponding shells. |

For reproducible comparisons, record the engine revisions, hardware, build features and command. Keep the individual results. Long workloads contribute more to the total than short ones.

[Workload definitions](../examples/perf_bench.rs) · [Comparison script](../scripts/bench_vs_v8.mjs)
