# Measuring ecmar performance

If your application runs a short script once per document, start with the **fresh** column. If it repeatedly calls the same function, look at **warm**. Both are measurements of JavaScript work. Neither includes loading a web page, laying it out or drawing it.

## Try one comparison

You need Cargo and Node.js. The first command builds an optimized copy of the benchmark program. The second runs a single workload in ecmar and V8, the JavaScript engine in Node.js.

```sh
cargo build --locked --release --example perf_bench
node scripts/bench_vs_v8.mjs --bin "${CARGO_TARGET_DIR:-target}/release/examples/perf_bench" --filter B01 --no-jit --no-jsc --no-lumen
```

These commands use a Unix shell. If you set a custom build directory in Cargo's configuration, substitute the actual executable path after `--bin`.

Read the checksum first. It summarizes the answer the script returned. If engines disagree, investigate the result before comparing speed. When the results agree, lower elapsed time is better. A ratio of 2 means ecmar took twice as long as V8 for that case.

## Run the full comparison

```sh
cargo build --locked --release --example perf_bench
bench="${CARGO_TARGET_DIR:-target}/release/examples/perf_bench"
node scripts/bench_vs_v8.mjs --bin "$bench" --no-jit --no-jsc --no-lumen
```

To see whether compiling JavaScript to machine code helps, rebuild with the just-in-time compiler (JIT) and enable it in the benchmark. Check the compilation and execution counters before attributing timing changes to generated code.

```sh
cargo build --locked --release --features jit --example perf_bench
bench="${CARGO_TARGET_DIR:-target}/release/examples/perf_bench"
node scripts/bench_vs_v8.mjs --bin "$bench" --jit --no-jsc --no-lumen
"$bench" --jit --warm --profile --filter B01
```

Add `--sync-jit` to measure synchronous compilation separately. Both tools accept `--filter` with an ID or name substring. Keep the full output, exit code, commit, tool versions, CPU and flags. Discard runs with errors or mismatches. Repeat runs on an idle host and inspect individual cases before drawing conclusions.

## How to read a past run

All [24 shared checksums](interpreter-v8.txt) agreed in a single interpreter run during development based on a98c750. The host ran Linux x64 on an AMD EPYC 9V45 with rustc 1.100.1, Node 22.24.0 and V8 12.4.254.21-node.57. V8 used its default optimization settings.

| Sum of medians for B01–B24 | ecmar without JIT | V8 | ecmar time / V8 time |
| --- | ---: | ---: | ---: |
| Fresh | 440.681 ms | 107.673 ms | 4.1× |
| Warm | 445.417 ms | 16.703 ms | 26.7× |

Each row sums per-workload medians from five timed samples after one untimed execution. Longer cases have more influence. The host was shared and CPU frequency and competing work were uncontrolled. These numbers describe synthetic workloads only. They provide no estimate of browser page latency, native JIT speed or a regression threshold.

## Timing boundaries

- Fresh runs create a new realm or context outside the timer, then time source evaluation including the initial call. V8 can reuse cached code within the process.
- Warm runs reuse state. ecmar evaluates `run();` each time while V8 calls a function directly. The difference in dispatch overhead matters for short cases.
- The Rust example additionally runs B25, a test that includes creating 20 realms and registering host functions in both modes. It has no Node counterpart and is excluded from the table.
- Rust reports the final measured sample's counters, cumulative within a reused realm. B25 aggregates counters and reports peak live bytes across its realms. Live bytes measure engine accounting, independent of the memory the operating system reports for the whole process.
- Rust and JavaScript maintain separate workload definitions. Review both when changing a case. Matching checksums verify the observed return value only.

## Other engines

Use `--lumen /path/to/lumen-cli` in place of `--no-lumen` or `--jsc /path/to/jsc` in place of `--no-jsc` with compatible standalone shells. Record their exact revisions and check for unsupported workloads before comparing totals. The observation above covers only ecmar and Node.js.
