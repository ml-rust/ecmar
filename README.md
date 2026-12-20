# ecmar

Standalone pure-Rust ECMAScript engine (`edition = "2024"`, `#![forbid(unsafe_code)]`, zero external dependencies).

## Architecture

- **NaN-boxed 64-bit values**: IEEE-754 `f64` values use their raw bits with canonical positive quiet `NaN` (`0x7ff8_0000_0000_0000`). Tagged `Smi` (`i32`), `bool`, `null`, `undefined`, and typed heap handles use negative quiet `NaN` prefixes.
- **Hidden classes and inline caches**: Every ordinary object stores a shape ID and dense slot vector. Property additions transition along a shared shape tree. Property get/set bytecode instructions attach inline caches transitioning `Uninitialized -> Monomorphic -> Polymorphic -> Megamorphic` and track hits and misses.
- **Tier-0 register bytecode VM**: A compact register interpreter executes closures with lexical upvalue cells, exception handlers, class prototype inheritance, optional chaining, and template literals.
- **Tier-1 hot-path optimizer**: Functions and loops crossing `hot_threshold` promote to Tier-1. Peephole lowering fuses `LoadSmi 1; Add` into `IncLocal` and specializes `Add`/`Lt` into `AddInt`/`LessInt` with generic fallback.
- **Bounded mark-sweep GC**: Every allocation checks `max_heap_bytes` and returns `EcmaError::OutOfMemory` fail-closed when exceeded. Tracing mark-sweep reclaims unreachable objects and upvalue cells and updates `live_bytes`.
- **Cooperative fuel preemption**: Every loop back-edge and function call decrements `fuel` and returns `EcmaError::FuelExhausted` when depleted.
- **Microtasks and standard library**: Includes a FIFO Promise microtask queue backing `Promise` chaining and `async`/`await`, plus `Object`, `Array`, `String`, `Math`, `JSON`, `Map`, `Set`, `console`, and host function registration.

## Build and Test

Copy `.cargo/config.toml.example` to `.cargo/config.toml` so build targets live under `/mnt`.

```bash
cargo clippy --offline --all-targets -- -D warnings
cargo test --offline
RUSTDOCFLAGS="-D warnings" cargo doc --offline --no-deps
```
