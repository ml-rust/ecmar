# Inside ecmar

ecmar implements JavaScript from source text to machine code. Its interpreter can start a script as soon as the compiler produces bytecode. For frequently used code, the engine can spend more time on compilation to reduce the cost of later calls.

## From source to execution

```mermaid
flowchart LR
    source[JavaScript] --> parser[Parser]
    parser --> compiler[Bytecode compiler]
    compiler --> vm[Interpreter]
    vm --> opt[Optimized bytecode]
    vm -. Optional JIT .-> native[Native code]
    native -. Fallback .-> vm
```

The [parser](../src/parser/) determines how expressions and statements fit together. The [compiler](../src/compiler/) turns that structure into [bytecode](../src/bytecode.rs), a sequence of instructions for the interpreter.

Each function call has its own numbered storage slots, called registers. A register can hold a number on one call and a string on the next. That flexibility affects which shortcuts the engine can take.

## How the engine learns from repeated calls

Consider a function that reads a property and adds one.

```js
function increment(item) {
    return item.value + 1;
}

increment({ value: 41 });   // 42
increment({ value: 99 });   // 100
increment({ value: "9" });  // "91"
```

The first two calls suggest two shortcuts. The third shows why the engine must check each assumption separately.

**Property location.** Objects with the same layout can share a [shape](../src/shape.rs). At the read of `item.value`, an [inline cache](../src/ic.rs) remembers the shape and the property's location. If the shape matches, the engine reads the current value directly. It can reuse that location even when the value changes.

**Addition.** When both operands are integers, [optimized bytecode](../src/tier1.rs) can use an integer instruction. The third call supplies a string. JavaScript requires concatenation here, so the engine needs the general addition operation.

These decisions happen at individual operations. A property lookup can still take its shortcut when the addition cannot.

## When native compilation pays off

The interpreter runs bytecode directly. The optional just-in-time compiler (JIT) uses [Cranelift](../src/jit/) to produce instructions for the processor.

Compilation takes time. A short script can finish before it recovers that cost. A loop can reuse the same compiled code thousands of times within one call. This is why ecmar tracks repeated loops as well as function calls.

The interpreter also provides a fallback. If native code encounters a value it cannot handle, execution can continue in the interpreter.

## What stays in memory

Each [JavaScript value](../src/value.rs) fits in 64 bits. ecmar uses spare floating-point bit patterns to represent values such as Booleans and object references. This technique is called *NaN boxing*. The objects themselves live on the heap.

A function can return while its local variables remain in use. In the [counter example](../examples/counter.js), each returned function keeps its own count between calls. A pending Promise callback can likewise keep a document object alive after a script finishes.

The [garbage collector](../src/heap.rs) follows references from live values and reclaims objects it can no longer reach. Rust extensions that retain JavaScript objects must expose those references to the collector. See [object lifetime](embedding.md#object-lifetime).

## Explore further

- [Inspect a running script](performance.md#inspect-a-running-script) to see which execution paths it used.
- [Browser integration](browser.md) explains how JavaScript properties connect to native objects.
- [Embedding in Rust](embedding.md) covers realms, callbacks and resource limits.
