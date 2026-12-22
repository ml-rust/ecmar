# How ecmar runs a script

Follow `realm.eval("const point = { x: 41 }; point.x + 1")` through the engine.

1. [Realm](../src/runtime.rs) installs built-ins when the realm is created.
   Each call to `eval` enters [Vm::eval_source](../src/vm/state.rs).
2. The [lexer](../src/lexer.rs) and [parser](../src/parser/) turn source
   into an [AST](../src/ast.rs). The [compiler](../src/compiler/) emits
   [register bytecode](../src/bytecode.rs) grouped into function prototypes.
3. The VM adjusts prototype IDs to coexist with previously loaded code.
   The [interpreter](../src/vm/exec.rs) runs the entry prototype, creates
   the object, reads its property and adds one.
4. Rust receives a [JsValue](../src/value.rs). Here the answer is numeric.
   A Promise reaction scheduled during execution would instead run at a
   host [microtask checkpoint](../src/vm/promise.rs).

## What a repeated property read can reuse

A 64-bit NaN-boxed value can hold a number, a tagged primitive or a typed
heap handle. For ordinary objects, [shapes](../src/shape.rs) describe
property layouts. Objects that add properties in the same order can share
a shape while keeping different values in their own slots.

At a repeated read site such as `point.x` inside a loop, an
[inline cache](../src/ic.rs) can associate the observed shape with a slot.
The shape check lets the VM reuse that location even when the value changes.
Sites observing many layouts can progress from monomorphic to polymorphic
and eventually megamorphic. Inspect `Realm::stats()` when investigating a
workload.

## What changes when code gets hot

The default build starts with Tier-0 bytecode. [Tier-1](../src/tier1.rs)
specializes operations such as addition for small integers with a generic
fallback. It can also fuse a load of one and an addition into an increment
when the temporary is safe to eliminate. A closure capturing that temporary
can prevent fusion.

The optional `jit` feature adds [Cranelift native compilation](../src/jit/).
Its baseline compiler, optimized code, executable memory and bailout paths
are separate from Tier-1 bytecode optimization. To compare behavior, run
the same example with and without `--features jit`. A short example may
finish before it becomes hot enough to compile.

## What survives collection

The [heap](../src/heap.rs) uses mark-and-sweep collection. Reachability
determines which objects and captured variables survive. For example,
a queued Promise reaction needs its handler and argument to survive until
the host drains the queue. Native objects can expose their own references
through [HostData::trace](../src/property.rs).

See [embedding](embedding.md) for heap accounting and cooperative execution
limits, and [browser integration](browser.md) for document lifetimes.
