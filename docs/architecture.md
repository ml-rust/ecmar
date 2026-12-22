# What happens when Rust runs JavaScript?

Follow one line from a script to the number your Rust application receives.

```js
const photo = { width: 240 };
photo.width + 16;
```

The answer is 256. Getting there involves two different kinds of work. First the engine figures out what the source means. Then it executes the instructions, using the values available at that moment.

## From text to instructions

When Rust calls [Realm::eval](../src/runtime.rs), the [lexer](../src/lexer.rs) splits the text into pieces such as the name `photo`, the dot and the name `width`. The [parser](../src/parser/) groups those pieces into a tree that describes the calculation. In this case, reading a property comes before adding 16.

The [compiler](../src/compiler/) turns that tree into a compact sequence of instructions called [bytecode](../src/bytecode.rs). Think of the following as a pencil-and-paper trace. The real instruction names and storage locations can vary.

| Step | Work | Value available afterward |
| --- | --- | --- |
| 1 | Create an object and give it a width | A reference to the photo |
| 2 | Read the photo's width | 240 |
| 3 | Add the gap | 256 |
| 4 | Return the last expression to Rust | A JavaScript number |

The [interpreter](../src/vm/exec.rs) follows the instructions. It keeps intermediate results in numbered slots called registers. These are storage locations managed by the engine. A JavaScript register can hold a different kind of value the next time the same function runs.

## Why the kind of value matters

Change the width from `240` to `"240"`. The same addition now produces the string `"24016"`. A page that reads numbers from form fields can run into exactly this surprise.

ecmar stores each [JavaScript value](../src/value.rs) in 64 bits. Some bit patterns that a floating-point number can spare are used to distinguish values such as booleans, small integers and references to objects. This technique is called *NaN boxing*. An object can contain thousands of properties because only its reference needs to fit in the slot.

## Reading the same property many times

Now imagine adding the widths of a thousand photos. Many of the objects were probably created with the same properties in the same order.

```js
const photos = [{ width: 240, height: 160 }, { width: 320, height: 200 }];
let total = 0;
for (const photo of photos) {
    total += photo.width;
}
total;
```

An object [shape](../src/shape.rs) describes where its properties live. Two photos can share a shape even if their widths differ. At the line that reads `photo.width`, the engine can remember a shape and the position of the width within it. This short record is an [inline cache](../src/ic.rs).

On the next photo, the engine checks the shape before reusing the position. It still reads the new value, so the result here is 560. If the next object has a different layout, the engine can look up the property again.

## When does compilation help?

Finding a faster way to run a loop costs time. For a small calculation that runs once, that cost can outweigh the savings. For a loop that processes the same kind of data repeatedly, the savings can add up.

[Tier 1](../src/tier1.rs) is a second version of the bytecode that can use instructions tailored to common operations such as adding integers. The engine retains a general path for inputs that don't fit those assumptions, such as the string width above.

With the optional [Cranelift JIT](../src/jit/), ecmar can also generate instructions for the processor itself. This is called just-in-time compilation. The [benchmark guide](performance.md) explains how to tell whether native code actually ran.

## What happens to the photos afterward?

The [garbage collector](../src/heap.rs) reclaims storage for objects that the program can no longer reach. A global array can keep its photos alive across calls to `eval`. A pending Promise callback can also keep an object alive if it still needs that object.

Rust extensions that retain JavaScript objects need to make those references visible to the collector. See [keeping values between calls](embedding.md#choose-what-to-keep-between-calls) before storing a handle in a native object.
