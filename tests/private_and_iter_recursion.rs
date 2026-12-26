//! Regression tests for private members on built-in subclasses and recursive iterator spread.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::*;

fn eval_str(src: &str) -> String {
    let mut r = Realm::new().unwrap();
    let v = r.eval(src).unwrap();
    r.format_value(v)
}

#[test]
fn private_members_on_all_builtin_subclasses() {
    let src = r#"
var o = [];
[
  Object,
  Array,
  Map,
  Set,
  WeakMap,
  WeakSet,
  WeakRef,
  Promise,
  Error,
  TypeError,
  RegExp,
  Date,
  Uint8Array,
  Float64Array,
  ArrayBuffer,
  DataView,
  Function,
  Number,
  String,
  Boolean,
  FinalizationRegistry,
  AggregateError,
].forEach(function (B) {
  var a =
    B === Promise
      ? function () {}
      : B === WeakRef
        ? {}
        : B === FinalizationRegistry
          ? function () {}
          : B === ArrayBuffer
            ? 8
            : B === DataView
              ? new ArrayBuffer(8)
              : B === AggregateError
                ? []
                : undefined;
  class K extends B {
    #m() {
      return 5;
    }
    #f = 6;
    static has(x) {
      return #f in x;
    }
    get #g() {
      return 7;
    }
    pub = 8;
    r() {
      return "" + this.#m() + this.#f + this.#g + this.pub + K.has(this) + (this instanceof B);
    }
    set() {
      this.#f++;
      return this.#f;
    }
  }
  var k = a === undefined ? new K() : new K(a);
  o.push(B.name + " " + k.r() + k.set() + Object.keys(k));
});
o.join("\n");
"#;
    let got = eval_str(src);
    let expected = [
        "Object 5678truetrue7pub",
        "Array 5678truetrue7pub",
        "Map 5678truetrue7pub",
        "Set 5678truetrue7pub",
        "WeakMap 5678truetrue7pub",
        "WeakSet 5678truetrue7pub",
        "WeakRef 5678truetrue7pub",
        "Promise 5678truetrue7pub",
        "Error 5678truetrue7pub",
        "TypeError 5678truetrue7pub",
        "RegExp 5678truetrue7pub",
        "Date 5678truetrue7pub",
        "Uint8Array 5678truetrue7pub",
        "Float64Array 5678truetrue7pub",
        "ArrayBuffer 5678truetrue7pub",
        "DataView 5678truetrue7pub",
        "Function 5678truetrue7pub",
        "Number 5678truetrue7pub",
        "String 5678truetrue7pub",
        "Boolean 5678truetrue7pub",
        "FinalizationRegistry 5678truetrue7pub",
        "AggregateError 5678truetrue7pub",
    ]
    .join("\n");
    assert_eq!(got, expected);
}

#[test]
fn private_bag_entries_are_collected() {
    let mut r = Realm::new().unwrap();
    r.eval(
        r#"
class K extends Array {
  #p = new Uint8Array(1024);
  size() {
    return this.#p.byteLength;
  }
}
function churn(n) {
  let total = 0;
  for (let i = 0; i < n; i++) {
    const k = new K();
    total += k.size();
  }
  return total;
}
churn(10);
"#,
    )
    .unwrap();
    r.collect_garbage();
    let baseline = r.live_bytes();

    let v = r.eval("churn(500);").unwrap();
    assert_eq!(r.format_value(v), "512000");
    r.collect_garbage();
    let after = r.live_bytes();

    // 500 live instances would hold > 500 KiB of Uint8Array buffers alone.
    assert!(
        after < baseline + 64 * 1024,
        "expected private bags to be collected: baseline={baseline}, after={after}"
    );
}

#[test]
fn recursive_iterator_spread_and_consumers() {
    let src = r#"
var d = 0;
var o = {
  [Symbol.iterator]() {
    d++;
    if (d > 3) return [7][Symbol.iterator]();
    return [...o][Symbol.iterator]();
  }
};
var spread = [...o].join() + " " + d;

d = 0;
var forOfOut = [];
for (var x of o) forOfOut.push(x);
var forOf = forOfOut.join() + " " + d;

d = 0;
var [first] = o;
var destructure = first + " " + d;

d = 0;
var arrayFrom = Array.from(o).join() + " " + d;

[spread, forOf, destructure, arrayFrom].join("|");
"#;
    assert_eq!(eval_str(src), "7 4|7 4|7 4|7 4");
}
