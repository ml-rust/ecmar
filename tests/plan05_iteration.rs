//! Integration tests for Plan 05 item C (array & generic iteration / C3).

use ecmar::{EcmaResult, Realm, VmConfig};

fn run_with_config(source: &str, config: VmConfig) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    let value = realm.eval(source)?;
    Ok(realm.format_value(value))
}

fn modes() -> [(&'static str, VmConfig); 3] {
    [
        (
            "interpreter",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
        ),
        ("default", VmConfig::default()),
        (
            "sync_jit",
            VmConfig {
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
    ]
}

const SEM_ITER_SPREAD_SCRIPT: &str = r#"
const N = 400;
const out = [];
const P = (n, f) => {
  let r;
  try {
    r = f();
  } catch (e) {
    r = "throw " + e.name;
  }
  out.push(n + " | " + (typeof r === "string" ? r : JSON.stringify(r)));
};
P("spread holes", () => {
  const a = [...[1, , 3]];
  const b = [...Array(3)];
  return [1 in a, Object.keys(b).length, b.map(() => 1)];
});
P("spread holes hot", () => {
  let r;
  for (let i = 0; i < N; i++) {
    const h = [1, , 3];
    r = [...h];
  }
  return 1 in r;
});
P("rest holes", () => {
  const [a, ...r] = [1, , 3];
  return 0 in r;
});
P("from holes", () => [
  1 in Array.from([1, , 3]),
  0 in Array.of(undefined),
  1 in ((...r) => r)(...[1, , 3]),
]);
P("it.next in loop", () => {
  let r;
  for (let k = 0; k < N; k++) {
    r = [];
    const it = [1, 2, 3, 4, 5, 6][Symbol.iterator]();
    for (const x of it) {
      r.push(x);
      it.next();
    }
  }
  return r;
});
P("it partially used", () => {
  let r;
  for (let k = 0; k < N; k++) {
    r = [];
    const it = [1, 2, 3, 4, 5][Symbol.iterator]();
    it.next();
    for (const x of it) {
      r.push(x);
      if (x == 3) break;
    }
    r.push(...it);
  }
  return r;
});
P("it break resume", () => {
  const it = [1, 2, 3, 4, 5].values();
  const r = [];
  for (const x of it) {
    r.push(x);
    break;
  }
  for (const x of it) {
    r.push(x);
    break;
  }
  const [q] = it;
  r.push(q);
  return r.concat([...it]);
});
P("entries/keys", () => {
  let r;
  for (let k = 0; k < N; k++) {
    r = [];
    for (const [i, x] of ["a", "b"].entries()) r.push(i + x);
    for (const i of [7, 8].keys()) r.push(i);
  }
  return r;
});
P("exhausted then push", () => {
  const a = [1];
  const it = a.values();
  for (const x of it);
  a.push(2);
  return [it.next(), it.next()];
});
P("exhausted hot", () => {
  let r;
  for (let k = 0; k < N; k++) {
    const a = [1, 2];
    const it = a.values();
    for (const x of it);
    a.push(5);
    r = it.next();
  }
  return r;
});
P("iter with gc", () => {
  let bad = 0;
  for (let k = 0; k < 3000; k++) {
    let s = 0;
    for (const x of [1, 2, 3, 4]) {
      const g = [];
      for (let j = 0; j < 20; j++) g.push({ j });
      s += x;
    }
    if (s !== 10) bad++;
  }
  return bad;
});
P("Array subclass plain", () => {
  class A extends Array {}
  const a = new A();
  a.push(1, 2);
  let s = 0;
  for (const x of a) s += x;
  return s;
});
P("Array subclass override", () => {
  class A extends Array {
    *[Symbol.iterator]() {
      yield 7;
    }
  }
  const a = new A();
  a.push(1);
  const r = [];
  for (const x of a) r.push(x);
  return r;
});
P("Map subclass override", () => {
  class A extends Map {
    *[Symbol.iterator]() {
      yield 7;
    }
  }
  const a = new A();
  a.set(1, 1);
  const r = [];
  for (const x of a) r.push(x);
  return r.concat([...a], Array.from(a), new Set(a).size, Object.keys([...a]).length);
});
P("Array subclass Array.from", () => {
  class A extends Array {
    *[Symbol.iterator]() {
      yield 7;
    }
  }
  const a = new A();
  a.push(1);
  return [Array.from(a), [...a], [...new Set(a)], Math.max(...a)];
});
P("array elem getter idx", () => {
  const a = [1, 2];
  Object.defineProperty(a, 1, { get: () => "G" });
  const [x, y] = a;
  return [y, [...a][1], Array.from(a)[1], Math.max.apply(0, [1]), ((...r) => r[1])(...a)];
});
out.join("\n");
"#;

// Expected values captured directly from Node.
const SEM_ITER_SPREAD_EXPECTED: &str = "\
spread holes | [true,3,[1,1,1]]
spread holes hot | true
rest holes | true
from holes | [true,true,true]
it.next in loop | [1,3,5]
it partially used | [2,3,4,5]
it break resume | [1,2,3,4,5]
entries/keys | [\"0a\",\"1b\",0,1]
exhausted then push | [{\"done\":true},{\"done\":true}]
exhausted hot | {\"done\":true}
iter with gc | 0
Array subclass plain | 3
Array subclass override | [7]
Map subclass override | [7,7,7,1,1]
Array subclass Array.from | [[7],[7],[7],7]
array elem getter idx | [\"G\",\"G\",\"G\",1,\"G\"]";

#[test]
fn sem_iter_spread_matches_node() -> EcmaResult<()> {
    for (name, config) in modes() {
        let got = run_with_config(SEM_ITER_SPREAD_SCRIPT, config)?;
        assert_eq!(got, SEM_ITER_SPREAD_EXPECTED, "sem-iter-spread [{name}]");
    }
    Ok(())
}

const HOT_LOOP_MUTATIONS_SCRIPT: &str = r#"
function midLoopDeleteHole(mutateAt) {
  let last;
  for (let iter = 0; iter < 400; iter++) {
    const a = [1, 2, 3];
    const r = [];
    for (const x of a) {
      r.push(x);
      if (iter >= mutateAt && x === 1) delete a[1];
    }
    last = r;
  }
  return last;
}
function midLoopDeleteHoleProto(mutateAt) {
  Array.prototype[1] = "HP";
  try {
    let last;
    for (let iter = 0; iter < 400; iter++) {
      const a = [1, 2, 3];
      const r = [];
      for (const x of a) {
        r.push(x);
        if (iter >= mutateAt && x === 1) delete a[1];
      }
      last = r;
    }
    return last;
  } finally {
    delete Array.prototype[1];
  }
}
function midLoopGetter(mutateAt) {
  let last;
  for (let iter = 0; iter < 400; iter++) {
    const a = [1, 2, 3];
    const r = [];
    for (const x of a) {
      r.push(x);
      if (iter >= mutateAt && x === 1) {
        Object.defineProperty(a, 1, { get() { return "G"; } });
      }
    }
    last = r;
  }
  return last;
}
function midLoopOwnSymbolIterator(mutateAt) {
  let last;
  for (let iter = 0; iter < 400; iter++) {
    const a = [1, 2, 3];
    const r = [];
    for (const x of a) {
      r.push(x);
      if (iter >= mutateAt && x === 1) {
        a[Symbol.iterator] = function* () { yield 99; };
      }
    }
    last = r;
  }
  return last;
}
JSON.stringify([
  midLoopDeleteHole(350),
  midLoopDeleteHoleProto(350),
  midLoopGetter(350),
  midLoopOwnSymbolIterator(350),
]);
"#;

// Expected values captured directly from Node (JSON.stringify encodes undefined as null).
const HOT_LOOP_MUTATIONS_EXPECTED: &str = r#"[[1,null,3],[1,"HP",3],[1,"G",3],[1,2,3]]"#;

#[test]
fn for_of_hot_loop_mutations_match_node() -> EcmaResult<()> {
    for (name, config) in modes() {
        let got = run_with_config(HOT_LOOP_MUTATIONS_SCRIPT, config)?;
        assert_eq!(
            got, HOT_LOOP_MUTATIONS_EXPECTED,
            "hot loop mutations [{name}]"
        );
    }
    Ok(())
}

const CONSUMERS_AND_NEXT_SCRIPT: &str = r#"
const out = [];
const P = (n, f) => {
  let r;
  try {
    r = f();
  } catch (e) {
    r = e.name;
  }
  out.push(n + " | " + (typeof r === "string" ? r : JSON.stringify(r)));
};
P("null proto for-of", () => {
  const a = [1, 2];
  Object.setPrototypeOf(a, null);
  for (const x of a) {}
  return "ok";
});
P("null proto spread", () => {
  const a = [1, 2];
  Object.setPrototypeOf(a, null);
  return [...a];
});
P("null proto destr", () => {
  const a = [1, 2];
  Object.setPrototypeOf(a, null);
  const [x] = a;
  return x;
});
P("null proto Set", () => {
  const a = [1, 2];
  Object.setPrototypeOf(a, null);
  return new Set(a).size;
});
P("null proto Map", () => {
  const a = [[1, 2]];
  Object.setPrototypeOf(a, null);
  return new Map(a).size;
});
P("hole proto value", () => {
  Array.prototype[1] = "P";
  try {
    const a = [1, , 3];
    const r = [];
    for (const x of a) r.push(x);
    return [r, [...a], Array.from(a), (() => { const [x, y, z] = a; return [x, y, z]; })()];
  } finally {
    delete Array.prototype[1];
  }
});
P("next getter read once", () => {
  let reads = 0;
  const obj = {
    [Symbol.iterator]() {
      let i = 0;
      return {
        get next() {
          reads++;
          return () => (i < 3 ? { value: ++i, done: false } : { value: undefined, done: true });
        },
      };
    },
  };
  const r = [];
  for (const x of obj) r.push(x);
  return [reads, r];
});
P("next replaced mid-loop", () => {
  const it = {
    i: 0,
    next() {
      return this.i < 3 ? { value: ++this.i, done: false } : { value: undefined, done: true };
    },
    [Symbol.iterator]() {
      return this;
    },
  };
  const r = [];
  for (const x of it) {
    r.push(x);
    if (x === 1) it.next = () => ({ value: 99, done: false });
  }
  return r;
});
P("return this preserved", () => {
  let closed = false;
  const it = {
    i: 0,
    next() {
      return { value: ++this.i, done: false };
    },
    return() {
      closed = this === it;
      return { done: true };
    },
    [Symbol.iterator]() {
      return this;
    },
  };
  for (const x of it) {
    break;
  }
  return closed;
});
P("join getter", () => {
  const a = [1, 2, 3];
  Object.defineProperty(a, 1, { get() { return "G"; } });
  return a.join(",");
});
P("Math.max spread getter", () => {
  const a = [1, 2, 3];
  Object.defineProperty(a, 1, { get() { return 99; } });
  return Math.max(...a);
});
P("Set spread getter", () => {
  const a = [1, 2, 3];
  Object.defineProperty(a, 1, { get() { return 99; } });
  return [...new Set(a)];
});
P("destr getter", () => {
  const a = [1, 2, 3];
  Object.defineProperty(a, 1, { get() { return "G"; } });
  const [x, y, z] = a;
  return [x, y, z];
});
P("iter to sparse", () => {
  const a = [1, 2, 3];
  const o = [];
  for (const x of a) {
    o.push(x);
    if (o.length == 1) {
      a[5000] = 7;
      delete a[1];
    }
    if (o.length > 4) break;
  }
  return o.map(String);
});
P("iter next deleted", () => {
  const AIP = Object.getPrototypeOf([][Symbol.iterator]());
  const d = Object.getOwnPropertyDescriptor(AIP, "next");
  const sum = (a) => { let s = 0; for (const x of a) s += x; return s; };
  const des = (a) => { const [x, y = 9, ...z] = a; return x + ":" + y + ":" + z; };
  const E = (f) => { try { return f(); } catch (e) { return e.name; } };
  delete AIP.next;
  const r = E(() => sum([1])) + E(() => [...[1]]) + E(() => des([1]));
  Object.defineProperty(AIP, "next", d);
  return r + sum([1, 2]);
});
P("str next patched", () => {
  const STP = Object.getPrototypeOf(""[Symbol.iterator]());
  const des = (a) => { const [x, y = 9, ...z] = a; return x + ":" + y + ":" + z; };
  const old = STP.next;
  STP.next = () => ({ done: true });
  const r = [[..."abc"].length, Array.from("abc").length, des("abc")];
  STP.next = old;
  return r.concat([..."abc"].length);
});
out.join("\n");
"#;

// Expected values captured directly from Node.
const CONSUMERS_AND_NEXT_EXPECTED: &str = "\
null proto for-of | TypeError
null proto spread | TypeError
null proto destr | TypeError
null proto Set | TypeError
null proto Map | TypeError
hole proto value | [[1,\"P\",3],[1,\"P\",3],[1,\"P\",3],[1,\"P\",3]]
next getter read once | [1,[1,2,3]]
next replaced mid-loop | [1,2,3]
return this preserved | true
join getter | 1,G,3
Math.max spread getter | 99
Set spread getter | [1,99,3]
destr getter | [1,\"G\",3]
iter to sparse | [\"1\",\"undefined\",\"3\",\"undefined\",\"undefined\"]
iter next deleted | TypeErrorTypeErrorTypeError3
str next patched | [0,0,\"undefined:9:\",3]";

#[test]
fn iteration_consumers_and_next_record_match_node() -> EcmaResult<()> {
    for (name, config) in modes() {
        let got = run_with_config(CONSUMERS_AND_NEXT_SCRIPT, config)?;
        assert_eq!(
            got, CONSUMERS_AND_NEXT_EXPECTED,
            "iteration consumers and next record [{name}]"
        );
    }
    Ok(())
}
