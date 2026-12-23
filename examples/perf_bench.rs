//! Deterministic performance and JIT benchmark harness (`B01`–`B37`).
//!
//! Run with:
//! - `cargo run --release --example perf_bench`
//! - `cargo run --release --features jit --example perf_bench`
//! - Optional flags: `--jit`, `--no-jit`, `--sync-jit`, `--fresh`, `--warm`, `--filter <substr>`, `--profile`, `--count-allocs`
//!
//! `--count-allocs` adds `allocs` and `alloc_kb` columns (median allocation calls and
//! allocated KiB per run) and a final `SUM_ALLOCS=<n>` line. The counts are deterministic.

use std::alloc::{GlobalAlloc, Layout, System};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use ecmar::vm::{VmConfig, VmStats};
use ecmar::{DEFAULT_MAX_HEAP_BYTES, EcmaError, EcmaResult, JsValue, Realm};

/// Global allocator that forwards to `System` and counts calls and bytes.
struct CountingAlloc;

static ALLOC_CALLS: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

// SAFETY: every method forwards unchanged to `System`, which upholds the `GlobalAlloc`
// contract. The counters are atomics and never touch the allocated memory.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

/// Returns the running `(calls, bytes)` allocation totals.
fn alloc_snapshot() -> (u64, u64) {
    (
        ALLOC_CALLS.load(Ordering::Relaxed),
        ALLOC_BYTES.load(Ordering::Relaxed),
    )
}

/// Returns the allocation `(calls, bytes)` since `before`.
fn alloc_delta(before: (u64, u64)) -> (u64, u64) {
    let now = alloc_snapshot();
    (now.0.wrapping_sub(before.0), now.1.wrapping_sub(before.1))
}

/// Returns the median of `samples`, or 0 when empty.
fn median_u64(samples: &mut [u64]) -> u64 {
    samples.sort_unstable();
    samples.get(samples.len() / 2).copied().unwrap_or(0)
}

const WARMUP_RUNS: usize = 1;
const MEASURED_RUNS: usize = 5;
const IFRAME_CHURN_COUNT: usize = 20;

struct BenchSpec {
    id: &'static str,
    name: &'static str,
    max_heap_bytes: usize,
    fuel: Option<u64>,
    source: String,
}

fn error_variant(err: &EcmaError) -> &'static str {
    match err {
        EcmaError::SyntaxError(_) => "SyntaxError",
        EcmaError::ReferenceError(_) => "ReferenceError",
        EcmaError::TypeError(_) => "TypeError",
        EcmaError::RangeError(_) => "RangeError",
        EcmaError::OutOfMemory => "OutOfMemory",
        EcmaError::FuelExhausted => "FuelExhausted",
        EcmaError::Timeout => "Timeout",
        EcmaError::Thrown(_) => "Thrown",
    }
}

fn build_cold_glue_source() -> String {
    let mut s = String::with_capacity(16 * 1024);
    let _ = writeln!(s, "var node = {{ tag: 'div', id: 0, cls: 'a', count: 0 }};");
    let _ = writeln!(
        s,
        "function touch(n, k) {{ n.count = (n.count + k) | 0; return n.count; }}"
    );
    for i in 0..200 {
        let _ = writeln!(
            s,
            "function glue_{i}(n, x) {{ var t = touch(n, {i}); return (t + x) | 0; }}"
        );
    }
    let _ = writeln!(s, "function run() {{");
    let _ = writeln!(s, "  node.count = 0;");
    let _ = writeln!(s, "  var acc = 0;");
    let _ = writeln!(s, "  for (var r = 0; r < 20; r++) {{");
    for i in 0..200 {
        let _ = writeln!(s, "    acc = (acc + glue_{i}(node, r)) | 0;");
    }
    let _ = writeln!(s, "  }}");
    let _ = writeln!(s, "  return acc;");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s, "run();");
    s
}

fn build_benchmarks() -> Vec<BenchSpec> {
    vec![
        BenchSpec {
            id: "B01",
            name: "smi_loop",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: Some(100_000_000),
            source: r#"
function run() {
  var sum = 0;
  for (var i = 0; i < 1000000; i++) {
    sum = (sum + i) | 0;
  }
  return sum;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B02",
            name: "float_bitwise",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: Some(100_000_000),
            source: r#"
function run() {
  var x = 1.25;
  var acc = 0;
  for (var i = 0; i < 300000; i++) {
    x = x * 1.000001 + 0.5 - (x * 0.0000005);
    acc = (acc + (x | 0)) | 0;
  }
  return acc;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B03",
            name: "own_prop_ic",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function run() {
  var p = { x: 1, y: 2 };
  var sum = 0;
  for (var i = 0; i < 100000; i++) {
    p.x = (p.x + 1) | 0;
    p.y = (p.y + p.x) | 0;
    sum = (sum + p.y) | 0;
  }
  var poly = [
    { x: 1, y: 2 },
    { a: 0, x: 3, y: 4 },
    { x: 5, z: 0, y: 6 },
    { b: 0, c: 0, x: 7, y: 8 }
  ];
  for (var j = 0; j < 100000; j++) {
    var o = poly[j & 3];
    o.x = (o.x + 1) | 0;
    sum = (sum + o.x + o.y) | 0;
  }
  return sum;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B04",
            name: "proto_chain",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function run() {
  var proto = { base: 7 };
  Object.defineProperty(proto, 'val', {
    get: function() { return (this.base + this.off) | 0; }
  });
  var obj = Object.create(proto);
  obj.off = 3;
  var arr = [1, 2, 3];
  var s = 'ecmar_proto_slice_bench';
  var acc = 0;
  for (var i = 0; i < 50000; i++) {
    arr.push(i);
    acc = (acc + arr.pop()) | 0;
    acc = (acc + s.slice(2, 10).length) | 0;
    acc = (acc + obj.val) | 0;
  }
  return acc;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B05",
            name: "late_warm_ic",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function hot(flag, a, b) {
  if (flag) {
    return (a.x + a.y) | 0;
  }
  return (b.coldProp + b.otherProp) | 0;
}
function run() {
  var a = { x: 10, y: 20 };
  var b = { p: 1, q: 2, coldProp: 3, otherProp: 4 };
  var sum = 0;
  for (var i = 0; i < 100; i++) {
    sum = (sum + hot(true, a, b)) | 0;
  }
  for (var j = 0; j < 100000; j++) {
    sum = (sum + hot(false, a, b)) | 0;
  }
  return sum;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B06",
            name: "array_hof_sort",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function run() {
  var n = 2000;
  var arr = new Array(n);
  var seed = 123456789;
  for (var i = 0; i < n; i++) {
    seed = (seed * 1664525 + 1013904223) | 0;
    arr[i] = seed & 65535;
  }
  for (var j = 0; j < n; j++) {
    arr[j] = (arr[j] + (j & 15)) | 0;
  }
  var mapped = arr.map(function(v) { return (v * 3 + 1) | 0; });
  var filtered = mapped.filter(function(v) { return (v & 1) === 0; });
  var total = 0;
  filtered.forEach(function(v) { total = (total + v) | 0; });
  arr.sort(function(a, b) { return b - a; });
  return (total + arr[0] + arr[n - 1]) | 0;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B07",
            name: "alloc_jit_2mib",
            max_heap_bytes: 2 * 1024 * 1024,
            fuel: None,
            source: r#"
function run() {
  var acc = 0;
  for (var i = 0; i < 50000; i++) {
    var o = { a: i, b: i + 1 };
    var a = [i, i + 1];
    acc = (acc + o.a + o.b + a[0] + a[1]) | 0;
  }
  return acc;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B08",
            name: "deopt_loop",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function check(x, ref) {
  var t = typeof x;
  var truthy = x ? 1 : 0;
  var same = x === ref ? 2 : 0;
  return (t.length + truthy + same) | 0;
}
function run() {
  var o = { k: 1 };
  var vals = [42, 3.14, o, 'hi', null, undefined];
  var acc = 0;
  for (var i = 0; i < 100000; i++) {
    var v = vals[i % 6];
    acc = (acc + check(v, o)) | 0;
  }
  return acc;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B09",
            name: "call_heavy",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function leaf(a, b, c, d) {
  return (a + b + c + d) | 0;
}
function rec(n) {
  if (n <= 1) return 1;
  return (rec(n - 1) + 1) | 0;
}
function run() {
  var ctx = { base: 5 };
  var bound = (function(a, b) { return (this.base + a + b) | 0; }).bind(ctx, 1);
  var args4 = [1, 2, 3, 4];
  var acc = 0;
  for (var i = 0; i < 5000; i++) {
    acc = (acc + leaf(i, 1, 2, 3)) | 0;
    acc = (acc + leaf(...args4)) | 0;
    acc = (acc + bound(i & 7)) | 0;
    acc = (acc + rec(3)) | 0;
    var make = function(x) { return function(y) { return (x + y) | 0; }; };
    var fn = make(i & 15);
    acc = (acc + fn(2)) | 0;
  }
  return acc;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B10",
            name: "str_regexp_assign",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function run() {
  var re = /([a-z]+)-(\d+)/;
  var src = { a: 1, b: 2, c: 3 };
  var acc = 0;
  for (var i = 0; i < 15000; i++) {
    var s = 'item-' + (i & 255);
    var ch = s[0] + s.charAt(2);
    acc = (acc + ch.length) | 0;
    if (re.test(s)) {
      var m = re.exec(s);
      if (m) acc = (acc + m[1].length + m[2].length) | 0;
    }
    var r1 = s.replace('item', 'elem');
    var r2 = s.replace(re, '$1:$2');
    acc = (acc + r1.length + r2.length) | 0;
    var copy = Object.assign({}, src);
    acc = (acc + copy.a + copy.b + copy.c) | 0;
  }
  return acc;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B11",
            name: "cold_glue_200",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: build_cold_glue_source(),
        },
        BenchSpec {
            id: "B12",
            name: "shapes_64",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function run() {
  var objs = new Array(500);
  for (var i = 0; i < 500; i++) {
    var o = {};
    var limit = 16 + ((i % 49) | 0);
    for (var p = 0; p < limit; p++) {
      o['p' + p] = (i + p) | 0;
    }
    objs[i] = o;
  }
  return objs.length + objs[499].p0;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B13",
            name: "rope_concat_slice",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function run() {
  var s = "";
  for (var i = 0; i < 4000; i++) {
    s += "abcd1234";
  }
  var acc = 0;
  for (var j = 0; j < 1000; j++) {
    var sub = s.slice(j * 16, j * 16 + 64);
    acc = (acc + sub.length + sub.charCodeAt(0)) | 0;
  }
  return (acc + s.length) | 0;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B14",
            name: "escape_alloc_heavy",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function run() {
  var acc = 0;
  for (var i = 0; i < 100000; i++) {
    var pt = { x: i, y: (i * 3) | 0, z: (i ^ 7) | 0 };
    var pair = [pt.x, pt.y];
    acc = (acc + pair[0] + pair[1] + pt.z) | 0;
  }
  return acc;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B15",
            name: "nursery_churn",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function run() {
  var root = [];
  for (var k = 0; k < 256; k++) {
    root.push({ id: k, tag: k * 2 });
  }
  var acc = 0;
  for (var i = 0; i < 30000; i++) {
    root[i & 255] = { a: i, b: i + 1 };
    var dead = { c: i, d: i + 2 };
    acc = (acc + root[i & 255].a + root[i & 255].b) | 0;
  }
  return acc;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B16",
            name: "math_string_intrinsics",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function run() {
  var str = "abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ01";
  var stack = [];
  var acc = 0;
  for (var i = 0; i < 50000; i++) {
    stack.push(i & 63);
    var v = stack.pop();
    var r = Math.floor(Math.sqrt(Math.abs(v * 17 + 1)));
    var ch = str.charAt(v).charCodeAt(0);
    acc = (acc + r + ch) | 0;
  }
  return acc;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B17",
            name: "mat4_float32_threejs",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function mul4(out, a, b) {
  for (var r = 0; r < 4; r++) {
    for (var c = 0; c < 4; c++) {
      var ci = c * 4;
      out[ci + r] =
        a[r] * b[ci] +
        a[4 + r] * b[ci + 1] +
        a[8 + r] * b[ci + 2] +
        a[12 + r] * b[ci + 3];
    }
  }
}
function run() {
  var a = new Float32Array(16);
  var b = new Float32Array(16);
  var out = new Float32Array(16);
  for (var k = 0; k < 16; k++) {
    a[k] = ((k % 5) - 2) * 0.25;
    b[k] = ((k % 7) - 3) * 0.125;
  }
  a[0] = 1;
  a[5] = 1;
  a[10] = 1;
  a[15] = 1;
  var acc = 0;
  for (var i = 0; i < 8000; i++) {
    a[12] = (i & 15) * 0.125;
    b[13] = ((i >> 4) & 15) * 0.125;
    mul4(out, a, b);
    acc =
      (acc +
        ((out[12] * 64) | 0) +
        ((out[13] * 64) | 0) +
        ((out[0] * 64) | 0)) |
      0;
  }
  return acc;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B18",
            name: "vertex_project_3d",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function run() {
  var n = 3000;
  var verts = new Float32Array(n * 3);
  var screen = new Int32Array(n * 2);
  for (var k = 0; k < n; k++) {
    var v = k * 3;
    verts[v] = Math.sin(k * 0.017);
    verts[v + 1] = Math.cos(k * 0.013);
    verts[v + 2] = Math.sin(k * 0.011);
  }
  for (var frame = 0; frame < 15; frame++) {
    var ca = Math.cos(frame * 0.1);
    var sa = Math.sin(frame * 0.1);
    for (var i = 0; i < n; i++) {
      var vi = i * 3;
      var x = verts[vi];
      var y = verts[vi + 1];
      var z = verts[vi + 2];
      var rx = x * ca - z * sa;
      var ry = y;
      var rz = x * sa + z * ca;
      var invZ = 400.0 / (rz + 5.0);
      var p = i * 2;
      screen[p] = (rx * invZ + 400) | 0;
      screen[p + 1] = (ry * invZ + 300) | 0;
    }
  }
  var acc = 0;
  for (var s = 0; s < n * 2; s++) {
    acc = (acc + screen[s]) | 0;
  }
  return acc;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B19",
            name: "particle_physics_wgl",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function run() {
  var n = 1500;
  var px = new Float32Array(n);
  var py = new Float32Array(n);
  var pz = new Float32Array(n);
  var vx = new Float32Array(n);
  var vy = new Float32Array(n);
  var vz = new Float32Array(n);
  for (var i = 0; i < n; i++) {
    px[i] = ((i & 31) - 16) * 0.125;
    py[i] = (i & 15) * 0.25;
    pz[i] = (((i >> 4) & 31) - 16) * 0.125;
    vx[i] = ((i % 9) - 4) * 0.25;
    vy[i] = ((i % 7) - 3) * 0.25;
    vz[i] = ((i % 5) - 2) * 0.25;
  }
  for (var step = 0; step < 30; step++) {
    for (var j = 0; j < n; j++) {
      px[j] += vx[j] * 0.016;
      py[j] += vy[j] * 0.016;
      pz[j] += vz[j] * 0.016;
      vy[j] -= 0.02;
      if (py[j] < 0) {
        py[j] = 0;
        vy[j] = Math.abs(vy[j]) * 0.75;
      }
      vx[j] = Math.max(-5, Math.min(5, vx[j]));
    }
  }
  var acc = 0;
  for (var k = 0; k < n; k++) {
    acc =
      (acc +
        ((Math.sqrt(px[k] * px[k] + py[k] * py[k] + pz[k] * pz[k]) * 16) |
          0)) |
      0;
  }
  return acc;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B20",
            name: "scene_graph_frustum",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function Node(i) {
  this.x = (i & 31) * 0.25;
  this.y = ((i >> 5) & 15) * 0.25;
  this.z = (i % 64) * 0.5;
  this.rx = i * 0.01;
  this.ry = i * 0.02;
  this.elements = new Float32Array(16);
}
Node.prototype.update = function(dt) {
  this.rx += dt;
  this.ry += dt * 0.5;
  var c = Math.cos(this.rx);
  var s = Math.sin(this.rx);
  var e = this.elements;
  e[0] = c;
  e[1] = s;
  e[4] = -s;
  e[5] = c;
  e[10] = 1;
  e[12] = this.x;
  e[13] = this.y;
  e[14] = this.z;
  e[15] = 1;
  return this.z;
};
function run() {
  var nodes = new Array(512);
  for (var i = 0; i < 512; i++) {
    nodes[i] = new Node(i);
  }
  for (var f = 0; f < 20; f++) {
    for (var k = 0; k < 512; k++) {
      nodes[k].update(0.016);
    }
  }
  nodes.sort(function(a, b) {
    return b.z - a.z;
  });
  return (
    (((nodes[0].elements[12] * 16) | 0) +
      ((nodes[255].elements[0] * 100) | 0) +
      ((nodes[511].z * 16) | 0)) |
    0
  );
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B21",
            name: "threejs_project_scene",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function projectScene(verts, faces, mat, outFaces) {
  var m00 = mat[0], m01 = mat[4], m02 = mat[8], m03 = mat[12];
  var m10 = mat[1], m11 = mat[5], m12 = mat[9], m13 = mat[13];
  var m20 = mat[2], m21 = mat[6], m22 = mat[10], m23 = mat[14];
  var m30 = mat[3], m31 = mat[7], m32 = mat[11], m33 = mat[15];
  var fL = -1.0, fR = 1.0, fT = 1.0, fB = -1.0, fN = -1.0, fF = 1.0;
  var hw = 320.0, hh = 240.0;
  var count = 0;
  var n = faces.length;
  for (var i = 0; i < n; i++) {
    var f = faces[i];
    var i0 = f.a * 3, i1 = f.b * 3, i2 = f.c * 3;
    var ax = verts[i0], ay = verts[i0 + 1], az = verts[i0 + 2];
    var bx = verts[i1], by = verts[i1 + 1], bz = verts[i1 + 2];
    var cx = verts[i2], cy = verts[i2 + 1], cz = verts[i2 + 2];
    var w1 = 1.0 / (m30 * ax + m31 * ay + m32 * az + m33);
    var x1 = (m00 * ax + m01 * ay + m02 * az + m03) * w1;
    var y1 = (m10 * ax + m11 * ay + m12 * az + m13) * w1;
    var z1 = (m20 * ax + m21 * ay + m22 * az + m23) * w1;
    var w2 = 1.0 / (m30 * bx + m31 * by + m32 * bz + m33);
    var x2 = (m00 * bx + m01 * by + m02 * bz + m03) * w2;
    var y2 = (m10 * bx + m11 * by + m12 * bz + m13) * w2;
    var z2 = (m20 * bx + m21 * by + m22 * bz + m23) * w2;
    var w3 = 1.0 / (m30 * cx + m31 * cy + m32 * cz + m33);
    var x3 = (m00 * cx + m01 * cy + m02 * cz + m03) * w3;
    var y3 = (m10 * cx + m11 * cy + m12 * cz + m13) * w3;
    var z3 = (m20 * cx + m21 * cy + m22 * cz + m23) * w3;
    var dx1 = x2 - x1, dy1 = y2 - y1, dz1 = z2 - z1;
    var dx2 = x3 - x1, dy2 = y3 - y1, dz2 = z3 - z1;
    var nx = dy1 * dz2 - dz1 * dy2;
    var ny = dz1 * dx2 - dx1 * dz2;
    var nz = dx1 * dy2 - dy1 * dx2;
    var inside =
      (x1 >= fL || x2 >= fL || x3 >= fL) &&
      (x1 <= fR || x2 <= fR || x3 <= fR) &&
      (y1 >= fB || y2 >= fB || y3 >= fB) &&
      (y1 <= fT || y2 <= fT || y3 <= fT) &&
      (z1 >= fN || z2 >= fN || z3 >= fN) &&
      (z1 <= fF || z2 <= fF || z3 <= fF);
    if (!inside) continue;
    var cull = nz < 0 ? 1 : 0;
    var sx1 = x1 * hw + hw, sy1 = -y1 * hh + hh;
    var sx2 = x2 * hw + hw, sy2 = -y2 * hh + hh;
    var sx3 = x3 * hw + hw, sy3 = -y3 * hh + hh;
    var depth = (z1 + z2 + z3) * 0.3333333333;
    var light = (nx * 0.5 + ny * 0.5 + nz * 0.7071) + cull * 0.1;
    var rec = outFaces[count];
    rec.id = f.id;
    rec.z = depth;
    rec.sx = sx1 + sx2 + sx3;
    rec.sy = sy1 + sy2 + sy3;
    rec.l = light;
    count++;
  }
  outFaces.sort(function(a, b) {
    return b.z - a.z || a.id - b.id;
  });
  return count;
}
function run() {
  var numFaces = 400;
  var verts = new Float32Array(numFaces * 9);
  var faces = new Array(numFaces);
  var outFaces = new Array(numFaces);
  for (var i = 0; i < numFaces; i++) {
    var b = i * 9;
    var t = (i & 31) * 0.05 - 0.8;
    var u = ((i >> 5) & 15) * 0.08 - 0.6;
    verts[b] = t;
    verts[b + 1] = u;
    verts[b + 2] = (i % 7) * 0.1 - 0.3;
    verts[b + 3] = t + 0.12;
    verts[b + 4] = u + 0.02;
    verts[b + 5] = (i % 5) * 0.1 - 0.2;
    verts[b + 6] = t + 0.03;
    verts[b + 7] = u + 0.14;
    verts[b + 8] = (i % 3) * 0.1 - 0.1;
    faces[i] = { id: i, a: i * 3, b: i * 3 + 1, c: i * 3 + 2 };
    outFaces[i] = { id: 0, z: 0, sx: 0, sy: 0, l: 0 };
  }
  var mat = new Float32Array(16);
  mat[0] = 0.9; mat[1] = 0.1; mat[2] = 0.0; mat[3] = 0.0;
  mat[4] = -0.1; mat[5] = 0.9; mat[6] = 0.05; mat[7] = 0.0;
  mat[8] = 0.0; mat[9] = -0.05; mat[10] = 0.95; mat[11] = 0.02;
  mat[12] = 0.01; mat[13] = -0.02; mat[14] = 0.1; mat[15] = 1.5;
  var acc = 0;
  for (var f = 0; f < 5; f++) {
    mat[12] = 0.01 + f * 0.02;
    mat[14] = 0.1 + f * 0.01;
    var c = projectScene(verts, faces, mat, outFaces);
    acc = (acc + c + ((outFaces[0].sx * 10) | 0) + ((outFaces[c > 0 ? c - 1 : 0].z * 1000) | 0)) | 0;
  }
  return acc | 0;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B22",
            name: "array_sort_objects",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function run() {
  var n = 3000;
  var arr = new Array(n);
  for (var i = 0; i < n; i++) {
    arr[i] = { id: i, z: ((i * 1103515245 + 12345) & 0x7fff) * 0.01 };
  }
  var acc = 0;
  for (var iter = 0; iter < 3; iter++) {
    if (iter > 0) {
      for (var j = 0; j < n; j++) {
        var id = arr[j].id;
        arr[j].z = (((id * 1103515245 + 12345 + iter * 7919) & 0x7fff) * 0.01);
      }
    }
    arr.sort(function(a, b) {
      return b.z - a.z || a.id - b.id;
    });
    for (var k = 0; k < n; k++) {
      acc = (acc + ((arr[k].id * (k + 1)) | 0)) | 0;
    }
  }
  return acc | 0;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B23",
            name: "mat4_vec3_unrolled",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function Matrix4() {
  this.elements = new Float32Array(16);
  var e = this.elements;
  e[0] = 1; e[5] = 1; e[10] = 1; e[15] = 1;
}
Matrix4.prototype.multiplyMatrices = function(a, b) {
  var ae = a.elements;
  var be = b.elements;
  var te = this.elements;
  var a11 = ae[0], a12 = ae[4], a13 = ae[8], a14 = ae[12];
  var a21 = ae[1], a22 = ae[5], a23 = ae[9], a24 = ae[13];
  var a31 = ae[2], a32 = ae[6], a33 = ae[10], a34 = ae[14];
  var a41 = ae[3], a42 = ae[7], a43 = ae[11], a44 = ae[15];
  var b11 = be[0], b12 = be[4], b13 = be[8], b14 = be[12];
  var b21 = be[1], b22 = be[5], b23 = be[9], b24 = be[13];
  var b31 = be[2], b32 = be[6], b33 = be[10], b34 = be[14];
  var b41 = be[3], b42 = be[7], b43 = be[11], b44 = be[15];
  te[0] = a11 * b11 + a12 * b21 + a13 * b31 + a14 * b41;
  te[4] = a11 * b12 + a12 * b22 + a13 * b32 + a14 * b42;
  te[8] = a11 * b13 + a12 * b23 + a13 * b33 + a14 * b43;
  te[12] = a11 * b14 + a12 * b24 + a13 * b34 + a14 * b44;
  te[1] = a21 * b11 + a22 * b21 + a23 * b31 + a24 * b41;
  te[5] = a21 * b12 + a22 * b22 + a23 * b32 + a24 * b42;
  te[9] = a21 * b13 + a22 * b23 + a23 * b33 + a24 * b43;
  te[13] = a21 * b14 + a22 * b24 + a23 * b34 + a24 * b44;
  te[2] = a31 * b11 + a32 * b21 + a33 * b31 + a34 * b41;
  te[6] = a31 * b12 + a32 * b22 + a33 * b32 + a34 * b42;
  te[10] = a31 * b13 + a32 * b23 + a33 * b33 + a34 * b43;
  te[14] = a31 * b14 + a32 * b24 + a33 * b34 + a34 * b44;
  te[3] = a41 * b11 + a42 * b21 + a43 * b31 + a44 * b41;
  te[7] = a41 * b12 + a42 * b22 + a43 * b32 + a44 * b42;
  te[11] = a41 * b13 + a42 * b23 + a43 * b33 + a44 * b43;
  te[15] = a41 * b14 + a42 * b24 + a43 * b34 + a44 * b44;
  return this;
};
function Vector3(x, y, z) {
  this.x = x;
  this.y = y;
  this.z = z;
}
Vector3.prototype.applyMatrix4 = function(m) {
  var x = this.x, y = this.y, z = this.z;
  var e = m.elements;
  var w = 1.0 / (e[3] * x + e[7] * y + e[11] * z + e[15]);
  this.x = (e[0] * x + e[4] * y + e[8] * z + e[12]) * w;
  this.y = (e[1] * x + e[5] * y + e[9] * z + e[13]) * w;
  this.z = (e[2] * x + e[6] * y + e[10] * z + e[14]) * w;
  return this;
};
function run() {
  var a = new Matrix4();
  var b = new Matrix4();
  var c = new Matrix4();
  var ae = a.elements, be = b.elements;
  ae[0] = 0.98; ae[1] = 0.02; ae[4] = -0.02; ae[5] = 0.98; ae[10] = 1.0; ae[12] = 0.01; ae[15] = 1.0;
  be[0] = 0.99; be[2] = 0.01; be[8] = -0.01; be[10] = 0.99; be[5] = 1.0; be[13] = 0.005; be[15] = 1.0;
  var v = new Vector3(1.0, 2.0, 3.0);
  var acc = 0;
  for (var i = 0; i < 10000; i++) {
    c.multiplyMatrices(a, b);
    v.x = (i & 15) * 0.1;
    v.y = ((i >> 4) & 15) * 0.1;
    v.z = ((i >> 8) & 15) * 0.1;
    v.applyMatrix4(c);
    acc = (acc + (((v.x + v.y + v.z) * 100) | 0)) | 0;
  }
  return acc | 0;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B24",
            name: "canvas2d_dispatch_6k",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function Ctx() {
  this.cx = 0.0;
  this.cy = 0.0;
  this.minX = 1e9;
  this.minY = 1e9;
  this.maxX = -1e9;
  this.maxY = -1e9;
  this.strokes = 0;
  this.sum = 0.0;
}
Ctx.prototype.beginPath = function() {
  this.cx = 0.0;
  this.cy = 0.0;
};
Ctx.prototype.moveTo = function(x, y) {
  this.cx = x;
  this.cy = y;
  if (x < this.minX) this.minX = x;
  if (y < this.minY) this.minY = y;
  if (x > this.maxX) this.maxX = x;
  if (y > this.maxY) this.maxY = y;
};
Ctx.prototype.lineTo = function(x, y) {
  var dx = x - this.cx;
  var dy = y - this.cy;
  this.sum += dx * dx + dy * dy;
  this.cx = x;
  this.cy = y;
  if (x < this.minX) this.minX = x;
  if (y < this.minY) this.minY = y;
  if (x > this.maxX) this.maxX = x;
  if (y > this.maxY) this.maxY = y;
};
Ctx.prototype.stroke = function() {
  this.strokes++;
};
function run() {
  var ctx = new Ctx();
  for (var i = 0; i < 1200; i++) {
    var x1 = (i & 63) * 4.0;
    var y1 = ((i >> 6) & 31) * 4.0;
    var x2 = x1 + 12.5;
    var y2 = y1 + 3.25;
    var x3 = x1 + 4.75;
    var y3 = y1 + 15.0;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.lineTo(x3, y3);
    ctx.stroke();
  }
  return (ctx.strokes + ((ctx.sum * 0.01) | 0) + ((ctx.maxX + ctx.maxY) | 0)) | 0;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B25",
            name: "iframe_churn",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: String::new(),
        },
        BenchSpec {
            id: "B26",
            name: "map_set_ops",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function run() {
  var m = new Map();
  var s = new Set();
  var sum = 0;
  for (var i = 0; i < 1000; i++) {
    m.set(i, i * 3 + 1);
    m.set("k" + (i & 127), i);
    if (m.has(i)) sum = (sum + m.get(i)) | 0;
    if (m.has("k" + (i & 127))) sum = (sum + m.get("k" + (i & 127))) | 0;
    if ((i & 3) === 0) m.delete(i - 1);
  }
  m.forEach(function(v) {
    sum = (sum + (v | 0)) | 0;
  });
  for (var j = 0; j < 1500; j++) {
    var val = j & 511;
    s.add(val);
    if (s.has(val)) sum = (sum + 1) | 0;
    if ((j & 3) === 0) s.delete((j - 2) & 511);
  }
  for (const v of s) {
    sum = (sum + v) | 0;
  }
  return (sum + m.size * 7 + s.size * 13) | 0;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B27",
            name: "json_parse_stringify",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function run() {
  var sum = 0;
  for (var i = 0; i < 1500; i++) {
    var payload = {
      id: i,
      name: "item_" + (i & 63),
      active: (i & 1) === 0,
      empty: null,
      score: i * 1.25,
      tags: ["a", "b", "c"],
      meta: { x: i & 15, y: (i >> 2) & 31, ok: true }
    };
    var txt = JSON.stringify(payload);
    var obj = JSON.parse(txt);
    sum = (sum + txt.length + obj.id + obj.name.length + obj.tags.length + obj.meta.x + obj.meta.y + (obj.active ? 1 : 0)) | 0;
  }
  return sum | 0;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B28",
            name: "closures_upvalues",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function makeCounter(seed) {
  let acc = seed | 0;
  return function step(delta) {
    let local = delta | 0;
    function inner(m) {
      acc = (acc + local * m) | 0;
      return acc;
    }
    return inner(3);
  };
}
function addWithBias(a, b) {
  return (this.bias + a + b) | 0;
}
function run() {
  var c1 = makeCounter(7);
  var c2 = makeCounter(19);
  var ctx = { bias: 5 };
  var bound = addWithBias.bind(ctx, 11);
  var args = [2, 4];
  var sum = 0;
  for (var i = 0; i < 4000; i++) {
    sum = (sum + c1(i & 7)) | 0;
    sum = (sum + c2((i + 3) & 7)) | 0;
    sum = (sum + bound(i & 15)) | 0;
    sum = (sum + addWithBias.call(ctx, i & 7, 3)) | 0;
    sum = (sum + addWithBias.apply(ctx, args)) | 0;
  }
  return sum | 0;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B29",
            name: "classes_inheritance",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
class Base {
  constructor(base) {
    this.base = base | 0;
  }
  compute(x) {
    return (this.base + x * 2) | 0;
  }
}
class Sub extends Base {
  #acc;
  constructor(base, seed) {
    super(base);
    this.#acc = seed | 0;
  }
  get total() {
    return this.#acc;
  }
  set total(v) {
    this.#acc = v | 0;
  }
  compute(x) {
    var v = (super.compute(x) + this.#acc) | 0;
    this.#acc = (this.#acc + (x & 7)) | 0;
    return v;
  }
}
function run() {
  var sub = new Sub(3, 1);
  var sum = 0;
  for (var i = 0; i < 10000; i++) {
    sum = (sum + sub.compute(i & 31)) | 0;
    if ((i & 3) === 0) sub.total = (sub.total + 1) | 0;
    if (sub instanceof Sub && sub instanceof Base) sum = (sum + 1) | 0;
  }
  return (sum + sub.total) | 0;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B30",
            name: "destructuring_spread",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function collect(first, ...rest) {
  return (first + rest.length + rest[0]) | 0;
}
function run() {
  var a = [1, 2];
  var b = [3, 4];
  var base = { x: 10, y: 20 };
  var sum = 0;
  for (var i = 0; i < 10000; i++) {
    var merged = [...a, i & 7, ...b];
    var [p, q, r = 9] = merged;
    var obj = { ...base, k: i & 15 };
    var { x, y, k, z = 5 } = obj;
    sum = (sum + p + q + r + x + y + k + z + collect(p, q, r)) | 0;
  }
  return sum | 0;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B31",
            name: "iterators_generators",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function* genRange(n) {
  for (var i = 0; i < n; i++) {
    yield i + 1;
  }
}
function makeIterable(n) {
  return {
    [Symbol.iterator]: function() {
      var cur = 0;
      return {
        next: function() {
          if (cur < n) {
            return { value: ++cur, done: false };
          }
          return { value: undefined, done: true };
        }
      };
    }
  };
}
function run() {
  var obj = { a: 1, b: 2, c: 3 };
  var sum = 0;
  for (var i = 0; i < 4000; i++) {
    for (const v of genRange(4)) {
      sum = (sum + v) | 0;
    }
    var arr = Array.from(makeIterable(3));
    for (const v of arr) {
      sum = (sum + v) | 0;
    }
    var keys = Object.keys(obj);
    var entries = Object.entries(obj);
    sum = (sum + keys.length + entries[0][1] + entries[2][1]) | 0;
  }
  return sum | 0;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B32",
            name: "typed_array_dataview",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function run() {
  var buf = new ArrayBuffer(4096);
  var u8 = new Uint8Array(buf);
  var u32 = new Uint32Array(buf);
  var f64 = new Float64Array(buf);
  var dv = new DataView(buf);
  var src = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
  var sub = u8.subarray(16, 24);
  var sum = 0;
  for (var i = 0; i < 5000; i++) {
    var off = (i & 31) * 16;
    u32[off >> 2] = (i * 2654435761) >>> 0;
    f64[(off >> 3) + 1] = i * 0.5 + 1.25;
    dv.setFloat32(off, i + 0.5, true);
    dv.setUint16(off + 4, i & 65535, false);
    sub.set(src, 0);
    sum = (sum + (dv.getFloat32(off, true) | 0) + dv.getUint16(off + 4, false) + u8[off] + sub[3] + (f64[(off >> 3) + 1] | 0)) | 0;
  }
  return sum | 0;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B33",
            name: "string_methods_unicode",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function run() {
  var sample = "  héllo🚀world  ";
  var sum = 0;
  for (var i = 0; i < 5000; i++) {
    var t = sample.trim();
    var parts = t.split("🚀");
    var joined = parts.join("-");
    var low = joined.toLowerCase();
    var up = joined.toUpperCase();
    var pad = `${i}`.padStart(6, "0");
    if (low.includes("héllo")) sum = (sum + 1) | 0;
    if (t.startsWith("hé")) sum = (sum + 2) | 0;
    if (t.endsWith("ld")) sum = (sum + 3) | 0;
    sum = (sum + low.indexOf("world") + up.length + pad.length) | 0;
  }
  return sum | 0;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B34",
            name: "promises_microtasks",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function run() {
  var sum = 0;
  var count = 0;
  for (var i = 0; i < 2000; i++) {
    var p1 = new Promise(function(res) {
      sum = (sum + (i & 31)) | 0;
      count++;
      res(i);
    });
    var p2 = Promise.resolve(i + 1).then(function(v) {
      return v + 2;
    });
    Promise.all([p1, p2]);
  }
  return (sum + count) | 0;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B35",
            name: "exceptions_try_finally",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function run() {
  var sum = 0;
  var fin = 0;
  for (var i = 0; i < 15000; i++) {
    try {
      if (i % 10 === 0) {
        throw new Error("e" + (i & 7));
      }
      sum = (sum + (i & 15)) | 0;
    } catch (e) {
      sum = (sum + e.message.length) | 0;
    } finally {
      fin++;
    }
  }
  return (sum + fin) | 0;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B36",
            name: "bigint_arithmetic",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function run() {
  var acc = 12345678901234567n;
  var step = 987654321n;
  for (var i = 0; i < 10000; i++) {
    var bi = BigInt(i + 1);
    var v = (acc + step * bi) - (bi << 3n);
    v = (v / 3n) + (v % 97n);
    v = ((v >> 1n) ^ (bi * 17n)) | (v & 0xffn);
    if (v > acc) acc = v;
    else acc = v + 1n;
    acc = BigInt.asUintN(64, acc);
  }
  return Number(acc & 0x7fffffffn) | 0;
}
run();
"#
            .to_owned(),
        },
        BenchSpec {
            id: "B37",
            name: "proxy_reflect_symbol",
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            fuel: None,
            source: r#"
function run() {
  var sym = Symbol("k");
  var target = { x: 1, y: 2 };
  target[sym] = 10;
  var wm = new WeakMap();
  wm.set(target, 7);
  var proxy = new Proxy(target, {
    get: function(t, p, r) {
      return Reflect.get(t, p, r);
    },
    set: function(t, p, v, r) {
      return Reflect.set(t, p, v, r);
    },
    has: function(t, p) {
      return Reflect.has(t, p);
    }
  });
  var sum = 0;
  for (var i = 0; i < 8000; i++) {
    proxy.x = (proxy.x + (i & 7)) | 0;
    if ("x" in proxy) sum = (sum + proxy.x) | 0;
    if (sym in proxy) sum = (sum + proxy[sym]) | 0;
    if (wm.has(target)) sum = (sum + wm.get(target)) | 0;
  }
  return sum | 0;
}
run();
"#
            .to_owned(),
        },
    ]
}

fn make_config(spec: &BenchSpec, sync_jit: bool) -> VmConfig {
    let mut cfg = VmConfig {
        max_heap_bytes: spec.max_heap_bytes,
        sync_jit,
        ..VmConfig::default()
    };
    if let Some(fuel) = spec.fuel {
        cfg.fuel = fuel;
    }
    cfg
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BenchMode {
    Fresh,
    Warm,
}

impl BenchMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Fresh => "fresh",
            Self::Warm => "warm",
        }
    }
}

fn register_dom_host_fns(realm: &mut Realm) -> EcmaResult<()> {
    realm.register_host_fn(
        "__dom_set_attr",
        Box::new(|_vm, args| {
            let id = args.first().and_then(|v| v.as_number()).unwrap_or(0.0) as i32;
            let key = args.get(1).and_then(|v| v.as_number()).unwrap_or(0.0) as i32;
            let val = args.get(2).and_then(|v| v.as_number()).unwrap_or(0.0) as i32;
            Ok(JsValue::from_int((id ^ key ^ val) & 0x7fff_ffff))
        }),
    )?;
    realm.register_host_fn(
        "__dom_append",
        Box::new(|_vm, args| {
            let parent = args.first().and_then(|v| v.as_number()).unwrap_or(0.0) as i32;
            let child = args.get(1).and_then(|v| v.as_number()).unwrap_or(0.0) as i32;
            Ok(JsValue::from_int(
                parent.wrapping_mul(31).wrapping_add(child) & 0x7fff_ffff,
            ))
        }),
    )?;
    realm.register_host_fn(
        "__dom_query",
        Box::new(|_vm, args| {
            let sel = args.first().and_then(|v| v.as_number()).unwrap_or(0.0) as i32;
            Ok(JsValue::from_int(
                sel.wrapping_mul(17).wrapping_add(3) & 0x7fff_ffff,
            ))
        }),
    )?;
    Ok(())
}

fn add_vm_stats(acc: &mut VmStats, s: VmStats) {
    acc.tier1_compilations += s.tier1_compilations;
    acc.native_jit_compilations += s.native_jit_compilations;
    acc.native_jit_executions += s.native_jit_executions;
    acc.ic_hits += s.ic_hits;
    acc.ic_misses += s.ic_misses;
    acc.gc_runs += s.gc_runs;
    acc.instructions_executed += s.instructions_executed;
    acc.jit_compile_ns += s.jit_compile_ns;
    acc.jit_tier1_compiles += s.jit_tier1_compiles;
    acc.jit_tier2_compiles += s.jit_tier2_compiles;
    acc.jit_baseline_compiles += s.jit_baseline_compiles;
    acc.jit_compile_failures += s.jit_compile_failures;
    acc.lazy_compilations += s.lazy_compilations;
}

fn build_iframe_churn_source(seed: usize) -> String {
    let mut s = String::with_capacity(28_000);
    let _ = writeln!(s, "var SEED = {seed};");

    // 110 dead/uncalled framework module functions (~50% of bundle).
    for i in 0..110 {
        let _ = writeln!(
            s,
            "function deadModule_{i}(a, b) {{\n\
               var x = (a + {k}) ^ (b + {i});\n\
               if ((x & 3) === 0) {{ return (x * 13 + {j}) | 0; }}\n\
               var obj = {{ k: x, v: b + {i}, flag: (x & 1) }};\n\
               return (obj.k + obj.v + obj.flag) | 0;\n\
             }}",
            k = (i * 7 + 3) % 97,
            j = (i * 11 + 5) % 89
        );
    }

    // Active Widget constructor + 10 prototype methods.
    s.push_str(
        "function Widget(id, seed) {\n\
           this.id = id;\n\
           this.seed = seed;\n\
           this.x = (id * 3 + seed) | 0;\n\
           this.y = (id * 5 + seed * 2) | 0;\n\
           this.w = 10 + (id & 15);\n\
           this.h = 8 + ((id >> 1) & 7);\n\
           this.dirty = 1;\n\
           this.acc = seed;\n\
         }\n\
         Widget.prototype.render = function(t) {\n\
           this.acc = (this.acc + this.x * 3 + this.y + t) | 0;\n\
           this.dirty = 0;\n\
           return __dom_set_attr(this.id, 11, this.acc);\n\
         };\n\
         Widget.prototype.update = function(dx, dy) {\n\
           this.x = (this.x + dx) | 0;\n\
           this.y = (this.y + dy) | 0;\n\
           this.dirty = 1;\n\
           return (this.x ^ this.y) | 0;\n\
         };\n\
         Widget.prototype.layout = function(pad) {\n\
           this.w = (this.w + (pad & 3)) | 0;\n\
           this.h = (this.h + ((pad >> 2) & 3)) | 0;\n\
           return (this.w * this.h) | 0;\n\
         };\n\
         Widget.prototype.style = function(k) {\n\
           return __dom_set_attr(this.id, k, (this.w ^ this.h) | 0);\n\
         };\n\
         Widget.prototype.measure = function() {\n\
           return (this.x + this.y + this.w + this.h) | 0;\n\
         };\n\
         Widget.prototype.diff = function(other) {\n\
           return ((this.x - other.x) + (this.y - other.y) + (this.acc ^ other.acc)) | 0;\n\
         };\n\
         Widget.prototype.patch = function(v) {\n\
           this.acc = (this.acc + v) | 0;\n\
           return __dom_append(this.id, v & 255);\n\
         };\n\
         Widget.prototype.serialize = function() {\n\
           return (this.id * 31 + this.acc) | 0;\n\
         };\n\
         Widget.prototype.reset = function(s) {\n\
           this.x = s; this.y = s + 1; this.dirty = 0;\n\
           return this.x;\n\
         };\n\
         Widget.prototype.score = function() {\n\
           return (this.acc + this.measure() + this.dirty) | 0;\n\
         };\n",
    );

    // 29 small active utility functions.
    for i in 0..29 {
        let _ = writeln!(
            s,
            "function util_{i}(a, b) {{ return ((a * {m}) + (b ^ {c})) | 0; }}",
            m = (i % 7) + 3,
            c = i * 5 + 1
        );
    }

    // 40 active component helper functions.
    for i in 0..40 {
        let u = i % 29;
        let _ = writeln!(
            s,
            "function comp_{i}(w, n) {{\n\
               var v = util_{u}(w.x + n, w.y + {i});\n\
               w.acc = (w.acc + (v & 1023)) | 0;\n\
               return v;\n\
             }}"
        );
    }

    // 30 closure/event-handler factories.
    for i in 0..30 {
        let _ = writeln!(
            s,
            "function makeHandler_{i}(base) {{\n\
               var state = (base + {i}) | 0;\n\
               return function(ev) {{\n\
                 state = (state + ev + {k}) | 0;\n\
                 return __dom_query(state & 1023);\n\
               }};\n\
             }}",
            k = (i % 13) + 1
        );
    }

    // Build small dispatch tables so all active helpers/handlers are exercised cleanly.
    s.push_str("var COMPS = [");
    for i in 0..40 {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "comp_{i}");
    }
    s.push_str("];\nvar HANDLERS = [\n");
    for i in 0..30 {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "makeHandler_{i}(SEED + {i})");
    }
    s.push_str(
        "\n];\n\
         function run() {\n\
           var w1 = new Widget(SEED + 1, SEED * 17 + 3);\n\
           var w2 = new Widget(SEED + 2, SEED * 29 + 7);\n\
           var sum = 0;\n\
           for (var i = 0; i < 150; i++) {\n\
             sum = (sum + w1.update(i & 7, (i >> 2) & 7)) | 0;\n\
             sum = (sum + w1.layout(i)) | 0;\n\
             sum = (sum + w1.render(i + SEED)) | 0;\n\
             sum = (sum + w1.style((i & 15) + 1)) | 0;\n\
             sum = (sum + w2.patch(w1.measure())) | 0;\n\
             sum = (sum + w1.diff(w2)) | 0;\n\
             var c = COMPS[i % 40];\n\
             sum = (sum + c(w1, i)) | 0;\n\
             var h = HANDLERS[i % 30];\n\
             sum = (sum + h(i + SEED)) | 0;\n\
             if ((i & 31) === 31) {\n\
               sum = (sum + w2.serialize()) | 0;\n\
               w2.reset(i + SEED);\n\
             }\n\
           }\n\
           sum = (sum + w1.score() + w2.score()) | 0;\n\
           return sum | 0;\n\
         }\n\
         run();\n",
    );

    s
}

struct IframeChurnRun {
    elapsed_ms: f64,
    checksum: JsValue,
    stats: VmStats,
    peak_live_bytes: usize,
}

fn run_iframe_churn(
    spec: &BenchSpec,
    sources: &[String],
    jit_enabled: bool,
    sync_jit: bool,
) -> Result<Result<IframeChurnRun, &'static str>, String> {
    let mut agg_stats = VmStats::default();
    let mut peak_live_bytes = 0usize;
    let mut total_checksum = 0_i32;

    let start = Instant::now();
    for (idx, source) in sources.iter().enumerate() {
        let cfg = make_config(spec, sync_jit);
        let mut realm = Realm::with_config(cfg)
            .map_err(|err| format!("failed to create realm {idx} for {}: {err}", spec.id))?;
        realm.set_jit_enabled(jit_enabled);
        register_dom_host_fns(&mut realm)
            .map_err(|err| format!("failed to register host fns for {}: {err}", spec.id))?;

        match realm.eval(source) {
            Ok(val) => {
                let n = val.as_number().unwrap_or(0.0) as i32;
                total_checksum = total_checksum
                    .wrapping_mul(31)
                    .wrapping_add(n ^ (idx as i32));
                add_vm_stats(&mut agg_stats, realm.stats());
                peak_live_bytes = peak_live_bytes.max(realm.live_bytes());
            }
            Err(err) => {
                return Ok(Err(error_variant(&err)));
            }
        }
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    Ok(Ok(IframeChurnRun {
        elapsed_ms,
        checksum: JsValue::from_int(total_checksum),
        stats: agg_stats,
        peak_live_bytes,
    }))
}

fn format_checksum(val: ecmar::JsValue) -> String {
    match val.as_number() {
        Some(n) if n.fract() == 0.0 && n.abs() < (i64::MAX as f64) => format!("{}", n as i64),
        Some(n) => format!("{n}"),
        None => format!("0x{:x}", val.to_bits()),
    }
}

fn parse_args() -> Result<(bool, BenchMode, Option<String>, bool, bool, bool), String> {
    let mut jit_enabled = cfg!(feature = "jit");
    let mut mode = BenchMode::Fresh;
    let mut filter: Option<String> = None;
    let mut profile = false;
    let mut sync_jit = false;
    let mut count_allocs = false;
    let mut args = std::env::args().skip(1);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--jit" => {
                if !cfg!(feature = "jit") {
                    return Err(
                        "built without --features jit; rebuild with --features jit".to_owned()
                    );
                }
                jit_enabled = true;
            }
            "--no-jit" => jit_enabled = false,
            "--sync-jit" => sync_jit = true,
            "--fresh" => mode = BenchMode::Fresh,
            "--warm" => mode = BenchMode::Warm,
            "--profile" => profile = true,
            "--count-allocs" => count_allocs = true,
            "--filter" => {
                let value = args
                    .next()
                    .ok_or_else(|| "missing value for --filter".to_owned())?;
                filter = Some(value);
            }
            other => {
                return Err(format!("unknown argument: {other}"));
            }
        }
    }

    Ok((jit_enabled, mode, filter, profile, sync_jit, count_allocs))
}

fn main() -> Result<(), String> {
    let (jit_enabled, mode, filter, profile, sync_jit, count_allocs) = parse_args()?;
    let benchmarks = build_benchmarks();

    println!(
        "ecmar perf_bench (mode={}, jit_enabled={jit_enabled}, warmup={WARMUP_RUNS}, runs={MEASURED_RUNS})",
        mode.as_str()
    );
    if profile {
        println!(
            "{:<4} {:<22} {:>10} {:>10} {:>10} {:>8} {:>10} {:>10} {:>10} {:>6} {:>9} {:>12} {:>8} {:>8} {:>8} {:>4} {:>4} {:>4} {:>4} {:>4}",
            "id",
            "name",
            "median_ms",
            "min_ms",
            "max_ms",
            "jit_comp",
            "jit_exec",
            "ic_hits",
            "ic_miss",
            "gc",
            "live_kb",
            "checksum",
            "jit_ms",
            "fg_ms",
            "bg_ms",
            "t1",
            "t2",
            "inst",
            "disc",
            "fail"
        );
        if count_allocs {
            print!(" {:>12} {:>10}", "allocs", "alloc_kb");
        }
        println!();
    } else {
        println!(
            "{:<4} {:<22} {:>10} {:>10} {:>10} {:>8} {:>10} {:>10} {:>10} {:>6} {:>9} {:>12}",
            "id",
            "name",
            "median_ms",
            "min_ms",
            "max_ms",
            "jit_comp",
            "jit_exec",
            "ic_hits",
            "ic_miss",
            "gc",
            "live_kb",
            "checksum"
        );
        if count_allocs {
            print!(" {:>12} {:>10}", "allocs", "alloc_kb");
        }
        println!();
    }

    let mut sum_median_ms = 0.0_f64;
    let mut sum_jit_ms = 0.0_f64;
    let mut sum_fg_ms = 0.0_f64;
    let mut sum_bg_ms = 0.0_f64;
    let mut sum_allocs = 0_u64;

    let mut selected = 0;
    let mut failures = 0;
    for spec in &benchmarks {
        if let Some(f) = &filter
            && !spec.id.contains(f.as_str())
            && !spec.name.contains(f.as_str())
        {
            continue;
        }

        selected += 1;
        let mut failed: Option<&'static str> = None;
        let mut expected_bits: Option<u64> = None;
        let mut checksum = String::new();
        let mut samples_ms = Vec::with_capacity(MEASURED_RUNS);
        let mut last_stats = None;
        let mut last_live_bytes = 0usize;
        let mut alloc_calls_samples: Vec<u64> = Vec::with_capacity(MEASURED_RUNS);
        let mut alloc_bytes_samples: Vec<u64> = Vec::with_capacity(MEASURED_RUNS);

        if spec.id == "B25" {
            let sources: Vec<String> = (0..IFRAME_CHURN_COUNT)
                .map(build_iframe_churn_source)
                .collect();
            for run_idx in 0..(WARMUP_RUNS + MEASURED_RUNS) {
                let alloc_before = alloc_snapshot();
                let churn = run_iframe_churn(spec, &sources, jit_enabled, sync_jit)?;
                let alloc_used = alloc_delta(alloc_before);
                match churn {
                    Ok(run) => {
                        let bits = run.checksum.to_bits();
                        if let Some(expected) = expected_bits {
                            if bits != expected {
                                failed = Some("ChecksumMismatch");
                                break;
                            }
                        } else {
                            expected_bits = Some(bits);
                            checksum = format_checksum(run.checksum);
                        }
                        if run_idx >= WARMUP_RUNS {
                            samples_ms.push(run.elapsed_ms);
                            alloc_calls_samples.push(alloc_used.0);
                            alloc_bytes_samples.push(alloc_used.1);
                            last_stats = Some(run.stats);
                            last_live_bytes = run.peak_live_bytes;
                        }
                    }
                    Err(variant) => {
                        failed = Some(variant);
                        break;
                    }
                }
            }
        } else {
            match mode {
                BenchMode::Fresh => {
                    for run_idx in 0..(WARMUP_RUNS + MEASURED_RUNS) {
                        let cfg = make_config(spec, sync_jit);
                        let mut realm = Realm::with_config(cfg).map_err(|err| {
                            format!("failed to create realm for {}: {err}", spec.id)
                        })?;
                        realm.set_jit_enabled(jit_enabled);

                        let alloc_before = alloc_snapshot();
                        let start = Instant::now();
                        let res = realm.eval(&spec.source);
                        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
                        let alloc_used = alloc_delta(alloc_before);

                        match res {
                            Ok(val) => {
                                let bits = val.to_bits();
                                if let Some(expected) = expected_bits {
                                    if bits != expected {
                                        failed = Some("ChecksumMismatch");
                                        break;
                                    }
                                } else {
                                    expected_bits = Some(bits);
                                    checksum = format_checksum(val);
                                }
                                if run_idx >= WARMUP_RUNS {
                                    samples_ms.push(elapsed_ms);
                                    alloc_calls_samples.push(alloc_used.0);
                                    alloc_bytes_samples.push(alloc_used.1);
                                    last_stats = Some(realm.stats());
                                    last_live_bytes = realm.live_bytes();
                                }
                            }
                            Err(err) => {
                                failed = Some(error_variant(&err));
                                break;
                            }
                        }
                    }
                }
                BenchMode::Warm => {
                    let cfg = make_config(spec, sync_jit);
                    let fuel = spec.fuel.map(|_| cfg.fuel);
                    let mut realm = Realm::with_config(cfg)
                        .map_err(|err| format!("failed to create realm for {}: {err}", spec.id))?;
                    realm.set_jit_enabled(jit_enabled);

                    match realm.eval(&spec.source) {
                        Ok(val) => {
                            expected_bits = Some(val.to_bits());
                            checksum = format_checksum(val);
                        }
                        Err(err) => {
                            failed = Some(error_variant(&err));
                        }
                    }

                    if failed.is_none() {
                        for _ in 0..MEASURED_RUNS {
                            if let Some(f) = fuel {
                                realm.set_fuel(f);
                            }
                            let alloc_before = alloc_snapshot();
                            let start = Instant::now();
                            let res = realm.eval("run();");
                            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
                            let alloc_used = alloc_delta(alloc_before);

                            match res {
                                Ok(val) => {
                                    let bits = val.to_bits();
                                    if let Some(expected) = expected_bits
                                        && bits != expected
                                    {
                                        failed = Some("ChecksumMismatch");
                                        break;
                                    }
                                    samples_ms.push(elapsed_ms);
                                    alloc_calls_samples.push(alloc_used.0);
                                    alloc_bytes_samples.push(alloc_used.1);
                                    last_stats = Some(realm.stats());
                                    last_live_bytes = realm.live_bytes();
                                }
                                Err(err) => {
                                    failed = Some(error_variant(&err));
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        if let Some(variant) = failed {
            failures += 1;
            println!("{:<4} {:<22} ERR({variant})", spec.id, spec.name);
            continue;
        }

        samples_ms.sort_by(f64::total_cmp);
        let min_ms = samples_ms[0];
        let median_ms = samples_ms[samples_ms.len() / 2];
        let max_ms = samples_ms[samples_ms.len() - 1];
        sum_median_ms += median_ms;

        let stats = last_stats.unwrap_or_default();
        let live_kb = last_live_bytes as f64 / 1024.0;
        let median_allocs = median_u64(&mut alloc_calls_samples);
        let median_alloc_kb = median_u64(&mut alloc_bytes_samples) as f64 / 1024.0;
        sum_allocs += median_allocs;

        if profile {
            let jit_ms = stats.jit_compile_ns as f64 / 1e6;
            let fg_ms = stats.jit_fg_compile_ns as f64 / 1e6;
            let bg_ms = stats.jit_bg_compile_ns as f64 / 1e6;
            sum_jit_ms += jit_ms;
            sum_fg_ms += fg_ms;
            sum_bg_ms += bg_ms;
            println!(
                "{:<4} {:<22} {:>10.3} {:>10.3} {:>10.3} {:>8} {:>10} {:>10} {:>10} {:>6} {:>9.1} {:>12} {:>8.3} {:>8.3} {:>8.3} {:>4} {:>4} {:>4} {:>4} {:>4}",
                spec.id,
                spec.name,
                median_ms,
                min_ms,
                max_ms,
                stats.native_jit_compilations,
                stats.native_jit_executions,
                stats.ic_hits,
                stats.ic_misses,
                stats.gc_runs,
                live_kb,
                checksum,
                jit_ms,
                fg_ms,
                bg_ms,
                stats.jit_tier1_compiles,
                stats.jit_tier2_compiles,
                stats.jit_bg_installed,
                stats.jit_bg_discarded,
                stats.jit_compile_failures
            );
            if count_allocs {
                print!(" {median_allocs:>12} {median_alloc_kb:>10.1}");
            }
            println!();
        } else {
            println!(
                "{:<4} {:<22} {:>10.3} {:>10.3} {:>10.3} {:>8} {:>10} {:>10} {:>10} {:>6} {:>9.1} {:>12}",
                spec.id,
                spec.name,
                median_ms,
                min_ms,
                max_ms,
                stats.native_jit_compilations,
                stats.native_jit_executions,
                stats.ic_hits,
                stats.ic_misses,
                stats.gc_runs,
                live_kb,
                checksum
            );
            if count_allocs {
                print!(" {median_allocs:>12} {median_alloc_kb:>10.1}");
            }
            println!();
        }
    }

    if selected == 0 {
        return Err("no benchmarks matched --filter".to_owned());
    }
    if failures > 0 {
        return Err(format!("{failures}/{selected} benchmarks failed"));
    }
    println!("SUM_MEDIAN_MS={sum_median_ms:.3}");
    if profile {
        println!("SUM_JIT_MS={sum_jit_ms:.3}");
        println!("SUM_FG_MS={sum_fg_ms:.3}");
        println!("SUM_BG_MS={sum_bg_ms:.3}");
    }
    if count_allocs {
        println!("SUM_ALLOCS={sum_allocs}");
    }
    Ok(())
}
