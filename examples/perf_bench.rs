//! Deterministic performance and JIT benchmark harness (`B01`–`B20`).
//!
//! Run with:
//! - `cargo run --release --example perf_bench`
//! - `cargo run --release --features jit --example perf_bench`
//! - Optional flags: `--jit`, `--no-jit`, `--fresh`, `--warm`, `--filter <substr>`

use std::fmt::Write as _;
use std::time::Instant;

use ecmar::vm::VmConfig;
use ecmar::{DEFAULT_MAX_HEAP_BYTES, EcmaError, Realm};

const WARMUP_RUNS: usize = 1;
const MEASURED_RUNS: usize = 5;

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
    ]
}

fn make_config(spec: &BenchSpec) -> VmConfig {
    let mut cfg = VmConfig {
        max_heap_bytes: spec.max_heap_bytes,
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

fn format_checksum(val: ecmar::JsValue) -> String {
    match val.as_number() {
        Some(n) if n.fract() == 0.0 && n.abs() < (i64::MAX as f64) => format!("{}", n as i64),
        Some(n) => format!("{n}"),
        None => format!("0x{:x}", val.to_bits()),
    }
}

fn parse_args() -> Result<(bool, BenchMode, Option<String>), String> {
    let mut jit_enabled = cfg!(feature = "jit");
    let mut mode = BenchMode::Fresh;
    let mut filter: Option<String> = None;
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
            "--fresh" => mode = BenchMode::Fresh,
            "--warm" => mode = BenchMode::Warm,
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

    Ok((jit_enabled, mode, filter))
}

fn main() -> Result<(), String> {
    let (jit_enabled, mode, filter) = parse_args()?;
    let benchmarks = build_benchmarks();

    println!(
        "ecmar perf_bench (mode={}, jit_enabled={jit_enabled}, warmup={WARMUP_RUNS}, runs={MEASURED_RUNS})",
        mode.as_str()
    );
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

    let mut sum_median_ms = 0.0_f64;

    for spec in &benchmarks {
        if let Some(f) = &filter
            && !spec.id.contains(f.as_str())
            && !spec.name.contains(f.as_str())
        {
            continue;
        }

        let mut failed: Option<&'static str> = None;
        let mut expected_bits: Option<u64> = None;
        let mut checksum = String::new();
        let mut samples_ms = Vec::with_capacity(MEASURED_RUNS);
        let mut last_stats = None;
        let mut last_live_bytes = 0usize;

        match mode {
            BenchMode::Fresh => {
                for run_idx in 0..(WARMUP_RUNS + MEASURED_RUNS) {
                    let cfg = make_config(spec);
                    let mut realm = Realm::with_config(cfg)
                        .map_err(|err| format!("failed to create realm for {}: {err}", spec.id))?;
                    realm.set_jit_enabled(jit_enabled);

                    let start = Instant::now();
                    let res = realm.eval(&spec.source);
                    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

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
                let cfg = make_config(spec);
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
                        let start = Instant::now();
                        let res = realm.eval("run();");
                        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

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

        if let Some(variant) = failed {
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
    }

    println!("SUM_MEDIAN_MS={sum_median_ms:.3}");
    Ok(())
}
