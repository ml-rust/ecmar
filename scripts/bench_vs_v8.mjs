#!/usr/bin/env node
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import vm from "node:vm";

const WARMUP_RUNS = 1;
const MEASURED_RUNS = 5;

function buildColdGlueSource() {
  const lines = [
    "var node = { tag: 'div', id: 0, cls: 'a', count: 0 };",
    "function touch(n, k) { n.count = (n.count + k) | 0; return n.count; }",
  ];
  for (let i = 0; i < 200; i++) {
    lines.push(
      `function glue_${i}(n, x) { var t = touch(n, ${i}); return (t + x) | 0; }`,
    );
  }
  lines.push("function run() {");
  lines.push("  node.count = 0;");
  lines.push("  var acc = 0;");
  lines.push("  for (var r = 0; r < 20; r++) {");
  for (let i = 0; i < 200; i++) {
    lines.push(`    acc = (acc + glue_${i}(node, r)) | 0;`);
  }
  lines.push("  }");
  lines.push("  return acc;");
  lines.push("}");
  lines.push("run();");
  return lines.join("\n");
}

const BENCHMARKS = [
  {
    id: "B01",
    name: "smi_loop",
    source: `
function run() {
  var sum = 0;
  for (var i = 0; i < 1000000; i++) {
    sum = (sum + i) | 0;
  }
  return sum;
}
run();
`,
  },
  {
    id: "B02",
    name: "float_bitwise",
    source: `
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
`,
  },
  {
    id: "B03",
    name: "own_prop_ic",
    source: `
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
`,
  },
  {
    id: "B04",
    name: "proto_chain",
    source: `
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
`,
  },
  {
    id: "B05",
    name: "late_warm_ic",
    source: `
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
`,
  },
  {
    id: "B06",
    name: "array_hof_sort",
    source: `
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
`,
  },
  {
    id: "B07",
    name: "alloc_jit_2mib",
    source: `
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
`,
  },
  {
    id: "B08",
    name: "deopt_loop",
    source: `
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
`,
  },
  {
    id: "B09",
    name: "call_heavy",
    source: `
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
`,
  },
  {
    id: "B10",
    name: "str_regexp_assign",
    source: `
function run() {
  var re = /([a-z]+)-(\\d+)/;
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
`,
  },
  {
    id: "B11",
    name: "cold_glue_200",
    source: buildColdGlueSource(),
  },
  {
    id: "B12",
    name: "shapes_64",
    source: `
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
`,
  },
  {
    id: "B13",
    name: "rope_concat_slice",
    source: `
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
`,
  },
  {
    id: "B14",
    name: "escape_alloc_heavy",
    source: `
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
`,
  },
  {
    id: "B15",
    name: "nursery_churn",
    source: `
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
`,
  },
  {
    id: "B16",
    name: "math_string_intrinsics",
    source: `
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
`,
  },
  {
    id: "B17",
    name: "mat4_float32_threejs",
    source: `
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
`,
  },
  {
    id: "B18",
    name: "vertex_project_3d",
    source: `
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
`,
  },
  {
    id: "B19",
    name: "particle_physics_wgl",
    source: `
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
`,
  },
  {
    id: "B20",
    name: "scene_graph_frustum",
    source: `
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
`,
  },
];

function findInPath(cmd) {
  const pathEnv = process.env.PATH || "";
  for (const dir of pathEnv.split(path.delimiter)) {
    if (!dir) continue;
    const full = path.join(dir, cmd);
    if (fs.existsSync(full)) return full;
  }
  return null;
}

function parseArgs(argv) {
  let bin = "./target/release/examples/perf_bench";
  const extraFlags = [];
  let filter = null;
  let lumenBin = null;
  let noLumen = false;
  let jscBin = null;
  let noJsc = false;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--bin") {
      if (i + 1 >= argv.length) {
        throw new Error("missing value for --bin");
      }
      bin = argv[++i];
    } else if (arg === "--lumen") {
      if (i + 1 >= argv.length) {
        throw new Error("missing value for --lumen");
      }
      lumenBin = argv[++i];
    } else if (arg === "--no-lumen") {
      noLumen = true;
    } else if (arg === "--jsc") {
      if (i + 1 >= argv.length) {
        throw new Error("missing value for --jsc");
      }
      jscBin = argv[++i];
    } else if (arg === "--no-jsc") {
      noJsc = true;
    } else if (arg === "--filter") {
      if (i + 1 >= argv.length) {
        throw new Error("missing value for --filter");
      }
      filter = argv[++i];
      extraFlags.push("--filter", filter);
    } else if (arg === "--jit" || arg === "--no-jit") {
      extraFlags.push(arg);
    } else {
      throw new Error(`unknown argument: ${arg}`);
    }
  }

  if (noLumen) {
    lumenBin = null;
  } else if (lumenBin === null) {
    const candidate = path.join(path.dirname(bin), "..", "lumen-cli");
    if (fs.existsSync(candidate)) {
      lumenBin = candidate;
    }
  }

  if (noJsc) {
    jscBin = null;
  } else if (jscBin === null) {
    const jscInPath = findInPath("jsc");
    if (jscInPath) {
      jscBin = jscInPath;
    } else {
      const homeBun = process.env.HOME
        ? path.join(process.env.HOME, ".bun", "bin", "bun")
        : null;
      if (homeBun && fs.existsSync(homeBun)) {
        jscBin = homeBun;
      } else {
        const bunInPath = findInPath("bun");
        if (bunInPath) {
          jscBin = bunInPath;
        }
      }
    }
  }

  return { bin, extraFlags, filter, lumenBin, jscBin };
}

function parseEcmarOutput(stdout) {
  const rows = new Map();

  for (const rawLine of stdout.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    const parts = line.split(/\s+/);
    if (!/^B\d\d$/.test(parts[0])) continue;
    if (parts[2]?.startsWith("ERR(")) {
      rows.set(parts[0], {
        id: parts[0],
        name: parts[1],
        error: parts[2],
      });
      continue;
    }
    rows.set(parts[0], {
      id: parts[0],
      name: parts[1],
      medianMs: Number(parts[2]),
      checksum: parts[11] ?? null,
    });
  }

  return rows;
}

function runEcmar(bin, mode, extraFlags) {
  const stdout = execFileSync(bin, [`--${mode}`, ...extraFlags], {
    encoding: "utf8",
    stdio: ["ignore", "pipe", "inherit"],
  });
  return parseEcmarOutput(stdout);
}

function median(samples) {
  const sorted = [...samples].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

function runV8Fresh(source) {
  const samples = [];
  let checksum = null;
  for (let i = 0; i < WARMUP_RUNS + MEASURED_RUNS; i++) {
    const start = performance.now();
    const val = vm.runInNewContext(source);
    const elapsed = performance.now() - start;
    const str = String(val);
    if (checksum === null) {
      checksum = str;
    } else if (str !== checksum) {
      throw new Error(`V8 fresh checksum mismatch: ${str} !== ${checksum}`);
    }
    if (i >= WARMUP_RUNS) {
      samples.push(elapsed);
    }
  }
  return { medianMs: median(samples), checksum };
}

function runV8Warm(source) {
  const runFn = new Function(`${source}\nreturn run;`)();
  const samples = [];
  let checksum = null;
  for (let i = 0; i < MEASURED_RUNS; i++) {
    const start = performance.now();
    const val = runFn();
    const elapsed = performance.now() - start;
    const str = String(val);
    if (checksum === null) {
      checksum = str;
    } else if (str !== checksum) {
      throw new Error(`V8 warm checksum mismatch: ${str} !== ${checksum}`);
    }
    samples.push(elapsed);
  }
  return { medianMs: median(samples), checksum };
}

function stripTrailingRun(source) {
  return source.replace(/\brun\(\)\s*;?\s*$/, "");
}

function runLumenFresh(lumenBin, source) {
  const body = stripTrailingRun(source);
  const wrappedSource = [
    "var __t0 = performance.now();",
    "var __res = (function() {",
    body,
    "return run();",
    "})();",
    "var __dt = performance.now() - __t0;",
    'console.log("LUMEN_FRESH " + __dt + " " + __res);',
  ].join("\n");

  const samples = [];
  let checksum = null;

  try {
    for (let i = 0; i < WARMUP_RUNS + MEASURED_RUNS; i++) {
      const stdout = execFileSync(lumenBin, ["--tier=jit", "-e", wrappedSource], {
        encoding: "utf8",
        stdio: ["ignore", "pipe", "pipe"],
      });
      const match = stdout.match(/LUMEN_FRESH\s+([0-9.eE+-]+)\s+([^\r\n]+)/);
      if (!match) {
        return { error: `unexpected lumen output: ${stdout.trim()}` };
      }
      const elapsed = Number(match[1]);
      const str = match[2].trim();
      if (!Number.isFinite(elapsed)) {
        return { error: `invalid lumen timing: ${match[1]}` };
      }
      if (checksum === null) {
        checksum = str;
      } else if (str !== checksum) {
        return { error: `checksum mismatch: ${str} !== ${checksum}` };
      }
      if (i >= WARMUP_RUNS) {
        samples.push(elapsed);
      }
    }
  } catch (err) {
    return { error: err?.message ? err.message.split(/\r?\n/)[0] : String(err) };
  }

  return { medianMs: median(samples), checksum };
}

function runLumenWarm(lumenBin, source) {
  const warmScript = [
    source,
    "var __samples = [];",
    "var __checksum = null;",
    `for (var __i = 0; __i < ${MEASURED_RUNS}; __i++) {`,
    "  var __t0 = performance.now();",
    "  var __val = run();",
    "  var __dt = performance.now() - __t0;",
    "  var __str = String(__val);",
    "  if (__checksum === null) {",
    "    __checksum = __str;",
    "  } else if (__str !== __checksum) {",
    '    throw new Error("checksum mismatch: " + __str + " !== " + __checksum);',
    "  }",
    "  __samples.push(__dt);",
    "}",
    "__samples.sort(function(a, b) { return a - b; });",
    "var __median = __samples[Math.floor(__samples.length / 2)];",
    'console.log("LUMEN_WARM " + __median + " " + __checksum);',
  ].join("\n");

  try {
    const stdout = execFileSync(lumenBin, ["--tier=jit", "-e", warmScript], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    });
    const match = stdout.match(/LUMEN_WARM\s+([0-9.eE+-]+)\s+([^\r\n]+)/);
    if (!match) {
      return { error: `unexpected lumen output: ${stdout.trim()}` };
    }
    const medianMs = Number(match[1]);
    const checksum = match[2].trim();
    if (!Number.isFinite(medianMs)) {
      return { error: `invalid lumen timing: ${match[1]}` };
    }
    return { medianMs, checksum };
  } catch (err) {
    return { error: err?.message ? err.message.split(/\r?\n/)[0] : String(err) };
  }
}

const JSC_NOW =
  "(typeof performance !== 'undefined' ? performance.now() : (typeof preciseTime === 'function' ? preciseTime() * 1000 : Date.now()))";
const JSC_LOG =
  "function __jscLog(s) { if (typeof console !== 'undefined') console.log(s); else print(s); }";

function runJscFresh(jscBin, source) {
  const _isBun = path.basename(jscBin) === "bun";
  const body = stripTrailingRun(source);
  const wrappedSource = [
    JSC_LOG,
    `var __t0 = ${JSC_NOW};`,
    "var __res = (function() {",
    body,
    "return run();",
    "})();",
    `var __dt = ${JSC_NOW} - __t0;`,
    '__jscLog("JSC_FRESH " + __dt + " " + __res);',
  ].join("\n");

  const samples = [];
  let checksum = null;

  try {
    for (let i = 0; i < WARMUP_RUNS + MEASURED_RUNS; i++) {
      const stdout = execFileSync(jscBin, ["-e", wrappedSource], {
        encoding: "utf8",
        stdio: ["ignore", "pipe", "pipe"],
      });
      const match = stdout.match(/JSC_FRESH\s+([0-9.eE+-]+)\s+([^\r\n]+)/);
      if (!match) {
        return { error: `unexpected ${_isBun ? "bun" : "jsc"} output: ${stdout.trim()}` };
      }
      const elapsed = Number(match[1]);
      const str = match[2].trim();
      if (!Number.isFinite(elapsed)) {
        return { error: `invalid ${_isBun ? "bun" : "jsc"} timing: ${match[1]}` };
      }
      if (checksum === null) {
        checksum = str;
      } else if (str !== checksum) {
        return { error: `checksum mismatch: ${str} !== ${checksum}` };
      }
      if (i >= WARMUP_RUNS) {
        samples.push(elapsed);
      }
    }
  } catch (err) {
    return { error: err?.message ? err.message.split(/\r?\n/)[0] : String(err) };
  }

  return { medianMs: median(samples), checksum };
}

function runJscWarm(jscBin, source) {
  const _isBun = path.basename(jscBin) === "bun";
  const warmScript = [
    JSC_LOG,
    source,
    `for (var __w = 0; __w < ${WARMUP_RUNS}; __w++) {`,
    "  run();",
    "}",
    "var __samples = [];",
    "var __checksum = null;",
    `for (var __i = 0; __i < ${MEASURED_RUNS}; __i++) {`,
    `  var __t0 = ${JSC_NOW};`,
    "  var __val = run();",
    `  var __dt = ${JSC_NOW} - __t0;`,
    "  var __str = String(__val);",
    "  if (__checksum === null) {",
    "    __checksum = __str;",
    "  } else if (__str !== __checksum) {",
    '    throw new Error("checksum mismatch: " + __str + " !== " + __checksum);',
    "  }",
    "  __samples.push(__dt);",
    "}",
    "__samples.sort(function(a, b) { return a - b; });",
    "var __median = __samples[Math.floor(__samples.length / 2)];",
    '__jscLog("JSC_WARM " + __median + " " + __checksum);',
  ].join("\n");

  try {
    const stdout = execFileSync(jscBin, ["-e", warmScript], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    });
    const match = stdout.match(/JSC_WARM\s+([0-9.eE+-]+)\s+([^\r\n]+)/);
    if (!match) {
      return { error: `unexpected ${_isBun ? "bun" : "jsc"} output: ${stdout.trim()}` };
    }
    const medianMs = Number(match[1]);
    const checksum = match[2].trim();
    if (!Number.isFinite(medianMs)) {
      return { error: `invalid ${_isBun ? "bun" : "jsc"} timing: ${match[1]}` };
    }
    return { medianMs, checksum };
  } catch (err) {
    return { error: err?.message ? err.message.split(/\r?\n/)[0] : String(err) };
  }
}

function fmtMs(v) {
  return v.toFixed(3).padStart(9);
}

function fmtRatio(ecmarMs, v8Ms) {
  if (!Number.isFinite(ecmarMs) || !Number.isFinite(v8Ms) || v8Ms <= 0) {
    return "      n/a";
  }
  return `${(ecmarMs / v8Ms).toFixed(1)}x`.padStart(9);
}

function main() {
  const { bin, extraFlags, filter, lumenBin, jscBin } = parseArgs(process.argv.slice(2));
  const ecmarFresh = runEcmar(bin, "fresh", extraFlags);
  const ecmarWarm = runEcmar(bin, "warm", extraFlags);

  const selected = filter
    ? BENCHMARKS.filter((b) => b.id.includes(filter) || b.name.includes(filter))
    : BENCHMARKS;

  if (jscBin) {
    if (lumenBin) {
      console.log(
        "ID  | Name               |   ecmar Fr |   Lumen Fr |     JSC Fr |      V8 Fr |     ec/Lu |    ec/JSC |   ecmar Wm |   Lumen Wm |     JSC Wm |      V8 Wm |     ec/Lu |    ec/JSC |     ec/V8 | Checksum",
      );
      console.log(
        "----+--------------------+------------+------------+------------+------------+-----------+-----------+------------+------------+------------+------------+-----------+-----------+-----------+------------",
      );
    } else {
      console.log(
        "ID  | Name               |   ecmar Fr |     JSC Fr |      V8 Fr |    ec/JSC |   ecmar Wm |     JSC Wm |      V8 Wm |    ec/JSC |     ec/V8 | Checksum",
      );
      console.log(
        "----+--------------------+------------+------------+------------+-----------+------------+------------+------------+-----------+-----------+------------",
      );
    }

    let sumEcmarFresh = 0;
    let sumLumenFresh = 0;
    let sumJscFresh = 0;
    let sumV8Fresh = 0;
    let sumEcmarWarm = 0;
    let sumLumenWarm = 0;
    let sumJscWarm = 0;
    let sumV8Warm = 0;
    let mismatches = 0;

    for (const bench of selected) {
      const ef = ecmarFresh.get(bench.id);
      const ew = ecmarWarm.get(bench.id);
      const lf = lumenBin ? runLumenFresh(lumenBin, bench.source) : null;
      const lw = lumenBin ? runLumenWarm(lumenBin, bench.source) : null;
      const jf = runJscFresh(jscBin, bench.source);
      const jw = runJscWarm(jscBin, bench.source);
      const vf = runV8Fresh(bench.source);
      const vw = runV8Warm(bench.source);

      if (!ef || ef.error || !ew || ew.error) {
        console.error(
          `ERROR ${bench.id} (${bench.name}): fresh=${ef?.error ?? "missing"} warm=${ew?.error ?? "missing"}`,
        );
        mismatches++;
        continue;
      }

      const lumenErr = lumenBin && (lf.error || lw.error);
      const jscErr = jf.error || jw.error;
      if (lumenErr) {
        console.error(
          `LUMEN ERROR ${bench.id} (${bench.name}): fresh=${lf.error ?? "ok"} warm=${lw.error ?? "ok"}`,
        );
      }
      if (jscErr) {
        console.error(
          `JSC ERROR ${bench.id} (${bench.name}): fresh=${jf.error ?? "ok"} warm=${jw.error ?? "ok"}`,
        );
      }
      if (lumenErr || jscErr) {
        mismatches++;
        const jfCell = jf.error ? "       ERR" : `${fmtMs(jf.medianMs)}ms`;
        const jwCell = jw.error ? "       ERR" : `${fmtMs(jw.medianMs)}ms`;
        const jfRat = jf.error ? "      n/a" : fmtRatio(ef.medianMs, jf.medianMs);
        const jwRat = jw.error ? "      n/a" : fmtRatio(ew.medianMs, jw.medianMs);
        if (lumenBin) {
          const lfCell = lf.error ? "       ERR" : `${fmtMs(lf.medianMs)}ms`;
          const lwCell = lw.error ? "       ERR" : `${fmtMs(lw.medianMs)}ms`;
          const lfRat = lf.error ? "      n/a" : fmtRatio(ef.medianMs, lf.medianMs);
          const lwRat = lw.error ? "      n/a" : fmtRatio(ew.medianMs, lw.medianMs);
          console.log(
            `${bench.id} | ${bench.name.padEnd(18)} | ${fmtMs(ef.medianMs)}ms | ${lfCell} | ${jfCell} | ${fmtMs(vf.medianMs)}ms | ${lfRat} | ${jfRat} | ${fmtMs(ew.medianMs)}ms | ${lwCell} | ${jwCell} | ${fmtMs(vw.medianMs)}ms | ${lwRat} | ${jwRat} | ${fmtRatio(ew.medianMs, vw.medianMs)} | ${vf.checksum}`,
          );
        } else {
          console.log(
            `${bench.id} | ${bench.name.padEnd(18)} | ${fmtMs(ef.medianMs)}ms | ${jfCell} | ${fmtMs(vf.medianMs)}ms | ${jfRat} | ${fmtMs(ew.medianMs)}ms | ${jwCell} | ${fmtMs(vw.medianMs)}ms | ${jwRat} | ${fmtRatio(ew.medianMs, vw.medianMs)} | ${vf.checksum}`,
          );
        }
        continue;
      }

      const checksumMismatch =
        ef.checksum !== vf.checksum ||
        ew.checksum !== vw.checksum ||
        vf.checksum !== vw.checksum ||
        jf.checksum !== vf.checksum ||
        jw.checksum !== vw.checksum ||
        (lumenBin && (lf.checksum !== vf.checksum || lw.checksum !== vw.checksum));

      if (checksumMismatch) {
        const lumenPart = lumenBin
          ? ` lumen_fresh=${lf.checksum} lumen_warm=${lw.checksum}`
          : "";
        console.error(
          `CHECKSUM MISMATCH ${bench.id} (${bench.name}): ecmar_fresh=${ef.checksum}${lumenPart} jsc_fresh=${jf.checksum} v8_fresh=${vf.checksum} ecmar_warm=${ew.checksum} jsc_warm=${jw.checksum} v8_warm=${vw.checksum}`,
        );
        mismatches++;
      } else {
        sumEcmarFresh += ef.medianMs;
        if (lumenBin) sumLumenFresh += lf.medianMs;
        sumJscFresh += jf.medianMs;
        sumV8Fresh += vf.medianMs;
        sumEcmarWarm += ew.medianMs;
        if (lumenBin) sumLumenWarm += lw.medianMs;
        sumJscWarm += jw.medianMs;
        sumV8Warm += vw.medianMs;
      }

      const checksumLabel = checksumMismatch ? `${vf.checksum} (!)` : vf.checksum;
      if (lumenBin) {
        console.log(
          `${bench.id} | ${bench.name.padEnd(18)} | ${fmtMs(ef.medianMs)}ms | ${fmtMs(lf.medianMs)}ms | ${fmtMs(jf.medianMs)}ms | ${fmtMs(vf.medianMs)}ms | ${fmtRatio(ef.medianMs, lf.medianMs)} | ${fmtRatio(ef.medianMs, jf.medianMs)} | ${fmtMs(ew.medianMs)}ms | ${fmtMs(lw.medianMs)}ms | ${fmtMs(jw.medianMs)}ms | ${fmtMs(vw.medianMs)}ms | ${fmtRatio(ew.medianMs, lw.medianMs)} | ${fmtRatio(ew.medianMs, jw.medianMs)} | ${fmtRatio(ew.medianMs, vw.medianMs)} | ${checksumLabel}`,
        );
      } else {
        console.log(
          `${bench.id} | ${bench.name.padEnd(18)} | ${fmtMs(ef.medianMs)}ms | ${fmtMs(jf.medianMs)}ms | ${fmtMs(vf.medianMs)}ms | ${fmtRatio(ef.medianMs, jf.medianMs)} | ${fmtMs(ew.medianMs)}ms | ${fmtMs(jw.medianMs)}ms | ${fmtMs(vw.medianMs)}ms | ${fmtRatio(ew.medianMs, jw.medianMs)} | ${fmtRatio(ew.medianMs, vw.medianMs)} | ${checksumLabel}`,
        );
      }
    }

    if (lumenBin) {
      console.log(
        "----+--------------------+------------+------------+------------+------------+-----------+-----------+------------+------------+------------+------------+-----------+-----------+-----------+------------",
      );
      console.log(
        `SUM | ${"total".padEnd(18)} | ${fmtMs(sumEcmarFresh)}ms | ${fmtMs(sumLumenFresh)}ms | ${fmtMs(sumJscFresh)}ms | ${fmtMs(sumV8Fresh)}ms | ${fmtRatio(sumEcmarFresh, sumLumenFresh)} | ${fmtRatio(sumEcmarFresh, sumJscFresh)} | ${fmtMs(sumEcmarWarm)}ms | ${fmtMs(sumLumenWarm)}ms | ${fmtMs(sumJscWarm)}ms | ${fmtMs(sumV8Warm)}ms | ${fmtRatio(sumEcmarWarm, sumLumenWarm)} | ${fmtRatio(sumEcmarWarm, sumJscWarm)} | ${fmtRatio(sumEcmarWarm, sumV8Warm)} |`,
      );
    } else {
      console.log(
        "----+--------------------+------------+------------+------------+-----------+------------+------------+------------+-----------+-----------+------------",
      );
      console.log(
        `SUM | ${"total".padEnd(18)} | ${fmtMs(sumEcmarFresh)}ms | ${fmtMs(sumJscFresh)}ms | ${fmtMs(sumV8Fresh)}ms | ${fmtRatio(sumEcmarFresh, sumJscFresh)} | ${fmtMs(sumEcmarWarm)}ms | ${fmtMs(sumJscWarm)}ms | ${fmtMs(sumV8Warm)}ms | ${fmtRatio(sumEcmarWarm, sumJscWarm)} | ${fmtRatio(sumEcmarWarm, sumV8Warm)} |`,
      );
    }

    if (mismatches > 0) {
      process.exit(1);
    }
    return;
  }

  if (!lumenBin) {
    console.log(
      "ID  | Name               | ecmar Fresh |  V8 Fresh | Fresh Rat |  ecmar Warm |   V8 Warm |  Warm Rat | Checksum",
    );
    console.log(
      "----+--------------------+-------------+-----------+-----------+-------------+-----------+-----------+------------",
    );

    let sumEcmarFresh = 0;
    let sumV8Fresh = 0;
    let sumEcmarWarm = 0;
    let sumV8Warm = 0;
    let mismatches = 0;

    for (const bench of selected) {
      const ef = ecmarFresh.get(bench.id);
      const ew = ecmarWarm.get(bench.id);
      const vf = runV8Fresh(bench.source);
      const vw = runV8Warm(bench.source);

      if (!ef || ef.error || !ew || ew.error) {
        console.error(
          `ERROR ${bench.id} (${bench.name}): fresh=${ef?.error ?? "missing"} warm=${ew?.error ?? "missing"}`,
        );
        mismatches++;
        continue;
      }

      if (
        ef.checksum !== vf.checksum ||
        ew.checksum !== vw.checksum ||
        vf.checksum !== vw.checksum
      ) {
        console.error(
          `CHECKSUM MISMATCH ${bench.id} (${bench.name}): ecmar_fresh=${ef.checksum} v8_fresh=${vf.checksum} ecmar_warm=${ew.checksum} v8_warm=${vw.checksum}`,
        );
        mismatches++;
      }

      sumEcmarFresh += ef.medianMs;
      sumV8Fresh += vf.medianMs;
      sumEcmarWarm += ew.medianMs;
      sumV8Warm += vw.medianMs;

      console.log(
        `${bench.id} | ${bench.name.padEnd(18)} | ${fmtMs(ef.medianMs)}ms | ${fmtMs(vf.medianMs)}ms | ${fmtRatio(ef.medianMs, vf.medianMs)} | ${fmtMs(ew.medianMs)}ms | ${fmtMs(vw.medianMs)}ms | ${fmtRatio(ew.medianMs, vw.medianMs)} | ${vf.checksum}`,
      );
    }

    console.log(
      "----+--------------------+-------------+-----------+-----------+-------------+-----------+-----------+------------",
    );
    console.log(
      `SUM | ${"total".padEnd(18)} | ${fmtMs(sumEcmarFresh)}ms | ${fmtMs(sumV8Fresh)}ms | ${fmtRatio(sumEcmarFresh, sumV8Fresh)} | ${fmtMs(sumEcmarWarm)}ms | ${fmtMs(sumV8Warm)}ms | ${fmtRatio(sumEcmarWarm, sumV8Warm)} |`,
    );

    if (mismatches > 0) {
      process.exit(1);
    }
    return;
  }

  console.log(
    "ID  | Name               |   ecmar Fr |   Lumen Fr |      V8 Fr |     ec/Lu |   ecmar Wm |   Lumen Wm |      V8 Wm |     ec/Lu |     ec/V8 | Checksum",
  );
  console.log(
    "----+--------------------+------------+------------+------------+-----------+------------+------------+------------+-----------+-----------+------------",
  );

  let sumEcmarFresh = 0;
  let sumLumenFresh = 0;
  let sumV8Fresh = 0;
  let sumEcmarWarm = 0;
  let sumLumenWarm = 0;
  let sumV8Warm = 0;
  let mismatches = 0;

  for (const bench of selected) {
    const ef = ecmarFresh.get(bench.id);
    const ew = ecmarWarm.get(bench.id);
    const lf = runLumenFresh(lumenBin, bench.source);
    const lw = runLumenWarm(lumenBin, bench.source);
    const vf = runV8Fresh(bench.source);
    const vw = runV8Warm(bench.source);

    if (!ef || ef.error || !ew || ew.error) {
      console.error(
        `ERROR ${bench.id} (${bench.name}): fresh=${ef?.error ?? "missing"} warm=${ew?.error ?? "missing"}`,
      );
      mismatches++;
      continue;
    }

    const lumenErr = lf.error || lw.error;
    if (lumenErr) {
      console.error(
        `LUMEN ERROR ${bench.id} (${bench.name}): fresh=${lf.error ?? "ok"} warm=${lw.error ?? "ok"}`,
      );
      mismatches++;
      const lfCell = lf.error ? "       ERR" : `${fmtMs(lf.medianMs)}ms`;
      const lwCell = lw.error ? "       ERR" : `${fmtMs(lw.medianMs)}ms`;
      const lfRat = lf.error ? "      n/a" : fmtRatio(ef.medianMs, lf.medianMs);
      const lwRat = lw.error ? "      n/a" : fmtRatio(ew.medianMs, lw.medianMs);
      console.log(
        `${bench.id} | ${bench.name.padEnd(18)} | ${fmtMs(ef.medianMs)}ms | ${lfCell} | ${fmtMs(vf.medianMs)}ms | ${lfRat} | ${fmtMs(ew.medianMs)}ms | ${lwCell} | ${fmtMs(vw.medianMs)}ms | ${lwRat} | ${fmtRatio(ew.medianMs, vw.medianMs)} | ${vf.checksum}`,
      );
      continue;
    }

    const checksumMismatch =
      ef.checksum !== vf.checksum ||
      ew.checksum !== vw.checksum ||
      vf.checksum !== vw.checksum ||
      lf.checksum !== vf.checksum ||
      lw.checksum !== vw.checksum;

    if (checksumMismatch) {
      console.error(
        `CHECKSUM MISMATCH ${bench.id} (${bench.name}): ecmar_fresh=${ef.checksum} lumen_fresh=${lf.checksum} v8_fresh=${vf.checksum} ecmar_warm=${ew.checksum} lumen_warm=${lw.checksum} v8_warm=${vw.checksum}`,
      );
      mismatches++;
    } else {
      sumEcmarFresh += ef.medianMs;
      sumLumenFresh += lf.medianMs;
      sumV8Fresh += vf.medianMs;
      sumEcmarWarm += ew.medianMs;
      sumLumenWarm += lw.medianMs;
      sumV8Warm += vw.medianMs;
    }

    const checksumLabel = checksumMismatch ? `${vf.checksum} (!)` : vf.checksum;
    console.log(
      `${bench.id} | ${bench.name.padEnd(18)} | ${fmtMs(ef.medianMs)}ms | ${fmtMs(lf.medianMs)}ms | ${fmtMs(vf.medianMs)}ms | ${fmtRatio(ef.medianMs, lf.medianMs)} | ${fmtMs(ew.medianMs)}ms | ${fmtMs(lw.medianMs)}ms | ${fmtMs(vw.medianMs)}ms | ${fmtRatio(ew.medianMs, lw.medianMs)} | ${fmtRatio(ew.medianMs, vw.medianMs)} | ${checksumLabel}`,
    );
  }

  console.log(
    "----+--------------------+------------+------------+------------+-----------+------------+------------+------------+-----------+-----------+------------",
  );
  console.log(
    `SUM | ${"total".padEnd(18)} | ${fmtMs(sumEcmarFresh)}ms | ${fmtMs(sumLumenFresh)}ms | ${fmtMs(sumV8Fresh)}ms | ${fmtRatio(sumEcmarFresh, sumLumenFresh)} | ${fmtMs(sumEcmarWarm)}ms | ${fmtMs(sumLumenWarm)}ms | ${fmtMs(sumV8Warm)}ms | ${fmtRatio(sumEcmarWarm, sumLumenWarm)} | ${fmtRatio(sumEcmarWarm, sumV8Warm)} |`,
  );

  if (mismatches > 0) {
    process.exit(1);
  }
}

main();
