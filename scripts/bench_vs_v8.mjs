#!/usr/bin/env node
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import vm from "node:vm";

const WARMUP_RUNS = 1;
const MEASURED_RUNS = 5;
// `--steady` rule, applied to every engine (perf_bench mirrors these values).
const STEADY_WARMUP_RUNS = 30;
const STEADY_WARMUP_MS = 100;
const STEADY_MEASURED_RUNS = 15;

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
  {
    id: "B21",
    name: "threejs_project_scene",
    source: `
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
`,
  },
  {
    id: "B22",
    name: "array_sort_objects",
    source: `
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
`,
  },
  {
    id: "B23",
    name: "mat4_vec3_unrolled",
    source: `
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
`,
  },
  {
    id: "B24",
    name: "canvas2d_dispatch_6k",
    source: `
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
`,
  },
  {
    id: "B26",
    name: "map_set_ops",
    source: `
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
`,
  },
  {
    id: "B27",
    name: "json_parse_stringify",
    source: `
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
`,
  },
  {
    id: "B28",
    name: "closures_upvalues",
    source: `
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
`,
  },
  {
    id: "B29",
    name: "classes_inheritance",
    source: `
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
`,
  },
  {
    id: "B30",
    name: "destructuring_spread",
    source: `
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
`,
  },
  {
    id: "B31",
    name: "iterators_generators",
    source: `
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
`,
  },
  {
    id: "B32",
    name: "typed_array_dataview",
    source: `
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
`,
  },
  {
    id: "B33",
    name: "string_methods_unicode",
    source: `
function run() {
  var sample = "  héllo🚀world  ";
  var sum = 0;
  for (var i = 0; i < 5000; i++) {
    var t = sample.trim();
    var parts = t.split("🚀");
    var joined = parts.join("-");
    var low = joined.toLowerCase();
    var up = joined.toUpperCase();
    var pad = \`\${i}\`.padStart(6, "0");
    if (low.includes("héllo")) sum = (sum + 1) | 0;
    if (t.startsWith("hé")) sum = (sum + 2) | 0;
    if (t.endsWith("ld")) sum = (sum + 3) | 0;
    sum = (sum + low.indexOf("world") + up.length + pad.length) | 0;
  }
  return sum | 0;
}
run();
`,
  },
  {
    id: "B34",
    name: "promises_microtasks",
    source: `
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
`,
  },
  {
    id: "B35",
    name: "exceptions_try_finally",
    source: `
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
`,
  },
  {
    id: "B36",
    name: "bigint_arithmetic",
    source: `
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
`,
  },
  {
    id: "B37",
    name: "proxy_reflect_symbol",
    source: `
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
`,
  },
  {
    id: "B38",
    name: "async_await_chain",
    source: `
function addSettled(a) {
  return Promise.resolve(a + 1);
}
function addPending(a) {
  return new Promise(function(resolve) {
    Promise.resolve().then(function() { resolve(a + 2); });
  });
}
async function step(i, acc) {
  var x = await addSettled(acc);
  var y = await addPending(x);
  var z = await (y + (i & 3));
  return z | 0;
}
async function mayFail(i) {
  await null;
  if (i % 7 === 0) {
    throw new Error("fail" + (i & 15));
  }
  return i & 31;
}
async function run() {
  var acc = 0;
  var errs = 0;
  for (var i = 0; i < 4000; i++) {
    acc = await step(i, acc);
    try {
      acc = (acc + await mayFail(i)) | 0;
    } catch (e) {
      errs = (errs + e.message.length) | 0;
    }
  }
  return (acc * 31 + errs) | 0;
}
run();
`,
  },
  {
    id: "B39",
    name: "promise_all_fanout",
    source: `
async function fetchRecord(id) {
  var header = await Promise.resolve({ id: id, size: (id * 13) & 255 });
  await null;
  return { id: header.id, size: header.size, tag: "r" + (id & 7) };
}
async function loadPage(page) {
  var jobs = [];
  for (var i = 0; i < 40; i++) {
    jobs.push(fetchRecord(page * 40 + i));
  }
  var records = await Promise.all(jobs);
  var total = 0;
  for (var j = 0; j < records.length; j++) {
    total = (total + records[j].size + records[j].tag.length + records[j].id) | 0;
  }
  return total;
}
async function run() {
  var pages = [];
  for (var p = 0; p < 300; p++) {
    pages.push(loadPage(p));
  }
  var totals = await Promise.all(pages);
  var settled = await Promise.allSettled(totals.map((t, i) =>
    i % 5 === 0 ? Promise.reject(new Error("x" + i)) : Promise.resolve(t)
  ));
  return settled.reduce((s, r) =>
    (s * 7 + (r.status === "fulfilled" ? r.value : r.reason.message.length)) | 0, 0);
}
run();
`,
  },
  {
    id: "B40",
    name: "async_generators",
    source: `
async function* source(n) {
  for (var i = 0; i < n; i++) {
    yield { seq: i, value: (i * 37) & 1023 };
  }
}
async function* onlyOdd(input) {
  for await (const item of input) {
    if (item.value & 1) yield item;
  }
}
async function* batched(input, size) {
  var batch = [];
  for await (const item of input) {
    batch.push(item);
    if (batch.length === size) {
      yield batch;
      batch = [];
    }
  }
  if (batch.length) yield batch;
}
async function run() {
  var sum = 0;
  for await (const batch of batched(onlyOdd(source(15000)), 16)) {
    for (const item of batch) {
      sum = (sum + item.value + item.seq) | 0;
    }
    sum = (sum * 3 + batch.length) | 0;
  }
  for await (const v of [1, Promise.resolve(2), 3, Promise.resolve(4)]) {
    sum = (sum + v) | 0;
  }
  return sum;
}
run();
`,
  },
  {
    id: "B41",
    name: "arrow_this_chains",
    source: `
class Catalog {
  constructor(n) {
    this.minStock = 3;
    this.taxRate = 7;
    this.items = [];
    for (var i = 0; i < n; i++) {
      this.items.push({ id: i, price: (i * 97) % 500 + 1, stock: (i * 31) % 11, cat: i & 7 });
    }
  }
  report(cat) {
    var inCat = this.items.filter((it) => it.cat === cat && it.stock >= this.minStock);
    var priced = inCat.map((it) => ({ id: it.id, total: it.price * (100 + this.taxRate), stock: it.stock }));
    var value = priced.reduce((s, it) => (s + it.total * it.stock) | 0, this.taxRate);
    var first = priced.find((it) => it.total > 400 * this.taxRate);
    var scarce = inCat.some((it) => it.stock === this.minStock);
    var all = inCat.every((it) => it.price > this.minStock - 3);
    return (value + (first ? first.id : -1) + (scarce ? 1 : 0) + (all ? 2 : 0) + priced.length) | 0;
  }
}
function run() {
  var catalog = new Catalog(400);
  var acc = 0;
  for (var round = 0; round < 2400; round++) {
    catalog.minStock = 1 + (round % 5);
    acc = (acc * 31 + catalog.report(round & 7)) | 0;
  }
  return acc;
}
run();
`,
  },
  {
    id: "B42",
    name: "event_emitter",
    source: `
class Emitter {
  constructor() {
    this.handlers = Object.create(null);
  }
  on(type, fn) {
    (this.handlers[type] || (this.handlers[type] = [])).push(fn);
    return () => this.off(type, fn);
  }
  off(type, fn) {
    var list = this.handlers[type];
    if (list) this.handlers[type] = list.filter((h) => h !== fn);
  }
  emit(type, ...args) {
    var list = this.handlers[type];
    if (!list) return 0;
    for (const h of list.slice()) {
      h.apply(this, args);
    }
    return list.length;
  }
}
class Store extends Emitter {
  constructor() {
    super();
    this.clicks = 0;
    this.keys = 0;
    this.scroll = 0;
    this.on("click", (x, y) => { this.clicks = (this.clicks + x + y) | 0; });
    this.on("key", (code) => { this.keys = (this.keys + code) | 0; });
    this.on("scroll", (d) => { this.scroll = (this.scroll + d) | 0; });
    this.on("scroll", function(d) { this.clicks = (this.clicks ^ d) | 0; });
  }
}
function run() {
  var store = new Store();
  var delivered = 0;
  var dispose = null;
  for (var i = 0; i < 40000; i++) {
    switch (i % 3) {
      case 0: delivered += store.emit("click", i & 255, i & 63); break;
      case 1: delivered += store.emit("key", 32 + (i % 90)); break;
      default: delivered += store.emit("scroll", (i & 15) - 7);
    }
    if (i % 200 === 0) {
      if (dispose) dispose();
      dispose = store.on("key", (code) => { store.scroll = (store.scroll + (code & 3)) | 0; });
    }
    delivered += store.emit("missing", i);
  }
  return (store.clicks + store.keys * 3 + store.scroll * 7 + delivered) | 0;
}
run();
`,
  },
  {
    id: "B43",
    name: "regex_named_groups",
    source: `
function buildLog(n) {
  var levels = ["INFO", "WARN", "ERROR", "DEBUG"];
  var lines = [];
  for (var i = 0; i < n; i++) {
    lines.push("2024-" + String(1 + (i % 12)).padStart(2, "0") + "-" +
      String(1 + (i % 28)).padStart(2, "0") + " [" + levels[i & 3] + "] user=u" + (i % 97) +
      " latency=" + ((i * 53) % 900) + "ms");
  }
  return lines.join("\\n");
}
var LOG = buildLog(4000);
function run() {
  var sum = 0;
  var line = /(?<year>\\d{4})-(?<month>\\d\\d)-(?<day>\\d\\d) \\[(?<level>[A-Z]+)\\]/g;
  var m;
  while ((m = line.exec(LOG)) !== null) {
    sum = (sum + Number(m.groups.month) * 31 + Number(m.groups.day) + m.groups.level.length) | 0;
  }
  for (const hit of LOG.matchAll(/user=u(?<user>\\d+) latency=(?<ms>\\d+)ms/g)) {
    sum = (sum * 3 + Number(hit.groups.user) + Number(hit.groups.ms)) | 0;
  }
  var iso = LOG.replace(/(?<y>\\d{4})-(?<mo>\\d\\d)-(?<d>\\d\\d)/g, "$<d>/$<mo>/$<y>");
  for (var i = 0; i < iso.length; i += 101) {
    sum = (sum * 31 + iso.charCodeAt(i)) | 0;
  }
  return (sum + iso.split("\\n").filter((l) => /ERROR|WARN/.test(l)).length) | 0;
}
run();
`,
  },
  {
    id: "B44",
    name: "regex_sticky_lexer",
    source: `
var PATTERN = /(?<ws>\\s+)|(?<num>\\d+(?:\\.\\d+)?)|(?<id>[A-Za-z_]\\w*)|(?<str>"(?:[^"\\\\]|\\\\.)*")|(?<op>===|=>|<=|>=|&&|\\|\\||[{}()\\[\\];,.+\\-*\\/=<>!])/y;
function buildCode(n) {
  var out = [];
  for (var i = 0; i < n; i++) {
    out.push('const v' + i + ' = items.map((x) => x * ' + i + '.5 + "s\\\\"' + (i & 7) + '");\\n');
    out.push('if (v' + i + ' >= 10 && !done) { total = total + v' + i + '; }\\n');
  }
  return out.join("");
}
var CODE = buildCode(500);
function run() {
  var counts = { ws: 0, num: 0, id: 0, str: 0, op: 0 };
  var sum = 0;
  PATTERN.lastIndex = 0;
  var pos = 0;
  while (pos < CODE.length) {
    PATTERN.lastIndex = pos;
    var m = PATTERN.exec(CODE);
    if (m === null) throw new Error("lex error at " + pos);
    var g = m.groups;
    var kind = g.ws !== undefined ? "ws" : g.num !== undefined ? "num" :
      g.id !== undefined ? "id" : g.str !== undefined ? "str" : "op";
    counts[kind]++;
    sum = (sum * 31 + m[0].length + m[0].charCodeAt(0)) | 0;
    pos = PATTERN.lastIndex;
  }
  return (sum + counts.ws + counts.num * 3 + counts.id * 5 + counts.str * 7 + counts.op * 11) | 0;
}
run();
`,
  },
  {
    id: "B45",
    name: "bigint_256_modmul",
    source: `
var P = 0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2fn;
var GX = 0x79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798n;
var GY = 0x483ada7726a3c4655da4fbfc0e1108a8fd17b448a68554199c47d08ffb10d4b8n;
function modpow(base, exp, mod) {
  var result = 1n;
  while (exp > 0n) {
    if (exp & 1n) result = (result * base) % mod;
    base = (base * base) % mod;
    exp >>= 1n;
  }
  return result;
}
function run() {
  var a = GX;
  var b = GY;
  for (var i = 0; i < 5000; i++) {
    a = (a * b) % P;
    b = (b * b + a) % P;
  }
  var inv = modpow(a, P - 2n, P);
  var one = (a * inv) % P;
  var mix = a ^ (b >> 3n) ^ inv;
  var sum = 0;
  while (mix > 0n) {
    sum = (sum * 31 + Number(mix & 0xffffffn)) | 0;
    mix >>= 24n;
  }
  return (sum + Number(one)) | 0;
}
run();
`,
  },
  {
    id: "B46",
    name: "array_queue_splice",
    source: `
function run() {
  var list = [];
  for (var i = 0; i < 12000; i++) {
    list.push((i * 131) % 1009);
  }
  var queue = list.slice(0, 3000);
  var sum = 0;
  var steps = 0;
  while (queue.length > 0) {
    var v = queue.shift();
    sum = (sum + v) | 0;
    if (steps++ < 30000 && (v & 3) !== 0) queue.push(v >> 1);
  }
  for (var k = 0; k < 1500; k++) {
    var at = (k * 17) % list.length;
    var removed = list.splice(at, 3, k, k + 1);
    sum = (sum + removed[0] + removed.length) | 0;
  }
  for (var j = 0; j < list.length; j++) {
    sum = (sum * 3 + list[j]) | 0;
  }
  var stack = [];
  for (var s = 0; s < 3000; s++) {
    stack.push(s);
    if ((s & 3) === 3) sum = (sum + stack.pop() + stack.pop()) | 0;
  }
  return (sum + list.length + stack.indexOf(100) + stack.reverse()[0]) | 0;
}
run();
`,
  },
  {
    id: "B47",
    name: "sort_numbers_objects",
    source: `
function run() {
  var seed = 7;
  var nums = [];
  var people = [];
  for (var i = 0; i < 6000; i++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) | 0;
    var r = (seed >>> 8) % 100000;
    nums.push(r);
    people.push({ id: i, age: 18 + (r % 60), name: "p" + (r % 500), score: r / 100 });
  }
  nums.sort((a, b) => a - b);
  var byText = nums.slice(0, 500).sort();
  people.sort((a, b) => a.age - b.age || a.name.localeCompare(b.name) || a.id - b.id);
  var sum = 0;
  for (var j = 0; j < nums.length; j += 7) {
    sum = (sum * 31 + nums[j]) | 0;
  }
  for (var t = 0; t < byText.length; t += 11) {
    sum = (sum * 31 + byText[t]) | 0;
  }
  for (var k = 0; k < people.length; k += 13) {
    sum = (sum * 31 + people[k].id + people[k].age) | 0;
  }
  return sum;
}
run();
`,
  },
  {
    id: "B48",
    name: "matrix_dp_floodfill",
    source: `
function multiply(a, b, n) {
  var out = [];
  for (var i = 0; i < n; i++) {
    var row = new Array(n);
    for (var j = 0; j < n; j++) {
      var s = 0;
      for (var k = 0; k < n; k++) {
        s += a[i][k] * b[k][j];
      }
      row[j] = s % 10007;
    }
    out.push(row);
  }
  return out;
}
function editDistance(a, b) {
  var dp = [];
  for (var i = 0; i <= a.length; i++) {
    dp.push([i]);
  }
  for (var j = 1; j <= b.length; j++) {
    dp[0][j] = j;
  }
  for (var x = 1; x <= a.length; x++) {
    for (var y = 1; y <= b.length; y++) {
      var cost = a[x - 1] === b[y - 1] ? 0 : 1;
      dp[x][y] = Math.min(dp[x - 1][y] + 1, dp[x][y - 1] + 1, dp[x - 1][y - 1] + cost);
    }
  }
  return dp[a.length][b.length];
}
function floodFill(w, h) {
  var grid = [];
  for (var y = 0; y < h; y++) {
    var row = [];
    for (var x = 0; x < w; x++) {
      row.push((x * 7 + y * 13) % 11 === 0 ? 1 : 0);
    }
    grid.push(row);
  }
  var label = 2;
  var filled = 0;
  for (var sy = 0; sy < h; sy++) {
    for (var sx = 0; sx < w; sx++) {
      if (grid[sy][sx] !== 0) continue;
      var stack = [[sx, sy]];
      grid[sy][sx] = label;
      while (stack.length) {
        var [cx, cy] = stack.pop();
        filled++;
        for (var [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          var nx = cx + dx, ny = cy + dy;
          if (nx >= 0 && ny >= 0 && nx < w && ny < h && grid[ny][nx] === 0) {
            grid[ny][nx] = label;
            stack.push([nx, ny]);
          }
        }
      }
      label++;
    }
  }
  return filled * 31 + label;
}
function run() {
  var n = 72;
  var a = [];
  for (var i = 0; i < n; i++) {
    a.push([]);
    for (var j = 0; j < n; j++) {
      a[i].push((i * j + i + 1) % 101);
    }
  }
  var m = multiply(multiply(a, a, n), a, n);
  var sum = 0;
  for (var d = 0; d < n; d++) {
    sum = (sum + m[d][d] + m[d][n - 1 - d]) | 0;
  }
  sum = (sum * 31 + editDistance("the quick brown fox jumps over the lazy dog".repeat(3), "pack my box with five dozen liquor jugs".repeat(3))) | 0;
  return (sum * 31 + floodFill(120, 100)) | 0;
}
run();
`,
  },
  {
    id: "B49",
    name: "parser_evaluator",
    source: `
function tokenize(src) {
  var tokens = [];
  var i = 0;
  while (i < src.length) {
    var c = src.charCodeAt(i);
    if (c === 32 || c === 10) {
      i++;
    } else if (c >= 48 && c <= 57) {
      var n = 0;
      while (i < src.length && (c = src.charCodeAt(i)) >= 48 && c <= 57) {
        n = n * 10 + (c - 48);
        i++;
      }
      tokens.push({ type: "num", value: n });
    } else if (c >= 97 && c <= 122) {
      var start = i;
      while (i < src.length && (c = src.charCodeAt(i)) >= 97 && c <= 122) i++;
      tokens.push({ type: "name", value: src.slice(start, i) });
    } else {
      tokens.push({ type: "punct", value: src[i++] });
    }
  }
  tokens.push({ type: "eof", value: "" });
  return tokens;
}
function parse(tokens) {
  var pos = 0;
  function peek() { return tokens[pos].value; }
  function next() { return tokens[pos++]; }
  function primary() {
    var t = next();
    if (t.type === "num") return { kind: "lit", value: t.value };
    if (t.type === "name") return { kind: "ref", name: t.value };
    if (t.value === "(") {
      var inner = additive();
      next();
      return inner;
    }
    throw new SyntaxError(\`unexpected \${t.value} at \${pos}\`);
  }
  function term() {
    var left = primary();
    while (peek() === "*" || peek() === "%") {
      var op = next().value;
      left = { kind: "bin", op, left, right: primary() };
    }
    return left;
  }
  function additive() {
    var left = term();
    while (peek() === "+" || peek() === "-") {
      var op = next().value;
      left = { kind: "bin", op, left, right: term() };
    }
    return left;
  }
  var statements = [];
  while (tokens[pos].type !== "eof") {
    var name = next().value;
    next();
    statements.push({ name, expr: additive() });
    next();
  }
  return statements;
}
function evaluate(node, env) {
  switch (node.kind) {
    case "lit": return node.value;
    case "ref": return env[node.name] || 0;
    default: {
      var a = evaluate(node.left, env);
      var b = evaluate(node.right, env);
      if (node.op === "+") return (a + b) | 0;
      if (node.op === "-") return (a - b) | 0;
      if (node.op === "*") return Math.imul(a, b);
      return b === 0 ? 0 : a % b;
    }
  }
}
function generate(n) {
  var names = ["alpha", "beta", "gamma", "delta", "omega"];
  var src = "";
  for (var i = 0; i < n; i++) {
    src += \`\${names[i % 5]} = (\${names[(i + 1) % 5]} + \${i}) * \${(i % 9) + 2} - \${names[(i + 3) % 5]} % \${(i % 13) + 1};\\n\`;
  }
  return src;
}
function run() {
  var program = parse(tokenize(generate(2000)));
  var env = {};
  var sum = 0;
  for (var round = 0; round < 3; round++) {
    for (const st of program) {
      env[st.name] = evaluate(st.expr, env);
      sum = (sum * 31 + env[st.name]) | 0;
    }
  }
  return sum;
}
run();
`,
  },
  {
    id: "B50",
    name: "map_set_weakmap_cache",
    source: `
class LruCache {
  constructor(limit) {
    this.limit = limit;
    this.map = new Map();
  }
  get(key) {
    var v = this.map.get(key);
    if (v !== undefined) {
      this.map.delete(key);
      this.map.set(key, v);
    }
    return v;
  }
  set(key, value) {
    this.map.set(key, value);
    if (this.map.size > this.limit) {
      this.map.delete(this.map.keys().next().value);
    }
  }
}
function run() {
  var cache = new LruCache(256);
  var meta = new WeakMap();
  var nodes = [];
  for (var n = 0; n < 200; n++) {
    nodes.push({ id: n });
  }
  var sum = 0;
  var hits = 0;
  for (var i = 0; i < 30000; i++) {
    var key = "item:" + ((i * i + 3 * i) % 701);
    var v = cache.get(key);
    if (v === undefined) {
      cache.set(key, { key, len: key.length, at: i });
    } else {
      hits++;
      sum = (sum + v.at + v.len) | 0;
    }
    var node = nodes[(i * 7) % nodes.length];
    var info = meta.get(node);
    if (!info) meta.set(node, info = { seen: 0 });
    info.seen++;
    sum = (sum + info.seen) | 0;
  }
  var live = new Set(nodes);
  for (const node of live) {
    if (node.id % 3 === 0) live.delete(node);
    else if (node.id % 50 === 1) live.add({ id: node.id + 1000 });
  }
  for (const [k, val] of cache.map) {
    if (val.at & 1) cache.map.delete(k);
    else sum = (sum * 31 + val.at) | 0;
  }
  return (sum + hits * 3 + live.size * 5 + cache.map.size * 7) | 0;
}
run();
`,
  },
  {
    id: "B51",
    name: "megamorphic_dictionary",
    source: `
var run = (function() {
  function makeShapes() {
    var out = [];
    for (var i = 0; i < 48; i++) {
      var o = {};
      for (var p = 0; p < i % 12; p++) {
        o["pad" + i + "_" + p] = p;
      }
      o.kind = i % 5;
      o.width = i + 1;
      o.height = (i * 3) % 17;
      if (i & 1) o.depth = 2;
      out.push(o);
    }
    return out;
  }
  var SHAPES = makeShapes();
  function area(o) {
    return (o.width * o.height * (o.depth || 1) + o.kind) | 0;
  }
  return function run() {
    var sum = 0;
    for (var i = 0; i < 100000; i++) {
      sum = (sum + area(SHAPES[(i * 7) % 48])) | 0;
    }
    var dict = {};
    var words = ["id", "name", "type", "value", "parent", "child", "next", "prev"];
    for (var j = 0; j < 12000; j++) {
      var key = words[j & 7] + "_" + (j % 311);
      if (key in dict) dict[key] += 1;
      else dict[key] = 1;
      if (j % 5 === 0) delete dict[words[(j + 3) & 7] + "_" + ((j * 3) % 311)];
    }
    var keys = Object.keys(dict);
    for (var k = 0; k < keys.length; k++) {
      sum = (sum * 31 + dict[keys[k]] + keys[k].length) | 0;
    }
    var counted = 0;
    for (var name in dict) {
      if (Object.prototype.hasOwnProperty.call(dict, name)) counted++;
    }
    return (sum + counted) | 0;
  };
})();
run();
`,
  },
  {
    id: "B52",
    name: "immutable_reducer",
    source: `
function reducer(state, action) {
  switch (action.type) {
    case "add":
      return { ...state, todos: [...state.todos, { id: action.id, title: "todo " + action.id, done: false }] };
    case "toggle":
      return { ...state, todos: state.todos.map((t) => t.id === action.id ? { ...t, done: !t.done } : t) };
    case "remove":
      return { ...state, todos: state.todos.filter((t) => t.id !== action.id) };
    case "filter": {
      const { filter, ...rest } = state;
      return { ...rest, filter: action.value };
    }
    default:
      return state;
  }
}
function select(state) {
  const [first = null, ...others] = state.todos.filter((t) =>
    state.filter === "all" || (state.filter === "done") === t.done);
  return { first, count: others.length + (first ? 1 : 0) };
}
function run() {
  var state = { todos: [], filter: "all", user: { name: "a", prefs: { theme: "dark" } } };
  var sum = 0;
  var nextId = 0;
  var filters = ["all", "done", "open"];
  for (var i = 0; i < 1500; i++) {
    var action;
    if (i % 3 === 0 || state.todos.length < 5) action = { type: "add", id: nextId++ };
    else if (i % 7 === 0) action = { type: "remove", id: state.todos[i % state.todos.length].id };
    else if (i % 11 === 0) action = { type: "filter", value: filters[i % 3] };
    else action = { type: "toggle", id: state.todos[(i * 13) % state.todos.length].id };
    state = reducer(state, action);
    const { first, count } = select(state);
    sum = (sum * 31 + count + (first ? first.id : 0)) | 0;
  }
  return (sum + state.todos.length + state.user.prefs.theme.length) | 0;
}
run();
`,
  },
  {
    id: "B53",
    name: "vdom_diff_patch",
    source: `
function h(tag, props, ...children) {
  return { tag, props: props || {}, children };
}
function view(state) {
  return h("ul", { class: "list", "data-n": state.rows.length },
    ...state.rows.map((r) =>
      h("li", { key: r.id, class: r.id === state.selected ? "on" : "off" },
        h("span", null, r.label),
        h("b", { title: "v" + r.value }, String(r.value)))));
}
function create(vnode, stats) {
  if (typeof vnode === "string") return { text: vnode };
  stats.created++;
  var el = { tag: vnode.tag, attrs: {}, nodes: [] };
  for (var k in vnode.props) el.attrs[k] = vnode.props[k];
  for (const c of vnode.children) el.nodes.push(create(c, stats));
  return el;
}
function patch(el, prev, next, stats) {
  if (typeof next === "string" || typeof prev === "string") {
    if (prev !== next) {
      stats.text++;
      return create(next, stats);
    }
    return el;
  }
  if (prev.tag !== next.tag) return create(next, stats);
  for (var k in next.props) {
    if (prev.props[k] !== next.props[k]) {
      el.attrs[k] = next.props[k];
      stats.attrs++;
    }
  }
  for (var old in prev.props) {
    if (!(old in next.props)) delete el.attrs[old];
  }
  var len = next.children.length;
  for (var i = 0; i < len; i++) {
    el.nodes[i] = i < prev.children.length
      ? patch(el.nodes[i], prev.children[i], next.children[i], stats)
      : create(next.children[i], stats);
  }
  el.nodes.length = len;
  return el;
}
function run() {
  var stats = { created: 0, text: 0, attrs: 0 };
  var state = { selected: 0, rows: [] };
  for (var i = 0; i < 100; i++) {
    state.rows.push({ id: i, label: "row " + i, value: i });
  }
  var prev = view(state);
  var root = create(prev, stats);
  for (var frame = 1; frame <= 100; frame++) {
    var rows = state.rows.map((r) => (r.id + frame) % 9 === 0 ? { ...r, value: r.value + frame } : r);
    if (frame % 10 === 0) rows = rows.slice(5);
    if (frame % 7 === 0) rows = rows.concat({ id: 1000 + frame, label: "new " + frame, value: frame });
    state = { selected: (frame * 3) % 100, rows };
    var next = view(state);
    root = patch(root, prev, next, stats);
    prev = next;
  }
  var sum = (stats.created * 31 + stats.text * 7 + stats.attrs) | 0;
  for (const li of root.nodes) {
    sum = (sum * 31 + li.attrs.class.length + li.nodes[1].nodes[0].text.length + li.attrs.key) | 0;
  }
  return sum;
}
run();
`,
  },
  {
    id: "B54",
    name: "class_private_accessors",
    source: `
class Shape {
  static count = 0;
  static create(kind, size) {
    Shape.count++;
    return kind === 0 ? new Square(size) : kind === 1 ? new Circle(size) : new Cube(size);
  }
  #size;
  #hits = 0;
  constructor(size) {
    this.#size = size;
  }
  get size() {
    return this.#size;
  }
  set size(v) {
    this.#size = v > 100 ? 1 : v;
  }
  get hits() {
    return this.#hits;
  }
  #touch() {
    this.#hits++;
  }
  area() {
    this.#touch();
    return this.#size;
  }
  describe() {
    return "shape";
  }
}
class Square extends Shape {
  area() {
    return super.area() * this.size;
  }
  describe() {
    return "square:" + super.describe();
  }
}
class Circle extends Shape {
  area() {
    return (super.area() * this.size * 355 / 113) | 0;
  }
}
class Cube extends Square {
  #faces = 6;
  area() {
    return super.area() * this.#faces;
  }
  describe() {
    return "cube:" + super.describe();
  }
}
function run() {
  Shape.count = 0;
  var shapes = [];
  for (var i = 0; i < 300; i++) {
    shapes.push(Shape.create(i % 3, 1 + (i % 50)));
  }
  var sum = 0;
  for (var round = 0; round < 1800; round++) {
    for (var j = 0; j < shapes.length; j++) {
      var s = shapes[j];
      sum = (sum + s.area()) | 0;
      s.size = s.size + 1;
    }
  }
  for (const s of shapes) {
    sum = (sum * 31 + s.hits + s.size + s.describe().length) | 0;
  }
  return (sum + Shape.count) | 0;
}
run();
`,
  },
  {
    id: "B55",
    name: "tree_recursion",
    source: `
var run = (function() {
  function height(n) {
    return n === null ? 0 : n.height;
  }
  function make(key, left, right) {
    return { key, left, right, height: 1 + Math.max(height(left), height(right)) };
  }
  function rotate(key, left, right) {
    var hl = height(left), hr = height(right);
    if (hl > hr + 1) {
      if (height(left.left) >= height(left.right)) {
        return make(left.key, left.left, make(key, left.right, right));
      }
      return make(left.right.key, make(left.key, left.left, left.right.left), make(key, left.right.right, right));
    }
    if (hr > hl + 1) {
      if (height(right.right) >= height(right.left)) {
        return make(right.key, make(key, left, right.left), right.right);
      }
      return make(right.left.key, make(key, left, right.left.left), make(right.key, right.left.right, right.right));
    }
    return make(key, left, right);
  }
  function insert(node, key) {
    if (node === null) return make(key, null, null);
    if (key < node.key) return rotate(node.key, insert(node.left, key), node.right);
    if (key > node.key) return rotate(node.key, node.left, insert(node.right, key));
    return node;
  }
  function walk(node, visit, depth) {
    if (node === null) return;
    walk(node.left, visit, depth + 1);
    visit(node.key, depth);
    walk(node.right, visit, depth + 1);
  }
  class Num {
    constructor(v) { this.v = v; }
    eval() { return this.v; }
  }
  class Add {
    constructor(a, b) { this.a = a; this.b = b; }
    eval() { return (this.a.eval() + this.b.eval()) | 0; }
  }
  class Mul {
    constructor(a, b) { this.a = a; this.b = b; }
    eval() { return Math.imul(this.a.eval(), this.b.eval()); }
  }
  class Neg {
    constructor(a) { this.a = a; }
    eval() { return -this.a.eval() | 0; }
  }
  function build(depth, seed) {
    if (depth === 0) return new Num(seed % 13);
    switch (seed % 3) {
      case 0: return new Add(build(depth - 1, seed * 2 + 1), build(depth - 1, seed + 3));
      case 1: return new Mul(build(depth - 1, seed + 1), build(depth - 1, seed * 2 + 5));
      default: return new Neg(build(depth - 1, seed + 2));
    }
  }
  return function run() {
    var root = null;
    for (var i = 0; i < 8000; i++) {
      root = insert(root, (i * 7919) % 100003);
    }
    var sum = 0;
    walk(root, (key, depth) => { sum = (sum * 31 + key + depth) | 0; }, 0);
    var expr = build(14, 1);
    for (var r = 0; r < 40; r++) {
      sum = (sum * 31 + expr.eval()) | 0;
    }
    return (sum + root.height) | 0;
  };
})();
run();
`,
  },
  {
    id: "B56",
    name: "sha256",
    source: `
var run = (function() {
  var K = new Uint32Array(64);
  var H0 = new Uint32Array(8);
  (function() {
    var primes = [];
    for (var n = 2; primes.length < 64; n++) {
      if (primes.every((p) => n % p !== 0)) primes.push(n);
    }
    for (var i = 0; i < 64; i++) {
      K[i] = (Math.pow(primes[i], 1 / 3) % 1) * 4294967296;
      if (i < 8) H0[i] = (Math.sqrt(primes[i]) % 1) * 4294967296;
    }
  })();
  function rotr(x, n) {
    return (x >>> n) | (x << (32 - n));
  }
  function sha256(data) {
    var len = data.length;
    var blocks = ((len + 8) >> 6) + 1;
    var words = new Uint32Array(blocks * 16);
    for (var i = 0; i < len; i++) {
      words[i >> 2] |= data[i] << (24 - (i & 3) * 8);
    }
    words[len >> 2] |= 0x80 << (24 - (len & 3) * 8);
    words[blocks * 16 - 1] = len * 8;
    var h = Uint32Array.from(H0);
    var w = new Int32Array(64);
    for (var off = 0; off < words.length; off += 16) {
      var a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
      for (var t = 0; t < 64; t++) {
        if (t < 16) {
          w[t] = words[off + t];
        } else {
          var x = w[t - 15], y = w[t - 2];
          var s0 = rotr(x, 7) ^ rotr(x, 18) ^ (x >>> 3);
          var s1 = rotr(y, 17) ^ rotr(y, 19) ^ (y >>> 10);
          w[t] = (w[t - 16] + s0 + w[t - 7] + s1) | 0;
        }
        var S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        var ch = (e & f) ^ (~e & g);
        var t1 = (hh + S1 + ch + K[t] + w[t]) | 0;
        var S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        var maj = (a & b) ^ (a & c) ^ (b & c);
        hh = g; g = f; f = e; e = (d + t1) | 0;
        d = c; c = b; b = a; a = (t1 + S0 + maj) | 0;
      }
      h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    return h;
  }
  return function run() {
    var data = new Uint8Array(65536);
    for (var i = 0; i < data.length; i++) {
      data[i] = (i * 31 + (i >> 5)) & 255;
    }
    var sum = 0;
    for (var round = 0; round < 6; round++) {
      var digest = sha256(data);
      for (var k = 0; k < 8; k++) {
        sum = (sum * 31 + digest[k]) | 0;
        data[k * 4] = digest[k] & 255;
      }
    }
    return sum;
  };
})();
run();
`,
  },
  {
    id: "B57",
    name: "lz_compress_bytes",
    source: `
function compress(src, out) {
  var head = new Int32Array(4096).fill(-1);
  var ip = 0, op = 0, lit = 0;
  function flush(end) {
    while (lit < end) {
      var n = Math.min(end - lit, 128);
      out[op++] = n - 1;
      for (var i = 0; i < n; i++) out[op++] = src[lit++];
    }
  }
  while (ip + 3 < src.length) {
    var h = ((src[ip] << 6) ^ (src[ip + 1] << 3) ^ src[ip + 2]) & 4095;
    var ref = head[h];
    head[h] = ip;
    var len = 0;
    if (ref >= 0 && ip - ref < 65536) {
      while (len < 130 && ip + len < src.length && src[ref + len] === src[ip + len]) len++;
    }
    if (len >= 4) {
      flush(ip);
      var dist = ip - ref;
      out[op++] = 128 | (len - 4);
      out[op++] = dist >> 8;
      out[op++] = dist & 255;
      ip += len;
      lit = ip;
    } else {
      ip++;
    }
  }
  flush(src.length);
  return op;
}
function decompress(src, n, out) {
  var ip = 0, op = 0;
  while (ip < n) {
    var c = src[ip++];
    if (c < 128) {
      for (var i = 0; i <= c; i++) out[op++] = src[ip++];
    } else {
      var len = (c & 127) + 4;
      var dist = (src[ip] << 8) | src[ip + 1];
      ip += 2;
      for (var j = 0; j < len; j++, op++) out[op] = out[op - dist];
    }
  }
  return op;
}
function run() {
  var words = ["the ", "engine ", "runs ", "bytes ", "fast ", "loop ", "code ", "data "];
  var input = new Uint8Array(250000);
  var p = 0, seed = 1;
  while (p < input.length) {
    seed = (Math.imul(seed, 1103515245) + 12345) | 0;
    var w = words[(seed >>> 16) & 7];
    for (var i = 0; i < w.length && p < input.length; i++) input[p++] = w.charCodeAt(i);
    if (((seed >>> 8) & 15) === 0 && p < input.length) input[p++] = seed & 255;
  }
  var packed = new Uint8Array(320000);
  var size = compress(input, packed);
  var back = new Uint8Array(input.length);
  var n = decompress(packed, size, back);
  var sum = (size * 31 + n) | 0;
  for (var k = 0; k < input.length; k++) {
    if (back[k] !== input[k]) return -1;
  }
  for (var j = 0; j < size; j += 17) sum = (sum * 31 + packed[j]) | 0;
  return sum;
}
run();
`,
  },
  {
    id: "B58",
    name: "date_number_format",
    source: `
function run() {
  var sum = 0;
  var base = 1700000000000;
  function mix(s) {
    for (var i = 0; i < s.length; i++) sum = (sum * 31 + s.charCodeAt(i)) | 0;
  }
  for (var i = 0; i < 1500; i++) {
    var d = new Date(base + i * 86461000);
    var iso = d.toISOString();
    mix(d.getUTCFullYear() + "/" + (d.getUTCMonth() + 1) + "/" + d.getUTCDate() + " " + d.getUTCDay());
    sum = (sum + (Date.parse(iso) - d.getTime()) + Date.UTC(2000, i % 12, 1) % 1000003) | 0;
    var price = (i * 7919 % 100000) / 7;
    var text = price.toFixed(2);
    sum = (sum + Math.round(parseFloat(text) * 100) + parseInt(text, 10)) | 0;
    var hex = (i * 2654435761 >>> 0).toString(16).padStart(8, "0");
    sum = (sum + parseInt(hex, 16) % 9973 + parseInt((i * 31).toString(36), 36)) | 0;
    mix(hex + (i & 255).toString(2) + Number("0x" + hex.slice(0, 4)) + String(price).slice(0, 8));
    mix(iso.slice(11, 19));
  }
  return sum;
}
run();
`,
  },
  {
    id: "B59",
    name: "large_heap_churn",
    source: `
var run = (function() {
  var COUNT = 60000;
  function makeRecord(i) {
    return { id: i, name: "record-" + i, tags: [i & 7, i & 31], meta: { score: (i * 37) % 1000, latest: null } };
  }
  var RETAINED = [];
  var INDEX = new Map();
  for (var r = 0; r < COUNT; r++) {
    var rec = makeRecord(r);
    RETAINED.push(rec);
    INDEX.set(rec.name, rec);
  }
  return function run() {
    var sum = 0;
    for (var i = 0; i < 30000; i++) {
      var slot = (i * 7919) % COUNT;
      var event = { seq: i, payload: [i, i + 1, i + 2], note: "e" + (i & 1023) };
      var target = RETAINED[slot];
      target.meta.latest = event;
      sum = (sum + target.meta.score + target.tags[1] + target.meta.latest.payload[2] + event.note.length) | 0;
      if ((i & 15) === 0) {
        var fresh = makeRecord(slot);
        RETAINED[slot] = fresh;
        INDEX.set(fresh.name, fresh);
      }
      if ((i & 63) === 0) {
        sum = (sum + INDEX.get("record-" + ((i * 13) % COUNT)).id) | 0;
      }
    }
    return sum;
  };
})();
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
  let interleaved = false;
  let rounds = null;
  let outPath = null;
  let noSave = false;
  let steady = false;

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
    } else if (arg === "--steady") {
      steady = true;
    } else if (arg === "--interleaved") {
      interleaved = true;
    } else if (arg === "--rounds") {
      if (i + 1 >= argv.length) {
        throw new Error("missing value for --rounds");
      }
      const rawRounds = argv[++i];
      const parsedRounds = Number.parseInt(rawRounds, 10);
      if (!/^\d+$/.test(rawRounds) || parsedRounds < 1) {
        throw new Error(`invalid value for --rounds: ${rawRounds}`);
      }
      rounds = parsedRounds;
    } else if (arg === "--out") {
      if (i + 1 >= argv.length) {
        throw new Error("missing value for --out");
      }
      outPath = argv[++i];
    } else if (arg === "--no-save") {
      noSave = true;
    } else if (arg === "--jit" || arg === "--no-jit" || arg === "--sync-jit") {
      extraFlags.push(arg);
    } else {
      throw new Error(`unknown argument: ${arg}`);
    }
  }

  if (rounds === null) {
    rounds = interleaved ? 3 : 1;
  }

  if (noLumen) {
    lumenBin = null;
  } else if (lumenBin === null) {
    for (const name of ["lumen", "lumen-cli"]) {
      const candidate = path.join(path.dirname(bin), "..", name);
      if (fs.existsSync(candidate)) {
        lumenBin = candidate;
        break;
      }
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

  return { bin, extraFlags, filter, lumenBin, jscBin, interleaved, rounds, outPath, noSave, steady };
}

function resolveGitShortSha() {
  try {
    return execFileSync("git", ["rev-parse", "--short", "HEAD"], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "ignore"],
    }).trim() || "nogit";
  } catch {
    return "nogit";
  }
}

function setupResultCapture({ outPath, noSave, headerLine }) {
  if (noSave) return;
  const sha = resolveGitShortSha();
  const stamp = new Date().toISOString().replace(/[:.]/g, "-").replace("Z", "Z");
  const defaultDir = path.join(process.cwd(), ".cache", "bench");
  const targetPath = outPath
    ? path.resolve(outPath)
    : path.join(defaultDir, `bench-${stamp}-${sha}.txt`);
  const lines = [
    `# Timestamp: ${new Date().toISOString()}`,
    `# Commit: ${sha}`,
    `# Env: ${headerLine}`,
    `# Args: ${process.argv.slice(2).join(" ")}`,
    "",
  ];
  const origLog = console.log.bind(console);
  console.log = (...args) => {
    lines.push(args.map((a) => (typeof a === "string" ? a : String(a))).join(" "));
    origLog(...args);
  };
  let flushed = false;
  const flush = () => {
    if (flushed) return;
    flushed = true;
    try {
      fs.mkdirSync(path.dirname(targetPath), { recursive: true });
      const body = `${lines.join("\n")}\n`;
      fs.writeFileSync(targetPath, body, "utf8");
      if (!outPath) {
        fs.writeFileSync(path.join(defaultDir, "latest.txt"), body, "utf8");
      }
      const rel = path.relative(process.cwd(), targetPath) || targetPath;
      console.error(`Saved benchmark results: ${rel}`);
    } catch (err) {
      console.error(`WARN: failed to save benchmark results to ${targetPath}: ${err.message}`);
    }
  };
  process.on("exit", flush);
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

// perf_bench exits non-zero when any row fails. The rows it printed stay valid.
function execPerfBench(bin, args) {
  try {
    const stdout = execFileSync(bin, args, {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "inherit"],
    });
    return { stdout, failure: null };
  } catch (err) {
    if (typeof err.stdout !== "string" || (err.status === null && !err.signal)) throw err;
    return { stdout: err.stdout, failure: err.signal ?? `exit_${err.status}` };
  }
}

function runEcmar(bin, mode, extraFlags, selected) {
  const { stdout, failure } = execPerfBench(bin, [`--${mode}`, ...extraFlags]);
  const rows = parseEcmarOutput(stdout);

  // A crash (abort, segfault) loses every later row, so run each missing row alone.
  const baseFlags = extraFlags.filter((a, i) => a !== "--filter" && extraFlags[i - 1] !== "--filter");
  for (const bench of selected) {
    if (rows.has(bench.id) || failure === null) continue;
    const single = execPerfBench(bin, [`--${mode}`, ...baseFlags, "--filter", bench.id]);
    const row = parseEcmarOutput(single.stdout).get(bench.id);
    rows.set(bench.id, row ?? { error: `no output (${single.failure ?? "row missing"})` });
  }

  return rows;
}

function median(samples) {
  const sorted = [...samples].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

function percentile(sorted, p) {
  if (sorted.length === 0) return NaN;
  if (sorted.length === 1) return sorted[0];
  const idx = (sorted.length - 1) * p;
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

function medianIqr(samples) {
  if (!samples.length) return { median: NaN, iqr: NaN };
  const sorted = [...samples].sort((a, b) => a - b);
  return {
    median: median(sorted),
    iqr: percentile(sorted, 0.75) - percentile(sorted, 0.25),
  };
}

function errorText(err) {
  return err?.message ? err.message.split(/\r?\n/)[0] : String(err);
}

// An async row defines `async function run()`. Its checksum is the fulfilled value,
// and its timing covers every microtask needed to settle it.
function isAsyncSource(source) {
  return source.includes("async function run()");
}

function stripTrailingRun(source) {
  return source.replace(/\brun\(\)\s*;?\s*$/, "");
}

function runV8Fresh(source) {
  const isAsync = isAsyncSource(source);
  const script = isAsync
    ? `${stripTrailingRun(source)}\nvar __out, __err;\nrun().then(function(v) { __out = v; }, function(e) { __err = String(e); });`
    : source;
  const samples = [];
  let checksum = null;
  try {
    for (let i = 0; i < WARMUP_RUNS + MEASURED_RUNS; i++) {
      // "afterEvaluate" drains the context's own microtask queue inside runInContext.
      const context = isAsync
        ? vm.createContext({}, { microtaskMode: "afterEvaluate" })
        : vm.createContext();
      const start = performance.now();
      const completion = vm.runInContext(script, context);
      const elapsed = performance.now() - start;
      if (isAsync && context.__err !== undefined) return { error: context.__err };
      const str = String(isAsync ? context.__out : completion);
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
    return { error: errorText(err) };
  }
  return { medianMs: median(samples), checksum };
}

// Warm: the `run();` inside `new Function` is the only warmup, then MEASURED_RUNS.
// Steady: STEADY_* warmup and sample counts, the same rule every engine uses.
async function runV8Warm(source, steady) {
  const isAsync = isAsyncSource(source);
  const samples = [];
  let checksum = null;
  try {
    const body = isAsync ? stripTrailingRun(source) : source;
    const runFn = new Function(`${body}\nreturn run;`)();
    // Drain microtasks left over by earlier rows outside the timed region.
    await new Promise((resolve) => setImmediate(resolve));
    const check = (val) => {
      const str = String(val);
      if (checksum === null) {
        checksum = str;
      } else if (str !== checksum) {
        throw new Error(`checksum mismatch: ${str} !== ${checksum}`);
      }
    };
    if (steady) {
      const begin = performance.now();
      for (let i = 0; i < STEADY_WARMUP_RUNS || performance.now() - begin < STEADY_WARMUP_MS; i++) {
        check(isAsync ? await runFn() : runFn());
      }
    }
    const measured = steady ? STEADY_MEASURED_RUNS : MEASURED_RUNS;
    for (let i = 0; i < measured; i++) {
      const start = performance.now();
      const val = isAsync ? await runFn() : runFn();
      const elapsed = performance.now() - start;
      check(val);
      samples.push(elapsed);
    }
  } catch (err) {
    return { error: errorText(err) };
  }
  return { medianMs: median(samples), checksum };
}

// Shell script for a fresh measurement in Lumen or JSC.
function freshScript(source, now, log, tag) {
  const lines = [
    `var __t0 = ${now};`,
    "var __res = (function() {",
    stripTrailingRun(source),
    "return run();",
    "})();",
  ];
  const report = (value) => `${log}("${tag} " + (${now} - __t0) + " " + ${value});`;
  if (isAsyncSource(source)) {
    lines.push(
      `__res.then(function(v) { ${report("v")} }, function(e) { ${log}("${tag}_ERR " + e); });`,
    );
  } else {
    lines.push(report("__res"));
  }
  return lines.join("\n");
}

// Shell script for a warm or steady measurement in Lumen or JSC.
function warmScript(source, { now, log, tag, warmupRuns, steady, timeRun }) {
  const isAsync = isAsyncSource(source);
  const call = isAsync ? "await run()" : "run()";
  const warmup = steady
    ? [
        `var __begin = ${now};`,
        `for (var __w = 0; __w < ${STEADY_WARMUP_RUNS} || ${now} - __begin < ${STEADY_WARMUP_MS}; __w++) {`,
        `  __check(${call});`,
        "}",
      ]
    : [`for (var __w = 0; __w < ${warmupRuns}; __w++) {`, `  __check(${call});`, "}"];
  const measured = steady ? STEADY_MEASURED_RUNS : MEASURED_RUNS;
  return [
    isAsync ? stripTrailingRun(source) : source,
    "var __samples = [];",
    "var __checksum = null;",
    "function __check(v) {",
    "  var __str = String(v);",
    "  if (__checksum === null) {",
    "    __checksum = __str;",
    "  } else if (__str !== __checksum) {",
    '    throw new Error("checksum mismatch: " + __str + " !== " + __checksum);',
    "  }",
    "}",
    `(${isAsync ? "async " : ""}function() {`,
    ...warmup,
    `for (var __i = 0; __i < ${measured}; __i++) {`,
    ...timeRun(call),
    "  __check(__val);",
    "  __samples.push(__dt);",
    "}",
    "__samples.sort(function(a, b) { return a - b; });",
    `${log}("${tag} " + __samples[Math.floor(__samples.length / 2)] + " " + __checksum);`,
    isAsync ? `})().catch(function(e) { ${log}("${tag}_ERR " + e); });` : "})();",
  ].join("\n");
}

const LUMEN_NOW =
  "(typeof performance !== 'undefined' && typeof performance.now === 'function' ? performance.now() : Date.now())";

function parseShellResult(stdout, tag, engine) {
  const match = stdout.match(new RegExp(`${tag}\\s+([0-9.eE+-]+)\\s+([^\\r\\n]+)`));
  if (!match) {
    return { error: `unexpected ${engine} output: ${stdout.trim()}` };
  }
  const elapsed = Number(match[1]);
  if (!Number.isFinite(elapsed)) {
    return { error: `invalid ${engine} timing: ${match[1]}` };
  }
  return { medianMs: elapsed, checksum: match[2].trim() };
}

function runShellFresh(exec, tag, engine) {
  const samples = [];
  let checksum = null;
  try {
    for (let i = 0; i < WARMUP_RUNS + MEASURED_RUNS; i++) {
      const result = parseShellResult(exec(), tag, engine);
      if (result.error) return result;
      if (checksum === null) {
        checksum = result.checksum;
      } else if (result.checksum !== checksum) {
        return { error: `checksum mismatch: ${result.checksum} !== ${checksum}` };
      }
      if (i >= WARMUP_RUNS) {
        samples.push(result.medianMs);
      }
    }
  } catch (err) {
    return { error: errorText(err) };
  }
  return { medianMs: median(samples), checksum };
}

function execLumen(lumenBin, script) {
  return execFileSync(lumenBin, ["--tier=jit"], {
    encoding: "utf8",
    input: script,
    stdio: ["pipe", "pipe", "pipe"],
  });
}

function runLumenFresh(lumenBin, source) {
  const script = freshScript(source, LUMEN_NOW, "console.log", "LUMEN_FRESH");
  return runShellFresh(() => execLumen(lumenBin, script), "LUMEN_FRESH", "lumen");
}

function runLumenWarm(lumenBin, source, steady) {
  const script = warmScript(source, {
    now: LUMEN_NOW,
    log: "console.log",
    tag: "LUMEN_WARM",
    warmupRuns: 0,
    steady,
    // Without performance.now, repeat until the millisecond clock can resolve a run.
    timeRun: (call) => [
      "  var __dt, __val;",
      "  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {",
      "    var __t0 = performance.now();",
      `    __val = ${call};`,
      "    __dt = performance.now() - __t0;",
      "  } else {",
      "    var __t0 = Date.now();",
      "    var __reps = 0;",
      "    do {",
      `      __val = ${call};`,
      "      __reps++;",
      "      __dt = Date.now() - __t0;",
      "    } while (__dt < 20 && __reps < 200);",
      "    __dt = __dt / __reps;",
      "  }",
    ],
  });
  try {
    return parseShellResult(execLumen(lumenBin, script), "LUMEN_WARM", "lumen");
  } catch (err) {
    return { error: errorText(err) };
  }
}

const JSC_NOW =
  "(typeof performance !== 'undefined' ? performance.now() : (typeof preciseTime === 'function' ? preciseTime() * 1000 : Date.now()))";
const JSC_LOG =
  "function __jscLog(s) { if (typeof console !== 'undefined') console.log(s); else print(s); }";

function execJsc(jscBin, script) {
  return execFileSync(jscBin, ["-e", script], {
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
  });
}

function jscEngineName(jscBin) {
  return path.basename(jscBin) === "bun" ? "bun" : "jsc";
}

function runJscFresh(jscBin, source) {
  const script = `${JSC_LOG}\n${freshScript(source, JSC_NOW, "__jscLog", "JSC_FRESH")}`;
  return runShellFresh(() => execJsc(jscBin, script), "JSC_FRESH", jscEngineName(jscBin));
}

function runJscWarm(jscBin, source, steady) {
  const script = `${JSC_LOG}\n${warmScript(source, {
    now: JSC_NOW,
    log: "__jscLog",
    tag: "JSC_WARM",
    warmupRuns: WARMUP_RUNS,
    steady,
    timeRun: (call) => [
      `  var __t0 = ${JSC_NOW};`,
      `  var __val = ${call};`,
      `  var __dt = ${JSC_NOW} - __t0;`,
    ],
  })}`;
  try {
    return parseShellResult(execJsc(jscBin, script), "JSC_WARM", jscEngineName(jscBin));
  } catch (err) {
    return { error: errorText(err) };
  }
}

const ENGINE_LABELS = { ecmar: "ecmar", lumen: "Lumen", jsc: "JSC", v8: "V8" };
const ENGINE_SHORT = { lumen: "Lu", jsc: "JSC", v8: "V8" };
const MODES = ["fresh", "warm"];

// Rows B01-B37 form the historical set; later rows are reported separately too.
const LAST_BASE_ID = 37;
const ROW_GROUPS = [
  { label: "B01-B37", has: (id) => Number(id.slice(1)) <= LAST_BASE_ID },
  { label: "new B38+", has: (id) => Number(id.slice(1)) > LAST_BASE_ID },
  { label: "all", has: () => true },
];

function fmtMs(v) {
  return Number.isFinite(v) ? `${v.toFixed(3).padStart(9)}ms` : "        ERR";
}

function fmtRatioPlain(num, den) {
  if (!Number.isFinite(num) || !Number.isFinite(den) || den <= 0) {
    return "n/a";
  }
  return `${(num / den).toFixed(2)}x`;
}

function geomean(ratios) {
  const usable = ratios.filter((r) => Number.isFinite(r) && r > 0);
  if (!usable.length) return NaN;
  return Math.exp(usable.reduce((s, r) => s + Math.log(r), 0) / usable.length);
}

// Lists why a row cannot be counted: any engine error, or any checksum disagreement.
function rowErrors(engines, cells) {
  const errors = [];
  for (const eng of engines) {
    for (const mode of MODES) {
      const cell = cells[eng][mode];
      if (!cell || cell.error) {
        errors.push(`${eng}_${mode}: ${cell?.error ?? "missing"}`);
      }
    }
  }
  const reference = cells.v8.fresh?.checksum;
  const differs = engines.some((eng) =>
    MODES.some((mode) => {
      const cell = cells[eng][mode];
      return cell && !cell.error && reference !== undefined && cell.checksum !== reference;
    }),
  );
  if (differs) {
    const all = engines.flatMap((eng) =>
      MODES.map((mode) => `${eng}_${mode}=${cells[eng][mode]?.checksum ?? "?"}`),
    );
    errors.push(`CHECKSUM MISMATCH ${all.join(" ")}`);
  }
  return errors;
}

// Prints the table, the three totals and the geometric means.
// Each row is { bench, ms: { engine: { fresh, warm } }, checksum, errors }.
function report(engines, rows, warmLabel) {
  const others = engines.filter((e) => e !== "ecmar");
  const header = [`ID  | ${"Name".padEnd(23)}`];
  for (const mode of MODES) {
    const suffix = mode === "fresh" ? "Fr" : warmLabel;
    for (const eng of engines) header.push(`${ENGINE_LABELS[eng]} ${suffix}`.padStart(11));
    for (const eng of others) header.push(`ec/${ENGINE_SHORT[eng]}`.padStart(8));
  }
  header.push("Checksum");
  const headerLine = header.join(" | ");
  const rule = headerLine.replace(/[^|]/g, "-").replace(/\|/g, "+");
  console.log(headerLine);
  console.log(rule);

  const ratioCells = (ms, mode) =>
    others.map((eng) => fmtRatioPlain(ms.ecmar[mode], ms[eng][mode]).padStart(8));
  const tableLine = (label, ms, tail) => {
    const cells = [label];
    for (const mode of MODES) {
      for (const eng of engines) cells.push(fmtMs(ms[eng][mode]));
      cells.push(...ratioCells(ms, mode));
    }
    cells.push(tail);
    return cells.join(" | ");
  };

  for (const row of rows) {
    const label = `${row.bench.id} | ${row.bench.name.padEnd(23)}`;
    if (row.errors.length) {
      console.log(`${label} | ERROR (excluded from all sums): ${row.errors.join("; ")}`);
      continue;
    }
    console.log(tableLine(label, row.ms, row.checksum));
  }
  console.log(rule);

  const groups = ROW_GROUPS.map((group) => {
    const members = rows.filter((row) => group.has(row.bench.id));
    const ok = members.filter((row) => !row.errors.length);
    const sum = {};
    for (const eng of engines) {
      sum[eng] = {};
      for (const mode of MODES) sum[eng][mode] = ok.reduce((s, row) => s + row.ms[eng][mode], 0);
    }
    return { ...group, members, ok, sum };
  }).filter((group) => group.members.length);

  for (const group of groups) {
    if (!group.ok.length) continue;
    const label = `SUM | ${group.label.padEnd(23)}`;
    console.log(tableLine(label, group.sum, `${group.ok.length}/${group.members.length} rows`));
  }
  for (const group of groups) {
    const parts = others
      .filter((eng) => eng !== "lumen")
      .map((eng) => {
        const [fresh, warm] = MODES.map((mode) =>
          geomean(group.ok.map((row) => row.ms.ecmar[mode] / row.ms[eng][mode])),
        );
        return `ecmar/${ENGINE_LABELS[eng]} fresh=${fmtRatioPlain(fresh, 1)} ${warmLabel === "St" ? "steady" : "warm"}=${fmtRatioPlain(warm, 1)}`;
      });
    console.log(`GEOMEAN ${group.label}: ${parts.join(", ")}`);
  }

  const failed = rows.filter((row) => row.errors.length).map((row) => row.bench.id);
  if (failed.length) {
    console.log(
      `ERRORS: ${failed.join(", ")} excluded from the SUM and GEOMEAN of every engine; sums are not comparable with a run without errors.`,
    );
  }
  return { failed, groups };
}

async function measureShared(engine, source, { lumenBin, jscBin, steady }) {
  if (engine === "lumen") {
    return { fresh: runLumenFresh(lumenBin, source), warm: runLumenWarm(lumenBin, source, steady) };
  }
  if (engine === "jsc") {
    return { fresh: runJscFresh(jscBin, source), warm: runJscWarm(jscBin, source, steady) };
  }
  return { fresh: runV8Fresh(source), warm: await runV8Warm(source, steady) };
}

async function main() {
  const options = parseArgs(process.argv.slice(2));
  const { bin, extraFlags, filter, lumenBin, jscBin, interleaved, rounds, outPath, noSave, steady } =
    options;
  const selected = filter
    ? BENCHMARKS.filter((b) => b.id.includes(filter) || b.name.includes(filter))
    : BENCHMARKS;

  if (!selected.length) throw new Error("no shared benchmarks matched --filter");
  const warmMode = steady
    ? `steady (warmup >=${STEADY_WARMUP_RUNS} runs and >=${STEADY_WARMUP_MS}ms, median of ${STEADY_MEASURED_RUNS})`
    : "warm";
  const headerLine = `Node ${process.version}, V8 ${process.versions.v8}, ${process.platform}/${process.arch}, warm mode: ${warmMode}`;
  console.error(headerLine);
  setupResultCapture({ outPath, noSave, headerLine });

  const engines = ["ecmar"];
  if (lumenBin) engines.push("lumen");
  if (jscBin) engines.push("jsc");
  engines.push("v8");

  // results[round].get(id)[engine] = { fresh, warm }
  const results = [];
  for (let r = 0; r < rounds; r++) {
    const offset = interleaved ? r % engines.length : 0;
    const order = [...engines.slice(offset), ...engines.slice(0, offset)];
    if (interleaved) console.error(`Round ${r + 1}/${rounds}: order=${order.join(" -> ")}`);
    const round = new Map(selected.map((bench) => [bench.id, {}]));
    for (const eng of order) {
      if (eng === "ecmar") {
        const fresh = runEcmar(bin, "fresh", extraFlags, selected);
        const warm = runEcmar(bin, steady ? "steady" : "warm", extraFlags, selected);
        for (const bench of selected) {
          round.get(bench.id).ecmar = { fresh: fresh.get(bench.id), warm: warm.get(bench.id) };
        }
      } else {
        for (const bench of selected) {
          round.get(bench.id)[eng] = await measureShared(eng, bench.source, options);
        }
      }
    }
    results.push(round);
  }

  const rows = selected.map((bench) => {
    const errors = [];
    const checksums = new Set();
    for (let r = 0; r < rounds; r++) {
      const cells = results[r].get(bench.id);
      for (const error of rowErrors(engines, cells)) {
        errors.push(rounds > 1 ? `[round ${r + 1}] ${error}` : error);
      }
      checksums.add(cells.v8.fresh?.checksum);
    }
    if (checksums.size > 1) errors.push("checksum differs between rounds");
    const ms = {};
    for (const eng of engines) {
      ms[eng] = {};
      for (const mode of MODES) {
        ms[eng][mode] = errors.length
          ? NaN
          : median(results.map((round) => round.get(bench.id)[eng][mode].medianMs));
      }
    }
    return { bench, ms, errors, checksum: [...checksums][0] };
  });

  const { failed, groups } = report(engines, rows, steady ? "St" : "Wm");

  if (interleaved) {
    for (const group of groups) {
      if (!group.ok.length) continue;
      const totals = {};
      for (const eng of engines) {
        totals[eng] = {};
        for (const mode of MODES) {
          totals[eng][mode] = medianIqr(
            results.map((round) =>
              group.ok.reduce((s, row) => s + round.get(row.bench.id)[eng][mode].medianMs, 0),
            ),
          );
        }
      }
      const [fresh, warm] = MODES.map((mode) =>
        engines
          .map((e) => `${ENGINE_LABELS[e]}=${totals[e][mode].median.toFixed(3)}±${totals[e][mode].iqr.toFixed(3)}ms`)
          .join(", "),
      );
      const ratios = engines
        .filter((e) => e !== "ecmar")
        .map((e) => `ecmar/${ENGINE_LABELS[e]}=${MODES.map((mode) => fmtRatioPlain(totals.ecmar[mode].median, totals[e][mode].median)).join("/")}`)
        .join(", ");
      console.log(
        `INTERLEAVED (${rounds} rounds) ${group.label} | Fresh: ${fresh} | ${steady ? "Steady" : "Warm"}: ${warm} | Ratios: ${ratios}`,
      );
    }
  }

  if (failed.length) {
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
