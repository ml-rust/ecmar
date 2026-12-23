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

  return { bin, extraFlags, filter, lumenBin, jscBin, interleaved, rounds, outPath, noSave };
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

function runV8Fresh(source) {
  const samples = [];
  let checksum = null;
  for (let i = 0; i < WARMUP_RUNS + MEASURED_RUNS; i++) {
    const context = vm.createContext();
    const start = performance.now();
    const val = vm.runInContext(source, context);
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

const LUMEN_NOW =
  "(typeof performance !== 'undefined' && typeof performance.now === 'function' ? performance.now() : Date.now())";

function runLumenFresh(lumenBin, source) {
  const body = stripTrailingRun(source);
  const wrappedSource = [
    `var __t0 = ${LUMEN_NOW};`,
    "var __res = (function() {",
    body,
    "return run();",
    "})();",
    `var __dt = ${LUMEN_NOW} - __t0;`,
    'console.log("LUMEN_FRESH " + __dt + " " + __res);',
  ].join("\n");

  const samples = [];
  let checksum = null;

  try {
    for (let i = 0; i < WARMUP_RUNS + MEASURED_RUNS; i++) {
      const stdout = execFileSync(lumenBin, ["--tier=jit"], {
        encoding: "utf8",
        input: wrappedSource,
        stdio: ["pipe", "pipe", "pipe"],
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
    "var __hasPerf = (typeof performance !== 'undefined' && typeof performance.now === 'function');",
    "var __samples = [];",
    "var __checksum = null;",
    `for (var __i = 0; __i < ${MEASURED_RUNS}; __i++) {`,
    "  var __dt, __val;",
    "  if (__hasPerf) {",
    "    var __t0 = performance.now();",
    "    __val = run();",
    "    __dt = performance.now() - __t0;",
    "  } else {",
    "    var __t0 = Date.now();",
    "    var __reps = 0;",
    "    do {",
    "      __val = run();",
    "      __reps++;",
    "      __dt = Date.now() - __t0;",
    "    } while (__dt < 20 && __reps < 200);",
    "    __dt = __dt / __reps;",
    "  }",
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
    const stdout = execFileSync(lumenBin, ["--tier=jit"], {
      encoding: "utf8",
      input: warmScript,
      stdio: ["pipe", "pipe", "pipe"],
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

function fmtRatioPlain(num, den) {
  if (!Number.isFinite(num) || !Number.isFinite(den) || den <= 0) {
    return "n/a";
  }
  return `${(num / den).toFixed(1)}x`;
}

function runInterleaved({ bin, extraFlags, selected, lumenBin, jscBin, rounds }) {
  const engines = ["ecmar"];
  if (lumenBin) engines.push("lumen");
  if (jscBin) engines.push("jsc");
  engines.push("v8");

  const states = new Map();
  for (const bench of selected) {
    states.set(bench.id, {
      samples: {
        ecmar: { fresh: [], warm: [] },
        lumen: { fresh: [], warm: [] },
        jsc: { fresh: [], warm: [] },
        v8: { fresh: [], warm: [] },
      },
      errored: false,
      ecmarErrored: false,
      lumenErrored: false,
      jscErrored: false,
      mismatched: false,
      checksum: null,
    });
  }

  for (let r = 0; r < rounds; r++) {
    const offset = r % engines.length;
    const order = [...engines.slice(offset), ...engines.slice(0, offset)];
    console.error(`Round ${r + 1}/${rounds}: order=${order.join(" -> ")}`);

    const roundResults = new Map();
    for (const bench of selected) {
      roundResults.set(bench.id, {});
    }

    for (const eng of order) {
      if (eng === "ecmar") {
        const ecmarFresh = runEcmar(bin, "fresh", extraFlags);
        const ecmarWarm = runEcmar(bin, "warm", extraFlags);
        for (const bench of selected) {
          const rec = roundResults.get(bench.id);
          rec.ef = ecmarFresh.get(bench.id);
          rec.ew = ecmarWarm.get(bench.id);
        }
      } else if (eng === "lumen") {
        for (const bench of selected) {
          const rec = roundResults.get(bench.id);
          rec.lf = runLumenFresh(lumenBin, bench.source);
          rec.lw = runLumenWarm(lumenBin, bench.source);
        }
      } else if (eng === "jsc") {
        for (const bench of selected) {
          const rec = roundResults.get(bench.id);
          rec.jf = runJscFresh(jscBin, bench.source);
          rec.jw = runJscWarm(jscBin, bench.source);
        }
      } else if (eng === "v8") {
        for (const bench of selected) {
          const rec = roundResults.get(bench.id);
          rec.vf = runV8Fresh(bench.source);
          rec.vw = runV8Warm(bench.source);
        }
      }
    }

    for (const bench of selected) {
      const state = states.get(bench.id);
      const { ef, ew, lf, lw, jf, jw, vf, vw } = roundResults.get(bench.id);

      if (vf && !vf.error) {
        state.samples.v8.fresh.push(vf.medianMs);
        state.checksum = vf.checksum;
      }
      if (vw && !vw.error) {
        state.samples.v8.warm.push(vw.medianMs);
      }

      if (!ef || ef.error || !ew || ew.error) {
        console.error(
          `ERROR ${bench.id} (${bench.name}) [round ${r + 1}]: fresh=${ef?.error ?? "missing"} warm=${ew?.error ?? "missing"}`,
        );
        state.errored = true;
        state.ecmarErrored = true;
      } else {
        state.samples.ecmar.fresh.push(ef.medianMs);
        state.samples.ecmar.warm.push(ew.medianMs);
      }

      const lumenErr = lumenBin && (!lf || lf.error || !lw || lw.error);
      if (lumenErr) {
        console.error(
          `LUMEN ERROR ${bench.id} (${bench.name}) [round ${r + 1}]: fresh=${lf?.error ?? "ok"} warm=${lw?.error ?? "ok"}`,
        );
        state.errored = true;
        state.lumenErrored = true;
      } else if (lumenBin) {
        state.samples.lumen.fresh.push(lf.medianMs);
        state.samples.lumen.warm.push(lw.medianMs);
      }

      const jscErr = jscBin && (!jf || jf.error || !jw || jw.error);
      if (jscErr) {
        console.error(
          `JSC ERROR ${bench.id} (${bench.name}) [round ${r + 1}]: fresh=${jf?.error ?? "ok"} warm=${jw?.error ?? "ok"}`,
        );
        state.errored = true;
        state.jscErrored = true;
      } else if (jscBin) {
        state.samples.jsc.fresh.push(jf.medianMs);
        state.samples.jsc.warm.push(jw.medianMs);
      }

      if (!state.ecmarErrored && !lumenErr && !jscErr && ef && ew && vf && vw) {
        const mismatch =
          ef.checksum !== vf.checksum ||
          ew.checksum !== vw.checksum ||
          vf.checksum !== vw.checksum ||
          (jscBin && (jf.checksum !== vf.checksum || jw.checksum !== vw.checksum)) ||
          (lumenBin && (lf.checksum !== vf.checksum || lw.checksum !== vw.checksum));
        if (mismatch) {
          const lumenPart = lumenBin
            ? ` lumen_fresh=${lf.checksum} lumen_warm=${lw.checksum}`
            : "";
          const jscPart = jscBin
            ? ` jsc_fresh=${jf.checksum} jsc_warm=${jw.checksum}`
            : "";
          console.error(
            `CHECKSUM MISMATCH ${bench.id} (${bench.name}) [round ${r + 1}]: ecmar_fresh=${ef.checksum}${lumenPart}${jscPart} v8_fresh=${vf.checksum} ecmar_warm=${ew.checksum} v8_warm=${vw.checksum}`,
          );
          state.mismatched = true;
        }
      }
    }
  }

  if (jscBin && lumenBin) {
    console.log(
      "ID  | Name               |   ecmar Fr |   Lumen Fr |     JSC Fr |      V8 Fr |     ec/Lu |    ec/JSC |   ecmar Wm |   Lumen Wm |     JSC Wm |      V8 Wm |     ec/Lu |    ec/JSC |     ec/V8 | Checksum",
    );
    console.log(
      "----+--------------------+------------+------------+------------+------------+-----------+-----------+------------+------------+------------+------------+-----------+-----------+-----------+------------",
    );
  } else if (jscBin) {
    console.log(
      "ID  | Name               |   ecmar Fr |     JSC Fr |      V8 Fr |    ec/JSC |   ecmar Wm |     JSC Wm |      V8 Wm |    ec/JSC |     ec/V8 | Checksum",
    );
    console.log(
      "----+--------------------+------------+------------+------------+-----------+------------+------------+------------+-----------+-----------+------------",
    );
  } else if (lumenBin) {
    console.log(
      "ID  | Name               |   ecmar Fr |   Lumen Fr |      V8 Fr |     ec/Lu |   ecmar Wm |   Lumen Wm |      V8 Wm |     ec/Lu |     ec/V8 | Checksum",
    );
    console.log(
      "----+--------------------+------------+------------+------------+-----------+------------+------------+------------+-----------+-----------+------------",
    );
  } else {
    console.log(
      "ID  | Name               | ecmar Fresh |  V8 Fresh | Fresh Rat |  ecmar Warm |   V8 Warm |  Warm Rat | Checksum",
    );
    console.log(
      "----+--------------------+-------------+-----------+-----------+-------------+-----------+-----------+------------",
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
  const roundSums = {};
  for (const eng of engines) {
    roundSums[eng] = {
      fresh: new Array(rounds).fill(0),
      warm: new Array(rounds).fill(0),
    };
  }

  for (const bench of selected) {
    const state = states.get(bench.id);
    if (state.ecmarErrored) {
      mismatches++;
      continue;
    }

    const efMed = medianIqr(state.samples.ecmar.fresh).median;
    const ewMed = medianIqr(state.samples.ecmar.warm).median;
    const vfMed = medianIqr(state.samples.v8.fresh).median;
    const vwMed = medianIqr(state.samples.v8.warm).median;
    const lfMed = lumenBin && !state.lumenErrored ? medianIqr(state.samples.lumen.fresh).median : NaN;
    const lwMed = lumenBin && !state.lumenErrored ? medianIqr(state.samples.lumen.warm).median : NaN;
    const jfMed = jscBin && !state.jscErrored ? medianIqr(state.samples.jsc.fresh).median : NaN;
    const jwMed = jscBin && !state.jscErrored ? medianIqr(state.samples.jsc.warm).median : NaN;

    if (state.errored || state.mismatched) {
      mismatches++;
    } else {
      sumEcmarFresh += efMed;
      sumV8Fresh += vfMed;
      sumEcmarWarm += ewMed;
      sumV8Warm += vwMed;
      if (lumenBin) {
        sumLumenFresh += lfMed;
        sumLumenWarm += lwMed;
      }
      if (jscBin) {
        sumJscFresh += jfMed;
        sumJscWarm += jwMed;
      }
      for (const eng of engines) {
        for (let r = 0; r < rounds; r++) {
          roundSums[eng].fresh[r] += state.samples[eng].fresh[r];
          roundSums[eng].warm[r] += state.samples[eng].warm[r];
        }
      }
    }

    const checksumLabel = state.mismatched ? `${state.checksum} (!)` : state.checksum;
    if (jscBin && lumenBin) {
      const lfCell = state.lumenErrored ? "       ERR" : `${fmtMs(lfMed)}ms`;
      const lwCell = state.lumenErrored ? "       ERR" : `${fmtMs(lwMed)}ms`;
      const jfCell = state.jscErrored ? "       ERR" : `${fmtMs(jfMed)}ms`;
      const jwCell = state.jscErrored ? "       ERR" : `${fmtMs(jwMed)}ms`;
      const lfRat = state.lumenErrored ? "      n/a" : fmtRatio(efMed, lfMed);
      const lwRat = state.lumenErrored ? "      n/a" : fmtRatio(ewMed, lwMed);
      const jfRat = state.jscErrored ? "      n/a" : fmtRatio(efMed, jfMed);
      const jwRat = state.jscErrored ? "      n/a" : fmtRatio(ewMed, jwMed);
      console.log(
        `${bench.id} | ${bench.name.padEnd(18)} | ${fmtMs(efMed)}ms | ${lfCell} | ${jfCell} | ${fmtMs(vfMed)}ms | ${lfRat} | ${jfRat} | ${fmtMs(ewMed)}ms | ${lwCell} | ${jwCell} | ${fmtMs(vwMed)}ms | ${lwRat} | ${jwRat} | ${fmtRatio(ewMed, vwMed)} | ${checksumLabel}`,
      );
    } else if (jscBin) {
      const jfCell = state.jscErrored ? "       ERR" : `${fmtMs(jfMed)}ms`;
      const jwCell = state.jscErrored ? "       ERR" : `${fmtMs(jwMed)}ms`;
      const jfRat = state.jscErrored ? "      n/a" : fmtRatio(efMed, jfMed);
      const jwRat = state.jscErrored ? "      n/a" : fmtRatio(ewMed, jwMed);
      console.log(
        `${bench.id} | ${bench.name.padEnd(18)} | ${fmtMs(efMed)}ms | ${jfCell} | ${fmtMs(vfMed)}ms | ${jfRat} | ${fmtMs(ewMed)}ms | ${jwCell} | ${fmtMs(vwMed)}ms | ${jwRat} | ${fmtRatio(ewMed, vwMed)} | ${checksumLabel}`,
      );
    } else if (lumenBin) {
      const lfCell = state.lumenErrored ? "       ERR" : `${fmtMs(lfMed)}ms`;
      const lwCell = state.lumenErrored ? "       ERR" : `${fmtMs(lwMed)}ms`;
      const lfRat = state.lumenErrored ? "      n/a" : fmtRatio(efMed, lfMed);
      const lwRat = state.lumenErrored ? "      n/a" : fmtRatio(ewMed, lwMed);
      console.log(
        `${bench.id} | ${bench.name.padEnd(18)} | ${fmtMs(efMed)}ms | ${lfCell} | ${fmtMs(vfMed)}ms | ${lfRat} | ${fmtMs(ewMed)}ms | ${lwCell} | ${fmtMs(vwMed)}ms | ${lwRat} | ${fmtRatio(ewMed, vwMed)} | ${checksumLabel}`,
      );
    } else {
      console.log(
        `${bench.id} | ${bench.name.padEnd(18)} | ${fmtMs(efMed)}ms | ${fmtMs(vfMed)}ms | ${fmtRatio(efMed, vfMed)} | ${fmtMs(ewMed)}ms | ${fmtMs(vwMed)}ms | ${fmtRatio(ewMed, vwMed)} | ${checksumLabel}`,
      );
    }
  }

  if (jscBin && lumenBin) {
    console.log(
      "----+--------------------+------------+------------+------------+------------+-----------+-----------+------------+------------+------------+------------+-----------+-----------+-----------+------------",
    );
    console.log(
      `SUM | ${(mismatches ? "INVALID" : "total").padEnd(18)} | ${fmtMs(sumEcmarFresh)}ms | ${fmtMs(sumLumenFresh)}ms | ${fmtMs(sumJscFresh)}ms | ${fmtMs(sumV8Fresh)}ms | ${fmtRatio(sumEcmarFresh, sumLumenFresh)} | ${fmtRatio(sumEcmarFresh, sumJscFresh)} | ${fmtMs(sumEcmarWarm)}ms | ${fmtMs(sumLumenWarm)}ms | ${fmtMs(sumJscWarm)}ms | ${fmtMs(sumV8Warm)}ms | ${fmtRatio(sumEcmarWarm, sumLumenWarm)} | ${fmtRatio(sumEcmarWarm, sumJscWarm)} | ${fmtRatio(sumEcmarWarm, sumV8Warm)} |`,
    );
  } else if (jscBin) {
    console.log(
      "----+--------------------+------------+------------+------------+-----------+------------+------------+------------+-----------+-----------+------------",
    );
    console.log(
      `SUM | ${(mismatches ? "INVALID" : "total").padEnd(18)} | ${fmtMs(sumEcmarFresh)}ms | ${fmtMs(sumJscFresh)}ms | ${fmtMs(sumV8Fresh)}ms | ${fmtRatio(sumEcmarFresh, sumJscFresh)} | ${fmtMs(sumEcmarWarm)}ms | ${fmtMs(sumJscWarm)}ms | ${fmtMs(sumV8Warm)}ms | ${fmtRatio(sumEcmarWarm, sumJscWarm)} | ${fmtRatio(sumEcmarWarm, sumV8Warm)} |`,
    );
  } else if (lumenBin) {
    console.log(
      "----+--------------------+------------+------------+------------+-----------+------------+------------+------------+-----------+-----------+------------",
    );
    console.log(
      `SUM | ${(mismatches ? "INVALID" : "total").padEnd(18)} | ${fmtMs(sumEcmarFresh)}ms | ${fmtMs(sumLumenFresh)}ms | ${fmtMs(sumV8Fresh)}ms | ${fmtRatio(sumEcmarFresh, sumLumenFresh)} | ${fmtMs(sumEcmarWarm)}ms | ${fmtMs(sumLumenWarm)}ms | ${fmtMs(sumV8Warm)}ms | ${fmtRatio(sumEcmarWarm, sumLumenWarm)} | ${fmtRatio(sumEcmarWarm, sumV8Warm)} |`,
    );
  } else {
    console.log(
      "----+--------------------+-------------+-----------+-----------+-------------+-----------+-----------+------------",
    );
    console.log(
      `SUM | ${(mismatches ? "INVALID" : "total").padEnd(18)} | ${fmtMs(sumEcmarFresh)}ms | ${fmtMs(sumV8Fresh)}ms | ${fmtRatio(sumEcmarFresh, sumV8Fresh)} | ${fmtMs(sumEcmarWarm)}ms | ${fmtMs(sumV8Warm)}ms | ${fmtRatio(sumEcmarWarm, sumV8Warm)} |`,
    );
  }

  const totalStats = {};
  for (const eng of engines) {
    totalStats[eng] = {
      fresh: medianIqr(roundSums[eng].fresh),
      warm: medianIqr(roundSums[eng].warm),
    };
  }
  const labels = { ecmar: "ecmar", lumen: "Lumen", jsc: "JSC", v8: "V8" };
  const freshSummary = engines
    .map((e) => `${labels[e]}=${totalStats[e].fresh.median.toFixed(3)}±${totalStats[e].fresh.iqr.toFixed(3)}ms`)
    .join(", ");
  const warmSummary = engines
    .map((e) => `${labels[e]}=${totalStats[e].warm.median.toFixed(3)}±${totalStats[e].warm.iqr.toFixed(3)}ms`)
    .join(", ");
  const ratioSummary = [
    `ecmar/V8=${fmtRatioPlain(totalStats.ecmar.fresh.median, totalStats.v8.fresh.median)}/${fmtRatioPlain(totalStats.ecmar.warm.median, totalStats.v8.warm.median)}`,
  ];
  if (jscBin) {
    ratioSummary.push(
      `ecmar/JSC=${fmtRatioPlain(totalStats.ecmar.fresh.median, totalStats.jsc.fresh.median)}/${fmtRatioPlain(totalStats.ecmar.warm.median, totalStats.jsc.warm.median)}`,
    );
  }
  if (lumenBin) {
    ratioSummary.push(
      `ecmar/Lumen=${fmtRatioPlain(totalStats.ecmar.fresh.median, totalStats.lumen.fresh.median)}/${fmtRatioPlain(totalStats.ecmar.warm.median, totalStats.lumen.warm.median)}`,
    );
  }
  console.log(
    `INTERLEAVED (${rounds} rounds) | Fresh: ${freshSummary} | Warm: ${warmSummary} | Ratios (Fr/Wm): ${ratioSummary.join(", ")}`,
  );

  if (mismatches > 0) {
    process.exit(1);
  }
}

function main() {
  const { bin, extraFlags, filter, lumenBin, jscBin, interleaved, rounds, outPath, noSave } =
    parseArgs(process.argv.slice(2));
  const selected = filter
    ? BENCHMARKS.filter((b) => b.id.includes(filter) || b.name.includes(filter))
    : BENCHMARKS;

  if (!selected.length) throw new Error("no shared benchmarks matched --filter");
  const headerLine = `Node ${process.version}, V8 ${process.versions.v8}, ${process.platform}/${process.arch}`;
  console.error(headerLine);
  setupResultCapture({ outPath, noSave, headerLine });
  if (interleaved) {
    runInterleaved({ bin, extraFlags, selected, lumenBin, jscBin, rounds });
    return;
  }
  const ecmarFresh = runEcmar(bin, "fresh", extraFlags);
  const ecmarWarm = runEcmar(bin, "warm", extraFlags);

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
        `SUM | ${(mismatches ? "INVALID" : "total").padEnd(18)} | ${fmtMs(sumEcmarFresh)}ms | ${fmtMs(sumLumenFresh)}ms | ${fmtMs(sumJscFresh)}ms | ${fmtMs(sumV8Fresh)}ms | ${fmtRatio(sumEcmarFresh, sumLumenFresh)} | ${fmtRatio(sumEcmarFresh, sumJscFresh)} | ${fmtMs(sumEcmarWarm)}ms | ${fmtMs(sumLumenWarm)}ms | ${fmtMs(sumJscWarm)}ms | ${fmtMs(sumV8Warm)}ms | ${fmtRatio(sumEcmarWarm, sumLumenWarm)} | ${fmtRatio(sumEcmarWarm, sumJscWarm)} | ${fmtRatio(sumEcmarWarm, sumV8Warm)} |`,
      );
    } else {
      console.log(
        "----+--------------------+------------+------------+------------+-----------+------------+------------+------------+-----------+-----------+------------",
      );
      console.log(
        `SUM | ${(mismatches ? "INVALID" : "total").padEnd(18)} | ${fmtMs(sumEcmarFresh)}ms | ${fmtMs(sumJscFresh)}ms | ${fmtMs(sumV8Fresh)}ms | ${fmtRatio(sumEcmarFresh, sumJscFresh)} | ${fmtMs(sumEcmarWarm)}ms | ${fmtMs(sumJscWarm)}ms | ${fmtMs(sumV8Warm)}ms | ${fmtRatio(sumEcmarWarm, sumJscWarm)} | ${fmtRatio(sumEcmarWarm, sumV8Warm)} |`,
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
        continue;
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
      `SUM | ${(mismatches ? "INVALID" : "total").padEnd(18)} | ${fmtMs(sumEcmarFresh)}ms | ${fmtMs(sumV8Fresh)}ms | ${fmtRatio(sumEcmarFresh, sumV8Fresh)} | ${fmtMs(sumEcmarWarm)}ms | ${fmtMs(sumV8Warm)}ms | ${fmtRatio(sumEcmarWarm, sumV8Warm)} |`,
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
    `SUM | ${(mismatches ? "INVALID" : "total").padEnd(18)} | ${fmtMs(sumEcmarFresh)}ms | ${fmtMs(sumLumenFresh)}ms | ${fmtMs(sumV8Fresh)}ms | ${fmtRatio(sumEcmarFresh, sumLumenFresh)} | ${fmtMs(sumEcmarWarm)}ms | ${fmtMs(sumLumenWarm)}ms | ${fmtMs(sumV8Warm)}ms | ${fmtRatio(sumEcmarWarm, sumLumenWarm)} | ${fmtRatio(sumEcmarWarm, sumV8Warm)} |`,
  );

  if (mismatches > 0) {
    process.exit(1);
  }
}

main();
