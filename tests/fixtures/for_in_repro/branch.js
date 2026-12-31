function branch(o, f) {
  var r = 0;
  if (f) { for (var k in o) r += o[k]; } else { for (var q in o) r -= o[q]; }
  for (var z in o) r += o[z];
  return r;
}
var t = 0;
for (var i = 0; i < 300000; i++) t += branch({ a: 1, b: 2 }, i & 1);
console.log(t);
