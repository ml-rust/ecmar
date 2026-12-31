function sw(o, f) { var r = ''; switch (f) { case 0: for (var k in o) r += o[k]; break; case 1: for (var q in o) r += k + o[q]; break; } return r; }
var t = 0; for (var i = 0; i < 300000; i++) t += sw({ a: 1, b: 2 }, i & 1).length; console.log(t);
