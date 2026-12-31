for (var j = 0; j < 6; j++) {
  var f = new Function('o', 'f', 'var r="",k="";switch(f){case 0:for(var k in o)r+=o[k]+' + j + ';break;case 1:for(var q in o)r+=k+o[q];break}return r');
  var t = 0;
  for (var i = 0; i < 200000; i++) t += f({ a: 1, b: 2 }, i & 1).length;
  console.log(j, t);
}
