function v1(o){var r='';for(var k in o)r+=o[k];delete o.b;o.c=7;for(var q in o){if(q==='c'){delete o.c;o.b=9}r+='|'+o[q]}return r}
function v2(o,n){var r='';for(var j=0;j<n;j++){for(var k in o){if(j==1&&k==='c'){delete o.c;o.b=9}r+=o[k]+','}if(j==0){delete o.b;o.c=7}}return r}
function mk(x){var o={};o.a=1;if(x){o.b=2}else{o.c=7}return o}
function v3(o,p){var r='';for(var k in o){r+=o[k]}for(var q in o){if(q==='c'){delete o.c;o.b=9}r+=o[q]+','}return r}
function v4(o){var r='';for(var k in o)r+=o[k];o.c=3;o.d=4;for(var q in o){if(q==='c'){delete o.d;delete o.c}r+=o[q]+','}return r}
function v5(o){var r='';o.c=3;for(var k in o)r+=o[k];delete o.c;o.d=5;for(var q in o){if(q==='d'){delete o.d;o.c=8}r+=o[q]+','}return r}
var S={};for(var t=0;t<600;t++){S['1 '+v1({a:1,b:2})]=1;S['1m '+v1(mk(1))]=1;S['2 '+v2({a:1,b:2},2)]=1;S['2m '+v2(mk(1),2)]=1;S['3 '+v3(mk(t&1))]=1;S['4 '+v4(mk(1))]=1;S['5 '+v5(mk(1))]=1}
console.log(Object.keys(S).join('\n'))
