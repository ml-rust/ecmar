var a=1;
function ra(){return a}
function wa(x){a=x}
for(var i=0;i<6000;i++){wa(i);ra()}
var bad=0,first=-1;
for(var k=0;k<3000;k++){globalThis["g_"+k]=k;wa(k+0.5);if(ra()!==k+0.5||globalThis.a!==k+0.5){bad++;if(first<0)first=k}}
console.log("bad",bad,"first",first,"ra",ra(),"globalThis.a",globalThis.a);