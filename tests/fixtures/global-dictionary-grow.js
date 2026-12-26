// dictionary-mode global object: pointer into a Vec that is reallocated
var a=1;function ra(){return a}function wa(x){a=x}
for(var k=0;k<1500;k++)globalThis["d_"+k]=k;
for(var k=0;k<1500;k+=2)delete globalThis["d_"+k];
for(var i=0;i<6000;i++){wa(i);ra()}
var bad=0,first=-1;
for(var k=0;k<20000;k++){globalThis["g_"+k]=k;wa(k+0.5);if(ra()!==k+0.5||globalThis.a!==k+0.5){bad++;if(first<0)first=k}}
console.log("dict bad",bad,"first",first);