// growth, then allocations in the same size, no GC between
var a=1;function wa(x){a=x}
for(var i=0;i<6000;i++)wa(i);
var res="ok";
outer:for(var k=0;k<3000;k++){globalThis["g_"+k]=k;
 var os=[];for(var n=0;n<6;n++){var o={};for(var j=0;j<60+n*8;j++)o["f"+j]=j;os.push(o)}
 var ar=[];for(var n=0;n<6;n++){var x=[];for(var j=0;j<30+n*20;j++)x.push(j);ar.push(x)}
 wa(987654.5);
 for(var n=0;n<6;n++){for(var j=0;j<60+n*8;j++)if(os[n]["f"+j]!==j){res="CORRUPT object f"+j+"="+os[n]["f"+j]+" at k="+k;break outer}
  for(var j=0;j<30+n*20;j++)if(ar[n][j]!==j){res="CORRUPT array ["+j+"]="+ar[n][j]+" at k="+k;break outer}}}
console.log(res);