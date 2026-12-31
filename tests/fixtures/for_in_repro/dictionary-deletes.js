var seed=5;function R(n){seed=(seed*1103515245+12345)&0x7fffffff;return seed%n}
function rd(o,k){return o[k]} function wr(o,k,v){o[k]=v} function has(o,k){return k in o} function hop(o,k){return o.hasOwnProperty(k)}
var h=0;function mix(x){x=String(x);for(var i=0;i<x.length;i++)h=(h*31+x.charCodeAt(i))|0}
for(var r=0;r<12;r++){var o={};for(var i=0;i<150;i++)o['k'+i]=i;
for(var s=0;s<1500;s++){var k=(R(9)?'k':'')+R(180);switch(R(10)){case 0:case 1:case 2:delete o[k];break;case 3:wr(o,k,s);break;case 4:Object.defineProperty(o,k,{get(){return 'g'+k},configurable:true,enumerable:!!R(2)});break;case 5:mix(has(o,k)+''+hop(o,k));break;default:mix(rd(o,k))}
if(s%100==0){mix(Object.keys(o).join());mix(JSON.stringify(o));mix(Object.entries({...o}).join());var c=0;for(var q in o){if(R(3)==0)delete o[q];if(R(20)==0)delete o['k'+R(150)];if(++c<200)mix(q+o[q])}mix(Object.getOwnPropertyNames(Object.assign({},o)).length)}
if(s==1200&&r%3==0){var f=Object.freeze(Object.assign({},o));mix(Object.isFrozen(f));delete f.k1;mix(Object.keys(f).length)}}
mix(Object.keys(o));console.log(h)}
var q={};for(var i=0;i<100;i++)q['x'+i]={v:i};var tot=0;for(var i=100;i<60000;i++){delete q['x'+(i-100)];q['x'+i]={v:i};tot+=q['x'+(i-50)].v}console.log(tot,Object.keys(q).length,Object.keys(q)[0]);
var u={};for(var i=0;i<100;i++)u['x'+i]=i;for(var i=0;i<100;i++)delete u['x'+i];console.log(Object.keys(u).length);u.a=1;console.log(JSON.stringify(u),rd(u,'a'),rd(u,'x5'));
