'use strict';
const $=id=>document.getElementById(id);
const demo={start:Date.UTC(2023,0,1),data:watts.map(w=>w/1000)};
let results;
const current=()=>results.find(x=>x.lag===Number($('model').value));
const n=x=>x.toFixed(3);
function download(rows,name){
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([rows.join('\n')+'\n'],{type:'text/csv'}));
  a.download=name+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),10000);
}
function loadSeries(source){
  results=[1,24,168].map(lag=>Meter.evaluate(source,lag)).sort((a,b)=>a.mae-b.mae);
  const best=results[0], rows=best.rows;
  $('tag').textContent=(source===demo?'Simulated building':'Imported meter')+' · '+source.data.length.toLocaleString('en-US')+' hours';
  $('summary').textContent='One hour ahead · Tested on the final '+rows.length.toLocaleString('en-US')+' readings from '+rows[0].time+' through '+rows.at(-1).time+'.';
  $('model').value=best.lag;
  $('choice').textContent=best.mae===results[1].mae?'More than one method shares the lowest mean absolute error.':Meter.names[best.lag]+' gave the lowest mean absolute error on these readings.';
  $('window').replaceChildren();
  for(let i=0;i<rows.length;i+=168){
    const to=rows[Math.min(i+167,rows.length-1)];
    $('window').add(new Option(rows[i].time.slice(0,10)+' – '+to.time.slice(0,10),i));
  }
  refresh();
}
function refresh(){
  const s=current();
  $('metrics').innerHTML=[['Mean absolute error',s.mae],['Root mean square error',s.rmse],
    ['Peak observed',Math.max(...s.rows.map(x=>x.actual))],['Next · '+s.when,s.next]].map(([label,k])=>
      '<div><span>'+label+'</span><b>'+n(k)+'</b> <small>kW</small></div>').join('');
  $('scores').replaceChildren();
  for(const r of results){
    const tr=$('scores').insertRow();tr.className=s===r?'on':'';
    [Meter.names[r.lag],n(r.mae),n(r.rmse)].forEach(x=>tr.insertCell().textContent=x);
  }
  $('misses').replaceChildren();
  for(const r of errors().slice(0,5)){
    const tr=$('misses').insertRow();
    [r.time,n(r.actual),(r.error>0?'+':'')+n(r.error)].forEach(x=>tr.insertCell().textContent=x);
  }
  draw();
}
function errors(){return [...current().rows].sort((a,b)=>Math.abs(b.error)-Math.abs(a.error))}
function draw(){
  const i=Number($('window').value),rows=current().rows.slice(i,i+168);
  const max=Math.max(...rows.flatMap(r=>[r.actual,r.pred]))||1;
  const x=j=>85+945*j/Math.max(rows.length-1,1),y=v=>225-196*v/max;
  let svg='<svg viewBox="0 0 1060 270" font-size="13" fill="#4c5c76" aria-hidden="true">';
  for(let j=0;j<=4;j++){
    const v=max*j/4;
    svg+='<path d="M85 '+y(v)+'H1030" stroke="#dce2ee"/><text x="74" text-anchor="end" y="'+(y(v)+4)+'">'+Number(v.toPrecision(3))+'</text>';
  }
  svg+='<text x="50" y="13">kW</text>';
  for(let j=0;j<rows.length;j+=24)
    svg+='<text x="'+x(j)+'" y="250" text-anchor="middle">'+rows[j].time.slice(5,10)+'</text>';
  for(const [key,color] of [['pred','#b64416'],['actual','#284cbf']]){
    const pts=rows.map((r,j)=>x(j)+','+y(r[key])).join(' ');
    svg+='<polyline points="'+pts+'" stroke="'+color+'" fill="none" stroke-linejoin="round" stroke-width="2" '+(key==='pred'?'stroke-dasharray="6 3"':'')+'/>';
  }
  for(let j=0;j<rows.length;j++){
    const r=rows[j],w=945/Math.max(rows.length-1,1);
    svg+='<rect x="'+(x(j)-w/2)+'" y="18" width="'+w+'" height="212" fill="transparent"><title>'+r.time+' · observed '+n(r.actual)+' kW · forecast '+n(r.pred)+' kW</title></rect>';
  }
  $('plot').innerHTML=svg+'</svg>';
}
$('model').onchange=refresh;
$('window').onchange=draw;
$('upload').onclick=()=>{$('error').textContent='';$('file').value='';$('import').showModal()};
$('close').onclick=()=>$('import').close();
$('reset').onclick=()=>{loadSeries(demo);$('import').close()};
$('example').onclick=()=>download(['timestamp,kw',...demo.data.map((v,j)=>Meter.stamp(demo.start+j*Meter.hour)+','+v)],'simulation');
$('file').onchange=async()=>{
  const file=$('file').files[0];if(!file)return;
  try{
    if(file.size>2000000)throw Error('Choose a CSV up to 2 MB.');
    const csv=await file.text();
    if(!$('import').open||$('file').files[0]!==file)return;
    loadSeries(Meter.parse(csv));$('import').close();
  }catch(e){$('error').textContent=e.message;$('file').value=''}
};
$('export').onclick=()=>download(['timestamp,observed_kw,forecast_kw,error_kw,lag_hours',...errors().map(r=>[r.time,n(r.actual),n(r.pred),n(r.error),current().lag].join(','))],'meter-errors');
loadSeries(demo);
