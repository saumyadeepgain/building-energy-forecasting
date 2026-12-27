const {test}=require('node:test');
const assert=require('node:assert/strict');
const M=require('../meter/meter');
const fs=require('node:fs');
const start=Date.UTC(2024,1,24);
const days=Array.from({length:240},(_,i)=>M.stamp(start+i*M.hour)+','+i);
const csv=rows=>['timestamp,kw',...rows].join('\n');
test('each prediction uses the measured lag only',()=>{
  const input=M.parse(csv(days));
  for(const lag of [1,24,168]){
    const r=M.evaluate(input,lag);
    assert.equal(r.rows.length,48);
    assert.equal(r.next,240-lag);
    assert.equal(r.mae,lag);assert.equal(r.rmse,lag);
    assert.equal(r.rows[0].pred,192-lag);
  }
});
test('reject missing, duplicated and invalid readings',()=>{
  for(const x of ['2024-02-31 00:00,1','2024-02-24 01:00,1','2024-02-24 00:00,-2','2024-02-24 00:00,NaN','2024-02-24 00:00,1,2']){
    assert.throws(()=>M.parse(csv([x,...days.slice(1)])));
  }
  assert.throws(()=>M.parse(csv(days.slice(1))));
  assert.throws(()=>M.parse(csv([...days.slice(0,50),...days.slice(51),days[0]])));
});
test('bundled sample reproduces published baseline errors at three decimal places',()=>{
  const data=JSON.parse(fs.readFileSync(__dirname+'/../meter/sample.js','utf8').split('const watts = ')[1].trim().slice(0,-1)).map(w=>w/1000);
  assert.equal(data.length,6000);
  assert.deepEqual([1,24,168].map(lag=>M.evaluate({start,data},lag).mae.toFixed(3)),['0.513','0.496','0.613']);
});
