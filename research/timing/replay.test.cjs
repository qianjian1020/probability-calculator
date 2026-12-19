'use strict';
const {test} = require('node:test');
const assert = require('node:assert/strict');
const {parse,replay} = require('./replay.cjs');
const {init,forecast,learn} = require('./timing-engine');

function series(n) {
  return Array.from({length:n},(_,i)=>{
    const date = new Date(Date.UTC(2021,0,1+i)).toISOString().slice(0,10);
    const issue = date.slice(0,4)+String(1+i%365).padStart(3,'0');
    const actual = String((37*i+7*i*i)%1000).padStart(3,'0');
    return {issue,date,actual};
  });
}
test('CSV readers preserve leading zeros and ignore trailing fields',()=>{
  const a=parse('issue,date,actual\n2021001,2021-01-01,007');
  const b=parse('\ufeffissue,draw_date,d1,d2,d3,sales\r\n2021001,2021-01-01,0,0,7,50\r\n');
  assert.equal(a[0].actual,'007');
  assert.deepEqual(a,b);
});
test('no unmarked observations are invented during warm-up',()=>{
  assert.equal(replay(series(395)).stats.eclipse.rate,null);
  const x=replay(series(396));
  assert.equal(x.warmup,395);
  assert.equal(x.stats.all.n,1);
});
test('the three disjoint states account for every observation and hit',()=>{
  const x=replay(series(660));
  for(const key of ['hits','n']) {
    assert.equal(x.stats.all[key],x.stats.sun[key]+x.stats.cloud[key]+x.stats.eclipse[key]);
  }
  assert.equal(x.stats.all.n,265);
});
test('changing the current answer cannot change its flags or any earlier record',()=>{
  const a=series(430), b=series(430);
  b[429].actual='123';
  const u=[],v=[];
  replay(a,r=>u.push(r)); replay(b,r=>v.push(r));
  assert.deepEqual(u.slice(0,-1),v.slice(0,-1));
  assert.deepEqual(u.at(-1).flags,v.at(-1).flags);
});
test('strict threshold and the selected 343 outcomes',()=>{
  const s=init();
  for (const r of series(410)) learn(s,forecast(s),r.actual);
  const p=forecast(s);
  const [a,b,c]=p.groups[p.selected];
  const all=new Set();
  for(const x of a) for(const y of b) for(const z of c) all.add(x+y+z);
  assert.equal(all.size,343);
  const [q,r]=p.strength;
  for(const [main,digits,expected] of [[q,r,'eclipse'],[q,r-0.01,'eclipse'],
                                      [q-0.01,r,'cloud'],[q-0.01,r-0.01,'sun']]) {
    s.series=[Array(365).fill(main),Array(365).fill(digits)];
    assert.equal(forecast(s).level,expected);
  }
});
test('reject inconsistent data instead of combining disjoint periods',()=>{
  const rows=series(5);
  assert.throws(()=>replay([rows[0],rows[2]]));
  assert.throws(()=>replay([rows[0],rows[0]]));
  assert.throws(()=>replay([{...rows[0],actual:'23'}]));
  assert.throws(()=>replay([{...rows[0],date:'2021-02-29'}]));
});
