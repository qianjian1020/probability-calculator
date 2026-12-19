'use strict';

// timing-v1. Never use a target draw in forecast(); learn() is the reveal boundary.
const BASE = 343 / 1000;
const POS = [0, 1, 2];
const DIGITS = [0,1,2,3,4,5,6,7,8,9];
const MASKS = Array.from({length:8}, (_,m) => POS.map(i => (m >> (2-i)) & 1));
const zero = () => DIGITS.map(() => 0);
const sum = a => a.reduce((t,x) => t+x, 0);
const rate = (a,k) => sum(a.slice(-k)) / Math.min(a.length,k);
const top = a => DIGITS.slice().sort((x,y) => a[x]-a[y] || x-y).slice(3).sort().join('');
const append = (a,x,k) => {a.push(x); if (a.length > k) a.shift();};
const count = (history,i,k) => {
  const v=zero();
  for (const code of history.slice(-k)) v[+code[i]]++;
  return v;
};
function init() {
  return { history:[], prior:1, scores:MASKS.map(()=>[]), places:POS.map(()=>[[],[]]),
    weights:Array(21).fill(0), series:[[],[]],
    digits:POS.map(()=>({counts:zero(), transitions:DIGITS.map(zero), weights:Array(6).fill(0)})) };
}
function run(a) {
  const x=a[a.length-1];
  let n=0;
  while (n<6 && n<a.length && a[a.length-1-n]===x) n++;
  return (x?n:-n)/6;
}
function features(state,m,overlap) {
  const a=state.scores[m];
  const x=[1, rate(a,3)-BASE, rate(a,10)-BASE,rate(a,40)-BASE,run(a),
           overlap[0]*overlap[1]*overlap[2]/343-.55];
  MASKS[m].forEach((k,i)=>{
    const t=state.places[i][k];
    x.push(k-.5,rate(t,10)-.7,rate(t,20)-.7,run(t),(overlap[i]-5)/2);
  });
  return x;
}
function smooth(values) {
  const n=sum(values)+10;
  return values.map(v=>(1+v)/n);
}
function digitForecast(state,i) {
  const d=state.digits[i], history=state.history, last=history[history.length-1];
  const hot=smooth(count(history,i,10)), flat=DIGITS.map(()=>.1);
  const dist=[flat, smooth(d.counts), hot, smooth(count(history,i,50)),
              hot.map(q=>(1-q)/9), last?smooth(d.transitions[+last[i]]):flat];
  const max=Math.max(...d.weights), weights=d.weights.map(w=>Math.exp(w-max));
  const total=sum(weights);
  const p=DIGITS.map(k=>sum(weights.map((w,j)=>w*dist[j][k]))/total);
  return {dist, mass:sum(top(p).split('').map(k=>p[+k]))};
}
function forecast(s) {
  const out={digits:POS.map(i=>digitForecast(s,i))};
  if (s.history.length<20) return out;
  out.groups=[10,20].map(k=>POS.map(i=>top(count(s.history,i,k))));
  out.pool=MASKS.map(mask=>mask.map((k,i)=>out.groups[k][i]));
  if (s.scores[0].length<10) return out;
  const delta=sum(s.scores[0].slice(-10))-sum(s.scores[7].slice(-10));
  out.selected=delta===0?s.prior:Number(delta<0);
  out.overlap=POS.map(i=>out.groups[0][i].split('').filter(d=>out.groups[1][i].includes(d)).length);
  out.x=MASKS.map((_,m)=>features(s,m,out.overlap));
  out.p=out.x.map(x=>1/(1+Math.exp(-(Math.log(BASE/(1-BASE))+sum(x.map((v,k)=>v*s.weights[k]))))));
  out.strength=[Math.max(...out.p),out.digits.reduce((prod,d)=>prod*d.mass,1)];
  out.threshold=s.series.map(a=>a.length<365?null:a.slice().sort((x,y)=>x-y)[328]);
  out.flags=out.strength.map((v,k)=>out.threshold[k]!==null && v>out.threshold[k]);
  out.level=out.flags[0]?(out.flags[1]?'sun':'cloud'):'eclipse';
  return out;
}
function learn(s,p,actual) {
  if (typeof actual!=='string'||!/^\d{3}$/.test(actual)) throw Error('actual');
  const last=s.history[s.history.length-1];
  if (p.groups) {
    const hits=p.pool.map(g=>Number(g.every((set,i)=>set.includes(actual[i]))));
    if (p.strength) {
      s.prior=p.selected;
      p.strength.forEach((v,k)=>append(s.series[k],v,365));
      s.weights=s.weights.map((w,j)=>.997*w+.045*sum(p.x.map((x,m)=>(hits[m]-p.p[m])*x[j]))/8);
    }
    hits.forEach((v,m)=>append(s.scores[m],v,40));
    for (const i of POS) p.groups.forEach((g,k)=>append(s.places[i][k],Number(g[i].includes(actual[i])),20));
  }
  for (const i of POS) {
    const d=s.digits[i], digit=+actual[i];
    d.weights=d.weights.map((w,k)=>.99*w+Math.log(p.digits[i].dist[k][digit]/.1));
    d.counts[digit]++;
    if(last) d.transitions[+last[i]][digit]++;
  }
  append(s.history,actual,50);
}
module.exports={init,forecast,learn};
