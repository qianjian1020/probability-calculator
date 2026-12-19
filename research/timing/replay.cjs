'use strict';
// Offline diagnostic only. Only ordered issue identifiers and three-digit outcomes enter the model.
const fs = require('node:fs');
const { init, forecast, learn } = require('./timing-engine');

function parse(text) {
  const [header, ...lines] = text.trim().split(/\r?\n/);
  const compact = header === 'issue,date,actual';
  if (!compact && !/^issue,draw_date,d1,d2,d3(?:,|$)/.test(header)) {
    throw Error('Expected issue,date,actual or issue,draw_date,d1,d2,d3');
  }
  return lines.map((line, i) => {
    const [issue, date, a, b, c] = line.split(',');
    if (!compact && ![a,b,c].every(v => /^\d$/.test(v))) throw Error('Invalid digits on line '+(i+2));
    return {issue, date, actual:compact ? a : a+b+c};
  });
}

function check(row, previous) {
  const {issue,date,actual} = row;
  if (typeof issue !== 'string' || !/^\d{7}$/.test(issue) || +issue.slice(4)<1 || +issue.slice(4)>366 ||
      typeof actual !== 'string' || !/^\d{3}$/.test(actual) || typeof date !== 'string' ||
      !/^\d{4}-\d{2}-\d{2}$/.test(date) || issue.slice(0,4)!==date.slice(0,4) ||
      !Number.isFinite(Date.parse(date)) || new Date(date).toISOString().slice(0,10)!==date) {
    throw Error('Invalid issue, date or three-digit outcome');
  }
  if (previous) {
    const roll = +issue.slice(0,4)===+previous.issue.slice(0,4)+1 &&
      issue.endsWith('001') && +previous.issue.slice(4)>=300;
    if (date<=previous.date || (!roll && +issue!==+previous.issue+1)) {
      throw Error('Missing, duplicate or out-of-order issue: '+issue);
    }
  }
}

function replay(rows, onRow) {
  const state = init();
  let previous;
  const counts = {all:[0,0], sun:[0,0], cloud:[0,0], eclipse:[0,0]};
  for (const row of rows) {
    check(row, previous);
    const p = forecast(state);
    // Never report the warm-up as an ordinary (unmarked) observation.
    if (p.threshold && p.threshold.every(v => v!==null)) {
      const sets = p.groups[p.selected];
      const hit = sets.every((digits, j) => digits.includes(row.actual[j]));
      for (const key of ['all', p.level]) {
        counts[key][0] += Number(hit);
        counts[key][1]++;
      }
      if (onRow) onRow({issue:row.issue, level:p.level, flags:p.flags.slice(), hit});
    }
    learn(state, p, row.actual);
    previous = row;
  }
  const stats = {};
  for (const [key,[hits,n]] of Object.entries(counts)) {
    stats[key] = {hits, n, rate:n ? hits/n : null};
  }
  return {through:previous ? previous.issue : null, draws:rows.length,
    warmup:rows.length-stats.all.n, coverage:343/1000, stats};
}

if (require.main === module) {
  try {
    if (process.argv.length!==3) throw Error('Usage: node replay.cjs <draws.csv>');
    const result = replay(parse(fs.readFileSync(process.argv[2],'utf8')));
    console.log(JSON.stringify(result,null,2));
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
module.exports = {parse,replay};
