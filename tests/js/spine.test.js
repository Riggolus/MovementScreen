import test from 'node:test';
import assert from 'node:assert/strict';
import { createBaselineScan, measureRounding, shownPercent } from '../../static/spine/baseline.js';
import { readBackup, writeBackup, writeCsv } from '../../static/data/backup.js';
import { DEFAULT_THRESHOLDS as D } from '../../static/analysis/thresholds.js';

const back = (total, lean, lower = total / 2) => ({ curve: { total, lower, upper: total - lower }, lean, points: [{ u: 0.15, d: 0.2 }, { u: 0.95, d: 0.2 }] });
/** Hold each position in turn; returns the scan and the messages seen. */
function play(scan, poses) {
  let now = 0, last;
  const messages = [];
  for (const [frame, ms] of poses) for (let t = 0; t < ms; t += 100) {
    if (last?.done) return { last, messages };
    last = scan.update(frame, now += 100);
    messages.push(last.message);
  }
  return { last, messages };
}
const GOOD = [[back(-10, 2), 2500], [back(0, 20), 500], [back(2, 60), 2500], [back(0, 5), 400], [back(42, 64), 2500]];

test('the scan moves through each position by itself', () => {
  const scan = createBaselineScan();
  assert.ok(play(scan, GOOD).last.done);
  const { baseline } = scan.finish('GPU');
  assert.deepEqual([baseline.stand, baseline.flat, baseline.round].map(p => Math.round(p.curve.total)), [-10, 2, 42]);
});

test('it waits for a steady hold at the same height', () => {
  const swaying = createBaselineScan();
  for (let t = 0; t < 6000; t += 100) swaying.update(back(-10, t % 200 ? 12 : -12), t);
  assert.equal(swaying.step, 0);
  const { messages, last } = play(createBaselineScan(), [...GOOD.slice(0, 4), [back(42, 85), 3000]]);
  assert.equal(last.done, false);
  assert.ok(messages.includes('Come up a little'));
  assert.match(createBaselineScan().update({ reason: 'arm' }, 0).message, /arm clear/);
});

test('flat and rounded backs that look alike are refused', () => {
  const scan = createBaselineScan();
  play(scan, [...GOOD.slice(0, 4), [back(8, 62), 2500]]);
  assert.match(scan.finish('GPU').problem, /too alike/);
});

const baseline = { flat: back(0, 60), round: back(40, 60) };
const reps = [{ start: 0, end: 1000 }, { start: 2000, end: 3000 }, { start: 4000, end: 5000 }];
const during = (rep, total, n = 10, extra = {}) => Array.from({ length: n }, (_, i) => ({ t: rep.start + i * 100, ...(total === null ? { reason: 'arm' } : back(total, 40)), ...extra }));

test('rounding is a share of the person\'s own range, per rep', () => {
  const r = measureRounding([...during(reps[0], 10), ...during(reps[1], 20), ...during(reps[2], 30)], reps, baseline);
  assert.deepEqual(r, { total: 50, lower: 50, upper: 50, reps: [25, 50, 75] });
  assert.deepEqual([-20, 52, 53, 130].map(shownPercent), [0, 50, 55, 100]);
});

test('unclear reps are left out, not guessed', () => {
  assert.deepEqual(measureRounding([...during(reps[0], 10), ...during(reps[1], null), ...during(reps[2], 30, 2)], reps, baseline).reps, [25, null, null]);
  assert.match(measureRounding(during(reps[0], null), reps, baseline).problem, /arm/);
  assert.match(measureRounding([], reps, baseline).problem, /clearly/);
});

test('half of the back that barely moves is not reported', () => {
  const upperOnly = { flat: back(0, 60, 0), round: back(40, 60, 2) };
  const r = measureRounding(during(reps[0], 20), [reps[0]], upperOnly);
  assert.equal(r.lower, null);
  assert.equal(r.total, 50);
});

test('rounding survives a backup and reaches the spreadsheet', () => {
  const spine = { total: 50, lower: null, upper: 40, reps: [50, null] };
  const record = { screen_type: 'squat', camera_angle: 'lateral', worst_severity: 'none', recorded_at: '2026-01-05T10:00:00.000Z', findings: [], stats: [],
    views: [{ label: 'Lateral', angle: 'lateral', near_side: 'left', metrics: {}, reps: [], spine }] };
  const restore = r => readBackup(writeBackup([{ record: r, replay: null }], {}).join('')).entries[0].record.views[0].spine;
  assert.deepEqual(restore(record), spine);
  assert.equal(restore({ ...record, views: [{ ...record.views[0], spine: { total: '<b>', reps: [] } }] }), undefined);
  assert.match(writeCsv([record], D), /"Back rounding, experimental \(%\)"[\s\S]*,50\r\n$/);
});
