import test from 'node:test';
import assert from 'node:assert/strict';
import { createRepTracker } from '../../static/analysis/reps.js';
import { createAggregator } from '../../static/analysis/aggregator.js';
import { DEFAULT_THRESHOLDS as D } from '../../static/analysis/thresholds.js';
import { repsText } from '../../static/analysis/ratings.js';
import { createReplayRecorder, poseAt } from '../../static/replay/replay_data.js';
import * as P from '../../static/analysis/progress.js';
import { computeGlobalSummary } from '../../static/analysis/movement_summary.js';

/** Feed [inPosition, ms] stretches at 30 fps. */
function track(stretches) {
  const tracker = createRepTracker();
  let t = 0, done = 0;
  for (const [inPosition, ms] of stretches) {
    for (const end = t + ms; t < end; t += 33) if (tracker.update(t, inPosition)) done++;
  }
  return { tracker, done };
}

test('counts reps, ignoring jitter and blips', () => {
  const rep = [[false, 800], [true, 900]];
  assert.equal(track([...rep, ...rep, ...rep, [false, 500]]).done, 3);
  assert.equal(track([[true, 400], [false, 120], [true, 400], [false, 500]]).done, 1, 'a flicker is one rep');
  assert.equal(track([[true, 100], [false, 500]]).done, 0, 'a blip is not a rep');
});

test('an unfinished rep only counts when it is the only one', () => {
  assert.equal(track([[true, 900], [false, 500], [true, 900]]).tracker.finish().length, 1);
  assert.equal(track([[false, 500], [true, 900]]).tracker.finish().length, 1);
});

/** A front-view squat where each entry is that rep's knee valgus. */
function squat(valgusPerRep) {
  const agg = createAggregator('Squat');
  const reps = valgusPerRep.map((v, i) => {
    const start = i * 3000 + 1000;
    for (let k = 0; k <= 20; k++) agg.addFrame({ leftKneeFrontalAngle: v, leftKneeFlexion: 90 + Math.abs(k - 8) * 3 }, 1, start + k * 50);
    return { start, end: start + 1000 };
  });
  agg.addFrame({ leftKneeFrontalAngle: 0.5 }, 1, 100); // walking into place
  return agg.finalize('anterior', 'squat', D, null, 0, reps);
}

test('a finding says how many reps it was on', () => {
  const r = squat([0.09, 0.01, 0.1, 0.09, 0.01]);
  assert.equal(r.findings.length, 1);
  assert.equal(repsText(r.findings[0]), 'On 3 of 5 reps');
  assert.equal(r.findings[0].metric_value, 0.09);
  assert.equal(r.metrics.leftKneeFrontalAngle, 0.09);
  assert.deepEqual(r.reps.map(x => x.findings.length), [1, 0, 1, 1, 0]);
  assert.equal(r.reps[0].bottom, 1400, 'lowest point of the rep');
});

test('something seen on one rep is noted, not rated', () => {
  const r = squat([0.01, 0.2, 0.01, 0.01]);
  assert.equal(r.worst_severity, 'none');
  assert.deepEqual(r.one_off, [{ name: 'Left Knee Valgus', rep: 1 }]);
  assert.equal(squat([0.2, 0.01]).worst_severity, 'severe', 'too few reps to dismiss');
});

test('frames outside reps are ignored', () => {
  assert.ok(squat([0.01, 0.01, 0.01]).stats.every(s => s.max !== 0.5));
});

test('replays survive being stored, and blend between frames', () => {
  const rec = createReplayRecorder();
  rec.startSegment({ aspect: 0.5, mirrored: true });
  const pose = x => Array.from({ length: 33 }, () => ({ x, y: 0.25, visibility: 1 }));
  for (let t = 0; t <= 1000; t += 20) rec.add(t, pose(t / 1000));
  const seg = structuredClone(rec.finish()).segments[0];
  assert.ok(seg.t.length <= 18, 'thinned out');
  assert.equal(seg.aspect, 0.5);
  const p = poseAt(seg, 510)[5];
  assert.ok(Math.abs(p.x - 0.51) < 0.001 && p.visibility === 1);
  assert.ok(poseAt(seg, 99999) && poseAt(seg, -5));
  assert.equal(poseAt({ t: [], xy: [], vis: [] }, 0), null);
});

const rec = (over = {}) => ({
  screen_type: 'squat', camera_angle: 'anterior', lead_side: null, recorded_at: '2026-01-01', worst_severity: 'none', findings: [],
  views: [{ label: 'Anterior', angle: 'anterior', near_side: null, metrics: { leftKneeFrontalAngle: 0.02, pelvicTiltDegrees: -7 } }], ...over,
});
const valgus = (v, day, over) => rec({ recorded_at: `2026-01-0${day}`, views: [{ label: 'Anterior', angle: 'anterior', metrics: { leftKneeFrontalAngle: v } }], ...over });

test('only the same test is ever grouped together', () => {
  const side = near_side => rec({ camera_angle: 'lateral', near_side });
  const all = [rec(), rec(), side('left'), side('right'), side(undefined), rec({ screen_type: 'gait', camera_angle: 'lateral', near_side: 'left' }),
    rec({ screen_type: 'lunge', lead_side: 'left' }), rec({ screen_type: 'lunge', lead_side: 'right' })];
  const groups = P.groupByTest(all);
  assert.equal(groups.length, 7);
  assert.equal(groups.find(g => g.sessions.length === 2).label, 'Squat, front view');
  assert.ok(groups.some(g => g.label === 'Split squat, front view, right foot forward'));
});

test('changes are judged against the limit and measurement noise', () => {
  const verdict = (now, before) => P.compareRecordings(valgus(now, 2), valgus(before, 1), D).verdict;
  assert.equal(verdict(0.05, 0.12), 'better');
  assert.equal(verdict(0.12, 0.05), 'worse');
  assert.equal(verdict(0.10, 0.11), 'same');
  assert.equal(verdict(0.03, 0.00), 'ok', 'both within limits');
  assert.equal(P.compareRecordings(valgus(0.1, 2), rec({ views: undefined }), D), null, 'older recordings');
  const m = P.measurementsOf(rec(), D).get('0:pelvicTiltDegrees');
  assert.equal(P.shortValue(m), '7°');
});

test('ankle bend: lower is worse, near leg only', () => {
  const s = (v, near) => rec({ camera_angle: 'lateral', near_side: near, views: [{ label: 'Lateral', angle: 'lateral', near_side: near, metrics: { tibialAngleLeft: v, tibialAngleRight: 5 } }] });
  assert.equal(P.compareRecordings(s(30, 'left'), s(15, 'left'), D).verdict, 'better');
  assert.equal(P.measurementsOf(s(30, 'left'), D).size, 1);
});

test('the overview uses the latest result of each test', () => {
  const f = [{ name: 'Left Knee Valgus', severity: 'severe' }];
  const s = computeGlobalSummary([
    rec({ recorded_at: '2026-01-05' }), rec({ recorded_at: '2026-01-01', findings: f, worst_severity: 'severe' })]);
  assert.equal(s.chains.find(c => c.id === 'knee_hip_stability').rating, 'none');
  assert.equal(s.testCount, 1);
});
