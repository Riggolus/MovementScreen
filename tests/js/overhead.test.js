import test from 'node:test';
import assert from 'node:assert/strict';
import { acceptFrame } from '../../static/analysis/screens.js';
import { computeJointAngles, LM } from '../../static/analysis/joint_angles.js';
import { createAggregator } from '../../static/analysis/aggregator.js';
import { createRepTracker } from '../../static/analysis/reps.js';
import { DEFAULT_THRESHOLDS } from '../../static/analysis/thresholds.js';
import { measureReach, reachThresholds, unevenReach } from '../../static/analysis/overhead.js';

const rad = d => (d * Math.PI) / 180;
/** A 3D person seen from one view. `lean` is positive forwards; arms are raised in front of the body. */
function person({ left, right, elbow = 0, lean = 0, tilt = 0 }, view) {
  const at = {};
  for (const [side, k, arm] of [['LEFT', 1, left], ['RIGHT', -1, right]]) {
    at[`${side}_HIP`] = [0.06 * k, 0.5, 0];
    at[`${side}_KNEE`] = [0.06 * k, 0.27, 0];
    at[`${side}_ANKLE`] = [0.06 * k, 0.05, 0];
    const y = 0.5 + 0.28 * Math.cos(rad(lean)) + tilt * k, z = 0.28 * Math.sin(rad(lean));
    at[`${side}_SHOULDER`] = [0.1 * k, y, z];
    const a = rad(arm - lean), b = rad(arm - lean + elbow), e = [y - 0.16 * Math.cos(a), z + 0.16 * Math.sin(a)];
    at[`${side}_ELBOW`] = [0.1 * k, ...e];
    at[`${side}_WRIST`] = [0.1 * k, e[0] - 0.14 * Math.cos(b), e[1] + 0.14 * Math.sin(b)];
    at[`${side}_EAR`] = [0.04 * k, y + 0.1, z - 0.04];
  }
  const lms = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 0.9 }));
  for (const [name, [x, y, z]] of Object.entries(at)) {
    lms[LM[name]] = { x: 0.5 + (view === 'anterior' ? x : view === 'right' ? z : -z), y: 1 - y, z: 0, visibility: 0.9 };
  }
  return lms;
}

/** Three reps through the same steps as the app. */
function record(view, { reach = 175, left = reach, right = reach, lean = 0, ...rest }, ageRange = '30–39', stance = 0) {
  const v = { angle: view === 'anterior' ? 'anterior' : 'lateral', lateralSide: view }, agg = createAggregator('Overhead Reach'), reps = createRepTracker();
  for (let t = 0; t < 12000; t += 33) {
    const k = (1 - Math.cos((t / 4000) * 2 * Math.PI)) / 2;
    const lms = person({ ...rest, left: left * k, right: right * k, lean: stance + lean * k }, view);
    const { accepted } = acceptFrame('overhead', lms, v), angles = computeJointAngles(lms), m = measureReach(lms, v);
    Object.assign(angles, { reachDegrees: m.reachDegrees, trunkForwardDegrees: m.trunkForwardDegrees, elbowBendDegrees: m.elbowBendDegrees, reachHeight: m.height });
    if (!m.raised) agg.addStanding(m.trunkForwardDegrees);
    reps.update(t, accepted);
    if (accepted) agg.addFrame(angles, 1, t);
  }
  const r = agg.finalize(v.angle, 'overhead', { ...DEFAULT_THRESHOLDS, ...reachThresholds({ ageRange }) }, v.lateralSide, 0, reps.finish());
  return { ...r, found: r.findings.map(f => `${f.name}: ${f.severity}`) };
}

test('reach is read at the top, the same from either side', () => {
  for (const side of ['left', 'right']) for (const reach of [100, 140, 175, 185]) {
    const r = record(side, { reach });
    assert.equal(r.reps.length, 3, `${side} ${reach}`);
    assert.ok(Math.abs(r.metrics.reachDegrees - reach) < 4, `${side} ${reach}: ${r.metrics.reachDegrees}`);
  }
});

test('a low reach is found, however low it is', () => {
  assert.deepEqual(record('right', { reach: 175 }).found, []);
  assert.deepEqual(record('right', { reach: 145 }).found, ['Right Shoulder Reach Limited: mild']);
  assert.deepEqual(record('left', { reach: 115 }).found, ['Left Shoulder Reach Limited: severe']);
  assert.deepEqual(record('left', { reach: 90 }).found, ['Left Shoulder Reach Limited: severe'], 'below the nose still counts');
});

test('the limit follows age', () => {
  assert.deepEqual(record('right', { reach: 130 }, '60+').found, []);
  assert.deepEqual(record('right', { reach: 150 }, '18–29').found, ['Right Shoulder Reach Limited: mild']);
  assert.equal(reachThresholds({}).shoulder_reach_mild, 141);
});

test('leaning back is called leaning back, and does not add to the reach', () => {
  const r = record('right', { reach: 160, lean: -18 });
  assert.deepEqual(r.found, ['Back Arching Overhead: moderate']);
  assert.ok(Math.abs(r.metrics.reachDegrees - 160) < 4);
  assert.deepEqual(record('left', { lean: -18 }).found, ['Back Arching Overhead: moderate']);
  assert.deepEqual(record('right', { lean: 12 }).found, [], 'leaning forward is not arching');
  assert.deepEqual(record('right', {}, '30–39', -12).found, [], 'judged against how they stand');
});

test('bent elbows are noticed', () => {
  assert.deepEqual(record('right', { reach: 165, elbow: 50 }).found, ['Bent Elbows Overhead: mild']);
  assert.deepEqual(record('right', { reach: 165, elbow: 20 }).found, []);
});

test('the front view judges evenness, never height', () => {
  const r = record('anterior', { reach: 110 });
  assert.equal(r.reps.length, 3);
  assert.deepEqual(r.found, []);
  assert.ok(!r.stats.some(s => /shoulder_flexion|arm_reach/.test(s.field)));
  assert.match(record('anterior', { tilt: 0.02 }).found[0], /^Shoulder Tilt \(right drop\)/);
});

test('one arm lower than the other is reported once, with care', () => {
  assert.equal(unevenReach(170, 160), null);
  assert.equal(unevenReach(170, undefined), null);
  const f = unevenReach(135, 170);
  assert.deepEqual([f.severity, f.metric_value, f.confidence.level], ['severe', 35, 'medium']);
  assert.match(f.description, /^your left arm reached 135/);
});

test('the replay points at the top of the reach', () => {
  for (const rep of record('right', {}).reps) assert.ok(Math.abs(((rep.bottom + 2000) % 4000)) < 400 || ((rep.bottom + 2000) % 4000) > 3600, rep.bottom);
});
