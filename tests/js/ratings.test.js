import { GAIT_ENABLED } from '../../static/features.js';
import test from 'node:test';
import assert from 'node:assert/strict';

const store = new Map();
globalThis.localStorage = {
  getItem: k => store.get(k) ?? null, setItem: (k, v) => store.set(k, String(v)), removeItem: k => store.delete(k),
};
store.set('ms_thresholds', JSON.stringify({ knee_valgus_c: 0.06, pelvic_tilt_c: 9, heel_rise_b: 0.7 }));

const R = await import('../../static/analysis/ratings.js');
const { detectCompensations } = await import('../../static/analysis/compensation.js');
const { createAggregator } = await import('../../static/analysis/aggregator.js');
const { computeGlobalSummary } = await import('../../static/analysis/movement_summary.js');
const T = await import('../../static/analysis/thresholds.js');
const D = T.DEFAULT_THRESHOLDS;

test('custom cutoffs carry over only where they still mean the same thing', () => {
  const t = T.getThresholds();
  assert.equal(t.knee_valgus_mild, 0.06);
  assert.equal(t.heel_rise_mild, 0.7);
  assert.equal(t.pelvic_tilt_mild, D.pelvic_tilt_mild);
  assert.ok(store.has('ms_thresholds'), 'old values kept as a backup');
  T.resetThresholds();
  assert.deepEqual(T.getThresholds(), { ...D });
});

test('every metric has cutoffs in order', () => {
  for (const key of Object.keys(D).filter(k => k.endsWith('_moderate'))) {
    const m = key.replace('_moderate', '');
    const [a, b, c] = ['mild', 'moderate', 'severe'].map(s => D[`${m}_${s}`]);
    assert.ok((a < b && b < c) || (a > b && b > c), m);
  }
});

test('ratings step up at each cutoff, in both directions', () => {
  const valgus = v => detectCompensations({ leftKneeFrontalAngle: v }, 'anterior', D, 'squat').worstSeverity;
  assert.deepEqual([0.039, 0.04, 0.08, 0.13].map(valgus), ['none', 'mild', 'moderate', 'severe']);
  const ankle = v => detectCompensations({ tibialAngleLeft: v }, 'lateral', D, 'squat', 'left').worstSeverity;
  assert.deepEqual([24, 23, 18, 13].map(ankle), ['none', 'mild', 'moderate', 'severe']);
});

test('findings lead with a readable measurement and its limit', () => {
  const agg = createAggregator('Bodyweight Squat');
  for (let i = 0; i < 10; i++) agg.addFrame({ leftKneeFrontalAngle: 0.09, tibialAngleLeft: 15, leftKneeFlexion: 85 }, 1);
  const front = agg.finalize('anterior', 'squat', D);
  assert.equal(R.formatMeasurement(front.findings[0]), '9% of hip width (limit 4%)');
  assert.equal(front.stats.find(s => s.field === 'left_knee_frontal_angle').mean, 0.09);
  const side = agg.finalize('lateral', 'squat', D, 'left');
  assert.equal(R.formatMeasurement(side.findings[0]), '15° (minimum 23°)');
  assert.equal(R.statusText(side), '1 moderate');
});

test('status text counts findings instead of giving one grade', () => {
  const f = s => ({ name: 'x', severity: s });
  assert.equal(R.statusText({ worst_severity: 'moderate', findings: [f('mild'), f('moderate'), f('mild')] }), '1 moderate, 2 mild');
  assert.equal(R.statusText({ worst_severity: 'none', findings: [] }), 'Within normal limits');
});

test('old A-F records convert, including ones with too little data', () => {
  const old = { worst_severity: 'E', findings: [
    { name: 'Left Knee Valgus', severity: 'E' }, { name: 'Pelvic Tilt (left drop)', severity: 'B' }, { name: 'Heel Rise', severity: 'C' }] };
  const up = R.upgradeAssessment(old);
  assert.deepEqual(up.findings.map(f => f.severity), ['severe', 'mild']);
  assert.equal(up.worst_severity, 'severe');
  assert.equal(old.findings.length, 3, 'the stored record is not modified');
  assert.equal(R.upgradeAssessment({ ...old, depth_warning: true }).worst_severity, 'not_assessable');
  assert.equal(R.upgradeAssessment(up), up);
});

test('recordings with too little data are not rated', () => {
  const why = o => R.whyNotAssessable({ screen: 'squat', frameCount: 50, trackedFraction: 1, ...o });
  assert.equal(why({}), null);
  assert.match(why({ frameCount: 3 }), /low enough/);
  assert.match(why({ trackedFraction: 0.3 }), /lost from view/);
  assert.match(why({ screen: 'gait', stepCount: 1 }), /steps/);
  assert.equal(why({ screen: 'gait', stepCount: 4, frameCount: 0 }), null);
});

test('findings are grouped by body region', () => {
  const region = { 'Left Knee Valgus': 'Knee', 'Left Heel Rise': 'Ankle and foot', 'Hip Lateral Shift (left)': 'Hip and pelvis',
    'Shoulder Tilt (left drop)': 'Shoulder and neck', 'Upper Trunk Flexion': 'Shoulder and neck',
    'Excessive Forward Trunk Lean': 'Trunk', 'Reduced Squat Depth': 'Whole movement', 'Reduced Ankle Dorsiflexion (Gait)': 'Ankle and foot' };
  for (const [name, want] of Object.entries(region)) assert.equal(R.regionOf(name), want, name);
});

test('overview separates normal from never tested, and counts side bending', () => {
  const s = computeGlobalSummary([
    { screen_type: 'squat', worst_severity: 'mild', recorded_at: '2026-01-01', pain: { reported: true, areas: [] },
      findings: [{ name: 'Lateral Trunk Flexion (left)', severity: 'mild' }] },
    { screen_type: 'gait', worst_severity: 'not_assessable', recorded_at: '2026-01-02', findings: [] }]);
  const rating = id => s.chains.find(c => c.id === id).rating;
  assert.equal(rating('trunk_control'), 'mild');
  assert.equal(rating('ankle_foot'), 'none');
  assert.equal(rating('shoulder_thoracic'), 'not_tested');
  assert.equal(s.chains.some(c => c.id === 'gait_pattern'), GAIT_ENABLED);
  assert.equal(s.painCount, 1);
  assert.equal(computeGlobalSummary([]), null);
});

test('side recordings hide side-to-side measurements', () => {
  const stats = ['hip_lateral_shift', 'tibial_angle_left', 'left_knee_frontal_angle'].map(field => ({ field }));
  const shown = (camera_angle, is_3d) => R.visibleStats({ camera_angle, is_3d, stats }).map(s => s.field);
  assert.deepEqual(shown('lateral'), ['tibial_angle_left']);
  assert.equal(shown('anterior').length, 3);
  assert.equal(shown('lateral', true).length, 3);
});
