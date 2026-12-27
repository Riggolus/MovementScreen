import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { createPart, rateRecording } from '../../static/analysis/session.js';
import { createBodyScale } from '../../static/analysis/body_measurements.js';
import { toSquare } from '../../static/analysis/geometry.js';
import { LM } from '../../static/analysis/joint_angles.js';
import { DEFAULT_THRESHOLDS as D } from '../../static/analysis/thresholds.js';
import { createReplayRecorder } from '../../static/replay/replay_data.js';
import { BACK_TESTS, toRecord } from '../../static/spine/back_tests.js';
import { backHeights } from '../../static/spine/outline.js';
import { createTrace, framesOf, readCalibration, writeCalibration } from '../../static/calibration/trace.js';
import { rerun } from '../../static/calibration/rerun.js';
import { judge, readTruth } from '../../static/calibration/truth.js';

const ASPECT = 9 / 16;
const back = (total, lean = 60) => ({ curve: { total, lower: total / 2, upper: total / 2 }, lean, points: backHeights().map(u => ({ u, d: 0.2 + total / 400 * (1 - ((u - 0.55) / 0.4) ** 2) })) });
const baseline = { flat: back(0), round: back(40), stand: back(-6, 2) };
const lengths = { shoulders: 36, upperArm: 32, forearm: 26, torso: 50, hips: 24, thigh: 46, shin: 43 };

/** Side view, left side near, k from standing (0) to the bottom of a squat (1). */
function squat(k) {
  const at = { ANKLE: [0, 0], HEEL: [0.02, 0.02], FOOT_INDEX: [-0.07, 0.03], KNEE: [-0.13 * k, -0.2 + 0.03 * k], HIP: [0.07 * k, -0.42 + 0.2 * k] };
  at.SHOULDER = [at.HIP[0] - 0.18 * k, at.HIP[1] - 0.24 + 0.08 * k];
  at.ELBOW = [at.SHOULDER[0] - 0.12 * k, at.SHOULDER[1] + 0.14]; at.WRIST = [at.ELBOW[0] - 0.1 * k, at.ELBOW[1] + 0.1]; at.EAR = [at.SHOULDER[0], at.SHOULDER[1] - 0.08];
  const lms = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 0.9 }));
  for (const [n, [x, y]] of Object.entries(at)) for (const s of ['LEFT', 'RIGHT']) lms[LM[`${s}_${n}`]] = { x: 0.5 + x / ASPECT, y: 0.92 + y, z: s === 'LEFT' ? -0.1 : 0.1, visibility: 0.9 };
  return lms;
}

/** Record a squat the way app.js does, returning the result and its trace. */
function recordSquat(rounding = 24, reps = 3) {
  const view = { angle: 'lateral', lateralSide: 'left', leadSide: 'left' }, bodyScale = createBodyScale(lengths);
  for (let i = 0; i < 30; i++) bodyScale.update(toSquare(squat(0), ASPECT), 1, 'left');
  const trace = createTrace({ profile: {}, hidden: [] }), replay = createReplayRecorder(), part = createPart('squat', view);
  trace.startView({ ...view, aspect: ASPECT, scaleSamples: bodyScale.samples });
  replay.startSegment({ aspect: ASPECT, mirrored: true });
  for (let t = 0; t < reps * 2500 + 300; t += 33.4) {
    const k = t > reps * 2500 ? 0 : (1 - Math.cos((t / 2500) * 2 * Math.PI)) / 2, lms = squat(k);
    const b = Math.floor(t / 33.4) % 2 ? null : k < 0.1 ? { reason: 'arm' } : back(rounding * k);
    trace.add(t, lms, b); replay.add(t, lms);
    part.add(t, toSquare(lms, ASPECT), { back: b, bodyScale });
  }
  const settings = { thresholds: D, profile: {}, lengths, baseline };
  const result = rateRecording({ screen: 'squat', parts: [part], multi: false, trackedFraction: 1, replay: replay.finish(), settings });
  return { record: { ...result, recorded_at: '2026-12-27T10:00:00.000Z', pain: { reported: true, areas: ['Knee'] } }, trace: trace.finish({ lengths, baseline, multi: false, trackedFraction: 1 }) };
}
const throughFile = recording => readCalibration(writeCalibration([recording]).join(''))[0];
/** Positions are stored to 1/10000 of the picture, so angles can differ by a hair. */
function sameNumbers(a, b) {
  assert.deepEqual(Object.keys(a), Object.keys(b));
  for (const k of Object.keys(a)) if (typeof b[k] === 'number') assert.ok(Math.abs(a[k] - b[k]) < 0.15, `${k}: ${a[k]} and ${b[k]}`);
}

test('a saved squat scores the same again', () => {
  const live = recordSquat(), { record, trace } = throughFile(live), again = rerun('squat', trace, D);
  assert.equal(live.record.views[0].reps.length, 3);
  assert.ok(live.record.body_measurements_used && live.record.views[0].spine.total > 40);
  for (const key of ['worst_severity', 'frame_count', 'body_measurements_used']) assert.equal(again[key], live.record[key], key);
  assert.deepEqual(again.findings.map(f => [f.name, f.severity]), live.record.findings.map(f => [f.name, f.severity]));
  sameNumbers(again.views[0].metrics, live.record.views[0].metrics);
  assert.deepEqual(again.views[0].spine, live.record.views[0].spine);
  assert.equal(record.pain, undefined, 'pain answers are left out');
});

test('a saved cat-cow scores the same again, and long waits are trimmed', () => {
  const pose = squat(0), P = { SHOULDER: [1.0, 0.55], ELBOW: [1.0, 0.68], WRIST: [1.0, 0.81], HIP: [0.75, 0.57], KNEE: [0.74, 0.79], ANKLE: [0.55, 0.8] };
  for (const [n, [x, y]] of Object.entries(P)) for (const s of ['LEFT', 'RIGHT']) pose[LM[`${s}_${n}`]] = { x: x / (16 / 9), y, z: s === 'LEFT' ? -0.2 : 0.2, visibility: 0.9 };
  const session = BACK_TESTS.catcow.create({ target: 3 }), trace = createTrace({ profile: {}, hidden: [] });
  trace.startView({ angle: 'lateral', aspect: 16 / 9 });
  for (let t = 0, done = false; t < 60000 && !done; t += 66) {
    const ready = t > 20000, b = back(session.startedAt === null ? 0 : 30 * Math.sin((t - session.startedAt) / 3000 * 2 * Math.PI), 90);
    const lms = ready ? pose : null;
    ({ done } = session.update(ready ? b : { reason: 'noBody' }, 5000 + t, lms, 16 / 9));
    trace.add(t, lms, ready ? b : { reason: 'noBody' }, session.startedAt !== null);
  }
  const live = toRecord('catcow', session.finish(), { recorded_at: '2026-12-27T10:00:00.000Z' }, {});
  const saved = throughFile({ record: live, trace: trace.finish() });
  assert.ok(framesOf(saved.trace.views[0])[0].t > 14000);
  const again = rerun('catcow', saved.trace, D);
  assert.equal(again.views[0].reps.length, 3);
  sameNumbers(again.views[0].metrics, live.views[0].metrics);
  assert.equal(again.views[0].near_side, 'left');
});

test('multi-view compares the arms from the side views only', () => {
  const reach = (deg, dir) => { // both arms at `deg`, facing `dir`
    const lms = squat(0), a = deg * Math.PI / 180, s = lms[LM.LEFT_SHOULDER];
    for (const side of ['LEFT', 'RIGHT']) for (const [n, len] of [['ELBOW', 0.12], ['WRIST', 0.22]]) {
      lms[LM[`${side}_${n}`]] = { x: s.x + dir * len * Math.sin(a) / ASPECT, y: s.y + len * Math.cos(a), z: 0, visibility: 0.9 };
    }
    return lms;
  };
  const replay = createReplayRecorder();
  const parts = [['anterior', 'left', 170], ['lateral', 'right', 130], ['lateral', 'left', 170]].map(([angle, lateralSide, top]) => {
    const part = createPart('overhead', { angle, lateralSide, leadSide: 'left', label: `${angle} ${lateralSide}` });
    replay.startSegment({ aspect: ASPECT, mirrored: false });
    for (let t = 0; t < 6000; t += 33) { const lms = reach(top * (1 - Math.cos(t / 2000 * 2 * Math.PI)) / 2, lateralSide === 'right' ? 1 : -1); part.add(t, toSquare(lms, ASPECT)); replay.add(t, lms); }
    return part;
  });
  const r = rateRecording({ screen: 'overhead', parts, multi: true, trackedFraction: 1, replay: replay.finish(), settings: { thresholds: D, profile: { ageRange: '30–39' } } });
  assert.match(r.findings.find(f => f.name === 'Shoulder Reach Uneven')?.description ?? '', /^your right arm reached 1(29|30)/);
  assert.ok(r.findings.some(f => /^Right Shoulder Reach Limited/.test(f.name)) && !r.findings.some(f => /^Left Shoulder Reach/.test(f.name)));
});

test('results are checked against what really happened', () => {
  const { record } = recordSquat();
  const checks = raw => Object.fromEntries(judge(record, record, readTruth({ reps: [], ...raw }, record)).map(c => [c.id, c.ok]));
  assert.deepEqual(checks({ form: 'fault', faults: ['round', 'knees'], reps: [3] }), { reps0: true, 'fault:round': true }, 'knees need a front view');
  assert.deepEqual(checks({ form: 'usual', reps: [4] }), { reps0: false });
  const flagged = { ...record, findings: [{ name: 'Left Heel Rise', severity: 'mild' }, { name: 'Left Foot Pronation', severity: 'mild' }] };
  const clean = hidden => judge(flagged, record, readTruth({ form: 'good' }, record), hidden)[0];
  assert.match(clean(['Foot Pronation']).text, /^False alarm: Left Heel Rise$/);
  assert.equal(clean(['Foot Pronation', 'Heel Rise']).ok, true);
  assert.equal(judge({ problem: 'x' }, record, readTruth({ form: 'good', reps: [3] }, record)).some(c => c.ok), false);
  assert.equal(readTruth({ form: 'nonsense' }, record), null);
  assert.equal(readTruth({ form: 'good', note: 'a\u001b[2Jb', reps: ['3', -1] }, record).note, 'a [2Jb');
});

test('the script reports, remembers and notices what broke', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'calibration-'));
  const run = (...args) => spawnSync(process.execPath, ['--no-warnings', '--experimental-detect-module', 'scripts/calibrate.mjs', ...args], { encoding: 'utf8', env: { ...process.env, CALIBRATION_DIR: dir } });
  const { record, trace } = recordSquat();
  const save = truth => fs.writeFileSync(path.join(dir, 'a.json'), writeCalibration([{ record: { ...record, truth }, trace }]).join(''));
  try {
    assert.match(run().stdout, /No calibration recordings found/);
    save({ form: 'fault', faults: ['round'], reps: [3], measured: {}, person: 'A', at: '1' });
    const first = run('--accept');
    assert.equal(first.status, 0, first.stderr);
    assert.match(first.stdout, /squat\s+1 of 1\s+1 of 1/);
    assert.match(run().stdout, /Nothing changed/);
    save({ form: 'fault', faults: ['round'], reps: [5], measured: {}, person: 'A', at: '2' });
    const broken = run();
    assert.equal(broken.status, 1);
    assert.match(broken.stdout, /BROKEN[\s\S]*3 of 5 reps/);
    fs.writeFileSync(path.join(dir, 'b.json'), '{"format":"other"}');
    assert.match(run().stderr, /Skipped .*b\.json/);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});
