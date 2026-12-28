import test from 'node:test';
import assert from 'node:assert/strict';
import { createPart, rateRecording } from '../../static/analysis/session.js';
import { createReplayRecorder } from '../../static/replay/replay_data.js';
import { LM } from '../../static/analysis/joint_angles.js';
import { DEFAULT_THRESHOLDS as D } from '../../static/analysis/thresholds.js';

const rad = d => (d * Math.PI) / 180;
/** A 3D person seen from the front by a camera at hip height. Angles are from upright; lead leg is the left. */
function person(screen, [thigh, shin, lean], { camera = 1, far = 2.6 } = {}) {
  const TORSO = 0.52, THIGH = 0.43, SHIN = 0.42, lunge = screen === 'lunge';
  const see = (x, y, z) => ({ x: 0.5 + x / (far - z), y: 0.5 - (y - camera) / (far - z), z: 0, visibility: 0.95 });
  const lms = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 0.9 }));
  const foot = lunge ? 0.35 : 0, knee = [foot + SHIN * Math.sin(rad(shin)), 0.08 + SHIN * Math.cos(rad(shin))];
  const hip = [knee[0] - THIGH * Math.sin(rad(thigh)), knee[1] + THIGH * Math.cos(rad(thigh))];
  const shoulder = [hip[0] + TORSO * Math.sin(rad(lean)), hip[1] + TORSO * Math.cos(rad(lean))];
  for (const [s, k] of [['LEFT', 1], ['RIGHT', -1]]) {
    const rear = lunge && k < 0, set = (n, x, [z, y]) => { lms[LM[`${s}_${n}`]] = see(x * k, y, z); };
    set('ANKLE', 0.12, rear ? [-0.45, 0.13] : [foot, 0.08]);
    set('KNEE', 0.12, rear ? [hip[0] - 0.1, Math.max(0.1, hip[1] - 0.4)] : knee);
    set('HIP', 0.1, hip); set('SHOULDER', 0.18, shoulder); set('EAR', 0.07, [shoulder[0], shoulder[1] + 0.2]);
    set('HEEL', 0.12, rear ? [-0.5, 0.15] : [foot - 0.05, 0.03]); set('FOOT_INDEX', 0.14, rear ? [-0.35, 0.03] : [foot + 0.15, 0.03]);
  }
  return lms;
}
const STAND = { squat: [0, 0, 3], lunge: [25, -2, 3] };
/** Named by thigh position; 90 is parallel. */
const DOWN = { squat: { 35: [35, 15, 20], 50: [50, 22, 30], 75: [75, 30, 40], 90: [90, 33, 43] }, lunge: { 60: [60, 5, 6], 90: [90, 12, 8] } };

function record(screen, depths, camera) {
  const view = { angle: 'anterior', lateralSide: null, leadSide: 'left' }, part = createPart(screen, view), replay = createReplayRecorder(), EACH = 2600;
  replay.startSegment({ aspect: 1, mirrored: false });
  let shallow = 0;
  for (let t = 0; t < 1000 + depths.length * EACH; t += 33) {
    const i = Math.floor((t - 1000) / EACH), k = t < 1000 ? 0 : (1 - Math.cos(((t - 1000) % EACH) / EACH * 2 * Math.PI)) / 2;
    const from = STAND[screen], to = t < 1000 ? from : DOWN[screen][depths[i]], lms = person(screen, from.map((v, j) => v + (to[j] - v) * k), camera);
    replay.add(t, lms);
    if (part.add(t, lms).tooShallow) shallow++;
  }
  const result = rateRecording({ screen, parts: [part], multi: false, trackedFraction: 1, replay: replay.finish(), settings: { thresholds: D, profile: {} } });
  return { result, shallow, reps: result.views[0].reps, depth: result.findings.find(f => f.name === 'Reduced Squat Depth')?.severity ?? null };
}

test('front-view squats count without reaching parallel', () => {
  for (const camera of [{ camera: 0.5 }, {}, { far: 3.5 }, { camera: 1.4 }]) for (const depth of [75, 90]) {
    const r = record('squat', [depth, depth, depth], camera);
    assert.equal(r.reps.length, 3, `${depth} ${JSON.stringify(camera)}`);
    assert.equal(r.depth, null, 'and are not called shallow');
  }
  const half = record('squat', [50, 50, 50]);
  assert.equal(half.reps.length, 3);
  assert.ok(half.depth, 'a half squat counts but is called shallow');
});

test('front-view split squats count', () => {
  for (const depth of [60, 90]) assert.equal(record('lunge', [depth, depth, depth]).reps.length, 3, depth);
});

test('a dip that is too small is reported instead of ignored', () => {
  const r = record('squat', [90, 35, 90, 90]);
  assert.equal(r.reps.length, 3);
  assert.equal(r.shallow, 1);
  assert.equal(record('squat', [90, 90]).shallow, 0);
});

test('only the bottom of a rep is rated, and the replay points there', () => {
  const { result, reps } = record('squat', [90, 90, 90]);
  assert.ok(result.views[0].metrics.squatDrop > 0.45);
  reps.forEach((r, i) => assert.ok(Math.abs(r.bottom - (1000 + (i + 0.5) * 2600)) < 100));
});
