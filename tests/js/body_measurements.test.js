import test from 'node:test';
import assert from 'node:assert/strict';

import {
  SEGMENTS, defaultLengths, clampLength, impliedHeight, checkScanPose, measureFrame,
  summariseScan, leanAllowance, createBodyScale,
} from '../../static/analysis/body_measurements.js';
import { LM, computeJointAngles } from '../../static/analysis/joint_angles.js';
import { detectCompensations } from '../../static/analysis/compensation.js';
import { DEFAULT_THRESHOLDS } from '../../static/analysis/thresholds.js';

const HEIGHT = 180;
const LENGTHS = { shoulders: 36, upperArm: 32, forearm: 26, torso: 50, hips: 24, thigh: 46, shin: 43 };
const near = (a, b, tol) => assert.ok(Math.abs(a - b) <= tol, `${a} not within ${tol} of ${b}`);
const rad = d => (d * Math.PI) / 180;

/** Front-facing standing person built from known lengths. unitsPerCm: frame heights per cm. */
function standing({ aspect, unitsPerCm = 0.0045, L = LENGTHS, armDeg = 25 }) {
  const lms = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 1 }));
  const put = (i, xCm, yCm) => {
    lms[i].x = 0.5 + (xCm * unitsPerCm) / aspect;
    lms[i].y = 0.95 + yCm * unitsPerCm;
  };
  const knee = -L.shin, hip = knee - L.thigh, shoulder = hip - L.torso;
  // Subject's left appears on the image right.
  for (const [S, sx] of [['LEFT', 1], ['RIGHT', -1]]) {
    put(LM[`${S}_ANKLE`], sx * L.hips / 2, 0);
    put(LM[`${S}_HEEL`], sx * L.hips / 2, 5);
    put(LM[`${S}_FOOT_INDEX`], sx * (L.hips / 2 + 3), 7);
    put(LM[`${S}_KNEE`], sx * L.hips / 2, knee);
    put(LM[`${S}_HIP`], sx * L.hips / 2, hip);
    put(LM[`${S}_SHOULDER`], sx * L.shoulders / 2, shoulder);
    const ex = L.shoulders / 2 + L.upperArm * Math.sin(rad(armDeg)), ey = shoulder + L.upperArm * Math.cos(rad(armDeg));
    put(LM[`${S}_ELBOW`], sx * ex, ey);
    put(LM[`${S}_WRIST`], sx * (ex + L.forearm * Math.sin(rad(armDeg))), ey + L.forearm * Math.cos(rad(armDeg)));
    put(LM[`${S}_EYE`], sx * 3, -0.897 * HEIGHT);
  }
  return lms;
}

for (const [name, aspect] of [['landscape', 16 / 9], ['portrait', 9 / 16]]) {
  test(`scan recovers known lengths from a ${name} camera`, () => {
    const lms = standing({ aspect });
    assert.equal(checkScanPose(lms, aspect), null);
    const result = summariseScan(Array(5).fill(measureFrame(lms, aspect)), HEIGHT);
    for (const { key } of SEGMENTS) near(result[key], LENGTHS[key], 0.1);
  });
}

test('scan is not thrown off by a few bad frames', () => {
  const aspect = 16 / 9;
  const good = measureFrame(standing({ aspect }), aspect);
  const bad  = { ...good, thigh: good.thigh * 2, eyeToAnkle: good.eyeToAnkle * 0.5 };
  near(summariseScan([good, good, good, bad, good], HEIGHT).thigh, LENGTHS.thigh, 0.1);
});

test('scan pose guidance catches unusable stances', () => {
  const aspect = 16 / 9;
  const hidden = standing({ aspect });
  hidden[LM.LEFT_ANKLE].visibility = 0.1;
  assert.match(checkScanPose(hidden, aspect), /whole body/);
  assert.match(checkScanPose(standing({ aspect, armDeg: 0 }), aspect), /away from your body/);
  assert.match(checkScanPose(standing({ aspect, unitsPerCm: 0.002 }), aspect), /closer/);
  const bent = standing({ aspect });
  bent[LM.LEFT_KNEE].x += 0.08;
  assert.match(checkScanPose(bent, aspect), /legs straight/);
});

test('average proportions add up to about the entered height', () => {
  near(impliedHeight(defaultLengths(HEIGHT), HEIGHT), HEIGHT, 1);
});

test('edits are kept within a realistic range', () => {
  assert.equal(clampLength('thigh', 45, HEIGHT), 45);
  assert.ok(clampLength('thigh', 500, HEIGHT) < 80);
  assert.ok(clampLength('thigh', 1, HEIGHT) > 20);
});

test('lean allowance only loosens, only for builds that need it, and is capped', () => {
  const avg = defaultLengths(HEIGHT);
  near(leanAllowance(avg), 0, 1e-6);
  assert.equal(leanAllowance({ ...avg, thigh: avg.thigh * 0.85 }), 0);
  const longThigh = leanAllowance({ ...avg, thigh: avg.thigh * 1.05 });
  assert.ok(longThigh > 0 && longThigh < 8);
  assert.equal(leanAllowance({ ...avg, thigh: avg.thigh * 1.5 }), 8);
});

test('lean allowance changes the squat grade but not the split squat', () => {
  const run = (screen, allowance) =>
    detectCompensations({ trunkLeanDegrees: 47 }, 'lateral', DEFAULT_THRESHOLDS, screen, 'left', allowance).worstSeverity;
  assert.equal(run('squat', 0), 'mild');
  assert.equal(run('squat', 5), 'none');
  assert.equal(run('lunge', 0), run('lunge', 5));
});

function scaled(aspect, side = null) {
  const scale = createBodyScale(LENGTHS);
  let last;
  for (let i = 0; i < 12; i++) last = scale.update(standing({ aspect }), aspect, side);
  return { scale, last };
}

test('body scale converts saved lengths to image units', () => {
  for (const aspect of [16 / 9, 9 / 16]) {
    const { last } = scaled(aspect);
    near(last.body.shinY, LENGTHS.shin * 0.0045, 0.001);
    near(last.body.hipWidthX, (LENGTHS.hips * 0.0045) / aspect, 0.001);
  }
});

test('no scale until the person has stood upright', () => {
  const aspect = 16 / 9;
  const r = createBodyScale(LENGTHS).update(standing({ aspect }), aspect);
  assert.deepEqual(r, { plausible: true, body: null });
});

test('stretched frames are skipped, but a lasting change resets the scale', () => {
  const aspect = 16 / 9;
  const { scale } = scaled(aspect);
  const glitch = standing({ aspect });
  for (const i of [LM.LEFT_KNEE, LM.RIGHT_KNEE]) glitch[i].x += 0.35;
  assert.equal(scale.update(glitch, aspect).plausible, false);
  assert.equal(scale.update(standing({ aspect }), aspect).plausible, true);
  let r;
  for (let i = 0; i < 16; i++) r = scale.update(glitch, aspect);
  assert.deepEqual(r, { plausible: true, body: null });
});

test('heel rise no longer grows just because the shin tips forward', () => {
  const aspect = 9 / 16;
  const { last } = scaled(aspect, 'left');
  // Same heel lift (6 cm) with a vertical shin and with one tipped 40 degrees.
  const pose = shinDeg => {
    const lms = standing({ aspect });
    const u = 0.0045, a = lms[LM.LEFT_ANKLE];
    lms[LM.LEFT_KNEE].x = a.x + (LENGTHS.shin * Math.sin(rad(shinDeg)) * u) / aspect;
    lms[LM.LEFT_KNEE].y = a.y - LENGTHS.shin * Math.cos(rad(shinDeg)) * u;
    lms[LM.LEFT_HEEL].y = lms[LM.LEFT_FOOT_INDEX].y - 6 * u;
    return lms;
  };
  const before = [0, 40].map(d => computeJointAngles(pose(d)).heelRiseLeft);
  const after  = [0, 40].map(d => computeJointAngles(pose(d), last.body).heelRiseLeft);
  assert.ok(before[1] > before[0] * 1.25);
  near(after[0], after[1], 1e-9);
  near(after[0], 6 / LENGTHS.shin, 0.005);
});
