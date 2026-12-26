import test from 'node:test';
import assert from 'node:assert/strict';
import { toSquare } from '../../static/analysis/geometry.js';
import { LM, computeJointAngles } from '../../static/analysis/joint_angles.js';
import { acceptFrameSquat } from '../../static/analysis/screens.js';

const near = (a, b, tol = 1e-6) => assert.ok(Math.abs(a - b) <= tol, `${a} not within ${tol} of ${b}`);
const rad = d => (d * Math.PI) / 180;

/** Side-on squat with known true angles, as MediaPipe reports it at this aspect ratio. */
function squat(aspect, { lean, shin, thigh }) {
  const lms = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, visibility: 1 }));
  const ankle = [0, 0.9];
  const knee  = [ankle[0] + 0.2 * Math.sin(rad(shin)),  ankle[1] - 0.2 * Math.cos(rad(shin))];
  const hip   = [knee[0]  - 0.2 * Math.sin(rad(thigh)), knee[1]  - 0.2 * Math.cos(rad(thigh))];
  const sh    = [hip[0]   + 0.25 * Math.sin(rad(lean)), hip[1]   - 0.25 * Math.cos(rad(lean))];
  const ear   = [sh[0] + 0.03, sh[1] - 0.08];
  for (const S of ['LEFT', 'RIGHT']) {
    for (const [j, p] of [['ANKLE', ankle], ['KNEE', knee], ['HIP', hip], ['SHOULDER', sh], ['EAR', ear]]) {
      lms[LM[`${S}_${j}`]] = { x: 0.5 + p[0] / aspect, y: p[1], visibility: 1 };
    }
  }
  return lms;
}

for (const [name, aspect] of [['portrait', 9 / 16], ['landscape', 16 / 9], ['4:3', 4 / 3]]) {
  test(`angles are true in ${name} video`, () => {
    const a = computeJointAngles(toSquare(squat(aspect, { lean: 35, shin: 30, thigh: 80 }), aspect));
    near(a.trunkLeanDegrees, 35);
    near(a.tibialAngleLeft, 30);
    near(a.leftKneeFlexion, 180 - 30 - 80);
    near(a.headForwardOffset, 0.03 / 0.25);
  });
  test(`squat depth gate gives the same answer in ${name} video`, () => {
    const at = pose => acceptFrameSquat(toSquare(squat(aspect, pose), aspect), 'lateral', 'left').accepted;
    assert.equal(at({ lean: 35, shin: 30, thigh: 80 }), true);  // knee at 70 degrees
    assert.equal(at({ lean: 10, shin: 15, thigh: 35 }), false); // knee at 130 degrees
  });
}
