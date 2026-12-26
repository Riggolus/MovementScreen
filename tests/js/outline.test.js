import test from 'node:test';
import assert from 'node:assert/strict';
import { measureBack, summarise, verdict } from '../../static/spine/outline.js';
import { LM } from '../../static/analysis/joint_angles.js';

const W = 480, H = 640, TORSO = 180;
/**
 * A side-on person whose back is a known arc. `bend` is the arc's angle from
 * hip to shoulder in degrees, `lean` the tilt of the torso.
 */
function person({ bend = 0, lean = 0, facing = 1, wide = 0, arm = 'front', blank = false, feet = true } = {}) {
  const a = lean * Math.PI / 180, up = { x: Math.sin(a) * facing, y: -Math.cos(a) }, back = { x: up.y * facing, y: -up.x * facing };
  const hip = { x: 240, y: 380 }, k = (bend * Math.PI) / 180;
  const depth = u => 0.2 + (k / 2) * u * (1 - u); // slope falls by k from hip to shoulder
  const data = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const dx = x - hip.x, dy = y - hip.y;
    const u = (dx * up.x + dy * up.y) / TORSO, d = (dx * back.x + dy * back.y) / TORSO;
    if (u > -0.2 && u < 1.2 && d > -0.2) data[y * W + x] = Math.min(1, Math.max(0, (depth(u) - d) * TORSO + 0.5));
  }
  const at = (u, d) => ({ x: (hip.x + (up.x * u + back.x * d) * TORSO) / W, y: (hip.y + (up.y * u + back.y * d) * TORSO) / H });
  const lms = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5 }));
  lms[LM.LEFT_HIP] = lms[LM.RIGHT_HIP] = at(0, 0);
  lms[LM.LEFT_SHOULDER] = at(1, wide / 2); lms[LM.RIGHT_SHOULDER] = at(1, -wide / 2);
  for (const j of [LM.LEFT_ELBOW, LM.RIGHT_ELBOW, LM.LEFT_WRIST, LM.RIGHT_WRIST]) lms[j] = at(0.5, arm === 'front' ? -0.4 : 0.2);
  for (const s of ['LEFT', 'RIGHT']) {
    lms[LM[`${s}_HEEL`]] = { x: 0.5, y: 0.95 };
    lms[LM[`${s}_FOOT_INDEX`]] = { x: 0.5 + 0.08 * facing * Number(feet), y: 0.95 };
  }
  lms[LM.NOSE] = { x: 0.5 + 0.05 * facing, y: 0.2 };
  if (blank) data.fill(0);
  return measureBack({ data, width: W, height: H }, lms);
}
const near = (a, b, by) => assert.ok(Math.abs(a - b) <= by, `${a} is not within ${by} of ${b}`);

test('measures a known curve, whichever way the person faces or leans', () => {
  // The outline is compared over 0.25–0.85 of the back, so it sees 60% of the bend
  for (const facing of [1, -1]) for (const lean of [0, 45, 80]) {
    near(person({ bend: 50, lean, facing }).curve.total, 30, 2);
    near(person({ bend: 0, lean, facing }).curve.total, 0, 1);
    near(person({ lean, facing }).lean, lean, 0.5);
  }
  for (const facing of [1, -1]) near(person({ bend: 50, facing, feet: false }).curve.total, 30, 2);
  // Kneeling, the toes point backwards
  for (const facing of [1, -1]) near(person({ bend: 50, lean: 85, facing, feet: -1 }).curve.total, 30, 2);
  assert.ok(person({ bend: -30 }).curve.total < -15, 'hollow is negative');
});

test('says why a frame cannot be measured', () => {
  assert.equal(person({ wide: 0.8 }).reason, 'notSide');
  assert.equal(person({ arm: 'back' }).reason, 'arm');
  assert.equal(measureBack({ data: new Float32Array(W * H), width: W, height: H }, null).reason, 'noBody');
  assert.equal(person({ blank: true }).reason, 'blank');
  assert.match(summarise(Array(10).fill({ reason: 'arm' }), true).problem, /arm was in front/);
});

test('only the held position counts, and flat and rounded are told apart', () => {
  const clip = bend => summarise([0, 15, 30, 45, 60, 60, 60, 61, 60, 59, 60].map(lean => person({ bend: lean < 55 ? 0 : bend, lean })), false);
  const flat = clip(0), round = clip(50);
  near(round.lean, 60, 1);
  assert.equal(round.used, 7);
  assert.equal(verdict(flat, round).level, 'yes');
  assert.equal(verdict(flat, flat).level, 'no');
});
