/** A person who moves exactly like a demo, as the camera would see them. So a demo and its camera checks can't disagree. */
import { LM } from '../../static/analysis/joint_angles.js';
import { widthsOf } from '../../static/demos/turn.js';
import { createCoach } from '../../static/exercises/coach.js';
import { DEFAULT_THRESHOLDS as limits } from '../../static/analysis/thresholds.js';

const mix = (a, b, k) => a + (b - a) * k, LIMBS = ['nearArm', 'farArm', 'nearLeg', 'farLeg'], SCALE = 0.0042;
/** The joints at a moment, in centimetres: [forward, up, to the person's right]. */
function bodyAt({ poses, wide = {} }, place) {
  const i = Math.floor(place) % poses.length, j = (i + 1) % poses.length, k = place % 1, widths = n => widthsOf(Array.isArray(wide) ? wide[n] : wide);
  const [a, b] = [poses[i], poses[j]], [wa, wb] = [widths(i), widths(j)], blend = (p, q) => p.map((v, n) => mix(v, q[n], k));
  return { head: [...blend(a.head, b.head), 0], trunk: a.trunk.map((p, n) => blend(p, b.trunk[n])), ...Object.fromEntries(LIMBS.map(l => [l, a[l].map((p, n) => [...blend(p, b[l][n]), mix(wa[l][n], wb[l][n], k)])])) };
}
/** Demos drawn facing the viewer: what was across the picture is the person's own left and right. */
function facingBody(demo, place) {
  const lines = demo.poses[0].farArm.length ? p => p : p => { const half = (l, s) => { const m = l.length / 2, part = s ? l.slice(m) : l.slice(0, m).reverse(); return part.slice(l.length > 8 ? -4 : -3); }; return { ...p, nearArm: half(p.nearArm, 0).slice(-3), farArm: half(p.nearArm, 1).slice(-3), nearLeg: half(p.nearLeg, 0).slice(-4), farLeg: half(p.nearLeg, 1).slice(-4) }; };
  const b = bodyAt({ poses: demo.poses.map(lines) }, place), turn = ([x, y]) => [0, y, -x];
  // Lying on one side, the shoulders and hips are above each other, which a drawing from the side leaves out
  if (Math.abs(b.nearArm[0][0] - b.farArm[0][0]) < 1) { b.nearArm[0][1] -= 20; b.farArm[0][1] += 6; b.nearLeg[0][1] -= 8; }
  return { head: turn(b.head), ...Object.fromEntries(LIMBS.map(l => [l, b[l].map(turn)])) };
}
/** change: moves joints to make a mistake, given them by name. side: the working side, which the demo draws nearest. */
export function landmarksAt(demo, view, side, place, change = null) {
  const b = demo.wide || view === 'lateral' ? bodyAt(demo, place) : facingBody(demo, place), S = side.toUpperCase(), O = side === 'left' ? 'RIGHT' : 'LEFT', joints = {};
  for (const [limb, s] of [['near', S], ['far', O]]) {
    const [shoulder, elbow, wrist] = b[`${limb}Arm`], [hip, knee, ankle, toe] = b[`${limb}Leg`], u = [toe[0] - ankle[0], toe[1] - ankle[1]], d = Math.hypot(...u) || 1;
    Object.assign(joints, { [`${s}_SHOULDER`]: shoulder, [`${s}_ELBOW`]: elbow, [`${s}_WRIST`]: wrist, [`${s}_HIP`]: hip, [`${s}_KNEE`]: knee, [`${s}_ANKLE`]: ankle, [`${s}_FOOT_INDEX`]: toe,
      // The heel is behind the ankle and as low as the toes, unless the foot is tipped
      [`${s}_HEEL`]: [ankle[0] - u[0] / d * 4 - u[1] / d * 4 * Math.sign(u[0] || 1) * 0.3, ankle[1] + (u[1] / d > 0.5 ? 2 : 5), ankle[2]], [`${s}_EAR`]: [b.head[0], b.head[1], b.head[2] + (limb === 'near' ? 7 : -7)] });
  }
  const neck = b.trunk?.at(-1) ?? [b.head[0], b.head[1] + 20], tall = Math.hypot(b.head[0] - neck[0], b.head[1] - neck[1]) || 1;
  joints.NOSE = [b.head[0] - (b.head[1] - neck[1]) / tall * 9, b.head[1] + (b.head[0] - neck[0]) / tall * 9, 0];
  change?.(joints, { S, O });
  const l = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 0.95 })), turn = side === 'left' ? -1 : 1;
  for (const [name, [x, y, z]] of Object.entries(joints)) l[LM[name]] = view === 'lateral'
    ? { x: 0.6 + x * turn * SCALE, y: 0.93 + y * SCALE, z: -z * SCALE, visibility: 0.95 }
    : { x: 0.6 - z * turn * SCALE, y: 0.93 + y * SCALE, z: -x * SCALE, visibility: 0.95 };
  return l;
}
/** The moment of a demo to begin a set at: the start position. Demos made with sweep() have it sixth. */
export const startOf = exercise => { const n = exercise.guide.demo.poses.length; return n === 8 && exercise.dose.reps ? 5 : 0; };

/** One set that follows the demo. @returns {{count, faults, held, said, stuck}} */
export function follow(exercise, view, { side = 'left', change = null, seconds = exercise.guide.demo.seconds, start = startOf(exercise), reps = 4, ...how } = {}) {
  const ex = { ...exercise, dose: { ...exercise.dose, ...(exercise.dose.reps ? { reps } : {}) } }, { demo } = ex.guide, n = demo.poses.length, twice = n === 2;
  const coach = createCoach(ex, { view, side: ex.dose.each_side ? side : null, limits, ...how }), said = [];
  let from = null, last = null, much = 1;
  for (let t = 0; t < 90000; t += 40) {
    let place = start;
    if (from !== null) {
      const p = (Math.max(0, t - from) / 1000 / seconds) % 1;
      much = ex.dose.reps ? (1 - Math.cos(p * 2 * Math.PI)) / 2 : 1; // mistakes grow towards the far end of a rep
      place = twice ? (1 - Math.cos(p * 2 * Math.PI)) / 2 * 0.999 : start + p * n;
    }
    const s = coach.update(landmarksAt(demo, view, side, place, from === null || !change ? null : (joints, who) => change(joints, who, much)), t, 1.2);
    last = s;
    if (s.say) said.push(s.say);
    if (s.phase === 'work' && from === null) from = t + 300;
    if (from !== null && t < from) continue;
    if (s.phase === 'done') break;
  }
  const r = coach.finish();
  return { count: r.reps?.length ?? null, faults: r.faults, held: r.held, said, stuck: from === null ? last.message : null, depth: r.reps?.map(x => x.depth), result: r };
}
/** The length of each bone of the arms and legs, in space. */
export const boneLengths = (demo, place) => { const b = bodyAt(demo, place); return LIMBS.flatMap(l => b[l].slice(1, 3).map((p, i) => Math.hypot(...p.map((v, n) => v - b[l][i][n])))); };
