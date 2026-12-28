/**
 * measures.js
 * Everything an exercise file can ask the camera to measure. A new exercise only
 * needs new code when it needs something that isn't here.
 *
 * read(frame) returns a number, or null when it can't be seen.
 * frame: { landmarks (from toSquare), t, side ('left' | 'right', nearest the camera), angles, posture, back }
 * back is from measureBack(), on the frames where the outline was read
 */
import { computeJointAngles, LM } from '../analysis/joint_angles.js';
import { createHipDrop } from '../analysis/depth.js';
import { postureOf } from '../spine/back_tests.js';

const FRONT = ['anterior'], SIDE = ['lateral'];
const simple = (views, read) => ({ views, create: () => read });
const fromPosture = pick => simple(SIDE, f => (f.posture ? pick(f.posture) : null));

const DEG = 180 / Math.PI, STANDING = 0.05, KEEP = 90;
const median = v => [...v].sort((a, b) => a - b)[v.length >> 1];

/** Compared with how the same person stands, as few people (or phones) are perfectly level. */
const sinceStanding = pick => ({
  views: FRONT,
  create: () => {
    const drop = createHipDrop(['LEFT', 'RIGHT']), standing = [];
    return f => {
      const v = pick(f), d = drop(f.landmarks, f.t);
      if (v == null) return null;
      if (d === null || d < STANDING) { standing.push(v); if (standing.length > KEEP) standing.shift(); }
      return standing.length ? v - median(standing) : null;
    };
  },
});
const middle = (l, joint) => ['x', 'y'].map(k => (l[LM[`LEFT_${joint}`]][k] + l[LM[`RIGHT_${joint}`]][k]) / 2);
function sideLean({ landmarks: l }) {
  if (!['LEFT_SHOULDER', 'RIGHT_SHOULDER', 'LEFT_HIP', 'RIGHT_HIP'].every(n => l[LM[n]].visibility > 0.5)) return null;
  const [sx, sy] = middle(l, 'SHOULDER'), [hx, hy] = middle(l, 'HIP');
  return Math.atan2(sx - hx, hy - sy) * DEG;
}

/** How much the bend of the back has changed since the first seconds. Needs a few clear looks, so clothing or an arm in the way reads as nothing. */
const FIRST_MS = 3000, MIN_FIRST = 8, RECENT_MS = 1000, MIN_RECENT = 4, HOLD_VALUE_MS = 500;
const backChange = {
  views: SIDE,
  create: () => {
    const first = [];
    let recent = [], start = null, value = null, at = -Infinity;
    return ({ back, t }) => {
      const v = back?.curve?.total;
      if (v != null) {
        start ??= t;
        if (t - start <= FIRST_MS) first.push(v);
        recent = [...recent.filter(r => r.t > t - RECENT_MS), { t, v }];
        if (t - start > FIRST_MS && first.length >= MIN_FIRST && recent.length >= MIN_RECENT) { value = median(recent.map(r => r.v)) - median(first); at = t; }
      }
      return t - at <= HOLD_VALUE_MS ? value : null;
    };
  },
};

/** One leg from the side, for kneeling. `forward` is the way the person faces. */
const legFrom = pick => simple(SIDE, ({ landmarks, side, posture }) => {
  if (!posture) return null;
  const at = (s, joint) => landmarks[LM[`${s}_${joint}`]], near = side === 'right' ? 'RIGHT' : 'LEFT', far = near === 'LEFT' ? 'RIGHT' : 'LEFT';
  const torso = Math.hypot(at(near, 'SHOULDER').x - at(near, 'HIP').x, at(near, 'SHOULDER').y - at(near, 'HIP').y);
  return pick({ at, near, far, torso, forward: Math.sign(at(near, 'KNEE').x - at(near, 'ANKLE').x) || 1 });
});

export const MEASURES = {
  /** How far the hips have come down, as a share of standing hip height */
  hip_drop:   { views: FRONT, create: () => { const drop = createHipDrop(['LEFT', 'RIGHT']); return f => drop(f.landmarks, f.t); } },
  /** How far a knee has moved inward, in hip widths: the left, the right, or whichever moved less */
  knee_cave_left:  simple(FRONT, f => f.angles.leftKneeFrontalAngle),
  knee_cave_right: simple(FRONT, f => f.angles.rightKneeFrontalAngle),
  knee_cave_both:  simple(FRONT, ({ angles: a }) => (a.leftKneeFrontalAngle == null || a.rightKneeFrontalAngle == null ? null : Math.min(a.leftKneeFrontalAngle, a.rightKneeFrontalAngle))),
  /** Hips moved to the person's left (+) or right (-) over their feet, in hip widths */
  hip_shift:  sinceStanding(f => f.angles.hipLateralShift),
  /** Shoulders leaning to the person's left (+) or right (-), in degrees */
  side_lean:  sinceStanding(sideLean),
  /** Degrees away from a straight leg */
  knee_bend:  fromPosture(p => (p.knee === null ? null : 180 - p.knee)),
  /** Degrees away from a straight line at the hip */
  hip_bend:   fromPosture(p => 180 - p.hip),
  /** 0 upright, 90 level with the floor */
  trunk_lean: fromPosture(p => p.lean),
  /** Hips below (+) or above (-) the line from shoulders to ankles, in degrees */
  hip_sag:    fromPosture(p => p.sag),
  /** How far the arm reaches below the shoulder, in torso lengths */
  arm_drop:   fromPosture(p => p.armDrop),
  /** The same for the elbow alone. About 0 lying down, even when the hands reach towards the camera, and over 0.5 in a plank */
  elbow_drop: fromPosture(p => p.elbowDrop),
  /** How far the back has rounded (+) or sunk (-) since the hold began, in degrees */
  back_change: backChange,
  /** Height of the nearer knee, and the further one, above its ankle, in torso lengths. Near 0 is kneeling */
  knee_height:       legFrom(({ at, near, torso }) => (at(near, 'ANKLE').y - at(near, 'KNEE').y) / torso),
  front_knee_height: legFrom(({ at, far, torso }) => (at(far, 'ANKLE').visibility > 0.5 && at(far, 'KNEE').visibility > 0.5 ? (at(far, 'ANKLE').y - at(far, 'KNEE').y) / torso : null)),
  /** How far the hips are in front of the kneeling knee, in degrees of the thigh from upright */
  thigh_forward:     legFrom(({ at, near, forward }) => Math.atan2((at(near, 'HIP').x - at(near, 'KNEE').x) * forward, at(near, 'KNEE').y - at(near, 'HIP').y) * DEG),
  /** Chest in front of (+) or behind (-) the hips, in degrees */
  trunk_forward:     legFrom(({ at, near, forward }) => Math.atan2((at(near, 'SHOULDER').x - at(near, 'HIP').x) * forward, at(near, 'HIP').y - at(near, 'SHOULDER').y) * DEG),
  heel_rise:  simple(SIDE, f => (f.side === 'right' ? f.angles.heelRiseRight : f.angles.heelRiseLeft) ?? null),
};

/** One reader per measure, so those that remember earlier frames are fed every frame. */
export function createReader(names, feetOptional = false) {
  const readers = [...new Set(names)].map(name => [name, MEASURES[name].create()]);
  return (landmarks, t, side, back = null) => {
    const frame = { landmarks, t, side, back, angles: computeJointAngles(landmarks), posture: postureOf(landmarks, 1, side, feetOptional) };
    return Object.fromEntries(readers.map(([name, read]) => [name, read(frame)]));
  };
}
