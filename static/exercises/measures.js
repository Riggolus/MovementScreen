/**
 * measures.js
 * Everything an exercise file can ask the camera to measure. A new exercise only
 * needs new code when it needs something that isn't here.
 *
 * read(frame) returns a number, or null when it can't be seen.
 * frame: { landmarks (from toSquare), t, side ('left' | 'right', nearest the camera), angles, posture }
 */
import { computeJointAngles } from '../analysis/joint_angles.js';
import { createHipDrop } from '../analysis/depth.js';
import { postureOf } from '../spine/back_tests.js';

const FRONT = ['anterior'], SIDE = ['lateral'];
const simple = (views, read) => ({ views, create: () => read });
const fromPosture = pick => simple(SIDE, f => (f.posture ? pick(f.posture) : null));

export const MEASURES = {
  /** How far the hips have come down, as a share of standing hip height */
  hip_drop:   { views: FRONT, create: () => { const drop = createHipDrop(['LEFT', 'RIGHT']); return f => drop(f.landmarks, f.t); } },
  /** The knee that moves inward more, in hip widths */
  knee_cave:  simple(FRONT, ({ angles: a }) => {
    const seen = [a.leftKneeFrontalAngle, a.rightKneeFrontalAngle].filter(v => v != null);
    return seen.length ? Math.max(...seen) : null;
  }),
  /** Degrees away from a straight leg */
  knee_bend:  fromPosture(p => 180 - p.knee),
  /** Degrees away from a straight line at the hip */
  hip_bend:   fromPosture(p => 180 - p.hip),
  /** 0 upright, 90 level with the floor */
  trunk_lean: fromPosture(p => p.lean),
  /** Hips below (+) or above (-) the line from shoulders to ankles, in degrees */
  hip_sag:    fromPosture(p => p.sag),
  /** How far the arm reaches below the shoulder, in torso lengths */
  arm_drop:   fromPosture(p => p.armDrop),
  heel_rise:  simple(SIDE, f => (f.side === 'right' ? f.angles.heelRiseRight : f.angles.heelRiseLeft) ?? null),
};

/** One reader per measure, so those that remember earlier frames are fed every frame. */
export function createReader(names) {
  const readers = [...new Set(names)].map(name => [name, MEASURES[name].create()]);
  return (landmarks, t, side) => {
    const frame = { landmarks, t, side, angles: computeJointAngles(landmarks), posture: postureOf(landmarks, 1, side) };
    return Object.fromEntries(readers.map(([name, read]) => [name, read(frame)]));
  };
}
