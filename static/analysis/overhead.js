/**
 * overhead.js
 * Measuring and rating the overhead reach.
 *
 * How high an arm goes can only be read from the side: from the front, an arm
 * raised forwards looks fully up as soon as it passes the shoulder. Side views
 * therefore rate the near arm and what the trunk does to help it, and the front
 * view only rates evenness and sway. Everything is read at the top of each rep.
 */
import { LM } from './joint_angles.js';

const DEGREES = 180 / Math.PI;
const vis = l => l.visibility > 0.5;

// ── Limits ────────────────────────────────────────────────
/**
 * Active shoulder flexion, standing, in 2404 people without shoulder trouble:
 * mean minus 1, 2 and 3 SD. Both sexes and arms pooled from table 1 of Gill et
 * al. 2020, https://pmc.ncbi.nlm.nih.gov/articles/PMC7549223/
 */
const REACH = {
  'Under 18': [154, 141, 129], '18–29': [154, 141, 129], '30–39': [149, 133, 117],
  '40–49': [148, 135, 121], '50–59': [143, 127, 111], '60+': [122, 98, 74],
};
const REACH_ANY_AGE = [141, 122, 103];
export const REACH_SOURCE = { text: 'Gill 2020', url: 'https://pmc.ncbi.nlm.nih.gov/articles/PMC7549223/' };

/** Cutoffs that depend on the person, to merge into the other thresholds. */
export function reachThresholds(profile) {
  const [mild, moderate, severe] = REACH[profile?.ageRange] ?? REACH_ANY_AGE;
  return { shoulder_reach_mild: mild, shoulder_reach_moderate: moderate, shoulder_reach_severe: severe };
}

// ── Measuring a frame ─────────────────────────────────────
const RAISED = 0.15; // elbow this close to shoulder height, in torso lengths: about 75 degrees

/**
 * @param {Array} landmarks - with x and y on the same scale
 * @param {{angle: string, lateralSide: string}} view
 * @returns {{raised: boolean, height: number, reachDegrees?, trunkForwardDegrees?, elbowBendDegrees?}|null}
 *   height is how far the elbow is above the shoulder in torso lengths.
 *   Angles are side views only. Reach is measured from the trunk, so leaning
 *   back doesn't add to it. Trunk is positive forwards, negative backwards.
 */
export function measureReach(landmarks, { angle, lateralSide }) {
  const arm = side => {
    const [shoulder, hip, elbow, wrist] = ['SHOULDER', 'HIP', 'ELBOW', 'WRIST'].map(n => landmarks[LM[`${side}_${n}`]]);
    if (![shoulder, hip, elbow].every(vis)) return null;
    const torso = Math.hypot(shoulder.x - hip.x, shoulder.y - hip.y) || 1;
    return { shoulder, hip, elbow, wrist, height: (shoulder.y - elbow.y) / torso };
  };
  if (angle !== 'lateral') {
    const arms = ['LEFT', 'RIGHT'].map(arm).filter(Boolean);
    if (arms.length === 0) return null;
    const height = Math.max(...arms.map(a => a.height));
    return { raised: height > -RAISED, height };
  }
  const near = arm(lateralSide === 'right' ? 'RIGHT' : 'LEFT');
  if (!near) return null;
  const { shoulder, hip, elbow, wrist, height } = near;
  const forwards = lateralSide === 'right' ? 1 : -1; // which way they face in the picture
  const down = [hip.x - shoulder.x, hip.y - shoulder.y], upper = [elbow.x - shoulder.x, elbow.y - shoulder.y];
  const turn = (a, b) => Math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1]) * DEGREES;
  const reach = -turn(down, upper) * forwards;
  return {
    raised: height > -RAISED, height,
    reachDegrees: reach < -90 ? reach + 360 : reach, // past straight up is more than 180, not negative
    trunkForwardDegrees: Math.atan2((shoulder.x - hip.x) * forwards, hip.y - shoulder.y) * DEGREES,
    ...(vis(wrist) && { elbowBendDegrees: Math.abs(turn(upper, [wrist.x - elbow.x, wrist.y - elbow.y])) }),
  };
}

const TOP_DEGREES = 5, TOP_HEIGHT = 0.03, MIN_TOP = 3;

/** The frames at the top of a reach. The way up and down says nothing about range. */
export function topOfReach(frames) {
  const known = frames.filter(f => f.angles.reachHeight != null);
  if (known.length === 0) return frames;
  const side = known.some(f => f.angles.reachDegrees != null);
  const of = f => (side ? f.angles.reachDegrees : f.angles.reachHeight) ?? -Infinity;
  const sorted = [...known].sort((a, b) => of(b) - of(a));
  // The third highest, so one stray frame can't set the top
  const top = of(sorted[Math.min(sorted.length, MIN_TOP) - 1]) - (side ? TOP_DEGREES : TOP_HEIGHT);
  return known.filter(f => of(f) >= top);
}

// ── Rating ────────────────────────────────────────────────
const UNEVEN = [15, 25, 35];
/**
 * Compare the arms, each filmed from its own side. Healthy arms differ by a
 * degree or two on average (Gill 2020), but tracking can be out by several, so
 * the limits are wide. They are this app's own choice.
 */
export function unevenReach(left, right) {
  if (!Number.isFinite(left) || !Number.isFinite(right)) return null;
  const gap = Math.abs(left - right), level = UNEVEN.filter(l => gap >= l).length;
  if (level === 0) return null;
  const low = left < right ? 'left' : 'right';
  return {
    name: 'Shoulder Reach Uneven', severity: ['mild', 'moderate', 'severe'][level - 1],
    description: `your ${low} arm reached ${Math.round(Math.min(left, right))}° and the other ${Math.round(Math.max(left, right))}°`,
    metric_value: Math.round(gap * 10) / 10, metric_label: 'difference between arms (deg)', limit: UNEVEN[0], limit_is_minimum: false,
    confidence: { level: gap < UNEVEN[0] + 5 ? 'low' : 'medium', reasons: ['each arm was filmed separately', ...(gap < UNEVEN[0] + 5 ? ['it is close to the limit'] : [])] },
  };
}
