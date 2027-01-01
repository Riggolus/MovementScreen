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
import { postureOf, LOOSE } from '../spine/back_tests.js';

const FRONT = ['anterior'], SIDE = ['lateral'];
const simple = (views, read) => ({ views, create: () => read });
const fromPosture = pick => simple(SIDE, f => (f.posture ? pick(f.posture) : null));

const DEG = 180 / Math.PI, STANDING = 0.05, KEEP = 90;
const median = v => [...v].sort((a, b) => a - b)[v.length >> 1];

/** Compared with how the same person stands, as few people (or phones) are perfectly level. */
const sinceStanding = pick => ({
  views: FRONT,
  create: () => {
    // In a split stance the back foot is often hidden, so one foot is enough
    const drops = [['LEFT', 'RIGHT'], ['LEFT'], ['RIGHT']].map(createHipDrop), standing = [];
    return f => {
      const v = pick(f), d = drops.map(drop => drop(f.landmarks, f.t)).find(x => x !== null) ?? null;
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

/** Lying on one side: how far the shoulders, hips and feet are from what a side plank needs. */
const sidePlank = pick => simple(FRONT, ({ landmarks: l }) => {
  const at = n => l[LM[n]], ok = n => at(n).visibility > LOOSE;
  if (!['LEFT_SHOULDER', 'RIGHT_SHOULDER', 'LEFT_HIP', 'RIGHT_HIP', 'LEFT_KNEE', 'RIGHT_KNEE'].every(ok)) return null;
  const feet = ok('LEFT_ANKLE') && ok('RIGHT_ANKLE') ? 'ANKLE' : 'KNEE';
  const [[sx, sy], [hx, hy], [fx, fy]] = [middle(l, 'SHOULDER'), middle(l, 'HIP'), middle(l, feet)];
  return pick({ at, sx, sy, hx, hy, fx, fy, torso: Math.hypot(sx - hx, sy - hy) });
});
function lineSag({ sx, sy, hx, hy, fx, fy }) {
  const turn = Math.abs(Math.atan2(sy - hy, sx - hx) - Math.atan2(fy - hy, fx - hx)) * DEG, bend = 180 - (turn > 180 ? 360 - turn : turn);
  return hy > sy + ((fy - sy) * (hx - sx)) / (fx - sx || 1e-6) ? bend : -bend;
}

/** Which foot is in front in a split stance, in torso lengths from the side. */
const footAheadSide = s => simple(SIDE, ({ landmarks: l, posture }) => {
  if (!posture) return null;
  const x = n => l[LM[n]].x, toes = x('LEFT_FOOT_INDEX') + x('RIGHT_FOOT_INDEX') - x('LEFT_HEEL') - x('RIGHT_HEEL');
  const torso = Math.hypot(...['x', 'y'].map((_, i) => middle(l, 'SHOULDER')[i] - middle(l, 'HIP')[i]));
  return ((x('LEFT_ANKLE') - x('RIGHT_ANKLE')) * Math.sign(toes || 1) * (s === 'left' ? 1 : -1)) / torso;
});
/** How far a knee is inside its own foot, in torso lengths. For lunges: with the thigh pointing at the phone, a line from hip to foot says little. */
const kneeInside = s => simple(FRONT, ({ landmarks: l }) => {
  const S = s.toUpperCase(), knee = l[LM[`${S}_KNEE`]], ankle = l[LM[`${S}_ANKLE`]];
  if (knee.visibility < LOOSE || ankle.visibility < LOOSE) return null;
  const [[sx, sy], [hx, hy]] = [middle(l, 'SHOULDER'), middle(l, 'HIP')], outward = Math.sign(l[LM[`${S}_HIP`]].x - hx);
  return ((ankle.x - knee.x) * outward) / Math.hypot(sx - hx, sy - hy);
});
/** How far a knee is outside its own toes, in torso lengths. Toes, as a foot turned out takes the knee with it. */
const kneeOutside = s => simple(FRONT, ({ landmarks: l }) => {
  const S = s.toUpperCase(), [knee, ankle, toes] = ['KNEE', 'ANKLE', 'FOOT_INDEX'].map(j => l[LM[`${S}_${j}`]]);
  if ([knee, ankle, toes].some(p => p.visibility < LOOSE)) return null;
  const [[sx, sy], [hx, hy]] = [middle(l, 'SHOULDER'), middle(l, 'HIP')], outward = Math.sign(l[LM[`${S}_HIP`]].x - hx);
  return (knee.x * outward - Math.max(ankle.x * outward, toes.x * outward)) / Math.hypot(sx - hx, sy - hy);
});
/** How high each hand is above its shoulder, in torso lengths. */
const hands = pick => simple(FRONT, ({ landmarks: l }) => {
  const all = ['LEFT', 'RIGHT'].map(s => [l[LM[`${s}_WRIST`]], l[LM[`${s}_SHOULDER`]]]);
  if (all.flat().some(p => p.visibility < LOOSE)) return null;
  const [[sx, sy], [hx, hy]] = [middle(l, 'SHOULDER'), middle(l, 'HIP')];
  return pick(...all.map(([wrist, shoulder]) => (shoulder.y - wrist.y) / Math.hypot(sx - hx, sy - hy)));
});
/** From the front the nearer foot is lower in the picture, in hip widths. */
const footAheadFront = s => simple(FRONT, ({ landmarks: l }) => {
  const y = n => l[LM[n]].y, wide = Math.abs(l[LM.LEFT_HIP].x - l[LM.RIGHT_HIP].x);
  return wide > 0.01 ? ((y('LEFT_ANKLE') - y('RIGHT_ANKLE')) * (s === 'left' ? 1 : -1)) / wide : null;
});

/** How much more upright the trunk is than while the arm hung down. */
const trunkRise = {
  views: SIDE,
  create: () => {
    const hanging = [];
    return ({ posture: p }) => {
      if (!p || p.elbowUp === null) return null;
      if (p.elbowUp < 0.25) { hanging.push(p.lean); if (hanging.length > KEEP) hanging.shift(); }
      return hanging.length ? median(hanging) - p.lean : null;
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

const angle = (a, b, c) => { const u = Math.atan2(a.y - b.y, a.x - b.x) - Math.atan2(c.y - b.y, c.x - b.x), d = Math.abs(u * DEG) % 360; return d > 180 ? 360 - d : d; };
/** The nearer arm and its side of the trunk, from the side. */
const armFrom = pick => simple(SIDE, ({ landmarks: l, side }) => {
  const at = n => l[LM[`${side === 'right' ? 'RIGHT' : 'LEFT'}_${n}`]], [shoulder, elbow, wrist, hip, ankle] = ['SHOULDER', 'ELBOW', 'WRIST', 'HIP', 'ANKLE'].map(at);
  if ([shoulder, elbow, wrist, hip].some(p => p.visibility < LOOSE)) return null;
  return pick({ shoulder, elbow, wrist, hip, ankle, torso: Math.hypot(shoulder.x - hip.x, shoulder.y - hip.y) || 1e-6 });
});
/** Both sides of the body from the front. Nothing when a joint it needs is hidden. */
const fromFront = (joints, pick) => simple(FRONT, ({ landmarks: l }) => {
  const at = (s, n) => l[LM[`${s.toUpperCase()}_${n}`]];
  if (['left', 'right'].some(s => joints.some(j => at(s, j).visibility < LOOSE))) return null;
  const [[sx, sy], [hx, hy]] = [middle(l, 'SHOULDER'), middle(l, 'HIP')];
  return pick({ at, hx, torso: Math.hypot(sx - hx, sy - hy) || 1e-6 });
});
const other = s => (s === 'left' ? 'right' : 'left');
const apart = (p, q) => Math.hypot(p.x - q.x, p.y - q.y);
const handUp = s => simple(FRONT, ({ landmarks: l }) => {
  const S = s.toUpperCase(), wrist = l[LM[`${S}_WRIST`]], shoulder = l[LM[`${S}_SHOULDER`]], [[sx, sy], [hx, hy]] = [middle(l, 'SHOULDER'), middle(l, 'HIP')];
  return wrist.visibility < LOOSE || shoulder.visibility < LOOSE ? null : (shoulder.y - wrist.y) / Math.hypot(sx - hx, sy - hy);
});
/** With the other foot off the floor. Named after the leg they stand on. */
const footLift = s => fromFront(['ANKLE'], ({ at, torso }) => (at(s, 'ANKLE').y - at(other(s), 'ANKLE').y) / torso);
const hipFall = s => fromFront(['HIP'], ({ at }) => Math.atan2(at(other(s), 'HIP').y - at(s, 'HIP').y, Math.abs(at('left', 'HIP').x - at('right', 'HIP').x)) * DEG);
/** How far the hands are in front of the feet, and how fast that changes. */
const handsOut = armFrom(({ wrist, ankle, torso }) => (ankle.visibility < LOOSE ? null : Math.abs(wrist.x - ankle.x) / torso));
const SPEED_MS = 600;
const handsSpeed = {
  views: SIDE,
  create: () => {
    const read = handsOut.create();
    let recent = [];
    return f => {
      const v = read(f);
      if (v === null) { recent = []; return null; }
      recent = [...recent.filter(r => r.t > f.t - SPEED_MS), { t: f.t, v }];
      const span = f.t - recent[0].t;
      return span >= SPEED_MS / 2 ? Math.abs(v - recent[0].v) / span * 1000 : null;
    };
  },
};
/** hip_drop above whichever foot is lower, from either view. In a lunge one foot leaves the floor, which isn't going down. */
const hipsLow = {
  views: [...FRONT, ...SIDE],
  create: () => {
    const drops = { left: createHipDrop(['LEFT']), right: createHipDrop(['RIGHT']) };
    return ({ landmarks: l, t, side }) => {
      const feet = [LM.LEFT_ANKLE, LM.RIGHT_ANKLE].filter(i => l[i].visibility > 0.5), low = feet.length ? l[feet.reduce((a, b) => (l[b].y > l[a].y ? b : a))] : null;
      const stood = low ? l.map((p, i) => (i === LM.LEFT_ANKLE || i === LM.RIGHT_ANKLE ? { ...p, y: low.y, visibility: 1 } : p)) : l, both = { left: drops.left(stood, t), right: drops.right(stood, t) };
      return both[side] ?? both.left ?? both.right;
    };
  },
};

export const MEASURES = {
  /** How far the hips have come down, as a share of standing hip height */
  hip_drop:   { views: FRONT, create: () => { const drop = createHipDrop(['LEFT', 'RIGHT']); return f => drop(f.landmarks, f.t); } },
  hip_drop_left:  { views: FRONT, create: () => { const drop = createHipDrop(['LEFT']); return f => drop(f.landmarks, f.t); } },
  hip_drop_right: { views: FRONT, create: () => { const drop = createHipDrop(['RIGHT']); return f => drop(f.landmarks, f.t); } },
  /** How far a knee has moved inward, in hip widths: the left, the right, or whichever moved less */
  knee_cave_left:  simple(FRONT, f => f.angles.leftKneeFrontalAngle),
  knee_cave_right: simple(FRONT, f => f.angles.rightKneeFrontalAngle),
  knee_inside_left:  kneeInside('left'),
  knee_inside_right: kneeInside('right'),
  knee_inside_both:  simple(FRONT, f => { const [l, r] = ['left', 'right'].map(s => kneeInside(s).create()(f)); return l === null || r === null ? null : Math.min(l, r); }),
  knee_outside_left:  kneeOutside('left'),
  knee_outside_right: kneeOutside('right'),
  knee_outside_both:  simple(FRONT, f => {
    const [l, r] = ['left', 'right'].map(s => kneeOutside(s).create()(f));
    return l === null || r === null ? null : Math.min(l, r);
  }),
  /** The lower hand, so both have to go up */
  hands_up:     hands(Math.min),
  /** Left hand higher (+) or lower (-) than the right */
  hands_uneven: hands((left, right) => left - right),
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
  /** 0 with the upper arm hanging straight down, 1 with the elbow level with the shoulder. For push-ups and rows */
  elbow_up:   fromPosture(p => p.elbowUp),
  /**
   * Rows: 0 with the arm hanging straight down, 1 once the upper arm is level with the trunk. How high that is
   * depends on how far they lean, so the height of the elbow alone would call a good pull to the hip short.
   */
  arm_pull:   fromPosture(p => (p.armBack === null ? null : p.armBack / Math.max(30, p.lean))),
  /** Like hip_sag, but to the knees, for push-ups on the knees */
  hip_sag_knees: fromPosture(p => p.kneeSag),
  /** Hips above (+) the line from shoulders to ankles, in degrees. Lying with bent knees is about 8 to 18 */
  hip_lift:   fromPosture(p => -p.sag),
  trunk_rise: trunkRise,
  foot_ahead_side_left:   footAheadSide('left'),
  foot_ahead_side_right:  footAheadSide('right'),
  foot_ahead_front_left:  footAheadFront('left'),
  foot_ahead_front_right: footAheadFront('right'),
  /** Side plank, facing the camera. Lean of the trunk: 0 upright, 90 level */
  side_lying: sidePlank(({ sx, sy, hx, hy }) => Math.atan2(Math.abs(sx - hx), hy - sy) * DEG),
  /** How far that shoulder is below the other, in torso lengths, so + is the side they lie on */
  lower_shoulder_left:  sidePlank(({ at, torso }) => (at('LEFT_SHOULDER').y - at('RIGHT_SHOULDER').y) / torso),
  lower_shoulder_right: sidePlank(({ at, torso }) => (at('RIGHT_SHOULDER').y - at('LEFT_SHOULDER').y) / torso),
  /** How far that elbow is below its shoulder, in torso lengths. Near 0 when not propped up */
  prop_left:  sidePlank(({ at, torso }) => (at('LEFT_ELBOW').y - at('LEFT_SHOULDER').y) / torso),
  prop_right: sidePlank(({ at, torso }) => (at('RIGHT_ELBOW').y - at('RIGHT_SHOULDER').y) / torso),
  /** Hips below (+) or above (-) the line from shoulders to feet, in degrees */
  side_sag:   sidePlank(lineSag),
  /** How far the back has rounded (+) or sunk (-) since the hold began, in degrees */
  back_change: backChange,
  /** Height of the nearer knee, and the further one, above its ankle, in torso lengths. Near 0 is kneeling */
  knee_height:       legFrom(({ at, near, torso }) => (at(near, 'ANKLE').y - at(near, 'KNEE').y) / torso),
  front_knee_height: legFrom(({ at, far, torso }) => (at(far, 'ANKLE').visibility > 0.5 && at(far, 'KNEE').visibility > 0.5 ? (at(far, 'ANKLE').y - at(far, 'KNEE').y) / torso : null)),
  /** How far the hips are in front of the kneeling knee, in degrees of the thigh from upright */
  thigh_forward:     legFrom(({ at, near, forward }) => Math.atan2((at(near, 'HIP').x - at(near, 'KNEE').x) * forward, at(near, 'KNEE').y - at(near, 'HIP').y) * DEG),
  /** Chest in front of (+) or behind (-) the hips, in degrees */
  trunk_forward:     legFrom(({ at, near, forward }) => Math.atan2((at(near, 'SHOULDER').x - at(near, 'HIP').x) * forward, at(near, 'HIP').y - at(near, 'SHOULDER').y) * DEG),
  /** Degrees away from a straight arm */
  elbow_bend: armFrom(({ shoulder, elbow, wrist }) => 180 - angle(shoulder, elbow, wrist)),
  /** Upper arm from the trunk: 0 by the side, 90 straight out in front, 180 overhead. arm_lower counts down from overhead */
  arm_raise:  armFrom(({ shoulder, elbow, hip }) => angle(elbow, shoulder, hip)),
  arm_lower:  armFrom(({ shoulder, elbow, hip }) => 180 - angle(elbow, shoulder, hip)),
  /** Forearm from straight up and down */
  forearm_tilt: armFrom(({ elbow, wrist }) => { const d = Math.abs(Math.atan2(wrist.x - elbow.x, elbow.y - wrist.y) * DEG); return Math.min(d, 180 - d); }),
  /** How far the hand is in front of the shoulder, in torso lengths */
  reach:      armFrom(({ shoulder, wrist, torso }) => Math.abs(wrist.x - shoulder.x) / torso),
  hands_out:  handsOut,
  hands_speed: handsSpeed,
  /** hip_sag once the hands are far enough out for a plank. On the way there the hips are meant to be high */
  plank_sag:  { views: SIDE, create: () => { const out = handsOut.create(); return f => (out(f) >= 2.2 ? f.posture?.sag ?? null : null); } },
  /** Hips above (+) or below (-) the shoulders, in torso lengths. It doesn't need the legs, so they may move */
  hips_up:    armFrom(({ shoulder, hip, torso }) => (shoulder.y - hip.y) / torso),
  /** The same, for lifting the hips: 1 is level with the shoulders */
  hips_rise:  armFrom(({ shoulder, hip, torso }) => 1 + (shoulder.y - hip.y) / torso),
  hips_low:   hipsLow,
  /** Standing up from a bent knee: 0 at a right angle, 90 with the leg straight */
  stand_up:   fromPosture(p => (p.knee === null ? null : p.knee - 90)),
  /** Thigh going back: 0 at a right angle to the trunk, 90 in line with it */
  hip_open:   fromPosture(p => p.hip - 90),
  /** Thigh coming closer to the trunk than a right angle */
  hip_close:  fromPosture(p => 90 - p.hip),
  hand_up_left:  handUp('left'),
  hand_up_right: handUp('right'),
  /** The lower arm, out to the side: 0 hanging, 90 level, 180 overhead */
  arms_out:   fromFront(['SHOULDER', 'WRIST'], ({ at }) => Math.min(...['left', 'right'].map(s => { const a = at(s, 'SHOULDER'), w = at(s, 'WRIST'); return Math.atan2(Math.abs(w.x - a.x), w.y - a.y) * DEG; }))),
  arms_high:  fromFront(['SHOULDER', 'WRIST'], ({ at }) => Math.max(...['left', 'right'].map(s => { const a = at(s, 'SHOULDER'), w = at(s, 'WRIST'); return Math.atan2(Math.abs(w.x - a.x), w.y - a.y) * DEG; }))),
  /** Distance between the hands, in shoulder widths */
  hands_apart: fromFront(['SHOULDER', 'WRIST'], ({ at }) => apart(at('left', 'WRIST'), at('right', 'WRIST')) / (apart(at('left', 'SHOULDER'), at('right', 'SHOULDER')) || 1e-6)),
  foot_lift_left:  footLift('left'),
  foot_lift_right: footLift('right'),
  /** The other hip lower (+) than the one they stand on, in degrees */
  hip_fall_left:  hipFall('left'),
  hip_fall_right: hipFall('right'),
  /** Seated: both knees over to one side, in torso lengths */
  knees_over: fromFront(['HIP', 'KNEE'], ({ at, hx, torso }) => Math.abs((at('left', 'KNEE').x + at('right', 'KNEE').x) / 2 - hx) / torso),
  /** Lean of the trunk to either side, in degrees from upright */
  tilt:       simple(FRONT, f => { const v = sideLean(f); return v === null ? null : Math.abs(v); }),
  /** Lying on one side: degrees between the legs, and the distance between the knees in torso lengths */
  legs_apart:  fromFront(['HIP', 'ANKLE'], ({ at }) => { const way = s => Math.atan2(at(s, 'ANKLE').y - at(s, 'HIP').y, at(s, 'ANKLE').x - at(s, 'HIP').x) * DEG, d = Math.abs(way('left') - way('right')) % 360; return d > 180 ? 360 - d : d; }),
  knees_apart: fromFront(['KNEE'], ({ at, torso }) => apart(at('left', 'KNEE'), at('right', 'KNEE')) / torso),
  feet_apart:  fromFront(['ANKLE'], ({ at, torso }) => apart(at('left', 'ANKLE'), at('right', 'ANKLE')) / torso),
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
