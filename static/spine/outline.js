/**
 * outline.js
 * Experimental: how rounded is the back, judged from the body outline in a side
 * view? It measures the skin or clothing line, not the vertebrae.
 *
 * Every point on the back is stored as { u, d }: u runs from the hip (0) to the
 * shoulder (1), d is how far the outline sits behind that line. Both are in torso
 * lengths, so camera distance and how far the person leans don't matter.
 */
import { LM } from '../analysis/joint_angles.js';

const FROM = 0.15, TO = 0.95, POINTS = 33; // skips the hip joint and the neck
const MAX_DEPTH = 1;                       // torso lengths. Rounding brings hip and shoulder closer, so this grows
const SIDE_ON = 0.42;                      // same limit as the app's camera check
const LEVEL = Math.sin(50 / 57.3);         // trunk leaning more than 50 degrees
const DEGREES = 180 / Math.PI;

/** The heights of the points measureBack() returns. */
export const backHeights = () => Array.from({ length: POINTS }, (_, i) => FROM + ((TO - FROM) * i) / (POINTS - 1));

export const REASONS = {
  noBody:  'your body was not found',
  notSide: 'you were not side-on to the camera',
  arm:     'an arm was in front of your back',
  blank:   'this device returned an empty body outline',
  outline: 'the outline of your back was not clear',
};

/** Mask value (0–1) between pixels. Outside the picture counts as background. */
function sample({ data, width, height }, x, y) {
  const x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0;
  const at = (i, j) => (i < 0 || j < 0 || i >= width || j >= height ? 0 : data[j * width + i]);
  return (at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx) * (1 - fy) + (at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx) * fy;
}

/** Distance in pixels from (x, y) to the edge of the body, or null. */
function distanceToEdge(mask, x, y, nx, ny, max) {
  let before = sample(mask, x, y);
  if (before < 0.5) return null;
  for (let t = 1; t <= max; t++) {
    const now = sample(mask, x + nx * t, y + ny * t);
    if (now < 0.5) return t - 1 + (before - 0.5) / (before - now);
    before = now;
  }
  return null;
}

/** Slope of the best straight line through the points between two heights. */
function slope(points, from, to) {
  const part = points.filter(p => p.u >= from - 1e-6 && p.u <= to + 1e-6);
  const mu = part.reduce((s, p) => s + p.u, 0) / part.length, md = part.reduce((s, p) => s + p.d, 0) / part.length;
  return part.reduce((s, p) => s + (p.u - mu) * (p.d - md), 0) / part.reduce((s, p) => s + (p.u - mu) ** 2, 0);
}

/** Bend of the outline in degrees. Positive is rounded, negative is hollow. */
export function curveOf(points) {
  const [low, mid, high] = [[0.15, 0.35], [0.42, 0.68], [0.75, 0.95]].map(([a, b]) => Math.atan(slope(points, a, b)) * DEGREES);
  return { total: low - high, lower: low - mid, upper: mid - high };
}

/**
 * Measure one frame.
 * @param {{data: Float32Array, width: number, height: number}} mask - body = 1
 * @param {{x: number, y: number}[]} landmarks - as MediaPipe gives them
 * @returns {{points, line, lean, curve}|{reason: string}} line = the same points in picture fractions
 */
export function measureBack(mask, landmarks) {
  if (!landmarks) return { reason: 'noBody' };
  const px = i => ({ x: landmarks[i].x * mask.width, y: landmarks[i].y * mask.height });
  const middle = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
  const [ls, rs, lh, rh] = [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_HIP, LM.RIGHT_HIP].map(px);
  const shoulder = middle(ls, rs), hip = middle(lh, rh);
  const torso = Math.hypot(shoulder.x - hip.x, shoulder.y - hip.y);
  if (torso < 20) return { reason: 'noBody' };
  if (Math.hypot(ls.x - rs.x, ls.y - rs.y) > torso * SIDE_ON) return { reason: 'notSide' };

  // Toes point forward, so the back is on the other side
  const toes = px(LM.LEFT_FOOT_INDEX).x + px(LM.RIGHT_FOOT_INDEX).x - px(LM.LEFT_HEEL).x - px(LM.RIGHT_HEEL).x;
  // Feet turned to the camera say little, so then go by the nose
  const nose = px(LM.NOSE).x - middle(px(LM.LEFT_EAR), px(LM.RIGHT_EAR)).x;
  const up = { x: (shoulder.x - hip.x) / torso, y: (shoulder.y - hip.y) / torso };
  // Bent well forward or on the floor, the back is simply the upper side. Toes point backwards when kneeling
  const level = Math.abs(up.x) > LEVEL;
  const facing = (level ? up.x : Math.abs(toes) > torso * 0.15 ? toes : nose) >= 0 ? 1 : -1; // 1 = facing the right of the picture
  const back = { x: up.y * facing, y: -up.x * facing };

  // Nothing at all along the torso means the outline is missing, not just unclear
  const inside = [0.2, 0.4, 0.6, 0.8].some(u => sample(mask, hip.x + up.x * u * torso, hip.y + up.y * u * torso) >= 0.5);
  if (!inside && !mask.data.some(v => v >= 0.5)) return { reason: 'blank' };

  const points = [], line = [];
  for (let i = 0; i < POINTS; i++) {
    const u = FROM + ((TO - FROM) * i) / (POINTS - 1);
    const x = hip.x + up.x * u * torso, y = hip.y + up.y * u * torso;
    const edge = distanceToEdge(mask, x, y, back.x, back.y, MAX_DEPTH * torso);
    if (edge === null) return { reason: 'outline' };
    points.push({ u, d: edge / torso });
    line.push({ x: (x + back.x * edge) / mask.width, y: (y + back.y * edge) / mask.height });
  }

  // An elbow or wrist at the back edge would be measured as if it were the back
  for (const j of [LM.LEFT_ELBOW, LM.RIGHT_ELBOW, LM.LEFT_WRIST, LM.RIGHT_WRIST]) {
    const p = px(j), dx = p.x - hip.x, dy = p.y - hip.y;
    const u = (dx * up.x + dy * up.y) / torso, d = (dx * back.x + dy * back.y) / torso;
    if (u < FROM || u > TO) continue;
    const edge = points.reduce((a, b) => (Math.abs(b.u - u) < Math.abs(a.u - u) ? b : a)).d;
    if (d > 0 && d + 0.07 > edge) return { reason: 'arm' };
  }

  const smooth = points.map((p, i) => {
    // The two ends are left alone: averaging them one-sidedly would flatten the curve
    const near = i === 0 || i === points.length - 1 ? [p] : points.slice(i - 1, i + 2);
    return { u: p.u, d: near.reduce((s, q) => s + q.d, 0) / near.length };
  });
  return { points: smooth, line, lean: Math.atan2(up.x * facing, -up.y) * DEGREES, curve: curveOf(smooth) };
}

const quantile = (values, q) => {
  const s = [...values].sort((a, b) => a - b), at = (s.length - 1) * q, lo = Math.floor(at);
  return s[lo] + ((s[lo + 1] ?? s[lo]) - s[lo]) * (at - lo);
};
const MIN_FRAMES = 5;

/**
 * Sum up one position. Uses only the moments the person was in it: the most
 * upright ones for standing, the furthest bent ones otherwise.
 * @returns {{curve, spread, lean, points, best: number, used: number, clear: number, seen: number}|{problem: string}}
 */
export function summarise(frames, standing) {
  const good = frames.map((f, index) => ({ ...f, index })).filter(f => f.curve);
  if (good.length < MIN_FRAMES) {
    const counts = {};
    for (const f of frames) if (f.reason) counts[f.reason] = (counts[f.reason] ?? 0) + 1;
    const [reason] = Object.entries(counts).sort((a, b) => b[1] - a[1])[0] ?? ['noBody'];
    return { problem: `Couldn't measure this one: ${REASONS[reason]}.`, counts, clear: good.length, seen: frames.length };
  }
  const leans = good.map(f => f.lean);
  const held = good.filter(f => (standing ? f.lean <= quantile(leans, 0.1) + 6 : f.lean >= quantile(leans, 0.9) - 10));
  const mid = pick => quantile(held.map(pick), 0.5);
  const curve = { total: mid(f => f.curve.total), lower: mid(f => f.curve.lower), upper: mid(f => f.curve.upper) };
  return {
    curve,
    spread: (quantile(held.map(f => f.curve.total), 0.75) - quantile(held.map(f => f.curve.total), 0.25)) / 2,
    lean: mid(f => f.lean),
    points: held[0].points.map((p, i) => ({ u: p.u, d: mid(f => f.points[i].d) })),
    best: held.reduce((a, b) => (Math.abs(b.curve.total - curve.total) < Math.abs(a.curve.total - curve.total) ? b : a)).index,
    used: held.length,
    clear: good.length,
    seen: frames.length,
  };
}

/** Can the outline tell a rounded back from a flat one? The limits are guesses to start from. */
export function verdict(flat, rounded) {
  const gap = rounded.curve.total - flat.curve.total;
  const noise = Math.max(flat.spread, rounded.spread);
  return {
    gap,
    level: gap >= 10 && gap >= 3 * noise ? 'yes' : gap >= 5 && gap >= 1.5 * noise ? 'maybe' : 'no',
    leanDiffers: Math.abs(rounded.lean - flat.lean) > 15,
  };
}
