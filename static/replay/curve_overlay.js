/**
 * curve_overlay.js
 * Draws curve findings over the replayed skeleton: the measured back line, and
 * the angle behind findings that come from the joints alone.
 */
import { LM } from '../analysis/joint_angles.js';
import { backText, SPAN } from '../spine/back_shape.js';

const NEUTRAL = '#7dd3fc', GUIDE = '#d6d0c6';
const mid = ([a, b]) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];

export const isBackFinding = name => /^(Back Rounding|Limited Back)/.test(name);

export function line(ctx, points, color, width, dash = []) {
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = 'round';
  ctx.setLineDash(dash);
  ctx.beginPath();
  points.forEach((p, i) => ctx[i ? 'lineTo' : 'moveTo'](...p));
  ctx.stroke();
  ctx.setLineDash([]);
}

export function label(ctx, text, color) {
  ctx.font = '600 14px Outfit, sans-serif'; ctx.textAlign = 'left';
  ctx.fillStyle = '#1c1a17cc';
  ctx.fillRect(8, 8, ctx.measureText(text).width + 16, 26);
  ctx.fillStyle = color;
  ctx.fillText(text, 16, 26);
}

/**
 * @param {{line: number[][], total: number}} back - from backAt(), already placed on the canvas
 * @param {number[]} trunk - a canvas point inside the trunk, to tell which side is the back
 */
export function drawBack(ctx, { line: points, total }, trunk, shapes, color = NEUTRAL) {
  const a = points[0], b = points.at(-1), dx = b[0] - a[0], dy = b[1] - a[1];
  const centre = mid([a, b]);
  const out = (centre[0] - trunk[0]) * -dy + (centre[1] - trunk[1]) * dx >= 0 ? 1 : -1;
  // The person's flat back, laid between the same two ends. A straight line when there is none
  const flat = shapes?.find(s => s.key === 'flat')?.d ?? [0, 0];
  const reference = flat.map((d, i) => {
    const k = i / (flat.length - 1), off = (d / SPAN) * out;
    return [a[0] + dx * k - dy * off, a[1] + dy * k + dx * off];
  });
  ctx.fillStyle = `${color}33`;
  ctx.beginPath();
  [...points, ...reference.slice().reverse()].forEach((p, i) => ctx[i ? 'lineTo' : 'moveTo'](...p));
  ctx.fill();
  line(ctx, reference, GUIDE, 2, [5, 5]);
  line(ctx, points, color, 5);
  label(ctx, `Back: ${backText(total, shapes)}`, color);
}

/** Side-view findings worked out from the joints: draw the lines that were compared. */
export function drawAngle(ctx, name, at, color) {
  const [ear, shoulder, hip] = ['EAR', 'SHOULDER', 'HIP'].map(n => mid([at(LM[`LEFT_${n}`]), at(LM[`RIGHT_${n}`])]));
  const torso = Math.hypot(shoulder[0] - hip[0], shoulder[1] - hip[1]) || 1;
  const between = (from, to, base) => {
    let turn = (Math.atan2(to[1] - from[1], to[0] - from[0]) - base) * 180 / Math.PI;
    turn = ((turn + 540) % 360) - 180;
    return Math.round(Math.abs(turn));
  };
  const UP = -Math.PI / 2;
  const compare = (from, to, base, length, text) => {
    const end = [from[0] + Math.cos(base) * length, from[1] + Math.sin(base) * length], far = Math.atan2(to[1] - from[1], to[0] - from[0]);
    const turn = ((far - base + 3 * Math.PI) % (2 * Math.PI)) - Math.PI;
    line(ctx, [from, end], GUIDE, 2, [5, 5]);
    line(ctx, [from, to], color, 5);
    ctx.fillStyle = `${color}44`;
    ctx.beginPath(); ctx.moveTo(...from); ctx.arc(...from, length * 0.7, base, base + turn, turn < 0); ctx.fill();
    label(ctx, text(between(from, to, base)), color);
  };
  if (name === 'Spinal Segmental Curvature') {
    line(ctx, [hip, shoulder], color, 5);
    compare(shoulder, ear, Math.atan2(shoulder[1] - hip[1], shoulder[0] - hip[0]), torso * 0.5, v => `${v}° off a straight line`);
  } else if (name === 'Upper Trunk Flexion') {
    compare(shoulder, ear, UP, torso * 0.5, v => `${v}° from upright`);
  } else if (/^(Excessive Forward Trunk Lean|Back Arching)/.test(name)) {
    compare(hip, shoulder, UP, torso, v => `Trunk ${v}° from upright`);
  } else if (name === 'Head Forward Posture') {
    const above = [shoulder[0], ear[1]];
    line(ctx, [shoulder, above], GUIDE, 2, [5, 5]);
    line(ctx, [above, ear], color, 5);
    label(ctx, `Head ${Math.round((Math.abs(ear[0] - shoulder[0]) / torso) * 100)}% of trunk length off`, color);
  } else return false;
  return true;
}
