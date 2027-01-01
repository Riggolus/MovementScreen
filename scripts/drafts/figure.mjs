/**
 * figure.mjs
 * Poses for demos, built from joint angles so limbs keep their length.
 * Centimetres, floor at y = 0, up is negative, facing right. Angles: 0 is straight down, 90 to the right, 180 up.
 */
const THIGH = 43, SHIN = 42, TORSO = 50, UPPER = 29, FORE = 25;
const rad = d => (d * Math.PI) / 180;
const go = (p, len, deg) => [p[0] + len * Math.sin(rad(deg)), p[1] + len * Math.cos(rad(deg))];
export const mix = (a, b, k) => (Array.isArray(a) ? a.map((v, i) => mix(v, b[i], k)) : a + (b - a) * k);

/** The joint between two points. bend 1 is forward for a standing leg, and up for a leg pointing right. */
function middle(a, b, lenA, lenB, bend) {
  const dx = b[0] - a[0], dy = b[1] - a[1], d = Math.hypot(dx, dy);
  if (d > lenA + lenB + 0.6) throw new Error(`can't reach ${d.toFixed(1)} from ${a} to ${b}`);
  const reach = Math.min(d, lenA + lenB - 0.01), along = (lenA ** 2 - lenB ** 2 + reach ** 2) / (2 * reach), off = Math.sqrt(Math.max(0, lenA ** 2 - along ** 2)) * bend;
  return [a[0] + (dx / d) * along + (dy / d) * off, a[1] + (dy / d) * along - (dx / d) * off];
}
/** [upper angle, forearm angle], or { to: [x, y], b } with b 1 for an elbow in front of a hanging arm */
function arm(shoulder, spec) {
  if (!Array.isArray(spec)) return [shoulder, middle(shoulder, spec.to, UPPER, FORE, spec.b ?? -1), spec.to];
  const elbow = go(shoulder, UPPER, spec[0]);
  return [shoulder, elbow, go(elbow, FORE, spec[1])];
}
/** { at: ankle, b, toe } or { t: thigh angle, s: shin angle, toe }. toe is from the ankle */
function leg(hip, spec) {
  if (spec.at) return [hip, middle(hip, spec.at, THIGH, SHIN, spec.b ?? 1), spec.at, [spec.at[0] + (spec.toe ?? [15, 5])[0], spec.at[1] + (spec.toe ?? [15, 5])[1]]];
  const knee = go(hip, THIGH, spec.t), ankle = go(knee, SHIN, spec.s), toe = spec.toe ? [ankle[0] + spec.toe[0], ankle[1] + spec.toe[1]] : go(ankle, 15, spec.s + 90);
  return [hip, knee, ankle, toe];
}
const tidy = p => Object.fromEntries(Object.entries(p).map(([k, v]) => [k, k === 'head' ? v.map(r1) : v.map(q => q.map(r1))]));
const r1 = v => Math.round(v * 10) / 10 + 0;

export const FEET = [0, -6], UP = [0, -90.5];
/** lean: 0 upright, 90 face down with the head to the right, -90 on their back with the head to the left */
export function side({ hip = UP, lean = 2, arms = [4, 14], far = arms, legs = { at: FEET }, farLeg = legs, neck = lean * (Math.abs(lean) > 60 ? 1 : 0.7) }) {
  const shoulder = [hip[0] + TORSO * Math.sin(rad(lean)), hip[1] - TORSO * Math.cos(rad(lean))];
  return tidy({ head: [shoulder[0] + 20 * Math.sin(rad(neck)), shoulder[1] - 20 * Math.cos(rad(neck))], trunk: [hip, shoulder], nearArm: arm(shoulder, arms), farArm: arm(shoulder, far), nearLeg: leg(hip, legs), farLeg: leg(hip, farLeg) });
}
/** One straight line from the ankles to the shoulders. */
export function straight({ ankle = [-81, -11], up = 19, arms, far = arms, toe = [4, 10], neck = 90 - up, farLeg = null }) {
  const at = d => [ankle[0] + d * Math.cos(rad(up)), ankle[1] - d * Math.sin(rad(up))], hip = at(THIGH + SHIN), shoulder = at(THIGH + SHIN + TORSO);
  const own = [hip, at(SHIN), ankle, [ankle[0] + toe[0], ankle[1] + toe[1]]];
  return tidy({ head: [shoulder[0] + 20 * Math.sin(rad(neck)), shoulder[1] - 20 * Math.cos(rad(neck))], trunk: [hip, shoulder], nearArm: arm(shoulder, arms), farArm: arm(shoulder, far), nearLeg: own, farLeg: farLeg ? leg(hip, farLeg) : own });
}
/** Facing you. Arm and leg angles point outwards. feet: how far each is from the middle; lift raises one, as { t, s } */
export function front({ x = 0, hipY = -90, lean = 0, l = [6, 4], r = l, feet = [14, 14], left = null, right = null }) {
  const hip = [x, hipY], chest = [x + TORSO * Math.sin(rad(lean)), hipY - TORSO * Math.cos(rad(lean))], across = s => [chest[0] + s * 15 * Math.cos(rad(lean)), chest[1] + 3 + s * 15 * Math.sin(rad(lean))];
  const limb = (s, a) => { const sh = across(s), e = go(sh, UPPER, s * a[0]); return [sh, e, go(e, FORE, s * a[1])]; };
  const foot = (s, w, free) => {
    const h = [x + s * 9, hipY];
    if (free) { const k = go(h, THIGH, s * free.t), a = go(k, SHIN, s * free.s); return [h, k, a, [a[0] + s * 7, a[1] + 5]]; }
    const a = [s * w, -6];
    return [h, middle(h, a, THIGH, SHIN, s), a, [a[0] + s * 7, -1]];
  };
  const [L, R] = [limb(-1, l), limb(1, r)], [A, B] = [foot(-1, feet[0], left), foot(1, feet[1], right)];
  return tidy({ head: [chest[0] + 19 * Math.sin(rad(lean)), chest[1] - 19 * Math.cos(rad(lean))], trunk: [hip, chest], nearArm: [...L.reverse(), chest, chest, ...R], farArm: [], nearLeg: [...A.reverse(), hip, hip, ...B], farLeg: [] });
}

/** From one pose to another and back. */
export const between = (seconds, a, b) => ({ seconds, poses: [a, b] });
/** The same for bigger movements, where straight lines between two poses would shrink a limb. f(0) to f(1) and back. */
export const sweep = (seconds, f) => ({ seconds, poses: [0.85, 1, 0.85, 0.5, 0.15, 0, 0.15, 0.5].map(f) });
/** Round and round through these. */
export const round = (seconds, ...poses) => ({ seconds, poses });

// ── Bodies that can be seen from every side ───────────────
// As side(), but each joint also has a distance outwards from the middle of the body. near is the person's right.
const len = v => Math.hypot(...v), scale = (v, k) => v.map(x => x * k), add = (a, b) => a.map((x, i) => x + b[i]), minus = (a, b) => a.map((x, i) => x - b[i]), dots = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
/** The joint between two points, bending towards `pole`. */
function bent(a, b, lenA, lenB, pole) {
  const line = minus(b, a), d = len(line), u = scale(line, 1 / d);
  if (d > lenA + lenB + 0.6) throw new Error(`can't reach ${d.toFixed(1)} from ${a} to ${b}`);
  const reach = Math.min(d, lenA + lenB - 0.01), along = (lenA ** 2 - lenB ** 2 + reach ** 2) / (2 * reach), off = Math.sqrt(Math.max(0, lenA ** 2 - along ** 2)), away = minus(pole, scale(u, dots(pole, u)));
  return add(add(a, scale(u, along)), scale(away, off / (len(away) || 1)));
}
/** out: 0 down, 90 out to the side, 180 up. ahead: degrees forward from there */
const way = ([out, ahead = 0]) => [Math.sin(rad(ahead)), Math.cos(rad(out)) * Math.cos(rad(ahead)), Math.sin(rad(out)) * Math.cos(rad(ahead))];
/**
 * legs: { at: [x, y, outwards], pole?, turned? (degrees the toes point out), toe? }   arms: { up, fore } as for way(), or { to, pole }
 * @returns {{pose: Object, wide: Object}}
 */
export function body({ hip = UP, lean = 2, neck = lean * 0.7, arms, farArms = arms, legs = { at: [0, -6, 13] }, farLegs = legs, hips = 9, shoulders = 16 }) {
  const chest = [hip[0] + TORSO * Math.sin(rad(lean)), hip[1] - TORSO * Math.cos(rad(lean))];
  const armOf = a => { const s = [...chest, shoulders]; if (a.to) return [s, bent(s, a.to, UPPER, FORE, a.pole ?? [-1, 0, 0]), a.to]; const e = add(s, scale(way(a.up), UPPER)); return [s, e, add(e, scale(way(a.fore), FORE))]; };
  const legOf = l => { const h = [...hip, hips], t = rad(l.turned ?? 15), toe = l.toe ?? [15 * Math.cos(t), 5, 15 * Math.sin(t)]; return [h, bent(h, l.at, THIGH, SHIN, l.pole ?? [Math.cos(t), 0, Math.sin(t)]), l.at, add(l.at, toe.length === 3 ? toe : [...toe, 0])]; };
  const parts = { nearArm: armOf(arms), farArm: armOf(farArms), nearLeg: legOf(legs), farLeg: legOf(farLegs) };
  const flat = Object.fromEntries(Object.entries(parts).map(([k, v]) => [k, v.map(([x, y]) => [x, y])])), wide = Object.fromEntries(Object.entries(parts).map(([k, v]) => [k, v.map(q => r1(k.startsWith('near') ? q[2] : -q[2]))]));
  return { pose: tidy({ head: [chest[0] + 20 * Math.sin(rad(neck)), chest[1] - 20 * Math.cos(rad(neck))], trunk: [hip, chest], ...flat }), wide };
}
/** A demo from a list of those. */
export const solid = (seconds, bodies) => ({ seconds, poses: bodies.map(b => b.pose), wide: bodies.map(b => b.wide) });
export const SWEEP = [0.85, 1, 0.85, 0.5, 0.15, 0, 0.15, 0.5];
