/**
 * turn.js
 * Poses are written from the side, facing right, with the person's right side nearest. Given how far each joint is
 * from the middle of the body, the same pose can be seen from the front, from behind or at an angle, so every
 * view of a demo agrees. This also works out where the weights go.
 *
 * demo.wide: {} for the usual widths, or { nearArm, farArm, nearLeg, farLeg }, or a list of those, one for each pose.
 *            Numbers are centimetres from the middle, + to the person's right.
 * demo.hold: [{ kind, at, turn?, to? }]  kind is a KIND, and at a PLACE
 */
const USUAL = { arm: [16, 20, 19], leg: [9, 12, 13, 17] };
export const KINDS = ['dumbbell', 'kettlebell', 'barbell', 'trap bar', 'band'];
/** hands: one in each (or a bar in both). together: one weight in both hands. back, rack, hips: where a bar or weight rests. */
export const PLACES = ['hands', 'near', 'far', 'together', 'back', 'rack', 'hips'];
export const ANGLES = { lateral: 0, angle: 48, anterior: 90, behind: -90 };
const LIMBS = ['nearArm', 'farArm', 'nearLeg', 'farLeg'];

const usual = limb => USUAL[limb.endsWith('Arm') ? 'arm' : 'leg'].map(z => (limb.startsWith('near') ? z : -z));
export const widthsOf = (wide = {}) => Object.fromEntries(LIMBS.map(l => [l, wide[l] ?? usual(l)]));
const clamp = (v, a, b) => Math.min(b, Math.max(a, v)), less = (a, b) => a.map((v, i) => v - b[i]), plus = (a, b, k = 1) => a.map((v, i) => v + b[i] * k);
const half = (a, b) => a.map((v, i) => (v + b[i]) / 2), unit = v => { const d = Math.hypot(...v) || 1; return v.map(x => x / d); };

/** @returns {Object} the pose for drawAthlete(), with its weights in `gear` */
export function turned(pose, wide, view, hold = []) {
  const a = ANGLES[view] * Math.PI / 180, cos = Math.abs(ANGLES[view]) === 90 ? 0 : Math.cos(a), sin = Math.sin(a), widths = widthsOf(wide);
  const see = ([x, y, z = 0]) => [x * cos - z * sin, y], depth = ([x, , z = 0]) => z * cos + x * sin;
  const body = Object.fromEntries(LIMBS.map(l => [l, pose[l].map(([x, y], i) => [x, y, widths[l][i]])])), flat = l => body[l].map(see);
  const gear = gearOf(pose, body, hold, see, depth, sin);
  if (view === 'lateral') return { ...pose, gear };
  const trunk = pose.trunk.map(see), head = see(pose.head);
  if (view === 'angle') return { trunk, head, ...Object.fromEntries(LIMBS.map(l => [l, flat(l)])), angled: true, gear };
  // The person's right is on the left of the picture from the front, and on the right from behind
  const [left, right] = view === 'anterior' ? ['near', 'far'] : ['far', 'near'], chest = trunk.at(-1), feet = ['near', 'far'].map(s => depth(body[`${s}Leg`][2]));
  const back = s => clamp(((s === 'near' ? feet[1] - feet[0] : feet[0] - feet[1]) - 8) / 20, 0, 1), behindFirst = back(left) > 0 || back(right) === 0 ? [left, right] : [right, left];
  return {
    trunk, head, nearArm: [...flat(`${left}Arm`).reverse(), chest, chest, ...flat(`${right}Arm`)], farArm: [],
    farLeg: flat(`${behindFirst[0]}Leg`), nearLeg: flat(`${behindFirst[1]}Leg`), depth: [back(behindFirst[0]), back(behindFirst[1])], behind: view === 'behind', gear,
  };
}

/** A chair, step or bench drawn from the side, as it looks from elsewhere. */
export function boxFrom(points, view, half = 24) {
  const a = ANGLES[view] * Math.PI / 180, cos = Math.abs(ANGLES[view]) === 90 ? 0 : Math.cos(a), sin = Math.sin(a), at = z => points.map(([x, y]) => [x * cos - z * sin, y]);
  if (!cos) return [[[-half, 0], [-half, points[1][1]], [half, points[1][1]], [half, 0]]];
  const [near, far] = [at(half), at(-half)];
  return [near, far, [near[1], far[1]], [near[2], far[2]]];
}

// ── Weights ───────────────────────────────────────────────
const DARK = '#2b1c4d', PLATE = '#5b4a8c', BAND = '#1f9e8f', n = v => v.toFixed(1);
const dot = ([x, y], r, fill) => `<circle cx="${n(x)}" cy="${n(y)}" r="${n(r)}" fill="${fill}"/>`;
const bar = (a, b, w, colour = DARK) => `<path d="M${n(a[0])} ${n(a[1])}L${n(b[0])} ${n(b[1])}" stroke="${colour}" stroke-width="${w}" stroke-linecap="round" fill="none"/>`;

function dumbbell(c, way, see) {
  const end = k => see(plus(c, way, k));
  return bar(end(-8), end(8), 3.4) + [-1, 1].map(s => bar(end(s * 7), end(s * 9.5), 10.5) + dot(end(s * 9.5), 5.6, DARK) + dot(end(s * 9.5), 2.6, PLATE)).join('');
}
const kettlebell = (c, down, see) => { const [x, y] = see(c), [u, v] = see(down); return `<g transform="translate(${n(x)} ${n(y)}) rotate(${n(Math.atan2(-u, v) * 180 / Math.PI)})"><path d="M-5 1C-8 -9 8 -9 5 1" fill="none" stroke="${DARK}" stroke-width="3"/><circle cy="6" r="8.5" fill="${DARK}"/></g>`; };
/** A bar across the body. End-on it's only a plate, so that one is see-through: the body behind it matters more. */
function barbell(c, see, sin, { frame = false, small = false } = {}) {
  const wide = Math.abs(sin), across = z => see([c[0], c[1], z]), r = small ? 11 : 14, endOn = wide < 0.3;
  const plate = z => { const [x, y] = across(z); return `<ellipse cx="${n(x)}" cy="${n(y)}" rx="${n(Math.max(2.6, r * (1 - wide)))}" ry="${r}" fill="${PLATE}"${endOn ? ' fill-opacity=".45"' : ''} stroke="${DARK}" stroke-width="2"/>`; };
  const handles = frame ? [-22, 22].map(z => bar(see([c[0] - 24, c[1], z]), see([c[0] + 24, c[1], z]), 3)).join('') + [-24, 24].map(x => bar(see([c[0] + x, c[1], -22]), see([c[0] + x, c[1], 22]), 3)).join('') : '';
  return (frame ? [-1, 1].map(s => bar(see([c[0], c[1], s * 24]), across(s * 62), 3)).join('') : bar(across(-62), across(62), 3.2)) + handles + [-50, -55, 50, 55].filter((_, i) => !endOn || i === 2).map(plate).join('') + (endOn ? dot(across(0), 3.4, DARK) : '');
}

/** Each weight, and whether it's drawn behind the body, with the arm further away, behind the nearer arm, or over everything. */
function gearOf(pose, body, hold, see, depth, sin) {
  const gear = { under: '', far: '', over: '', top: '' }, [hip, shoulder] = [pose.trunk[0], pose.trunk.at(-1)];
  const up = unit([shoulder[0] - hip[0], shoulder[1] - hip[1]]), ahead = [-up[1], up[0]]; // the way the chest faces
  const grip = s => { const [, elbow, wrist] = body[`${s}Arm`]; return plus(wrist, unit(less(wrist, elbow)), 4); }, fore = s => unit(less(body[`${s}Arm`][2], body[`${s}Arm`][1]));
  const on = (from, forward, along) => [from[0] + ahead[0] * forward + up[0] * along, from[1] + ahead[1] * forward + up[1] * along, 0];
  const middle = half(grip('near'), grip('far')), rest = { back: on(shoulder, -9, 1), rack: on(shoulder, 10, 0), hips: on(hip, 12, 2) };
  for (const { kind, at, turn = 'fore', to } of hold) {
    const spot = rest[at] ?? middle;
    if (kind === 'barbell' || kind === 'trap bar') gear[at === 'back' && sin > 0.3 ? 'under' : 'over'] += barbell(spot, see, sin, { frame: kind === 'trap bar', small: at !== 'hands' });
    else if (kind === 'band') gear.over += to ? ['near', 'far'].filter(s => at !== 'near' || s === 'near').map(s => bar(see(grip(s)), see(to), 2.4, BAND)).join('') : bar(see(grip('near')), see(grip('far')), 2.4, BAND);
    else {
      const draw = (c, s) => { const f = fore(s), side = turn === 'across' ? [0, 0, 1] : turn === 'up' ? [0, 1, 0] : unit([f[1], -f[0], 0]); return kind === 'dumbbell' ? dumbbell(c, side, see) : kettlebell(c, at === 'together' || Math.abs(f[1]) < 0.3 || f[1] < 0 ? [0, 1, 0] : f, see); };
      if (at === 'hands' || at === 'near' || at === 'far') for (const s of at === 'hands' ? ['far', 'near'] : [at]) gear[Math.abs(sin) > 0.9 ? 'top' : s === 'far' ? 'far' : 'over'] += draw(grip(s), s);
      else gear.over += at === 'hips' ? dumbbell(spot, [0, 0, 1], see) : draw(spot, 'near');
    }
  }
  return gear;
}
/** Where the weight is in a view, for a close-up. */
export function weightSpot(pose, wide, view, { at }) {
  const p = turned(pose, wide, view), [hip, neck] = [p.trunk[0], p.trunk.at(-1)];
  if (at === 'hips') return hip;
  return at === 'back' || at === 'rack' ? neck : half(...['near', 'far'].map(s => { const w = widthsOf(wide)[`${s}Arm`][2], a = ANGLES[view] * Math.PI / 180, q = pose[`${s}Arm`][2]; return [q[0] * Math.cos(a) - w * Math.sin(a), q[1]]; }));
}
