/**
 * athlete.js
 * The person in every demo: a pose drawn as a body, dressed the way the user
 * chose under Me. Poses come from scenes.js and the exercise files.
 */
const KEY = 'ms_athlete';
/** The first of each is what people start with. */
export const CHOICES = {
  skin: { title: 'Skin', options: { brown: '#9a5a38', lightest: '#f6d3b8', light: '#e3ab82', tan: '#c5855a', deep: '#6f3f28', deepest: '#4a2a1c' } },
  hair: { title: 'Hair', options: { bun: 'Bun', short: 'Short', curls: 'Curls', long: 'Long', tail: 'Ponytail', scarf: 'Headscarf', none: 'None' } },
  hairColour: { title: 'Hair or headscarf colour', options: { black: '#2a1712', brown: '#6b3b1f', ginger: '#b5651d', blonde: '#e2b765', grey: '#9a9da6', pink: '#c2417c', teal: '#2f7f86' } },
  build: { title: 'Build', options: { medium: 'Medium', slim: 'Slim', broad: 'Broad' } },
  top: { title: 'Top', options: { red: '#f04e37', white: '#ffffff', purple: '#7a4fc9', green: '#1f8a70', blue: '#2a78c4', pink: '#ff8fb1' } },
  shorts: { title: 'Shorts', options: { navy: '#1d2a5b', charcoal: '#33363d', burgundy: '#8a2f4d', teal: '#2f7f86', grey: '#c9cedb' } },
};
const GIRTH = { slim: 0.88, medium: 1, broad: 1.15 };

const usual = Object.fromEntries(Object.entries(CHOICES).map(([k, { options }]) => [k, Object.keys(options)[0]]));
/** Only choices that exist, so an old or edited save can't break a drawing. */
export const readLook = raw => Object.fromEntries(Object.entries(usual).map(([k, first]) => [k, Object.hasOwn(CHOICES[k].options, raw?.[k] ?? '') ? raw[k] : first]));
let look = null;
export function getLook() {
  if (!look) { try { look = readLook(JSON.parse(localStorage.getItem(KEY))); } catch { look = { ...usual }; } }
  return look;
}
export function setLook(change) {
  look = readLook({ ...getLook(), ...change });
  try { localStorage.setItem(KEY, JSON.stringify(look)); } catch { /* it lasts until they leave */ }
}

// ── Shapes ────────────────────────────────────────────────
const n = v => v.toFixed(1), mix = (a, b, k) => a + (b - a) * k, at = (a, b, k) => [mix(a[0], b[0], k), mix(a[1], b[1], k)];
const unit = (a, b) => { const d = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1; return [(b[0] - a[0]) / d, (b[1] - a[1]) / d]; };
/** A darker shade, for the arm and leg further away. */
const shade = (hex, k) => `#${[1, 3, 5].map(i => Math.round(parseInt(hex.slice(i, i + 2), 16) * k).toString(16).padStart(2, '0')).join('')}`;

/** Two circles joined by their outer tangents: a tapered limb. */
function taper(a, b, ra, rb) {
  const d = Math.hypot(b[0] - a[0], b[1] - a[1]);
  if (d <= Math.abs(ra - rb) + 0.01) {
    const [c, r] = ra > rb ? [a, ra] : [b, rb];
    return `M${n(c[0] - r)} ${n(c[1])}a${n(r)} ${n(r)} 0 1 0 ${n(2 * r)} 0a${n(r)} ${n(r)} 0 1 0 ${n(-2 * r)} 0Z`;
  }
  const way = Math.atan2(b[1] - a[1], b[0] - a[0]), off = Math.acos((ra - rb) / d), big = off > Math.PI / 2 ? 1 : 0;
  const p = (c, r, w) => `${n(c[0] + r * Math.cos(w))} ${n(c[1] + r * Math.sin(w))}`;
  return `M${p(a, ra, way + off)}L${p(b, rb, way + off)}A${n(rb)} ${n(rb)} 0 ${big} 0 ${p(b, rb, way - off)}L${p(a, ra, way - off)}A${n(ra)} ${n(ra)} 0 ${1 - big} 0 ${p(a, ra, way + off)}Z`;
}

// Each hairstyle is what's behind the head and what's over it, from the front and the side
const cap = c => `<path d="M-9 -1C-10.5 -14 10.5 -14 9 -1C6 -6 -6 -6 -9 -1Z" fill="${c}"/>`;
const sideCap = c => `<path d="M8.3 -3.5C9 -14 -10 -14 -9 2C-8 6 -5 6 -4 3C-4 -2 0 -5 8.3 -3.5Z" fill="${c}"/>`;
const dots = (c, r, points) => points.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${c}"/>`).join('');
const HAIR = {
  bun: { front: c => [dots(c, 5.4, [[0, -13]]), cap(c)], side: c => [dots(c, 5.4, [[-10, -8]]), sideCap(c)] },
  short: { front: c => ['', cap(c)], side: c => ['', sideCap(c)] },
  curls: { front: c => [dots(c, 5.6, [[-8, -7], [-4, -12], [3, -13], [8, -8], [-10, -1], [10, -1]]), cap(c)], side: c => [dots(c, 5.8, [[-8, -7], [-3, -12], [4, -11], [-10, 0], [-8, 5]]), sideCap(c)] },
  long: { front: c => [`<path d="M-10 -4C-12 -16 12 -16 10 -4L11 15Q0 20 -11 15Z" fill="${c}"/>`, cap(c)], side: c => [`<path d="M2 -11C-14 -14 -13 4 -14 17Q-8 21 -3 16L-2 0Z" fill="${c}"/>`, sideCap(c)] },
  tail: { front: c => [`<path d="M4 -10C14 -14 16 0 11 11C11 2 9 -3 5 -5Z" fill="${c}"/>`, cap(c)], side: c => [`<path d="M-7 -8C-19 -12 -20 4 -15 14C-13 5 -12 0 -7 -1Z" fill="${c}"/>`, sideCap(c)] },
  scarf: {
    front: c => [`<path d="M-11 4Q0 24 11 4L13 18Q0 25 -13 18Z" fill="${c}"/>`, `<path fill-rule="evenodd" d="M0 -12.5C13 -12.5 13 12 0 13.5C-13 12 -13 -12.5 0 -12.5ZM0 -6.5C-8 -6 -7.5 8 0 9.5C7.5 8 8 -6 0 -6.5Z" fill="${c}"/>`],
    side: c => [`<path d="M-6 6L-11 20Q2 24 8 17L4 8Z" fill="${c}"/>`, `<path d="M6 -8.5C0 -15 -12 -12 -11.5 1C-11 10 -4 14 4 12C1 8 1 -3 6 -8.5Z" fill="${c}"/>`],
  },
  none: { front: () => ['', ''], side: () => ['', ''] },
};
const INK = '#24140f';
const FACE = {
  front: `<circle cx="-3.2" cy="1" r="1.05" fill="${INK}"/><circle cx="3.2" cy="1" r="1.05" fill="${INK}"/><path d="M-2.6 5Q0 7.2 2.6 5" fill="none" stroke="${INK}" stroke-width="1.1" stroke-linecap="round"/>`,
  side: `<circle cx="5.4" cy="0" r="1.05" fill="${INK}"/><path d="M4 5.2Q5.6 6.4 7 5" fill="none" stroke="${INK}" stroke-width="1.1" stroke-linecap="round"/>`,
};
const colour = (key, me) => CHOICES[key].options[me[key]];

function headOf([x, y], tilt, facing, flip, me) {
  const [behind, over] = HAIR[me.hair][facing](colour('hairColour', me));
  return `<g transform="translate(${n(x)} ${n(y)}) rotate(${n(tilt)})${flip ? ' scale(-1 1)' : ''}">${behind}<ellipse rx="8.8" ry="11" fill="${colour('skin', me)}"/>${FACE[facing]}${over}</g>`;
}
const kettlebell = ([x, y], turn = 0) => `<g transform="translate(${n(x)} ${n(y)}) rotate(${n(turn)})"><path d="M-5 1C-8 -9 8 -9 5 1" fill="none" stroke="#2b1c4d" stroke-width="3"/><circle cy="6" r="8.5" fill="#2b1c4d"/></g>`;

/** Poses facing the camera hold both arms, and usually both legs, as one line. */
export const isFront = p => !p.farArm.length;
/** One side of a line drawn from the left hand or foot to the right, from the body outwards. */
const halves = (line, keep) => { const half = line.length / 2; return [line.slice(0, half).reverse().slice(-keep), line.slice(half).slice(-keep)]; };

/** @param {string|null} mark - a joint to show the angle of, for side views */
export function drawAthlete(p, mark = null, me = getLook()) {
  const g = GIRTH[me.build], skin = colour('skin', me), top = colour('top', me), shorts = colour('shorts', me);
  const near = { skin, top, shorts, shoe: '#ffffff' }, far = { skin: shade(skin, 0.76), top: shade(top, 0.82), shorts: shade(shorts, 0.72), shoe: '#d9d3e6' };
  const front = isFront(p), hip = p.trunk[0], neck = p.trunk.at(-1);
  const limb = (fill, a, b, ra, rb, k = g) => `<path d="${taper(a, b, ra * k, rb * k)}" fill="${fill}"/>`;
  const leg = ([h, knee, ankle, toe], c) => {
    const calf = at(knee, ankle, 0.3), u = unit(ankle, toe), heel = front ? ankle : [ankle[0] - u[0] * 3, ankle[1] - u[1] * 3 + 1.5];
    return limb(c.skin, calf, ankle, 6.4, 3.6) + limb(c.skin, knee, calf, 6, 6.4) + limb(c.shoe, heel, [toe[0], toe[1] - 1], 4.6, 3, 1)
      + limb(c.skin, h, knee, 10, 6.3) + limb(c.shorts, h, at(h, knee, 0.58), 10.6, 8.9);
  };
  const arm = ([sh, elbow, wrist], c) => limb(c.skin, wrist, at(elbow, wrist, 1.16), 3.3, 3.1, 1) + limb(c.skin, elbow, wrist, 4.4, 2.9) + limb(c.skin, sh, elbow, 6.2, 4.3) + limb(c.top, sh, at(sh, elbow, 0.5), 6.8, 5.9);
  const under = shadow(p);

  if (front) {
    const oneEach = p.farLeg.length > 0, legs = oneEach ? [p.farLeg.slice(-4), p.nearLeg.slice(-4)] : halves(p.nearLeg, 4), arms = halves(p.nearArm, 3);
    const length = Math.hypot(neck[0] - hip[0], neck[1] - hip[1]), lean = Math.atan2(neck[0] - hip[0], hip[1] - neck[1]) * 180 / Math.PI;
    const wide = Math.hypot(arms[1][0][0] - neck[0], arms[1][0][1] - neck[1]) + 4, x = v => n(v * g * wide / 21), t = -length, w = t * 0.38;
    const trunk = `M-7 ${n(t - 6)}C-13 ${n(t - 5)} ${x(-21)} ${n(t - 5)} ${x(-21)} ${n(t + 3)}C${x(-20)} ${n(t + 14)} ${x(-14)} ${n(w - 5)} ${x(-13)} ${n(w)}C${x(-13)} ${n(w + 6)} ${x(-17)} -3 ${x(-17)} 3Q0 13 ${x(17)} 3C${x(17)} -3 ${x(13)} ${n(w + 6)} ${x(13)} ${n(w)}C${x(14)} ${n(w - 5)} ${x(20)} ${n(t + 14)} ${x(21)} ${n(t + 3)}C${x(21)} ${n(t - 5)} 13 ${n(t - 5)} 7 ${n(t - 6)}Q0 ${n(t + 1)} -7 ${n(t - 6)}Z`;
    return under + legs.map((l, i) => leg(l, oneEach && i === 0 ? far : near)).join('') + limb(shade(skin, 0.9), at(neck, p.head, 0.05), at(neck, p.head, 0.65), 5.4, 4.8)
      + `<path transform="translate(${n(hip[0])} ${n(hip[1])}) rotate(${n(lean)})" d="${trunk}" fill="${top}"/>`
      + headOf(p.head, lean, 'front', false, me) + (p.bell ? kettlebell(p.bell) : '') + arms.map(a => arm(a, near)).join('');
  }

  const parts = 8, spot = i => { const k = i / parts * (p.trunk.length - 1), j = Math.min(p.trunk.length - 2, Math.floor(k)); return at(p.trunk[j], p.trunk[j + 1], k - j); };
  const girth = [10.4, 9.8, 9.2, 9.3, 10.2, 11.2, 11.2, 9.6, 7.6].map(v => v * g), up = unit(spot(parts - 1), p.head);
  // The toes show which way the body faces. Lying down, that isn't always to the right
  const [, knee, ankle, toe] = p.nearLeg, flip = (ankle[0] - knee[0]) * (toe[1] - ankle[1]) - (ankle[1] - knee[1]) * (toe[0] - ankle[0]) > 0;
  return under + arm(p.farArm, far) + leg(p.farLeg, far) + limb(shade(skin, 0.9), spot(parts), at(spot(parts), p.head, 0.7), 5, 4.6)
    + `<path d="${girth.slice(1).map((r, i) => taper(spot(i), spot(i + 1), girth[i], r)).join('')}" fill="${top}"/>`
    + headOf(p.head, Math.atan2(up[0], -up[1]) * 180 / Math.PI, 'side', flip, me) + leg(p.nearLeg, near) + (p.bell ? kettlebell(p.bell) : '') + arm(p.nearArm, near)
    + (mark ? markOf(p, mark) : '');
}

/** Under whatever is on the floor, or under the feet in a jump. */
function shadow(p) {
  const feet = [...p.nearLeg, ...p.farLeg], low = [...feet, ...p.nearArm, ...p.farArm, ...p.trunk].filter(q => q[1] > -13), xs = (low.length ? low : feet).map(q => q[0]);
  const l = Math.min(...xs), r = Math.max(...xs);
  return `<ellipse class="d-shadow" cx="${n((l + r) / 2)}" cy="3.5" rx="${n((r - l) / 2 + 14)}" ry="4.5"/>`;
}

// ── The angle of a joint ──────────────────────────────────
const JOINTS = {
  knee: { name: 'Knee', points: p => p.nearLeg.slice(0, 3) },
  hip: { name: 'Hip', points: p => [p.trunk.at(-1), p.nearLeg[0], p.nearLeg[1]] },
  elbow: { name: 'Elbow', points: p => p.nearArm.slice(0, 3) },
};
export const jointName = joint => JOINTS[joint].name;
export function angleOf(p, joint) {
  const [a, b, c] = JOINTS[joint].points(p), u = unit(b, a), v = unit(b, c);
  return Math.acos(Math.max(-1, Math.min(1, u[0] * v[0] + u[1] * v[1]))) * 180 / Math.PI;
}
function markOf(p, joint) {
  const points = JOINTS[joint].points(p), [a, b, c] = points, u = unit(b, a), v = unit(b, c), R = 17, sweep = u[0] * v[1] - u[1] * v[0] > 0 ? 1 : 0;
  const spot = q => `${n(q[0])} ${n(q[1])}`;
  return `<path class="d-bone" d="M${points.map(spot).join('L')}"/><path class="d-arc" d="M${spot([b[0] + u[0] * R, b[1] + u[1] * R])}A${R} ${R} 0 0 ${sweep} ${spot([b[0] + v[0] * R, b[1] + v[1] * R])}"/>`
    + points.map(q => `<circle class="d-joint" cx="${n(q[0])}" cy="${n(q[1])}" r="3"/>`).join('');
}
const LEAST_TURN = 25;
/** The joint that bends most in a demo seen from the side, with its angle through one loop. Null if there's nothing to follow. */
export function jointOf(scene, steps = 40) {
  if (!scene.pose || isFront(scene.pose(0))) return null;
  const all = Object.keys(JOINTS).map(joint => {
    const angles = Array.from({ length: steps + 1 }, (_, i) => angleOf(scene.pose(i / steps * scene.duration * 0.9999), joint));
    return { joint, angles, turn: Math.max(...angles) - Math.min(...angles) };
  }).sort((a, b) => b.turn * (b.joint === 'knee' ? 1.25 : 1) - a.turn * (a.joint === 'knee' ? 1.25 : 1));
  return all[0].turn >= LEAST_TURN ? all[0] : null;
}

/** Just the head and shoulders, for a round picture. */
export function faceSvg(standing) {
  return `<svg viewBox="-19 -180 38 38" aria-hidden="true">${drawAthlete(standing)}</svg>`;
}
export { kettlebell, mix, unit };
