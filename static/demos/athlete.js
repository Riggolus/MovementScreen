/**
 * athlete.js
 * The person in every demo: a pose drawn as a body, dressed the way the user
 * chose under Me. Poses come from scenes.js and the exercise files.
 */
const KEY = 'ms_athlete';
/** The first of each is what people start with, so new choices don't change anyone's athlete. */
export const CHOICES = {
  build: { part: 'Body', title: 'Build', options: { medium: 'Medium', slim: 'Slim', broad: 'Broad' } },
  skin: { part: 'Body', title: 'Skin', options: { brown: '#9a5a38', lightest: '#f6d3b8', light: '#e3ab82', tan: '#c5855a', deep: '#6f3f28', deepest: '#4a2a1c' } },
  hair: { part: 'Head', title: 'Hair', options: { bun: 'Bun', short: 'Short', buzz: 'Buzz cut', curls: 'Curls', afro: 'Afro', bob: 'Bob', long: 'Long', tail: 'Ponytail', braids: 'Braids', scarf: 'Headscarf', none: 'None' } },
  hairColour: { part: 'Head', title: 'Hair or headscarf colour', options: { black: '#2a1712', brown: '#6b3b1f', ginger: '#b5651d', blonde: '#e2b765', grey: '#9a9da6', white: '#eeeaf2', pink: '#c2417c', teal: '#2f7f86' } },
  beard: { part: 'Head', title: 'Facial hair', options: { none: 'None', beard: 'Beard', moustache: 'Moustache' } },
  extra: { part: 'Head', title: 'Extras', options: { none: 'None', glasses: 'Glasses', headband: 'Headband', cap: 'Cap' } },
  top: { part: 'Clothes', title: 'Top', options: { red: '#f04e37', white: '#ffffff', purple: '#7a4fc9', green: '#1f8a70', blue: '#2a78c4', pink: '#ff8fb1', black: '#2b2833' } },
  sleeves: { part: 'Clothes', title: 'Sleeves', options: { short: 'Short', none: 'None', long: 'Long' } },
  shorts: { part: 'Clothes', title: 'Shorts or leggings', options: { navy: '#1d2a5b', charcoal: '#33363d', burgundy: '#8a2f4d', teal: '#2f7f86', grey: '#c9cedb', purple: '#5b3a9c' } },
  legs: { part: 'Clothes', title: 'Length', options: { short: 'Shorts', knee: 'To the knee', long: 'Leggings' } },
  shoes: { part: 'Clothes', title: 'Shoes', options: { white: '#ffffff', black: '#2b2833', red: '#f04e37', blue: '#2a78c4', green: '#1f8a70' } },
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
const n = v => v.toFixed(1), n2 = v => v.toFixed(3), mix = (a, b, k) => a + (b - a) * k, at = (a, b, k) => [mix(a[0], b[0], k), mix(a[1], b[1], k)];
const unit = (a, b) => { const d = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1; return [(b[0] - a[0]) / d, (b[1] - a[1]) / d]; };
/** A darker shade, for the arm and leg further away. */
const shade = (hex, k) => `#${[1, 3, 5].map(i => Math.round(parseInt(hex.slice(i, i + 2), 16) * k).toString(16).padStart(2, '0')).join('')}`;

/** The outline around circles, [centre, radius], for a trunk turned partly to the viewer. */
function hull(circles) {
  const all = circles.flatMap(([[x, y], r]) => Array.from({ length: 16 }, (_, i) => [x + r * Math.cos(i * Math.PI / 8), y + r * Math.sin(i * Math.PI / 8)])).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const edge = points => { const out = []; for (const p of points) { while (out.length > 1 && (out.at(-1)[0] - out.at(-2)[0]) * (p[1] - out.at(-2)[1]) - (out.at(-1)[1] - out.at(-2)[1]) * (p[0] - out.at(-2)[0]) <= 0) out.pop(); out.push(p); } return out.slice(0, -1); };
  return `M${[...edge(all), ...edge(all.reverse())].map(([x, y]) => `${n(x)} ${n(y)}`).join('L')}Z`;
}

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

// Each hairstyle is what's behind the head and what's over it, from the front and the side.
// The skull is 8.8 wide and 11 high each way. Hair has to reach past it all round, or skin shows at the edge.
const cap = (c, line = -3.6) => `<path d="M-9.7 1A9.7 12.3 0 0 1 9.7 1C9 ${line + 1} 6.5 ${line - 2.2} 0 ${line - 2.2}S-9 ${line + 1} -9.7 1Z" fill="${c}"/>`;
const sideCap = c => `<path d="M8.9 -4.9A9.7 12.3 0 0 0 0 -12.3A9.7 12.3 0 0 0 -8.3 6.5Q-5 8 -3.8 3.5C-3.4 -2.4 1 -5 8.9 -4.9Z" fill="${c}"/>`;
const dots = (c, r, points) => points.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${c}"/>`).join('');
const plait = (c, points) => points.map(([x, y], i) => `<ellipse cx="${x}" cy="${y}" rx="${(3.1 - i * 0.22).toFixed(1)}" ry="2.9" fill="${c}"/>`).join('');
const HAIR = {
  bun: { front: c => [dots(c, 5.6, [[0, -15]]), cap(c)], side: c => [dots(c, 5.6, [[-11, -8]]), sideCap(c)] },
  short: { front: c => ['', cap(c)], side: c => ['', sideCap(c)] },
  buzz: {
    front: c => ['', `<path d="M-9.1 -1A9.1 11.4 0 0 1 9.1 -1C8.6 -5 6.5 -7.6 0 -7.6S-8.6 -5 -9.1 -1Z" fill="${c}"/>`],
    side: c => ['', `<path d="M7.6 -6.6A9.1 11.4 0 0 0 0 -11.4A9.1 11.4 0 0 0 -8.3 4.6Q-5.4 4.4 -4.6 0C-4 -4.4 1 -6.8 7.6 -6.6Z" fill="${c}"/>`],
  },
  curls: { front: c => [dots(c, 5.6, [[-8, -7], [-4, -12], [3, -13], [8, -8], [-10, -1], [10, -1]]), cap(c)], side: c => [dots(c, 5.8, [[-8, -7], [-3, -12], [4, -11], [-10, 0], [-8, 5]]), sideCap(c)] },
  afro: {
    front: c => [`<ellipse cy="-6" rx="17" ry="15.5" fill="${c}"/>`, cap(c)],
    side: c => [`<ellipse cx="-3.5" cy="-6" rx="16" ry="15.5" fill="${c}"/>`, sideCap(c)],
  },
  bob: {
    front: c => [`<path d="M-10.8 -2C-11.6 -17 11.6 -17 10.8 -2L12 9Q6 12.5 0 12.5T-12 9Z" fill="${c}"/>`, cap(c)],
    side: c => [`<path d="M5 -10.6C-8 -17 -13.4 -6 -12.6 10Q-6 13.5 -0.5 10.5L-1 -2Z" fill="${c}"/>`, sideCap(c)],
  },
  long: {
    front: c => [`<path d="M-10.8 -2C-11.6 -17 11.6 -17 10.8 -2L12 17Q0 22 -12 17Z" fill="${c}"/>`, cap(c)],
    side: c => [`<path d="M5 -10.6C-8 -17 -13.4 -6 -14.4 17Q-8 21 -2 17L-1 -2Z" fill="${c}"/>`, sideCap(c)],
  },
  tail: {
    front: c => [`<path d="M2 -12C13 -17 18 -2 12 12C12 2 9 -4 3 -6Z" fill="${c}"/>`, cap(c)],
    side: c => [`<path d="M-5 -11C-19 -15 -21 3 -16 14C-13 6 -11 1 -7 -1Z" fill="${c}"/>`, sideCap(c)],
  },
  braids: {
    front: c => [[-1, 1].map(s => plait(c, [[10 * s, 4], [11.2 * s, 9], [11.8 * s, 14], [12 * s, 19], [12 * s, 23.5]])).join(''), `${cap(c)}<path d="M0 -12.3V-5.8" stroke="#0003" stroke-width=".9"/>`],
    side: c => ['', `${sideCap(c)}${plait(c, [[-6.6, 6], [-7.4, 11], [-7.8, 16], [-7.6, 20.5]])}`],
  },
  scarf: {
    front: c => [`<path d="M-11.6 -2C-12 6 -12.6 10 -15 15.5Q-14 20 0 22.5T15 15.5C12.6 10 12 6 11.6 -2Z" fill="${c}"/>`, `<path fill-rule="evenodd" d="M0 -13C13.4 -13 13.4 12.4 0 14C-13.4 12.4 -13.4 -13 0 -13ZM0 -7C-8 -6.4 -7.5 8 0 9.5C7.5 8 8 -6.4 0 -7Z" fill="${c}"/>`],
    side: c => [`<path d="M-9 0L-12 20Q2 25 9.5 17L5 6Z" fill="${c}"/>`, `<path d="M7.4 -9C1 -16 -13 -13 -12.2 1C-11.6 10 -4 15 5 12.6C1.4 8 1 -3 7.4 -9Z" fill="${c}"/>`],
  },
  none: { front: () => ['', ''], side: () => ['', ''] },
};
const INK = '#24140f';
const FACE = {
  front: `<circle cx="-3.2" cy="1" r="1.05" fill="${INK}"/><circle cx="3.2" cy="1" r="1.05" fill="${INK}"/><path d="M-2.6 5Q0 7.2 2.6 5" fill="none" stroke="${INK}" stroke-width="1.1" stroke-linecap="round"/>`,
  side: `<circle cx="5.4" cy="0" r="1.05" fill="${INK}"/><path d="M4 5.2Q5.6 6.4 7 5" fill="none" stroke="${INK}" stroke-width="1.1" stroke-linecap="round"/>`,
};
const BEARD = {
  none: { front: () => '', side: () => '' },
  beard: {
    front: c => `<path d="M-9.1 -0.5C-9.4 8 -5 12.4 0 12.4S9.4 8 9.1 -0.5C8 2.4 6 2.9 3.6 2.7Q0 1.9 -3.6 2.7C-6 2.9 -8 2.4 -9.1 -0.5Z" fill="${c}"/>`,
    side: c => `<path d="M-3.4 1C-3.6 8 0.4 12.4 3.4 11.6C6.8 10.6 9 7.4 8.9 3.2C7 2.2 5 2.4 3 3.2C0.6 4 -1.6 3.4 -3.4 1Z" fill="${c}"/>`,
  },
  moustache: {
    front: c => `<path d="M0 2.7C-2.4 2 -4.2 3 -5 5C-3 5.3 -1.2 5 0 4.1C1.2 5 3 5.3 5 5C4.2 3 2.4 2 0 2.7Z" fill="${c}"/>`,
    side: c => `<path d="M8.9 2.9C6.4 2.2 4.4 3 3.6 5C5.6 5.2 7.6 4.8 8.8 4.2Z" fill="${c}"/>`,
  },
};
const EXTRA = {
  none: { front: () => '', side: () => '' },
  glasses: {
    front: () => `<g fill="#ffffff55" stroke="${INK}" stroke-width="1"><rect x="-6.6" y="-1.9" width="5.6" height="5.2" rx="2"/><rect x="1" y="-1.9" width="5.6" height="5.2" rx="2"/><path d="M-1 0H1M-6.6 0L-9 -0.8M6.6 0L9 -0.8" fill="none"/></g>`,
    side: () => `<g fill="#ffffff55" stroke="${INK}" stroke-width="1"><rect x="3.4" y="-2.8" width="4.8" height="5.2" rx="2"/><path d="M3.4 -1L-3.6 -1.4" fill="none"/></g>`,
  },
  headband: {
    front: c => `<path d="M-9.9 -2.4C-6 -5.4 6 -5.4 9.9 -2.4L9.5 -5.8C6 -8.8 -6 -8.8 -9.5 -5.8Z" fill="${c}"/>`,
    side: c => `<path d="M8.9 -3.6C3 -4.6 -5 -3.4 -10 0.4L-9.9 -3C-5 -6.8 2 -8.2 8 -7.2Z" fill="${c}"/>`,
  },
  cap: {
    front: c => `<path d="M-10.2 -3.6A10.2 11.2 0 0 1 10.2 -3.6Q0 -6.4 -10.2 -3.6Z" fill="${c}"/><path d="M-8.6 -4.2Q0 -7.6 8.6 -4.2Q7 -1.5 0 -1.9T-8.6 -4.2Z" fill="${shade(c, 0.8)}"/>`,
    side: c => `<path d="M9.4 -4.4C9 -18 -10.6 -18 -10.3 -1.6Q0 -5.4 9.4 -4.4Z" fill="${c}"/><path d="M5.4 -6Q13 -6.6 17.6 -2.8Q11 -3.2 5 -3.5Z" fill="${shade(c, 0.8)}"/>`,
  },
};
const colour = (key, me) => CHOICES[key].options[me[key]];

function headOf([x, y], tilt, facing, flip, me) {
  const c = colour('hairColour', me), scarf = me.hair === 'scarf', capped = me.extra === 'cap' && !scarf, wear = scarf && me.extra !== 'glasses' ? 'none' : me.extra;
  if (facing === 'behind') { // all hair, with the neck showing below it
    const [back, over] = HAIR[me.hair].front(c), bald = me.hair === 'none';
    return `<g transform="translate(${n(x)} ${n(y)}) rotate(${n(tilt)})">${back}<ellipse rx="8.8" ry="11" fill="${colour('skin', me)}"/>${bald ? '' : `<ellipse cy="-1.4" rx="9.8" ry="10.6" fill="${scarf ? colour('top', me) : c}"/>`}${over}</g>`;
  }
  // High hair doesn't fit under a cap
  const [behind, over] = HAIR[capped && ['bun', 'afro'].includes(me.hair) ? (me.hair === 'bun' ? 'short' : 'curls') : me.hair][facing](c);
  return `<g transform="translate(${n(x)} ${n(y)}) rotate(${n(tilt)})${flip ? ' scale(-1 1)' : ''}">${behind}<ellipse rx="8.8" ry="11" fill="${colour('skin', me)}"/>${BEARD[me.beard][facing](scarf ? CHOICES.hairColour.options.black : c)}${FACE[facing]}${over}${EXTRA[wear][facing](colour('top', me))}</g>`;
}
const kettlebell = ([x, y], turn = 0) => `<g transform="translate(${n(x)} ${n(y)}) rotate(${n(turn)})"><path d="M-5 1C-8 -9 8 -9 5 1" fill="none" stroke="#2b1c4d" stroke-width="3"/><circle cy="6" r="8.5" fill="#2b1c4d"/></g>`;

/** Poses facing the camera hold both arms, and usually both legs, as one line. */
export const isFront = p => !p.farArm.length;
/** One side of a line drawn from the left hand or foot to the right, from the body outwards. */
const halves = (line, keep) => { const half = line.length / 2; return [line.slice(0, half).reverse().slice(-keep), line.slice(half).slice(-keep)]; };

/** @param {string|null} mark - a joint to show the angle of, for side views */
export function drawAthlete(p, mark = null, me = getLook()) {
  const g = GIRTH[me.build], skin = colour('skin', me), top = colour('top', me), shorts = colour('shorts', me);
  const shoe = colour('shoes', me), sleeve = { none: 0, short: 0.5, long: 1 }[me.sleeves], hem = { short: 0.58, knee: 0.98, long: 1 }[me.legs];
  /** Colours of a limb: 0 near, 1 further away, which is darker. */
  const toned = k => (k === 0 ? { skin, top, shorts, shoe } : { skin: shade(skin, mix(1, 0.76, k)), top: shade(top, mix(1, 0.82, k)), shorts: shade(shorts, mix(1, 0.72, k)), shoe: me.shoes === 'white' ? shade('#ffffff', mix(1, 0.86, k)) : shade(shoe, mix(1, 0.76, k)) });
  const near = toned(0), far = toned(1), gear = p.gear ?? { under: '', far: '', over: '', top: '' };
  const front = isFront(p), hip = p.trunk[0], neck = p.trunk.at(-1);
  const limb = (fill, a, b, ra, rb, k = g) => `<path d="${taper(a, b, ra * k, rb * k)}" fill="${fill}"/>`;
  const leg = ([h, knee, ankle, toe], c) => {
    const calf = at(knee, ankle, 0.3), u = unit(ankle, toe), heel = front ? ankle : [ankle[0] - u[0] * 3, ankle[1] - u[1] * 3 + 1.5];
    const long = me.legs === 'long', lower = long ? c.shorts : c.skin;
    return limb(lower, calf, ankle, 6.4, long ? 4.2 : 3.6) + limb(lower, knee, calf, 6.2, 6.4) + limb(c.shoe, heel, [toe[0], toe[1] - 1], 4.6, 3, 1)
      + limb(c.skin, h, knee, 10, 6.3) + limb(c.shorts, h, at(h, knee, hem), 10.6, mix(10.6, 7, hem) + (hem < 0.9 ? 0.4 : 0));
  };
  const cloth = c => (sleeve === 1 ? shade(c.top, 0.9) : c.top); // or a long sleeve disappears in front of the shirt
  const arm = ([sh, elbow, wrist], c) => limb(c.skin, wrist, at(elbow, wrist, 1.16), 3.3, 3.1, 1) + limb(sleeve === 1 ? cloth(c) : c.skin, elbow, wrist, 4.6, sleeve === 1 ? 3.6 : 2.9)
    + limb(c.skin, sh, elbow, 6.2, 4.3) + (sleeve ? limb(cloth(c), sh, at(sh, elbow, sleeve), 6.8, sleeve === 1 ? 4.9 : 5.9) : '');
  const under = shadow(p) + gear.under;

  if (front) {
    const oneEach = p.farLeg.length > 0, legs = oneEach ? [p.farLeg.slice(-4), p.nearLeg.slice(-4)] : halves(p.nearLeg, 4), arms = halves(p.nearArm, 3);
    const across = Math.hypot(neck[0] - hip[0], neck[1] - hip[1]), length = Math.max(across, 34), lean = Math.atan2(neck[0] - hip[0], hip[1] - neck[1]) * 180 / Math.PI;
    const wide = Math.hypot(arms[1][0][0] - neck[0], arms[1][0][1] - neck[1]) + 4, x = v => n(v * g * wide / 21), t = -length, w = t * 0.38;
    // Shirt: shoulders, a soft waist and a straight hem. The hips belong to the shorts, which join the legs
    const hips = legs.map(l => l[0]), pelvis = [[hips[0][0], hips[0][1] - 2], [hips[1][0], hips[1][1] - 2]], seat = (Math.abs(hips[1][0] - hips[0][0]) / 2 + 9.6 * g) / g * 21 / wide, h = Math.min(18, Math.max(14.5, seat));
    const shoulder = sleeve ? 21 : 17.5;
    const trunk = `M-7 ${n(t - 6)}C-13 ${n(t - 5)} ${x(-shoulder)} ${n(t - 5)} ${x(-shoulder)} ${n(t + 3)}C${x(-shoulder + 1)} ${n(t + 16)} ${x(-15.4)} ${n(w - 8)} ${x(-15)} ${n(w)}C${x(-15)} ${n(w + 6)} ${x(-h)} -10 ${x(-h)} -4Q0 0 ${x(h)} -4C${x(h)} -10 ${x(15)} ${n(w + 6)} ${x(15)} ${n(w)}C${x(15.4)} ${n(w - 8)} ${x(shoulder - 1)} ${n(t + 16)} ${x(shoulder)} ${n(t + 3)}C${x(shoulder)} ${n(t - 5)} 13 ${n(t - 5)} 7 ${n(t - 6)}Q0 ${n(t + 1)} -7 ${n(t - 6)}Z`;
    return under + legs.map((l, i) => leg(l, oneEach ? toned(p.depth ? p.depth[i] : 1 - i) : near)).join('') + limb(shorts, ...pelvis, 10.6, 10.6) + limb(shade(skin, 0.9), at(neck, p.head, 0.05), at(neck, p.head, 0.65), 5.4, 4.8)
      // Bent over, the trunk points at the viewer and looks short
      + `<path transform="translate(${n(hip[0])} ${n(hip[1])}) rotate(${n(across < 12 ? 0 : lean)}) scale(1 ${n2(Math.max(across, 12) / length)})" d="${trunk}" fill="${top}"/>`
      + headOf(p.head, across < 12 ? 0 : lean, p.behind ? 'behind' : 'front', false, me) + (p.bell ? kettlebell(p.bell) : '') + gear.over + arms.map(a => arm(a, near)).join('') + gear.top;
  }

  if (p.angled) {
    const waist = at(hip, neck, 0.42), tilt = Math.atan2(p.head[0] - neck[0], neck[1] - p.head[1]) * 180 / Math.PI;
    const shirt = hull([[p.farArm[0], 7.4], [p.nearArm[0], 7.4], [p.farLeg[0], 9], [p.nearLeg[0], 9], [[waist[0], waist[1]], 12]].map(([c, r]) => [c, r * g]));
    return under + arm(p.farArm, far) + gear.far + leg(p.farLeg, far) + limb(shorts, p.farLeg[0], p.nearLeg[0], 10.8, 10.8) + limb(shade(skin, 0.9), neck, at(neck, p.head, 0.65), 5.4, 4.8)
      + `<path d="${shirt}" fill="${top}"/>` + leg(p.nearLeg, near) + headOf(p.head, tilt, 'front', false, me) + gear.over + arm(p.nearArm, near);
  }

  const parts = 8, spot = i => { const k = i / parts * (p.trunk.length - 1), j = Math.min(p.trunk.length - 2, Math.floor(k)); return at(p.trunk[j], p.trunk[j + 1], k - j); };
  const girth = [10.4, 9.8, 9.2, 9.3, 10.2, 11.2, 11.2, 9.6, 7.6].map(v => v * g), up = unit(spot(parts - 1), p.head);
  // The toes show which way the body faces. Lying down, that isn't always to the right
  const [, knee, ankle, toe] = p.nearLeg, flip = (ankle[0] - knee[0]) * (toe[1] - ankle[1]) - (ankle[1] - knee[1]) * (toe[0] - ankle[0]) > 0;
  return under + arm(p.farArm, far) + gear.far + leg(p.farLeg, far) + limb(shade(skin, 0.9), spot(parts), at(spot(parts), p.head, 0.7), 5, 4.6)
    + `<path d="${girth.slice(1).map((r, i) => taper(spot(i), spot(i + 1), girth[i], r)).join('')}" fill="${top}"/>`
    + headOf(p.head, Math.atan2(up[0], -up[1]) * 180 / Math.PI, 'side', flip, me) + leg(p.nearLeg, near) + (p.bell ? kettlebell(p.bell) : '') + gear.over + arm(p.nearArm, near)
    + (mark ? markOf(p, mark) : '');
}

/** Under whatever is on the floor, or under the feet in a jump. */
function shadow(p) {
  if (p.above) return '';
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
  if (!scene.pose || isFront(scene.pose(0)) || scene.pose(0).angled) return null;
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
