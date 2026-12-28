/**
 * back_shape.js
 * The measured shape of the back, kept with a result so it can be drawn.
 *
 * A shape is how far the outline bulges from a straight line between its two
 * ends, hip end first, in torso lengths. Positive is rounded. Taking that line
 * away keeps the bend the same and lets different moments be laid on top of
 * each other.
 */
import { shownPercent } from './baseline.js';

const KEPT = 17;
export const SPAN = 0.8; // the part of the back that is measured, in torso lengths
const median = values => {
  const s = [...values].sort((a, b) => a - b), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

/** @param {{u: number, d: number}[]} points - from measureBack() */
function bulge(points) {
  const a = points[0], b = points.at(-1);
  return Array.from({ length: KEPT }, (_, i) => {
    const p = points[Math.round((i * (points.length - 1)) / (KEPT - 1))];
    return p.d - (a.d + ((b.d - a.d) * (p.u - a.u)) / (b.u - a.u));
  });
}

/** The typical shape over some frames, or null when none of them has one. */
export function shapeOf(key, frames) {
  const seen = frames.filter(f => f.curve && f.points?.length > 2);
  if (seen.length === 0) return null;
  const all = seen.map(f => bulge(f.points));
  return {
    key,
    total: Math.round(median(seen.map(f => f.curve.total)) * 10) / 10,
    d: all[0].map((_, i) => Math.round(median(all.map(s => s[i])) * 1000) / 1000),
  };
}

const NEAREST = 3;
/**
 * The back at its typical rounding in a squat or hinge, with the person's own
 * flat and rounded back to compare it with.
 * @param {{total: number, reps: (number|null)[]}|{problem: string}} rounding - from measureRounding()
 */
export function roundingShapes(frames, reps, baseline, rounding) {
  if (!rounding || rounding.problem) return [];
  const { flat, round } = baseline, gap = round.curve.total - flat.curve.total;
  const off = f => Math.abs(((f.curve.total - flat.curve.total) / gap) * 100 - rounding.total);
  const counted = frames.filter(f => f.curve && reps.some((r, i) => rounding.reps[i] !== null && f.t >= r.start && f.t <= r.end));
  const now = shapeOf('now', counted.sort((a, b) => off(a) - off(b)).slice(0, NEAREST));
  const own = [shapeOf('flat', [flat]), shapeOf('round', [round])];
  return now && own.every(Boolean) ? [...own, now] : [];
}

const STRAIGHT = 5; // degrees the outline can't tell from a straight line
export const bendText = total => (Math.abs(total) < STRAIGHT ? 'nearly straight' : `${Math.round(Math.abs(total))}° ${total > 0 ? 'rounded' : 'hollow'}`);

/** How a moment compares: a share of their own range when that's known, otherwise degrees. */
export function backText(total, shapes = []) {
  const at = key => shapes.find(s => s.key === key)?.total, flat = at('flat'), round = at('round');
  return round > flat ? `${shownPercent(((total - flat) / (round - flat)) * 100)}% rounded` : bendText(total);
}

// ── Drawing ───────────────────────────────────────────────
// Flat and rounded match the baseline chart
const LOOK = {
  flat:    { name: 'Your flat back',    color: '#f47230', dash: true },
  round:   { name: 'Your rounded back', color: '#00b894', dash: true },
  now:     { name: 'This test',         color: 'var(--text)' },
  rounded: { name: 'Most rounded',      color: '#00b894' },
  arched:  { name: 'Most arched',       color: '#257de0' },
  start:   { name: 'Start',             color: '#257de0' },
  end:     { name: 'End',               color: '#f47230' },
  hold:    { name: 'Your hold',         color: 'var(--text)' },
  standing: { name: 'Standing',         color: '#257de0' },
  bottom:  { name: 'At the bottom',     color: '#f47230' },
};
export const isShape = s => s?.key in LOOK && Number.isFinite(s.total) && Array.isArray(s.d) && s.d.length === KEPT && s.d.every(Number.isFinite);
const COMPARED = [['now', 'flat'], ['rounded', 'arched'], ['start', 'end'], ['standing', 'bottom']];

/** @param {{key, total, d: number[]}[]} [shapes] */
export function backShapeHtml(shapes = []) {
  if (shapes.length === 0) return '';
  const W = 320, X0 = 20, WIDE = W - 2 * X0, unit = WIDE / SPAN, PAD = 12;
  const all = shapes.flatMap(s => s.d), top = Math.max(0, ...all), bottom = Math.min(0, ...all);
  const boost = (top - bottom) * unit * 2 > 150 ? 1 : 2;
  const y0 = PAD + top * unit * boost, floor = y0 - bottom * unit * boost + PAD;
  const at = s => s.d.map((d, i) => `${(X0 + (WIDE * i) / (KEPT - 1)).toFixed(1)},${(y0 - d * unit * boost).toFixed(1)}`);
  const pair = COMPARED.map(keys => keys.map(k => shapes.find(s => s.key === k))).find(p => p.every(Boolean));
  const detail = s => (LOOK[s.key].dash ? '' : `: ${backText(s.total, shapes)}`);
  const words = shapes.map(s => LOOK[s.key].name + detail(s));
  return `
    <figure class="back-shape">
      <svg viewBox="0 0 ${W} ${(floor + 18).toFixed(0)}" role="img" aria-label="Shape of your back from hips to shoulders. ${words.join('. ')}">
        <line x1="${X0}" x2="${W - X0}" y1="${y0}" y2="${y0}" class="back-shape-line"/>
        ${pair ? `<polygon class="back-shape-gap" points="${[...at(pair[0]), ...at(pair[1]).reverse()].join(' ')}"/>` : ''}
        ${shapes.map(s => `<polyline fill="none" style="stroke:${LOOK[s.key].color}" stroke-width="${LOOK[s.key].dash ? 2 : 3.5}" ${LOOK[s.key].dash ? 'stroke-dasharray="5 5"' : ''} stroke-linejoin="round" stroke-linecap="round" points="${at(s).join(' ')}"/>`).join('')}
        ${[['Hips', X0, 'start'], ['Lower back', W * 0.34, 'middle'], ['Upper back', W * 0.64, 'middle'], ['Shoulders', W - 4, 'end']].map(([t, x, a]) => `<text x="${x}" y="${(floor + 13).toFixed(0)}" text-anchor="${a}">${t}</text>`).join('')}
      </svg>
      <figcaption>
        <span class="back-shape-key">${shapes.map((s, i) => `<span><i style="border-top:${LOOK[s.key].dash ? '2px dashed' : '4px solid'} ${LOOK[s.key].color}"></i>${words[i]}</span>`).join('')}</span>
        Side view with your back facing up. The thin line is perfectly straight.${boost > 1 ? ' Bends are drawn at twice their size so they are easier to see.' : ''}
      </figcaption>
    </figure>`;
}
