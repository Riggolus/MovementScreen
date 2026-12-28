/**
 * back_log.js
 * The shape of the back during a side-on set, from the outline of the body.
 * Reported as a measurement and never rated.
 */
import { shapeOf, bendText } from '../spine/back_shape.js';
import { measureRounding, shownPercent } from '../spine/baseline.js';
import { whyUnclear } from '../spine/back_tests.js';

const MIN_FRAMES = 5, MIN_CLEAR = 0.3;
const PART_MS = 5000, MIN_SPAN_MS = 12000; // the start and end of a hold, as in the plank test
/** Most a healthy trunk moves in a plank: see PLANK_HIPS in back_ratings.js. */
export const STEADY_DEG = 14;
const KEEP_STANDING = 60;

const median = v => [...v].sort((a, b) => a - b)[v.length >> 1];
const total = frames => median(frames.map(f => f.curve.total));

export function createBackLog(baseline = null) {
  let held = [], standing = [], reps = [];

  /** Null when the back was never looked for, such as from the front. */
  function finish() {
    const bottoms = reps.flatMap(r => r.frames), all = held.length ? held : bottoms;
    if (all.length === 0) return null;
    const clear = all.filter(f => f.curve);
    if (clear.length < MIN_FRAMES || clear.length < all.length * MIN_CLEAR) return { problem: whyUnclear(all) };
    const compare = (a, b, keys) => ({ change: Math.round(total(b) - total(a)), shapes: [shapeOf(keys[0], a), shapeOf(keys[1], b)] });
    if (held.length) {
      const from = clear[0].t, to = clear.at(-1).t;
      const first = clear.filter(f => f.t <= from + PART_MS), last = clear.filter(f => f.t >= to - PART_MS);
      const enough = to - from >= MIN_SPAN_MS && first.length >= MIN_FRAMES && last.length >= MIN_FRAMES;
      return enough ? { kind: 'hold', ...compare(first, last, ['start', 'end']) } : { kind: 'hold', shapes: [shapeOf('hold', clear)] };
    }
    const upright = standing.filter(f => f.curve);
    const own = baseline && measureRounding(bottoms, reps, baseline);
    // Arms at the sides often hide the back while standing
    const seen = upright.length >= MIN_FRAMES ? compare(upright, clear, ['standing', 'bottom']) : { bend: Math.round(total(clear)), shapes: [shapeOf('bottom', clear)] };
    return { kind: 'reps', ...seen, ...(own && !own.problem && { percent: shownPercent(own.total) }) };
  }

  return {
    hold(t, back) { if (back) held.push({ ...back, t }); },
    stand(t, back) { if (back) { standing.push({ ...back, t }); if (standing.length > KEEP_STANDING) standing.shift(); } },
    /** The lowest part of a finished rep. */
    rep(frames) { if (frames.length) reps.push({ start: frames[0].t, end: frames.at(-1).t, frames }); },
    reset() { held = []; standing = []; reps = []; },
    finish,
  };
}

/** One line about it, or null. */
export function backLine(back) {
  if (!back) return null;
  if (back.problem) return `Back not measured: ${back.problem}`;
  if (back.kind === 'hold') {
    if (back.change === undefined) return null; // too short to compare
    return Math.abs(back.change) < STEADY_DEG ? 'Back kept its shape' : `Back ${back.change > 0 ? 'rounded' : 'sank'} by ${Math.abs(back.change)}° during the set`;
  }
  if (back.percent !== undefined) return `Back up to ${back.percent}% rounded at the bottom`;
  if (back.change === undefined) return `Back at the bottom: ${bendText(back.bend)}`;
  return Math.abs(back.change) < STEADY_DEG ? 'Back kept its shape' : `Back ${back.change > 0 ? 'rounded' : 'arched'} by ${Math.abs(back.change)}° on the way down`;
}
