/**
 * baseline.js
 * A person's own flat and rounded back, and how far between the two they get
 * during a squat. Experimental: reported as a measurement and never rated.
 */
import { summarise } from './outline.js';

const STORAGE_KEY = 'ms_spine';
const PARTS = ['stand', 'flat', 'round'];
const REGIONS = ['total', 'lower', 'upper'];
const MIN_GAP = 15;        // degrees between flat and rounded
const MIN_REGION_GAP = 6;  // the same, for half of the back
const usable = c => REGIONS.every(r => Number.isFinite(c?.[r]));

// ── Storage ───────────────────────────────────────────────
/** @returns {{stand, flat, round, recordedAt: string, delegate: string}|null} each part is {curve, points, lean} */
export function getSpine() {
  try {
    const s = JSON.parse(localStorage.getItem(STORAGE_KEY));
    return s && PARTS.every(p => usable(s[p]?.curve) && Array.isArray(s[p].points)) && s.round.curve.total - s.flat.curve.total >= MIN_GAP ? s : null;
  } catch { return null; }
}
export const saveSpine = s => localStorage.setItem(STORAGE_KEY, JSON.stringify(s));
export const clearSpine = () => localStorage.removeItem(STORAGE_KEY);

// ── Making a baseline ─────────────────────────────────────
const HOLD_MS = 2000, MIN_FRAMES = 12, STEADY_DEG = 8, LOST_MS = 500;
const BENT = 35, UPRIGHT = 15, SAME_HEIGHT = 12;

const STEPS = [
  { key: 'stand', label: 'Stand tall', say: 'Stand side-on, tall and still.',
    check: lean => (Math.abs(lean) > UPRIGHT ? 'Stand up tall' : null) },
  { key: 'flat', label: 'Flat back', say: 'Now push your hips back and bend forward with a flat back. Hold it there.',
    check: lean => (lean < BENT ? 'Bend forward with a flat back' : null) },
  { key: null, label: 'Stand up', say: 'Good. Stand back up.',
    check: lean => (lean > UPRIGHT + 5 ? 'Stand back up' : null) },
  { key: 'round', label: 'Rounded back', say: 'Now bend forward to the same height and let your back round. Hold it there.',
    check: (lean, flat) => (lean < BENT ? 'Bend forward and round your back'
      : lean < flat.lean - SAME_HEIGHT ? 'Bend a little further' : lean > flat.lean + SAME_HEIGHT ? 'Come up a little' : null) },
];
const FIX = {
  noBody: 'Step fully into frame', notSide: 'Turn side-on to the camera', arm: 'Move your arm clear of your back',
  outline: "I can't see your back clearly", blank: "I can't see your back clearly",
};
const HOLD_TEXT = { stand: 'Stand tall and hold still', flat: 'Keep your back flat and hold', round: 'Keep your back rounded and hold' };

/** Hands-free: moves on by itself once each position has been held steadily. */
export function createBaselineScan() {
  const parts = {};
  let step = 0, held = [], lastGood = -Infinity;

  return {
    get step() { return step; },
    get label() { return STEPS[step]?.label ?? null; },
    get instruction() { return STEPS[step]?.say ?? null; },
    /**
     * @param {Object} frame - from measureBack()
     * @returns {{message: string, progress: number, ok: boolean, done: boolean}}
     */
    update(frame, now) {
      const result = (message, progress = 0, ok = false) => ({ message, progress, ok, done: step >= STEPS.length });
      if (frame.reason) {
        if (now - lastGood > LOST_MS) held = [];
        return result(FIX[frame.reason]);
      }
      lastGood = now;
      const { key, check } = STEPS[step];
      const problem = check(frame.lean, parts.flat);
      if (problem) { held = []; return result(problem); }
      if (key) {
        held.push({ ...frame, now });
        const leans = () => held.map(f => f.lean);
        while (Math.max(...leans()) - Math.min(...leans()) > STEADY_DEG) held.shift();
        const progress = Math.min((now - held[0].now) / HOLD_MS, held.length / MIN_FRAMES);
        if (progress < 1) return result(HOLD_TEXT[key], progress, true);
        parts[key] = summarise(held, key === 'stand');
      }
      held = [];
      step++;
      return result('Done', 1, true);
    },
    /** @returns {{baseline: Object}|{problem: string}} */
    finish(delegate) {
      const gap = parts.round.curve.total - parts.flat.curve.total;
      if (gap < MIN_GAP || gap < 3 * Math.max(parts.flat.spread, parts.round.spread)) {
        return { problem: 'Your flat and rounded backs looked too alike to compare. Try again in fitted clothing, and round your back as far as is comfortable.' };
      }
      const round3 = v => Math.round(v * 1000) / 1000;
      const keep = ({ curve, points, lean }) => ({ curve, lean, points: points.map(p => ({ u: round3(p.u), d: round3(p.d) })) });
      return { baseline: { stand: keep(parts.stand), flat: keep(parts.flat), round: keep(parts.round), recordedAt: new Date().toISOString(), delegate } };
    },
  };
}

// ── Using it in a squat ───────────────────────────────────
/** 0 = the person's own flat back, 100 = their fully rounded back. Null when a region barely moves. */
function percentOf(curve, { flat, round }, region) {
  const gap = round.curve[region] - flat.curve[region];
  return gap < (region === 'total' ? MIN_GAP : MIN_REGION_GAP) ? null : ((curve[region] - flat.curve[region]) / gap) * 100;
}
const quantile = (values, q) => [...values].sort((a, b) => a - b)[Math.min(values.length - 1, Math.floor(values.length * q))];
const median = values => {
  const s = [...values].sort((a, b) => a - b), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const MIN_REP_FRAMES = 3, MIN_CLEAR = 0.5;

/**
 * @param {{t: number, curve?: Object, reason?: string}[]} frames - taken at the bottom of the squat
 * @param {{start: number, end: number}[]} reps - as rated, so numbering matches the replay
 * @returns {{total, lower, upper, reps: (number|null)[]}|{problem: string}} percentages for the typical rep
 */
export function measureRounding(frames, reps, baseline) {
  const perRep = reps.map(rep => {
    const inRep = frames.filter(f => f.t >= rep.start && f.t <= rep.end), clear = inRep.filter(f => f.curve);
    if (clear.length < MIN_REP_FRAMES || clear.length < inRep.length * MIN_CLEAR) return null;
    // Near the most rounded moment, but not a single stray frame
    return Object.fromEntries(REGIONS.map(r => [r, quantile(clear.map(f => percentOf(f.curve, baseline, r)), 0.75)]));
  });
  const good = perRep.filter(Boolean);
  if (good.length === 0) {
    const arm = frames.filter(f => f.reason === 'arm').length > frames.length / 2;
    return { problem: arm ? 'an arm was in front of your back' : 'your back could not be seen clearly' };
  }
  const typical = r => (good[0][r] === null ? null : Math.round(median(good.map(g => g[r]))));
  return { total: typical('total'), lower: typical('lower'), upper: typical('upper'), reps: perRep.map(r => r && Math.round(r.total)) };
}

/** Steps of 5, because the outline isn't exact enough for more. */
export const shownPercent = v => Math.max(0, Math.min(100, Math.round(v / 5) * 5));
