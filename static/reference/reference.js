/**
 * reference.js
 * A coach's own reps as the pattern to compare with, for one exercise.
 *
 * Reps are lined up by how deep the person is, separately for the way down and
 * the way up, never by time or by where the joints are. So someone slower,
 * shallower or of another height is compared at the same point of the movement.
 *
 * Record: { version, exercise, recorded_at, active, lean_allowance, margins: { family: number },
 *           views: { anterior | lateral: { measure, from, step, reps: [Rep], side?, replay? } } }
 *         replay holds joint positions as text, about 50 KB a view. Never video
 *         extra: { view, replay }  a view the camera can't judge form from, filmed only for the demo
 *         demo: a guide.demo made from the recording by demo_from.js, or null to keep the drawn one
 * Rep:    { depth, seconds, start, bottom, end, use, faults: [id], down: { measure: [value | null] }, up: { ... } }
 *         a value for each level: from, from + step, ...
 */

import { toBase64, fromBase64 } from '../data/binary.js';
import { isDemo } from '../exercises/schema.js';

const VERSION = 1;
export const MIN_REPS = 3;             // usable reps needed before a view is compared
/** The measures of how deep a rep is, and the distance between levels. */
export const STEP = { knee_bend: 8, hip_drop: 0.04, arm_pull: 0.1, trunk_lean: 5, hip_lift: 2, elbow_up: 0.1, hands_up: 0.08,
  elbow_bend: 8, arm_lower: 10, hand_up: 0.08, hips_low: 0.04, stand_up: 8, hip_open: 8, hip_close: 5, hips_rise: 0.08, arms_out: 8, hands_apart: 0.2, hands_out: 0.2, knees_over: 0.05, tilt: 2, legs_apart: 4, knees_apart: 0.05, reach: 0.06 };
/** Beyond the coach's deepest rep of these, more lean may be right. In the others the body should stay as it was. */
const OPEN_ENDED = ['knee_bend', 'hip_drop'];
/** One leg's depth is the same thing on the other side: hip_drop_left is stored as hip_drop. */
export const depthMeasure = measure => measure.replace(/_(left|right|\{side\})$/, '');
const TURNED = 0.92;                   // this share of the deepest point or less is on the way up
const BOTTOM = 0.8;                    // as in coach.js
const MIN_FRAMES = 3, MAX_LEVELS = 40;

/**
 * What can be compared, and how much difference is allowed until the coach changes it.
 * About the same as the screening limits, apart from trunk lean and heels, which are first guesses.
 * even: left and right should match, so the coach's own small lean or shift isn't taught to anyone.
 * reach: how far a rep goes is part of the technique, so stopping short of the coach's is a fault. Not used for
 *        how low someone goes, which depends on their hips and ankles.
 * end: only means something at the end of the movement, so it's compared there.
 * pair: left and right are the same thing, so a recording of one side is used for both.
 * neutral: 0 is already good form, so a coach on the far side of 0 doesn't make the check stricter.
 */
export const FAMILIES = {
  trunk_lean:   { label: 'Trunk lean', unit: '°', scale: 1, margin: 12, measures: ['trunk_lean'] },
  heel_rise:    { label: 'Heel height', unit: '% of shin length', scale: 100, margin: 0.3, measures: ['heel_rise'] },
  knee_cave:    { label: 'Knees moving inward', unit: '% of hip width', scale: 100, margin: 0.08, neutral: true, pair: ['knee_cave_left', 'knee_cave_right'], measures: ['knee_cave_left', 'knee_cave_right', 'knee_cave_both'] },
  knee_outside: { label: 'Knees drifting outward', unit: '% of torso length', scale: 100, margin: 0.1, neutral: true, pair: ['knee_outside_left', 'knee_outside_right'], measures: ['knee_outside_left', 'knee_outside_right', 'knee_outside_both'] },
  hip_shift:    { label: 'Weight shifting sideways', unit: '% of hip width', scale: 100, margin: 0.22, even: true, measures: ['hip_shift'] },
  side_lean:    { label: 'Shoulders leaning sideways', unit: '°', scale: 1, margin: 7, even: true, measures: ['side_lean'] },
  knee_inside:  { label: 'Knee moving inward', unit: '% of torso length', scale: 100, margin: 0.08, neutral: true, pair: ['knee_inside_left', 'knee_inside_right'], measures: ['knee_inside_left', 'knee_inside_right', 'knee_inside_both'] },
  knee_bend:    { label: 'Knee bend', unit: '°', scale: 1, margin: 15, measures: ['knee_bend'] },
  hip_line:     { label: 'Hips dropping or lifting', unit: '°', scale: 1, margin: 10, measures: ['hip_sag', 'hip_sag_knees', 'plank_sag'] },
  hip_bend:     { label: 'Hips stopping short', unit: '°', scale: 1, margin: 10, end: true, measures: ['hip_bend'] },
  hands_uneven: { label: 'One hand lower', unit: '% of torso length', scale: 100, margin: 0.12, even: true, measures: ['hands_uneven'] },
  press_height: { label: 'Hands stopping lower', unit: '% of torso length', scale: 100, margin: 0.2, reach: true, measures: ['hands_up'] },
  trunk_rise:   { label: 'Body lifting with the weight', unit: '°', scale: 1, margin: 10, neutral: true, measures: ['trunk_rise'] },
  pull_height:  { label: 'Elbow stopping lower', unit: '%', scale: 100, margin: 0.15, reach: true, measures: ['arm_pull'] },
};
const isReach = fault => fault.during === 'peak' && !!FAMILIES[familyOf(fault.measure)]?.reach;
const isEnd = fault => !!FAMILIES[familyOf(fault.measure)]?.end;
/** Which faults a recording says something about. */
export const isCompared = fault => (fault.during === 'bottom' && familyOf(fault.measure) !== null && !FAMILIES[familyOf(fault.measure)].reach) || isReach(fault);
const DEFAULT_MARGINS = Object.freeze(Object.fromEntries(Object.entries(FAMILIES).map(([k, f]) => [k, f.margin])));
/** How far to lean over a row is partly preference, so it starts looser. */
const START_WITH = { 'single-arm-row': { trunk_lean: 15 } };
export const familyOf = measure => Object.keys(FAMILIES).find(k => FAMILIES[k].measures.includes(measure)) ?? null;
/** What the parts of a rep are called, for each measure of depth. The middle ones are for halfway there and back. */
const DOWN_UP = { down: 'going down', bottom: 'at the bottom', up: 'coming up', halfDown: 'halfway down', halfUp: 'halfway up' };
const PARTS = {
  hip_lift: { down: 'while lifting', bottom: 'at the top', up: 'while lowering', halfDown: 'halfway up', halfUp: 'halfway back down' },
  hands_up: { down: 'while pressing', bottom: 'at the top', up: 'while lowering', halfDown: 'halfway up', halfUp: 'halfway back down' },
  arm_pull: { down: 'while pulling', bottom: 'at the top', up: 'while lowering', halfDown: 'halfway through the pull', halfUp: 'halfway back down' },
};
export const partsOf = measure => PARTS[depthMeasure(measure)] ?? DOWN_UP;

const isNumber = v => typeof v === 'number' && Number.isFinite(v);
const isObject = v => v !== null && typeof v === 'object' && !Array.isArray(v);
const median = v => { const s = [...v].sort((a, b) => a - b), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const round = v => Math.round(v * 1000) / 1000 + 0; // never -0

/** Tells the way down from the way up, one frame at a time. */
export function createTurn() {
  let deepest = 0;
  return {
    next(depth) { deepest = Math.max(deepest, depth); return depth >= deepest * TURNED ? 'down' : 'up'; },
    reset() { deepest = 0; },
  };
}

// ── Recording ─────────────────────────────────────────────
/** @param {{t, depth, way: 'down' | 'up', values}[]} path - every frame of one rep */
export function summariseRep(path, rule, faults = []) {
  const step = STEP[depthMeasure(rule.measure)], depth = Math.max(...path.map(f => f.depth));
  const levels = Math.min(MAX_LEVELS, Math.floor((depth - rule.tried_at) / step) + 1);
  const measures = Object.keys(path[0].values).filter(m => familyOf(m) && m !== rule.measure);
  const along = way => Object.fromEntries(measures.map(m => {
    const seen = path.filter(f => f.way === way && f.values[m] != null);
    return [m, Array.from({ length: levels }, (_, i) => {
      let sum = 0, total = 0;
      for (const f of seen) {
        const w = 1 - Math.abs(f.depth - (rule.tried_at + i * step)) / step;
        if (w > 0) { sum += w; total += w * f.values[m]; }
      }
      return sum > 0 ? round(total / sum) : null;
    })];
  }));
  const at = f => Math.round(f.t);
  return { depth: round(depth), start: at(path[0]), bottom: at(path.find(f => f.depth === depth)), end: at(path.at(-1)), seconds: Math.round((path.at(-1).t - path[0].t) / 100) / 10, use: true, faults, down: along('down'), up: along('up') };
}

const BOTH = ['anterior', 'lateral'];
/** The views to record: those the camera checks, then the other one for the demo. On the floor, the front shows little but a head. */
export const recordingViews = ({ guide, tracking }) => [...guide.views, ...(tracking.on_floor ? [] : BOTH.filter(v => !guide.views.includes(v)))];
/** The same exercise, set up to record it: a few reps from each view, without corrections. */
export function recordingOf(exercise, reps = 5) {
  return { ...exercise, dose: { sets: recordingViews(exercise).length, reps, rest_s: 20 },
    tracking: { ...exercise.tracking, start_say: 'Recording. Use your best technique, at a steady pace.', back: 'none' } };
}
/** Holds need another kind of recording. */
export const canRecord = exercise => !!exercise.tracking?.reps;

const REPLAY = { t: Uint32Array, xy: Int16Array, vis: Uint8Array }, JOINTS = 33, AROUND_MS = 600;
/** Only the reps, without the walk into place before them. */
export function packReplay({ aspect, mirrored, t, xy, vis }, reps) {
  const from = t.findIndex(x => x >= reps[0].start - AROUND_MS), to = t.findLastIndex(x => x <= reps.at(-1).end + AROUND_MS) + 1;
  if (from < 0 || to - from < 2) return null;
  return { aspect, mirrored, t: toBase64(t.slice(from, to)), xy: toBase64(xy.slice(from * JOINTS * 2, to * JOINTS * 2)), vis: toBase64(vis.slice(from * JOINTS, to * JOINTS)) };
}
/** For mountReplay(), or null when there is none or it's damaged. The recording still works without it. */
export function openReplay(view) {
  try {
    const { aspect, mirrored, ...text } = view.replay, out = Object.fromEntries(Object.entries(REPLAY).map(([k, Type]) => [k, fromBase64(text[k], Type)])), n = out.t.length;
    return aspect > 0 && n > 1 && out.xy.length === n * JOINTS * 2 && out.vis.length === n * JOINTS && view.reps.every(r => [r.start, r.bottom, r.end].every(isNumber)) ? { aspect, mirrored: !!mirrored, ...out } : null;
  } catch { return null; }
}

/**
 * @param {{step, result}[]} done - from createWorkout(), with recordings switched on
 * @param {{segments?: Object[], leanAllowance?: number}} [more] - segments from createReplayRecorder(), each with the number of its set
 * @returns {Object|null} null when no rep was recorded
 */
export function draftFrom(exercise, done, { segments = [], leanAllowance = 0, now = new Date() } = {}) {
  const views = {};
  let extra = null;
  for (const [i, { step, result }] of done.entries()) {
    if (result.filmed) {
      const segment = segments.find(s => s.set === i), replay = segment && packReplay(segment, [result.filmed]);
      if (replay) extra = { view: step.view, replay };
      continue;
    }
    const reps = (result.reps ?? []).map(r => r.path).filter(Boolean), { tried_at, ...rule } = exercise.tracking.reps[step.view], measure = depthMeasure(rule.measure);
    if (!reps.length) continue;
    const segment = segments.find(s => s.set === i), replay = segment && packReplay(segment, reps);
    views[step.view] = { measure, from: tried_at, step: STEP[measure], reps, side: result.side ?? null, ...(replay && { replay }) };
  }
  if (!Object.keys(views).length) return null;
  return { version: VERSION, exercise: exercise.id, recorded_at: now.toISOString(), active: false, lean_allowance: leanAllowance, margins: { ...DEFAULT_MARGINS, ...START_WITH[exercise.id] }, views, ...(extra && { extra }) };
}

// ── Reading ───────────────────────────────────────────────
const usable = view => view?.reps.filter(r => r.use) ?? [];
export const isReady = (record, view) => usable(record?.views[view]).length >= MIN_REPS;

/** The normal value at each level, over the reps in use. */
function pathOf(view, way, measure) {
  const family = FAMILIES[familyOf(measure)], reps = usable(view), same = family.pair ?? [measure];
  const levels = Math.max(0, ...reps.flatMap(r => same.map(m => r[way][m]?.length ?? 0)));
  return Array.from({ length: levels }, (_, i) => {
    const at = same.flatMap(m => {
      const seen = reps.map(r => r[way][m]?.[i]).filter(isNumber);
      return seen.length * 2 >= reps.length && seen.length > 0 ? [median(seen)] : [];
    });
    if (!at.length) return null;
    if (family.even) return 0;
    const middle = at.reduce((a, b) => a + b, 0) / at.length;
    return family.neutral ? Math.max(0, middle) : middle;
  });
}

/**
 * Between levels it blends. Past the deepest one it knows nothing about a squat, apart from the first step. In a row the
 * body shouldn't move however high the elbow goes, and lifting it makes the pull measure as higher than it was.
 */
function valueAt(view, path, depth) {
  const k = (depth - view.from) / view.step, last = path.findLastIndex(v => v !== null);
  if (k < 0 || last < 0 || (k > last + 1 && OPEN_ENDED.includes(view.measure))) return null;
  const lo = Math.min(last, Math.floor(k)), hi = Math.min(last, lo + 1), a = path[lo], b = path[hi];
  return a === null || b === null ? a ?? b : a + (b - a) * Math.min(1, k - lo);
}

/** The biggest difference between the reps in use, at any one level. Null when it wasn't seen. */
export function variationIn(record, family) {
  if (FAMILIES[family].reach) {
    const depths = Object.values(record.views).filter(v => FAMILIES[family].measures.includes(v.measure)).flatMap(v => usable(v).map(r => r.depth));
    return depths.length > 1 ? Math.max(...depths) - Math.min(...depths) : null;
  }
  const spreads = Object.values(record.views).flatMap(view => ['down', 'up'].flatMap(way => FAMILIES[family].measures.flatMap(m => {
    const reps = usable(view).map(r => r[way][m] ?? []);
    return Array.from({ length: Math.max(0, ...reps.map(r => r.length)) }, (_, i) => reps.map(r => r[i]).filter(isNumber)).filter(v => v.length > 1).map(v => Math.max(...v) - Math.min(...v));
  })));
  return spreads.length ? Math.max(...spreads) : null;
}

/** How far the coach's own reps went. */
export const usualDepth = (record, viewName) => median(usable(record.views[viewName]).map(r => r.depth));

/** The coach's normal values halfway down, at the bottom and halfway up. Null when it wasn't seen. */
export function outlineOf(record, viewName, measure) {
  const view = record.views[viewName], depth = usualDepth(record, viewName), half = view.from + (depth - view.from) / 2;
  const [down, up] = ['down', 'up'].map(way => pathOf(view, way, measure));
  const out = [valueAt(view, down, half), valueAt(view, down, depth), valueAt(view, up, half)];
  return out.includes(null) ? null : out;
}

/** The recording to use for an exercise: its own, or else its parent's, as a variation is the same movement. */
export const techniqueOf = ({ id, parent }, find) => find(id) ?? (parent ? find(parent) : null) ?? null;

/** What createCoach() compares each rep with, or null when there's nothing to use for this view. */
export function referenceFor(record, viewName, leanAllowance = 0) {
  if (!record || !isReady(record, viewName)) return null;
  const view = record.views[viewName], paths = new Map();
  const path = (way, measure) => {
    const key = `${way} ${measure}`;
    if (!paths.has(key)) paths.set(key, pathOf(view, way, measure));
    return paths.get(key);
  };
  // Longer thighs or a shorter back need more lean to stay balanced
  const extra = { trunk_lean: Math.max(0, leanAllowance - (record.lean_allowance ?? 0)) };
  const normal = (measure, depth, way) => valueAt(view, path(way, measure), depth);
  const allowed = (measure, direction) => record.margins[familyOf(measure)] + (direction === 'over' ? extra[familyOf(measure)] ?? 0 : 0);
  const usual = usualDepth(record, viewName), depthFamily = familyOf(view.measure), reach = FAMILIES[depthFamily]?.reach ? usual - record.margins[depthFamily] : null;
  return {
    measure: view.measure,
    /** The most a value may be at this depth, or with 'under' the least. Null when that isn't known. */
    limit(measure, depth, way, direction = 'over') {
      const v = normal(measure, depth, way);
      return v === null ? null : direction === 'over' ? v + allowed(measure, 'over') : v - allowed(measure, 'under');
    },
    /** How far a rep has to go, where that is part of the technique. */
    reach,
    /** The same for what's compared at the end of the movement: the most it may be there. */
    atEnd(measure) {
      const v = normal(measure, usual, 'down');
      return v === null ? null : v + allowed(measure, 'over');
    },
    /** How much too short a finished rep was, for a fault about that. Null for any other. last: its deepest frames. */
    short(fault, deepest, last) {
      if (isReach(fault)) return fault.measure === view.measure ? reach - deepest : null;
      if (!isEnd(fault)) return null;
      const seen = last.map(f => f.values[fault.measure]).filter(isNumber), most = this.atEnd(fault.measure);
      return seen.length >= MIN_FRAMES && most !== null ? median(seen) - most : null;
    },
    covers: isCompared,
    /** How far past the allowed difference, or null when it can't be compared. Over 0 is a fault. */
    excess(fault, values, depth, way) {
      if (isReach(fault) || isEnd(fault)) return null; // only known once the rep is over
      const v = values[fault.measure], usual = v == null ? null : normal(fault.measure, depth, way);
      return usual === null ? null : 'over' in fault ? v - usual - allowed(fault.measure, 'over') : usual - v - allowed(fault.measure, 'under');
    },
  };
}

/**
 * Where in a finished rep each fault went past the reference, if it did.
 * @param {{depth, past: Object}[]} path - past holds excess() for each fault id
 * @returns {{id, part, by}[]} part is null when it's about the whole rep
 */
export function pastReference(path, faults, reference) {
  const deepest = Math.max(...path.map(f => f.depth)), low = f => f.depth >= deepest * BOTTOM;
  const first = path.findIndex(low), last = path.findLastIndex(low);
  const parts = { down: path.slice(0, first), bottom: path.slice(first, last + 1), up: path.slice(last + 1) };
  return faults.flatMap(fault => {
    const { id } = fault, short = reference.short(fault, deepest, parts.bottom);
    if (short !== null) return short > 0 ? [{ id, part: null, by: round(short) }] : [];
    const worst = Object.entries(parts).map(([part, frames]) => {
      const seen = frames.map(f => f.past[id]).filter(v => v != null);
      return { id, part, by: seen.length >= MIN_FRAMES ? median(seen) : -Infinity };
    }).sort((a, b) => b.by - a.by)[0];
    return worst.by > 0 ? [{ ...worst, by: round(worst.by) }] : [];
  });
}

/** "8°" or "12% of hip width" */
export function amount(measure, value) {
  const { scale, unit } = FAMILIES[familyOf(measure)];
  return `${Math.round(value * scale)}${unit}`;
}

/** The exercise with the coach's own demo in place of the drawn one, which is kept as `drawn`. */
export function withDemo(exercise, record) {
  const { drawn, ...guide } = exercise.guide, first = drawn ?? guide.demo; // the one shown until now may be from an older recording
  if (!record?.demo) return drawn ? { ...exercise, guide: { ...guide, demo: first } } : exercise;
  return { ...exercise, guide: { ...guide, demo: record.demo, drawn: first } };
}

// ── Keeping it ────────────────────────────────────────────
const KEY = 'ms_references'; // part of a backup, like other settings

/** A record the app can rely on, or null. It may come from a restored backup, or later a server. */
export function readReference(raw) {
  const values = v => Array.isArray(v) && v.length <= MAX_LEVELS && v.every(x => x === null || isNumber(x));
  const along = v => isObject(v) && Object.entries(v).every(([m, list]) => familyOf(m) && values(list));
  const isRep = r => isObject(r) && isNumber(r.depth) && isNumber(r.seconds) && typeof r.use === 'boolean' && Array.isArray(r.faults) && r.faults.every(f => typeof f === 'string') && along(r.down) && along(r.up);
  const ok = isObject(raw) && raw.version === VERSION && typeof raw.exercise === 'string' && !Number.isNaN(Date.parse(raw.recorded_at)) && isNumber(raw.lean_allowance)
    && isObject(raw.margins) && Object.keys(FAMILIES).every(k => raw.margins[k] === undefined || (isNumber(raw.margins[k]) && raw.margins[k] >= 0))
    && isObject(raw.views) && Object.entries(raw.views).every(([name, v]) => ['anterior', 'lateral'].includes(name) && isObject(v) && Object.hasOwn(STEP, v.measure) && isNumber(v.from) && v.step === STEP[v.measure] && Array.isArray(v.reps) && v.reps.every(isRep));
  if (!ok) return null;
  const { demo, extra, ...rest } = raw, known = isDemo(demo) ? { demo } : demo === null ? { demo } : {};
  // Recordings from before something could be compared have no margin for it
  return { ...rest, ...known, ...(isObject(extra) && BOTH.includes(extra.view) && isObject(extra.replay) && { extra }), active: raw.active === true, margins: { ...DEFAULT_MARGINS, ...raw.margins } };
}

function readAll() {
  try { const all = JSON.parse(localStorage.getItem(KEY)); return isObject(all) ? all : {}; } catch { return {}; }
}
export function getReference(exercise) {
  const all = readAll();
  return Object.hasOwn(all, exercise) ? readReference(all[exercise]) : null;
}
export const saveReference = record => localStorage.setItem(KEY, JSON.stringify({ ...readAll(), [record.exercise]: record }));
export function deleteReference(exercise) {
  const { [exercise]: _, ...rest } = readAll();
  localStorage.setItem(KEY, JSON.stringify(rest));
}
