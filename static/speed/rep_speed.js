/**
 * rep_speed.js
 * How fast each rep was lifted, from the height of the shoulder nearest the phone. For
 * weights held at the chest or on the shoulders, seen from the side. It draws nothing.
 *
 * Only averages over the whole lift: a phone sees too few pictures a second, with too
 * much jitter, for the highest speed, force or power within one.
 */
import { LM } from '../analysis/joint_angles.js';
import { createBodyScale } from '../analysis/body_measurements.js';

const G = 9.81;
/** Share of body weight that moves in a squat. The shins and feet, about 12%, hardly do. */
const MOVING_BODY = 0.88;
const TAIL_MS = 1200;     // a rep is counted before they are fully upright, so keep watching
const SMOOTH_MS = 140;    // each way
/**
 * Timed from this far above the lowest point to this far below the highest. Exactly when a lift
 * starts and stops is lost in the jitter, more so in slow reps. These points are clear, on a tape
 * measure in a video too. It leaves out the slowest part, so a bar speed sensor shows a little less.
 */
export const EDGE_CM = 2;
const SETTLE_MS = 1000;   // to finish standing up. Shifting about later isn't part of it
const DOWN = 0.6, UP = 0.3, MIN_RISE_CM = 15; // shares of how far down they go, from the top
const MAX_GAP_MS = 180, MIN_FPS = 12;
export const MIN_LOSS_REPS = 4;

const median = v => [...v].sort((a, b) => a - b)[v.length >> 1];
const mean = v => v.reduce((s, x) => s + x, 0) / v.length;

/** Height at each moment, from a curve (a parabola) through the moments around it. A straight line would flatten fast lifts. */
function smooth(path) {
  return path.map(({ t }) => {
    const near = path.filter(p => Math.abs(p.t - t) <= SMOOTH_MS).map(p => [(p.t - t) / SMOOTH_MS, p.cm]);
    const sum = (power, of = () => 1) => near.reduce((n, p) => n + p[0] ** power * of(p), 0), cm = p => p[1];
    const [n, a, b, c, d] = [0, 1, 2, 3, 4].map(k => sum(k)), [y0, y1, y2] = [0, 1, 2].map(k => sum(k, cm));
    // Least squares, solved for the height at t itself
    const all = n * (b * d - c * c) - a * (a * d - b * c) + b * (a * c - b * b);
    return { t, cm: near.length < 4 || Math.abs(all) < 1e-6 ? y0 / n : (y0 * (b * d - c * c) - a * (y1 * d - y2 * c) + b * (y1 * c - y2 * b)) / all };
  });
}

/**
 * @param {{t: number, cm: number}[]} path - height over time, in ms and cm
 * @param {number} until - when the set ended. Putting the weight down after it isn't part of a rep
 * @returns {({cm: number, s: number}|null)[]} each lift; null when the picture stuttered during it
 */
export function liftsIn(path, until = Infinity) {
  if (path.length < 10) return [];
  const p = smooth(path), sorted = p.filter(x => x.t <= until).map(x => x.cm).sort((a, b) => a - b), at = share => sorted[Math.floor((sorted.length - 1) * share)];
  const top = at(0.9), range = top - at(0.02), lifts = [];
  if (range < MIN_RISE_CM) return [];
  for (let i = 0; i < p.length; i++) {
    if (p[i].cm > top - range * DOWN) continue;
    let low = i, end = i;
    while (end < p.length && p[end].cm < top - range * UP) { if (p[end].cm < p[low].cm) low = end; end++; }
    if (end === p.length) break; // never came back up
    let high = end;
    for (let j = end; j < p.length && p[j].t - p[end].t < SETTLE_MS && p[j].cm > top - range * UP; j++) if (p[j].cm > p[high].cm) high = j;
    // Last time leaving the bottom, so a pause isn't counted, and first time reaching the top
    const start = p[low].cm + EDGE_CM, finish = p[high].cm - EDGE_CM;
    let from = low, to = end;
    for (let j = low; j < end; j++) if (p[j].cm < start) from = j;
    while (to > from + 1 && p[to - 1].cm >= finish) to--;
    while (to < high && p[to].cm < finish) to++;
    const crossing = (a, b, cm) => a.t + ((b.t - a.t) * (cm - a.cm)) / (b.cm - a.cm || 1);
    const t0 = crossing(p[from], p[from + 1], start), t1 = crossing(p[to - 1], p[to], finish);
    const steady = path.slice(from + 1, to + 1).every((x, j) => x.t - path[from + j].t <= MAX_GAP_MS);
    lifts.push(steady && t1 > t0 ? { cm: finish - start, s: (t1 - t0) / 1000 } : null);
    i = end;
  }
  return lifts;
}

/**
 * Follows a whole workout. Call add() once per camera frame.
 * @param {Object} lengths - body lengths in cm, for turning the picture into distances
 */
export function createSpeedLog(lengths) {
  const sets = [];
  let endedAt = null;

  return {
    /** @param {{set: number, working: boolean, started: boolean, side: 'left'|'right'|null}} now - set: how many are finished. started: in position, so the reps have begun */
    add(landmarks, t, { set, working, started, side }) {
      if (working) endedAt = null; else endedAt ??= t;
      const index = working ? set : set - 1;
      if (!landmarks || !side || index < 0 || (!working && t - endedAt > TAIL_MS)) return;
      const s = sets[index] ??= { path: [], scale: createBodyScale(lengths), until: t };
      if (working) s.until = t;
      const { plausible } = s.scale.update(landmarks, 1, side), shoulder = landmarks[LM[`${side.toUpperCase()}_SHOULDER`]];
      if (plausible && (started || !working) && shoulder.visibility > 0.5) s.path.push({ t, y: -shoulder.y });
    },
    /**
     * @param {number[]} counted - how many reps the app counted in each set
     * @returns {{reps: ({cm, s}|null)[], fps: number, counted: number, problem: string|null}[]}
     */
    finish(counted) {
      return counted.map((n, i) => {
        const s = sets[i], none = problem => ({ reps: [], fps: 0, counted: n, problem });
        if (!s || s.path.length < 10) return none('unseen');
        const fps = Math.round(1000 / median(s.path.slice(1).map((p, j) => p.t - s.path[j].t)));
        const { samples } = s.scale;
        if (samples.length < 10) return { ...none('scale'), fps };
        if (fps < MIN_FPS) return { ...none('slow'), fps };
        const perCm = median(samples), round = (v, d) => Math.round(v * d) / d;
        // Anything after the last counted rep is putting the weight down
        const lifts = liftsIn(s.path.map(p => ({ t: p.t, cm: p.y / perCm })), s.until).slice(0, n).map(r => r && { cm: round(r.cm, 10), s: round(r.s, 100) });
        return { reps: lifts, fps, counted: n, problem: lifts.some(Boolean) ? null : 'unseen' };
      });
    },
  };
}

/** Average speed of a lift, in m/s. */
export const speedOf = ({ cm, s }) => cm / 100 / s;
/** Average power, in watts: of the weight alone, and with the part of the body that moves too. */
export const powerOf = (rep, loadKg, bodyKg = null) => ({
  weight: loadKg * G * speedOf(rep),
  total: bodyKg ? (loadKg + bodyKg * MOVING_BODY) * G * speedOf(rep) : null,
});
/** How much slower the last two reps were than the fastest, 0 to 1. One rep alone is too uncertain. */
export function slowdownOf(reps) {
  const speeds = reps.filter(Boolean).map(speedOf);
  return speeds.length < MIN_LOSS_REPS || !reps.slice(-2).every(Boolean) ? null : Math.max(0, 1 - mean(speeds.slice(-2)) / Math.max(...speeds));
}

/** @param {Object} checks - what was measured another way: { 'set-rep': { cm, s } } */
export function errorsOf(sets, checks) {
  const pairs = Object.entries(checks).flatMap(([key, c]) => { const [i, j] = key.split('-').map(Number), rep = sets[i]?.reps[j]; return rep && c.cm > 0 && c.s > 0 ? [[rep, c]] : []; });
  if (!pairs.length) return null;
  const off = read => { const each = pairs.map(([rep, c]) => read(rep) / read(c) - 1); return { typical: mean(each.map(Math.abs)), bias: mean(each) }; };
  return { reps: pairs.length, distance: off(r => r.cm), time: off(r => r.s), speed: off(speedOf) };
}
