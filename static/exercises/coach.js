/**
 * coach.js
 * Runs one set of any exercise from its file. It knows about reps, holds and
 * timed stretches, but nothing about particular exercises.
 *
 * update() returns { phase: 'ready' | 'work' | 'done', message, progress, ok, say?, cue?, good? }.
 * cue is for the screen; good means it's praise. A fault with `now` is mentioned
 * while it's happening, and any other once the rep is done.
 */
import { LM } from '../analysis/joint_angles.js';
import { createRepTracker } from '../analysis/reps.js';
import { createReader, MEASURES } from './measures.js';
import { repCall } from '../voice.js';

const READY_MS = 1000, STALL_MS = 500, LOST_MS = 1500, TWITCH_MS = 400;
const RISEN = 0.7;             // back up, as a share of the smallest dip that counts as trying
const BOTTOM = 0.8;            // the lowest part of a rep, where form is judged
const HOLD_BROKEN_MS = 1200, HOLD_LOST_MS = 4000, MIN_HOLD_MS = 3000;
const HOLD_FAULT_MS = 1500, HOLD_CUE_AGAIN_MS = 8000, HOLD_FIXED_MS = 700;
// Speaking up during a rep: the fault must last, so one shaky frame isn't corrected
const LIVE_MS = 300, LIVE_SPAN_MS = 200, LIVE_FRAMES = 3;
const FOCUS_SHARE = 1 / 3;      // a fault on this many reps is worth a reminder before the next set

const median = values => {
  const s = [...values].sort((a, b) => a - b), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
export const clock = s => `${Math.floor(s / 60)}:${String(Math.floor(s) % 60).padStart(2, '0')}`;

/** Every set to do, in order. */
export function roundsOf({ sets, each_side, rest_s }) {
  const sides = each_side ? ['left', 'right'] : [null];
  return Array.from({ length: sets }, (_, i) => sides.map((side, j) => ({
    set: i + 1, side, rest_s: i === 0 && j === 0 ? 0 : j > 0 ? Math.min(rest_s, 8) : rest_s,
  }))).flat();
}

export function createCoach(exercise, { view = null, side = null, limits = {} } = {}) {
  if (exercise.coaching === 'guided') return createTimer(exercise, side);
  return exercise.dose.reps ? createRepCoach(exercise, view, limits) : createHoldCoach(exercise, view, limits);
}

const resultOf = (exercise, extra) => ({ exercise: { id: exercise.id, version: exercise.version }, ...extra });

// ── Timed, without the camera ─────────────────────────────
function createTimer(exercise, side) {
  const { seconds } = exercise.dose, prompts = [...exercise.prompts].sort((a, b) => a.at_s - b.at_s);
  let start = null, next = 0, held = 0;
  return {
    update(_, t) {
      start ??= t;
      held = Math.min(seconds, (t - start) / 1000);
      let say = null;
      while (next < prompts.length && prompts[next].at_s <= held) say = prompts[next++].say.replaceAll('{side}', side ?? '');
      const done = held >= seconds;
      return { phase: done ? 'done' : 'work', message: clock(Math.ceil(seconds - held)), progress: held / seconds, ok: true, ...(say && !done && { say }) };
    },
    finish: () => resultOf(exercise, { side, target: seconds, held: Math.floor(held), faults: {} }),
  };
}

// ── What the camera-led kinds share ───────────────────────
function framing(l, view) {
  const pts = n => [l[LM[`LEFT_${n}`]], l[LM[`RIGHT_${n}`]]], [ls, rs] = pts('SHOULDER'), [lh, rh] = pts('HIP');
  const nearSide = ls.z + lh.z < rs.z + rh.z ? 'left' : 'right'; // smaller z is closer
  const sides = view === 'lateral' ? [nearSide.toUpperCase()] : ['LEFT', 'RIGHT'];
  const need = sides.flatMap(s => ['SHOULDER', 'HIP', 'KNEE', 'ANKLE'].map(j => l[LM[`${s}_${j}`]]));
  const out = message => ({ message, nearSide });
  if (!need.every(p => p.visibility > 0.5)) return out('Step fully into frame');
  const ys = need.map(p => p.y), xs = need.map(p => p.x), size = Math.hypot(Math.max(...ys) - Math.min(...ys), Math.max(...xs) - Math.min(...xs));
  if (size < 0.45) return out('Move closer');
  if (Math.max(...ys) - Math.min(...ys) > 0.88) return out('Move further away');
  const torso = Math.hypot(lh.x + rh.x - ls.x - rs.x, lh.y + rh.y - ls.y - rs.y) / 2;
  const sideOn = Math.hypot(ls.x - rs.x, ls.y - rs.y) < torso * 0.42;
  if (sideOn !== (view === 'lateral')) return out(sideOn ? 'Turn to face the camera' : 'Turn side-on to the camera');
  return out(null);
}

function createTracking(exercise, view, limits) {
  const inView = m => MEASURES[m].views.includes(view);
  const { position, reps, faults = [] } = exercise.tracking;
  const checks = position.filter(c => !c.view || c.view === view);
  const limitOf = v => (typeof v === 'string' ? limits[v] : v);
  const watched = faults.filter(f => inView(f.measure)).map(f => ({
    ...f, isBad: 'over' in f ? v => v > limitOf(f.over) : v => v < limitOf(f.under),
  }));
  const read = createReader([...checks, ...watched, ...(reps ? [reps[view]] : [])].map(x => x.measure));
  let side = null, since = null, last = -Infinity;

  /** What to say to get into position, or null. Something unseen isn't in position. */
  const positionProblem = values => checks.find(c => {
    const v = values[c.measure];
    return v == null || (c.min !== undefined && v < c.min) || (c.max !== undefined && v > c.max);
  })?.say ?? null;

  return {
    watched, positionProblem,
    get side() { return side; },
    read: (landmarks, t) => read(landmarks, t, side),
    /** Waits for them to be in frame, turned the right way and in position. */
    getReady(landmarks, t) {
      const frame = landmarks ? framing(landmarks, view) : { message: 'Step fully into frame' };
      if (!frame.message) side = frame.nearSide;
      const message = frame.message ?? positionProblem(read(landmarks, t, side));
      if (message || t - last > STALL_MS) since = null; // slow first frames don't count as holding still
      last = t;
      if (message) return { ready: false, message, progress: 0, ok: false };
      since ??= t;
      const progress = Math.min(1, (t - since) / READY_MS);
      return { ready: progress >= 1, message: 'Good. Hold still', progress, ok: true };
    },
  };
}
const waiting = ({ message, progress, ok }) => ({ phase: 'ready', message, progress, ok });

// ── Reps ──────────────────────────────────────────────────
function createRepCoach(exercise, view, limits) {
  const track = createTracking(exercise, view, limits), rule = exercise.tracking.reps[view], target = exercise.dose.reps;
  const counter = createRepTracker(), reps = [], faults = {};
  const live = track.watched.filter(f => f.now);
  let t0 = null, frames = [], down = false, reached = 0, lastSeen = 0, lastDown = 0;
  let cued = null;     // said during this rep
  let lastCue = null;  // said during or after the rep before

  function judge() {
    const values = (f, set) => set.map(x => x.values[f.measure]).filter(v => v != null);
    const depthOf = f => f.values[rule.measure] ?? 0, depth = Math.max(...frames.map(depthOf));
    const bottom = frames.filter(f => depthOf(f) >= depth * BOTTOM);
    return {
      depth,
      found: track.watched.filter(f => {
        const seen = values(f, f.during === 'peak' ? frames : bottom);
        return seen.length > 0 && f.isBad(f.during === 'peak' ? Math.max(...seen) : median(seen));
      }),
    };
  }

  /** The fault to mention right now, if any: the most important one, once it has lasted. */
  function faultNow(t) {
    if (cued) return null;
    const recent = frames.filter(f => f.t > t - LIVE_MS);
    for (const f of live) {
      const seen = recent.filter(x => x.values[f.measure] != null);
      if (seen.length === 0 || !f.isBad(seen.at(-1).values[f.measure])) continue;
      const lasted = seen.length >= LIVE_FRAMES && seen.at(-1).t - seen[0].t >= LIVE_SPAN_MS && f.isBad(median(seen.map(x => x.values[f.measure])));
      // A more important fault that is just starting goes first. The same words two reps running would nag
      return lasted && f.id !== lastCue ? f : null;
    }
    return null;
  }

  function finishRep() {
    const { depth, found } = judge(), fixedNow = cued && !found.some(f => f.id === cued) ? cued : null;
    const better = fixedNow || (lastCue && !cued && !found.some(f => f.id === lastCue));
    reps.push({ depth: Math.round(depth * 100) / 100, faults: found.map(f => f.id), ...(fixedNow && { fixed: fixedNow }) });
    for (const f of found) faults[f.id] = (faults[f.id] ?? 0) + 1;
    // Anything already said during the rep, or in the one before, isn't said again now
    const after = !cued && found[0] && found[0].id !== lastCue && reps.length < target ? found[0] : null;
    lastCue = after?.id ?? cued;
    cued = null; frames = []; reached = 0;
    if (after) return { say: `${reps.length}. ${after.cue}`, cue: after.cue };
    const count = repCall(reps.length, target);
    return better && found.length === 0 ? { say: `${count.replace(/\.$/, '')}. Better.`, cue: 'Better', good: true } : { say: count };
  }

  return {
    update(landmarks, t) {
      if (t0 === null) {
        const s = track.getReady(landmarks, t);
        if (!s.ready) return waiting(s);
        t0 = lastSeen = t;
        return { phase: 'work', message: `0 of ${target}`, progress: 0, ok: true, say: exercise.tracking.start_say };
      }
      const status = extra => ({ phase: reps.length >= target ? 'done' : 'work', message: `${reps.length} of ${target}`, progress: reps.length / target, ok: true, ...extra });
      const values = landmarks ? track.read(landmarks, t) : {}, value = values[rule.measure] ?? null;
      if (value !== null) lastSeen = t;
      else if (t - lastSeen > LOST_MS) return status({ message: "I can't see you", ok: false });
      if (value !== null) {
        down = value >= (down ? rule.up_at : rule.down_at);
        reached = Math.max(reached, value);
        if (down) { frames.push({ t, values }); lastDown = t; }
      }
      if (counter.update(t - t0, value !== null && down)) { const said = finishRep(); return status(said); }
      if (value !== null && down) {
        const f = faultNow(t);
        if (f) { cued = f.id; return status({ say: f.now, cue: f.now }); }
      }
      if (value !== null && !down && value < rule.tried_at * RISEN) {
        const missed = reached >= rule.tried_at && reached < rule.down_at;
        // A finished rep is counted a moment after rising. Anything still here later was a twitch
        if (reached < rule.down_at || t - lastDown > TWITCH_MS) { reached = 0; frames = []; cued = null; }
        if (missed) return status({ say: "Not low enough to count. Go lower only if it's comfortable.", cue: 'Not low enough to count' });
      }
      return status();
    },
    finish() {
      const focus = track.watched.find(f => (faults[f.id] ?? 0) >= Math.max(2, reps.length * FOCUS_SHARE));
      return resultOf(exercise, { view, side: track.side, target, reps, faults, ...(focus && { focus: focus.id }) });
    },
  };
}

// ── Holds ─────────────────────────────────────────────────
function createHoldCoach(exercise, view, limits) {
  const track = createTracking(exercise, view, limits), target = exercise.dose.seconds, faults = {};
  let t0 = null, lastIn = 0, lastSeen = 0, called = 0;
  let badSince = {}, badTold = {}, cuedAt = -Infinity, cued = null, goodSince = null;
  const held = () => (t0 === null ? 0 : (lastIn - t0) / 1000);

  function restart() {
    t0 = null; called = 0; badSince = {}; badTold = {}; cuedAt = -Infinity; cued = null; goodSince = null;
    for (const id in faults) delete faults[id];
  }

  return {
    update(landmarks, t) {
      if (t0 === null) {
        const s = track.getReady(landmarks, t);
        if (!s.ready) return waiting(s);
        t0 = lastIn = lastSeen = t;
        return { phase: 'work', message: clock(target), progress: 0, ok: true, say: exercise.tracking.start_say };
      }
      const values = landmarks ? track.read(landmarks, t) : {};
      const seen = Object.values(values).some(v => v != null), inPosition = seen && !track.positionProblem(values);
      if (seen) lastSeen = t;
      if (inPosition) lastIn = t;
      // Being lost for a moment is tracking trouble, not the end of the hold
      const broken = seen ? t - lastIn > HOLD_BROKEN_MS : t - lastSeen > HOLD_LOST_MS;
      if (broken && held() * 1000 < MIN_HOLD_MS) { restart(); return { phase: 'ready', message: track.positionProblem(values) ?? 'Step fully into frame', progress: 0, ok: false }; }

      let say = null, cue = null, good = false;
      if (inPosition) for (const f of track.watched) {
        const v = values[f.measure];
        if (v == null) continue;
        if (!f.isBad(v)) { badSince[f.id] = null; badTold[f.id] = false; continue; }
        badSince[f.id] ??= t;
        if (t - badSince[f.id] < HOLD_FAULT_MS) continue;
        if (!badTold[f.id]) { badTold[f.id] = true; faults[f.id] = (faults[f.id] ?? 0) + 1; }
        if (!cue && t - cuedAt >= HOLD_CUE_AGAIN_MS) { cuedAt = t; cued = f; goodSince = null; say = cue = f.cue; }
      }
      if (cued && inPosition) {
        const v = values[cued.measure];
        goodSince = v != null && !cued.isBad(v) ? goodSince ?? t : null;
        if (goodSince !== null && t - goodSince >= HOLD_FIXED_MS) { cued = null; good = true; say ??= 'Better.'; cue ??= 'Better'; }
      }
      const left = target - held(), done = left <= 0;
      if (!say && !done && target > 15 && left <= 10 && called !== 10) { called = 10; say = 'Ten seconds left.'; }
      return { phase: done || broken ? 'done' : 'work', message: inPosition || done ? clock(Math.ceil(Math.max(0, left))) : seen ? track.positionProblem(values) : "I can't see you", progress: Math.min(1, held() / target), ok: inPosition, ...(say && { say }), ...(cue && { cue }), ...(good && { good }) };
    },
    finish: () => resultOf(exercise, { view, side: track.side, target, held: Math.floor(Math.min(target, held())), faults }),
  };
}
