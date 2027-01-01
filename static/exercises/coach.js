/**
 * coach.js
 * Runs one set of any exercise from its file. It knows about reps, holds and
 * timed stretches, but nothing about particular exercises.
 *
 * update() returns { phase: 'ready' | 'work' | 'done', message, progress, ok, say?, cue?, good? }.
 * retrack asks for body tracking to be restarted, because it may be stuck.
 * cue is for the screen; good means it's praise. A fault with `now` is mentioned
 * while it's happening, and any other once the rep is done.
 */
import { LM } from '../analysis/joint_angles.js';
import { createRepTracker } from '../analysis/reps.js';
import { createReader, MEASURES } from './measures.js';
import { LOOSE } from '../spine/back_tests.js';
import { createBackLog } from './back_log.js';
import { createPace, PACE_CUE, PACE_SHOWN, paceOf } from './tempo.js';
import { repCall, numberWord } from '../voice.js';
import { createTurn, depthMeasure, pastReference, summariseRep } from '../reference/reference.js';

const READY_MS = 1000, STALL_MS = 500, LOST_MS = 1500, NEAR_MS = 1000, TWITCH_MS = 400;
const SLIP_MS = 300;            // tracking often slips for a frame or two, which shouldn't start the wait again
const RISEN = 0.7;             // back up, as a share of the smallest dip that counts as trying
const BOTTOM = 0.8;            // the lowest part of a rep, where form is judged
const SELF_LEAST_S = 3;         // less than this wasn't a set
const LAST_REP_MS = 4000;       // when time is up, a rep that has begun may be finished
const HOLD_OUT_MS = 6000, MIN_HOLD_S = 3;
const HOLD_FAULT_MS = 1500, HOLD_CUE_AGAIN_MS = 8000, HOLD_FIXED_MS = 700;
const SLACK = 0.2;             // once holding, positions may drift this much further than was needed to start
// Nobody should have to walk over to the phone, so nothing waits for ever.
// These count only the time someone is in view.
const STUCK_MS = 4000, STUCK_UPRIGHT_MS = 12000, TIME_ANYWAY_MS = 30000, GIVE_UP_MS = 60000, IDLE_MS = 25000;
// Speaking up during a rep: the fault must last, so one shaky frame isn't corrected
const LIVE_MS = 300, LIVE_SPAN_MS = 200, LIVE_FRAMES = 3;
const FOCUS_SHARE = 1 / 3;      // a fault on this many reps is worth a reminder before the next set

const median = values => {
  const s = [...values].sort((a, b) => a - b), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
export const clock = s => `${Math.floor(s / 60)}:${String(Math.floor(s) % 60).padStart(2, '0')}`;

/** Every set to do, in order. */
export function roundsOf({ sets, each_side, rest_s, first_side = 'left' }) {
  const sides = !each_side ? [null] : first_side === 'right' ? ['right', 'left'] : ['left', 'right'];
  return Array.from({ length: sets }, (_, i) => sides.map((side, j) => ({
    set: i + 1, side, rest_s: i === 0 && j === 0 ? 0 : j > 0 ? Math.min(rest_s, 8) : rest_s,
  }))).flat();
}

/** Fills in which side a set is for. */
export function forSide(exercise, side) {
  if (!side) return exercise;
  const other = side === 'left' ? 'right' : 'left';
  return JSON.parse(JSON.stringify(exercise).replaceAll('{Side}', side[0].toUpperCase() + side.slice(1)).replaceAll('{side}', side).replaceAll('{other_side}', other));
}

/**
 * reference: a coach's reps to compare with, from referenceFor()
 * record: keep the path of each rep, and count without correcting
 */
export function createCoach(file, { view = null, side = null, limits = {}, baseline = null, reference = null, record = false } = {}) {
  const exercise = forSide(file, side);
  if (exercise.coaching === 'guided') return exercise.dose.reps ? createSelfCount(exercise, side) : createTimer(exercise, side);
  if (record && !exercise.tracking.reps[view]) return createFilming(exercise, view, side);
  return exercise.tracking.reps ? createRepCoach(exercise, view, limits, side, baseline, reference, record) : createHoldCoach(exercise, view, limits, side);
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
      while (next < prompts.length && prompts[next].at_s <= held) say = prompts[next++].say;
      const done = held >= seconds;
      return { phase: done ? 'done' : 'work', message: clock(Math.ceil(seconds - held)), progress: held / seconds, ok: true, ...(say && !done && { say }) };
    },
    finish: () => resultOf(exercise, { side, target: seconds, held: Math.floor(held), faults: {} }),
  };
}

/** Reps nobody can count but them. It goes on until they say the set is done. */
function createSelfCount(exercise, side) {
  const { reps } = exercise.dose, prompts = [...exercise.prompts].sort((a, b) => a.at_s - b.at_s);
  let start = null, last = null, next = 0, over = false;
  const passed = () => (start === null ? 0 : (last - start) / 1000);
  return {
    selfCounted: true,
    setDone() { over = true; },
    update(_, t) {
      start ??= t;
      last = t;
      let say = null;
      while (next < prompts.length && prompts[next].at_s <= passed()) say = prompts[next++].say;
      return { phase: over ? 'done' : 'work', message: `${reps} reps`, progress: over ? 1 : 0, ok: true, ...(say && !over && { say }) };
    },
    /** They most likely did what was asked, and can correct it afterwards. */
    finish: () => resultOf(exercise, { side, target: reps, count: over || passed() >= SELF_LEAST_S ? reps : 0, held: Math.floor(passed()), faults: {} }),
  };
}

// ── What the camera-led kinds share ───────────────────────
const CANT_SEE_ALL = "I can't see all of you. Move further from the phone";
const CANT_SEE_KNEES = "I need to see you from your shoulders to your knees";
const EDGE = 0.01; // joints wobble a little, even at the edge

// Shoulder width over torso length. Few people lie down exactly side-on, and hips can still be judged at a diagonal
const SIDE_ON = 0.42, SIDE_ON_FLOOR = 0.6, DIAGONAL = 0.95;
const STACKED = 0.35; // facing the camera in a side plank, one shoulder is above the other

/** Is all of them in the picture, big enough and turned the right way? */
function framing(l, view, aspect, { onFloor, loose, feetOptional, oneLeg }) {
  const pts = n => [l[LM[`LEFT_${n}`]], l[LM[`RIGHT_${n}`]]], [ls, rs] = pts('SHOULDER'), [lh, rh] = pts('HIP');
  const nearSide = ls.z + lh.z < rs.z + rh.z ? 'left' : 'right'; // smaller z is closer
  const sides = view === 'lateral' ? [nearSide.toUpperCase()] : ['LEFT', 'RIGHT'];
  const need = sides.flatMap(s => ['SHOULDER', 'HIP', ...(oneLeg && view === 'anterior' && s !== oneLeg.toUpperCase() ? [] : ['KNEE', ...(feetOptional ? [] : ['ANKLE'])])].map(j => l[LM[`${s}_${j}`]]));
  const out = message => ({ message, nearSide });
  const ys = need.map(p => p.y), xs = need.map(p => p.x);
  const outside = Math.min(...xs, ...ys) < -EDGE || Math.max(...xs) > aspect + EDGE || Math.max(...ys) > 1 + EDGE;
  if (outside || !need.every(p => p.visibility > (feetOptional ? LOOSE : 0.5))) return out(feetOptional ? CANT_SEE_KNEES : CANT_SEE_ALL);
  // Someone lying down can only be as big as the picture is wide, which isn't much on an upright phone
  const height = Math.max(...ys) - Math.min(...ys), size = Math.hypot(height, Math.max(...xs) - Math.min(...xs));
  if (size < (feetOptional ? 0.1 : onFloor ? 0.15 : 0.4)) return out('Move closer');
  if (height > 0.88) return out('Move further from the phone');
  const torso = Math.hypot(lh.x + rh.x - ls.x - rs.x, lh.y + rh.y - ls.y - rs.y) / 2;
  const sideOn = Math.hypot(ls.x - rs.x, ls.y - rs.y) < torso * (view === 'anterior' ? (onFloor ? STACKED : SIDE_ON) : feetOptional || loose ? DIAGONAL : onFloor ? SIDE_ON_FLOOR : SIDE_ON);
  if (sideOn !== (view === 'lateral')) return out(sideOn ? 'Turn to face the phone' : 'Turn side-on to the phone');
  return out(null);
}

function isLevel(l) {
  if (!l) return false;
  const across = k => Math.abs(l[LM.LEFT_SHOULDER][k] + l[LM.RIGHT_SHOULDER][k] - l[LM.LEFT_HIP][k] - l[LM.RIGHT_HIP][k]);
  return across('x') > across('y');
}

/** When the outline of the back means something. */
export const backModeOf = e => e.tracking?.back ?? (e.tracking?.reps ? 'bottom' : 'steady');

function createTracking(exercise, view, limits, wantSide = null) {
  const measurable = m => MEASURES[m].views.includes(view);
  const { position, reps, faults = [], feet_optional: feetOptional = false } = exercise.tracking;
  const allow = { feetOptional, onFloor: !reps || !!exercise.tracking.on_floor, loose: !!exercise.tracking.loose_angle, oneLeg: exercise.tracking.one_leg ? wantSide : null };
  const checks = position.filter(c => !c.view || c.view === view);
  const limitOf = v => (typeof v !== 'string' ? v : v[0] === '-' ? -limits[v.slice(1)] : limits[v]);
  const watched = faults.filter(f => measurable(f.measure)).map(f => ({
    ...f, isBad: 'over' in f ? v => v > limitOf(f.over) : v => v < limitOf(f.under),
  }));
  const newReader = () => createReader([...checks, ...watched, ...(reps ? [reps[view]] : [])].map(x => x.measure), feetOptional);
  let read = newReader(), side = null, since = null, last = null, lastRight = -Infinity, inView = 0, stuckFor = 0, restarts = 0;
  const near = []; // which side looked nearer lately, as single frames can be wrong

  /** What to say to get into position, or null. Something unseen isn't in position, unless it's often hidden. */
  const positionProblem = (values, slack = 0) => checks.find(c => {
    const v = values[c.measure];
    if (v == null) return !c.if_seen;
    return (c.min !== undefined && v < c.min - Math.abs(c.min) * slack) || (c.max !== undefined && v > c.max + Math.abs(c.max) * slack);
  })?.say ?? null;

  function place(landmarks, t, aspect) {
    if (!landmarks) return 'Step fully into frame';
    const frame = framing(landmarks, view, aspect, allow);
    near.push({ t, side: frame.nearSide });
    while (near[0].t < t - NEAR_MS) near.shift();
    side = near.filter(n => n.side === 'left').length * 2 >= near.length ? 'left' : 'right';
    const values = read(landmarks, t, side);
    if (frame.message) return frame.message;
    if (wantSide && view === 'lateral' && side !== wantSide) return `Turn around, so your ${wantSide} side is nearest the phone`;
    return positionProblem(values);
  }

  return {
    watched, positionProblem,
    get side() { return side; },
    /** How long they've been in view without getting started. */
    get inView() { return inView; },
    read: (landmarks, t, back) => read(landmarks, t, side, back),
    /** Forget earlier frames, for a new attempt. */
    reset() { read = newReader(); },
    /** Waits for them to be in frame, turned the right way and in position. */
    getReady(landmarks, t, aspect) {
      const message = place(landmarks, t, aspect), gap = last === null ? 0 : t - last;
      last = t;
      if (gap > STALL_MS || (message && t - lastRight > SLIP_MS)) since = null; // slow first frames don't count as holding still
      if (!message) lastRight = t;
      if (message && since === null) {
        if (landmarks) { inView += Math.min(gap, STALL_MS); stuckFor += Math.min(gap, STALL_MS); }
        // Restarting holds up the phone for a moment, so wait longer each time, and with someone who is just not down yet
        const retrack = stuckFor > (isLevel(landmarks) ? STUCK_MS : STUCK_UPRIGHT_MS) * 2 ** restarts;
        if (retrack) { stuckFor = 0; restarts++; }
        return { ready: false, message, progress: 0, ok: false, retrack };
      }
      since ??= t;
      stuckFor = 0;
      const progress = Math.min(1, (t - since) / READY_MS);
      return { ready: !message && progress >= 1, message: 'Good. Hold still', progress, ok: true };
    },
  };
}
const waiting = ({ message, progress, ok, retrack }) => ({ phase: 'ready', message, progress, ok, ...(retrack && { retrack }) });
/** Leaves out a fault that only repeats another one, such as one knee when it's both. */
const withoutRepeats = found => found.filter(f => !found.some(o => o.id === f.unless));

// ── Filming a view for a demo ─────────────────────────────
const FILM_S_PER_REP = 5, FILM_VIEW = { anterior: 'facing the phone', lateral: 'side-on' };
/** There's no way to count reps from this side, so it goes by time. */
function createFilming(exercise, view, side) {
  const { reps } = exercise.dose, seconds = reps * Math.max(FILM_S_PER_REP, Math.ceil(exercise.guide.demo.seconds ?? 0));
  const allow = { onFloor: true, loose: true, feetOptional: false, oneLeg: null }; // someone bent over is as small as on the floor
  let since = null, start = null, last = null;
  return {
    get side() { return side; },
    update(landmarks, t, aspect) {
      last = t;
      if (start === null) {
        const message = landmarks ? framing(landmarks, view, aspect, allow).message : 'Step fully into frame';
        since = message ? null : since ?? t;
        if (message || t - since < READY_MS) return waiting({ message: message ?? 'Good. Hold still', progress: message ? 0 : (t - since) / READY_MS, ok: !message });
        start = t;
        return { phase: 'work', message: `${reps} reps, ${FILM_VIEW[view]}`, progress: 0, ok: true, say: `Recording for your demo. Do ${reps} reps ${FILM_VIEW[view]}, the same as before.` };
      }
      const held = (t - start) / 1000;
      return { phase: held >= seconds ? 'done' : 'work', message: `${reps} reps, ${FILM_VIEW[view]} · ${clock(Math.max(0, Math.ceil(seconds - held)))}`, progress: Math.min(1, held / seconds), ok: true };
    },
    finish: () => resultOf(exercise, { side, faults: {}, reps: [], ...(start !== null && { filmed: { start, end: last } }) }),
  };
}

// ── Reps ──────────────────────────────────────────────────
function createRepCoach(exercise, view, limits, wantSide, baseline, given, record) {
  const reference = given?.measure === depthMeasure(exercise.tracking.reps[view].measure) ? given : null; // it may be for another version of the exercise
  const track = createTracking(exercise, view, limits, wantSide), rule = exercise.tracking.reps[view];
  const { reps: asked, seconds: limit } = exercise.dose, target = asked ?? Infinity; // by time, as many as they can
  const counter = createRepTracker(), reps = [], faults = {}, log = createBackLog(baseline);
  const compared = reference ? track.watched.filter(reference.covers) : [], turn = createTurn();
  /** Every way a fault can show: past its limit, or past the coach's reps. */
  const signs = track.watched.flatMap(f => [{ ...f, read: x => x.values[f.measure] }, ...(compared.includes(f) ? [{ ...f, read: x => x.past[f.id], isBad: v => v > 0 }] : [])]);
  const live = record ? [] : signs.filter(f => f.now), backMode = backModeOf(exercise);
  const pace = exercise.dose.tempo && !record ? createPace(exercise.dose.tempo) : null;
  let lastPace = null; // said about tempo after the rep before
  let path = [];       // the whole rep, where frames holds only the working part
  let t0 = null, frames = [], down = false, reached = 0, lastSeen = 0, lastDown = 0;
  let lastActive = 0, tenCalled = false;
  let cued = null;     // said during this rep
  let lastCue = null;  // said during or after the rep before

  function judge() {
    const values = (f, set) => set.map(x => x.values[f.measure]).filter(v => v != null);
    const depthOf = f => f.values[rule.measure] ?? 0, depth = Math.max(...frames.map(depthOf));
    const bottom = frames.filter(f => depthOf(f) >= depth * BOTTOM);
    const overLimit = track.watched.filter(f => {
      const seen = values(f, f.during === 'peak' ? frames : bottom);
      return seen.length > 0 && f.isBad(f.during === 'peak' ? Math.max(...seen) : median(seen));
    }), past = reference ? pastReference(path, compared, reference) : [];
    const found = withoutRepeats(track.watched.filter(f => overLimit.includes(f) || past.some(p => p.id === f.id)));
    return { depth, bottom, found, limits: overLimit.map(f => f.id), past: past.filter(p => found.some(f => f.id === p.id)) };
  }

  /** The fault to mention right now, if any: the most important one, once it has lasted. */
  function faultNow(t) {
    if (cued) return null;
    const recent = frames.filter(f => f.t > t - LIVE_MS);
    for (const f of live) {
      const seen = recent.filter(x => f.read(x) != null);
      if (seen.length === 0 || !f.isBad(f.read(seen.at(-1)))) continue;
      const lasted = seen.length >= LIVE_FRAMES && seen.at(-1).t - seen[0].t >= LIVE_SPAN_MS && f.isBad(median(seen.map(f.read)));
      // A more important fault that is just starting goes first. The same words two reps running would nag
      return lasted && f.id !== lastCue ? f : null;
    }
    return null;
  }

  function finishRep() {
    const { depth, bottom, found, limits: overLimit, past } = judge(), fixedNow = cued && !found.some(f => f.id === cued) ? cued : null;
    const better = fixedNow || (lastCue && !cued && !found.some(f => f.id === lastCue));
    reps.push({ depth: Math.round(depth * 100) / 100, faults: found.map(f => f.id), ...(fixedNow && { fixed: fixedNow }),
      ...(reference && { limits: overLimit, past }), ...(record && { path: summariseRep(path, rule, found.map(f => f.id)) }) });
    for (const f of found) faults[f.id] = (faults[f.id] ?? 0) + 1;
    if (backMode === 'bottom') log.rep(bottom.filter(f => f.back).map(f => ({ ...f.back, t: f.t })));
    // Anything already said during the rep, or in the one before, isn't said again now
    const after = !record && !cued && found[0] && found[0].id !== lastCue && reps.length < target ? found[0] : null;
    const timed = pace?.rep() ?? null, wasFast = lastPace;
    if (timed) reps.at(-1).pace = timed;
    lastPace = null;
    lastCue = after?.id ?? cued;
    cued = null; frames = []; path = []; reached = 0; turn.reset();
    if (after) return { say: `${reps.length}. ${after.cue}`, cue: after.cue };
    // Form comes first. Tempo is mentioned when there's nothing else, and not two reps running
    if (timed?.fast && !found.length && timed.fast !== wasFast && reps.length < target) { lastPace = timed.fast; return { say: `${reps.length}. ${PACE_CUE[lastPace]}`, cue: PACE_SHOWN[lastPace] }; }
    const count = repCall(reps.length, asked ?? 0);
    return (better || (wasFast && timed && !timed.fast)) && found.length === 0 ? { say: `${count.replace(/\.$/, '')}. Better.`, cue: 'Better', good: true } : { say: count };
  }

  return {
    get side() { return track.side; },
    get counted() { return reps.length; },
    update(landmarks, t, aspect = Infinity, back = null) {
      if (t0 === null) {
        const s = track.getReady(landmarks, t, aspect);
        if (!s.ready && track.inView > GIVE_UP_MS) return { phase: 'done', message: s.message, progress: 0, ok: false, say: "I couldn't see you well enough to count, so let's move on." };
        if (!s.ready) return waiting(s);
        t0 = lastSeen = lastActive = t;
        return { phase: 'work', message: asked ? `0 of ${asked}` : `${clock(limit)}, 0 reps`, progress: 0, ok: true, say: exercise.tracking.start_say };
      }
      const passed = t - t0, timeUp = !!limit && passed >= limit * 1000 && (!down || passed >= limit * 1000 + LAST_REP_MS);
      const status = extra => ({ phase: reps.length >= target || timeUp ? 'done' : 'work', message: asked ? `${reps.length} of ${asked}` : `${clock(Math.ceil(Math.max(0, limit - passed / 1000)))}, ${reps.length} rep${reps.length === 1 ? '' : 's'}`,
        progress: asked ? reps.length / asked : Math.min(1, passed / 1000 / limit), ok: true, ...extra });
      if (timeUp && !down) return status();
      // Away from the start an arm or shoulder can pass for the edge of the back
      const values = landmarks ? track.read(landmarks, t, down ? null : back) : {}, value = values[rule.measure] ?? null;
      if (value !== null) lastSeen = t;
      else if (t - lastSeen > LOST_MS && t - lastActive <= IDLE_MS) return status({ message: "I can't see you", ok: false });
      if (value !== null) {
        pace?.add(t, value);
        down = value >= (down ? rule.up_at : rule.down_at);
        reached = Math.max(reached, value);
        const way = turn.next(value), frame = { t, values, back, depth: value, way };
        if (compared.length) frame.past = Object.fromEntries(compared.map(f => [f.id, reference.excess(f, values, value, way)]));
        if (value >= rule.tried_at) path.push(frame);
        if (down) { frames.push(frame); lastDown = lastActive = t; } else if (value < rule.tried_at * RISEN) { if (backMode === 'steady') log.hold(t, back); else if (backMode === 'bottom') log.stand(t, back); }
      }
      if (counter.update(t - t0, value !== null && down)) { const said = finishRep(); return status(said); }
      if (value !== null && down) {
        const f = faultNow(t);
        if (f) { cued = f.id; return status({ say: f.now, cue: f.now }); }
      }
      if (value !== null && !down && value < rule.tried_at * RISEN) {
        const missed = reached >= rule.tried_at && reached < rule.down_at;
        // A finished rep is counted a moment after rising. Anything still here later was a twitch
        if (reached < rule.down_at || t - lastDown > TWITCH_MS) { reached = 0; frames = []; path = []; cued = null; turn.reset(); }
        if (missed) return status({ say: exercise.tracking.missed_say ?? "Not low enough to count. Go lower only if it's comfortable.", cue: 'That one didn\'t count' });
      }
      if (limit > 15 && !tenCalled && limit - passed / 1000 <= 10) { tenCalled = true; return status({ say: 'Ten seconds left.' }); }
      // They've stopped early, or walked off
      if (t - lastActive > IDLE_MS) return status({ phase: 'done', say: `I'll stop there, at ${numberWord(reps.length)}.` });
      return status();
    },
    finish() {
      const focus = track.watched.find(f => (faults[f.id] ?? 0) >= Math.max(2, reps.length * FOCUS_SHARE));
      const back = log.finish();
      return resultOf(exercise, { view, side: wantSide ?? track.side, target: asked ?? limit, reps, faults, ...(reference && { compared: true }), ...(focus && { focus: focus.id }), ...(back && { back }), ...(paceOf(reps) && { pace: paceOf(reps) }) });
    },
  };
}

// ── Holds ─────────────────────────────────────────────────
function createHoldCoach(exercise, view, limits, wantSide) {
  const track = createTracking(exercise, view, limits, wantSide), target = exercise.dose.seconds, faults = {}, log = createBackLog(), backMode = backModeOf(exercise);
  const prompts = [...exercise.prompts ?? []].sort((a, b) => a.at_s - b.at_s);
  let started = false, timedOnly = false, held = 0, last = 0, lastIn = 0, next = 0, tenCalled = false;
  let badSince = {}, badTold = {}, cuedAt = -Infinity, cued = null, goodSince = null;

  const timeLeft = () => clock(Math.ceil(Math.max(0, target - held)));
  const status = extra => ({ phase: held >= target ? 'done' : 'work', message: timeLeft(), progress: Math.min(1, held / target), ok: true, ...extra });

  function restart() {
    started = false; held = 0; next = 0; tenCalled = false; badSince = {}; badTold = {}; cuedAt = -Infinity; cued = null; goodSince = null;
    track.reset(); log.reset();
    for (const id in faults) delete faults[id];
  }
  /** Things said at set times, when there's nothing to correct. */
  function timedWords() {
    let say = null;
    while (next < prompts.length && prompts[next].at_s <= held) say = prompts[next++].say;
    if (!prompts.length && !tenCalled && target > 15 && target - held <= 10) { tenCalled = true; say = 'Ten seconds left.'; }
    return held < target ? say : null;
  }

  function checkForm(values, t) {
    let cue = null, good = false;
    const bad = track.watched.filter(f => values[f.measure] != null && f.isBad(values[f.measure])), current = withoutRepeats(bad);
    for (const f of track.watched) {
      if (values[f.measure] == null) continue;
      if (!current.includes(f)) { badSince[f.id] = null; badTold[f.id] = false; continue; }
      badSince[f.id] ??= t;
      if (t - badSince[f.id] < HOLD_FAULT_MS) continue;
      if (!badTold[f.id]) { badTold[f.id] = true; faults[f.id] = (faults[f.id] ?? 0) + 1; }
      if (!cue && t - cuedAt >= HOLD_CUE_AGAIN_MS) { cuedAt = t; cued = f; goodSince = null; cue = f.cue; }
    }
    if (cued && !cue) {
      const v = values[cued.measure];
      goodSince = v != null && !cued.isBad(v) ? goodSince ?? t : null;
      if (goodSince !== null && t - goodSince >= HOLD_FIXED_MS) { cued = null; good = true; cue = 'Better'; }
    }
    return cue ? { say: good ? 'Better.' : cue, cue, ...(good && { good }) } : null;
  }

  return {
    get side() { return track.side; },
    update(landmarks, t, aspect = Infinity, back = null) {
      const passed = Math.min(STALL_MS, t - last) / 1000;
      last = t;
      if (timedOnly) {
        held += passed;
        const say = timedWords();
        return status(say ? { say } : {});
      }
      if (!started) {
        const s = track.getReady(landmarks, t, aspect);
        if (!s.ready && track.inView > TIME_ANYWAY_MS) {
          timedOnly = true;
          return status({ say: "I can't check your position from here, so I'll just time it. Go." });
        }
        if (!s.ready) return waiting(s);
        started = true; lastIn = t;
        return status({ say: exercise.tracking.start_say });
      }
      const values = landmarks ? track.read(landmarks, t, back) : {}, seen = Object.values(values).some(v => v != null);
      const problem = seen ? track.positionProblem(values, SLACK) : "I can't see you";
      // The clock waits while they're out of position, so a wobble or a tracking slip doesn't end it
      if (problem) {
        if (t - lastIn <= HOLD_OUT_MS) return status({ message: t - lastIn > HOLD_FAULT_MS ? problem : timeLeft(), ok: t - lastIn <= HOLD_FAULT_MS });
        if (held >= MIN_HOLD_S) return status({ phase: 'done' });
        restart();
        return { phase: 'ready', message: problem, progress: 0, ok: false };
      }
      held += passed; lastIn = t;
      if (backMode !== 'none') log.hold(t, back);
      const form = checkForm(values, t), words = form ? null : timedWords();
      return status(held >= target ? {} : form ?? (words ? { say: words } : {}));
    },
    finish: () => { const back = timedOnly ? null : log.finish(); return resultOf(exercise, { view, side: wantSide ?? track.side, target, held: Math.floor(Math.min(target, held) + 0.05), faults, ...(timedOnly && { timedOnly }), ...(back && { back }) }); },
  };
}
