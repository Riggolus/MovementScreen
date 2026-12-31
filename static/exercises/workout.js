/**
 * workout.js
 * Runs one or more exercises back to back without anyone touching the phone:
 * sets, rests, what to say, and how each set went. It draws nothing.
 */
import { createCoach, roundsOf, backModeOf, forSide, clock } from './coach.js';
import { backLine } from './back_log.js';
import { createGuide } from '../voice.js';
import { paceFocus, paceText } from './tempo.js';
import { LM } from '../analysis/joint_angles.js';

/**
 * A program is just this, so one can come from anywhere later. `views` gives the
 * camera view of each set: knees show from the front, and the back from the side.
 */
export const STARTER = {
  name: 'Hands-free workout',
  items: [
    { id: 'march' }, { id: 'arm-circles' }, { id: 'hip-hinge' }, { id: 'cat-cow' },
    { id: 'glute-bridge' },
    { id: 'squat', views: ['anterior', 'lateral'] }, { id: 'split-squat', views: ['anterior', 'lateral'] }, { id: 'single-arm-row' },
    { id: 'push-up' }, { id: 'plank', sets: 1 }, { id: 'side-plank', sets: 1 },
    { id: 'hip-flexor-stretch', sets: 1 },
  ],
};

const BETWEEN_S = 40, BETWEEN_WARM_UPS_S = 20; // to get from one exercise to the next
const REP_S = 3.5, SET_UP_S = 6;               // only for estimating how long it takes
const EXPLAIN_AFTER_MS = 7000; // lets the end-of-set message finish first
const HAND_AFTER_MS = 3000, HAND_MS = 1200;
const CUE_MS = 3000;
/** How to stand for a step, or '' when it doesn't matter. */
function facingWords({ view, side }) {
  if (view === 'lateral') return side ? `Turn side-on, with your ${side} side nearest the phone.` : 'Turn side-on to the phone.';
  return view === 'anterior' ? 'Face the phone.' : '';
}
const lowerFirst = words => words.charAt(0).toLowerCase() + words.slice(1);

/** The sets to do of one item, which can differ from what the exercise suggests. */
export const doseOf = ({ exercise, views, sets }) => ({ ...exercise.dose, sets: views?.length ?? sets ?? exercise.dose.sets });

const isWarmUp = e => e.planning.phase === 'warm-up';

/** Every set of every exercise, in order. items: [{ exercise, view?, views?, sets?, first_side?, effort?, record?, side? }]. side does only that one */
export function stepsOf(items) {
  return items.flatMap(({ exercise, view = exercise.guide.views?.[0] ?? null, views, sets, first_side, effort, record, side = null }, item) => roundsOf({ ...doseOf({ exercise, views, sets }), first_side }).map((round, i) => ({
    ...round, sets: doseOf({ exercise, views, sets }).sets, item, side: round.side ?? side, exercise: forSide(exercise, round.side ?? side), view: views?.[round.set - 1] ?? view, effort, record, first: i === 0, rest_s: i === 0 && item > 0 ? (isWarmUp(exercise) && isWarmUp(items[item - 1].exercise) ? BETWEEN_WARM_UPS_S : BETWEEN_S) : round.rest_s,
  })));
}

/** Roughly how long it takes, in minutes. */
export const minutesOf = items => Math.round(stepsOf(items).reduce((s, x) => s + x.rest_s + SET_UP_S + (x.exercise.dose.seconds ?? x.exercise.dose.reps * (x.exercise.dose.tempo?.reduce((a, b) => a + b, 0.5) ?? REP_S)), 0) / 60);

export const stepName = s => [`Set ${s.set} of ${s.sets}`, s.side && `${s.side} side`].filter(Boolean).join(', ');

/** How a set went, next to the one before it. */
export function reportOf(step, result, before = null) {
  const { reps: target, seconds } = step.exercise.dose, reps = result.reps ?? null, count = reps?.length ?? result.count;
  return {
    name: step.exercise.name, set: stepName(step),
    did: target ? `${count} of ${target} reps` : reps ? `${count} rep${count === 1 ? '' : 's'} in ${seconds} seconds` : `${result.held} of ${seconds} seconds`,
    worked: count === undefined ? result.held > 0 : count > 0,
    checked: step.exercise.coaching === 'coached' && !result.timedOnly,
    reps: reps?.map(r => ({ ok: r.faults.length === 0, fixed: !!r.fixed })) ?? [],
    faults: (step.exercise.tracking?.faults ?? []).filter(f => result.faults[f.id]).map(f => ({
      name: f.name, cue: f.cue, count: result.faults[f.id], ...(before && { was: before.faults[f.id] ?? 0 }),
    })),
    back: result.timedOnly ? null : backLine(result.back), pace: result.pace ? paceText(step.exercise.dose.tempo, result.pace) : null,
    better: before ? (step.exercise.tracking?.faults ?? []).filter(f => before.faults[f.id] && !result.faults[f.id]).map(f => f.name) : [],
  };
}

/** A hand held above the head, while standing or kneeling. */
function handIsUp(l) {
  if (!l) return false;
  const at = n => l[LM[n]], up = side => {
    const wrist = at(`${side}_WRIST`), shoulder = at(`${side}_SHOULDER`), hip = at(`${side}_HIP`), torso = hip.y - shoulder.y;
    return [wrist, shoulder, hip].every(p => p.visibility > 0.5) && torso > 0.08 && shoulder.y - wrist.y > torso * 0.6;
  };
  return up('LEFT') || up('RIGHT');
}

/** @param {(exercise: Object, view: string) => Object|null} [referenceOf] - a coach's reps to compare with */
export function createWorkout(items, limits, baseline = null, referenceOf = () => null) {
  const steps = stepsOf(items), done = [];
  let index = 0, coach = null, rest = null, over = false;
  let spoken = null, cue = null, side = null;
  const guide = createGuide(text => { spoken = text; });

  function finishSet() {
    const step = steps[index], result = coach.finish();
    const before = done.filter(d => d.step.item === step.item && d.step.side === step.side && d.step.view === step.view).at(-1)?.result;
    done.push({ step, result, report: reportOf(step, result, before) });
    coach = null; cue = null;
    index++;
  }

  /** @returns {string} what to say as the rest begins */
  function startRest(now) {
    const next = steps[index], last = done.at(-1), changes = next.item !== last.step.item;
    rest = { from: now, until: now + next.rest_s * 1000, next, changes, report: last.report, explained: !changes, counted: null, handSince: null };
    if (changes) return `${last.step.exercise.name} done. Rest for ${next.rest_s} seconds. Next: ${next.exercise.name}.`;
    if (next.side && next.side !== last.step.side && next.rest_s <= 8) return `Switch to your ${next.side} side.${next.view === 'lateral' ? ' Turn around, so it is nearest the phone.' : ''}`;
    if (next.view !== last.step.view) return `Set done. Rest for ${next.rest_s} seconds. For the next set, ${lowerFirst(facingWords(next))}${next.view === 'lateral' ? ' Keep your arms out in front, clear of your back.' : ''}`;
    const focus = next.exercise.tracking?.faults?.find(f => f.id === last.result.focus), words = focus?.cue ?? paceFocus(last.result.pace);
    return `Set done. Rest for ${next.rest_s} seconds.${words ? ` Next set: ${words}` : ''}`;
  }

  function whileResting(landmarks, now) {
    const { next } = rest, left = Math.ceil((rest.until - now) / 1000);
    let say = null, message = `Rest ${clock(Math.max(0, left))}`;
    if (now - rest.from > HAND_AFTER_MS && handIsUp(landmarks)) {
      rest.handSince ??= now;
      message = 'Skipping the rest…';
      if (now - rest.handSince >= HAND_MS) rest.until = now;
    } else rest.handSince = null;
    if (!rest.explained && now - rest.from > EXPLAIN_AFTER_MS) {
      rest.explained = true;
      say = [facingWords(next), next.view === 'lateral' && !next.side && 'Either side is fine.', ...next.exercise.guide.steps, next.effort].filter(Boolean).join(' ');
    }
    if (left <= 3 && left > 0 && left !== rest.counted) { rest.counted = left; say = `${left}`; }
    if (now >= rest.until) { rest = null; return null; }
    return { mode: 'rest', heading: `Next: ${rest.changes ? next.exercise.name : stepName(next)}`, message, progress: (now - rest.from) / (next.rest_s * 1000), look: 'good', cue: null, say, rest };
  }

  return {
    steps,
    get done() { return done; },
    /** True while the shape of the back is worth reading. */
    get wantsBack() { return !over && !rest && steps[index].view === 'lateral' && backModeOf(steps[index].exercise) !== 'none'; },
    get step() { return steps[Math.min(index, steps.length - 1)]; },
    /** The side they last had nearest the phone, so demos can match it when either will do. */
    get side() { return side; },
    /** Reps so far in this set. */
    get counted() { return coach?.counted ?? 0; },
    /** What to say when the first set begins. */
    get opening() {
      return items.length > 1 ? `First: ${steps[0].exercise.name}. ${facingWords(steps[0])}` : null;
    },
    /** True during a set only they can count. It ends with setDone(). */
    get selfCounted() { return !over && !rest && !!steps[index].exercise.dose.reps && steps[index].exercise.coaching === 'guided'; },
    setDone() { if (!over && !rest) coach?.setDone?.(); },
    skipRest(now) { if (rest) rest.until = now; },
    /** Stop here, keeping what was done. */
    end() {
      if (over) return;
      over = true;
      if (coach) finishSet();
    },
    /**
     * Once per camera frame.
     * @returns {{ mode: 'work' | 'rest' | 'done', heading, message, progress, look: 'good' | 'wait' | 'fix', cue: {text, good}|null, say: string|null, rest?, retrack?, started? }}
     */
    tick(landmarks, now, aspect, back = null) {
      if (over) return { mode: 'done', say: null };
      if (rest) {
        const state = whileResting(landmarks, now);
        if (state) return state;
      }
      const step = steps[index];
      coach ??= createCoach(step.exercise, { view: step.view, side: step.side, limits, baseline, record: !!step.record, reference: step.record ? null : referenceOf(step.exercise, step.view) });
      const s = coach.update(landmarks, now, aspect, back);
      if (step.view === 'lateral' && s.ok) side = coach.side ?? side;
      spoken = s.say ?? null;
      // The coach's own words come first; getting into position is repeated until it's right
      if (!s.say) guide.update(s.ok ? null : s.message, now);
      if (s.cue) cue = { text: s.cue, good: !!s.good, until: now + CUE_MS };
      else if (cue && now > cue.until) cue = null;
      const state = { mode: 'work', heading: items.length > 1 ? `${step.exercise.name}: ${stepName(step).toLowerCase()}` : stepName(step), message: s.message, progress: s.progress,
        look: !s.ok ? 'wait' : cue && !cue.good ? 'fix' : 'good', cue, say: spoken, retrack: !!s.retrack, started: s.phase !== 'ready' };
      if (s.phase !== 'done') return state;
      finishSet();
      if (index === steps.length) { over = true; return { ...state, mode: 'done' }; }
      const said = startRest(now);
      // Keep the last count or explanation, then move on
      return { ...state, say: [s.say, said].filter(Boolean).map(w => (/[.!?]$/.test(w) ? w : `${w}.`)).join(' ') };
    },
  };
}
