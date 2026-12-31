/**
 * plan.js
 * Chooses a session from the exercise library: the same answers always give the
 * same plan. It knows nothing about the page or the phone, so the app and a
 * server can both run it. The request holds no name, account or video.
 */
import { minutesOf } from '../exercises/workout.js';
import { GOALS, EQUIPMENT, PAIN_AREAS } from '../exercises/schema.js';
import { prescribe, takesTempo } from '../exercises/dose.js';
import * as R from './rules.js';

export const FORMAT = 1;
export const PLAN_GOALS = [...GOALS, 'conditioning'];
const CODES = new Map(R.FINDINGS.map(f => [f.code, f]));
const KNOWN = new Set([...CODES.keys(), ...R.NOT_TARGETED.map(([code]) => code)]);

const isObject = v => v !== null && typeof v === 'object' && !Array.isArray(v);
const whole = (v, min, max) => Number.isInteger(v) && v >= min && v <= max;
const clamp = (v, [min, max]) => Math.min(max, Math.max(min, v));
const all = (v, ok, most = 100) => Array.isArray(v) && v.length <= most && v.every(ok);

/** @returns {string[]} what is wrong with a request; empty when it's fine */
export function problemsInRequest(r) {
  if (!isObject(r)) return ['not a request'];
  const problems = [], need = (ok, what) => { if (!ok) problems.push(what); };
  need(r.format === FORMAT, `format must be ${FORMAT}`);
  need(all(r.findings, f => isObject(f) && KNOWN.has(f.code) && [null, 'left', 'right'].includes(f.side) && f.severity in R.SEVERITY_POINTS
    && ['high', 'medium', 'low'].includes(f.confidence) && all(f.seen_in, s => typeof s === 'string', 10) && whole(f.age_days, 0, 1e5)), 'findings has something unknown');
  need(all(r.pain, p => PAIN_AREAS.includes(p)), 'pain has an unknown area');
  need(typeof r.health_ok === 'boolean', 'health_ok must be true or false');
  need(all(r.goals, g => PLAN_GOALS.includes(g)) && r.goals.length > 0, 'goals needs at least one known goal');
  need(whole(r.minutes, R.TIME.least, R.TIME.most), `minutes must be ${R.TIME.least} to ${R.TIME.most}`);
  need(whole(r.days_per_week, 1, 7), 'days_per_week must be 1 to 7');
  need([undefined, 1, 2].includes(r.session), 'session must be 1 or 2');
  need(all(r.equipment, e => EQUIPMENT.includes(e)), 'equipment has something unknown');
  need(whole(r.level, 1, 3), 'level must be 1, 2 or 3');
  need([undefined, true, false].includes(r.core_first), 'core_first must be true or false');
  need(r.core_first_sets === undefined || whole(r.core_first_sets, 1, 3), 'core_first_sets must be 1 to 3');
  need(all(r.history, h => isObject(h) && typeof h.exercise === 'string' && all(h.recent, s => isObject(s) && whole(s.sets, 1, 20) && whole(s.target, 1, 3600) && whole(s.done, 0, 3600)
    && (s.good_share === null || (s.good_share >= 0 && s.good_share <= 1)) && isObject(s.faults) && Object.values(s.faults).every(n => whole(n, 0, 1e4)) && (s.spare === null || whole(s.spare, 0, 50)), 10)), 'history has something unknown');
  return problems;
}

// ── What they have shown they can do ──────────────────────
const total = (session, ids) => ids.reduce((n, id) => n + (session.faults[id] ?? 0), 0);
const goodForm = s => s.good_share !== null && s.good_share >= R.PROGRESS.good && total(s, R.POSTURE_FAULTS) <= R.PROGRESS.posture_faults;
/** A hold has no reps to judge, so finishing it without a posture fault is enough. */
const heldWell = s => s.good_share === null && total(s, R.POSTURE_FAULTS) === 0;
const lastFew = (recent, ok) => recent.length >= R.PROGRESS.sessions && recent.slice(0, R.PROGRESS.sessions).every(ok);
/** Two sessions at the same target, so each step up is earned again. */
const mastered = recent => lastFew(recent, s => s.target >= recent[0].target && s.done >= s.target && (goodForm(s) || heldWell(s)) && (s.spare === null || s.spare >= R.PROGRESS.spare));
const struggling = recent => lastFew(recent, s => s.done < s.target || (s.good_share !== null && s.good_share < R.PROGRESS.poor));

// ── Findings ──────────────────────────────────────────────
/** One entry per kind of finding. Both sides together have no side. */
function grouped(findings) {
  const groups = new Map();
  for (const f of findings) {
    const g = groups.get(f.code) ?? { code: f.code, sides: new Set(), seen: new Set(), points: 0, age_days: Infinity };
    g.sides.add(f.side);
    f.seen_in.forEach(s => g.seen.add(s));
    g.points = Math.max(g.points, R.SEVERITY_POINTS[f.severity] * (f.confidence === 'low' ? R.FOCUS.low_confidence : 1));
    g.age_days = Math.min(g.age_days, f.age_days);
    groups.set(f.code, g);
  }
  return [...groups.values()].map(g => ({ ...g, side: g.sides.size === 1 ? [...g.sides][0] : null, points: g.points + (g.seen.size > 1 ? R.FOCUS.seen_twice : 0) }));
}
const inBothLegTests = g => Number(g.seen.has('squat') && g.seen.has('lunge'));

function focusOf(findings, usable) {
  return grouped(findings.filter(f => CODES.has(f.code) && f.age_days <= R.FOCUS.max_age_days))
    .filter(g => CODES.get(g.code).train.some(([id]) => usable.has(id)))
    .sort((a, b) => b.points - a.points || inBothLegTests(b) - inBothLegTests(a) || a.age_days - b.age_days)
    .slice(0, R.FOCUS.most);
}
/** What a finding looked like, in the person's words. */
export const seenText = ({ code, side }) => CODES.get(code).seen.replace('{side}', side ? `${side} ` : '');

// ── Which exercises are open to them ──────────────────────
/** @returns {{kind: 'pain'|'posture'|'locked'|'level'|'equipment', say: string}|null} why not, or null when it's fine */
function heldBack(ex, r, history) {
  const { planning: p, id } = ex;
  if (p.avoid_with_pain.some(a => r.pain.includes(a))) return { kind: 'pain', say: 'The exercises for this load an area where you have pain.' };
  const bad = r.findings.find(f => f.severity !== 'mild' && f.confidence !== 'low' && CODES.get(f.code)?.blocks?.includes(id));
  if (bad) return { kind: 'posture', say: `${ex.name} opens once ${CODES.get(bad.code).until}.` };
  const opened = p.level === 2 && p.pattern !== 'power' && p.easier.some(e => {
    const recent = history.get(e) ?? [], top = R.DOSE.learn.reps[1];
    return mastered(recent) && recent[0].good_share !== null && recent[0].target >= top;
  });
  if (p.level > r.level && !(r.level === 1 && opened)) return { kind: 'level', say: `${ex.name} opens as you get stronger on the easier version.` };
  if (!p.equipment.every(e => [e].flat().some(x => r.equipment.includes(x)))) return { kind: 'equipment', say: `This needs ${p.equipment.filter(e => ![e].flat().some(x => r.equipment.includes(x))).map(e => `a ${[e].flat().join(' or ')}`).join(' and ')}.` };
  const lock = R.UNLOCK[id];
  if (lock && (r.findings.some(f => lock.without.includes(f.code)) || !lock.after.some(e => { const last = history.get(e)?.[0]; return last && goodForm(last) && total(last, R.KNEE_FAULTS) === 0; }))) return { kind: 'locked', say: lock.say };
  return null;
}
/** The reason nearest to being solved explains an empty slot best. */
const NEAREST = ['posture', 'locked', 'equipment', 'pain', 'level'];

// ── How much of it ────────────────────────────────────────
const isWeighted = ex => ex.planning.equipment.flat().some(e => ['dumbbell', 'kettlebell', 'barbell'].includes(e));

function doseFor(ex, use, recent) {
  const range = R.DOSE[use], own = R.DOSE_BY_USE[ex.id]?.[use] ?? {}, { dose } = ex;
  const out = { sets: range.sets[0], rest_s: own.rest_s ?? clamp(dose.rest_s, range.rest_s), ...(own.effort && { effort: own.effort }) };
  // Timed exercises keep their own length, because their voice prompts are timed to it
  if (ex.coaching === 'guided') return { ...out, seconds: own.seconds ?? dose.seconds };
  const unit = dose.reps ? 'reps' : 'seconds', limits = range[unit], more = R.PROGRESS[`more_${unit}`];
  if (!limits) return { ...out, [unit]: dose[unit] };
  let amount = clamp(recent[0]?.target ?? dose[unit], limits), sets = clamp(recent[0]?.sets ?? out.sets, range.sets);
  if (mastered(recent)) {
    if (amount < limits[1]) amount = Math.min(limits[1], amount + more);
    else if (isWeighted(ex)) { amount = limits[0]; out.effort = 'Use 2 to 10% more weight than last time.'; } else sets = Math.min(range.sets[1], sets + 1);
  } else if (struggling(recent)) amount = Math.max(limits[0], amount - more);
  return { ...out, sets, [unit]: amount };
}

/** Knees show from the front and the back from the side, so sets take turns. */
function viewsFor(ex, sets, focus) {
  const views = ex.guide.views ?? [];
  if (views.length < 2) return null;
  const order = focus.some(f => ['forward_trunk_lean', 'heel_rise', 'restricted_dorsiflexion'].includes(f.code)) ? ['lateral', 'anterior'] : ['anterior', 'lateral'];
  return Array.from({ length: sets }, (_, i) => order[i % 2]);
}

// ── The plan ──────────────────────────────────────────────
/**
 * @param {Object} request - see docs/plan-rules.md
 * @param {Object[]} library - every exercise, in full
 */
export function makePlan(request, library) {
  const base = { format: FORMAT, rules_version: R.RULES_VERSION };
  const problems = problemsInRequest(request);
  if (problems.length) return { ...base, status: 'invalid', problems };
  if (!request.health_ok) return { ...base, status: 'see_professional', message: 'Please check with a doctor before you start exercising.' };
  if (request.pain.includes('Other') || new Set(request.pain).size > 1) return { ...base, status: 'see_professional', message: 'With pain like this, please see a doctor or physiotherapist before doing strength work.' };

  const r = { ...request, session: request.session ?? 1 }, history = new Map(r.history.map(h => [h.exercise, h.recent]));
  const held = new Map(library.map(ex => [ex.id, heldBack(ex, r, history)])), usable = new Map(library.filter(ex => !held.get(ex.id)).map(ex => [ex.id, ex]));
  const focus = focusOf(r.findings, usable), used = new Set(), leftOut = [], goal = r.goals[0];
  const template = R.SESSIONS.findLast(s => s.minutes <= r.minutes);

  const trainedBy = id => focus.flatMap((f, rank) => { const at = CODES.get(f.code).train.findIndex(([e]) => e === id); return at < 0 ? [] : [{ f, rank, at }]; });
  // Low-confidence posture findings don't block, but anything else is better
  const doubtful = id => r.findings.find(f => f.severity !== 'mild' && f.confidence === 'low' && CODES.get(f.code)?.blocks?.includes(id));
  const score = ex => trainedBy(ex.id).reduce((n, { rank, at }) => n + (rank === 0 ? 100 : 50) - at * 8, 0)
    + 4 * ex.planning.level + 3 * r.goals.filter(g => ex.planning.goals.includes(g)).length
    - (doubtful(ex.id) ? 500 : 0)
    - (struggling(history.get(ex.id) ?? []) && ex.planning.easier.some(e => usable.get(e)?.planning.pattern === ex.planning.pattern) ? 200 : 0);
  const best = (ok, extra = () => 0) => [...usable.values()].filter(ex => !used.has(ex.id) && ok(ex))
    .map(ex => [score(ex) + extra(ex), ex]).reduce((top, x) => (!top || x[0] > top[0] ? x : top), null)?.[1] ?? null;

  const items = [];
  function add(ex, role, use, why, changes = {}) {
    used.add(ex.id);
    const [hit] = trainedBy(ex.id).sort((a, b) => a.rank - b.rank), side = hit?.f.side, tempo = takesTempo(ex) && (R.TEMPO_FOR[hit?.f.code] ?? R.TEMPO[use]);
    items.push({
      ex, role, focus: hit ? 2 - hit.rank : 0,
      dose: { ...doseFor(ex, use, history.get(ex.id) ?? []), ...(tempo && { tempo }), ...changes }, most: R.DOSE[use].sets[1], use,
      first_side: side && ex.dose.each_side ? side : null,
      reason: hit ? `${seenText(hit.f)}, so ${CODES.get(hit.f.code).train[hit.at][1]}.` : why,
    });
    return ex;
  }
  /** Say why a slot is empty, using whichever exercise came closest. */
  function empty(slot, name, ok) {
    const why = library.filter(ex => ok(ex) && held.get(ex.id)).map(ex => held.get(ex.id)).sort((a, b) => NEAREST.indexOf(a.kind) - NEAREST.indexOf(b.kind))[0];
    leftOut.push({ slot, name, reason: why?.say ?? 'Nothing else in the library fits.' });
  }

  // How the time is shared out. Goals can swap a main exercise for something else
  const want = { ...template };
  const powerDay = r.level > 1 && r.goals.includes('power') && !(r.session === 2 && r.days_per_week > 3);
  const isPower = ex => ex.planning.pattern === 'power', canFinish = ex => R.CONDITIONING.includes(ex.id);
  if (goal === 'core' && want.main > 2) { want.core++; want.main--; }
  if (goal === 'mobility') { want.stretch++; want.main--; }

  // Main work first, because the warm-up and stretches follow from it
  const mainUse = r.level === 1 ? 'learn' : goal === 'strength' || goal === 'power' ? 'strength' : ['endurance', 'conditioning'].includes(goal) ? 'endurance' : 'learn';
  const powers = [];
  if (r.goals.includes('power')) {
    const jumped = () => powers.some(ex => R.JUMPS.includes(ex.id)), next = () => best(ex => isPower(ex) && !(jumped() && R.JUMPS.includes(ex.id)), ex => (R.UNLOCK[ex.id] ? 10 : 0)); // what they earned comes first
    if (powerDay) for (let i = 0; i < (r.minutes >= 40 ? 2 : 1); i++) { const ex = next(); if (ex) { powers.push(ex); add(ex, 'power', 'power', R.WHY.power); } }
    if (!powers.length) {
      if (r.level === 1) leftOut.push({ slot: 'power', name: 'Power', reason: 'Jumps and swings start after the beginner stage.' });
      else if (!powerDay) leftOut.push({ slot: 'power', name: 'Power', reason: 'Power needs about two days between sessions, so it is in your other session.' });
      else empty('power', 'Power', isPower);
    }
  }
  let finisher = null;
  if (r.goals.includes('conditioning')) {
    finisher = best(canFinish);
    if (finisher) used.add(finisher.id); else empty('conditioning', 'Conditioning', canFinish);
  }
  if (r.minutes < 25 && want.main > 1 && (powers.length || finisher)) want.main--;

  const picked = new Map();
  for (const slot of R.FILL[r.session]) {
    const { patterns, muscles, name, why } = R.MAIN[slot];
    const fits = ex => ex.planning.phase === 'main' && patterns.includes(ex.planning.pattern) && (!muscles || ex.planning.muscles.some(m => muscles.includes(m)));
    if (picked.size >= want.main) {
      if (slot !== 'more' && r.days_per_week > 1) leftOut.push({ slot, name, reason: 'There is no time for this today. It is in your other session.' });
      continue;
    }
    // A second leg exercise should differ from the first, unless a finding asks for more of it
    const legs = picked.get('legs')?.planning.pattern, ex = best(fits, e => (slot === 'more' && e.planning.pattern === legs ? -20 : 0) - (slot === 'hinge' && e.planning.pattern !== 'hinge' ? 10 : 0));
    if (ex) { picked.set(slot, ex); used.add(ex.id); } else if (slot !== 'more') empty(slot, name, fits);
  }
  for (const slot of R.DO) if (picked.has(slot)) add(picked.get(slot), 'main', mainUse, R.MAIN[slot].why);

  const isCore = ex => ex.planning.pattern === 'core', coreFirst = !!r.core_first;
  for (let i = 0; i < want.core; i++) {
    const ex = best(isCore), first = coreFirst && i === 0;
    if (!ex) { if (i === 0) empty('core', 'Core', isCore); break; }
    const sets = template.core_sets ?? (first ? r.core_first_sets ?? 2 : null);
    add(ex, first ? 'core-first' : 'core', 'core', R.WHY.core, { ...(sets && { sets }), ...(first && { effort: 'Stop while you still have some left. Your main exercises come next.' }) });
  }
  if (finisher) add(finisher, 'conditioning', 'conditioning', R.WHY.conditioning);
  const worked = new Set(items.flatMap(i => i.ex.planning.muscles));
  const overlap = ex => 2 * ex.planning.muscles.filter(m => worked.has(m)).length;

  // Warm-up: get warm, move the joints, then practise what's coming
  const isWarmUp = ex => ex.planning.phase === 'warm-up', isPractice = ex => ex.planning.pattern === 'hinge' || ex.id === 'wall-slide';
  const legsToday = ['legs', 'hinge'].some(s => picked.has(s)), warm = [];
  const raise = best(ex => isWarmUp(ex) && ex.planning.goals.includes('endurance')) ?? best(isWarmUp);
  if (raise) { warm.push([raise, R.WHY.raise]); used.add(raise.id); }
  const practice = best(ex => isWarmUp(ex) && isPractice(ex), ex => ((ex.planning.pattern === 'hinge') === legsToday ? 10 : 0));
  const moves = [];
  while (warm.length + moves.length < want.warm_up) {
    const left = want.warm_up - warm.length - moves.length;
    const chosen = [...warm, ...moves].map(([e]) => e), alike = e => chosen.some(c => c.planning.harder.includes(e.id) || c.planning.easier.includes(e.id));
    const ex = best(e => isWarmUp(e) && e !== practice && !alike(e), overlap);
    // With one place left, a finding's own drill beats general practice
    const takePractice = practice && !used.has(practice.id) && left === 1 && !(ex && trainedBy(ex.id).length && !trainedBy(practice.id).length && warm.length + moves.length === 1);
    if (takePractice) { used.add(practice.id); moves.push([practice, practice.planning.pattern === 'hinge' ? R.WHY.practise : R.WHY.mobilise]); } else if (ex) { used.add(ex.id); moves.push([ex, R.WHY.mobilise]); } else break;
  }
  for (const [ex, why] of [...warm, ...moves]) add(ex, 'warm-up', 'mobility', why, ex.dose.reps ? { reps: ex.dose.reps } : {});

  const isStretch = ex => ex.planning.pattern === 'stretch';
  for (let i = 0; i < want.stretch; i++) {
    const ex = best(isStretch, overlap);
    if (!ex) { if (i === 0) empty('stretch', 'Stretch', isStretch); break; }
    add(ex, 'stretch', 'mobility', R.WHY.stretch);
  }

  const ORDER = ['warm-up', 'power', 'core-first', 'main', 'conditioning', 'core', 'stretch'];
  let plan = ORDER.flatMap(role => items.filter(i => i.role === role));
  const isWork = i => !['warm-up', 'stretch'].includes(i.role);
  if (!plan.some(isWork)) return { ...base, status: 'nothing_fits', message: 'Nothing in the library fits these answers. More equipment or a different goal may help.', left_out: leftOut };

  // Fit the time: more sets where they help most, or fewer where they matter least
  const minutes = () => minutesOf(plan.map(playable));
  const canGrow = i => isWork(i) && i.role !== 'core-first' && i.role !== 'power' && i.dose.sets < i.most && !(template.core_sets && i.role === 'core');
  for (;;) {
    const grow = plan.filter(canGrow).sort((a, b) => b.focus - a.focus || a.dose.sets - b.dose.sets)[0];
    if (!grow) break;
    grow.dose.sets++;
    if (minutes() > r.minutes) { grow.dose.sets--; break; }
  }
  while (minutes() > r.minutes + R.TIME.over) {
    const cut = least => plan.filter(i => isWork(i) && i.role !== 'core-first' && i.dose.sets > least(i)).sort((a, b) => a.focus - b.focus || b.dose.sets - a.dose.sets || plan.indexOf(b) - plan.indexOf(a))[0];
    const spareOf = (role, keep) => (plan.filter(i => i.role === role).length > keep ? plan.filter(i => i.role === role) : []);
    const leastUseful = list => list.sort((a, b) => a.focus - b.focus || plan.indexOf(b) - plan.indexOf(a))[0];
    const fewest = i => R.DOSE[i.use].sets[0];
    // Sets first, then spare drills and stretches, then single sets, and whole exercises last
    const set = cut(fewest);
    if (set) { set.dose.sets--; continue; }
    const drill = leastUseful([...spareOf('warm-up', 2), ...spareOf('stretch', 1)]);
    if (drill) { plan = plan.filter(i => i !== drill); continue; }
    const single = cut(i => (i.use === 'conditioning' ? fewest(i) : 1));
    if (single) { single.dose.sets--; continue; }
    const work = plan.filter(isWork), spare = work.length > 1 ? leastUseful(work) : null;
    if (!spare) break;
    plan = plan.filter(i => i !== spare);
  }

  const advice = [];
  for (const i of plan) {
    const f = doubtful(i.ex.id), recent = history.get(i.ex.id) ?? [];
    if (f) advice.push(`${seenText(f)}, but the camera wasn't sure. Repeat that screen before you add weight or reps to the ${i.ex.name.toLowerCase()}.`);
    if (recent[0]?.good_share != null && recent[0].good_share < R.PROGRESS.good) advice.push(`Stay at this level of the ${i.ex.name.toLowerCase()} until your form is better.`);
  }
  const targeted = new Set(focus.map(f => f.code)), old = r.findings.some(f => f.age_days > R.FOCUS.max_age_days);
  if (old) advice.push('Some of your screens are over 8 weeks old. Screen again so your plan fits you now.');
  return {
    ...base, status: 'ok', session: r.session,
    focus: focus.map(({ code, side }) => ({ code, side })), minutes: minutes(), days_per_week: r.days_per_week, rescreen_after_days: 28,
    items: plan.map(i => ({
      exercise: i.ex.id, version: i.ex.version, role: i.role === 'core-first' ? 'core' : i.role, use: i.use, ...i.dose,
      ...(viewsFor(i.ex, i.dose.sets, focus) && { views: viewsFor(i.ex, i.dose.sets, focus) }), ...(i.first_side && { first_side: i.first_side }), reason: i.reason,
    })),
    left_out: leftOut, advice,
    not_targeted: [...new Set(r.findings.filter(f => !targeted.has(f.code)).map(f => f.code))],
  };
}

/** A plan item as the hands-free workout plays it. */
const playable = ({ ex, dose }) => ({ exercise: prescribe(ex, dose) });
export const workoutItems = (plan, library) => plan.items.map(({ exercise, views, first_side, effort, ...dose }) => ({ ...playable({ ex: library.find(e => e.id === exercise), dose }), ...(views && { views }), ...(first_side && { first_side }), ...(effort && { effort }) }));
