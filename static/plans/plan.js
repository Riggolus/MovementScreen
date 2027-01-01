/**
 * plan.js
 * Chooses a session from the exercise library: the same answers always give the
 * same plan. It knows nothing about the page or the phone, so the app and a
 * server can both run it. The request holds no name, account or video.
 */
import { minutesOf } from '../exercises/workout.js';
import { GOALS, EQUIPMENT, PAIN_AREAS, WEIGHTS } from '../exercises/schema.js';
import { isSquat, prescribe } from '../exercises/dose.js';
import * as R from './rules.js';

export const FORMAT = 1;
export const PLAN_GOALS = [...GOALS, 'conditioning'];
/** Supersets when they help, only correctives between sets, or one exercise at a time. */
export const PAIRS = ['auto', 'correctives', 'none'];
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
  need([undefined, ...PAIRS].includes(r.pairs), 'pairs has something unknown');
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
const isWeighted = ex => ex.planning.equipment.flat().some(e => WEIGHTS.includes(e));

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
    + (history.has(ex.id) ? R.CHOICE.known : 0)
    - (doubtful(ex.id) ? 500 : 0)
    - (struggling(history.get(ex.id) ?? []) && ex.planning.easier.some(e => usable.get(e)?.planning.pattern === ex.planning.pattern) ? 200 : 0);
  const best = (ok, extra = () => 0) => [...usable.values()].filter(ex => !used.has(ex.id) && ok(ex))
    .map(ex => [score(ex) + extra(ex), ex]).reduce((top, x) => (!top || x[0] > top[0] ? x : top), null)?.[1] ?? null;

  const items = [];
  function add(ex, role, use, why, changes = {}) {
    used.add(ex.id);
    const [hit] = trainedBy(ex.id).sort((a, b) => a.rank - b.rank), side = hit?.f.side, tempo = isSquat(ex) && (R.TEMPO_FOR[hit?.f.code] ?? R.TEMPO[use]);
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
      if (name && slot !== 'more' && r.days_per_week > 1) leftOut.push({ slot, name, reason: 'There is no time for this today. It is in your other session.' });
      continue;
    }
    // A second leg exercise should differ from the first, unless a finding asks for more of it. Extra ones are never an easier or harder form of one already in
    const same = e => [...picked.values()].some(p => kindOf(p) === kindOf(e)), repeats = e => [...picked.values()].some(p => p.planning.pattern === e.planning.pattern && p.planning.muscles[0] === e.planning.muscles[0]);
    const related = e => same(e) || R.EXTRA.includes(slot) && [...picked.values()].some(p => [p, e].some((a, i, two) => [...a.planning.easier, ...a.planning.harder].includes(two[1 - i].id) && a.planning.pattern === two[1 - i].planning.pattern));
    const legs = picked.get('legs')?.planning.pattern, ex = best(e => fits(e) && !related(e), e => (repeats(e) ? R.CHOICE.same_work : 0) + (['more', 'legs3'].includes(slot) && e.planning.pattern === legs ? -20 : 0) - (slot === 'hinge' && e.planning.pattern !== 'hinge' ? 10 : 0));
    if (ex) { picked.set(slot, ex); used.add(ex.id); } else if (name && slot !== 'more') empty(slot, name, fits);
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
  const raise = best(ex => isWarmUp(ex) && ex.planning.goals.includes('endurance'), ex => -8 * ex.planning.level) ?? best(isWarmUp);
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

  // Supersets and trisets, then drills for the rests between sets
  const pairs = r.pairs ?? 'auto';
  if (pairs === 'auto' && r.level >= R.TURNS_FROM.level) takeTurns(plan, R.TURNS[mainUse], r.minutes);
  plan = plan.filter(i => !i.turns || i.turns[0] === i).flatMap(i => i.turns ?? [i]);
  if (pairs !== 'none') addDrills(plan, { focus, usable, mobility: r.goals.includes('mobility') });

  // Fit the time: more sets where they help most, or fewer where they matter least
  if (r.minutes >= R.LONG.from) for (const i of plan) if (i.role === 'main') i.most += R.LONG.more_sets[r.level];
  const minutes = () => minutesOf(withTurns(plan).map(playable));
  /** Exercises that take turns do the same number of sets. */
  const addSets = (i, n) => { for (const x of i.turns ?? [i]) x.dose.sets += n; };
  const canGrow = i => isWork(i) && i.role !== 'core-first' && i.role !== 'power' && (i.turns ?? [i]).every(x => x.dose.sets < x.most) && !(template.core_sets && i.role === 'core');
  for (;;) {
    const grow = plan.filter(canGrow).sort((a, b) => b.focus - a.focus || a.dose.sets - b.dose.sets)[0];
    if (!grow) break;
    addSets(grow, 1);
    if (minutes() > r.minutes) { addSets(grow, -1); break; }
  }
  // Time left over goes to fuller rests when the goal is strength
  for (let more = mainUse === 'strength' && r.minutes >= R.LONG.from; more;) {
    const shortest = plan.filter(i => i.role === 'main' && i.ex.coaching === 'coached' && i.dose.rest_s < R.DOSE.strength.rest_s[1]).sort((a, b) => a.dose.rest_s - b.dose.rest_s)[0];
    if (!shortest) break;
    shortest.dose.rest_s += R.LONG.rest_step_s;
    if (minutes() > r.minutes) { shortest.dose.rest_s -= R.LONG.rest_step_s; more = false; }
  }
  while (minutes() > r.minutes + R.TIME.over) {
    const cut = least => plan.filter(i => isWork(i) && i.role !== 'core-first' && i.dose.sets > least(i)).sort((a, b) => a.focus - b.focus || b.dose.sets - a.dose.sets || plan.indexOf(b) - plan.indexOf(a))[0];
    const spareOf = (role, keep) => (plan.filter(i => i.role === role).length > keep ? plan.filter(i => i.role === role) : []);
    const leastUseful = list => list.sort((a, b) => a.focus - b.focus || plan.indexOf(b) - plan.indexOf(a))[0];
    const fewest = i => R.DOSE[i.use].sets[0];
    // Sets first, then spare drills and stretches, then single sets, and whole exercises last
    const set = cut(fewest);
    if (set) { addSets(set, -1); continue; }
    const drill = leastUseful([...spareOf('warm-up', 2), ...spareOf('stretch', 1)]);
    if (drill) { plan = plan.filter(i => i !== drill); continue; }
    const single = cut(i => (i.use === 'conditioning' ? fewest(i) : 1));
    if (single) { addSets(single, -1); continue; }
    const work = plan.filter(isWork), spare = work.length > 1 ? leastUseful(work) : null;
    if (!spare) break;
    plan = plan.filter(i => i !== spare);
    if (spare.turns) { const left = spare.turns.filter(i => i !== spare); for (const i of left) i.turns = left.length > 1 ? left : null; }
  }

  const advice = [];
  for (const i of plan) {
    const f = doubtful(i.ex.id), recent = history.get(i.ex.id) ?? [];
    if (f) advice.push(`${seenText(f)}, but the camera wasn't sure. Repeat that screen before you add weight or reps to the ${i.ex.name.toLowerCase()}.`);
    if (recent[0]?.good_share != null && recent[0].good_share < R.PROGRESS.good) advice.push(`Stay at this level of the ${i.ex.name.toLowerCase()} until your form is better.`);
  }
  if (r.minutes >= 40 && minutes() < r.minutes - R.LONG.short_by) advice.push(`This comes to about ${minutes()} minutes. Nothing else in the library fits your level, equipment and answers, so it isn't padded out.`);
  const targeted = new Set(focus.map(f => f.code)), old = r.findings.some(f => f.age_days > R.FOCUS.max_age_days);
  if (old) advice.push('Some of your screens are over 8 weeks old. Screen again so your plan fits you now.');
  return {
    ...base, status: 'ok', session: r.session,
    focus: focus.map(({ code, side }) => ({ code, side })), minutes: minutes(), days_per_week: r.days_per_week, rescreen_after_days: 28,
    items: withTurns(plan).map(i => ({
      exercise: i.ex.id, version: i.ex.version, role: i.role === 'core-first' ? 'core' : i.role, use: i.use, ...i.dose,
      ...(viewsFor(i.ex, i.dose.sets, focus) && { views: viewsFor(i.ex, i.dose.sets, focus) }), ...(i.first_side && { first_side: i.first_side }),
      ...(i.group && { group: i.group, between_s: i.between_s }), ...(i.drill && { drill: true }), ...(pairs !== 'none' && liveDrills(i, usable)), reason: i.reason,
    })),
    left_out: leftOut, advice,
    not_targeted: [...new Set(r.findings.filter(f => !targeted.has(f.code)).map(f => f.code))],
  };
}

/** Variations of one movement, and lunges or step-ups of one kind, count as the same exercise in a session. */
const kindOf = ({ id, parent, planning: { family, stance } }) => (family ? `${family} ${stance ?? ''}` : parent ?? id);

// ── Taking turns ──────────────────────────────────────────
const isLegs = ex => ['squat', 'single-leg', 'hinge'].includes(ex.planning.pattern);
/** Two exercises can take turns when one rests what the other works. */
const canShare = (a, b) => !a.planning.muscles.some(m => b.planning.muscles.includes(m)) && ![a, b].every(e => R.BACK_LOADED.includes(e.id));

/** Main exercises take turns with main, and core with core, so core stays where the person wants it. */
function takeTurns(plan, how, minutes) {
  if (!how) return;
  const most = minutes >= R.TURNS_FROM.triset_minutes ? how.most : 2;
  for (const role of ['main', 'core']) {
    const open = plan.filter(i => i.role === role && !(how.alone && isWeighted(i.ex) && isLegs(i.ex)));
    for (const first of open) {
      if (first.turns) continue;
      const turns = [first];
      for (const i of open) if (turns.length < most && i !== first && !i.turns && turns.every(t => canShare(t.ex, i.ex))) turns.push(i);
      if (turns.length < 2) continue;
      const sets = Math.min(Math.max(...turns.map(i => i.dose.sets)), ...turns.map(i => i.most));
      for (const i of turns) { i.turns = turns; i.between_s = how.between_s; i.dose.sets = sets; }
    }
  }
}

/** Each finding's drill goes into the rests of one exercise it helps. */
function addDrills(plan, { focus, usable, mobility }) {
  const works = id => plan.some(i => i.ex.id === id && i.role !== 'warm-up') || plan.some(i => i.rest_drill?.ex.id === id);
  const place = (options, side, sayWhy) => {
    for (const [id, patterns, why] of options) {
      const ex = usable.get(id), host = ex && !works(id) && plan.find(i => i.role === 'main' && patterns.includes(i.ex.planning.pattern) && !(i.turns ?? [i]).some(x => x.rest_drill));
      if (!host) continue;
      host.rest_drill = { ex, role: 'main', use: 'mobility', drill: true, first_side: side && ex.dose.each_side ? side : null, reason: sayWhy(why),
        dose: { rest_s: R.DRILL.between_s, ...(ex.dose.reps ? { reps: Math.min(R.DRILL.reps, ex.dose.reps) } : { seconds: ex.dose.seconds }), effort: 'Keep it easy. It is part of your rest.' } };
      return true;
    }
    return false;
  };
  let placed = 0;
  /** The drill may already be a main exercise. Then the two take turns instead. */
  const pairUp = options => {
    for (const [id, patterns] of options) {
      const free = i => i.role === 'main' && !i.turns && !i.rest_drill, own = plan.find(i => i.ex.id === id && free(i)), host = own && plan.find(i => i !== own && free(i) && patterns.includes(i.ex.planning.pattern));
      if (!host) continue;
      const turns = [host, own], sets = Math.min(Math.max(host.dose.sets, own.dose.sets), host.most, own.most);
      for (const i of turns) { i.turns = turns; i.between_s = R.DRILL.pair_between_s; i.dose.sets = sets; }
      plan.splice(plan.indexOf(own), 1);
      plan.splice(plan.indexOf(host) + 1, 0, own);
      return true;
    }
    return false;
  };
  for (const f of focus) {
    const options = R.CORRECTIVES[f.code] ?? [];
    if (placed < R.DRILL.most && (place(options, f.side, why => `${seenText(f)}, so ${why}.`) || pairUp(options))) placed++;
  }
  if (mobility && !focus.length) for (const d of R.MOBILITY_DRILLS) if (placed < R.DRILL.most && place([d], null, why => why)) placed++;
}

/** The plan with groups named and drills in their places. A drill is only between sets, so there's one fewer. */
function withTurns(plan) {
  const out = [];
  let letter = 64;
  for (const i of plan) {
    const turns = i.turns ?? [i], drill = turns.map(x => x.rest_drill).find(Boolean), rounds = i.dose.sets;
    if (turns.length < 2 && !(drill && rounds > 1)) { out.push({ ...i, group: null }); continue; }
    if (turns[0] === i) letter++;
    const group = String.fromCharCode(letter);
    out.push({ ...i, group, between_s: i.turns ? i.between_s : R.DRILL.between_s });
    if (drill && rounds > 1 && turns.at(-1) === i) out.push({ ...drill, group, between_s: R.DRILL.between_s, dose: { sets: rounds - 1, ...drill.dose } });
  }
  return out;
}

/** What to offer in the next rest if the camera keeps seeing the same fault. Not where a drill is planned already. */
function liveDrills(i, usable) {
  if (i.role !== 'main' || i.group || !i.ex.tracking) return {};
  const found = i.ex.tracking.faults.flatMap(({ id }) => {
    const drill = (R.CORRECTIVES[R.FAULT_FINDING[id]] ?? []).find(([d, patterns]) => d !== i.ex.id && usable.has(d) && patterns.includes(i.ex.planning.pattern));
    return drill ? [[id, drill[0]]] : [];
  });
  return found.length ? { live: Object.fromEntries(found) } : {};
}

/** A plan item as the hands-free workout plays it. */
const playable = ({ ex, dose, group, between_s, drill, first_side }) => ({ exercise: prescribe(ex, dose), ...(group && { group, between_s }), ...(drill && { drill }), ...(first_side && { first_side }) });
export const workoutItems = (plan, library) => {
  const find = id => library.find(e => e.id === id);
  return plan.items.map(({ exercise, views, first_side, effort, group, between_s, drill, live, ...dose }) => ({
    ...playable({ ex: find(exercise), dose, group, between_s, drill, first_side }), ...(views && { views }), ...(effort && { effort }),
    ...(live && { live: Object.fromEntries(Object.entries(live).map(([fault, id]) => [fault, find(id)])) }),
  }));
};
