/**
 * plan.js
 * The guided full assessment: which tests, in what order, and how far along.
 *
 * Order: standing baselines, then the floor while the body warms up, then
 * standing tests from the gentlest to the hardest. The phone moves down once
 * and back up once.
 */
const EXCLUDED_KEY = 'ms_full_excluded', SESSION_KEY = 'ms_full_session', DONE_KEY = 'ms_full_done';
const EXPIRES_MS = 12 * 60 * 60 * 1000; // a body can change overnight, so don't join two days together

/** `test` is what settings switch on and off. The split squat is one test done on each leg. */
export const STEPS = [
  { key: 'body', test: 'body', name: 'Body measurements', stage: 'Standing baseline', why: 'Measures how long your limbs are, so your squat is judged by your own proportions.' },
  { key: 'baseline', test: 'baseline', name: 'Spine baseline', stage: 'Standing baseline', why: 'Learns your own flat and rounded back, so later tests can be compared with you and not an average.' },
  { key: 'catcow', test: 'catcow', name: 'Cat-Cow', stage: 'On the floor', screen: 'catcow', why: 'Shows how far your back moves with no load, and loosens it for the tests that follow.' },
  { key: 'plank', test: 'plank', name: 'Plank', stage: 'On the floor', screen: 'plank', why: 'Shows how well your trunk holds still before your arms and legs start moving.' },
  { key: 'hinge', test: 'hinge', name: 'Hip Hinge', stage: 'Standing', screen: 'hinge', why: 'Shows whether you can bend at your hips while your back stays flat.' },
  { key: 'overhead', test: 'overhead', name: 'Overhead Reach', stage: 'Standing', screen: 'overhead', view: '3d', why: 'Shows your shoulders and upper back, and what your trunk does to help them.' },
  { key: 'squat', test: 'squat', name: 'Squat', stage: 'Standing', screen: 'squat', view: '3d', why: 'Ankles, knees, hips and trunk all have to work together here.' },
  { key: 'lunge_left', test: 'lunge', name: 'Split Squat, left foot forward', stage: 'Standing', screen: 'lunge', view: 'anterior', lead: 'left', why: 'Loads one leg more than the other, so differences between sides show up.' },
  { key: 'lunge_right', test: 'lunge', name: 'Split Squat, right foot forward', stage: 'Standing', screen: 'lunge', view: 'anterior', lead: 'right', why: 'The same on your other leg.' },
];
/** One entry per switch in settings, in order. */
export const FULL_TESTS = STEPS.filter((s, i) => STEPS.findIndex(o => o.test === s.test) === i)
  .map(({ test, name, stage }) => ({ test, stage, name: name.split(',')[0] }));

const read = key => { try { return JSON.parse(localStorage.getItem(key)); } catch { return null; } };
const write = (key, value) => localStorage.setItem(key, JSON.stringify(value));

// ── Which tests ───────────────────────────────────────────
export function getExcluded() {
  const saved = read(EXCLUDED_KEY);
  return new Set(Array.isArray(saved) ? saved.filter(t => FULL_TESTS.some(f => f.test === t)) : []);
}
/** @returns {boolean} false, and nothing saved, if it would leave no tests that give a result */
export function setIncluded(test, on) {
  const excluded = getExcluded();
  if (on) excluded.delete(test); else excluded.add(test);
  if (!plannedSteps(excluded).some(s => s.screen)) return false;
  write(EXCLUDED_KEY, [...excluded]);
  return true;
}
export const plannedSteps = (excluded = getExcluded()) => STEPS.filter(s => !excluded.has(s.test));

// ── Progress through one ──────────────────────────────────
/** @returns {{id: string, steps: string[], done: Object<string, 'done'|'skipped'>}|null} */
export function getSession(now = Date.now()) {
  const s = read(SESSION_KEY);
  const started = Date.parse(s?.id);
  if (!(now - started < EXPIRES_MS) || !Array.isArray(s.steps) || !s.steps.every(k => STEPS.some(o => o.key === k)) || typeof s.done !== 'object' || !s.done) return null;
  return s;
}
export function startSession(now = new Date()) {
  const session = { id: now.toISOString(), steps: plannedSteps().map(s => s.key), done: {} };
  write(SESSION_KEY, session);
  return session;
}
export function markStep(key, how) {
  const session = getSession();
  if (!session) return null;
  session.done[key] = how;
  write(SESSION_KEY, session);
  return session;
}
export const nextStep = session => STEPS.find(s => session.steps.includes(s.key) && !session.done[s.key]) ?? null;
export function endSession(completed) {
  localStorage.removeItem(SESSION_KEY);
  if (completed) write(DONE_KEY, true);
}
/** Until someone has finished one, the app recommends it. */
export const hasFinishedOne = () => read(DONE_KEY) === true;

/** Full assessments found in history, newest first. */
export function groupFull(assessments) {
  const groups = new Map();
  for (const a of assessments) {
    if (typeof a.full_id !== 'string') continue;
    if (!groups.has(a.full_id)) groups.set(a.full_id, []);
    groups.get(a.full_id).push(a);
  }
  return [...groups].map(([id, records]) => ({ id, records: records.sort((a, b) => new Date(a.recorded_at) - new Date(b.recorded_at)) }))
    .sort((a, b) => b.id.localeCompare(a.id));
}
