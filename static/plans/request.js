/**
 * request.js
 * Turns saved screens and workouts into a plan request. Only codes and numbers
 * go in: no names, notes, dates or video.
 */
import { FORMAT } from './plan.js';
import { FINDINGS, NOT_TARGETED } from './rules.js';
import { STEADY_DEG } from '../exercises/back_log.js';
import { HINGE_ROUNDING } from '../spine/back_ratings.js';

const DAY = 864e5, [ROUNDED_PERCENT] = HINGE_ROUNDING;
const CODES = [...FINDINGS.map(f => [f.code, f.name]), ...NOT_TARGETED].reverse(); // walking first, as its names overlap others
const ageInDays = (when, now) => Math.max(0, Math.floor((now - new Date(when)) / DAY));
const newestFirst = list => [...list].sort((a, b) => new Date(b.recorded_at) - new Date(a.recorded_at));

/** The latest screen of each movement. An older one has been replaced. */
function latest(assessments) {
  const seen = new Map();
  for (const a of newestFirst(assessments)) if (a.worst_severity !== 'not_assessable' && !seen.has(a.screen_type)) seen.set(a.screen_type, a);
  return [...seen.values()];
}

export function findingsOf(assessments, now = new Date()) {
  const found = new Map();
  for (const a of latest(assessments)) for (const f of a.findings ?? []) {
    const code = a.screen_type === 'gait' ? 'walking' : CODES.find(([, name]) => name.test(f.name.split(' · ')[0]))?.[0];
    if (!code || !['mild', 'moderate', 'severe'].includes(f.severity)) continue;
    const side = /^(Left|Right) /.exec(f.name)?.[1].toLowerCase() ?? null, confidence = f.confidence?.level ?? 'medium', key = [code, side, a.screen_type].join();
    const before = found.get(key), rank = x => ['mild', 'moderate', 'severe'].indexOf(x.severity);
    const one = { code, side, severity: f.severity, confidence, seen_in: [a.screen_type], age_days: ageInDays(a.recorded_at, now) };
    if (!before || rank(one) > rank(before)) found.set(key, one);
  }
  return [...found.values()];
}

/** Pain they reported in the last two weeks, to fill in the question. They can change it. */
export function recentPain(assessments, now = new Date()) {
  const areas = latest(assessments).filter(a => a.pain?.reported && ageInDays(a.recorded_at, now) <= 14).flatMap(a => (a.pain.areas?.length ? a.pain.areas : ['Other']));
  return [...new Set(areas)];
}

/** The last few times they did each exercise, newest first. */
export function historyOf(workouts, library) {
  const byId = new Map(library.map(e => [e.id, e])), history = new Map();
  for (const w of newestFirst(workouts)) for (const id of new Set(w.sets.map(s => s.exercise))) {
    const ex = byId.get(id), sets = w.sets.filter(s => s.exercise === id && !s.timed && !s.drill), // as many as they can has no target to judge by, and a drill between sets is meant to be easy
      recent = history.get(id) ?? [];
    if (!ex || !sets.some(s => s.checked) || recent.length === 3) continue; // a timer alone says nothing about form
    const counted = sets.filter(s => s.good !== undefined), reps = counted.reduce((n, s) => n + s.done, 0), faults = {};
    for (const f of sets.flatMap(s => s.faults)) {
      const known = ex.tracking?.faults.find(x => ['Left', 'Right'].some(side => x.name.replace('{Side}', side) === f.name));
      if (known) faults[known.id] = (faults[known.id] ?? 0) + f.count;
    }
    // Hinges and squats report the back separately from their form faults
    const rounded = sets.filter(s => s.back?.kind === 'reps' && (s.back.percent !== undefined ? s.back.percent > ROUNDED_PERCENT : s.back.change >= STEADY_DEG)).length;
    if (rounded) faults['back-rounding'] = Math.max(faults['back-rounding'] ?? 0, rounded);
    recent.push({
      sets: new Set(sets.map(s => s.set)).size, target: sets[0].target, done: Math.min(...sets.map(s => s.done)),
      good_share: counted.length ? (reps ? counted.reduce((n, s) => n + s.good, 0) / reps : 0) : null, faults, spare: null,
    });
    history.set(id, recent);
  }
  return [...history].map(([exercise, recent]) => ({ exercise, recent }));
}

/** Plan workouts are saved under this name, which is how the next one knows whose turn it is. */
export const planName = session => `My plan, session ${session}`;
export const nextSession = workouts => (newestFirst(workouts).find(w => /^My plan, session [12]$/.test(w.name))?.name.endsWith('1') ? 2 : 1);

/** @param {{health_ok, goals, minutes, days_per_week, equipment, level, pain?, session?, core_first?, core_first_sets?}} answers */
export function requestFrom({ assessments, workouts, library, answers, now = new Date() }) {
  const { health_ok, goals, minutes, days_per_week, equipment, level, pain = recentPain(assessments, now), session = 1, core_first = false, core_first_sets = 2, pairs = 'auto' } = answers;
  return { format: FORMAT, findings: findingsOf(assessments, now), pain, health_ok, goals, minutes, days_per_week, session, equipment, level, core_first, core_first_sets, pairs, history: historyOf(workouts, library) };
}
