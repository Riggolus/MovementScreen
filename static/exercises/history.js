/**
 * history.js
 * Saved workouts: what is kept, how one compares with the last, and the list in
 * Progress. Names are kept with each record, so it still reads right if the
 * exercise changes or is removed later.
 */
import { backLine } from './back_log.js';
import { isShape } from '../spine/back_shape.js';
import { icon } from '../icons.js';
import { effortText, isEffort, isLoad } from './effort.js';
import { loadText } from './units.js';
import { isTempo, tempoText } from './dose.js';
import { isPace, paceText } from './tempo.js';
import { keepOf, powerText, readSpeed, speedChange, speedLines, speedOfSets } from '../speed/speed.js';
import { heartsOf, heartText, readReadings, readSetHeart } from '../watch/heart.js';

const escape = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

/** As many reps as they could in a time have no target of their own, so timed says how long they had. */
function amountOf({ reps: target, seconds, tempo }, result) {
  const count = result.reps?.length ?? result.count;
  return { unit: count === undefined ? 'seconds' : 'reps', target: target ?? (count === undefined ? seconds : count), done: count ?? result.held,
    ...(!target && count !== undefined && { timed: seconds }), ...(tempo && { tempo }) };
}

/** @param {{step, result, report}[]} done - from createWorkout(). Null when nothing was done */
export function recordOf(name, done, now = new Date()) {
  const sets = done.filter(d => d.report.worked).map(({ step, result, report }) => ({
    exercise: step.exercise.id, version: step.exercise.version, name: step.exercise.name,
    set: step.set, side: step.side ?? null, view: step.view ?? null, ...(step.drill && { drill: true }),
    ...amountOf(step.exercise.dose, result), checked: report.checked,
    ...(result.reps && report.checked && { good: result.reps.filter(r => r.faults.length === 0).length }),
    faults: report.faults.map(f => ({ name: f.name, count: f.count })),
    ...(result.back && { back: result.back }), ...(result.pace && { pace: result.pace }), ...(keepOf(result.speed) && { speed: keepOf(result.speed) }),
  }));
  return sets.length ? { recorded_at: now.toISOString(), name, sets } : null;
}

/** Heart rate in each set of an exercise, when a watch was sending it. */
export function heartLines(record, exercise) {
  const hearts = heartsOf(record);
  return record.sets.flatMap((s, i) => (s.exercise === exercise && hearts[i] ? [`Set ${s.set}${s.side ? `, ${s.side} side` : ''}. ${heartText(hearts[i])}`] : []));
}

/** One exercise's sets together: reps are added up, and a hold is as good as its longest. */
export function totalsOf(record, exercise) {
  const sets = record.sets.filter(s => s.exercise === exercise);
  if (!sets.length) return null;
  const { unit, name } = sets[0], sum = pick => sets.reduce((n, s) => n + (pick(s) ?? 0), 0), counted = sets.filter(s => s.good !== undefined);
  const faults = new Map();
  for (const f of sets.flatMap(s => s.faults)) faults.set(f.name, (faults.get(f.name) ?? 0) + f.count);
  return {
    name, unit, checked: sets.some(s => s.checked), sets: sets.length, value: unit === 'reps' ? sum(s => s.done) : Math.max(...sets.map(s => s.done)),
    good: counted.length ? { reps: sum(s => s.good), of: counted.reduce((n, s) => n + s.done, 0) } : null,
    load: Math.max(0, ...sets.map(s => s.load ?? 0)) || null, effort: sets.findLast(s => s.effort)?.effort ?? null,
    faults: [...faults].map(([fault, count]) => ({ name: fault, count })),
    timed: sets[0].timed ?? null, tempo: sets[0].tempo ?? null,
    paces: sets.filter(s => s.tempo && s.pace).map(s => `Set ${s.set}${s.side ? `, ${s.side} side` : ''} tempo: ${paceText(s.tempo, s.pace)}`),
    speed: speedOfSets(sets), speeds: speedLines(sets),
    backs: sets.map(s => backLine(s.back)).filter(Boolean),
    hearts: heartLines(record, exercise),
  };
}
const valueText = t => `${t.unit === 'reps' ? plural(t.value, 'rep') : `${t.sets > 1 ? 'longest ' : ''}${plural(t.value, 'second')}`}${t.timed ? ` in ${t.timed}-second sets` : ''}${t.load ? ` with ${loadText(t.load)}` : ''}`;
const feltText = t => (t.effort ? `, ${effortText(t.effort)}` : '');

/** @param {Object[]} earlier - newest first */
export function comparison(record, earlier, exercise) {
  const now = totalsOf(record, exercise), before = earlier.map(r => totalsOf(r, exercise)).find(Boolean);
  if (!now || !before || now.unit !== before.unit || now.timed !== before.timed || !(now.checked || now.load || now.effort)) return null; // a timer always runs its full time
  const good = t => (t.good ? `, ${t.good.reps} with good form` : '');
  return `Last time: ${valueText(before)}${good(before)}${feltText(before)}. Now: ${valueText(now)}${good(now)}${feltText(now)}.`;
}

/** The last time an exercise was timed. @param {Object[]} earlier - newest first */
export const lastSpeed = (earlier, exercise) => earlier.map(r => totalsOf(r, exercise)?.speed).find(Boolean) ?? null;

/** The list for Progress, newest first. */
export function workoutsHtml(records) {
  if (!records.length) return '<p class="empty-state">No workouts saved yet. Do one from Exercises and it will show up here.</p>';
  return records.map((r, i) => {
    const date = new Date(r.recorded_at).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' });
    const rows = [...new Set(r.sets.map(s => s.exercise))].map(id => {
      const t = totalsOf(r, id), last = comparison(r, records.slice(i + 1), id);
      return `<h3>${escape(t.name)}</h3>
        <p>${plural(t.sets, 'set')}, ${valueText(t)}${t.good ? `, ${t.good.reps} of ${t.good.of} with good form` : ''}${feltText(t)}${t.tempo ? `. Tempo: ${tempoText(t.tempo)}` : ''}</p>
        ${t.faults.map(f => `<p>${escape(f.name)}: ${plural(f.count, t.unit === 'reps' ? 'rep' : 'time')}</p>`).join('')}
        ${[...new Set(t.backs)].map(b => `<p>${escape(b)}</p>`).join('')}
        ${t.paces.map(p => `<p>${escape(p)}</p>`).join('')}
        ${t.speeds.map(p => `<p>Speed in ${p.replace(/^S/, 's')}</p>`).join('')}${t.speed && powerText(t.speed) ? `<p>Power: about ${powerText(t.speed)}</p>` : ''}
        ${t.hearts.map(h => `<p>${escape(h)}</p>`).join('')}
        ${last ? `<p class="workout-last">${escape(last)}</p>` : ''}${(x => (x ? `<p class="workout-last">${escape(x)}</p>` : ''))(speedChange(t.speed, lastSpeed(records.slice(i + 1), id)))}`;
    }).join('');
    return `<details class="link-card workout-record"${i === 0 ? ' open' : ''}>
      <summary><span><strong>${escape(r.name)}</strong><small>${date}</small></span></summary>
      ${rows}
      <button type="button" class="guided-link" data-delete-workout="${r.id}">${icon('trash', 16)} <span>Delete</span></button>
    </details>`;
  }).join('');
}

/** @param {{remove: (id: number) => Promise}} actions */
export function mountWorkouts(root, records, { remove }) {
  root.innerHTML = workoutsHtml(records);
  root.querySelectorAll('[data-delete-workout]').forEach(b => b.addEventListener('click', async () => {
    const label = b.querySelector('span');
    if (!b.dataset.armed) {
      b.dataset.armed = '1';
      label.textContent = 'Tap again to delete';
      setTimeout(() => { delete b.dataset.armed; label.textContent = 'Delete'; }, 3000);
      return;
    }
    const id = Number(b.dataset.deleteWorkout);
    await remove(id);
    mountWorkouts(root, records.filter(r => r.id !== id), { remove });
  }));
}

// ── Reading a backup ──────────────────────────────────────
const isWhole = n => Number.isInteger(n) && n >= 0 && n < 1e5;
/** A record the app can rely on, or null. Text has already been cleaned. */
export function readWorkout(raw) {
  if (!raw || typeof raw.recorded_at !== 'string' || Number.isNaN(Date.parse(raw.recorded_at)) || typeof raw.name !== 'string' || !Array.isArray(raw.sets)) return null;
  const sets = raw.sets.filter(s => s && typeof s.exercise === 'string' && typeof s.name === 'string' && ['reps', 'seconds'].includes(s.unit) && isWhole(s.done) && isWhole(s.target))
    .map(({ good, back, faults, load, effort, heart, timed, tempo, pace, speed, ...s }) => ({
      ...s, ...(isWhole(timed) && timed > 0 && { timed }), ...(isTempo(tempo) && { tempo, ...(isPace(pace) && { pace }) }), ...(readSpeed(speed) && { speed: readSpeed(speed) }), ...(isWhole(good) && { good }), ...(isLoad(load) && { load }), ...(isEffort(effort) && { effort }),
      faults: Array.isArray(faults) ? faults.filter(f => typeof f?.name === 'string' && isWhole(f.count)) : [],
      ...(readBack(back) && { back: readBack(back) }),
      ...(readSetHeart(heart) && { heart: readSetHeart(heart) }),
    }));
  const readings = readReadings(raw.heart);
  return sets.length ? { recorded_at: raw.recorded_at, name: raw.name, sets, ...(readings.length && { heart: readings }) } : null;
}
function readBack(b) {
  if (typeof b?.problem === 'string') return { problem: b.problem };
  if (!['hold', 'reps'].includes(b?.kind) || (b.kind === 'reps' && ![b.change, b.bend].some(Number.isFinite))) return null;
  return { kind: b.kind, ...(Number.isFinite(b.change) && { change: b.change }), ...(Number.isFinite(b.bend) && { bend: b.bend }), ...(Number.isFinite(b.percent) && { percent: b.percent }), shapes: Array.isArray(b.shapes) ? b.shapes.filter(isShape) : [] };
}
