/**
 * dose.js
 * How much of an exercise, how fast and with how much rest. That belongs to the person's
 * program, not to the exercise: the numbers in its file are only where to start.
 *
 * A dose: { sets, reps | seconds, rest_s, tempo?: [lowering, bottom, lifting, top] } in seconds.
 * So far only squats, hinges with both feet down, and exercises with by_reps can be changed. No page needed for the first
 * half, so plans and tests can use it.
 */
import { numberWord } from '../voice.js';
import { checksDown, checksPause } from './tempo.js';

const KEY = 'ms_doses'; // part of a backup, like other settings
const LIMITS = { sets: [1, 6], reps: [1, 50], seconds: [10, 120], rest_s: [15, 300] };
const START = { reps: 15, seconds: 30 }; // for the way its file doesn't have
export const TEMPOS = [[null, 'Normal'], [[3, 0, 1, 0], 'Slow on the way down'], [[1, 2, 1, 0], 'Pause at the bottom'], [[3, 2, 1, 0], 'Slow down, then pause']];

const isObject = v => v !== null && typeof v === 'object' && !Array.isArray(v);
const inside = (v, [min, max]) => Number.isInteger(v) && v >= min && v <= max;
export const isTempo = v => Array.isArray(v) && v.length === 4 && v.every(s => inside(s, [0, 10])) && v[0] + v[2] > 0;

/** Families by their first exercise. Knees stay soft in a hip hinge and bend in a deadlift, so those are two movements. */
const inFamily = (e, first) => e.id === first || e.parent === first;
export const isSquat = e => !!e.tracking?.reps && inFamily(e, 'squat');
/** Reps the camera counts, with a way down that can be timed. */
export const takesTempo = e => !!e.tracking?.reps && ['squat', 'hip-hinge', 'barbell-deadlift'].some(first => inFamily(e, first));
/** Done without the camera, but one of them is still a rep. */
const selfCounted = e => e.coaching === 'guided' && !!e.by_reps;
/** Sets, reps and rest belong to the person's program, so they can be changed in everything that has reps. */
export const canChange = e => !!e.tracking?.reps || selfCounted(e);

/** "3 s down, 2 s hold, 1 s up" */
export const tempoText = ([down, bottom, up, top]) => [`${down} s down`, bottom && `${bottom} s hold`, `${up} s up`, top && `${top} s at the top`].filter(Boolean).join(', ');
const secondsWord = n => `${numberWord(n)} second${n === 1 ? '' : 's'}`;
function tempoSay([down, bottom, up, top]) {
  const parts = [down > 1 ? `take ${secondsWord(down)} to go down` : 'go down', bottom && `hold for ${secondsWord(bottom)}`, up > 1 ? `take ${secondsWord(up)} to come up` : 'come up', top && `wait ${secondsWord(top)} at the top`].filter(Boolean);
  return `Go. Each time, ${parts.slice(0, -1).join(', ')}, then ${parts.at(-1)}.`;
}

/** A dose this exercise can use, or null. It may come from a restored backup. */
export function readDose(exercise, raw) {
  if (!canChange(exercise) || !isObject(raw) || !inside(raw.sets, LIMITS.sets) || !inside(raw.rest_s, LIMITS.rest_s)) return null;
  const unit = raw.reps !== undefined ? 'reps' : 'seconds';
  if (!inside(raw[unit], LIMITS[unit])) return null;
  return { sets: raw.sets, [unit]: raw[unit], rest_s: raw.rest_s, ...(takesTempo(exercise) && isTempo(raw.tempo) && { tempo: raw.tempo }) };
}

/** The exercise as it will be done. Everything about how to move stays the same. */
export function prescribe(exercise, { sets, reps, seconds, rest_s, tempo }) {
  const { each_side } = exercise.dose, paced = tempo && takesTempo(exercise);
  return {
    ...exercise, dose: { sets, ...(reps ? { reps } : { seconds }), ...(each_side && { each_side: true }), rest_s, ...(paced && { tempo }) },
    ...(seconds && exercise.prompts && { prompts: exercise.prompts.filter(p => p.at_s < seconds) }), // a shorter hold ends before some of them
    ...(paced && { tracking: { ...exercise.tracking, start_say: tempoSay(tempo) } }),
  };
}

// ── What they chose last ──────────────────────────────────
function readAll() { try { const all = JSON.parse(localStorage.getItem(KEY)); return isObject(all) ? all : {}; } catch { return {}; } }
export function chosenDose(exercise) {
  const all = readAll();
  return (Object.hasOwn(all, exercise.id) && readDose(exercise, all[exercise.id])) || null;
}
function keep(exercise, dose) {
  const { [exercise.id]: _, ...rest } = readAll();
  try { localStorage.setItem(KEY, JSON.stringify(dose ? { ...rest, [exercise.id]: dose } : rest)); } catch { /* it still counts for this workout */ }
}

// ── Choosing ──────────────────────────────────────────────
const STEP = { sets: 1, reps: 1, seconds: 5, rest_s: 15 };

/** @param {(exercise: Object) => void} changed - with the exercise as it will be done, also once at the start */
export function mountDose(el, exercise, changed) {
  if (!canChange(exercise)) { changed(exercise); return; }
  const suggested = readDose(exercise, exercise.dose);
  let dose = chosenDose(exercise) ?? suggested;
  const set = next => { dose = next; keep(exercise, dose); draw(); };
  function draw() {
    const unit = dose.reps ? 'reps' : 'seconds', tempo = JSON.stringify(dose.tempo ?? null), known = TEMPOS.some(([t]) => JSON.stringify(t) === tempo);
    const row = (key, name, text) => `<div class="dose-row"><span>${name}</span><span class="dose-step">
      <button type="button" data-step="${key}" data-by="-1" aria-label="Less: ${name.toLowerCase()}"${dose[key] <= LIMITS[key][0] ? ' disabled' : ''}>−</button><strong role="status">${text}</strong>
      <button type="button" data-step="${key}" data-by="1" aria-label="More: ${name.toLowerCase()}"${dose[key] >= LIMITS[key][1] ? ' disabled' : ''}>+</button></span></div>`;
    el.innerHTML = `
      <details class="more dose-form"${el.querySelector('details')?.open ? ' open' : ''}><summary>Change sets, ${takesTempo(exercise) ? 'rest or tempo' : 'reps or rest'}</summary>
        ${row('sets', 'Sets', dose.sets)}
        <div class="dose-row"><span>Count by</span><div class="unit-switch" role="group" aria-label="Count by">${[['reps', 'Reps'], ['seconds', 'Time']].map(([u, name]) => `<button type="button" data-unit="${u}" aria-pressed="${u === unit}">${name}</button>`).join('')}</div></div>
        ${unit === 'reps' ? row('reps', 'Reps', dose.reps) : row('seconds', 'Time', `${dose.seconds} s`)}
        ${row('rest_s', 'Rest', `${dose.rest_s} s`)}
        ${takesTempo(exercise) ? `<label class="dose-row"><span>Tempo</span><select data-tempo>${[...TEMPOS, ...(known ? [] : [[dose.tempo, 'Your own']])].map(([t, name]) => `<option value="${JSON.stringify(t)}"${JSON.stringify(t) === tempo ? ' selected' : ''}>${name}</option>`).join('')}</select></label>
          ${dose.tempo ? `<p class="guided-note">${tempoText(dose.tempo)}. The voice tells you at the start of each set${checksDown(dose.tempo) || checksPause(dose.tempo) ? `, and the camera times ${[checksDown(dose.tempo) && 'the way down', checksPause(dose.tempo) && 'the pause'].filter(Boolean).join(' and ')}` : ''}.</p>` : ''}` : ''}
        ${selfCounted(exercise) && unit === 'reps' ? '<p class="guided-note">Count them yourself, then tap <strong>Set done</strong>. You can correct the number afterwards.</p>' : ''}
        <button type="button" class="guided-link" data-suggested>Back to the suggested numbers</button>
      </details>`;
    el.querySelectorAll('[data-step]').forEach(b => b.addEventListener('click', () => {
      const { step: key, by } = b.dataset, [min, max] = LIMITS[key];
      set({ ...dose, [key]: Math.min(max, Math.max(min, dose[key] + STEP[key] * Number(by))) });
      el.querySelector(`[data-step=${key}][data-by="${by}"]`).focus();
    }));
    el.querySelectorAll('[data-unit]').forEach(b => b.addEventListener('click', () => {
      const to = b.dataset.unit, { reps, seconds, ...rest } = dose;
      if (!dose[to]) set({ ...rest, [to]: suggested[to] ?? START[to] });
      el.querySelector(`[data-unit=${to}]`).focus();
    }));
    el.querySelector('[data-tempo]')?.addEventListener('change', e => {
      const { tempo: _, ...rest } = dose, chosen = JSON.parse(e.target.value);
      set({ ...rest, ...(chosen && { tempo: chosen }) });
      el.querySelector('[data-tempo]').focus();
    });
    el.querySelector('[data-suggested]').addEventListener('click', () => { dose = suggested; keep(exercise, null); draw(); });
    changed(prescribe(exercise, dose));
  }
  draw();
}
