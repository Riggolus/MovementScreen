/**
 * speed_view.js
 * The admin's trial of speed and power: the card to start one, its results, and
 * comparing them with a slow-motion video. Kept on this phone only.
 */
import { defaultLengths, getBody } from '../analysis/body_measurements.js';
import { convert, fromKg, getUnit, loadText, onUnit, toKg, unitSwitchHtml } from '../exercises/units.js';
import { EDGE_CM, errorsOf, MIN_LOSS_REPS, powerOf, SLOWED, slowdownOf, speedOf } from './rep_speed.js';

const escape = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
const shortDate = iso => new Date(iso).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
/** Only where the weight moves with the shoulders, straight up. */
export const SPEED_EXERCISES = ['goblet-squat'];
// Not "ms_", as those are saved in backups
const KEY = 'movementscreen_speed_trials', KEEP = 20, REPS = 8, MAX_REPS = 30;
const PROBLEM = {
  unseen: 'Your reps could not be timed. Keep your whole body in view, side-on.',
  scale: 'Your size in the picture could not be worked out. Stand up tall for a moment before the first rep.',
  slow: 'This phone saw too few pictures a second to time you. Close other apps and try again.',
};

function allTrials() { try { const t = JSON.parse(localStorage.getItem(KEY)); return Array.isArray(t) ? t : []; } catch { return []; } }
function save(trial) {
  const others = allTrials().filter(t => t.at !== trial.at);
  localStorage.setItem(KEY, JSON.stringify([trial, ...others].sort((a, b) => b.at.localeCompare(a.at)).slice(0, KEEP)));
}

/** The same exercise and form checks, only told to stand up fast. */
export const speedTrialOf = (exercise, reps = exercise.dose.reps) => ({ ...exercise, dose: { ...exercise.dose, reps }, tracking: { ...exercise.tracking, start_say: 'Go. Lower under control, then stand up as fast as you can. Keep your feet on the floor.' } });

/** @returns {Object|null} null when nothing was counted */
export function trialFrom(exercise, setup, done, speed) {
  if (!done.some(d => d.result.reps?.length)) return null;
  const sets = speed.finish(done.map(d => d.result.reps?.length ?? 0)).map((s, i) => ({ ...s, good: done[i].result.reps.filter(r => r.faults.length === 0).length }));
  const trial = { at: new Date().toISOString(), exercise: exercise.id, load: setup.load, body: setup.body, height: setup.height, measured: setup.measured, reps: setup.reps, advise: setup.advise, sets, checks: {} };
  try { save(trial); } catch { /* storage is full: it can still be read now */ }
  return trial;
}

/** @param {{start: (setup) => void, show: (trial) => void}} actions */
export function mountSpeedCard(el, exercise, { start, show }) {
  let unit = getUnit();
  const trials = allTrials().filter(t => t.exercise === exercise.id), last = trials[0], lengths = getBody()?.lengths ?? null, shown = kg => (kg ? fromKg(kg, unit) : '');
  const field = (label, name, value, hint = '') => `<label>${label}${hint && `<small>${hint}</small>`}<input type="number" inputmode="decimal" step="any" name="${name}" value="${value ?? ''}" /></label>`;
  el.innerHTML = `
    <div class="link-card">
      <h3>Speed and power trial (admin)</h3>
      <p>Two sets, side-on. Estimates how fast you stand up and your average power. Your form is checked as usual.</p>
      <form class="draft-form" novalidate>
        ${unitSwitchHtml(unit)}
        <div class="draft-numbers">${field('Weight you hold', 'load', shown(last?.load))}${field('Body weight', 'body', shown(last?.body), 'Optional')}${field('Reps in each set', 'reps', last?.reps ?? REPS)}${lengths ? '' : field('Your height, cm', 'height', last?.height)}</div>
        <label class="draft-tick"><input type="checkbox" name="advise" ${last?.advise === false ? '' : 'checked'} />Tell me when I've slowed down enough to stop</label>
        <p class="data-note">${lengths ? 'Distances use your saved body measurements.' : 'Measuring yourself under Body gives better distances than height alone.'}</p>
        <div class="data-actions"><button type="submit" class="btn-ghost">Start speed trial</button></div>
        <p class="data-status" role="alert"></p>
      </form>
      ${trials.length ? `<details><summary>Earlier trials (${trials.length})</summary><div class="data-actions">${trials.map((t, i) => `<button type="button" class="btn-ghost" data-trial="${i}">${shortDate(t.at)}, ${loadText(Number(t.load))}</button>`).join('')}</div></details>` : ''}
    </div>`;
  const form = el.querySelector('form'), value = name => Number(form.elements[name]?.value || NaN);
  onUnit(el, (now, before) => { unit = now; for (const n of ['load', 'body']) form.elements[n].value = convert(form.elements[n].value, before, now); });
  form.addEventListener('submit', e => {
    e.preventDefault();
    const load = toKg(value('load'), unit), body = form.elements.body.value === '' ? null : toKg(value('body'), unit), reps = value('reps'), height = lengths ? null : value('height');
    const wrong = !(load > 0 && load <= 300) ? `Enter the weight you hold, in ${unit}.` : body !== null && !(body >= 25 && body <= 300) ? `Enter your body weight in ${unit}, or leave it empty.`
      : !(Number.isInteger(reps) && reps >= MIN_LOSS_REPS && reps <= MAX_REPS) ? `Choose ${MIN_LOSS_REPS} to ${MAX_REPS} reps.`
      : !lengths && !(height >= 100 && height <= 230) ? 'Enter your height in cm.' : null;
    if (wrong) { el.querySelector('.data-status').textContent = wrong; return; }
    start({ load, body, height, reps, advise: form.elements.advise.checked, measured: !!lengths, lengths: lengths ?? defaultLengths(height) });
  });
  el.querySelectorAll('[data-trial]').forEach(b => b.addEventListener('click', () => show(trials[b.dataset.trial])));
}

const signed = v => `${v > 0 ? '+' : ''}${Math.round(v * 100)}%`;
function errorText(e) {
  if (!e) return 'Fill in a distance and a time for at least one rep.';
  const part = (name, x) => `${name} off by ${Math.round(x.typical * 100)}% (${signed(x.bias)} overall)`;
  return `Over ${plural(e.reps, 'rep')}: ${part('distance', e.distance)}, ${part('time', e.time)}, ${part('speed', e.speed)}.${e.reps < 10 ? ' Check at least 10 reps before trusting this.' : ''}`;
}

/** Everything as plain text, to send to someone. */
export function textOf(trial) {
  const rows = trial.sets.flatMap((s, i) => s.reps.map((r, j) => { const c = trial.checks[`${i}-${j}`]; return `${i + 1}.${j + 1}\t${r ? `${r.cm} cm\t${r.s} s\t${speedOf(r).toFixed(2)} m/s` : 'not timed'}${c ? `\tvideo: ${c.cm || '?'} cm, ${c.s || '?'} s` : ''}`; }));
  return [`${trial.exercise}, ${trial.load} kg, ${trial.measured ? 'measured body' : 'height only'}, ${trial.sets.map(s => `${s.fps} pictures/s${s.advised ? `, told to stop after rep ${s.advised + 1}` : ''}`).join(' and ')}`, ...rows, ...(Object.keys(trial.checks).length ? [errorText(errorsOf(trial.sets, trial.checks))] : [])].join('\n');
}

/** How fast each rep was. The ones slow enough to stop at are in another colour, with how much slower. */
function barsHtml(reps) {
  const speeds = reps.map(r => r && speedOf(r)), best = Math.max(...speeds.filter(Boolean));
  const bar = (v, i) => { const slower = v ? Math.round((1 - v / best) * 100) : 0; return `<li class="${v && slower >= SLOWED * 100 ? 'is-slow' : ''}"><span>${v === best ? 'Best' : slower >= SLOWED * 100 ? `−${slower}%` : ''}</span><i style="height:${v ? Math.round(v / best * 90) : 0}px"></i>${i + 1}</li>`; };
  return `<div class="tile"><h3>Speed of each rep</h3><ol class="rep-bars" aria-hidden="true">${speeds.map(bar).join('')}</ol></div>`;
}

export function showTrial(root, exercise, trial, back) {
  const setHtml = (s, i) => {
    const timed = s.reps.filter(Boolean), slower = slowdownOf(s.reps), speed = timed.length && timed.reduce((n, r) => n + speedOf(r), 0) / timed.length;
    const power = timed.map(r => powerOf(r, trial.load, trial.body)), avg = key => Math.round(power.reduce((n, p) => n + p[key], 0) / power.length / 5) * 5;
    return `
      <h2 class="section-title">Set ${i + 1}</h2>
      <p class="guided-note">${s.good} of ${plural(s.counted, 'rep')} with good form. ${timed.length} timed, from ${s.fps} pictures a second.</p>
      ${s.problem ? (s.counted ? `<p class="guided-note">${PROBLEM[s.problem]}</p>` : '') : `
        <div class="link-card">
          <h3>${speed.toFixed(2)} m/s on average</h3>
          <p>About ${avg('weight')} W to move the weight${trial.body ? `, or ${avg('total')} W with your own body` : ''}.</p>
          <p>${slower === null ? `At least ${MIN_LOSS_REPS} timed reps are needed to see if you slowed down.` : slower >= SLOWED ? `Your last two reps were ${Math.round(slower * 100)}% slower than your fastest. That's a good point to stop a set, or go lighter.` : `Your last two reps were ${Math.round(slower * 100)}% slower than your fastest.`}</p>
          ${s.advised ? `<p>You were told to stop after rep ${s.advised + 1}${s.counted > s.advised + 1 ? `, and did ${plural(s.counted - s.advised - 1, 'rep')} more` : ', and you did'}.</p>` : ''}
        </div>
        ${barsHtml(s.reps)}
        <ul class="exercise-sets">${s.reps.map((r, j) => `<li><span>Rep ${j + 1}</span><strong>${r ? `${speedOf(r).toFixed(2)} m/s<small>${Math.round(r.cm)} cm in ${r.s.toFixed(2)} s</small>` : 'Not timed'}</strong></li>`).join('')}</ul>`}`;
  };
  const checkRow = (r, i, j) => (r ? `<fieldset><legend>Set ${i + 1}, rep ${j + 1}</legend><div class="draft-numbers">${[['cm', 'Distance, cm'], ['s', 'Time, seconds']].map(([k, label]) => `<label>${label}<input type="number" inputmode="decimal" step="any" data-check="${i}-${j}" data-part="${k}" value="${trial.checks[`${i}-${j}`]?.[k] || ''}" /></label>`).join('')}</div></fieldset>` : '');
  root.innerHTML = `
    <div class="guided">
      <h1>Speed trial</h1>
      <p class="guided-lead">${escape(exercise.name)}, ${loadText(Number(trial.load))}, ${shortDate(trial.at)}</p>
      <p class="guided-note">These are estimates that haven't been checked yet. The slowest ${EDGE_CM} cm at the bottom and top are left out, so a bar speed sensor would show a little less.</p>
      ${trial.sets.map(setHtml).join('')}
      <details class="exercise-list">
        <summary>Check it with a slow-motion video</summary>
        <ol class="exercise-steps">
          <li>Film the same set from the side with a second phone in slow motion, level with your chest.</li>
          <li>Tape a tape measure upright to a wall or pole in line with you, as close to the weight's path as you can.</li>
          <li>For each rep, read the lowest and highest point of the weight. Take ${2 * EDGE_CM} cm off the difference: that's the distance.</li>
          <li>Time it from ${EDGE_CM} cm above the lowest point to ${EDGE_CM} cm below the highest, as the app does. Divide by how much the video was slowed down.</li>
        </ol>
        <form class="draft-form">${trial.sets.map((s, i) => s.reps.map((r, j) => checkRow(r, i, j)).join('')).join('')}</form>
      </details>
      <p class="guided-note" role="status" data-errors></p>
      <div class="draft-actions"><button class="btn-ghost" data-go="copy">Copy the results</button></div>
      <div class="guided-actions"><button class="btn-primary" data-go="back">Back to the exercise</button></div>
    </div>`;
  const $ = s => root.querySelector(s), errors = $('[data-errors]');
  const showErrors = () => { errors.textContent = Object.keys(trial.checks).length ? errorText(errorsOf(trial.sets, trial.checks)) : ''; };
  root.querySelector('form').addEventListener('submit', e => e.preventDefault());
  root.querySelectorAll('[data-check]').forEach(input => input.addEventListener('change', () => {
    const c = { ...trial.checks[input.dataset.check], [input.dataset.part]: Number(input.value) || 0 };
    if (c.cm || c.s) trial.checks[input.dataset.check] = c; else delete trial.checks[input.dataset.check];
    showErrors();
    try { save(trial); } catch { errors.textContent += ' It could not be saved on this phone.'; }
  }));
  $('[data-go=copy]').addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(textOf(trial)); errors.textContent = 'Copied.'; } catch { errors.textContent = 'Copying is not allowed in this browser.'; }
  });
  $('[data-go=back]').addEventListener('click', back);
  showErrors();
  window.scrollTo(0, 0);
}
