/**
 * speed.js
 * Speed and power for everyone: the switch on an exercise's page, what is kept with
 * each set, and how it reads afterwards. The measuring itself is in rep_speed.js.
 *
 * Power needs the weight, which is asked after the workout, so only the lifts are kept
 * and the rest is worked out when it's shown.
 */
import { takesTempo } from '../exercises/dose.js';
import { convert, fromKg, getUnit, loadText, onUnit, toKg, unitSwitchHtml } from '../exercises/units.js';
import { powerOf, SLOWED, slowdownOf, speedOf } from './rep_speed.js';

const ON_KEY = 'ms_speed_on', BODY_KEY = 'ms_body_weight';
const WEIGHTS = ['dumbbell', 'kettlebell', 'barbell'];
const read = (key, fallback) => { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; } };
const write = (key, value) => { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* it still counts for this workout */ } };
const mean = v => v.reduce((a, b) => a + b, 0) / v.length;

/** Squats with a weight, which moves straight up with the shoulders and is seen from the side. */
export const canTime = e => takesTempo(e) && !!e.guide?.views?.includes('lateral') && e.planning.equipment.flat().some(x => WEIGHTS.includes(x));
export const isOn = e => { const on = read(ON_KEY, []); return canTime(e) && Array.isArray(on) && on.includes(e.id); };
function turn(e, on) { const now = read(ON_KEY, []), rest = (Array.isArray(now) ? now : []).filter(id => id !== e.id); write(ON_KEY, on ? [...rest, e.id] : rest); }

const isBody = v => typeof v === 'number' && v >= 25 && v <= 300;
export const bodyWeight = () => { const kg = read(BODY_KEY, null); return isBody(kg) ? kg : null; };

/** The same exercise, filmed from the side, and told to stand up fast. How they go down doesn't change. */
export function fast(exercise) {
  const say = exercise.dose.tempo ? exercise.tracking.start_say.replace(/,? then (take .*? to )?come up\.$/, ', then stand up fast.') : 'Go. Lower under control, then stand up fast.';
  return { ...exercise, tracking: { ...exercise.tracking, start_say: `${say} Keep your feet on the floor.` } };
}

/** What to keep with a set. Null when no rep could be timed. */
export const keepOf = (timed, body = bodyWeight()) => (timed?.reps.some(Boolean) ? { reps: timed.reps, ...(body && { body }), ...(timed.advised && { advised: timed.advised }) } : null);
const isLift = r => r === null || (!!r && [r.cm, r.s].every(v => typeof v === 'number' && v > 0 && v < 300));
/** From a backup. */
export function readSpeed(raw) {
  if (!Array.isArray(raw?.reps) || raw.reps.length > 200 || !raw.reps.every(isLift) || !raw.reps.some(Boolean)) return null;
  return keepOf({ reps: raw.reps.map(r => r && { cm: r.cm, s: r.s }), ...(Number.isInteger(raw.advised) && raw.advised > 0 && { advised: raw.advised }) }, isBody(raw.body) ? raw.body : null);
}

const tidy = watts => Math.round(watts / 5) * 5;
/** All the sets of an exercise together. Null when none were timed. */
export function speedOfSets(sets) {
  const timed = sets.filter(s => s.speed), lifts = timed.flatMap(s => s.speed.reps.filter(Boolean).map(r => ({ r, s })));
  if (!lifts.length) return null;
  const loaded = lifts.filter(l => l.s.load), watts = loaded.map(({ r, s }) => powerOf(r, s.load, s.speed.body ?? null));
  return {
    speed: mean(lifts.map(l => speedOf(l.r))), load: loaded.length ? Math.max(...loaded.map(l => l.s.load)) : null,
    weight: watts.length ? tidy(mean(watts.map(w => w.weight))) : null, total: watts.length && watts.every(w => w.total) ? tidy(mean(watts.map(w => w.total))) : null,
  };
}

/** "Set 1: 0.62 m/s on average. 24% slower by the last two reps" */
export function speedLines(sets) {
  return sets.filter(s => s.speed).map(s => {
    const { speed } = speedOfSets([s]), slower = slowdownOf(s.speed.reps), percent = Math.round((slower ?? 0) * 100);
    return `Set ${s.set}: ${speed.toFixed(2)} m/s on average${slower === null || percent < 5 ? '' : `. Your last two reps were ${percent}% slower than your fastest${slower >= SLOWED ? ', a good point to stop' : ''}`}`;
  });
}
export const powerText = ({ weight, total }) => (weight === null ? null : `${weight} W to move the weight${total ? `, ${total} W with your own body` : ''}`);

const SAME_LOAD = 0.5, CLEAR = 0.1;
/** Next to the last time with the same weight. Small differences can be the camera, so they aren't called better or worse. */
export function speedChange(now, before) {
  if (!now?.load || !before?.load || Math.abs(now.load - before.load) > SAME_LOAD) return null;
  const change = now.speed / before.speed - 1;
  return `Last time with ${loadText(now.load)}: ${before.speed.toFixed(2)} m/s. ${Math.abs(change) < CLEAR ? 'About the same now.' : `${Math.round(Math.abs(change) * 100)}% ${change > 0 ? 'faster' : 'slower'} now.`}`;
}

/** How fast each rep was. The ones slow enough to stop at are in another colour, with how much slower. */
export function barsHtml(reps, title = 'Speed of each rep') {
  const speeds = reps.map(r => r && speedOf(r)), best = Math.max(...speeds.filter(Boolean));
  const bar = (v, i) => { const slower = v ? Math.round((1 - v / best) * 100) : 0; return `<li class="${v && slower >= SLOWED * 100 ? 'is-slow' : ''}"><span>${v === best ? 'Best' : slower >= SLOWED * 100 ? `−${slower}%` : ''}</span><i style="height:${v ? Math.round(v / best * 90) : 0}px"></i>${i + 1}</li>`; };
  return `<div class="tile"><h3>${title}</h3><ol class="rep-bars" aria-hidden="true">${speeds.map(bar).join('')}</ol></div>`;
}

/** After a workout. Drawn again when the weight is filled in. */
export function speedHtml(sets, before = null) {
  const all = speedOfSets(sets), change = all && speedChange(all, before);
  if (!all) return '';
  return `
    <h2 class="section-title">Speed and power</h2>
    <div class="tiles score">
      <div class="tile is-sky"><strong class="tile-number">${all.speed.toFixed(2)}<small> m/s</small></strong><p>average speed standing up</p></div>
      <div class="tile is-lilac"><strong class="tile-number">${all.weight === null ? '–' : `${all.total ?? all.weight}<small> W</small>`}</strong><p>${all.weight === null ? 'power. Add the weight below to see it' : `average power${all.total ? `, ${all.weight} W of it on the weight` : ' on the weight'}`}</p></div>
    </div>
    ${change ? `<p class="speed-change">${change}</p>` : ''}
    ${sets.filter(s => s.speed).map(s => barsHtml(s.speed.reps, `Set ${s.set}, each rep`)).join('')}
    <p class="guided-note">${speedLines(sets).map(l => `${l}.`).join(' ')} These are estimates from the camera. They compare best with your own earlier sets, with the phone in the same place.</p>`;
}

/**
 * The switch on the exercise's page.
 * @param {{getHeight: () => number|null, setHeight: (cm: number) => void, measured: boolean}} person
 * @param {(on: boolean) => void} changed - also once at the start
 * @returns {() => string|null} call before starting: what is still missing
 */
export function mountSpeedSwitch(el, exercise, { getHeight, setHeight, measured }, changed) {
  if (!canTime(exercise)) { changed(false); return () => null; }
  let on = isOn(exercise), unit = getUnit();
  const needsHeight = !measured && !getHeight();
  el.innerHTML = `
    <section class="tile is-lilac speed-card">
      <label class="speed-switch"><span><strong>Measure speed and power</strong><small>Film from the side and stand up fast. It tells you when you slow down enough to stop</small></span>
        <span class="sw-toggle"><input type="checkbox"${on ? ' checked' : ''} /><span class="sw-slider"></span></span></label>
      <div data-more>
        ${needsHeight ? '<label class="speed-field"><span>Your height<small>To turn the picture into distance</small></span><span class="speed-box"><input type="number" inputmode="numeric" min="100" max="230" data-height /> cm</span></label>' : ''}
        <label class="speed-field" for="speed-body"><span>Body weight<small>Optional. You lift most of it too</small></span></label>
        <div class="speed-box"><input id="speed-body" type="number" inputmode="decimal" step="any" min="0" value="${bodyWeight() ? convert(String(fromKg(bodyWeight(), unit)), unit, unit) : ''}" />${unitSwitchHtml(unit)}</div>
      </div>
      <p class="data-status" role="alert"></p>
    </section>`;
  const more = el.querySelector('[data-more]'), status = el.querySelector('.data-status'), body = el.querySelector('#speed-body'), height = el.querySelector('[data-height]');
  const show = () => { more.hidden = !on; status.textContent = ''; changed(on); };
  el.querySelector('[type=checkbox]').addEventListener('change', e => { on = e.target.checked; turn(exercise, on); show(); });
  body.addEventListener('change', () => {
    const kg = body.value === '' ? null : toKg(Number(body.value), unit);
    if (kg !== null && !isBody(kg)) { status.textContent = `Enter your body weight in ${unit}, or leave it empty.`; return; }
    status.textContent = '';
    write(BODY_KEY, kg);
  });
  onUnit(el, (now, was) => { unit = now; body.value = convert(body.value, was, now); });
  height?.addEventListener('change', () => { const cm = Number(height.value); if (cm >= 100 && cm <= 230) { setHeight(cm); status.textContent = ''; } });
  show();
  return () => {
    if (!on || measured || getHeight()) return null;
    status.textContent = 'Enter your height in cm first, between 100 and 230.';
    height?.focus();
    return status.textContent;
  };
}
