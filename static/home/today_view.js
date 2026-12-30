/**
 * today_view.js
 * The first screen: today's workout, how the week is going, and the movement check.
 */
import { getWorkouts } from '../db/local_db.js';
import { faceSvg } from '../demos/athlete.js';
import { movementScene, overheadFront } from '../demos/scenes.js';
import { playDemo } from '../demos/player.js';
import { getSession, hasFinishedOne } from '../guided/plan.js';
import { icon } from '../icons.js';

const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
export const faceHtml = (cls = '') => `<span class="face ${cls}">${faceSvg(overheadFront(0))}</span>`;

/** Monday, at the start of the day. */
export function weekStart(now = new Date()) {
  return new Date(now.getFullYear(), now.getMonth(), now.getDate() - (now.getDay() + 6) % 7);
}
/** @param {Object[]} workouts - newest first */
export function weekOf(workouts, now = new Date()) {
  const from = weekStart(now), week = workouts.filter(w => new Date(w.recorded_at) >= from), last = workouts[0];
  const counted = last?.sets.filter(s => s.unit === 'reps' && s.good !== undefined) ?? [], sum = key => counted.reduce((n, s) => n + s[key], 0);
  return { count: week.length, days: new Set(week.map(w => (new Date(w.recorded_at).getDay() + 6) % 7)), form: counted.length ? { good: sum('good'), of: sum('done'), name: last.name } : null };
}

/** @param {{greeting: string, plan: Function, workout: Function, checks: Function, me: Function}} on */
export async function mountToday(root, on) {
  const session = getSession(), first = !hasFinishedOne();
  const steps = session ? session.steps.filter(k => session.done[k]).length : 0;
  root.innerHTML = `
    <div class="hero"><button type="button" class="face-btn" data-me aria-label="Change your athlete">${faceHtml()}</button><h1></h1></div>
    <div class="tiles">
      <section class="tile is-wide is-sun">
        <h2>Today's workout</h2>
        <p>Picked from your movement check, goals and time</p>
        <div class="tile-demo" id="today-demo"></div>
        <button type="button" class="btn-primary" data-plan>Start my plan</button>
      </section>
      <div class="tile is-sky" data-week><strong class="tile-number">&nbsp;</strong></div>
      <div class="tile is-lilac" data-form><strong class="tile-number">&nbsp;</strong></div>
      <button type="button" class="tile is-wide is-peach is-link" data-checks>
        <span>${first && !session ? '<small class="tile-tag">Best place to start</small>' : ''}<strong>Movement check</strong><small>${session ? `${steps} of ${session.steps.length} steps done. Carry on where you left off` : 'See how you move and what to work on'}</small></span>${icon('chevronRight', 20)}
      </button>
      <button type="button" class="tile is-wide is-link" data-workout>
        <span><strong>Hands-free workout</strong><small>Set the phone down once, and it talks you through</small></span>${icon('chevronRight', 20)}
      </button>
    </div>`;
  root.querySelector('h1').textContent = on.greeting;
  playDemo(root.querySelector('#today-demo'), { ...movementScene('goblet', { view: 'lateral', nearSide: 'right' }), label: () => '' }, 'Animated demo of a goblet squat');
  for (const what of ['plan', 'workout', 'checks', 'me']) root.querySelector(`[data-${what}]`).addEventListener('click', on[what]);

  const { count, days, form } = weekOf(await getWorkouts().catch(() => []));
  const week = root.querySelector('[data-week]'), tile = root.querySelector('[data-form]');
  if (!week) return;
  week.innerHTML = `<strong class="tile-number">${count}</strong><p>${count === 1 ? 'workout' : 'workouts'} this week</p>
    <span class="week" role="img" aria-label="${plural(days.size, 'day')} with a workout">${[...'MTWTFSS'].map((d, i) => `<i${days.has(i) ? ' class="is-on"' : ''}>${d}</i>`).join('')}</span>`;
  tile.innerHTML = form
    ? `<strong class="tile-number">${form.good}<small> of ${form.of}</small></strong><p>reps with good form last time</p>`
    : '<strong class="tile-number">0</strong><p>reps checked so far. Your camera checks your form as you go</p>';
}
