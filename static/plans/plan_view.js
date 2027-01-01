/**
 * plan_view.js
 * The questions, then today's session with a reason for each exercise. plan.js
 * chooses, and the hands-free workout plays it.
 */
import { loadingHtml } from '../demos/loader.js';
import { makePlan, workoutItems, seenText } from './plan.js';
import { requestFrom, recentPain, nextSession, planName } from './request.js';
import { TODAY, ALWAYS, readAnswers, isAnswered, withStarts } from './questions.js';
import { minutesOf } from '../exercises/workout.js';
import { listExercises, getExercise } from '../exercises/library.js';
import { doseText, needsText, SET_UP_HTML } from '../exercises/exercise_view.js';
import { getWorkouts } from '../db/local_db.js';

const ANSWERS_KEY = 'ms_plan_answers';
const escape = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

const PARTS = [['warm-up', 'Warm-up'], ['power', 'Power'], ['core', 'Core'], ['main', 'Main exercises'], ['conditioning', 'Conditioning'], ['stretch', 'Stretch']];

const load = () => { try { return readAnswers(localStorage.getItem(ANSWERS_KEY)); } catch { return {}; } };
const save = answers => { try { localStorage.setItem(ANSWERS_KEY, JSON.stringify(Object.fromEntries(ALWAYS.map(({ key }) => [key, answers[key]])))); } catch { /* they answer again next time */ } };

/** @param {{home: () => void, run: (plan: Object) => void, getAssessments: () => Promise<Object[]>}} app - assessments without findings they hid or marked as wrong */
export function createPlanView(root, app) {
  let answers = {}, screens = [];
  const $ = s => root.querySelector(s);
  const isHere = () => root.classList.contains('active');

  async function open() {
    root.innerHTML = loadingHtml('Getting ready…');
    screens = await app.getAssessments().catch(() => []);
    if (!isHere()) return;
    answers = withStarts(load());
    const pain = recentPain(screens);
    if (pain.length) answers.pain = pain;
    ask();
  }

  // ── Questions ───────────────────────────────────────────
  const isOn = (q, value) => (q.many ? !!answers[q.key]?.includes(value) : answers[q.key] === value);
  const chip = (q, i, on, label) => `<button type="button" class="ob-chip${on ? ' active' : ''}" aria-pressed="${on}" data-q="${q.key}" data-i="${i}">${escape(label)}</button>`;
  const questionHtml = q => `
    <fieldset class="plan-question" id="plan-${q.key}">
      <legend>${escape(q.title)}</legend>
      ${q.note ? `<p class="guided-note">${escape(q.note)}</p>` : ''}
      <div class="ob-chip-row">
        ${q.none ? chip(q, -1, answers[q.key]?.length === 0, q.none) : ''}
        ${q.options.map(([value, label], i) => chip(q, i, isOn(q, value), label)).join('')}
      </div>
    </fieldset>`;

  function ask() {
    const known = ALWAYS.every(q => isAnswered(q, answers));
    root.innerHTML = `
      <div class="guided plan-ask">
        <h1>${known ? 'Today\'s session' : 'Make my plan'}</h1>
        <p class="guided-lead">${known ? 'Two quick checks, then your plan.' : 'A few questions. With your screening results, they decide which exercises you get.'}</p>
        ${TODAY.map(questionHtml).join('')}
        ${known ? `<details class="exercise-list"><summary>Change my goals, time or equipment</summary>${ALWAYS.map(questionHtml).join('')}</details>` : ALWAYS.map(questionHtml).join('')}
        <p class="plan-missing" role="alert"></p>
        <div class="guided-actions">
          <button class="btn-primary" data-go="make">Show my plan</button>
          <button class="guided-link" data-go="home">Back</button>
        </div>
        <p class="guided-note">Your answers stay on this device. This is general fitness advice, not medical advice.</p>
      </div>`;
    root.querySelectorAll('[data-q]').forEach(b => b.addEventListener('click', () => {
      const q = [...TODAY, ...ALWAYS].find(x => x.key === b.dataset.q), i = Number(b.dataset.i), value = q.options[i]?.[0];
      if (!q.many) answers[q.key] = value;
      else if (i < 0) answers[q.key] = [];
      else if (isOn(q, value)) { const left = answers[q.key].filter(v => v !== value); if (left.length || !q.none) answers[q.key] = left; else delete answers[q.key]; }
      else answers[q.key] = [...(answers[q.key] ?? []), value].slice(-(q.most ?? 99));
      b.closest('fieldset').querySelectorAll('[data-q]').forEach(c => {
        const n = Number(c.dataset.i), on = n < 0 ? answers[q.key]?.length === 0 : isOn(q, q.options[n][0]);
        c.classList.toggle('active', on);
        c.setAttribute('aria-pressed', on);
      });
      $('.plan-missing').textContent = '';
    }));
    $('[data-go=make]').addEventListener('click', () => {
      const missing = [...TODAY, ...ALWAYS].find(q => !isAnswered(q, answers));
      if (!missing) { save(answers); make(); return; }
      $('.plan-missing').textContent = `Please answer: ${missing.title}`;
      const field = $(`#plan-${missing.key}`);
      field.closest('details')?.setAttribute('open', '');
      field.scrollIntoView({ block: 'center' });
    });
    $('[data-go=home]').addEventListener('click', app.home);
    window.scrollTo(0, 0);
  }

  // ── The plan ────────────────────────────────────────────
  async function make() {
    root.innerHTML = loadingHtml('Choosing your exercises…');
    try {
      const list = (await listExercises()).filter(e => e.in_plans !== false), files = await Promise.allSettled(list.map(getExercise));
      const library = files.filter(f => f.status === 'fulfilled').map(f => f.value), workouts = await getWorkouts().catch(() => []);
      if (!isHere()) return;
      if (!library.length) throw new Error('The exercises could not be downloaded. Connect to the internet and try again.');
      const { core, ...rest } = answers;
      const plan = makePlan(requestFrom({ assessments: screens, workouts, library, answers: { ...rest, session: nextSession(workouts), core_first: core > 0, core_first_sets: core || 2 } }), library);
      if (plan.status !== 'ok') { stopWith(plan.message ?? 'A plan could not be made from these answers.', plan.status === 'see_professional'); return; }
      const missing = list.length - library.length;
      show(plan, workoutItems(plan, library), missing ? `${plural(missing, 'exercise')} could not be downloaded, so this plan chose from the rest. Connect to the internet to choose from all of them.` : '');
    } catch (err) {
      console.error('Plan', err);
      if (isHere()) stopWith(err.message);
    }
  }

  function stopWith(message, seeSomeone = false) {
    root.innerHTML = `
      <div class="guided">
        <h1>${seeSomeone ? 'Get this checked first' : 'No plan yet'}</h1>
        <div class="guided-outcome is-warn" role="alert"><p>${escape(message)}</p></div>
        <div class="guided-actions"><button class="btn-primary" data-go="home">Back</button><button class="guided-link" data-go="ask">Change my answers</button></div>
      </div>`;
    $('[data-go=home]').addEventListener('click', app.home);
    $('[data-go=ask]').addEventListener('click', ask);
    window.scrollTo(0, 0);
  }

  function show(plan, items, note = '', skipped = new Set()) {
    const name = planName(plan.session), chosen = () => items.filter((x, i) => !skipped.has(i) && !(x.drill && !items.some((o, n) => o.group === x.group && !o.drill && !skipped.has(n))));
    const row = (item, i) => {
      const { reason, first_side: side, effort, drill } = plan.items[i], { each_side, ...dose } = item.exercise.dose;
      return `<li${drill ? ' class="is-drill"' : ''}><label><input type="checkbox" data-item="${i}" ${skipped.has(i) ? '' : 'checked'}><span>${drill ? '<small class="plan-tag">While you rest</small>' : ''}${escape(item.exercise.name)}<small>${escape(reason)}</small>${effort ? `<small class="plan-effort">${escape(effort)}</small>` : ''}</span></label>
        <strong>${doseText(drill ? dose : { ...dose, each_side })}${drill && each_side ? '<small>sides take turns</small>' : ''}${side ? `<small>${side} first</small>` : ''}</strong></li>`;
    };
    // Core can come before the main exercises and again at the end, so headings follow the order it's done in
    const parts = plan.items.reduce((all, { role }, i) => { if (all.at(-1)?.role === role) all.at(-1).rows.push(i); else all.push({ role, rows: [i] }); return all; }, []);
    /** Rows in a superset or triset stay together. Everything else shares one list until the next group. */
    const groupOf = i => { const { group } = plan.items[i]; return plan.items.filter(x => x.group === group && !x.drill).length > 1 ? group : null; };
    const blocksOf = rows => rows.reduce((all, i) => { if (all.length && groupOf(all.at(-1)[0]) === groupOf(i)) all.at(-1).push(i); else all.push([i]); return all; }, []);
    const turnsText = b => { if (!groupOf(b[0])) return ''; const main = b.filter(i => !plan.items[i].drill); return `${main.length > 2 ? 'Triset' : 'Superset'}: one set of each, then rest. ${plural(plan.items[main[0]].sets, 'round')}.`; };
    const others = plan.not_targeted.length;
    root.innerHTML = `
      <div class="guided plan-today">
        <h1>Your plan for today</h1>
        <p class="guided-lead">Session ${plan.session} of 2. Do ${plan.days_per_week === 1 ? 'one session a week, taking turns' : `${plan.days_per_week} sessions a week, taking turns between the two`}.</p>
        ${note ? `<div class="guided-outcome is-warn" role="alert"><p>${escape(note)}</p></div>` : ''}
        ${plan.focus.length ? `<div class="link-card"><h2>What it works on</h2>${plan.focus.map(f => `<p>${escape(seenText(f))}.</p>`).join('')}${others ? `<p class="guided-note">${plural(others, 'other finding')} from your screens ${others === 1 ? 'isn\'t' : 'aren\'t'} worked on in this plan.</p>` : ''}</div>`
          : `<p class="guided-note">${screens.length ? 'Your recent screens have nothing for this plan to work on, so it covers the whole body.' : 'You haven\'t been screened yet, so this comes from your answers alone. Screen your squat and plank to make it fit you.'}</p>`}
        ${plan.advice.length ? `<div class="guided-outcome is-warn">${plan.advice.map(a => `<p>${escape(a)}</p>`).join('')}</div>` : ''}
        <p class="workout-time" role="status"></p>
        ${parts.map(({ role, rows }) => `<h2 class="section-title">${PARTS.find(([r]) => r === role)[1]}</h2>${blocksOf(rows).map(b => `${turnsText(b) ? `<p class="plan-turns">${turnsText(b)}</p>` : ''}<ul class="exercise-sets">${b.map(i => row(items[i], i)).join('')}</ul>`).join('')}`).join('')}
        ${plan.left_out.length ? `<details class="exercise-list"><summary>What's not in it today, and why</summary>${plan.left_out.map(l => `<p class="guided-note"><strong>${escape(l.name)}:</strong> ${escape(l.reason)}</p>`).join('')}</details>` : ''}
        ${SET_UP_HTML}
        <p class="guided-note"><strong>Stop if anything hurts.</strong> <span data-needs></span></p>
        <div class="guided-actions">
          <button class="btn-primary" data-go="start">Start workout</button>
          <button class="guided-link" data-go="ask">Change my answers</button>
          <button class="guided-link" data-go="home">Back</button>
        </div>
      </div>`;
    const update = () => {
      const now = chosen();
      $('.workout-time').textContent = now.length ? `About ${plural(minutesOf(now), 'minute')}. Untick anything you want to leave out.` : 'Tick at least one exercise.';
      $('[data-needs]').textContent = needsText(now);
      $('[data-go=start]').disabled = !now.length;
    };
    root.querySelectorAll('[data-item]').forEach(b => b.addEventListener('change', () => {
      if (b.checked) skipped.delete(Number(b.dataset.item)); else skipped.add(Number(b.dataset.item));
      update();
    }));
    update();
    $('[data-go=start]').addEventListener('click', () => app.run({ name, items: chosen(), back: message => show(plan, items, message, skipped) }));
    $('[data-go=ask]').addEventListener('click', ask);
    $('[data-go=home]').addEventListener('click', app.home);
    window.scrollTo(0, 0);
  }

  return { open };
}
