/**
 * exercise_view.js
 * The screens for one exercise or a whole workout: what it is, the camera with
 * its rests, and how it went. workout.js decides what happens when.
 */
import { createWorkout, stepName, doseOf, minutesOf, STARTER } from './workout.js';
import { forSide } from './coach.js';
import { mountDose, tempoText } from './dose.js';
import { recordOf, comparison, heartLines, lastSpeed } from './history.js';
import { lastLoad, mountFeel, withFeel } from './effort.js';
import { backLine } from './back_log.js';
import { backShapeHtml } from '../spine/back_shape.js';
import { createSpineTracker } from '../spine/spine_tracker.js';
import { addWorkouts, changeWorkout, getWorkouts } from '../db/local_db.js';
import { listExercises, getExercise } from './library.js';
import { exerciseScene, firstView, marked, placementOf, viewsOf } from '../demos/scenes.js';
import { jointOf } from '../demos/athlete.js';
import { thumbOf } from '../demos/thumb.js';
import { mountJointChart } from '../demos/joint_chart.js';
import { loadingHtml } from '../demos/loader.js';
import { faceHtml } from '../home/today_view.js';
import { playDemo } from '../demos/player.js';
import { drawPose, getPoseModel, loadLandmarker } from '../pose/models.js';
import { openCamera } from '../pose/camera.js';
import { createReplayRecorder } from '../replay/replay_data.js';
import { toSquare } from '../analysis/geometry.js';
import { say, hush, primeVoice } from '../voice.js';
import { AFTER_LAST_MS, heart, withHeart } from '../watch/heart.js';
import { icon } from '../icons.js';
import { getBody, leanAllowance, defaultLengths } from '../analysis/body_measurements.js';
import { canRecord, draftFrom, getReference, recordingOf, recordingViews, referenceFor, techniqueOf, withDemo } from '../reference/reference.js';
import { isAdmin } from '../reference/admin.js';
import { loadPublished, publishedFor } from '../reference/published.js';
import { createSpeedLog } from '../speed/rep_speed.js';
import { fast, mountSpeedSwitch, speedHtml } from '../speed/speed.js';
import { mountSpeedCard, SPEED_EXERCISES, showTrial, speedTrialOf, trialFrom } from '../speed/speed_view.js';
import { comparisonHtml, mountReferenceCard, showReview } from '../reference/reference_view.js';

const escape = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const LEVEL = {
  coached: 'Counts for you and corrects your form',
  counted: 'Counts for you',
  guided:  'Demo and timer, no camera',
};
const heartHtml = lines => (lines.length ? `<div class="link-card"><h3>Heart rate</h3>${lines.map(l => `<p>${escape(l.replace('Heart rate: ', ''))}</p>`).join('')}</div>` : '');
const VIEW_NAME = { anterior: 'Front', lateral: 'Side', angle: 'Angle' };
/** Buttons to look at a demo from another side. */
export const viewSwitch = (guide, view) => (viewsOf(guide).length ? `<div class="unit-switch" role="group" aria-label="See it from">${viewsOf(guide).map(v => `<button type="button" aria-pressed="${v === view}" data-view="${v}">${VIEW_NAME[v]}</button>`).join('')}</div>` : '');
/** Where a bar or weight rests on the body, close up. */
export const weightCard = guide => (guide.weight ? `<section class="tile weight-card"><h2>Where the weight goes</h2><div>${placementOf(guide.demo).join('')}</div><p>${escape(guide.weight)}</p></section>` : '');
const LOOK = { good: 'rgba(16,185,129,.9)', wait: 'rgba(122,79,201,.85)', fix: 'rgba(250,204,21,.95)' };
const RETRACK_EVERY_MS = 5000, SEE_LAST_REP_MS = 1300, STOP_CUE_MS = 5000, BAR_UP_MS = 900, LOW = -95;
const PHASES = [['warm-up', 'Warm-up'], ['main', 'Strength and core'], ['cool-down', 'Cool-down']];
const GROUPS = [
  ['Warm-up and mobility', ['mobility']], ['Legs', ['squat', 'single-leg', 'hinge', 'accessory']], ['Push and pull', ['push', 'pull']],
  ['Core', ['core']], ['Power', ['power']], ['Stretches', ['stretch']],
];
/** More lean to allow for long thighs or a short back, when their lengths are known. */
const ownLean = () => { const lengths = getBody()?.lengths; return lengths ? leanAllowance(lengths) : 0; };
/** What reps are compared with: the published baseline, or one the admin is trying out on this phone. */
const techniqueFor = id => { const trying = isAdmin() ? getReference(id) : null; return trying?.active ? trying : publishedFor(id); };
/** With the coach's own movement as the demo, if there is one. */
const shown = exercise => withDemo(exercise, techniqueFor(exercise.id));
function referenceOf(exercise, view) {
  return referenceFor(techniqueOf(exercise, techniqueFor), view, ownLean());
}
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

const MOST_PIECES = 40;
/** Good reps are solid and the others faint. With too many to tell apart, it shows the share. */
function ringSvg(reps) {
  const good = reps.filter(r => r.ok).length, pieces = reps.length > MOST_PIECES ? Array.from({ length: MOST_PIECES }, (_, i) => i < Math.round(good / reps.length * MOST_PIECES)) : reps.map(r => r.ok);
  const step = 2 * Math.PI / pieces.length, gap = pieces.length > 1 ? Math.min(0.14, step * 0.3) : 0.001, at = a => `${(28 * Math.cos(a)).toFixed(2)} ${(28 * Math.sin(a)).toFixed(2)}`;
  return `<svg class="ring" viewBox="-34 -34 68 68" aria-hidden="true">${pieces.map((ok, i) => { const a = i * step - Math.PI / 2 + gap / 2, b = a + step - gap; return `<path class="${ok ? '' : 'is-off'}" d="M${at(a)}A28 28 0 ${b - a > Math.PI ? 1 : 0} 1 ${at(b)}"/>`; }).join('')}<text y="7">${good}</text></svg>`;
}

export function doseText({ sets, reps, seconds, each_side, tempo }) {
  return `${plural(sets, 'set')} of ${reps ? plural(reps, 'rep') : `${seconds} seconds`}${each_side ? ' on each side' : ''}${tempo ? `, ${tempoText(tempo)}` : ''}`;
}

export const SET_UP_HTML = `
        <h2 class="section-title">Set up the phone</h2>
        <ol class="exercise-steps">
          <li>Stand it upright at about knee height, such as on a chair seat, with the screen facing you.</li>
          <li>Go 2.5 to 3 m away. All of you should fit when standing. Lying down, it's fine if your feet are cut off.</li>
          <li>Turn the volume up. To skip a rest, hold one hand above your head.</li>
        </ol>`;
export function needsText(items) {
  const needs = items.flatMap(i => i.exercise.planning.equipment).map(e => [e].flat().join(' or '));
  return needs.length ? `You need: ${[...new Set(needs)].map(n => (n === 'mat' ? 'a mat or soft floor' : `a ${n}`)).join(', ')}.` : '';
}

const thumbSvg = exercise => { const { guide } = shown(exercise); return thumbOf(exerciseScene(guide.demo, { view: firstView(guide), side: 'right' })); };

/** The Exercises tab. Can be called again when the list has changed. */
export async function mountExerciseList(root, open, openDrafts) {
  let exercises;
  try { exercises = await listExercises(); } catch { root.innerHTML = '<h1 class="page-title">Exercises</h1><p class="page-lead">The list could not be loaded. Connect to the internet and open the app again.</p>'; return; }
  root.innerHTML = `
    <h1 class="page-title">Exercises</h1>
    <label class="search"><span class="sr-only">Find an exercise</span><input type="search" id="exercise-search" placeholder="Find one of ${exercises.length} exercises" autocomplete="off" /></label>
    ${isAdmin() ? `<button type="button" class="exercise-row" data-drafts>
      <span><strong>Check new exercises</strong><small>Only you see this. Approve, edit or reject the drafts</small></span>${icon('chevronRight', 18)}
    </button>` : ''}
    <div class="exercise-list">${GROUPS.map(([title, patterns]) => `
      <section><h2 class="section-title">${title}</h2>
        ${exercises.map((e, i) => (!patterns.includes(e.pattern) ? '' : `
          <button type="button" class="exercise-row" data-exercise="${i}">
            <span class="thumb"></span><span><strong>${escape(e.name)}</strong><small>${escape(e.summary)}</small></span>${icon('chevronRight', 18)}
          </button>`)).join('')}</section>`).join('')}</div>
    <p class="page-lead" data-none hidden>Nothing matches that. Try a shorter word.</p>`;
  const rows = [...root.querySelectorAll('[data-exercise]')], of = row => exercises[row.dataset.exercise];
  rows.forEach(b => b.addEventListener('click', () => open({ name: of(b).name, items: [of(b)] })));
  root.querySelector('[data-drafts]')?.addEventListener('click', openDrafts);
  root.querySelector('#exercise-search').addEventListener('input', e => {
    const words = e.target.value.toLowerCase().split(/\s+/).filter(Boolean);
    rows.forEach(b => { const text = `${of(b).name} ${of(b).summary}`.toLowerCase(); b.hidden = !words.every(w => text.includes(w)); });
    root.querySelectorAll('.exercise-list section').forEach(s => { s.hidden = !s.querySelector('[data-exercise]:not([hidden])'); });
    root.querySelector('[data-none]').hidden = rows.some(b => !b.hidden);
  });
  // Each picture needs the exercise's file, so only get the ones they scroll to. Drawn again when their athlete changes
  const near = new IntersectionObserver(entries => entries.forEach(({ isIntersecting, target }) => {
    if (isIntersecting) getExercise(of(target)).then(async full => { await loadPublished(); target.querySelector('.thumb').innerHTML = thumbSvg(full); }).catch(() => { /* the row works without it */ });
  }), { rootMargin: '300px' });
  rows.forEach(b => near.observe(b));
}

/** @param {{home: () => void, getLimits: () => Object, getSpine: () => Object|null}} app */
export function createExerciseView(root, app) {
  const toHome = { name: 'Back', go: app.home };
  let leave = toHome; // where the last button goes
  let stopRunning = null, stopNow = null, visit = 0, facing = 'user', ultraWide = false;
  const $ = s => root.querySelector(s);
  loadPublished();

  function close() {
    visit++;
    stopRunning?.();
    stopRunning = null;
  }

  /** @param {{name: string, items: Array}} plan - items name exercises from the list, each with an optional view, or views for each set */
  async function open(plan) {
    close();
    leave = toHome;
    const mine = visit;
    root.innerHTML = loadingHtml('Getting ready…');
    try {
      const items = await Promise.all(plan.items.map(async i => ({ exercise: await getExercise(i), view: i.view, views: i.views, sets: i.sets })));
      await loadPublished();
      if (mine !== visit) return;
      if (items.length === 1) showIntro(items[0].exercise); else showWorkout(plan.name, items);
    } catch (err) {
      if (mine !== visit) return;
      root.innerHTML = `<div class="guided"><h1>${escape(plan.name)}</h1><p class="guided-lead" role="alert">${escape(err.message)}</p>
        <div class="guided-actions"><button class="btn-primary" data-go="again">Try again</button><button class="guided-link" data-go="home">${leave.name}</button></div></div>`;
      $('[data-go=again]').addEventListener('click', () => open(plan));
      $('[data-go=home]').addEventListener('click', leave.go);
    }
  }

  /** The ready-made workout. */
  async function openStarter() {
    const exercises = await listExercises().catch(() => []);
    open({ name: STARTER.name, items: STARTER.items.map(({ id, ...how }) => ({ ...(exercises.find(e => e.id === id) ?? { id }), ...how })).filter(i => i.version || !exercises.length) });
  }

  function showWorkout(name, items, note = '', skipped = new Set()) {
    const chosen = () => items.filter((_, i) => !skipped.has(i));
    const row = (item, i) => `<li><label><input type="checkbox" data-item="${i}" ${skipped.has(i) ? '' : 'checked'}><span>${escape(item.exercise.name)}</span></label><strong>${doseText(doseOf(item))}</strong></li>`;
    root.innerHTML = `
      <div class="guided">
        ${backLink()}
        <h1>${escape(name)}</h1>
        <p class="guided-lead">Start it, set the phone down, and follow the voice. It moves on by itself, and shows how each set went while you rest.</p>
        ${warning(note)}
        <p class="workout-time" role="status"></p>
        ${PHASES.map(([phase, title]) => {
          const rows = items.map((item, i) => (item.exercise.planning.phase === phase ? row(item, i) : '')).join('');
          return rows && `<h2 class="section-title">${title}</h2><ul class="exercise-sets">${rows}</ul>`;
        }).join('')}
        ${SET_UP_HTML}
        <p class="guided-note"><strong>Stop if anything hurts.</strong> <span data-needs></span></p>
        <div class="guided-actions is-stuck"><button class="btn-primary" data-go="start">Start workout</button></div>
        ${draftNote(items)}
      </div>`;
    const update = () => {
      const plan = chosen();
      $('.workout-time').textContent = plan.length ? `About ${plural(minutesOf(plan), 'minute')}. Untick anything you want to leave out.` : 'Tick at least one exercise.';
      $('[data-needs]').textContent = needsText(plan);
      $('[data-go=start]').disabled = !plan.length;
    };
    root.querySelectorAll('[data-item]').forEach(b => b.addEventListener('change', () => {
      if (b.checked) skipped.delete(Number(b.dataset.item)); else skipped.add(Number(b.dataset.item));
      update();
    }));
    update();
    $('[data-go=start]').addEventListener('click', () => run({ name, items: chosen(), back: message => showWorkout(name, items, message, skipped) }));
    $('[data-go=home]').addEventListener('click', leave.go);
    window.scrollTo(0, 0);
  }
  const warning = note => (note ? `<div class="guided-outcome is-warn" role="alert"><p>${escape(note)}</p></div>` : '');
  const draftNote = items => (items.some(i => i.exercise.review.status === 'draft')
    ? `<p class="guided-note">Draft: ${items.length > 1 ? 'some of these exercises have' : 'this exercise has'} not been checked by a coach yet.</p>` : '');

  const backLink = () => `<button type="button" class="back-link" data-go="home">${icon('arrowLeft', 20)}${leave.name}</button>`;

  /** The demo on the exercise's own page, with the angle of the joint that matters most. */
  function bigDemo(exercise, view, side) {
    const scene = exerciseScene(exercise.guide.demo, { view, side, mirror: facing === 'user' }), turn = jointOf(scene), chart = $('.joint-chart');
    chart.hidden = !turn;
    // Exercises on the floor don't need the height of someone standing
    $('.demo-tile').classList.toggle('is-low', !!scene.pose && [0, scene.still].every(t => scene.pose(t).head[1] > LOW));
    playDemo($('.movement-demo'), turn ? marked(scene, turn.joint) : scene, `Animated demo of ${escape(exercise.name)}`, turn ? mountJointChart(chart, turn) : undefined);
  }
  function demo(el, exercise, view, side = null) {
    // The front camera's picture is mirrored, so the demo has to be too, or copying it means facing the wrong way
    playDemo(el, exerciseScene(shown(exercise).guide.demo, { view, side, mirror: facing === 'user' }), `Animated demo of ${escape(exercise.name)}`);
  }

  /** look: the side the demo is seen from. It's also where the camera goes, if the camera can check from there. */
  function showIntro(given, look = firstView(given.guide), note = '', view = given.guide.views?.includes(look) ? look : given.guide.views?.[0] ?? null) {
    const exercise = shown(given), { dose, coaching } = exercise, { guide } = forSide(exercise, dose.each_side ? 'left' : null);
    root.innerHTML = `
      <div class="guided">
        ${backLink()}
        ${warning(note)}
        <div class="tile is-sun demo-tile">
          <div class="movement-demo"></div>
          ${viewSwitch(guide, look)}
        </div>
        <div class="tile joint-chart" hidden></div>
        <h1>${escape(exercise.name)}</h1>
        <p class="guided-lead" data-dose-text></p>
        <div data-dose></div>
        <div data-measure></div>
        <ol class="exercise-steps">${guide.steps.map(s => `<li>${escape(s)}</li>`).join('')}</ol>
        ${dose.each_side ? '<p class="guided-note">You start with your left side, then do the same on your right.</p>' : ''}
        ${weightCard(guide)}
        <p class="tile is-peach exercise-safety">${escape(guide.safety)}</p>
        ${guide.camera && viewsOf(guide).length ? '<p class="guided-note" data-facing></p>' : ''}
        ${guide.camera ? `<details class="more"><summary>Where to put the phone</summary><p>${escape(guide.camera)}</p></details>` : ''}
        <div class="guided-actions is-stuck"><button class="btn-primary" data-go="start">Start</button></div>
        <div data-reference></div>
        <div data-speed></div>
        ${draftNote([{ exercise }])}
      </div>`;
    // A recording can only be saved for an exercise that has been approved
    if (isAdmin() && canRecord(exercise) && exercise.review.status !== 'draft') mountReferenceCard($('[data-reference]'), exercise, { record: side => record(exercise, side), review: saved => review(exercise, saved) });
    if (isAdmin() && SPEED_EXERCISES.includes(exercise.id)) mountSpeedCard($('[data-speed]'), exercise, { start: setup => timeReps(exercise, setup), show: trial => showSpeed(exercise, trial) });
    bigDemo(exercise, look, dose.each_side ? 'left' : null);
    const facing = $('[data-facing]'), sayFacing = () => { if (facing) facing.innerHTML = `The camera will check you from the <strong>${view === 'anterior' ? 'front' : 'side'}</strong>.`; };
    sayFacing();
    // Only the demo changes, so what they've set below stays as it is
    root.querySelectorAll('[data-view]').forEach(b => b.addEventListener('click', () => {
      look = b.dataset.view;
      if (guide.views?.includes(look)) view = look;
      root.querySelectorAll('[data-view]').forEach(x => x.setAttribute('aria-pressed', x === b));
      bigDemo(exercise, look, dose.each_side ? 'left' : null);
      sayFacing();
    }));
    let today = exercise, timing = false;
    const lengths = getBody()?.lengths ?? null, getHeight = () => app.getProfile().heightCm || null;
    const missing = mountSpeedSwitch($('[data-measure]'), exercise, { getHeight, setHeight: heightCm => app.saveProfile({ ...app.getProfile(), heightCm }), measured: !!lengths }, on => { timing = on; });
    mountDose($('[data-dose]'), exercise, asked => { today = asked; $('[data-dose-text]').textContent = `${doseText(asked.dose)}, ${asked.dose.rest_s} seconds of rest. ${asked.dose.reps && coaching === 'guided' ? 'Demo and voice' : LEVEL[coaching]}.`; });
    $('[data-go=start]').addEventListener('click', () => {
      if (missing()) return;
      run({
        name: exercise.name, back: message => showIntro(exercise, view, message),
        ...(timing ? { items: [{ exercise: fast(today), view: 'lateral' }], speed: lengths ?? defaultLengths(getHeight()), advise: true } : { items: [{ exercise: today, view: view ?? undefined }] }),
      });
    });
    $('[data-go=home]').addEventListener('click', leave.go);
    window.scrollTo(0, 0);
  }

  /** A coach's own reps, from each view in turn. With one side at a time, one side is enough for both. */
  function record(exercise, side = null, home = message => showIntro(exercise, undefined, message), options = {}) {
    run({
      name: exercise.name, items: [{ exercise: recordingOf(exercise), views: recordingViews(exercise), record: true, side }],
      back: message => home(message),
      onDone: (done, segments) => {
        const draft = draftFrom(exercise, done, { segments, leanAllowance: ownLean() });
        if (draft) review(exercise, draft, home, options); else home('No reps were recorded. Try again, with your whole body in view.');
      },
    });
  }
  function review(exercise, draft, home = message => showIntro(exercise, undefined, message), options = {}) {
    close();
    showReview(root, exercise, draft, { ...options, done: home, record: () => record(exercise, exercise.dose.each_side ? draft.views[exercise.guide.views[0]]?.side ?? 'left' : null, home, options) });
  }

  /** The admin's trial of speed and power. Form is checked as usual. */
  function timeReps(exercise, setup) {
    run({
      name: `${exercise.name}: speed trial`, items: [{ exercise: speedTrialOf(exercise, setup.reps), views: ['lateral', 'lateral'] }], speed: setup.lengths, advise: setup.advise,
      back: message => showIntro(exercise, undefined, message),
      onDone: (done, _, speed) => {
        const trial = trialFrom(exercise, setup, done, speed);
        if (trial) showSpeed(exercise, trial); else showIntro(exercise, undefined, 'No reps were counted. Try again, side-on, with your whole body in view.');
      },
    });
  }
  function showSpeed(exercise, trial) {
    close();
    showTrial(root, exercise, trial, () => showIntro(exercise));
  }

  /** What to read from across the room while resting. */
  function restHtml({ report: r, next, changes }) {
    const change = f => (f.was === undefined ? '' : f.count < f.was ? `, down from ${f.was}` : f.count > f.was ? `, up from ${f.was}` : ', same as last set');
    const times = f => (r.reps.length ? `${f.count} of ${plural(r.reps.length, 'rep')}` : plural(f.count, 'time'));
    return `
      <div class="rest-report">
        <h3>${escape(r.name)}: ${r.set.toLowerCase()}</h3>
        <p class="rest-did">${r.did}</p>
        ${r.reps.length ? `<ol class="rest-reps" aria-label="Each rep">${r.reps.map((x, i) => `<li class="${x.ok ? 'is-ok' : 'is-off'}">${i + 1}<span>${icon(x.ok ? 'check' : 'warning', 14)}</span><span class="sr-only">${x.ok ? 'good form' : 'needs work'}</span></li>`).join('')}</ol>` : ''}
        ${r.faults.slice(0, 2).map(f => `<p><strong>${escape(f.name)}</strong>: ${times(f)}${change(f)}</p>`).join('')}
        ${r.back ? `<p>${escape(r.back)}</p>` : ''}
        ${r.pace ? `<p><strong>Tempo</strong>: ${escape(r.pace)}</p>` : ''}
        ${r.better.slice(0, 1).map(n => `<p class="is-good">Fixed since last set: ${escape(n.toLowerCase())}</p>`).join('')}
        ${r.worked && r.checked && !r.faults.length && !r.better.length ? '<p class="is-good">Good form all the way through</p>' : ''}
        ${r.worked && !r.checked ? '<p>Timed only. Your position could not be checked.</p>' : ''}
      </div>
      <div class="rest-next">
        <h3>Next: ${escape(changes ? next.exercise.name : stepName(next).toLowerCase())}</h3>
        <div class="movement-demo"></div>
      </div>`;
  }

  /** One camera session for everything, so the phone can stay where it is. */
  function run(plan) {
    close();
    primeVoice(); // must happen during the tap
    const { items } = plan, needsCamera = items.some(i => i.exercise.coaching !== 'guided');
    root.innerHTML = `
      <div class="body-scan workout"><div class="camera-wrap">
        <video class="body-scan-media" autoplay muted playsinline></video><canvas class="body-scan-media"></canvas>
        ${needsCamera ? '<div class="camera-loading"><athlete-loader kind="plates" done="1"></athlete-loader><p>Getting the camera ready…</p></div>' : ''}
        <div class="workout-pip"><div class="movement-demo"></div></div>
        <div class="workout-rest" hidden></div>
        <p class="workout-heart" hidden></p>
        <div class="body-scan-guide">
          <p class="spine-step"></p>
          <p class="position-message" role="status">Getting ready…</p>
          <div class="position-progress-wrap"><div class="position-bar"></div></div>
          <p class="exercise-cue" role="status"></p>
        </div></div>
        <p class="body-hint">Stop if anything hurts.</p>
        <div class="recording-controls">
          ${needsCamera ? '<button class="btn-ghost" id="ex-flip"><span>Flip camera</span></button><button class="btn-ghost" id="ex-wide" hidden><span></span></button>' : ''}
          <button class="btn-primary" id="ex-set-done" hidden>Set done</button>
          <button class="btn-ghost" id="ex-skip" hidden><span>Skip rest</span></button>
          <button class="btn-ghost" id="ex-skip-drill" hidden><span>Skip drill</span></button>
          <button class="btn-ghost" id="ex-finish"><span>Finish</span></button>
        </div></div>`;
    window.scrollTo(0, 0);

    let stopped = false, raf = 0, wakeLock = null, stream = null, landmarker = null, tracker = null, tooSlow = false, retrackedAt = 0, shown = null, resting = null;
    const workout = createWorkout(items, app.getLimits(), app.getSpine(), referenceOf);
    const recorder = plan.onDone ? createReplayRecorder() : null; // joint positions, to watch back
    const speed = plan.speed ? createSpeedLog(plan.speed, { advise: plan.advise }) : null;
    let recording = -1, ending = 0, stopCue = null;
    const keepSpeed = () => { if (!speed) return; const sets = speed.finish(workout.done.map(d => d.result.reps?.length ?? 0)); workout.done.forEach((d, i) => { d.result.speed = sets[i]; }); };
    /** When each set began and ended, to match with the watch. */
    let began = null;
    const timeSets = now => { workout.done.forEach(d => { d.time ??= { start: began ?? now, end: now }; }); began = null; };
    const showHeart = () => { const el = $('.workout-heart'); if (!el) return; const bpm = heart.now; el.hidden = !heart.connected; el.innerHTML = `${icon('heart', 18)} ${bpm ?? '--'}<span class="sr-only"> beats a minute</span>`; };
    const unlisten = heart.listen(showHeart), checkHeart = heart.available ? setInterval(showHeart, 2000) : 0;
    showHeart();
    const stop = () => {
      stopped = true;
      timeSets(Date.now());
      unlisten();
      clearInterval(checkHeart);
      clearTimeout(ending);
      tracker?.release();
      cancelAnimationFrame(raf);
      stream?.getTracks().forEach(t => t.stop());
      wakeLock?.release().catch(() => {});
      hush();
    };
    const finish = () => {
      if (stopped) return;
      workout.end();
      stop();
      stopRunning = null;
      say('All done. Well done.');
      if (!plan.onDone) keepSpeed();
      if (plan.onDone) plan.onDone(workout.done, recorder.finish().segments, speed); else showSummary(plan, workout.done, tooSlow);
    };
    // Leaving halfway keeps what was done
    stopRunning = () => {
      workout.end();
      stop();
      if (!plan.onDone) keepSpeed();
      const saved = plan.onDone ? null : recordOf(plan.name, workout.done);
      if (saved) addWorkouts([withHeart(saved, timesOf(workout.done), heartSince(workout.done))]).catch(err => console.error('Workout not saved', err));
    };
    /** Back was used. With nothing done yet there is nothing to show. */
    stopNow = () => {
      workout.end();
      if (workout.done.some(d => d.report.worked)) { finish(); return; }
      stop();
      stopRunning = null;
      plan.back('');
    };
    $('#ex-finish').addEventListener('click', finish);
    $('#ex-set-done').addEventListener('click', () => workout.setDone());
    $('#ex-skip-drill').addEventListener('click', () => { const words = workout.skipDrill(performance.now()); if (words) say(words); });
    $('#ex-skip').addEventListener('click', () => workout.skipRest(performance.now()));
    // Nobody touches the phone, so stop it going to sleep. Not every browser can
    const keepAwake = () => navigator.wakeLock?.request('screen').then(lock => { if (stopped) lock.release(); else wakeLock = lock; }).catch(() => {});
    keepAwake();

    const setText = (selector, text) => { const el = $(selector); if (el.textContent !== text) el.textContent = text; };
    /** @returns {string} how to draw the person */
    function step(landmarks, now, aspect, back) {
      const finished = workout.done.length, s = workout.tick(landmarks, now, aspect, back), set = workout.done.length;
      if (set > finished) timeSets(Date.now()); else if (s.mode === 'work' && s.started) began ??= Date.now();
      if (s.say && s.mode !== 'done') say(s.say);
      const stop = speed?.add(landmarks, now, { set, working: s.mode === 'work' && set === finished, started: s.started, side: workout.side, counted: workout.counted, target: workout.step.exercise.dose.reps });
      if (stop) { say(stop); stopCue = { text: 'Next one is your last', until: now + STOP_CUE_MS }; }
      if (now > stopCue?.until || s.mode !== 'work') stopCue = null;
      // The last rep is counted before they are fully upright, and its speed needs all of it
      if (s.mode === 'done') { if (speed) ending ||= setTimeout(finish, SEE_LAST_REP_MS); else finish(); return 'good'; }
      setText('.spine-step', s.heading);
      setText('.position-message', s.message);
      $('#ex-set-done').hidden = !workout.selfCounted;
      $('#ex-skip-drill').hidden = !workout.inDrill;
      setText('.exercise-cue', stopCue?.text ?? s.cue?.text ?? '');
      $('.exercise-cue').classList.toggle('is-good', !!s.cue?.good);
      $('.position-bar').style.width = `${Math.round(s.progress * 100)}%`;
      if ((s.rest ?? null) !== resting) {
        resting = s.rest ?? null;
        const panel = $('.workout-rest');
        panel.hidden = $('#ex-skip').hidden = !resting;
        panel.innerHTML = resting ? restHtml(resting) : '';
        if (resting) demo(panel.querySelector('.movement-demo'), resting.next.exercise, resting.next.view, resting.next.side ?? workout.side);
      }
      const { exercise, view } = workout.step, side = workout.step.side ?? workout.side, key = `${exercise.id} ${view} ${side}`;
      if (key !== shown) { shown = key; demo($('.workout-pip .movement-demo'), exercise, view, side); }
      // Now and then body tracking settles on the wrong shape and stays there. Changing an option restarts it
      if (s.retrack && now - retrackedAt > RETRACK_EVERY_MS) { retrackedAt = now; (tracker ? tracker.restart() : landmarker.setOptions({ numPoses: 1 })).catch(() => {}); }
      return s.look;
    }
    if (workout.opening) say(workout.opening);

    if (!needsCamera) {
      $('.workout').classList.add('no-camera');
      const loop = () => { if (!stopped) { step(null, performance.now()); if (!stopped) raf = requestAnimationFrame(loop); } };
      raf = requestAnimationFrame(loop);
      return;
    }
    $('#ex-flip').addEventListener('click', () => { facing = facing === 'user' ? 'environment' : 'user'; run(plan); });
    $('#ex-wide').addEventListener('click', () => { ultraWide = !ultraWide; run(plan); });
    film();

    async function film() {
      const video = $('video'), canvas = $('canvas'), ctx = canvas.getContext('2d');
      const fail = message => { if (!stopped) { stop(); stopRunning = null; plan.back(message); } };
      video.style.transform = canvas.style.transform = facing === 'user' ? 'scaleX(-1)' : '';
      const loaded = steps => { const el = $('athlete-loader'); if (el) el.done = steps; };
      setText('.position-message', 'Opening the camera…');
      let camera;
      try {
        camera = await openCamera(video, { facing, ultraWide, isStopped: () => stopped, onStream: s => { stream = s; } });
      } catch { fail('Could not open the camera. Check its permission and try again.'); return; }
      if (stopped) return;
      if (!camera.picture) say('The camera opened, but there is no picture. Close other apps that use it, or flip the camera.');
      $('#ex-wide').hidden = !camera.hasUltraWide;
      setText('#ex-wide span', ultraWide ? 'Normal lens' : 'Wide lens');
      setText('.position-message', 'Loading body tracking…');
      setText('.camera-loading p', 'Loading body tracking…');
      loaded(2);
      let lastVideoTime = -1, logged = false;
      const model = getPoseModel();
      // Following the back needs the outline of the body too, which is more work for the phone
      if (workout.steps.some(s => s.view === 'lateral' && s.exercise.coaching !== 'guided')) {
        tracker = await createSpineTracker(model, app.getSpine()?.delegate).catch(() => null);
      }
      try { if (!tracker) landmarker = await loadLandmarker(model); } catch { fail('Body tracking could not load. Please try again.'); return; }
      if (stopped) { tracker?.release(); return; }
      loaded(3);
      let waiting = true;
      /** Carry on without the outline. Nothing else needs it. */
      const dropOutline = () => {
        tooSlow = true;
        loadLandmarker(model).then(l => { landmarker = l; tracker.release(); tracker = null; }).catch(() => {});
      };

      const loop = () => {
        if (stopped) return;
        if (video.readyState >= 2 && video.videoWidth && video.currentTime !== lastVideoTime) {
          lastVideoTime = video.currentTime;
          const now = performance.now(), { videoWidth: w, videoHeight: h } = video;
          try {
            const landmarks = (tracker ? tracker.detect(video, now) : landmarker.detectForVideo(video, now)).landmarks?.[0] ?? null;
            const back = tracker && !tooSlow && workout.wantsBack ? tracker.measure(now) : null;
            if (recorder && landmarks && !resting) {
              const set = workout.done.length;
              if (set !== recording) { recording = set; recorder.startSegment({ aspect: w / h, mirrored: facing === 'user', set }); }
              recorder.add(now, landmarks);
            }
            const look = step(landmarks && toSquare(landmarks, w / h), now, w / h, back);
            if (stopped) return;
            // The first picture has been read, so the bar goes up and the camera shows
            if (waiting) { waiting = false; loaded(4); setTimeout(() => $('.camera-loading')?.remove(), BAR_UP_MS); }
            if (tracker && !tooSlow && tracker.tooSlow()) dropOutline();
            if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
            ctx.clearRect(0, 0, w, h);
            if (landmarks) drawPose(ctx, landmarks, w, h, LOOK[look]);
          } catch (err) {
            if (!logged) console.error('Exercise', err);
            logged = true;
          }
        }
        if (!stopped) raf = requestAnimationFrame(loop);
      };
      raf = requestAnimationFrame(loop);
    }
  }

  const timesOf = done => done.filter(d => d.report.worked).map(d => d.time);
  const heartSince = done => (timesOf(done).length ? heart.since(timesOf(done)[0].start - 5000) : []);

  async function saveAndCompare(plan, done) {
    const plain = recordOf(plan.name, done), note = $('[data-saved]');
    const record = plain && withHeart(plain, timesOf(done), heartSince(done));
    if (!record) { note.remove(); return; }
    try {
      const earlier = await getWorkouts();
      const [id] = await addWorkouts([record]);
      if (!note.isConnected) return;
      note.textContent = 'Saved. See it under Progress, Workouts.';
      let saved = { ...record, id };
      const showHearts = () => root.querySelectorAll('[data-heart]').forEach(el => { el.innerHTML = heartHtml(heartLines(saved, el.dataset.heart)); });
      showHearts();
      // How it falls after the last set is still to come
      if (heart.connected) {
        setTimeout(async () => {
          saved = withHeart(saved, timesOf(done), heartSince(done));
          if (!(await getWorkouts()).some(w => w.id === id)) return; // deleted meanwhile
          await changeWorkout(saved).catch(err => console.error('Heart rate not saved', err));
          if (note.isConnected) showHearts();
        }, AFTER_LAST_MS + 2000);
      }
      const compare = () => {
        root.querySelectorAll('[data-last]').forEach(el => { el.textContent = comparison(saved, earlier, el.dataset.last) ?? ''; });
        root.querySelectorAll('[data-speed-of]').forEach(el => { const id = el.dataset.speedOf; el.innerHTML = speedHtml(saved.sets.filter(s => s.exercise === id), lastSpeed(earlier, id)); });
      };
      compare();
      root.querySelectorAll('[data-count]').forEach(input => input.addEventListener('change', async () => {
        const count = Number(input.value), set = saved.sets[input.dataset.count];
        if (!Number.isInteger(count) || count < 1 || count > 500) { input.value = set.done; return; }
        saved = { ...saved, sets: saved.sets.map(s => (s === set ? { ...s, done: count } : s)) };
        $('[data-total]').textContent = saved.sets.reduce((n, s) => n + (s.unit === 'reps' ? s.done : 0), 0);
        compare();
        await changeWorkout(saved).then(() => { note.textContent = 'Saved. See it under Progress, Workouts.'; }, () => { note.textContent = 'The new number could not be saved.'; });
      }));
      plan.items.forEach(({ exercise, drill }, item) => {
        if (drill) return; // it's meant to be easy
        // Once for each exercise, even if the workout has it twice
        if (!saved.sets.some(s => s.exercise === exercise.id) || plan.items.findIndex(i => i.exercise.id === exercise.id) !== item) return;
        mountFeel($(`[data-feel="${item}"]`), exercise, lastLoad(earlier, exercise.id), async feel => {
          saved = withFeel(saved, exercise.id, feel);
          compare();
          await changeWorkout(saved);
        });
      });
    } catch (err) {
      console.error('Workout not saved', err);
      note.textContent = `This workout could not be saved. ${err?.message ?? ''}`;
    }
  }

  /** The set as a whole: a ring with a piece for each rep, and how much was done. */
  function scoreHtml(done) {
    const worked = done.filter(d => d.report.worked), reps = worked.filter(d => d.report.checked).flatMap(d => d.report.reps), good = reps.filter(r => r.ok).length;
    const total = worked.reduce((n, d) => n + (d.result.reps?.length ?? d.result.count ?? 0), 0), held = worked.reduce((n, d) => n + (d.result.reps || d.result.count ? 0 : d.result.held ?? 0), 0);
    const amount = total ? [total, total === 1 ? 'rep' : 'reps'] : [held, held === 1 ? 'second' : 'seconds'];
    return `<div class="tiles score">
      ${reps.length ? `<div class="tile is-lilac">${ringSvg(reps)}<p>${good} of ${plural(reps.length, 'rep')} with good form</p></div>` : ''}
      <div class="tile is-sky${reps.length ? '' : ' is-wide'}"><strong class="tile-number"${total ? ' data-total' : ''}>${amount[0]}</strong><p>${amount[1]} in ${plural(worked.length, 'set')}</p></div>
    </div>`;
  }

  function showSummary(plan, done, tooSlow) {
    // Drills the camera's findings added along the way
    const added = [...new Map(done.filter(d => d.step.item >= plan.items.length).map(d => [d.step.item, { exercise: d.step.exercise }])).values()], everything = [...plan.items, ...added];
    const worked = done.filter(d => d.report.worked), ownCount = s => s.report.worked && s.result.count !== undefined;
    const exerciseHtml = ({ exercise }, item) => {
      const sets = done.filter(d => d.step.item === item);
      const faults = [...new Map(sets.flatMap(s => s.step.exercise.tracking?.faults ?? []).map(f => [f.name, f])).values()];
      const setsWith = f => sets.filter(s => s.step.exercise.tracking.faults.some(x => x.name === f.name));
      const repsFor = f => setsWith(f).reduce((n, s) => n + s.report.reps.length, 0), byReps = sets.some(s => s.result.reps);
      const fixed = f => setsWith(f).reduce((n, s) => n + (s.result.reps ?? []).filter(r => r.fixed === f.id).length, 0);
      const seen = faults.map(f => ({ ...f, count: setsWith(f).reduce((n, s) => n + (s.result.faults[f.id] ?? 0), 0) })).filter(f => f.count > 0 || fixed(f) > 0);
      const often = f => (!byReps ? plural(f.count, 'time') : [f.count > 0 && `On ${f.count} of ${plural(repsFor(f), 'rep')}`, fixed(f) > 0 && `${f.count > 0 ? 'corrected' : 'Corrected'} mid-rep on ${f.count > 0 ? `${fixed(f)} more` : plural(fixed(f), 'rep')}`].filter(Boolean).join(', '));
      const checked = sets.some(s => s.report.worked && s.report.checked);
      const backs = sets.filter(s => s.report.worked && s.result.back), shown = backs.filter(s => s.result.back.shapes?.length).at(-1);
      return `
        ${everything.length > 1 ? `<h2 class="section-title">${escape(exercise.name)}</h2>` : ''}
        ${sets.length === 1 && plan.items.length === 1 && !ownCount(sets[0]) ? '' : sets.length ? `<ul class="exercise-sets">${sets.map(s => `<li><span>${s.report.set}</span><strong>${ownCount(s) ? `<label class="own-count"><input type="number" inputmode="numeric" min="1" max="500" value="${s.result.count}" data-count="${worked.indexOf(s)}" aria-label="Reps in ${s.report.set.toLowerCase()}"> reps</label>` : s.report.did}${s.report.checked && s.report.reps.length ? `<small>${s.report.reps.filter(r => r.ok).length} with good form</small>` : ''}</strong></li>`).join('')}</ul>` : '<p class="guided-lead">Not done this time.</p>'}
        ${checked ? seen.map(f => `<div class="link-card"><h3>${escape(f.name)}</h3><p>${often(f)}. ${escape(f.cue)}</p></div>`).join('') || `<div class="tile is-sun coach-tip">${faceHtml('is-light')}<p>No form problems seen from this camera view.</p></div>` : ''}
        ${sets.some(s => s.report.pace) ? `<div class="link-card"><h3>Tempo</h3>${sets.filter(s => s.report.pace).map(s => `<p>${sets.length > 1 ? `${s.report.set}: ` : ''}${escape(s.report.pace)}</p>`).join('')}</div>` : ''}
        ${isAdmin() ? comparisonHtml(sets) : ''}
        ${backs.length ? `<div class="link-card"><h3>Your back</h3>${backs.map(s => `<p>${s.report.set}: ${escape(backLine(s.result.back) ?? 'Too short to compare the start and end')}</p>`).join('')}${shown ? backShapeHtml(shown.result.back.shapes) : ''}</div>` : ''}
        <div data-speed-of="${escape(exercise.id)}"></div>
        <div data-heart="${escape(exercise.id)}"></div>
        <div data-feel="${item}"></div>
        <p class="workout-last" data-last="${escape(exercise.id)}"></p>`;
    };
    root.innerHTML = `
      <div class="guided">
        <h1>${worked.length ? 'Done' : 'Nothing recorded'}</h1>
        <p class="guided-lead">${escape(plan.name)}</p>
        ${worked.length ? scoreHtml(done) : ''}
        ${everything.map(exerciseHtml).join('')}
        <div class="guided-actions">
          <button class="btn-primary" data-go="home">${leave === toHome ? 'Done' : leave.name}</button>
          <button class="guided-link" data-go="again">Do it again</button>
        </div>
        ${tooSlow ? '<p class="guided-note">Your back was not followed, because this device is too slow for it.</p>' : ''}
        <p class="guided-note" role="status" data-saved>Saving…</p>
      </div>`;
    $('[data-go=home]').addEventListener('click', leave.go);
    $('[data-go=again]').addEventListener('click', () => plan.back(''));
    window.scrollTo(0, 0);
    saveAndCompare(plan, done);
  }

  /** The admin trying a draft before deciding. */
  function tryDraft(exercise, back) {
    close();
    leave = { name: 'Back to the draft', go: () => { close(); leave = toHome; back(); } };
    showIntro(exercise);
  }

  return { open, openStarter, close, tryDraft, recordDraft: (exercise, side, back) => record(exercise, side, back, { waiting: true }), reviewDraft: (exercise, saved, back) => review(exercise, saved, back, { waiting: true }), get running() { return !!stopRunning; }, stopNow: () => stopNow(), run: plan => { leave = toHome; run(plan); } };
}
