/**
 * exercise_view.js
 * The screens for one exercise or a whole workout: what it is, the camera with
 * its rests, and how it went. workout.js decides what happens when.
 */
import { createWorkout, stepName, doseOf, minutesOf, STARTER } from './workout.js';
import { forSide } from './coach.js';
import { recordOf, comparison } from './history.js';
import { lastLoad, mountFeel, withFeel } from './effort.js';
import { backLine } from './back_log.js';
import { backShapeHtml } from '../spine/back_shape.js';
import { createSpineTracker } from '../spine/spine_tracker.js';
import { addWorkouts, changeWorkout, getWorkouts } from '../db/local_db.js';
import { listExercises, getExercise } from './library.js';
import { exerciseScene } from '../demos/scenes.js';
import { playDemo } from '../demos/player.js';
import { drawPose, getPoseModel, loadLandmarker } from '../pose/models.js';
import { openCamera } from '../pose/camera.js';
import { createReplayRecorder } from '../replay/replay_data.js';
import { toSquare } from '../analysis/geometry.js';
import { say, hush, primeVoice } from '../voice.js';
import { icon } from '../icons.js';
import { getBody, leanAllowance } from '../analysis/body_measurements.js';
import { canRecord, draftFrom, getReference, recordingOf, referenceFor } from '../reference/reference.js';
import { isAdmin } from '../reference/admin.js';
import { loadPublished, publishedFor } from '../reference/published.js';
import { createSpeedLog } from '../speed/rep_speed.js';
import { mountSpeedCard, SPEED_EXERCISES, showTrial, speedTrialOf, trialFrom } from '../speed/speed_view.js';
import { comparisonHtml, mountReferenceCard, showReview } from '../reference/reference_view.js';

const escape = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const LEVEL = {
  coached: 'Counts for you and corrects your form',
  counted: 'Counts for you',
  guided:  'Demo and timer, no camera',
};
const VIEW_NAME = { anterior: 'Face the camera', lateral: 'Side-on' };
const LOOK = { good: 'rgba(16,185,129,.9)', wait: 'rgba(99,102,241,.85)', fix: 'rgba(250,204,21,.95)' };
const RETRACK_EVERY_MS = 5000, SEE_LAST_REP_MS = 1300;
const PHASES = [['warm-up', 'Warm-up'], ['main', 'Strength and core'], ['cool-down', 'Cool-down']];
const GROUPS = [
  ['Warm-up and mobility', ['mobility']], ['Legs', ['squat', 'single-leg', 'hinge', 'accessory']], ['Push and pull', ['push', 'pull']],
  ['Core', ['core']], ['Power', ['power']], ['Stretches', ['stretch']],
];
const LIST_KEY = 'ms_exercise_list';
const isListOpen = () => { try { return localStorage.getItem(LIST_KEY) === 'open'; } catch { return false; } };
/** More lean to allow for long thighs or a short back, when their lengths are known. */
const ownLean = () => { const lengths = getBody()?.lengths; return lengths ? leanAllowance(lengths) : 0; };
/** What reps are compared with: the published baseline, or one the admin is trying out on this phone. */
function referenceOf(id, view) {
  const trying = isAdmin() ? getReference(id) : null;
  return referenceFor(trying?.active ? trying : publishedFor(id), view, ownLean());
}
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

export function doseText({ sets, reps, seconds, each_side }) {
  return `${plural(sets, 'set')} of ${reps ? plural(reps, 'rep') : `${seconds} seconds`}${each_side ? ' on each side' : ''}`;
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

/** Rows for the home screen. Can be called again when the list has changed. Shows nothing if the list can't be loaded. */
export async function mountExerciseList(root, open, openPlan, openDrafts) {
  let exercises;
  try { exercises = await listExercises(); } catch { return; }
  root.innerHTML = `
    <h2 class="section-title">Exercises (preview)</h2>
    <button type="button" class="exercise-row is-workout" data-plan>
      <span><strong>My plan</strong><small>A workout chosen from your screening results, goals, time and equipment</small></span>${icon('chevronRight', 16)}
    </button>
    <button type="button" class="exercise-row" data-workout>
      <span><strong>${escape(STARTER.name)}</strong><small>Warm-up, strength, core and a stretch. Set the phone down once, and it talks you through</small></span>${icon('chevronRight', 16)}
    </button>
    ${isAdmin() ? `<button type="button" class="exercise-row" data-drafts>
      <span><strong>Check new exercises</strong><small>Only you see this. Approve, edit or reject the drafts</small></span>${icon('chevronRight', 16)}
    </button>` : ''}
    <details class="exercise-list"${isListOpen() ? ' open' : ''}>
      <summary>One exercise at a time (${exercises.length})</summary>
      ${GROUPS.map(([title, patterns]) => `
        <h3>${title}</h3>
        ${exercises.map((e, i) => (!patterns.includes(e.pattern) ? '' : `
          <button type="button" class="exercise-row" data-exercise="${i}">
            <span><strong>${escape(e.name)}</strong><small>${escape(e.summary)}</small></span>${icon('chevronRight', 16)}
          </button>`)).join('')}`).join('')}
    </details>`;
  root.querySelector('.exercise-list').addEventListener('toggle', e => { try { localStorage.setItem(LIST_KEY, e.target.open ? 'open' : 'closed'); } catch { /* it just opens closed next time */ } });
  root.querySelectorAll('[data-exercise]').forEach(b => b.addEventListener('click', () => open({ name: exercises[b.dataset.exercise].name, items: [exercises[b.dataset.exercise]] })));
  root.querySelector('[data-plan]').addEventListener('click', openPlan);
  root.querySelector('[data-drafts]')?.addEventListener('click', openDrafts);
  root.querySelector('[data-workout]').addEventListener('click', () => open({
    name: STARTER.name, items: STARTER.items.map(({ id, ...how }) => ({ ...exercises.find(e => e.id === id), ...how })).filter(i => i.version),
  }));
}

/** @param {{home: () => void, getLimits: () => Object, getSpine: () => Object|null}} app */
export function createExerciseView(root, app) {
  const toHome = { name: 'Home', go: app.home };
  let leave = toHome; // where the last button goes
  let stopRunning = null, visit = 0, facing = 'user', ultraWide = false;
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
    root.innerHTML = '<div class="guided"><p class="guided-lead" role="status">Getting ready…</p></div>';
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

  function showWorkout(name, items, note = '', skipped = new Set()) {
    const chosen = () => items.filter((_, i) => !skipped.has(i));
    const row = (item, i) => `<li><label><input type="checkbox" data-item="${i}" ${skipped.has(i) ? '' : 'checked'}><span>${escape(item.exercise.name)}</span></label><strong>${doseText(doseOf(item))}</strong></li>`;
    root.innerHTML = `
      <div class="guided">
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
        <div class="guided-actions">
          <button class="btn-primary" data-go="start">Start workout</button>
          <button class="guided-link" data-go="home">${leave.name}</button>
        </div>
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

  function demo(el, exercise, view, side = null) {
    // The front camera's picture is mirrored, so the demo has to be too, or copying it means facing the wrong way
    playDemo(el, exerciseScene(exercise.guide.demo, { view, side, mirror: facing === 'user' }), `Animated demo of ${escape(exercise.name)}`);
  }

  function showIntro(exercise, view = exercise.guide.views?.[0] ?? null, note = '') {
    const { dose, coaching } = exercise, { guide } = forSide(exercise, dose.each_side ? 'left' : null);
    root.innerHTML = `
      <div class="guided">
        <h1>${escape(exercise.name)}</h1>
        <p class="guided-lead">${doseText(dose)}. ${LEVEL[coaching]}.</p>
        ${warning(note)}
        <div class="movement-demo"></div>
        ${guide.views?.length > 1 ? `<div class="toggle-group" role="group" aria-label="Camera view">${guide.views.map(v => `<button class="toggle-btn${v === view ? ' active' : ''}" aria-pressed="${v === view}" data-view="${v}">${VIEW_NAME[v]}</button>`).join('')}</div>` : ''}
        <ol class="exercise-steps">${guide.steps.map(s => `<li>${escape(s)}</li>`).join('')}</ol>
        ${dose.each_side ? '<p class="guided-note">You start with your left side, then do the same on your right.</p>' : ''}
        ${guide.camera ? `<p class="guided-note"><strong>Camera:</strong> ${escape(guide.camera)}</p>` : ''}
        <p class="guided-note"><strong>${escape(guide.safety)}</strong></p>
        <div class="guided-actions">
          <button class="btn-primary" data-go="start">Start</button>
          <button class="guided-link" data-go="home">${leave.name}</button>
        </div>
        <div data-reference></div>
        <div data-speed></div>
        ${draftNote([{ exercise }])}
      </div>`;
    // A recording can only be saved for an exercise that has been approved
    if (isAdmin() && canRecord(exercise) && exercise.review.status !== 'draft') mountReferenceCard($('[data-reference]'), exercise, { record: side => record(exercise, side), review: saved => review(exercise, saved) });
    if (isAdmin() && SPEED_EXERCISES.includes(exercise.id)) mountSpeedCard($('[data-speed]'), exercise, { start: setup => timeReps(exercise, setup), show: trial => showSpeed(exercise, trial) });
    demo($('.movement-demo'), exercise, view, dose.each_side ? 'left' : null);
    root.querySelectorAll('[data-view]').forEach(b => b.addEventListener('click', () => showIntro(exercise, b.dataset.view)));
    $('[data-go=start]').addEventListener('click', () => run({ name: exercise.name, items: [{ exercise, view: view ?? undefined }], back: message => showIntro(exercise, view, message) }));
    $('[data-go=home]').addEventListener('click', leave.go);
    window.scrollTo(0, 0);
  }

  /** A coach's own reps, from each view in turn. With one side at a time, one side is enough for both. */
  function record(exercise, side = null) {
    run({
      name: exercise.name, items: [{ exercise: recordingOf(exercise), views: exercise.guide.views, record: true, side }],
      back: message => showIntro(exercise, undefined, message),
      onDone: (done, segments) => {
        const draft = draftFrom(exercise, done, { segments, leanAllowance: ownLean() });
        if (draft) review(exercise, draft); else showIntro(exercise, undefined, 'No reps were recorded. Try again, with your whole body in view.');
      },
    });
  }
  function review(exercise, draft) {
    close();
    showReview(root, exercise, draft, { done: () => showIntro(exercise), record: () => record(exercise, exercise.dose.each_side ? draft.views[exercise.guide.views[0]]?.side ?? 'left' : null) });
  }

  /** The admin's trial of speed and power. Form is checked as usual. */
  function timeReps(exercise, setup) {
    run({
      name: `${exercise.name}: speed trial`, items: [{ exercise: speedTrialOf(exercise), views: ['lateral', 'lateral'] }], speed: setup.lengths,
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
        <div class="workout-pip"><div class="movement-demo"></div></div>
        <div class="workout-rest" hidden></div>
        <div class="body-scan-guide">
          <p class="spine-step"></p>
          <p class="position-message" role="status">Getting ready…</p>
          <div class="position-progress-wrap"><div class="position-bar"></div></div>
          <p class="exercise-cue" role="status"></p>
        </div></div>
        <p class="body-hint">Stop if anything hurts.</p>
        <div class="recording-controls">
          ${needsCamera ? '<button class="btn-ghost" id="ex-flip"><span>Flip camera</span></button><button class="btn-ghost" id="ex-wide" hidden><span></span></button>' : ''}
          <button class="btn-ghost" id="ex-skip" hidden><span>Skip rest</span></button>
          <button class="btn-ghost" id="ex-finish"><span>Finish</span></button>
        </div></div>`;
    window.scrollTo(0, 0);

    let stopped = false, raf = 0, wakeLock = null, stream = null, landmarker = null, tracker = null, tooSlow = false, retrackedAt = 0, shown = null, resting = null;
    const workout = createWorkout(items, app.getLimits(), app.getSpine(), referenceOf);
    const recorder = plan.onDone ? createReplayRecorder() : null; // joint positions, to watch back
    const speed = plan.speed ? createSpeedLog(plan.speed) : null;
    let recording = -1, ending = 0;
    const stop = () => {
      stopped = true;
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
      if (plan.onDone) plan.onDone(workout.done, recorder.finish().segments, speed); else showSummary(plan, workout.done, tooSlow);
    };
    // Leaving halfway keeps what was done
    stopRunning = () => {
      workout.end();
      stop();
      const saved = plan.onDone ? null : recordOf(plan.name, workout.done);
      if (saved) addWorkouts([saved]).catch(err => console.error('Workout not saved', err));
    };
    $('#ex-finish').addEventListener('click', finish);
    $('#ex-skip').addEventListener('click', () => workout.skipRest(performance.now()));
    // Nobody touches the phone, so stop it going to sleep. Not every browser can
    const keepAwake = () => navigator.wakeLock?.request('screen').then(lock => { if (stopped) lock.release(); else wakeLock = lock; }).catch(() => {});
    keepAwake();

    const setText = (selector, text) => { const el = $(selector); if (el.textContent !== text) el.textContent = text; };
    /** @returns {string} how to draw the person */
    function step(landmarks, now, aspect, back) {
      const finished = workout.done.length, s = workout.tick(landmarks, now, aspect, back), set = workout.done.length;
      if (s.say && s.mode !== 'done') say(s.say);
      speed?.add(landmarks, now, { set, working: s.mode === 'work' && set === finished, started: s.started, side: workout.side });
      // The last rep is counted before they are fully upright, and its speed needs all of it
      if (s.mode === 'done') { if (speed) ending ||= setTimeout(finish, SEE_LAST_REP_MS); else finish(); return 'good'; }
      setText('.spine-step', s.heading);
      setText('.position-message', s.message);
      setText('.exercise-cue', s.cue?.text ?? '');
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
      let lastVideoTime = -1, logged = false;
      const model = getPoseModel();
      // Following the back needs the outline of the body too, which is more work for the phone
      if (workout.steps.some(s => s.view === 'lateral' && s.exercise.coaching !== 'guided')) {
        tracker = await createSpineTracker(model, app.getSpine()?.delegate).catch(() => null);
      }
      try { if (!tracker) landmarker = await loadLandmarker(model); } catch { fail('Body tracking could not load. Please try again.'); return; }
      if (stopped) { tracker?.release(); return; }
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

  async function saveAndCompare(plan, done) {
    const record = recordOf(plan.name, done), note = $('[data-saved]');
    if (!record) { note.remove(); return; }
    try {
      const earlier = await getWorkouts();
      const [id] = await addWorkouts([record]);
      if (!note.isConnected) return;
      note.textContent = 'Saved. See it under Progress, Workouts.';
      let saved = { ...record, id };
      const compare = () => root.querySelectorAll('[data-last]').forEach(el => { el.textContent = comparison(saved, earlier, el.dataset.last) ?? ''; });
      compare();
      plan.items.forEach(({ exercise }, item) => {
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

  function showSummary(plan, done, tooSlow) {
    const exerciseHtml = ({ exercise }, item) => {
      const sets = done.filter(d => d.step.item === item);
      const faults = [...new Map(sets.flatMap(s => s.step.exercise.tracking?.faults ?? []).map(f => [f.name, f])).values()];
      const setsWith = f => sets.filter(s => s.step.exercise.tracking.faults.some(x => x.name === f.name));
      const repsFor = f => setsWith(f).reduce((n, s) => n + s.report.reps.length, 0), byReps = !!exercise.dose.reps;
      const fixed = f => setsWith(f).reduce((n, s) => n + (s.result.reps ?? []).filter(r => r.fixed === f.id).length, 0);
      const seen = faults.map(f => ({ ...f, count: setsWith(f).reduce((n, s) => n + (s.result.faults[f.id] ?? 0), 0) })).filter(f => f.count > 0 || fixed(f) > 0);
      const often = f => (!byReps ? plural(f.count, 'time') : [f.count > 0 && `On ${f.count} of ${plural(repsFor(f), 'rep')}`, fixed(f) > 0 && `${f.count > 0 ? 'corrected' : 'Corrected'} mid-rep on ${f.count > 0 ? `${fixed(f)} more` : plural(fixed(f), 'rep')}`].filter(Boolean).join(', '));
      const checked = sets.some(s => s.report.worked && s.report.checked);
      const backs = sets.filter(s => s.report.worked && s.result.back), shown = backs.filter(s => s.result.back.shapes?.length).at(-1);
      return `
        ${plan.items.length > 1 ? `<h2 class="section-title">${escape(exercise.name)}</h2>` : ''}
        ${sets.length ? `<ul class="exercise-sets">${sets.map(s => `<li><span>${s.report.set}</span><strong>${s.report.did}${s.report.checked && s.report.reps.length ? `<small>${s.report.reps.filter(r => r.ok).length} with good form</small>` : ''}</strong></li>`).join('')}</ul>` : '<p class="guided-lead">Not done this time.</p>'}
        ${checked ? seen.map(f => `<div class="link-card"><h3>${escape(f.name)}</h3><p>${often(f)}. ${escape(f.cue)}</p></div>`).join('') || '<p class="guided-lead">No form problems seen from this camera view.</p>' : ''}
        ${isAdmin() ? comparisonHtml(sets) : ''}
        ${backs.length ? `<div class="link-card"><h3>Your back</h3>${backs.map(s => `<p>${s.report.set}: ${escape(backLine(s.result.back) ?? 'Too short to compare the start and end')}</p>`).join('')}${shown ? backShapeHtml(shown.result.back.shapes) : ''}</div>` : ''}
        <div data-feel="${item}"></div>
        <p class="workout-last" data-last="${escape(exercise.id)}"></p>`;
    };
    const worked = done.some(d => d.report.worked);
    root.innerHTML = `
      <div class="guided">
        <h1>${worked ? 'Done' : 'Nothing recorded'}</h1>
        <p class="guided-lead">${escape(plan.name)}</p>
        ${plan.items.map(exerciseHtml).join('')}
        <div class="guided-actions">
          <button class="btn-primary" data-go="home">${leave.name}</button>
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

  return { open, close, tryDraft, run: plan => { leave = toHome; run(plan); } };
}
