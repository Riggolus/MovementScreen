/**
 * exercise_view.js
 * The screens for one exercise or a whole workout: what it is, the camera with
 * its rests, and how it went. workout.js decides what happens when.
 */
import { createWorkout, stepName, doseOf, STARTER } from './workout.js';
import { recordOf, comparison } from './history.js';
import { backLine } from './back_log.js';
import { backShapeHtml } from '../spine/back_shape.js';
import { createSpineTracker } from '../spine/spine_tracker.js';
import { addWorkouts, getWorkouts } from '../db/local_db.js';
import { listExercises, getExercise } from './library.js';
import { movementScene, poseScene } from '../demos/scenes.js';
import { playDemo } from '../demos/player.js';
import { drawPose, getPoseModel, loadLandmarker } from '../pose/models.js';
import { openCamera } from '../pose/camera.js';
import { toSquare } from '../analysis/geometry.js';
import { say, hush, primeVoice } from '../voice.js';
import { icon } from '../icons.js';

const escape = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const LEVEL = {
  coached: 'Counts for you and corrects your form',
  counted: 'Counts for you',
  guided:  'Demo and timer, no camera',
};
const VIEW_NAME = { anterior: 'Face the camera', lateral: 'Side-on' };
const LOOK = { good: 'rgba(16,185,129,.9)', wait: 'rgba(99,102,241,.85)', fix: 'rgba(250,204,21,.95)' };
const RETRACK_EVERY_MS = 5000;
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

export function doseText({ sets, reps, seconds, each_side }) {
  return `${plural(sets, 'set')} of ${reps ? plural(reps, 'rep') : `${seconds} seconds`}${each_side ? ' on each side' : ''}`;
}

/** Rows for the home screen. Shows nothing if the list can't be loaded. */
export async function mountExerciseList(root, open) {
  let exercises;
  try { exercises = await listExercises(); } catch { return; }
  root.innerHTML = `
    <h2 class="section-title">Exercises (preview)</h2>
    <button type="button" class="exercise-row is-workout" data-workout>
      <span><strong>${escape(STARTER.name)}</strong><small>All ${exercises.length} in a row. Set the phone down once, and it talks you through</small></span>${icon('chevronRight', 16)}
    </button>
    ${exercises.map((e, i) => `
      <button type="button" class="exercise-row" data-exercise="${i}">
        <span><strong>${escape(e.name)}</strong><small>${escape(e.summary)}</small></span>${icon('chevronRight', 16)}
      </button>`).join('')}`;
  root.querySelectorAll('[data-exercise]').forEach(b => b.addEventListener('click', () => open({ name: exercises[b.dataset.exercise].name, items: [exercises[b.dataset.exercise]] })));
  root.querySelector('[data-workout]').addEventListener('click', () => open({
    name: STARTER.name, items: STARTER.items.map(i => ({ ...exercises.find(e => e.id === i.id), view: i.view, views: i.views })).filter(i => i.version),
  }));
}

/** @param {{home: () => void, getLimits: () => Object, getSpine: () => Object|null}} app */
export function createExerciseView(root, app) {
  let stopRunning = null, visit = 0, facing = 'user', ultraWide = false;
  const $ = s => root.querySelector(s);

  function close() {
    visit++;
    stopRunning?.();
    stopRunning = null;
  }

  /** @param {{name: string, items: Array}} plan - items name exercises from the list, each with an optional view, or views for each set */
  async function open(plan) {
    close();
    const mine = visit;
    root.innerHTML = '<div class="guided"><p class="guided-lead" role="status">Getting ready…</p></div>';
    try {
      const items = await Promise.all(plan.items.map(async i => ({ exercise: await getExercise(i), view: i.view, views: i.views })));
      if (mine !== visit) return;
      if (items.length === 1) showIntro(items[0].exercise); else showWorkout(plan.name, items);
    } catch (err) {
      if (mine !== visit) return;
      root.innerHTML = `<div class="guided"><h1>${escape(plan.name)}</h1><p class="guided-lead" role="alert">${escape(err.message)}</p>
        <div class="guided-actions"><button class="btn-primary" data-go="again">Try again</button><button class="guided-link" data-go="home">Home</button></div></div>`;
      $('[data-go=again]').addEventListener('click', () => open(plan));
      $('[data-go=home]').addEventListener('click', app.home);
    }
  }

  function showWorkout(name, items, note = '') {
    const start = { name, items, back: message => showWorkout(name, items, message) };
    root.innerHTML = `
      <div class="guided">
        <h1>${escape(name)}</h1>
        <p class="guided-lead">Start it, set the phone down, and follow the voice. It moves on by itself, and shows how each set went while you rest.</p>
        ${warning(note)}
        <ul class="exercise-sets">${items.map(i => `<li><span>${escape(i.exercise.name)}</span><strong>${doseText(doseOf(i))}</strong></li>`).join('')}</ul>
        <h2 class="section-title">Set up the phone</h2>
        <ol class="exercise-steps">
          <li>Stand it upright at about knee height, such as on a chair seat, with the screen facing you.</li>
          <li>Go 2.5 to 3 m away. All of you should fit when standing. Lying down, it's fine if your feet are cut off.</li>
          <li>Turn the volume up. To skip a rest, hold one hand above your head.</li>
        </ol>
        <p class="guided-note"><strong>Stop if anything hurts.</strong> ${escape(items.some(i => i.exercise.planning.equipment.includes('mat')) ? 'You need a mat or a soft floor.' : '')}</p>
        <div class="guided-actions">
          <button class="btn-primary" data-go="start">Start workout</button>
          <button class="guided-link" data-go="home">Home</button>
        </div>
        ${draftNote(items)}
      </div>`;
    $('[data-go=start]').addEventListener('click', () => run(start));
    $('[data-go=home]').addEventListener('click', app.home);
    window.scrollTo(0, 0);
  }
  const warning = note => (note ? `<div class="guided-outcome is-warn" role="alert"><p>${escape(note)}</p></div>` : '');
  const draftNote = items => (items.some(i => i.exercise.review.status === 'draft')
    ? `<p class="guided-note">Draft: ${items.length > 1 ? 'these exercises have' : 'this exercise has'} not been checked by a physiotherapist or coach yet.</p>` : '');

  function demo(el, exercise, view, side = null) {
    const { demo: d } = exercise.guide;
    playDemo(el, d.poses ? poseScene(d, side ?? 'right') : movementScene(d.scene, { view, nearSide: 'left', leadSide: 'left' }), `Animated demo of ${escape(exercise.name)}`);
  }

  function showIntro(exercise, view = exercise.guide.views?.[0] ?? null, note = '') {
    const { guide, dose, coaching } = exercise;
    root.innerHTML = `
      <div class="guided">
        <h1>${escape(exercise.name)}</h1>
        <p class="guided-lead">${doseText(dose)}. ${LEVEL[coaching]}.</p>
        ${warning(note)}
        <div class="movement-demo"></div>
        ${guide.views?.length > 1 ? `<div class="toggle-group" role="group" aria-label="Camera view">${guide.views.map(v => `<button class="toggle-btn${v === view ? ' active' : ''}" aria-pressed="${v === view}" data-view="${v}">${VIEW_NAME[v]}</button>`).join('')}</div>` : ''}
        <ol class="exercise-steps">${guide.steps.map(s => `<li>${escape(s)}</li>`).join('')}</ol>
        ${guide.camera ? `<p class="guided-note"><strong>Camera:</strong> ${escape(guide.camera)}</p>` : ''}
        <p class="guided-note"><strong>${escape(guide.safety)}</strong></p>
        <div class="guided-actions">
          <button class="btn-primary" data-go="start">Start</button>
          <button class="guided-link" data-go="home">Home</button>
        </div>
        ${draftNote([{ exercise }])}
      </div>`;
    demo($('.movement-demo'), exercise, view);
    root.querySelectorAll('[data-view]').forEach(b => b.addEventListener('click', () => showIntro(exercise, b.dataset.view)));
    $('[data-go=start]').addEventListener('click', () => run({ name: exercise.name, items: [{ exercise, view: view ?? undefined }], back: message => showIntro(exercise, view, message) }));
    $('[data-go=home]').addEventListener('click', app.home);
    window.scrollTo(0, 0);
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
    const workout = createWorkout(items, app.getLimits(), app.getSpine());
    const stop = () => {
      stopped = true;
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
      showSummary(plan, workout.done, tooSlow);
    };
    // Leaving halfway keeps what was done
    stopRunning = () => {
      workout.end();
      stop();
      const record = recordOf(plan.name, workout.done);
      if (record) addWorkouts([record]).catch(err => console.error('Workout not saved', err));
    };
    $('#ex-finish').addEventListener('click', finish);
    $('#ex-skip').addEventListener('click', () => workout.skipRest(performance.now()));
    // Nobody touches the phone, so stop it going to sleep. Not every browser can
    const keepAwake = () => navigator.wakeLock?.request('screen').then(lock => { if (stopped) lock.release(); else wakeLock = lock; }).catch(() => {});
    keepAwake();

    const setText = (selector, text) => { const el = $(selector); if (el.textContent !== text) el.textContent = text; };
    /** @returns {string} how to draw the person */
    function step(landmarks, now, aspect, back) {
      const s = workout.tick(landmarks, now, aspect, back);
      if (s.say && s.mode !== 'done') say(s.say);
      if (s.mode === 'done') { finish(); return 'good'; }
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
        if (resting) demo(panel.querySelector('.movement-demo'), resting.next.exercise, resting.next.view, resting.next.side);
      }
      const { exercise, view, side } = workout.step, key = `${exercise.id} ${side}`;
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
      await addWorkouts([record]);
      if (!note.isConnected) return;
      note.textContent = 'Saved. See it under Progress, Workouts.';
      root.querySelectorAll('[data-last]').forEach(el => { el.textContent = comparison(record, earlier, el.dataset.last) ?? ''; });
    } catch (err) {
      console.error('Workout not saved', err);
      note.textContent = `This workout could not be saved. ${err?.message ?? ''}`;
    }
  }

  function showSummary(plan, done, tooSlow) {
    const exerciseHtml = ({ exercise }, item) => {
      const sets = done.filter(d => d.step.item === item), faults = exercise.tracking?.faults ?? [];
      const totalReps = sets.reduce((n, s) => n + s.report.reps.length, 0), byReps = !!exercise.dose.reps;
      const fixed = id => sets.reduce((n, s) => n + (s.result.reps ?? []).filter(r => r.fixed === id).length, 0);
      const seen = faults.map(f => ({ ...f, count: sets.reduce((n, s) => n + (s.result.faults[f.id] ?? 0), 0) })).filter(f => f.count > 0 || fixed(f.id) > 0);
      const often = f => (!byReps ? plural(f.count, 'time') : [f.count > 0 && `On ${f.count} of ${plural(totalReps, 'rep')}`, fixed(f.id) > 0 && `${f.count > 0 ? 'corrected' : 'Corrected'} mid-rep on ${f.count > 0 ? `${fixed(f.id)} more` : plural(fixed(f.id), 'rep')}`].filter(Boolean).join(', '));
      const checked = sets.some(s => s.report.worked && s.report.checked);
      const backs = sets.filter(s => s.report.worked && s.result.back), shown = backs.filter(s => s.result.back.shapes?.length).at(-1);
      return `
        ${plan.items.length > 1 ? `<h2 class="section-title">${escape(exercise.name)}</h2>` : ''}
        ${sets.length ? `<ul class="exercise-sets">${sets.map(s => `<li><span>${s.report.set}</span><strong>${s.report.did}</strong></li>`).join('')}</ul>` : '<p class="guided-lead">Not done this time.</p>'}
        ${checked ? seen.map(f => `<div class="link-card"><h3>${escape(f.name)}</h3><p>${often(f)}. ${escape(f.cue)}</p></div>`).join('') || '<p class="guided-lead">No form problems seen from this camera view.</p>' : ''}
        ${backs.length ? `<div class="link-card"><h3>Your back</h3>${backs.map(s => `<p>${s.report.set}: ${escape(backLine(s.result.back) ?? 'Too short to compare the start and end')}</p>`).join('')}${shown ? backShapeHtml(shown.result.back.shapes) : ''}</div>` : ''}
        <p class="workout-last" data-last="${escape(exercise.id)}"></p>`;
    };
    const worked = done.some(d => d.report.worked);
    root.innerHTML = `
      <div class="guided">
        <h1>${worked ? 'Done' : 'Nothing recorded'}</h1>
        <p class="guided-lead">${escape(plan.name)}</p>
        ${plan.items.map(exerciseHtml).join('')}
        <div class="guided-actions">
          <button class="btn-primary" data-go="home">Home</button>
          <button class="guided-link" data-go="again">Do it again</button>
        </div>
        ${tooSlow ? '<p class="guided-note">Your back was not followed, because this device is too slow for it.</p>' : ''}
        <p class="guided-note" role="status" data-saved>Saving…</p>
      </div>`;
    $('[data-go=home]').addEventListener('click', app.home);
    $('[data-go=again]').addEventListener('click', () => plan.back(''));
    window.scrollTo(0, 0);
    saveAndCompare(plan, done);
  }

  return { open, close };
}
