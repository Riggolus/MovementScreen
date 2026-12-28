/**
 * exercise_view.js
 * One exercise from start to finish: what it is, each set with its rests, and
 * how it went. What to do and what to look for all come from the exercise file.
 */
import { createCoach, roundsOf, clock } from './coach.js';
import { listExercises, getExercise } from './library.js';
import { movementScene, poseScene } from '../demos/scenes.js';
import { playDemo } from '../demos/player.js';
import { drawPose, getPoseModel, loadLandmarker } from '../pose/models.js';
import { toSquare } from '../analysis/geometry.js';
import { say, hush, primeVoice, createGuide } from '../voice.js';
import { icon } from '../icons.js';

const escape = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const LEVEL = {
  coached: 'Counts for you and corrects your form',
  counted: 'Counts for you',
  guided:  'Demo and timer, no camera',
};
const VIEW_NAME = { anterior: 'Face the camera', lateral: 'Side-on' };
const LOOK = { good: 'rgba(16,185,129,.9)', wait: 'rgba(99,102,241,.85)', fix: 'rgba(250,204,21,.95)' };
const CUE_MS = 3000;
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
    ${exercises.map((e, i) => `
      <button type="button" class="exercise-row" data-exercise="${i}">
        <span><strong>${escape(e.name)}</strong><small>${escape(e.summary)}</small></span>${icon('chevronRight', 16)}
      </button>`).join('')}`;
  root.querySelectorAll('[data-exercise]').forEach(b => b.addEventListener('click', () => open(exercises[b.dataset.exercise])));
}

/** @param {{home: () => void, getLimits: () => Object}} app */
export function createExerciseView(root, app) {
  let stopRunning = null, visit = 0, facing = 'user';
  const $ = s => root.querySelector(s);

  function close() {
    visit++;
    stopRunning?.();
    stopRunning = null;
  }

  async function open(entry) {
    close();
    const mine = visit;
    root.innerHTML = '<div class="guided"><p class="guided-lead" role="status">Getting the exercise…</p></div>';
    try {
      const exercise = await getExercise(entry);
      if (mine === visit) showIntro(exercise);
    } catch (err) {
      if (mine !== visit) return;
      root.innerHTML = `<div class="guided"><h1>${escape(entry.name)}</h1><p class="guided-lead" role="alert">${escape(err.message)}</p>
        <div class="guided-actions"><button class="btn-primary" data-go="again">Try again</button><button class="guided-link" data-go="home">Home</button></div></div>`;
      $('[data-go=again]').addEventListener('click', () => open(entry));
      $('[data-go=home]').addEventListener('click', app.home);
    }
  }

  function demo(exercise, view) {
    const { demo: d } = exercise.guide;
    playDemo($('.movement-demo'), d.poses ? poseScene(d) : movementScene(d.scene, { view, nearSide: 'left', leadSide: 'left' }), `Animated demo of ${escape(exercise.name)}`);
  }

  function showIntro(exercise, view = exercise.guide.views?.[0] ?? null, note = '') {
    const { guide, dose, review, coaching } = exercise;
    root.innerHTML = `
      <div class="guided">
        <h1>${escape(exercise.name)}</h1>
        <p class="guided-lead">${doseText(dose)}. ${LEVEL[coaching]}.</p>
        ${note ? `<div class="guided-outcome is-warn" role="alert"><p>${escape(note)}</p></div>` : ''}
        <div class="movement-demo"></div>
        ${guide.views?.length > 1 ? `<div class="toggle-group" role="group" aria-label="Camera view">${guide.views.map(v => `<button class="toggle-btn${v === view ? ' active' : ''}" aria-pressed="${v === view}" data-view="${v}">${VIEW_NAME[v]}</button>`).join('')}</div>` : ''}
        <ol class="exercise-steps">${guide.steps.map(s => `<li>${escape(s)}</li>`).join('')}</ol>
        ${guide.camera ? `<p class="guided-note"><strong>Camera:</strong> ${escape(guide.camera)}</p>` : ''}
        <p class="guided-note"><strong>${escape(guide.safety)}</strong></p>
        <div class="guided-actions">
          <button class="btn-primary" data-go="start">Start</button>
          <button class="guided-link" data-go="home">Home</button>
        </div>
        ${review.status === 'draft' ? '<p class="guided-note">Draft: this exercise has not been checked by a physiotherapist or coach yet.</p>' : ''}
      </div>`;
    demo(exercise, view);
    root.querySelectorAll('[data-view]').forEach(b => b.addEventListener('click', () => showIntro(exercise, b.dataset.view)));
    $('[data-go=start]').addEventListener('click', () => run(exercise, view));
    $('[data-go=home]').addEventListener('click', app.home);
    window.scrollTo(0, 0);
  }

  /** Works through every set, using `tick` once per camera frame or screen refresh. */
  function createRunner(exercise, view, onEnd) {
    const rounds = roundsOf(exercise.dose), results = [], limits = app.getLimits(), guide = createGuide();
    let index = 0, coach = null, restUntil = null, counted = null, cueUntil = 0, fixing = false, skip = false, over = false;
    const nameOf = r => [`Set ${r.set} of ${exercise.dose.sets}`, r.side && `${r.side} side`].filter(Boolean).join(', ');
    const show = (step, message, progress) => {
      $('.spine-step').textContent = step;
      const el = $('.position-message');
      if (el.textContent !== message) el.textContent = message;
      $('.position-bar').style.width = `${Math.round(progress * 100)}%`;
    };
    const cue = (text, good = false) => { const el = $('.exercise-cue'); el.textContent = text; el.classList.toggle('is-good', good); };

    function end() {
      if (over) return;
      over = true;
      if (coach) results.push(coach.finish());
      onEnd(results);
    }
    function next(now) {
      const result = coach.finish(), focus = exercise.tracking?.faults?.find(f => f.id === result.focus);
      results.push(result);
      coach = null;
      cue(''); fixing = false;
      index++;
      if (index === rounds.length) { over = true; onEnd(results); return; }
      const { rest_s: rest, side } = rounds[index];
      restUntil = now + rest * 1000;
      counted = null;
      say(side && rest <= 8 ? `Switch to your ${side} side.` : `Set done. Rest for ${rest} seconds.${focus ? ` Next set: ${focus.cue}` : ''}`);
      if (focus) { cue(`Next set: ${focus.cue}`); cueUntil = now + rest * 1000; }
    }

    return {
      end,
      skipRest() { if (restUntil !== null) skip = true; },
      /** @returns {'good' | 'wait' | 'fix'} how to draw the person */
      tick(landmarks, now) {
        if (over) return 'wait';
        const round = rounds[index];
        const left = restUntil === null || skip ? 0 : Math.ceil((restUntil - now) / 1000);
        $('#ex-skip').hidden = left <= 0;
        if (left > 0) {
          show(`Next: ${nameOf(round)}`, `Rest ${clock(left)}`, 1 - left / round.rest_s);
          if (left <= 3 && left !== counted) { counted = left; say(`${left}`); }
          return 'good';
        }
        restUntil = null; skip = false;
        coach ??= createCoach(exercise, { view, side: round.side, limits });
        const s = coach.update(landmarks, now);
        show(nameOf(round), s.message, s.progress);
        if (s.cue) { cue(s.cue, s.good); cueUntil = now + CUE_MS; fixing = !s.good; } else if (now > cueUntil) { cue(''); fixing = false; }
        if (s.say) say(s.say);
        // The start message is said once; getting into position is repeated until it's right
        else guide.update(s.ok ? null : s.message, now);
        if (s.phase === 'done') next(now);
        return !s.ok ? 'wait' : fixing ? 'fix' : 'good';
      },
    };
  }

  const controls = extra => `
    <div class="recording-controls">
      ${extra}
      <button class="btn-ghost" id="ex-skip" hidden><span>Skip rest</span></button>
      <button class="btn-ghost" id="ex-finish"><span>Finish</span></button>
    </div>`;
  const panel = `
    <p class="spine-step"></p>
    <p class="position-message" role="status">Getting ready…</p>
    <div class="position-progress-wrap"><div class="position-bar"></div></div>
    <p class="exercise-cue" role="status"></p>`;

  function run(exercise, view) {
    close();
    primeVoice(); // must happen during the tap
    const guided = exercise.coaching === 'guided';
    root.innerHTML = guided
      ? `<div class="guided"><h1>${escape(exercise.name)}</h1><div class="movement-demo"></div><div class="exercise-timer">${panel}</div>${controls('')}</div>`
      : `<div class="body-scan"><div class="camera-wrap">
          <video class="body-scan-media" autoplay muted playsinline></video><canvas class="body-scan-media"></canvas>
          <div class="body-scan-guide">${panel}</div></div>
          <p class="body-hint">${escape(exercise.guide.safety)}</p>
          ${controls('<button class="btn-ghost" id="ex-flip"><span>Flip camera</span></button>')}</div>`;
    window.scrollTo(0, 0);

    let stopped = false, raf = 0, wakeLock = null, stream = null;
    const stop = stopRunning = () => {
      stopped = true;
      cancelAnimationFrame(raf);
      stream?.getTracks().forEach(t => t.stop());
      wakeLock?.release().catch(() => {});
      hush();
    };
    const runner = createRunner(exercise, view, results => {
      stop();
      stopRunning = null;
      say('All done. Well done.');
      showSummary(exercise, view, results);
    });
    $('#ex-finish').addEventListener('click', runner.end);
    $('#ex-skip').addEventListener('click', runner.skipRest);
    // Nobody touches the phone during a set, so stop it going to sleep. Not every browser can
    navigator.wakeLock?.request('screen').then(lock => { if (stopped) lock.release(); else wakeLock = lock; }).catch(() => {});

    if (guided) {
      demo(exercise, null);
      const loop = () => { if (!stopped) { runner.tick(null, performance.now()); if (!stopped) raf = requestAnimationFrame(loop); } };
      raf = requestAnimationFrame(loop);
      return;
    }
    $('#ex-flip').addEventListener('click', () => { facing = facing === 'user' ? 'environment' : 'user'; run(exercise, view); });
    film();

    async function film() {
      const video = $('video'), canvas = $('canvas'), ctx = canvas.getContext('2d');
      const fail = message => { if (!stopped) { stop(); stopRunning = null; showIntro(exercise, view, message); } };
      try {
        const ask = v => navigator.mediaDevices.getUserMedia({ video: v, audio: false });
        stream = await ask({ facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 } }).catch(() => ask(true));
      } catch { fail('Could not open the camera. Check its permission and try again.'); return; }
      // They may have left while the permission prompt was open
      if (stopped) { stream.getTracks().forEach(t => t.stop()); return; }
      video.srcObject = stream;
      video.style.transform = canvas.style.transform = facing === 'user' ? 'scaleX(-1)' : '';
      $('.position-message').textContent = 'Loading body tracking…';
      let landmarker, lastVideoTime = -1, logged = false;
      try { landmarker = await loadLandmarker(getPoseModel()); } catch { fail('Body tracking could not load. Please try again.'); return; }

      const loop = () => {
        if (stopped) return;
        if (video.readyState >= 2 && video.videoWidth && video.currentTime !== lastVideoTime) {
          lastVideoTime = video.currentTime;
          const now = performance.now(), { videoWidth: w, videoHeight: h } = video;
          try {
            const landmarks = landmarker.detectForVideo(video, now).landmarks?.[0] ?? null;
            const look = runner.tick(landmarks && toSquare(landmarks, w / h), now);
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

  function showSummary(exercise, view, results) {
    const { reps: target, seconds } = exercise.dose, faults = exercise.tracking?.faults ?? [];
    const sets = results.map((r, i) => {
      const did = target ? `${r.reps.length} of ${plural(target, 'rep')}` : `${r.held} of ${seconds} seconds`;
      return `<li><span>Set ${roundsOf(exercise.dose)[i].set}${r.side && exercise.dose.each_side ? `, ${r.side}` : ''}</span><strong>${did}</strong></li>`;
    });
    const totalReps = results.reduce((n, r) => n + (r.reps?.length ?? 0), 0);
    const fixed = id => results.reduce((n, r) => n + (r.reps ?? []).filter(x => x.fixed === id).length, 0);
    const seen = faults.map(f => ({ ...f, count: results.reduce((n, r) => n + (r.faults[f.id] ?? 0), 0) })).filter(f => f.count > 0 || (target && fixed(f.id) > 0));
    const repsWith = f => [f.count > 0 && `On ${f.count} of ${plural(totalReps, 'rep')}`, fixed(f.id) > 0 && `${f.count > 0 ? 'corrected' : 'Corrected'} mid-rep on ${f.count > 0 ? `${fixed(f.id)} more` : plural(fixed(f.id), 'rep')}`].filter(Boolean).join(', ');
    const worked = target ? totalReps > 0 : results.some(r => r.held > 0);
    root.innerHTML = `
      <div class="guided">
        <h1>${worked ? 'Done' : 'Nothing recorded'}</h1>
        <p class="guided-lead">${escape(exercise.name)}</p>
        <ul class="exercise-sets">${sets.join('')}</ul>
        ${exercise.coaching === 'coached' && worked ? `<h2 class="section-title">Your form</h2>
          ${seen.map(f => `<div class="link-card"><h3>${escape(f.name)}</h3><p>${target ? repsWith(f) : plural(f.count, 'time')}. ${escape(f.cue)}</p></div>`).join('')
            || '<p class="guided-lead">None of the faults it looks for from this camera view.</p>'}` : ''}
        <div class="guided-actions">
          <button class="btn-primary" data-go="home">Home</button>
          <button class="guided-link" data-go="again">Do it again</button>
        </div>
        <p class="guided-note">Exercise results are not saved yet.</p>
      </div>`;
    $('[data-go=home]').addEventListener('click', app.home);
    $('[data-go=again]').addEventListener('click', () => showIntro(exercise, view));
    window.scrollTo(0, 0);
  }

  return { open, close };
}
