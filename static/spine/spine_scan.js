/**
 * spine_scan.js
 * Camera screen for anything that follows the back outline: the spine baseline
 * and the back tests. A session decides what to ask for and when it's finished.
 */
import { createSpineTracker } from './spine_tracker.js';
import { createBaselineScan } from './baseline.js';
import { drawPose } from '../pose/models.js';
import { say, hush, primeVoice, createGuide } from '../voice.js';

const BASELINE = {
  create: createBaselineScan,
  hint: 'Stand side-on with your whole body in view, in fitted clothing. Let your arms hang clear of your back when you bend. Only go as far as is comfortable.',
};

/**
 * @param {HTMLElement} root
 * @param {{onDone: (result) => void, onStop: (message?: string) => void}} handlers
 * @param {{create: () => Object, hint: string, canFinish?: boolean, onStart?: Function, onFrame?: Function}} test
 *   canFinish adds a Finish button; onStart and onFrame let the caller keep a replay
 * @returns {() => void} stops the scan without calling a handler
 */
export function startSpineScan(root, { onDone, onStop }, test = BASELINE, facing = 'user') {
  let stream = null, raf = 0, stopped = false, tracker = null, restarted = null, wakeLock = null, finishNow = false;
  primeVoice(); // must happen during the tap

  root.innerHTML = `
    <div class="body-scan workout">
      <div class="camera-wrap">
        <video class="body-scan-media" autoplay muted playsinline></video>
        <canvas class="body-scan-media"></canvas>
        <div class="body-scan-guide">
          <p class="spine-step"></p>
          <p class="position-message" role="status">Starting camera…</p>
          <div class="position-progress-wrap"><div class="position-bar"></div></div>
        </div>
      </div>
      <p class="body-hint">${test.hint}</p>
      <div class="recording-controls">
        <button class="btn-ghost" id="sp-flip"><span>Flip camera</span></button>
        ${test.canFinish ? '<button class="btn-ghost" id="sp-finish" disabled><span>Finish</span></button>' : ''}
        <button class="btn-ghost" id="sp-cancel"><span>Cancel</span></button>
      </div>
    </div>`;
  const video = root.querySelector('video'), canvas = root.querySelector('canvas'), ctx = canvas.getContext('2d');
  const show = (message, progress) => {
    const el = root.querySelector('.position-message');
    if (el.textContent !== message) el.textContent = message;
    root.querySelector('.position-bar').style.width = `${Math.round(progress * 100)}%`;
  };

  function stop() {
    stopped = true;
    cancelAnimationFrame(raf);
    tracker?.release();
    stream?.getTracks().forEach(t => t.stop());
    wakeLock?.release().catch(() => {});
    hush();
    restarted?.();
  }
  root.querySelector('#sp-cancel').addEventListener('click', () => { stop(); onStop(); });
  root.querySelector('#sp-finish')?.addEventListener('click', () => { finishNow = true; });
  root.querySelector('#sp-flip').addEventListener('click', () => {
    stop();
    restarted = startSpineScan(root, { onDone, onStop }, test, facing === 'user' ? 'environment' : 'user');
  });

  (async () => {
    try {
      const open = v => navigator.mediaDevices.getUserMedia({ video: v, audio: false });
      stream = await open({ facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 } }).catch(() => open(true));
    } catch {
      if (!stopped) { stop(); onStop('Could not open the camera. Check its permission and try again.'); }
      return;
    }
    // The user may have left while the permission prompt was open
    if (stopped) { stream.getTracks().forEach(t => t.stop()); return; }
    video.srcObject = stream;
    video.style.transform = canvas.style.transform = facing === 'user' ? 'scaleX(-1)' : '';
    show('Loading body tracking…', 0);
    try { tracker = await createSpineTracker(); } catch {
      if (!stopped) { stop(); onStop('Body tracking could not load. Please try again.'); }
      return;
    }
    if (stopped) return;

    // Nobody touches the phone during these, so stop it going to sleep. Not every browser can
    navigator.wakeLock?.request('screen').then(lock => { if (stopped) lock.release(); else wakeLock = lock; }).catch(() => {});

    const scan = test.create();
    const guide = createGuide();
    let spokenStep = -1, quietUntil = 0, lastVideoTime = -1, switching = false, logged = false, started = false;

    async function useCpu() {
      switching = true;
      try { tracker.release(); tracker = await createSpineTracker('full', 'CPU'); } catch {
        if (!stopped) { stop(); onStop('This device could not outline your body, so the spine baseline is not available.'); }
      }
      switching = false;
    }

    function handleFrame(now) {
      if (scan.step !== spokenStep) {
        spokenStep = scan.step;
        quietUntil = now + 4500; // let the instruction finish, and give time to move
        root.querySelector('.spine-step').textContent = scan.label;
        say(scan.instruction);
      }
      const landmarks = tracker.detect(video, now).landmarks?.[0];
      const frame = tracker.measure(now);
      if (!frame) return false;
      const { videoWidth: w, videoHeight: h } = video;
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      ctx.clearRect(0, 0, w, h);
      if (frame.reason === 'blank' && tracker.delegate === 'GPU') { useCpu(); return false; }

      const { message, progress, ok, done, say: words } = scan.update(frame, now, landmarks, w / h);
      test.onEveryFrame?.(now, landmarks, frame, scan.startedAt != null, w / h);
      if (scan.startedAt != null) {
        if (!started) test.onStart?.({ aspect: w / h, mirrored: facing === 'user' });
        started = true;
        if (landmarks) test.onFrame?.(now - scan.startedAt, landmarks, frame);
        const finish = root.querySelector('#sp-finish');
        if (finish) finish.disabled = false;
      }
      if (words) { say(words); quietUntil = now + 1500; }
      if (landmarks) drawPose(ctx, landmarks, w, h, ok ? 'rgba(16,185,129,.9)' : 'rgba(122,79,201,.85)');
      if (frame.line) {
        ctx.strokeStyle = '#facc15'; ctx.lineWidth = h / 110; ctx.lineJoin = ctx.lineCap = 'round';
        ctx.beginPath();
        frame.line.forEach((p, i) => ctx[i ? 'lineTo' : 'moveTo'](p.x * w, p.y * h));
        ctx.stroke();
      }
      show(message, progress);
      if (now > quietUntil) guide.update(ok ? null : message, now);
      return done;
    }

    function loop() {
      if (stopped) return;
      let done = false;
      if (!switching && video.readyState >= 2 && video.videoWidth && video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime;
        try { done = handleFrame(performance.now()); } catch (err) {
          if (!logged) console.error('Spine scan', err);
          logged = true;
        }
      }
      if (finishNow) done = true;
      if (!done) { raf = requestAnimationFrame(loop); return; }
      const { problem, ...result } = scan.finish(tracker.delegate);
      stop();
      say(problem ? "That didn't work. Come back to the screen." : 'All done. Come back to the screen.');
      if (problem) onStop(problem); else onDone(result);
    }
    raf = requestAnimationFrame(loop);
  })();

  return stop;
}
