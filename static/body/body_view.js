/**
 * body_view.js
 * "Body" page: enter height, scan joint-to-joint lengths, correct them by
 * dragging the figure or typing, then save them for use in assessments.
 */
import { icon } from '../icons.js';
import {
  SEGMENTS, defaultLengths, clampLength, impliedHeight,
  checkScanPose, measureFrame, summariseScan, getBody, saveBody, clearBody,
} from '../analysis/body_measurements.js';
import { createFigure } from './figure.js';
import { drawPose } from '../pose/models.js';
import { getSpine, saveSpine, clearSpine } from '../spine/baseline.js';
import { startSpineScan } from '../spine/spine_scan.js';
import { outlineChart } from '../spine/outline_chart.js';

const SCAN_FRAMES     = 60;   // ~2 s of good frames
const MAX_BAD_STREAK  = 10;
const CM_PER_IN       = 2.54;
const FALLBACK_HEIGHT = 170;
const validHeight     = h => h >= 100 && h <= 250;

/**
 * @param {HTMLElement} root
 * @param {{getProfile: Function, saveProfile: Function, getLandmarker: () => Promise<any>,
 *          showToast: Function}} deps
 */
export function createBodyView(root, { getProfile, saveProfile, getLandmarker, showToast }) {
  let state = null;   // { heightCm, lengths, scanned, scannedAt, dirty, saved }
  let unit  = 'cm';
  let scan  = null;   // { stream, raf, cancelled }
  let stopSpine = null;
  let guide = null;   // { onSaved, onBack } when this is a step of the full assessment

  // ── Units ───────────────────────────────────────────────
  const toUnit   = cm => (unit === 'cm' ? cm : cm / CM_PER_IN).toFixed(1);
  const fromUnit = v  => (unit === 'cm' ? v : v * CM_PER_IN);
  const format   = cm => `${toUnit(cm)} ${unit}`;
  const height   = () => state.heightCm ?? FALLBACK_HEIGHT;

  // ── Page ────────────────────────────────────────────────
  /** @param {{onSaved: Function, onBack: Function}|null} [asStep] - measure, save, then hand back */
  function open(asStep = null) {
    stopScan();
    guide = asStep;
    const saved    = getBody();
    const heightCm = getProfile().heightCm || null;
    state = {
      heightCm,
      lengths:   saved ? { ...saved.lengths } : defaultLengths(heightCm ?? FALLBACK_HEIGHT),
      scanned:   saved?.scanned ?? null,
      scannedAt: saved?.scannedAt ?? null,
      saved:     !!saved,
      dirty:     false,
    };
    renderPage();
    if (guide && state.heightCm) startScan();
  }

  function renderPage() {
    const totalIn = Math.round(height() / CM_PER_IN);
    root.innerHTML = `
      <div class="settings-wrap">
        ${guide ? `<button type="button" class="back-link" id="b-back">${icon('arrowLeft', 20)}Full assessment</button>` : ''}
        <h2 class="settings-title">Body measurements</h2>

        <div class="settings-section">
          <div class="ob-field">
            <label>Height</label>
            <div class="ob-unit-toggle">
              <button class="ob-unit-btn${unit === 'cm' ? ' active' : ''}" data-unit="cm">cm</button>
              <button class="ob-unit-btn${unit === 'in' ? ' active' : ''}" data-unit="in">ft / in</button>
            </div>
            <div class="ob-height-wrap">
              ${unit === 'cm' ? `
                <input type="number" id="b-height-cm" aria-label="Height in centimetres" placeholder="175" min="100" max="250" inputmode="decimal" value="${state.heightCm ? Math.round(state.heightCm) : ''}" />
                <span class="ob-unit-label">cm</span>` : `
                <input type="number" id="b-height-ft" aria-label="Height, feet" placeholder="5" min="3" max="8" inputmode="numeric" value="${state.heightCm ? Math.floor(totalIn / 12) : ''}" />
                <span class="ob-unit-label">ft</span>
                <input type="number" id="b-height-in" aria-label="Height, inches" placeholder="9" min="0" max="11" inputmode="numeric" value="${state.heightCm ? totalIn % 12 : ''}" />
                <span class="ob-unit-label">in</span>`}
            </div>
          </div>
          <button class="btn-primary" id="b-scan">Scan my body</button>
          <p class="body-hint">Fitted clothing gives the best result.</p>
        </div>

        <div class="settings-section">
          <p class="settings-section-title">Your lengths</p>
          <p class="settings-section-desc" id="b-status"></p>
          <svg id="b-figure" class="body-figure" role="img" aria-label="Stick figure showing the length of each body part"></svg>
          <p class="body-hint">Drag a joint to adjust it, or type a length below. Measure from joint to joint. Left and right change together.</p>
          <div class="body-inputs">
            ${SEGMENTS.map(s => `
              <label class="body-input">
                <span>${s.label}</span>
                <input type="number" step="0.1" inputmode="decimal" data-seg="${s.key}" />
                <span class="ob-unit-label">${unit}</span>
              </label>`).join('')}
          </div>
          <p class="body-warning hidden" id="b-warning"></p>
          <button class="btn-primary" id="b-save">Save measurements</button>
          <div class="body-actions">
            <button class="btn-ghost" id="b-reset">Undo my edits to the scan</button>
            <button class="btn-ghost" id="b-clear">Delete measurements</button>
          </div>
        </div>
        ${guide ? '' : spineSection()}
      </div>`;

    root.querySelector('#b-back')?.addEventListener('click', () => guide.onBack());
    root.querySelector('#b-spine')?.addEventListener('click', openSpineScan);
    root.querySelector('#b-spine-clear')?.addEventListener('click', () => {
      if (!confirm('Delete your spine baseline? Squats will no longer show back rounding.')) return;
      clearSpine();
      renderPage();
      showToast('Spine baseline deleted');
    });

    const figure = createFigure(root.querySelector('#b-figure'), {
      getLengths: () => state.lengths,
      getHeight:  height,
      format,
      onChange: (key, cm) => { setLength(key, cm); refresh(); },
    });

    function setLength(key, cm) { state.lengths[key] = cm; state.dirty = true; }

    function refresh(skipInput = null) {
      root.querySelectorAll('[data-seg]').forEach(input => {
        if (input !== skipInput) input.value = toUnit(state.lengths[input.dataset.seg]);
      });
      root.querySelector('#b-status').textContent = statusText();
      const edited = state.scanned && SEGMENTS.some(s => Math.abs(state.lengths[s.key] - state.scanned[s.key]) > 0.05);
      root.querySelector('#b-reset').classList.toggle('hidden', !edited);
      root.querySelector('#b-clear').classList.toggle('hidden', !state.saved);

      const implied = impliedHeight(state.lengths, height());
      const off     = Math.abs(implied - height()) / height() > 0.08;
      const warning = root.querySelector('#b-warning');
      warning.classList.toggle('hidden', !off);
      warning.textContent = off
        ? `These lengths suggest a height of about ${format(implied)}, but you entered ${format(height())}. Check the torso, thigh and shin.`
        : '';
    }

    const redraw = () => { figure.render(); refresh(); };

    root.querySelectorAll('[data-unit]').forEach(btn => btn.addEventListener('click', () => {
      unit = btn.dataset.unit;
      renderPage();
    }));

    root.querySelectorAll('.ob-height-wrap input').forEach(input => input.addEventListener('change', () => {
      const val = id => parseFloat(root.querySelector(id)?.value) || 0;
      const cm  = unit === 'cm' ? val('#b-height-cm') : (val('#b-height-ft') * 12 + val('#b-height-in')) * CM_PER_IN;
      if (!validHeight(cm)) { showToast('Enter a height between 100 and 250 cm', 'error'); return; }
      // Lengths were scaled from the old height, so scale them with it.
      const k = cm / height();
      const rescale = o => Object.fromEntries(Object.entries(o).map(([key, v]) => [key, v * k]));
      state.lengths = rescale(state.lengths);
      if (state.scanned) state.scanned = rescale(state.scanned);
      state.heightCm = cm;
      state.dirty = true;
      redraw();
    }));

    root.querySelectorAll('[data-seg]').forEach(input => {
      input.addEventListener('change', () => {
        const v = parseFloat(input.value);
        if (v > 0) {
          const wanted = fromUnit(v);
          const cm = clampLength(input.dataset.seg, wanted, height());
          if (Math.abs(cm - wanted) > 0.05) showToast('Adjusted to the nearest realistic length for your height');
          setLength(input.dataset.seg, cm);
        }
        redraw();
      });
    });

    root.querySelector('#b-scan').addEventListener('click', () => {
      if (!state.heightCm) {
        showToast('Enter your height first', 'error');
        root.querySelector('.ob-height-wrap input').focus();
        return;
      }
      startScan();
    });
    root.querySelector('#b-save').addEventListener('click', () => {
      if (!state.heightCm) { showToast('Enter your height first', 'error'); return; }
      saveBody({ lengths: state.lengths, scanned: state.scanned, scannedAt: state.scannedAt });
      saveProfile({ ...getProfile(), heightCm: state.heightCm });
      state.saved = true; state.dirty = false;
      if (guide) { guide.onSaved(); return; }
      refresh();
      showToast(getSpine() ? 'Measurements saved' : 'Measurements saved. Next, your spine baseline.');
      if (!getSpine()) showSpine();
    });
    root.querySelector('#b-reset').addEventListener('click', () => {
      state.lengths = { ...state.scanned };
      state.dirty = true;
      redraw();
    });
    root.querySelector('#b-clear').addEventListener('click', () => {
      if (!confirm('Delete your saved measurements? Assessments will go back to standard scoring.')) return;
      clearBody();
      open(guide);
      showToast('Measurements deleted');
    });

    redraw();
  }

  function statusText() {
    if (state.dirty) return 'Not saved yet. Save to use these in your assessments.';
    if (!state.saved) return 'These are average proportions for your height. Scan or edit them, then save.';
    const when = state.scannedAt ? ` Last scanned ${new Date(state.scannedAt).toLocaleDateString()}.` : '';
    return `Saved and used in your assessments.${when}`;
  }

  // ── Spine baseline ──────────────────────────────────────
  function spineSection() {
    const spine = getSpine();
    return `
        <div class="settings-section" id="b-spine-section">
          <p class="settings-section-title">Spine baseline <span class="round-tag">Experimental</span></p>
          <p class="settings-section-desc">${spine
            ? `Recorded ${new Date(spine.recordedAt).toLocaleDateString()}. Side-view squats show how much your back rounds compared with this.`
            : 'Stand side-on, then bend forward with a flat back and again with a rounded back. Side-view squats can then show how much your back rounds.'}</p>
          ${spine ? `
            ${outlineChart(['stand', 'flat', 'round'].map(key => ({ key, points: spine[key].points })))}
            <p class="body-hint">Your back curved ${Math.round(spine.round.curve.total - spine.flat.curve.total)}° more when rounded than when flat. This follows your skin or clothing, so it isn't a medical angle.</p>` : ''}
          <p class="body-hint">It takes about a minute and guides you by voice. Skip it if your back hurts.</p>
          <div class="body-actions">
            <button class="btn-primary" id="b-spine">${spine ? 'Record again' : 'Record spine baseline'}</button>
            ${spine ? '<button class="btn-ghost" id="b-spine-clear">Delete spine baseline</button>' : ''}
          </div>
        </div>`;
  }

  const showSpine = () => root.querySelector('#b-spine-section').scrollIntoView({ behavior: 'smooth', block: 'start' });

  function openSpineScan() {
    stopScan();
    const back = (message, type) => {
      stopSpine = null;
      renderPage(); // keeps any lengths that haven't been saved yet
      root.querySelector('#b-spine-section').scrollIntoView({ block: 'start' });
      if (message) showToast(message, type);
    };
    stopSpine = startSpineScan(root, {
      onDone: ({ baseline }) => { saveSpine(baseline); back('Spine baseline saved'); },
      onStop: message => back(message, 'error'),
    });
  }

  // ── Scan ────────────────────────────────────────────────
  function stopScan() {
    stopSpine?.();
    stopSpine = null;
    if (!scan) return;
    scan.cancelled = true;
    cancelAnimationFrame(scan.raf);
    scan.stream?.getTracks().forEach(t => t.stop());
    scan = null;
  }

  async function startScan(facing = 'user') {
    stopScan();
    const session = scan = { stream: null, raf: 0, cancelled: false };

    root.innerHTML = `
      <div class="body-scan workout">
        <div class="camera-wrap">
          <video class="body-scan-media" autoplay muted playsinline></video>
          <canvas class="body-scan-media"></canvas>
          <div class="body-scan-guide">
            <p class="position-message" role="status">Starting camera…</p>
            <div class="position-progress-wrap"><div class="position-bar"></div></div>
          </div>
        </div>
        <p class="body-hint">Prop the camera upright at about hip height. Face it with legs straight and arms slightly out, then hold still.</p>
        <div class="recording-controls">
          <button class="btn-ghost" id="b-flip"><span>Flip camera</span></button>
          <button class="btn-ghost" id="b-cancel"><span>Cancel</span></button>
        </div>
      </div>`;
    const video  = root.querySelector('video');
    const canvas = root.querySelector('canvas');
    const ctx    = canvas.getContext('2d');
    const setGuide = (msg, progress) => {
      const el = root.querySelector('.position-message');
      if (el.textContent !== msg) el.textContent = msg;
      root.querySelector('.position-bar').style.width = `${Math.round(progress * 100)}%`;
    };
    root.querySelector('#b-flip').addEventListener('click', () => startScan(facing === 'user' ? 'environment' : 'user'));
    root.querySelector('#b-cancel').addEventListener('click', () => { stopScan(); renderPage(); });

    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
      });
    } catch {
      if (session.cancelled) return;
      stopScan(); renderPage();
      showToast('Could not open the camera. Check its permission and try again.', 'error');
      return;
    }
    // The user may have left the page while the permission prompt was open.
    if (session.cancelled) { stream.getTracks().forEach(t => t.stop()); return; }
    session.stream = stream;
    video.srcObject = stream;
    const mirror = facing === 'user' ? 'scaleX(-1)' : '';
    video.style.transform = canvas.style.transform = mirror;

    setGuide('Loading body tracking…', 0);
    const landmarker = await getLandmarker();
    if (session.cancelled) return;
    if (!landmarker) {
      stopScan(); renderPage();
      showToast('Body tracking could not load. Please try again.', 'error');
      return;
    }

    let samples = [], badStreak = 0, lastVideoTime = -1;

    function handleFrame() {
      const { videoWidth: w, videoHeight: h } = video;
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      const lms = landmarker.detectForVideo(video, performance.now()).landmarks?.[0];
      ctx.clearRect(0, 0, w, h);
      const problem = lms ? checkScanPose(lms, w / h) : 'Step into frame';
      if (lms) drawPose(ctx, lms, w, h, problem ? 'rgba(122,79,201,.85)' : 'rgba(16,185,129,.9)');

      if (problem) {
        if (++badStreak > MAX_BAD_STREAK) samples = [];
        if (badStreak > 3) setGuide(problem, samples.length / SCAN_FRAMES);
        return false;
      }
      badStreak = 0;
      samples.push(measureFrame(lms, w / h));
      setGuide('Perfect, hold still', samples.length / SCAN_FRAMES);
      return samples.length >= SCAN_FRAMES;
    }

    function loop() {
      if (session.cancelled) return;
      let done = false;
      if (video.readyState >= 2 && video.videoWidth && video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime;
        try { done = handleFrame(); } catch { /* skip frame */ }
      }
      if (done) { finish(samples); return; }
      session.raf = requestAnimationFrame(loop);
    }
    session.raf = requestAnimationFrame(loop);
  }

  function finish(samples) {
    stopScan();
    state.scanned   = summariseScan(samples, state.heightCm);
    state.lengths   = { ...state.scanned };
    state.scannedAt = new Date().toISOString();
    state.dirty     = true;
    renderPage();
    showToast('Scan complete. Check the lengths, then save.');
    root.querySelector('#b-figure').scrollIntoView({ behavior: 'smooth', block: 'center' });
  }

  return { open, close: stopScan, showSpine };
}
