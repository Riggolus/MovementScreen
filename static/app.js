'use strict';

import {
  PoseLandmarker,
  DrawingUtils,
} from '/static/mediapipe/vision_bundle.mjs';

import { computeJointAngles, LM } from './analysis/joint_angles.js';
import { toSquare } from './analysis/geometry.js';
import { createAggregator, createGaitAggregator } from './analysis/aggregator.js';
import { acceptFrame, acceptFrameGait } from './analysis/screens.js';
import { getPoseModel, setPoseModel, loadLandmarker } from './pose/models.js';
import { compareModels } from './pose/compare_models.js';
import {
  getThresholds,
  saveThresholdOverrides,
  clearThresholdOverride,
  DEFAULT_THRESHOLDS,
  THRESHOLD_DESCRIPTIONS,
} from './analysis/thresholds.js';
import {
  saveAssessment,
  getAssessments,
  getAssessment,
  deleteAssessment,
} from './db/local_db.js';
import { computeGlobalSummary } from './analysis/movement_summary.js';
import { getBody, createBodyScale, leanAllowance } from './analysis/body_measurements.js';
import { createBodyView } from './body/body_view.js';

// ── MediaPipe ────────────────────────────────────────────
let poseLandmarker = null;
let drawingUtils   = null;
let animFrameId    = null;
let activePoseModel = 'full';

/**
 * Load the tracking model for a screen. Gait always uses the standard model:
 * step detection needs the higher frame rate.
 */
async function initPoseLandmarker(screen = null) {
  const wanted = screen === 'gait' ? 'full' : getPoseModel();
  try {
    poseLandmarker  = await loadLandmarker(wanted);
    activePoseModel = wanted;
  } catch (err) {
    if (wanted === 'full') throw err;
    showToast('High accuracy tracking could not load. Using standard.', 'error');
    poseLandmarker  = await loadLandmarker('full');
    activePoseModel = 'full';
  }
}
initPoseLandmarker().catch(() => {});

// ── App state ─────────────────────────────────────────────
let currentScreen      = 'squat';
let currentSide        = 'left';
let currentAngle       = 'anterior';
let currentLateralSide = 'left'; // which leg is closest to the camera in lateral view
let facingMode     = /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent) ? 'user' : 'environment';
let mediaStream    = null;
let isRecording        = false;
let isPositioning      = false;
let positionGoodFrames = 0;
let positionGoodSince  = 0;
const POSITION_HOLD_MS   = 1500;

// Auto-stop: if body fills >92% of frame for 20 consecutive frames after
// at least 60 recording frames (~2 s), the patient walked toward the camera.
let recordingFrameCount = 0;
let walkTowardFrames    = 0;
const WALK_TOWARD_THRESHOLD = 0.92;
const WALK_TOWARD_FRAMES    = 20;
const MIN_FRAMES_BEFORE_AUTOSTOP = 60;

let aggregator     = null;
let timerInterval  = null;

// ── Depth snapshot (best-depth frame for findings illustration) ────────────
let bestDepthSnapshot     = null;  // { dataUrl, lms }
let bestDepthRatioSeen    = 0;

// ── Landmark smoothing (EMA, alpha=0.35 at 30 fps — lower = smoother but more lag)
// Scaled by elapsed time so slower devices and models get the same smoothing.
const SMOOTH_ALPHA = 0.35;
const smoothAlpha  = dtMs => 1 - Math.pow(1 - SMOOTH_ALPHA, dtMs / (1000 / 30));
let smoothedLms = null;
let smoothedAt  = 0;

// ── Saved body measurements (null when the user has none) ──────────────────
let bodyLengths    = null;
let bodyScale      = null;
let bodyFramesUsed = 0;
let secondsElapsed = 0;

// ── 3D capture state ──────────────────────────────────────
let is3D           = false;
let phase3DIndex   = 0;
const PHASES_3D    = [
  { angle: 'anterior',  lateralSide: null,    label: 'Anterior',    turnMsg: 'Now turn 90° — right side toward camera' },
  { angle: 'lateral',   lateralSide: 'right', label: 'Lateral (R)', turnMsg: 'Now turn 90° — left side toward camera' },
  { angle: 'lateral',   lateralSide: 'left',  label: 'Lateral (L)', turnMsg: null },
];
let aggregators3D  = []; // { aggregator, phase } for completed phases
let phase3DFrames  = 0;
const MIN_3D_PHASE_FRAMES = 20;

// ── DOM refs ─────────────────────────────────────────────
const views = {
  setup:      document.getElementById('view-setup'),
  recording:  document.getElementById('view-recording'),
  processing: document.getElementById('view-processing'),
  results:    document.getElementById('view-results'),
  history:    document.getElementById('view-history'),
  summary:    document.getElementById('view-summary'),
  admin:      document.getElementById('view-admin'),
  report:     document.getElementById('view-report'),
  settings:   document.getElementById('view-settings'),
  body:       document.getElementById('view-body'),
  error:      document.getElementById('view-error'),
};
const obOverlay = document.getElementById('onboarding-overlay');
const preview        = document.getElementById('preview');
const skeletonCanvas = document.getElementById('skeleton-canvas');
const skeletonCtx    = skeletonCanvas.getContext('2d');
const timerEl        = document.getElementById('timer');
const lungeOptions        = document.getElementById('lunge-options');
const lateralSideOptions  = document.getElementById('lateral-side-options');
const setupOptions        = document.getElementById('setup-options');
const poseStatus     = document.getElementById('pose-status');
const headerNav      = document.getElementById('header-nav');
const nextAngleBtn   = document.getElementById('next-angle-btn');
const phaseIndicator = document.getElementById('phase-indicator');
const phaseDots      = document.getElementById('phase-dots');
const phaseLabel     = document.getElementById('phase-label');
const debugOverlay   = document.getElementById('debug-overlay');

// ── View helpers ─────────────────────────────────────────
function showView(name) {
  if (name !== 'body') bodyView.close(); // releases the camera if a scan is running
  Object.values(views).forEach(v => v.classList.remove('active'));
  views[name].classList.add('active');
}

function updateHeader() {
  headerNav.innerHTML = `
    <button class="nav-btn" id="nav-home-btn">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/></svg>
      <span>Home</span>
    </button>
    <button class="nav-btn" id="nav-progress-btn">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>
      <span>Progress</span>
    </button>
    <button class="nav-btn" id="nav-body-btn" aria-label="Body measurements">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="4" r="2"/><path d="M12 6v8"/><path d="M5 9h14"/><path d="M12 14l-4 7"/><path d="M12 14l4 7"/></svg>
      <span>Body</span>
    </button>
    <button class="nav-btn" id="nav-settings-btn">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.68a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
      <span>Settings</span>
    </button>
  `;
  document.getElementById('nav-home-btn').addEventListener('click', () => showView('setup'));
  document.getElementById('nav-progress-btn').addEventListener('click', loadHistory);
  document.getElementById('nav-body-btn').addEventListener('click', () => { bodyView.open(); showView('body'); });
  document.getElementById('nav-settings-btn').addEventListener('click', () => loadSettings('profile'));
}

// ── Assessment instructions ───────────────────────────────
const SCREEN_INSTRUCTIONS = {
  squat: {
    title: 'Bodyweight Squat',
    desc: 'Stand with feet shoulder-width apart, toes slightly turned out. Push your hips back and bend your knees to lower as far as comfortable, keeping your heels flat throughout.',
    cues: [
      'Feet shoulder-width apart, toes 15–30° outward',
      'Keep heels flat — do not let them rise',
      'Drive knees out in line with your toes',
      'Lower until thighs are parallel (or as deep as comfortable)',
      'Perform 3–5 slow, controlled reps',
    ],
    camera: 'Set the camera at hip height (~90–100 cm). Anterior view: best for knee valgus and trunk shift. Lateral view: best for ankle mobility and trunk lean.',
  },
  lunge: {
    title: 'Split Squat',
    desc: (side) => `Stand in a staggered stance with your <strong>${side}</strong> foot forward. Lower straight down by bending both knees, keeping your front shin as vertical as possible and your torso upright. Do not step — both feet stay planted throughout.`,
    cues: (side) => [
      `${side.charAt(0).toUpperCase() + side.slice(1)} foot forward, rear foot back — feet stay planted`,
      'Lower straight down — do not step or lunge forward',
      'Keep your front shin vertical — knee tracking over ankle',
      'Rear knee lowers toward (not onto) the floor',
      'Keep your torso upright — avoid leaning forward',
      'Push back to start and perform 3–5 controlled reps',
    ],
    camera: 'Set the camera at hip height (~90–100 cm). Stand 1.5–2 m away so your full body stays in frame at the bottom. Anterior view: best for knee tracking and trunk shift. Lateral view: best for ankle mobility and trunk lean.',
  },
  overhead: {
    title: 'Overhead Reach',
    desc: 'Stand tall and raise both arms directly overhead as high as possible. Keep your core braced and avoid arching your lower back or flaring your ribs. Lower with control and repeat.',
    cues: [
      'Stand with feet hip-width apart, arms at your sides',
      'Raise both arms simultaneously — reach as high as possible',
      'Keep your lower back neutral — do not arch or flare your ribs',
      'Aim to get arms fully vertical, inline with your ears',
      'Perform 3–5 slow, controlled reps',
    ],
    camera: 'Set the camera at chest height (~120 cm) so your raised arms stay fully in frame. Anterior view: captures shoulder asymmetry. Lateral view: captures trunk extension and rib flare.',
  },
  gait: {
    title: 'Gait Analysis',
    desc: (side) => `Stand at one end of the frame with your <strong>${side}</strong> leg nearest the camera. Walk at your normal pace past the camera and stop on the other side.`,
    cues: (side) => [
      `Face the direction you will walk — ${side} side toward the camera`,
      'Walk at your everyday pace — not slower or faster than usual',
      'Take 4–6 steps past the camera',
      'Let your arms swing naturally — no hands in pockets',
      'Press Stop after you have finished walking past',
    ],
    camera: 'Lateral view only. Near leg is analysed — far-leg data is excluded.',
  },
};

function renderInstructions(screen, side) {
  const card  = document.getElementById('instructions-card');
  const instr = SCREEN_INSTRUCTIONS[screen];
  if (!instr) { card.innerHTML = ''; return; }

  const desc = typeof instr.desc === 'function' ? instr.desc(side) : instr.desc;
  const cues = typeof instr.cues === 'function' ? instr.cues(side) : instr.cues;

  card.innerHTML = `
    <h3 class="instructions-title">${instr.title}</h3>
    <p class="instructions-desc">${desc}</p>
    <ul class="instructions-cues">${cues.map(c => `<li>${c}</li>`).join('')}</ul>
    <p class="instructions-camera">📐 ${instr.camera}</p>
  `;
}

// ── Screen / angle / side selectors ──────────────────────
const angleOptionGroup = document.getElementById('angle-option-group');

document.querySelectorAll('.screen-row').forEach(btn => {
  btn.addEventListener('click', () => {
    const isActive = btn.classList.contains('active');

    // Collapse everything
    document.querySelectorAll('.screen-row').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.screen-item').forEach(item => item.classList.remove('active'));
    setupOptions.classList.remove('open');

    if (isActive) return; // toggled closed — done

    // Expand the clicked item
    btn.classList.add('active');
    const item = btn.closest('.screen-item');
    item.classList.add('active');
    item.appendChild(setupOptions); // move panel inline under this row

    currentScreen = btn.dataset.screen;

    const isGait = currentScreen === 'gait';
    is3D = false;
    if (isGait) {
      currentAngle = 'lateral';
      // Reset angle buttons to lateral for gait
      document.querySelectorAll('.angle-btn').forEach(b => b.classList.toggle('active', b.dataset.angle === 'lateral'));
    } else if (currentAngle === '3d') {
      // Was on 3D — reset to anterior since 3D was cleared
      currentAngle = 'anterior';
      document.querySelectorAll('.angle-btn').forEach(b => b.classList.toggle('active', b.dataset.angle === 'anterior'));
    }

    if (angleOptionGroup) angleOptionGroup.classList.toggle('hidden', isGait);
    document.querySelectorAll('.angle-btn-3d').forEach(b => b.classList.toggle('hidden', isGait));
    lungeOptions.classList.toggle('hidden', currentScreen !== 'lunge');
    lateralSideOptions.classList.toggle('hidden', isGait || is3D || currentAngle !== 'lateral');

    renderInstructions(currentScreen, currentLateralSide);

    // Expand after the element is in its new DOM position
    requestAnimationFrame(() => requestAnimationFrame(() => setupOptions.classList.add('open')));
  });
});

document.querySelectorAll('.angle-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.angle-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentAngle = btn.dataset.angle;
    is3D = currentAngle === '3d';
    // For 3D, the first phase starts at anterior — hide lateral side picker
    lateralSideOptions.classList.toggle('hidden', is3D || currentAngle !== 'lateral');
    lungeOptions.classList.toggle('hidden', currentScreen !== 'lunge');
  });
});

document.querySelectorAll('.lunge-options .toggle-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.lunge-options .toggle-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentSide = btn.dataset.side;
    renderInstructions(currentScreen, currentSide);
  });
});

document.querySelectorAll('.lateral-side-options .toggle-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.lateral-side-options .toggle-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentLateralSide = btn.dataset.side;
  });
});

// Instructions render only when an assessment is selected (no pre-selection on load)

// ── Position check ────────────────────────────────────────
// Key landmark indices needed per camera angle
const FRONTAL_KEY_LMS = [
  LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER,
  LM.LEFT_HIP,      LM.RIGHT_HIP,
  LM.LEFT_KNEE,     LM.RIGHT_KNEE,
  LM.LEFT_ANKLE,    LM.RIGHT_ANKLE,
];

/**
 * Check whether the person is optimally positioned in frame.
 * Returns null when position is good, or a guidance string otherwise.
 */
function checkPosition(lms) {
  const isLateral = currentAngle === 'lateral';

  // Determine which landmarks must be visible
  const required = isLateral
    ? (currentLateralSide === 'right'
        ? [LM.RIGHT_SHOULDER, LM.RIGHT_HIP, LM.RIGHT_KNEE, LM.RIGHT_ANKLE]
        : [LM.LEFT_SHOULDER,  LM.LEFT_HIP,  LM.LEFT_KNEE,  LM.LEFT_ANKLE])
    : FRONTAL_KEY_LMS;

  if (!required.every(i => lms[i].visibility > 0.5)) return 'Step fully into frame';

  // Body height as a fraction of frame height (shoulder top → ankle bottom)
  const shoulderYs = [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER]
    .filter(i => lms[i].visibility > 0.5).map(i => lms[i].y);
  const ankleYs = [LM.LEFT_ANKLE, LM.RIGHT_ANKLE]
    .filter(i => lms[i].visibility > 0.5).map(i => lms[i].y);
  if (!shoulderYs.length || !ankleYs.length) return 'Step fully into frame';

  const bodyH = Math.max(...ankleYs) - Math.min(...shoulderYs);
  if (bodyH < 0.50) return 'Move closer';
  if (bodyH > 0.88) return 'Move further away';

  // Horizontal centering (frontal views only)
  if (!isLateral) {
    const visShoulders = [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER].filter(i => lms[i].visibility > 0.5);
    const midX = visShoulders.reduce((s, i) => s + lms[i].x, 0) / visShoulders.length;
    if (midX < 0.35) return 'Step to the right';
    if (midX > 0.65) return 'Step to the left';
  }

  return null; // good
}

// ── Recording ─────────────────────────────────────────────
document.getElementById('start-btn').addEventListener('click', startRecording);

async function startRecording() {
  const startBtn = document.getElementById('start-btn');
  if (startBtn.disabled) return;
  startBtn.disabled = true; // a first high accuracy load can take a while
  const slowLoad = setTimeout(() => showToast('Loading body tracking…'), 600);
  await initPoseLandmarker(currentScreen).catch(() => {});
  clearTimeout(slowLoad);
  startBtn.disabled = false;
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
  } catch {
    try { mediaStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false }); }
    catch { showError('Camera access denied. Please allow camera permission and reload.'); return; }
  }

  preview.srcObject = mediaStream;
  showView('recording');

  const mirrored = facingMode === 'user';
  preview.style.transform        = mirrored ? 'scaleX(-1)' : '';
  skeletonCanvas.style.transform = mirrored ? 'scaleX(-1)' : '';

  const SCREEN_NAMES = { squat: 'Bodyweight Squat', lunge: 'Split Squat', overhead: 'Overhead Reach', gait: 'Gait Analysis' };

  // Initialise 3D or single-angle mode
  if (is3D) {
    phase3DIndex  = 0;
    aggregators3D = [];
    phase3DFrames = 0;
    // Set angle/side to match first phase
    currentAngle       = PHASES_3D[0].angle;
    currentLateralSide = PHASES_3D[0].lateralSide ?? currentLateralSide;
    aggregator = createAggregator(SCREEN_NAMES[currentScreen] || currentScreen);
    updatePhaseIndicator();
  } else {
    aggregator = currentScreen === 'gait'
      ? createGaitAggregator(SCREEN_NAMES[currentScreen])
      : createAggregator(SCREEN_NAMES[currentScreen] || currentScreen);
  }

  bodyLengths    = currentScreen === 'gait' ? null : getBody()?.lengths ?? null;
  bodyScale      = bodyLengths ? createBodyScale(bodyLengths) : null;
  bodyFramesUsed = 0;

  isPositioning = true;
  positionGoodFrames = 0;
  setPositionOverlay('Waiting for pose…', 0);

  if (poseLandmarker) {
    drawingUtils = new DrawingUtils(skeletonCtx);
    startSkeletonLoop();
  }
}

function getBodyH(lms) {
  const shoulderYs = [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER]
    .filter(i => lms[i].visibility > 0.5).map(i => lms[i].y);
  const ankleYs = [LM.LEFT_ANKLE, LM.RIGHT_ANKLE]
    .filter(i => lms[i].visibility > 0.5).map(i => lms[i].y);
  if (!shoulderYs.length || !ankleYs.length) return 0;
  return Math.max(...ankleYs) - Math.min(...shoulderYs);
}

function beginRecording() {
  isPositioning = false;
  recordingFrameCount = 0;
  walkTowardFrames = 0;
  phase3DFrames = 0;
  debugCapturedFrames = 0;
  debugDepthFrames = 0;
  bestDepthSnapshot  = null;
  bestDepthRatioSeen = 0;
  smoothedLms        = null;
  document.getElementById('position-overlay').classList.add('hidden');
  nextAngleBtn.classList.add('hidden'); // hidden until minimum frames collected
  if (getShowAngleOverlay()) debugOverlay.classList.remove('hidden');
  isRecording = true;
  startTimer();
}

document.getElementById('position-skip-btn').addEventListener('click', beginRecording);

// ── 3D phase helpers ──────────────────────────────────────

function updatePhaseIndicator() {
  if (!is3D) { phaseIndicator.classList.add('hidden'); return; }
  phaseIndicator.classList.remove('hidden');
  phaseLabel.textContent = PHASES_3D[phase3DIndex].label;
  phaseDots.innerHTML = PHASES_3D.map((_, i) =>
    `<span class="phase-dot ${i < phase3DIndex ? 'done' : i === phase3DIndex ? 'active' : ''}"></span>`
  ).join('');
}

function nextAngle() {
  // Save the completed phase aggregator
  aggregators3D.push({ aggregator, phase: PHASES_3D[phase3DIndex] });

  const isLastPhase = phase3DIndex >= PHASES_3D.length - 1;
  if (isLastPhase) {
    // Finalize all phases
    stopTimer();
    stopSkeletonLoop();
    isRecording = false;
    mediaStream?.getTracks().forEach(t => t.stop());
    nextAngleBtn.classList.add('hidden');
    phaseIndicator.classList.add('hidden');
    debugOverlay.classList.add('hidden');
    showView('processing');
    analyseLocally();
    return;
  }

  // Advance to next phase
  phase3DIndex++;
  const phase = PHASES_3D[phase3DIndex];
  currentAngle       = phase.angle;
  currentLateralSide = phase.lateralSide ?? currentLateralSide;

  // Create aggregator for new phase
  const SCREEN_NAMES = { squat: 'Bodyweight Squat', lunge: 'Split Squat', overhead: 'Overhead Reach' };
  aggregator = createAggregator(SCREEN_NAMES[currentScreen] || currentScreen);

  bodyScale?.reset();

  // Transition: stop recording, restart positioning for new angle
  isRecording    = false;
  isPositioning  = true;
  positionGoodFrames = 0;
  phase3DFrames  = 0;
  nextAngleBtn.classList.add('hidden');
  updatePhaseIndicator();

  // Show turn instruction in overlay
  const prevPhase = PHASES_3D[phase3DIndex - 1];
  setPositionOverlay(`✓ ${prevPhase.label} done — ${phase.turnMsg}`, 0);
}

nextAngleBtn.addEventListener('click', nextAngle);

function setPositionOverlay(msg, progress) {
  document.getElementById('position-overlay').classList.remove('hidden');
  document.getElementById('position-message').textContent = msg;
  document.getElementById('position-bar').style.width = `${Math.round(progress * 100)}%`;
  document.getElementById('position-hint').style.opacity = progress > 0 ? '1' : '0';
}

// ── Debug overlay ─────────────────────────────────────────
let debugCapturedFrames = 0;
let debugDepthFrames    = 0;

function row(label, value, cls = '') {
  return `<div class="dbg-row"><span class="dbg-label">${label}</span><span class="dbg-val ${cls}">${value}</span></div>`;
}

function updateDebugOverlay(angles, depthRatio, atDepth, capturedFrames, depthFrameCount) {
  if (!getShowAngleOverlay()) return;
  const fmt = v => (v == null ? '—' : v.toFixed(3));
  const fmtDeg = v => (v == null ? '—' : v.toFixed(1) + '°');

  const lv = angles.leftKneeFrontalAngle;
  const rv = angles.rightKneeFrontalAngle;
  const lCls = lv == null ? '' : lv > 0.10 ? 'bad' : lv > 0.04 ? 'warn' : '';
  const rCls = rv == null ? '' : rv > 0.10 ? 'bad' : rv > 0.04 ? 'warn' : '';

  const depthCls = atDepth ? 'capturing' : depthRatio >= 0.60 ? 'warn' : '';

  debugOverlay.innerHTML =
    row('depth ratio', fmt(depthRatio) + (atDepth ? ' ●' : ' ○'), depthCls) +
    row('captured', `${capturedFrames} (${depthFrameCount}@depth)`) +
    '<hr class="dbg-sep">' +
    row('L valgus', fmt(lv), lCls) +
    row('R valgus', fmt(rv), rCls) +
    '<hr class="dbg-sep">' +
    row('trunk lean', fmtDeg(angles.trunkLeanDegrees)) +
    row('lat shift', fmt(angles.lateralTrunkShift)) +
    row('pelvic tilt', fmtDeg(angles.pelvicTiltDegrees));
}

// ── Depth snapshot capture ─────────────────────────────────────────────────
const SNAP_W = 360;

/**
 * Composite the current video frame onto a small canvas and return
 * { dataUrl, lms } for use as a finding illustration.
 * lms: array of {x,y} normalised coords (0–1) matching the 33 landmarks.
 */
function captureDepthSnapshot(lms) {
  try {
    if (!preview.videoWidth) return null;
    const ratio  = preview.videoHeight / preview.videoWidth;
    const snapH  = Math.round(SNAP_W * ratio);
    const c      = document.createElement('canvas');
    c.width = SNAP_W; c.height = snapH;
    const ctx    = c.getContext('2d');
    // Mirror if needed (match displayed orientation)
    if (mirrored) { ctx.translate(SNAP_W, 0); ctx.scale(-1, 1); }
    ctx.drawImage(preview, 0, 0, SNAP_W, snapH);
    if (mirrored) ctx.setTransform(1, 0, 0, 1, 0, 0);
    return { dataUrl: c.toDataURL('image/jpeg', 0.72), lms: lms.map(l => ({ x: l.x, y: l.y })) };
  } catch { return null; }
}

// ── Finding → landmark index map ───────────────────────────────────────────
// Maps substring of a finding name to the LM indices that should be highlighted.
// Checked in order; first match wins.
const FINDING_LM_MAP = [
  { match: 'Left Knee',             indices: [LM.LEFT_KNEE] },
  { match: 'Right Knee',            indices: [LM.RIGHT_KNEE] },
  { match: 'Left Foot',             indices: [LM.LEFT_ANKLE, LM.LEFT_HEEL] },
  { match: 'Right Foot',            indices: [LM.RIGHT_ANKLE, LM.RIGHT_HEEL] },
  { match: 'Left Heel',             indices: [LM.LEFT_HEEL, LM.LEFT_ANKLE] },
  { match: 'Right Heel',            indices: [LM.RIGHT_HEEL, LM.RIGHT_ANKLE] },
  { match: 'Left Restricted',       indices: [LM.LEFT_ANKLE] },
  { match: 'Right Restricted',      indices: [LM.RIGHT_ANKLE] },
  { match: 'Pelvic Tilt',           indices: [LM.LEFT_HIP, LM.RIGHT_HIP] },
  { match: 'Hip Lateral Shift',     indices: [LM.LEFT_HIP, LM.RIGHT_HIP] },
  { match: 'Shoulder Tilt',         indices: [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER] },
  { match: 'Lateral Trunk Flexion', indices: [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_HIP, LM.RIGHT_HIP] },
  { match: 'Trunk Lean',            indices: [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER] },
  { match: 'Head Forward',          indices: [LM.LEFT_EAR, LM.RIGHT_EAR] },
  { match: 'Upper Trunk',           indices: [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER] },
  { match: 'Spinal',                indices: [LM.LEFT_HIP, LM.RIGHT_HIP, LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER] },
  { match: 'Left Shoulder',         indices: [LM.LEFT_SHOULDER, LM.LEFT_ELBOW] },
  { match: 'Right Shoulder',        indices: [LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW] },
];

function getFindingLmIndices(findingName) {
  for (const { match, indices } of FINDING_LM_MAP) {
    if (findingName.includes(match)) return indices;
  }
  return null;
}

/**
 * After renderResults() sets innerHTML, call this to draw annotated thumbnails
 * on all .finding-snap canvas elements.
 */
function paintFindingSnapshots(snapshot) {
  if (!snapshot) return;
  const canvases = views.results.querySelectorAll('.finding-snap');
  if (!canvases.length) return;

  const img = new Image();
  img.onload = () => {
    for (const canvas of canvases) {
      const indicesRaw = canvas.dataset.lmIndices;
      if (!indicesRaw) continue;
      const indices = indicesRaw.split(',').map(Number);

      // Compute bounding box of target landmarks (normalised)
      const points = indices
        .filter(i => i < snapshot.lms.length)
        .map(i => snapshot.lms[i]);
      if (!points.length) continue;

      const xs   = points.map(p => p.x);
      const ys   = points.map(p => p.y);
      let cx = xs.reduce((a, b) => a + b) / xs.length;
      let cy = ys.reduce((a, b) => a + b) / ys.length;

      // Zoom: show a region that's 40% of image height centred on the target
      const zoom     = 0.40;
      const iw       = img.naturalWidth;
      const ih       = img.naturalHeight;
      const cropH    = ih * zoom;
      const cropW    = cropH; // square crop
      let srcX = cx * iw - cropW / 2;
      let srcY = cy * ih - cropH / 2;
      // Clamp to image bounds
      srcX = Math.max(0, Math.min(iw - cropW, srcX));
      srcY = Math.max(0, Math.min(ih - cropH, srcY));

      const cw = canvas.width;
      const ch = canvas.height;
      const ctx = canvas.getContext('2d');
      ctx.clearRect(0, 0, cw, ch);

      // Draw cropped image
      ctx.drawImage(img, srcX, srcY, cropW, cropH, 0, 0, cw, ch);

      // Scale landmark coords to canvas space
      const scaleX = cw / cropW;
      const scaleY = ch / cropH;

      // Draw glowing highlight circles for each landmark
      const sevColor = canvas.dataset.sevColor || '#f59e0b';
      for (const i of indices) {
        if (i >= snapshot.lms.length) continue;
        const lm = snapshot.lms[i];
        const px = (lm.x * iw - srcX) * scaleX;
        const py = (lm.y * ih - srcY) * scaleY;
        const r  = cw * 0.15; // circle radius ~15% of canvas width

        // Outer glow
        ctx.beginPath();
        ctx.arc(px, py, r, 0, Math.PI * 2);
        ctx.strokeStyle = sevColor;
        ctx.lineWidth   = 3;
        ctx.globalAlpha = 0.35;
        ctx.stroke();

        // Inner solid ring
        ctx.beginPath();
        ctx.arc(px, py, r * 0.65, 0, Math.PI * 2);
        ctx.strokeStyle = sevColor;
        ctx.lineWidth   = 2.5;
        ctx.globalAlpha = 0.90;
        ctx.stroke();

        ctx.globalAlpha = 1;
      }

      // Subtle rounded-rect vignette border
      ctx.strokeStyle = sevColor;
      ctx.lineWidth   = 3;
      ctx.globalAlpha = 0.5;
      roundRect(ctx, 1.5, 1.5, cw - 3, ch - 3, 8);
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
  };
  img.src = snapshot.dataUrl;
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

// ── Skeleton loop ─────────────────────────────────────────
function startSkeletonLoop() {
  let lastTs = -1;
  function loop() {
    if (!poseLandmarker) return;
    const { offsetWidth: w, offsetHeight: h } = skeletonCanvas;
    if (skeletonCanvas.width !== w || skeletonCanvas.height !== h) {
      skeletonCanvas.width = w; skeletonCanvas.height = h;
    }
    skeletonCtx.clearRect(0, 0, w, h);
    const now = performance.now();
    if (now !== lastTs && preview.readyState >= 2) {
      lastTs = now;
      try {
        const result = poseLandmarker.detectForVideo(preview, now);
        if (result.landmarks?.length > 0) {
          const rawLms = result.landmarks[0];
          // EMA smoothing — blends current frame toward previous to reduce jitter
          if (!smoothedLms) {
            smoothedLms = rawLms.map(l => ({ ...l }));
          } else {
            const alpha = smoothAlpha(now - smoothedAt);
            for (let i = 0; i < rawLms.length; i++) {
              smoothedLms[i].x = alpha * rawLms[i].x + (1 - alpha) * smoothedLms[i].x;
              smoothedLms[i].y = alpha * rawLms[i].y + (1 - alpha) * smoothedLms[i].y;
              smoothedLms[i].z = alpha * rawLms[i].z + (1 - alpha) * smoothedLms[i].z;
              smoothedLms[i].visibility = rawLms[i].visibility; // keep raw visibility (not smoothed)
            }
          }
          smoothedAt = now;
          const lms = smoothedLms;
          // All angles and distances use `square`; `lms` is only for drawing and framing
          const square  = toSquare(lms, preview.videoWidth / preview.videoHeight);
          const bodyFit = bodyScale?.update(square, 1, currentAngle === 'lateral' ? currentLateralSide : null);

          // Skeleton colour: green when position is good, indigo otherwise
          const skelColor = (isPositioning && positionGoodFrames > 0)
            ? 'rgba(16,185,129,.85)' : 'rgba(99,102,241,.85)';
          drawingUtils.drawConnectors(lms, PoseLandmarker.POSE_CONNECTIONS, {
            color: skelColor, lineWidth: 2.5,
          });
          drawingUtils.drawLandmarks(lms, {
            color: '#ffffff', fillColor: isPositioning && positionGoodFrames > 0
              ? 'rgba(16,185,129,.7)' : 'rgba(99,102,241,.7)',
            lineWidth: 1, radius: 4,
          });

          poseStatus.textContent = 'Pose detected';
          poseStatus.classList.add('detected');

          if (isPositioning) {
            const guidance = checkPosition(lms);
            if (guidance === null) {
              if (positionGoodFrames === 0) positionGoodSince = now;
              positionGoodFrames++;
              const pct = (now - positionGoodSince) / POSITION_HOLD_MS;
              setPositionOverlay('Perfect — hold still', Math.min(pct, 1));
              if (pct >= 1) beginRecording();
            } else {
              positionGoodFrames = 0;
              setPositionOverlay(guidance, 0);
            }
          } else if (isRecording && aggregator) {
            recordingFrameCount++;

            // Auto-stop: patient walked toward camera after exercise
            const bodyH = getBodyH(lms);
            if (recordingFrameCount > MIN_FRAMES_BEFORE_AUTOSTOP && bodyH > WALK_TOWARD_THRESHOLD) {
              walkTowardFrames++;
              if (walkTowardFrames >= WALK_TOWARD_FRAMES) {
                stopRecording();
                return;
              }
            } else {
              walkTowardFrames = 0;
            }

            if (currentScreen === 'gait') {
              const { inFrame, relAnkleY } = acceptFrameGait(square, currentLateralSide);
              if (inFrame) { aggregator.addFrame(computeJointAngles(square), relAnkleY); phase3DFrames++; }
            } else {
              const gate = acceptFrame(currentScreen, square, {
                angle: currentAngle, lateralSide: currentLateralSide, leadSide: currentSide,
              });
              const { depthRatio } = gate;
              let atDepth = gate.accepted;
              // Skip frames where a limb looks longer than it can be (tracking glitch)
              if (bodyFit && !bodyFit.plausible) atDepth = false;
              const angles = computeJointAngles(square, bodyFit?.body);
              if (atDepth) {
                if (bodyFit?.body) bodyFramesUsed++;
                aggregator.addFrame(angles, depthRatio); phase3DFrames++; debugCapturedFrames++; if (depthRatio >= 0.88) debugDepthFrames++;
                // Capture snapshot at the deepest frame seen so far
                if (depthRatio > bestDepthRatioSeen + 0.02) {
                  bestDepthRatioSeen = depthRatio;
                  bestDepthSnapshot  = captureDepthSnapshot(lms);
                }
              }
              if (recordingFrameCount % 4 === 0) updateDebugOverlay(angles, depthRatio, atDepth, debugCapturedFrames, debugDepthFrames);
            }

            // 3D mode: reveal Next/Finish button once minimum frames collected
            if (is3D && phase3DFrames >= MIN_3D_PHASE_FRAMES) {
              const isLastPhase = phase3DIndex >= PHASES_3D.length - 1;
              nextAngleBtn.textContent = isLastPhase ? 'Finish ✓' : 'Next →';
              nextAngleBtn.classList.remove('hidden');
            }
          }
        } else {
          poseStatus.textContent = 'Waiting for pose…';
          poseStatus.classList.remove('detected');
          if (isPositioning) {
            positionGoodFrames = 0;
            setPositionOverlay('Step fully into frame', 0);
          }
        }
      } catch { /* skip frame */ }
    }
    animFrameId = requestAnimationFrame(loop);
  }
  animFrameId = requestAnimationFrame(loop);
}

function stopSkeletonLoop() {
  if (animFrameId) { cancelAnimationFrame(animFrameId); animFrameId = null; }
  skeletonCtx.clearRect(0, 0, skeletonCanvas.width, skeletonCanvas.height);
}

document.getElementById('stop-btn').addEventListener('click', stopRecording);

function stopRecording() {
  stopTimer(); stopSkeletonLoop();
  isRecording = false;
  nextAngleBtn.classList.add('hidden');
  phaseIndicator.classList.add('hidden');
  debugOverlay.classList.add('hidden');
  // In 3D mode: save current phase aggregator then finalize all
  if (is3D && aggregator) {
    aggregators3D.push({ aggregator, phase: PHASES_3D[phase3DIndex] });
  }
  mediaStream?.getTracks().forEach(t => t.stop());
  showView('processing');
  analyseLocally();
}

document.getElementById('cancel-btn').addEventListener('click', () => {
  isPositioning = false; positionGoodFrames = 0;
  recordingFrameCount = 0; walkTowardFrames = 0;
  phase3DFrames = 0; aggregators3D = [];
  stopTimer(); stopSkeletonLoop();
  isRecording = false;
  nextAngleBtn.classList.add('hidden');
  phaseIndicator.classList.add('hidden');
  debugOverlay.classList.add('hidden');
  mediaStream?.getTracks().forEach(t => t.stop());
  showView('setup');
});

document.getElementById('flip-btn').addEventListener('click', async () => {
  facingMode = facingMode === 'environment' ? 'user' : 'environment';
  bodyScale?.reset();
  stopSkeletonLoop();
  mediaStream?.getTracks().forEach(t => t.stop());
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
    });
    preview.srcObject = mediaStream;
    const mirrored = facingMode === 'user';
    preview.style.transform        = mirrored ? 'scaleX(-1)' : '';
    skeletonCanvas.style.transform = mirrored ? 'scaleX(-1)' : '';
    if (poseLandmarker) startSkeletonLoop();
  } catch { /* keep current */ }
});

// ── Timer ─────────────────────────────────────────────────
function startTimer() {
  secondsElapsed = 0; updateTimerDisplay();
  timerInterval = setInterval(() => { secondsElapsed++; updateTimerDisplay(); }, 1000);
}
function stopTimer() { clearInterval(timerInterval); timerInterval = null; }
function updateTimerDisplay() {
  const m = Math.floor(secondsElapsed / 60), s = secondsElapsed % 60;
  timerEl.textContent = `${m}:${String(s).padStart(2, '0')}`;
}

// ── Local analysis + sync ─────────────────────────────────
function merge3DResults(phaseResults, screenType) {
  const GRADE_ORDER = { A: 0, B: 1, C: 2, D: 3, E: 4, F: 5 };
  const findings = [];
  let worstSeverity = 'A';
  let frameCount = 0;
  const stats = [];
  const SCREEN_NAMES = { squat: 'Bodyweight Squat', lunge: 'Split Squat', overhead: 'Overhead Reach' };

  for (const r of phaseResults) {
    frameCount += r.frame_count;
    for (const s of (r.stats ?? [])) stats.push(s);
    for (const f of (r.findings ?? [])) {
      findings.push({ ...f, name: `${f.name} · ${r._phaseLabel}` });
      if (GRADE_ORDER[f.severity] > GRADE_ORDER[worstSeverity]) worstSeverity = f.severity;
    }
  }

  return {
    screen_name:    SCREEN_NAMES[screenType] ?? screenType,
    screen_type:    screenType,
    camera_angle:   '3d',
    frame_count:    frameCount,
    worst_severity: worstSeverity,
    has_findings:   findings.length > 0,
    findings,
    stats,
    is_3d:          true,
    saved:          false,
  };
}

async function analyseLocally() {
  try {
    let result;
    const allowance = bodyLengths && currentScreen === 'squat' ? leanAllowance(bodyLengths) : 0;
    if (is3D && aggregators3D.length > 0) {
      // Finalize each phase and merge
      const results = aggregators3D.map(({ aggregator: agg, phase }) => {
        const lateralSide = phase.angle === 'lateral' ? phase.lateralSide : null;
        const r = agg.finalize(phase.angle, currentScreen, getThresholds(), lateralSide, allowance);
        r._phaseLabel = phase.label;
        return r;
      });
      result = merge3DResults(results, currentScreen);
    } else if (currentScreen === 'gait') {
      if (!aggregator) { showError('No recording data found. Please try again.'); return; }
      result = aggregator.finalize(currentLateralSide, getThresholds());
      if ((result.step_count ?? 0) < 2) result.depth_warning = true;
    } else {
      if (!aggregator) { showError('No recording data found. Please try again.'); return; }
      const lateralSide = (currentAngle === 'lateral' && currentScreen === 'squat') ? currentLateralSide : null;
      result = aggregator.finalize(currentAngle, currentScreen, getThresholds(), lateralSide, allowance);
      if (result.frame_count < 5) result.depth_warning = true;
    }

    // The lean allowance only affects side views
    result.body_measurements_used =
      bodyFramesUsed > 0 || (allowance > 0 && result.camera_angle !== 'anterior');

    result.pose_model = activePoseModel;

    // Attach depth snapshot for results illustration (not persisted)
    result.snapshot = bestDepthSnapshot;

    const record = {
      ...result,
      lead_side:   currentScreen === 'lunge' ? currentSide : null,
      recorded_at: new Date().toISOString(),
      synced:      false,
      server_id:   null,
      snapshot:    undefined, // exclude from IndexedDB record
    };

    const localId = await saveAssessment(record);
    result.recorded_at = record.recorded_at;
    result.saved = true;

    // Update reminder's last-assessment timestamp
    const rem = getReminderSettings();
    if (rem.enabled) saveReminderSettings({ ...rem, lastAssessmentAt: record.recorded_at });

    renderResults(applyDisabledFindings(result));
    showView('results');
    if (activePoseModel === 'heavy' && recordingFrameCount / Math.max(1, secondsElapsed) < 10) {
      showToast('High accuracy tracking is slow on this device. Standard may work better.');
    }

  } catch (err) {
    showError(err.message);
  }
}

// ── Results rendering ─────────────────────────────────────
const SEV_COLOR  = {
  A: 'var(--grade-a)', B: 'var(--grade-b)', C: 'var(--grade-c)',
  D: 'var(--grade-d)', E: 'var(--grade-e)', F: 'var(--grade-f)',
  // legacy keys kept for cached/old API responses
  none: 'var(--grade-a)', mild: 'var(--grade-c)', moderate: 'var(--grade-d)', severe: 'var(--grade-f)',
};
const SEV_LABEL  = {
  A: 'Pass', B: 'Minimal', C: 'Mild', D: 'Moderate', E: 'Significant', F: 'Severe',
  none: 'Pass', mild: 'Mild', moderate: 'Moderate', severe: 'Severe',
};
const SEV_EMOJI  = {
  A: 'A', B: 'B', C: 'C', D: 'D', E: 'E', F: 'F',
  none: 'A', mild: 'C', moderate: 'D', severe: 'F',
};
const ANGLE_LABEL = { anterior: 'Anterior', lateral: 'Lateral', '3d': 'Multi-View' };

function renderResults(data) {
  const sev = data.worst_severity, color = SEV_COLOR[sev];
  const summary = generateSummary(data);

  // ── Header ──────────────────────────────────────────────
  let html = `
    <div class="results-header">
      <div class="results-grade-ring" style="border-color:${color};color:${color}">${SEV_EMOJI[sev]}</div>
      <h1>${data.screen_name}</h1>
      <p class="results-meta">${data.screen_type === 'gait' && data.step_count != null ? `${data.step_count} step${data.step_count !== 1 ? 's' : ''} detected · ` : ''}${data.frame_count} frames · ${ANGLE_LABEL[data.camera_angle] ?? ''} view</p>
      <span class="overall-pill" style="background:${color}">${SEV_LABEL[sev]}</span>
      ${data.saved ? `<p class="saved-badge">✓ Saved to your history</p>` : ''}
    </div>
    <div class="results-body">
  `;

  // ── Depth warning ─────────────────────────────────────────
  if (data.depth_warning) {
    const warnMsg = data.screen_type === 'gait'
      ? 'Too few steps detected — walk further past the camera for accurate results.'
      : 'Too few frames captured at depth — try going lower or recording a longer set for accurate results.';
    html += `
      <div class="depth-warning">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>
        <span>${warnMsg}</span>
      </div>
    `;
  }

  // ── Summary ──────────────────────────────────────────────
  html += `
    <div class="results-summary-card">
      <p class="results-summary-text">${summary}</p>
    </div>
    ${data.body_measurements_used ? '<p class="body-used">Scored using your body measurements.</p>' : ''}
  `;

  // ── Findings ─────────────────────────────────────────────
  if (data.findings.length === 0) {
    html += `<div class="no-findings"><span class="no-findings-icon">✓</span><p>No compensations detected — great movement quality!</p></div>`;
  } else {
    // Build Left/Right pair map to detect side-to-side asymmetries
    const GRADE_ORD_LR = { A: 0, B: 1, C: 2, D: 3, E: 4, F: 5 };
    const sideMap = new Map(); // baseType → { left, right }
    for (const f of data.findings) {
      const isLeft  = f.name.startsWith('Left ');
      const isRight = f.name.startsWith('Right ');
      if (isLeft || isRight) {
        const base = f.name.replace(/^(Left|Right) /, '');
        if (!sideMap.has(base)) sideMap.set(base, {});
        sideMap.get(base)[isLeft ? 'left' : 'right'] = f;
      }
    }
    // Only flag as asymmetric when both sides are present and grades differ
    const asymTypes = new Set();
    for (const [base, pair] of sideMap) {
      if (pair.left && pair.right && pair.left.severity !== pair.right.severity) {
        asymTypes.add(base);
      }
    }

    html += `<h2 class="section-title">Findings &amp; Corrections</h2>`;
    for (const f of data.findings) {
      const c = SEV_COLOR[f.severity];
      const rec = getRecommendationInfo(f.name);
      const tipsHtml = rec
        ? `<ul class="finding-tips">${rec.tips.map(t => `<li>${t}</li>`).join('')}</ul>`
        : '';
      const whatHtml = rec
        ? `<p class="finding-what"><strong>What it means:</strong> ${rec.means}</p>`
        : '';

      // Side asymmetry badge: shown on the WORSE side only
      let asymHtml = '';
      const isLeft  = f.name.startsWith('Left ');
      const isRight = f.name.startsWith('Right ');
      if (isLeft || isRight) {
        const base = f.name.replace(/^(Left|Right) /, '');
        if (asymTypes.has(base)) {
          const pair    = sideMap.get(base);
          const thisSide  = isLeft ? 'left' : 'right';
          const otherSide = isLeft ? 'right' : 'left';
          const otherF    = pair[otherSide];
          if (otherF && GRADE_ORD_LR[f.severity] > GRADE_ORD_LR[otherF.severity]) {
            asymHtml = `<span class="side-asym-badge">
              <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
              Worse than ${otherSide} side (Grade ${otherF.severity})
            </span>`;
          }
        }
      }

      const lmIndices = data.snapshot ? getFindingLmIndices(f.name) : null;
      const snapHtml  = lmIndices
        ? `<canvas class="finding-snap" width="110" height="110"
             data-lm-indices="${lmIndices.join(',')}"
             data-sev-color="${c}"></canvas>`
        : '';

      html += `
        <div class="finding-card${isDisputed(f.name, data.recorded_at) ? ' is-disputed' : ''}" style="--border-color:${c}">
          <div class="finding-header">
            <span class="severity-badge" style="background:${c}">${SEV_LABEL[f.severity]}</span>
            <span class="finding-name">${f.name}</span>
            ${snapHtml}
          </div>
          <p class="finding-desc">${f.description}</p>
          ${asymHtml}
          ${whatHtml}
          ${tipsHtml}
          <div class="finding-footer">
            ${disputeBtnHtml(f.name, f.metric_value, data.recorded_at)}
          </div>
        </div>
      `;
    }
    const suggestion     = getAdaptiveSuggestion(data.findings.map(f => f.name));
    const suggFromMissed = getAdaptiveFromSuggestions(data.findings.map(f => f.name));
    html += adaptiveBannerHtml(suggestion);
    html += suggestionBannerHtml(suggFromMissed);
    html += missedFindingsPanelHtml(data.findings.map(f => f.name), data.recorded_at);
  }

  // ── Biomechanical Measurements (collapsible) ──────────────
  const NORMALIZED_FIELDS = new Set(['left_knee_frontal_angle', 'right_knee_frontal_angle', 'lateral_trunk_shift', 'head_forward_offset']);
  let statsHtml = '';
  if (data.stats.length > 0) {
    statsHtml += `<div class="stats-grid" style="margin-bottom:20px">`;
    for (const s of data.stats) {
      const unit = NORMALIZED_FIELDS.has(s.field) ? '' : '°';
      statsHtml += `
        <div class="stat-card">
          <div class="stat-name">${s.name}</div>
          <div class="stat-values">
            <div class="stat-item"><span class="stat-label">Min</span><span class="stat-value">${s.min}${unit}</span></div>
            <div class="stat-item main"><span class="stat-label">Mean</span><span class="stat-value">${s.mean}${unit}</span></div>
            <div class="stat-item"><span class="stat-label">Max</span><span class="stat-value">${s.max}${unit}</span></div>
          </div>
        </div>
      `;
    }
    statsHtml += `</div>`;
  }

  html += `
    <details class="bio-details">
      <summary class="bio-summary">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>
        Biomechanical Measurements
        <svg class="bio-chevron" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><polyline points="6 9 12 15 18 9"/></svg>
      </summary>
      <div class="bio-body">
        <p class="bio-intro">Raw joint angle data captured during the recording. Min/Mean/Max across all depth frames.</p>
        ${statsHtml}
        <div class="calib-section">
          <p class="calib-intro">
            Use your actual joint angles below to fine-tune detection thresholds for your body.
          </p>
          <div id="calibration-panel"></div>
        </div>
      </div>
    </details>
  `;

  // ── Actions ───────────────────────────────────────────────
  html += `
      <div class="results-actions">
        <button class="btn-primary" id="again-btn">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 .49-3.45"/></svg>
          Record Again
        </button>
        <button class="btn-primary" id="report-from-results-btn" style="background:var(--surface-2);color:var(--text);border:1px solid var(--border);box-shadow:none;">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/><polyline points="10 9 9 9 8 9"/></svg>
          View Report
        </button>
        <button class="btn-primary" id="history-from-results-btn" style="background:var(--surface-2);color:var(--text);border:1px solid var(--border);box-shadow:none;">History</button>
      </div>
    </div>
  `;

  views.results.innerHTML = html;
  views.results.scrollTop = 0;
  paintFindingSnapshots(data.snapshot);
  wireDisputeButtons(views.results, data.findings.map(f => f.name), () => {
    // Refresh adaptive banner
    const banner = document.getElementById('adaptive-banner');
    const sug = getAdaptiveSuggestion(data.findings.map(f => f.name));
    if (banner) {
      if (sug) {
        banner.querySelector('.adaptive-banner-text').innerHTML =
          `<strong>${sug.baseType}</strong> has been disputed ${sug.count} time${sug.count !== 1 ? 's' : ''} — this threshold may be too sensitive for you.`;
        banner.classList.remove('hidden');
      } else {
        banner.classList.add('hidden');
      }
    } else if (sug) {
      // Insert banner if one became visible due to this dispute
      const actionsDiv = views.results.querySelector('.results-actions');
      if (actionsDiv) {
        const el = document.createElement('div');
        el.innerHTML = adaptiveBannerHtml(sug);
        actionsDiv.before(el.firstElementChild);
        wireAdaptiveBtn(views.results);
      }
    }
  });
  wireAdaptiveBtn(views.results, () => renderCalibrationPanel(data));
  wireMissedPanel(views.results, data.findings.map(f => f.name), () => {
    const sb = document.getElementById('suggestion-banner');
    const sugg = getAdaptiveFromSuggestions(data.findings.map(f => f.name));
    if (sb) {
      if (sugg) {
        sb.querySelector('.adaptive-banner-text').innerHTML =
          `<strong>${sugg.baseType}</strong> flagged as missed ${sugg.count} time${sugg.count !== 1 ? 's' : ''} — threshold may be too strict.`;
        sb.classList.remove('hidden');
      } else {
        sb.classList.add('hidden');
      }
    }
  }, () => renderCalibrationPanel(data));
  document.getElementById('again-btn').addEventListener('click', resetApp);
  document.getElementById('report-from-results-btn').addEventListener('click', () => renderReport(data, 'results'));
  document.getElementById('history-from-results-btn').addEventListener('click', loadHistory);
  renderCalibrationPanel(data);
}

// ── History / Progress ────────────────────────────────────
const SCREEN_INITIAL = { squat: 'SQ', lunge: 'LU', overhead: 'OH', gait: 'GA' };
const SCREEN_COLORS = { squat: '#6366f1', lunge: '#8b5cf6', overhead: '#0ea5e9', gait: '#0d9488' };

// ── Global Movement Summary ───────────────────────────────

const TREND_ICON  = { improving: '↑', stable: '→', declining: '↓' };
const TREND_LABEL = { improving: 'Improving', stable: 'Stable', declining: 'Declining' };
const TREND_CLASS = { improving: 'trend-up', stable: 'trend-stable', declining: 'trend-down' };

const SEV_COLOR_VAR = {
  A: 'var(--grade-a)', B: 'var(--grade-b)', C: 'var(--grade-c)',
  D: 'var(--grade-d)', E: 'var(--grade-e)', F: 'var(--grade-f)',
};
const SEV_LABEL_S = {
  A: 'Pass', B: 'Minimal', C: 'Mild', D: 'Moderate', E: 'Significant', F: 'Severe',
};

async function loadSummary() {
  showView('summary');
  const el = views.summary;
  el.innerHTML = '<div class="summary-loading"><div class="spinner-ring"></div><p>Building summary…</p></div>';

  const assessments = await getAssessments(200);
  const summary = computeGlobalSummary(assessments);

  if (!summary) {
    el.innerHTML = `
      <div class="summary-empty">
        <div class="summary-empty-icon"><svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="3"/><path d="M8 12h8M8 8h5M8 16h3"/></svg></div>
        <h2>No assessments yet</h2>
        <p>Complete at least one assessment to see your movement summary.</p>
        <button class="btn-primary" style="margin-top:20px" onclick="showView('setup')">Start Assessment</button>
      </div>`;
    return;
  }

  const fromDate = summary.dateRange.from.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
  const toDate   = summary.dateRange.to.toLocaleDateString('en-US',   { month: 'short', day: 'numeric', year: 'numeric' });
  const sameDay  = fromDate === toDate;

  const overallTrendIcon  = summary.overallTrend ? TREND_ICON[summary.overallTrend]  : '';
  const overallTrendClass = summary.overallTrend ? TREND_CLASS[summary.overallTrend] : '';
  const overallTrendLabel = summary.overallTrend ? TREND_LABEL[summary.overallTrend] : '';

  // ── Chain cards ──
  const chainCards = summary.chains.map(chain => {
    const isPassing = chain.grade === 'A';
    const gradeColor = SEV_COLOR_VAR[chain.grade];
    const trendHtml = chain.trend
      ? `<span class="chain-trend ${TREND_CLASS[chain.trend]}">${TREND_ICON[chain.trend]} ${TREND_LABEL[chain.trend]}</span>`
      : '';
    const confirmedHtml = chain.confirmedIn.length
      ? `<div class="chain-confirmed">Confirmed in: ${chain.confirmedIn.map(s => `<span class="chain-tag">${s}</span>`).join('')}</div>`
      : '';
    const correctionsHtml = !isPassing
      ? `<div class="chain-corrections">
           <p class="chain-corrections-label">Recommended focus</p>
           <ul>${chain.corrections.map(c => `<li>${c}</li>`).join('')}</ul>
         </div>`
      : '';

    return `
      <div class="chain-card ${isPassing ? 'chain-passing' : ''}">
        <div class="chain-header">
          <span class="chain-icon">${chain.icon}</span>
          <div class="chain-title-group">
            <span class="chain-label">${chain.label}</span>
            ${confirmedHtml}
          </div>
          <div class="chain-grade-wrap">
            <span class="chain-grade" style="background:${gradeColor}">${chain.grade}</span>
            ${trendHtml}
          </div>
        </div>
        <p class="chain-description">${chain.description}</p>
        ${correctionsHtml}
      </div>`;
  }).join('');

  el.innerHTML = `
    <div class="summary-wrap">

      <!-- ── Score header ── -->
      <div class="summary-hero">
        <div class="summary-score-block">
          <div class="summary-overall-grade" style="background:${SEV_COLOR_VAR[summary.overallGrade]}">
            ${summary.overallGrade}
          </div>
          <div class="summary-score-meta">
            <span class="summary-score-label">Movement System</span>
            <span class="summary-score-sublabel">${SEV_LABEL_S[summary.overallGrade]}</span>
          </div>
        </div>
        ${summary.overallTrend ? `
        <div class="summary-trend-block ${overallTrendClass}">
          <span class="summary-trend-icon">${overallTrendIcon}</span>
          <span class="summary-trend-label">${overallTrendLabel}</span>
        </div>` : ''}
      </div>

      <!-- ── Meta row ── -->
      <div class="summary-meta-row">
        <span>${summary.assessmentCount} assessment${summary.assessmentCount !== 1 ? 's' : ''}</span>
        <span>·</span>
        <span>${sameDay ? fromDate : `${fromDate} – ${toDate}`}</span>
        ${summary.activeChainCount > 0 ? `<span>·</span><span>${summary.activeChainCount} active chain${summary.activeChainCount !== 1 ? 's' : ''}</span>` : ''}
      </div>

      <!-- ── Chain cards ── -->
      <h2 class="summary-section-title">Movement Chains</h2>
      <div class="summary-chains">
        ${chainCards}
      </div>

    </div>`;
}

async function loadHistory() {
  showView('history');
  views.history.innerHTML = `<div class="processing-content"><div class="spinner-ring"></div></div>`;

  try {
    const assessments = await getAssessments(200);
    const summary = computeGlobalSummary(assessments);

    // Build by_screen progress (oldest-first for the trend chart)
    const by_screen = { squat: [], lunge: [], overhead: [], gait: [] };
    for (const a of [...assessments].reverse()) {
      if (by_screen[a.screen_type]) {
        by_screen[a.screen_type].push({ recorded_at: a.recorded_at, worst_severity: a.worst_severity });
      }
    }

    renderHistory(assessments.slice(0, 50), by_screen, summary);

  } catch (err) {
    views.history.innerHTML = `<div class="error-content"><div class="error-icon">⚠</div><p>${err.message}</p></div>`;
  }
}

function renderHistory(assessments, byScreen, summary) {
  const firstName = getUserFirstName();
  const headerHtml = `
    <div class="history-header">
      <h1>${firstName ? `${firstName}'s Progress` : 'Your Progress'}</h1>
      <p>Movement summary and assessment history</p>
    </div>
  `;

  // ── Overview tab content ───────────────────────────────────
  let overviewHtml = '';
  if (summary) {
    const fromDate = summary.dateRange.from.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
    const toDate   = summary.dateRange.to.toLocaleDateString('en-US',   { month: 'short', day: 'numeric', year: 'numeric' });
    const sameDay  = fromDate === toDate;
    const overallTrendClass = summary.overallTrend ? TREND_CLASS[summary.overallTrend] : '';
    const overallTrendIcon  = summary.overallTrend ? TREND_ICON[summary.overallTrend]  : '';
    const overallTrendLabel = summary.overallTrend ? TREND_LABEL[summary.overallTrend] : '';

    const chainCards = summary.chains.map(chain => {
      const isPassing  = chain.grade === 'A';
      const gradeColor = SEV_COLOR_VAR[chain.grade];
      const trendHtml  = chain.trend
        ? `<span class="chain-trend ${TREND_CLASS[chain.trend]}">${TREND_ICON[chain.trend]} ${TREND_LABEL[chain.trend]}</span>`
        : '';
      const confirmedHtml = chain.confirmedIn.length
        ? `<div class="chain-confirmed">Confirmed in: ${chain.confirmedIn.map(s => `<span class="chain-tag">${s}</span>`).join('')}</div>`
        : '';
      const correctionsHtml = !isPassing
        ? `<div class="chain-corrections"><p class="chain-corrections-label">Recommended focus</p><ul>${chain.corrections.map(c => `<li>${c}</li>`).join('')}</ul></div>`
        : '';
      return `
        <div class="chain-card ${isPassing ? 'chain-passing' : ''}">
          <div class="chain-header">
            <span class="chain-icon">${chain.icon}</span>
            <div class="chain-title-group"><span class="chain-label">${chain.label}</span>${confirmedHtml}</div>
            <div class="chain-grade-wrap">
              <span class="chain-grade" style="background:${gradeColor}">${chain.grade}</span>
              ${trendHtml}
            </div>
          </div>
          <p class="chain-description">${chain.description}</p>
          ${correctionsHtml}
        </div>`;
    }).join('');

    overviewHtml = `
      <div class="summary-wrap">
        <div class="summary-hero">
          <div class="summary-score-block">
            <div class="summary-overall-grade" style="background:${SEV_COLOR_VAR[summary.overallGrade]}">${summary.overallGrade}</div>
            <div class="summary-score-meta">
              <span class="summary-score-label">Movement System</span>
              <span class="summary-score-sublabel">${SEV_LABEL_S[summary.overallGrade]}</span>
            </div>
          </div>
          ${summary.overallTrend ? `<div class="summary-trend-block ${overallTrendClass}"><span class="summary-trend-icon">${overallTrendIcon}</span><span class="summary-trend-label">${overallTrendLabel}</span></div>` : ''}
        </div>
        <div class="summary-meta-row">
          <span>${summary.assessmentCount} assessment${summary.assessmentCount !== 1 ? 's' : ''}</span>
          <span>·</span>
          <span>${sameDay ? fromDate : `${fromDate} – ${toDate}`}</span>
          ${summary.activeChainCount > 0 ? `<span>·</span><span>${summary.activeChainCount} active chain${summary.activeChainCount !== 1 ? 's' : ''}</span>` : ''}
        </div>
        <h2 class="summary-section-title">Movement Chains</h2>
        <div class="summary-chains">${chainCards}</div>
      </div>
    `;
  } else {
    overviewHtml = `<p class="empty-state">Complete at least one assessment to see your movement summary.</p>`;
  }

  // ── Sessions tab content ───────────────────────────────────
  const hasData = Object.values(byScreen).some(pts => pts.length > 0);
  let sessionsHtml = `<div class="card chart-card"><h2 class="card-title">Severity Trend</h2>`;
  if (hasData) {
    sessionsHtml += `<div id="trend-chart-container" class="trend-chart"></div>`;
    sessionsHtml += `<div class="trend-legend">`;
    for (const [screen, color] of Object.entries(SCREEN_COLORS)) {
      if (byScreen[screen]?.length) {
        sessionsHtml += `<div class="legend-item"><div class="legend-dot" style="background:${color}"></div>${screen.charAt(0).toUpperCase() + screen.slice(1)}</div>`;
      }
    }
    sessionsHtml += `</div>`;
  } else {
    sessionsHtml += `<p class="empty-state">No assessments yet. Record your first movement screen to see your trend.</p>`;
  }
  sessionsHtml += `</div>`;

  sessionsHtml += `<h2 class="section-title">${assessments.length} Assessment${assessments.length !== 1 ? 's' : ''}</h2>`;
  if (assessments.length === 0) {
    sessionsHtml += `<p class="empty-state">No assessments recorded yet.</p>`;
  } else {
    sessionsHtml += `<div class="assessments-list">`;
    for (const a of assessments) {
      const displayA   = applyDisabledFindings(a);
      const color      = SEV_COLOR[displayA.worst_severity];
      const date  = new Date(a.recorded_at).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' });
      const screenName = a.screen_type.charAt(0).toUpperCase() + a.screen_type.slice(1);
      sessionsHtml += `
        <div class="assessment-card">
          <div class="assessment-card-header" data-id="${a.id}">
            <div class="assessment-screen-badge">${SCREEN_INITIAL[a.screen_type] ?? '??'}</div>
            <div class="assessment-info">
              <div class="assessment-title">${screenName}${a.screen_type === 'lunge' && a.lead_side ? ` (${a.lead_side})` : ''} · ${ANGLE_LABEL[a.camera_angle] ?? a.camera_angle}</div>
              <div class="assessment-date">${date}</div>
            </div>
            <span class="assessment-sev-pill" style="background:${color}">${SEV_LABEL[displayA.worst_severity]}</span>
            <button class="delete-btn" data-delete-id="${a.id}" title="Delete assessment" aria-label="Delete assessment">
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6M14 11v6"/><path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/></svg>
            </button>
          </div>
          <div class="assessment-body" id="body-${a.id}"></div>
        </div>
      `;
    }
    sessionsHtml += `</div>`;
  }
  sessionsHtml += `
    <div class="again-btn-wrap">
      <button class="btn-primary" id="new-assessment-btn">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>
        New Assessment
      </button>
    </div>
  `;

  // ── Assemble ───────────────────────────────────────────────
  const html = headerHtml + `
    <div class="settings-tabs prog-tabs">
      <button class="stab-btn active" data-prog-tab="overview">Overview</button>
      <button class="stab-btn" data-prog-tab="sessions">Sessions</button>
    </div>
    <div class="stab-panel active" id="prog-tab-overview">${overviewHtml}</div>
    <div class="stab-panel" id="prog-tab-sessions">${sessionsHtml}</div>
  `;

  views.history.innerHTML = html;

  // Tab switching
  views.history.querySelectorAll('[data-prog-tab]').forEach(btn => {
    btn.addEventListener('click', () => {
      views.history.querySelectorAll('[data-prog-tab]').forEach(b => b.classList.remove('active'));
      views.history.querySelectorAll('.stab-panel').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(`prog-tab-${btn.dataset.progTab}`)?.classList.add('active');
    });
  });

  document.getElementById('new-assessment-btn').addEventListener('click', resetApp);

  // Delete buttons — tap once to arm, tap again within 3s to confirm
  const deleteTimers = new Map();
  document.querySelectorAll('.delete-btn').forEach(btn => {
    btn.addEventListener('click', async (e) => {
      e.stopPropagation(); // don't expand the card
      const id = parseInt(btn.dataset.deleteId, 10);
      if (deleteTimers.has(id)) {
        // Second tap — confirmed
        clearTimeout(deleteTimers.get(id));
        deleteTimers.delete(id);
        btn.classList.remove('armed');
        await deleteAssessment(id);
        loadHistory();
      } else {
        // First tap — arm it
        btn.classList.add('armed');
        const timer = setTimeout(() => {
          btn.classList.remove('armed');
          deleteTimers.delete(id);
        }, 3000);
        deleteTimers.set(id, timer);
      }
    });
  });

  // Draw chart
  if (hasData) {
    const container = document.getElementById('trend-chart-container');
    drawTrendChart(container, byScreen);
  }

  // Expandable assessment cards
  document.querySelectorAll('.assessment-card-header').forEach(header => {
    header.addEventListener('click', () => toggleAssessmentDetail(header.dataset.id));
  });
}

async function toggleAssessmentDetail(id) {
  const body = document.getElementById(`body-${id}`);
  if (body.classList.contains('open')) {
    body.classList.remove('open');
    return;
  }
  if (body.innerHTML) { body.classList.add('open'); return; }

  body.innerHTML = `<div style="padding:16px;color:var(--text-3);font-size:13px">Loading…</div>`;
  body.classList.add('open');

  try {
    const data = await getAssessment(parseInt(id, 10));
    if (!data) {
      body.innerHTML = `<p style="padding:16px;color:var(--text-3);font-size:13px">Assessment not found.</p>`;
      return;
    }
    const displayData = applyDisabledFindings(data);
    let inner = '';
    if (displayData.findings.length === 0) {
      inner = `<div class="no-findings" style="margin-top:10px"><span class="no-findings-icon" style="font-size:24px">✓</span><p>No compensations detected.</p></div>`;
    } else {
      for (const f of displayData.findings) {
        const c = SEV_COLOR[f.severity];
        inner += `
          <div class="finding-card${isDisputed(f.name, data.recorded_at) ? ' is-disputed' : ''}" style="--border-color:${c}">
            <div class="finding-header">
              <span class="severity-badge" style="background:${c}">${SEV_LABEL[f.severity]}</span>
              <span class="finding-name">${f.name}</span>
            </div>
            <p class="finding-desc">${f.description}</p>
            ${f.metric_value != null ? `<p class="finding-metric">${f.metric_label}: <strong>${f.metric_value}</strong></p>` : ''}
            <div class="finding-footer">
              ${disputeBtnHtml(f.name, f.metric_value, data.recorded_at)}
            </div>
          </div>
        `;
      }
    }
    inner += missedFindingsPanelHtml(displayData.findings.map(f => f.name), data.recorded_at);
    inner += `
      <div style="padding:10px 0 4px">
        <button class="btn-ghost report-btn-history" style="font-size:13px;display:flex;align-items:center;gap:6px" data-assessment-id="${id}">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>
          View Full Report
        </button>
      </div>
    `;
    body.innerHTML = inner;
    wireDisputeButtons(body, displayData.findings.map(f => f.name), null);
    wireAdaptiveBtn(body);
    wireMissedPanel(body, displayData.findings.map(f => f.name), null);
    body.querySelector('.report-btn-history').addEventListener('click', () => renderReport(data, 'history'));
  } catch {
    body.innerHTML = `<p style="padding:16px;color:var(--severe);font-size:13px">Failed to load details.</p>`;
  }
}

// ── Trend chart (SVG) ─────────────────────────────────────
function drawTrendChart(container, byScreen) {
  const W   = container.clientWidth || 320;
  const H   = 160;
  const PAD = { top: 12, right: 16, bottom: 28, left: 44 };
  const SEV_NUM = { A: 0, B: 0.5, C: 1, D: 2, E: 2.5, F: 3, none: 0, mild: 1, moderate: 2, severe: 3 };
  // Labels from top (i=3) to bottom (i=0): Pass at top = good, Severe at bottom = bad
  const YLABELS = ['Severe', 'Mod', 'Mild', 'Pass'];

  const allPoints = Object.values(byScreen).flat();
  if (!allPoints.length) return;

  const dates = allPoints.map(p => new Date(p.recorded_at).getTime());
  const minT = Math.min(...dates), maxT = Math.max(...dates);
  const cW = W - PAD.left - PAD.right;
  const cH = H - PAD.top - PAD.bottom;

  const xS = t => PAD.left + (minT === maxT ? cW / 2 : ((t - minT) / (maxT - minT)) * cW);
  // A(0) → top of chart (good); F(3) → bottom (bad). Improvement = line goes up.
  const yS = s => PAD.top + (SEV_NUM[s] / 3) * cH;

  let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" style="width:100%;overflow:visible">`;

  // Grid + Y labels
  for (let i = 0; i <= 3; i++) {
    const y = PAD.top + cH - (i / 3) * cH;
    svg += `<line x1="${PAD.left}" y1="${y}" x2="${W - PAD.right}" y2="${y}" stroke="var(--border)" stroke-width="1"/>`;
    svg += `<text x="${PAD.left - 6}" y="${y + 4}" text-anchor="end" font-size="10" fill="var(--text-3)">${YLABELS[i]}</text>`;
  }

  // Lines + dots per screen
  for (const [screen, pts] of Object.entries(byScreen)) {
    if (!pts.length) continue;
    const color = SCREEN_COLORS[screen] || '#94a3b8';
    const d = pts.map((p, i) => {
      const x = xS(new Date(p.recorded_at).getTime());
      const y = yS(p.worst_severity);
      return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
    }).join(' ');
    svg += `<path d="${d}" fill="none" stroke="${color}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>`;
    for (const p of pts) {
      const x = xS(new Date(p.recorded_at).getTime()), y = yS(p.worst_severity);
      svg += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4" fill="${color}" stroke="white" stroke-width="1.5"/>`;
    }
  }

  svg += '</svg>';
  container.innerHTML = svg;
}

// ── Error ─────────────────────────────────────────────────
function showError(msg) {
  document.getElementById('error-message').textContent = msg;
  showView('error');
  document.getElementById('error-retry-btn').onclick = resetApp;
}

// ── Reset ─────────────────────────────────────────────────
function resetApp() {
  updateSetupHero();
  aggregator = null; isRecording = false;
  is3D = false; phase3DIndex = 0; aggregators3D = []; phase3DFrames = 0;
  showView('setup');
}

// ── Admin threshold page ──────────────────────────────────

const THRESHOLD_GROUPS = [
  {
    label: 'Knee Valgus', tests: ['squat', 'lunge'], unit: 'norm', step: 0.01, precision: 2,
    note: 'Medial deviation of knee from hip-ankle line, normalised by hip width. Higher = worse valgus.',
    keys: [
      { key: 'knee_valgus_b', label: 'Grade B trigger' },
      { key: 'knee_valgus_c', label: 'Grade C trigger' },
      { key: 'knee_valgus_d', label: 'Grade D trigger' },
      { key: 'knee_valgus_e', label: 'Grade E trigger' },
      { key: 'knee_valgus_f', label: 'Grade F trigger' },
    ],
  },
  {
    label: 'Forward Trunk Lean', tests: ['squat', 'lunge', 'overhead'], unit: '°', step: 1, precision: 1,
    keys: [
      { key: 'trunk_lean_b', label: 'Grade B trigger' },
      { key: 'trunk_lean_c', label: 'Grade C trigger' },
      { key: 'trunk_lean_d', label: 'Grade D trigger' },
      { key: 'trunk_lean_e', label: 'Grade E trigger' },
      { key: 'trunk_lean_f', label: 'Grade F trigger' },
    ],
  },
  {
    label: 'Lateral Trunk Shift', tests: ['squat', 'lunge', 'overhead'], unit: 'norm', step: 0.005, precision: 3,
    note: 'Normalised image coordinate offset (0–1 range).',
    keys: [
      { key: 'lateral_shift_b', label: 'Grade B trigger' },
      { key: 'lateral_shift_c', label: 'Grade C trigger' },
      { key: 'lateral_shift_d', label: 'Grade D trigger' },
      { key: 'lateral_shift_e', label: 'Grade E trigger' },
      { key: 'lateral_shift_f', label: 'Grade F trigger' },
    ],
  },
  {
    label: 'Lateral Spinal Flexion', tests: ['squat', 'lunge', 'overhead'], unit: '°', step: 0.5, precision: 1,
    keys: [
      { key: 'lateral_flexion_b', label: 'Grade B trigger' },
      { key: 'lateral_flexion_c', label: 'Grade C trigger' },
      { key: 'lateral_flexion_d', label: 'Grade D trigger' },
      { key: 'lateral_flexion_e', label: 'Grade E trigger' },
      { key: 'lateral_flexion_f', label: 'Grade F trigger' },
    ],
  },
  {
    label: 'Spinal Curvature', tests: ['squat', 'lunge', 'overhead'], unit: '°', step: 0.5, precision: 1,
    note: 'Deviation from 180° (straight spine). Higher = more curvature required to flag.',
    keys: [
      { key: 'spine_curve_b', label: 'Grade B trigger' },
      { key: 'spine_curve_c', label: 'Grade C trigger' },
      { key: 'spine_curve_d', label: 'Grade D trigger' },
      { key: 'spine_curve_e', label: 'Grade E trigger' },
      { key: 'spine_curve_f', label: 'Grade F trigger' },
    ],
  },
  {
    label: 'Ankle / Heel Rise', tests: ['squat', 'lunge'], unit: '°', step: 1, precision: 1,
    note: 'Lower angle = more restricted dorsiflexion. Lower threshold = more sensitive.',
    keys: [
      { key: 'ankle_df_b', label: 'Grade B trigger' },
      { key: 'ankle_df_c', label: 'Grade C trigger' },
      { key: 'ankle_df_d', label: 'Grade D trigger' },
      { key: 'ankle_df_e', label: 'Grade E trigger' },
      { key: 'ankle_df_f', label: 'Grade F trigger' },
    ],
  },
  {
    label: 'Bilateral Symmetry', tests: ['squat', 'lunge', 'overhead'], unit: 'ratio', step: 0.01, precision: 2,
    note: 'Asymmetry ratio 0–1 where 0 = perfect symmetry.',
    keys: [
      { key: 'asymmetry_b', label: 'Grade B trigger' },
      { key: 'asymmetry_c', label: 'Grade C trigger' },
      { key: 'asymmetry_d', label: 'Grade D trigger' },
      { key: 'asymmetry_e', label: 'Grade E trigger' },
      { key: 'asymmetry_f', label: 'Grade F trigger' },
    ],
  },
  {
    label: 'Upper Trunk Flexion', tests: ['lateral'], unit: '°', step: 1, precision: 1,
    note: 'Lateral view only. Ear→shoulder segment angle from vertical.',
    keys: [
      { key: 'upper_trunk_b', label: 'Grade B trigger' },
      { key: 'upper_trunk_c', label: 'Grade C trigger' },
      { key: 'upper_trunk_d', label: 'Grade D trigger' },
      { key: 'upper_trunk_e', label: 'Grade E trigger' },
      { key: 'upper_trunk_f', label: 'Grade F trigger' },
    ],
  },
  {
    label: 'Head Forward Posture', tests: ['lateral'], unit: 'norm', step: 0.005, precision: 3,
    note: 'Lateral view only. Normalised horizontal ear-to-shoulder offset.',
    keys: [
      { key: 'head_forward_b', label: 'Grade B trigger' },
      { key: 'head_forward_c', label: 'Grade C trigger' },
      { key: 'head_forward_d', label: 'Grade D trigger' },
      { key: 'head_forward_e', label: 'Grade E trigger' },
      { key: 'head_forward_f', label: 'Grade F trigger' },
    ],
  },
  {
    label: 'Squat — Trunk Lean', tests: ['squat'], unit: '°', step: 1, precision: 1,
    note: 'Squat-specific thresholds only. Optimal squat trunk lean is 20–40°, so triggering below 45° would flag normal technique.',
    keys: [
      { key: 'squat_trunk_lean_b', label: 'Grade B trigger' },
      { key: 'squat_trunk_lean_c', label: 'Grade C trigger' },
      { key: 'squat_trunk_lean_d', label: 'Grade D trigger' },
      { key: 'squat_trunk_lean_e', label: 'Grade E trigger' },
      { key: 'squat_trunk_lean_f', label: 'Grade F trigger' },
    ],
  },
  {
    label: 'Dorsiflexion — Tibial Angle', tests: ['squat', 'lunge', 'lateral'], unit: '°', step: 0.5, precision: 1,
    note: 'Lateral view only. Angle of tibia from vertical at squat depth. Optimal: 30–40°. Lower threshold = more restricted ankle.',
    keys: [
      { key: 'tibial_angle_b', label: 'Grade B trigger (lower is worse)' },
      { key: 'tibial_angle_c', label: 'Grade C trigger (lower is worse)' },
      { key: 'tibial_angle_d', label: 'Grade D trigger (lower is worse)' },
      { key: 'tibial_angle_e', label: 'Grade E trigger (lower is worse)' },
      { key: 'tibial_angle_f', label: 'Grade F trigger (lower is worse)' },
    ],
  },
  {
    label: 'Pelvic Tilt', tests: ['squat', 'lunge', 'overhead'], unit: '°', step: 0.5, precision: 1,
    note: 'Anterior view. Angle of hip line from horizontal. Even small tilts can indicate hip weakness.',
    keys: [
      { key: 'pelvic_tilt_b', label: 'Grade B trigger' },
      { key: 'pelvic_tilt_c', label: 'Grade C trigger' },
      { key: 'pelvic_tilt_d', label: 'Grade D trigger' },
      { key: 'pelvic_tilt_e', label: 'Grade E trigger' },
      { key: 'pelvic_tilt_f', label: 'Grade F trigger' },
    ],
  },
];

function loadAdminPage() {
  showView('admin');
  const current = getThresholds();
  const thresholds = {};
  for (const key of Object.keys(DEFAULT_THRESHOLDS)) {
    thresholds[key] = {
      value:        current[key],
      default:      DEFAULT_THRESHOLDS[key],
      is_overridden: current[key] !== DEFAULT_THRESHOLDS[key],
      description:  THRESHOLD_DESCRIPTIONS[key] ?? key,
    };
  }
  renderAdminPage({ thresholds });
}

function renderAdminPage(data) {
  const thresholds = data.thresholds;

  let html = `
    <div class="admin-header">
      <h1>Threshold Settings</h1>
      <p>Adjust when compensation patterns are flagged. Changes take effect on the next analysis.</p>
    </div>
    <div class="filter-tabs">
      <button class="filter-tab active" data-filter="all">All</button>
      <button class="filter-tab" data-filter="squat">Squat</button>
      <button class="filter-tab" data-filter="lunge">Lunge</button>
      <button class="filter-tab" data-filter="overhead">Overhead</button>
      <button class="filter-tab" data-filter="lateral">↔ Lateral View</button>
    </div>
  `;

  for (const group of THRESHOLD_GROUPS) {
    const testsAttr = group.tests.join(' ');
    const testBadges = group.tests.map(t => `<span class="test-badge">${t}</span>`).join('');

    let rows = '';
    for (const { key, label } of group.keys) {
      const t = thresholds[key];
      if (!t) continue;
      const val  = t.value;
      const def  = t.default;
      const mod  = t.is_overridden;
      rows += `
        <div class="threshold-row${mod ? ' dirty' : ''}" data-key="${key}" data-default="${def}">
          <div class="threshold-label-wrap">
            <span class="threshold-label">${label}</span>
            <span class="threshold-modified${mod ? '' : ' hidden'}">Modified</span>
          </div>
          <div class="threshold-controls">
            <div class="threshold-input-wrap">
              <input
                type="number"
                class="threshold-input"
                value="${val.toFixed(group.precision)}"
                step="${group.step}"
                min="0"
                data-original="${val}"
                title="${t.description}"
              />
              <span class="threshold-unit">${group.unit}</span>
            </div>
            <span class="threshold-default">Default: ${def}</span>
            <button class="threshold-save-btn" disabled>Save</button>
            <button class="threshold-reset-btn${mod ? '' : ' hidden'}" title="Reset to default">↺</button>
          </div>
        </div>
      `;
    }

    html += `
      <div class="threshold-group" data-tests="${testsAttr}">
        <div class="card">
          <div class="threshold-group-header">
            <h2 class="card-title" style="margin-bottom:0">${group.label}</h2>
            <div class="test-badges">${testBadges}</div>
          </div>
          ${group.note ? `<p style="font-size:12px;color:var(--text-3);margin-bottom:10px;line-height:1.4">${group.note}</p>` : ''}
          ${rows}
        </div>
      </div>
    `;
  }

  html += `<div style="padding-bottom:40px"></div>`;
  views.admin.innerHTML = html;
}

views.admin.addEventListener('input', e => {
  if (!e.target.matches('.threshold-input')) return;
  const row     = e.target.closest('.threshold-row');
  const saveBtn = row.querySelector('.threshold-save-btn');
  const changed = parseFloat(e.target.value) !== parseFloat(e.target.dataset.original);
  saveBtn.disabled = !changed || isNaN(parseFloat(e.target.value));
});

views.admin.addEventListener('click', e => {
  if (e.target.matches('.filter-tab')) {
    document.querySelectorAll('.filter-tab').forEach(t => t.classList.toggle('active', t === e.target));
    const filter = e.target.dataset.filter;
    document.querySelectorAll('.threshold-group').forEach(g => {
      g.style.display = (filter === 'all' || g.dataset.tests.split(' ').includes(filter)) ? '' : 'none';
    });
    return;
  }
  if (e.target.matches('.threshold-save-btn')) { saveThreshold(e.target.closest('.threshold-row')); return; }
  if (e.target.matches('.threshold-reset-btn')) { resetThreshold(e.target.closest('.threshold-row')); }
});

function saveThreshold(row) {
  const key     = row.dataset.key;
  const input   = row.querySelector('.threshold-input');
  const saveBtn = row.querySelector('.threshold-save-btn');
  const value   = parseFloat(input.value);
  if (isNaN(value)) return;

  try {
    saveThresholdOverrides({ [key]: value });
    input.dataset.original = value;
    row.querySelector('.threshold-modified').classList.remove('hidden');
    row.querySelector('.threshold-reset-btn').classList.remove('hidden');
    showToast('Saved');
  } catch {
    showToast('Failed to save', 'error');
  } finally {
    saveBtn.disabled = parseFloat(input.value) === parseFloat(input.dataset.original);
  }
}

function resetThreshold(row) {
  const key      = row.dataset.key;
  const input    = row.querySelector('.threshold-input');
  const resetBtn = row.querySelector('.threshold-reset-btn');
  const defVal   = parseFloat(row.dataset.default);

  try {
    clearThresholdOverride(key);
    input.value = defVal;
    input.dataset.original = defVal;
    row.querySelector('.threshold-modified').classList.add('hidden');
    resetBtn.classList.add('hidden');
    row.querySelector('.threshold-save-btn').disabled = true;
    showToast('Reset to default');
  } catch {
    showToast('Failed to reset', 'error');
  }
}

function showToast(msg, type = 'success') {
  const existing = document.querySelector('.toast');
  if (existing) existing.remove();
  const toast = document.createElement('div');
  toast.className = `toast${type === 'error' ? ' toast-error' : ''}`;
  toast.textContent = msg;
  document.body.appendChild(toast);
  requestAnimationFrame(() => requestAnimationFrame(() => toast.classList.add('visible')));
  setTimeout(() => {
    toast.classList.remove('visible');
    setTimeout(() => toast.remove(), 300);
  }, 2500);
}

// ── Threshold Calibration ────────────────────────────────

const SENS_MULT = { strict: 0.6, normal: 1.0, lenient: 1.6 };
const SENS_DESC = {
  strict:  'Strict: thresholds sit 40% closer to your norm — flags minor deviations.',
  normal:  'Normal: standard tolerance bands (recommended for most users).',
  lenient: 'Lenient: 60% wider bands — only flags clear compensations.',
};

// Each entry maps a stat field to a calibration group descriptor.
// (screenType) → { title, unit, lowerIsWorse, absRef, offsets[B,C,D], keys[B,C,D] }
// offsets are added to (higherIsWorse) or subtracted from (lowerIsWorse) the baseline.
// absRef=true means use |mean| as the baseline (for signed/bilateral metrics).
const CALIBRATION_MAP = {
  trunk_lean_degrees: (screenType) => ({
    title:        screenType === 'squat' ? 'Squat Trunk Lean' : 'Trunk Lean',
    unit:         '°',
    lowerIsWorse: false,
    absRef:       false,
    offsets:      [8, 14, 25],
    keys:         screenType === 'squat'
      ? ['squat_trunk_lean_b', 'squat_trunk_lean_c', 'squat_trunk_lean_d']
      : ['trunk_lean_b', 'trunk_lean_c', 'trunk_lean_d'],
  }),
  tibial_angle_left: () => ({
    title:        'Tibial Angle (Ankle DF Proxy)',
    unit:         '°',
    lowerIsWorse: true,
    absRef:       false,
    offsets:      [5, 10, 15],
    keys:         ['tibial_angle_b', 'tibial_angle_c', 'tibial_angle_d'],
  }),
  tibial_angle_right: () => ({
    title:        'Tibial Angle (Ankle DF Proxy)',
    unit:         '°',
    lowerIsWorse: true,
    absRef:       false,
    offsets:      [5, 10, 15],
    keys:         ['tibial_angle_b', 'tibial_angle_c', 'tibial_angle_d'],
  }),
  left_knee_frontal_angle: () => ({
    title:        'Knee Valgus',
    unit:         '',
    lowerIsWorse: false,
    absRef:       false,
    offsets:      [0.025, 0.05, 0.09],
    keys:         ['knee_valgus_b', 'knee_valgus_c', 'knee_valgus_d'],
  }),
  right_knee_frontal_angle: () => ({
    title:        'Knee Valgus',
    unit:         '',
    lowerIsWorse: false,
    absRef:       false,
    offsets:      [0.025, 0.05, 0.09],
    keys:         ['knee_valgus_b', 'knee_valgus_c', 'knee_valgus_d'],
  }),
  pelvic_tilt_degrees: () => ({
    title:        'Pelvic Tilt',
    unit:         '°',
    lowerIsWorse: false,
    absRef:       true,
    offsets:      [2, 4, 7],
    keys:         ['pelvic_tilt_b', 'pelvic_tilt_c', 'pelvic_tilt_d'],
  }),
  lateral_flexion_degrees: () => ({
    title:        'Lateral Trunk Flexion',
    unit:         '°',
    lowerIsWorse: false,
    absRef:       true,
    offsets:      [2, 4, 7],
    keys:         ['lateral_flexion_b', 'lateral_flexion_c', 'lateral_flexion_d'],
  }),
  upper_trunk_angle: () => ({
    title:        'Upper Trunk Angle',
    unit:         '°',
    lowerIsWorse: false,
    absRef:       false,
    offsets:      [5, 10, 18],
    keys:         ['upper_trunk_b', 'upper_trunk_c', 'upper_trunk_d'],
  }),
  lateral_trunk_shift: () => ({
    title:        'Lateral Trunk Shift',
    unit:         '',
    lowerIsWorse: false,
    absRef:       true,
    offsets:      [0.015, 0.025, 0.04],
    keys:         ['lateral_shift_b', 'lateral_shift_c', 'lateral_shift_d'],
  }),
  hip_lateral_shift: () => ({
    title:        'Hip Lateral Shift',
    unit:         '',
    lowerIsWorse: false,
    absRef:       true,
    offsets:      [0.04, 0.08, 0.14],
    keys:         ['hip_shift_b', 'hip_shift_c', 'hip_shift_d'],
  }),
  shoulder_tilt_degrees: () => ({
    title:        'Shoulder Tilt',
    unit:         '°',
    lowerIsWorse: false,
    absRef:       true,
    offsets:      [2, 3, 5],
    keys:         ['shoulder_tilt_b', 'shoulder_tilt_c', 'shoulder_tilt_d'],
  }),
  heel_rise_left: () => ({
    title:        'Heel Rise',
    unit:         '',
    lowerIsWorse: false,
    absRef:       false,
    offsets:      [0.04, 0.07, 0.11],
    keys:         ['heel_rise_b', 'heel_rise_c', 'heel_rise_d'],
  }),
  heel_rise_right: () => ({
    title:        'Heel Rise',
    unit:         '',
    lowerIsWorse: false,
    absRef:       false,
    offsets:      [0.04, 0.07, 0.11],
    keys:         ['heel_rise_b', 'heel_rise_c', 'heel_rise_d'],
  }),
};

// Static list of all threshold groups. Each group declares which tests it applies to
// so the UI can filter by test tab. No recording data needed — sliders default to
// current saved thresholds. userMeans markers are added opportunistically from history.
const DIRECT_CALIB_GROUPS = [
  // ── Frontal plane (anterior) ─────────────────────────────
  { title: 'Knee Frontal Deviation',  unit: '',  bidirectional: true,
    positiveLabel: 'Valgus', negativeLabel: 'Varus',
    tests: ['squat','lunge'], views: ['anterior'],
    positiveKeys: ['knee_valgus_b', 'knee_valgus_c', 'knee_valgus_d'],
    negativeKeys: ['knee_varus_b',  'knee_varus_c',  'knee_varus_d'] },
  { title: 'Foot Frontal Deviation',  unit: '',  bidirectional: true,
    positiveLabel: 'Pronation', negativeLabel: 'Supination',
    tests: ['squat','lunge'], views: ['anterior'],
    positiveKeys: ['foot_pronation_b', 'foot_pronation_c', 'foot_pronation_d'],
    negativeKeys: ['foot_supination_b','foot_supination_c','foot_supination_d'] },
  { title: 'Pelvic Tilt',             unit: '°', lowerIsWorse: false, tests: ['squat','lunge','overhead'],   views: ['anterior'],
    keys: ['pelvic_tilt_b',       'pelvic_tilt_c',       'pelvic_tilt_d'      ] },
  { title: 'Lateral Trunk Flexion',   unit: '°', lowerIsWorse: false, tests: ['squat','lunge','overhead'],   views: ['anterior'],
    keys: ['lateral_flexion_b',   'lateral_flexion_c',   'lateral_flexion_d'  ] },
  { title: 'Shoulder Tilt',           unit: '°', lowerIsWorse: false, tests: ['squat','lunge','overhead'],   views: ['anterior'],
    keys: ['shoulder_tilt_b',     'shoulder_tilt_c',     'shoulder_tilt_d'    ] },
  { title: 'Hip Lateral Shift',       unit: '',  lowerIsWorse: false, tests: ['squat','lunge'],              views: ['anterior'],
    keys: ['hip_shift_b',         'hip_shift_c',         'hip_shift_d'        ] },
  { title: 'Lateral Trunk Shift',     unit: '',  lowerIsWorse: false, tests: ['squat','lunge'],              views: ['anterior'],
    keys: ['lateral_shift_b',     'lateral_shift_c',     'lateral_shift_d'    ] },
  // ── Sagittal plane (lateral) ─────────────────────────────
  { title: 'Squat Trunk Lean',        unit: '°', lowerIsWorse: false, tests: ['squat'],                     views: ['lateral'],
    keys: ['squat_trunk_lean_b',  'squat_trunk_lean_c',  'squat_trunk_lean_d' ] },
  { title: 'Trunk Lean',              unit: '°', lowerIsWorse: false, tests: ['lunge','overhead'],           views: ['lateral'],
    keys: ['trunk_lean_b',        'trunk_lean_c',        'trunk_lean_d'       ] },
  { title: 'Tibial Angle (Ankle DF)', unit: '°', lowerIsWorse: true,  tests: ['squat','lunge'],              views: ['lateral'],
    keys: ['tibial_angle_b',      'tibial_angle_c',      'tibial_angle_d'     ] },
  { title: 'Upper Trunk Angle',       unit: '°', lowerIsWorse: false, tests: ['squat','lunge','overhead'],   views: ['lateral'],
    keys: ['upper_trunk_b',       'upper_trunk_c',       'upper_trunk_d'      ] },
  { title: 'Spine Curvature',         unit: '°', lowerIsWorse: false, tests: ['squat','lunge'],              views: ['lateral'],
    keys: ['spine_curve_b',       'spine_curve_c',       'spine_curve_d'      ] },
  { title: 'Head Forward Posture',    unit: '',  lowerIsWorse: false, tests: ['squat','lunge','overhead'],   views: ['lateral'],
    keys: ['head_forward_b',      'head_forward_c',      'head_forward_d'     ] },
  { title: 'Heel Rise',               unit: '',  lowerIsWorse: false, tests: ['squat','lunge'],              views: ['lateral'],
    keys: ['heel_rise_b',         'heel_rise_c',         'heel_rise_d'        ] },
  // ── Gait (lateral) ───────────────────────────────────────
  { title: 'Gait: Swing Knee',        unit: '°', lowerIsWorse: false, tests: ['gait'],                      views: ['lateral'],
    keys: ['gait_swing_knee_b',   'gait_swing_knee_c',   'gait_swing_knee_d'  ] },
  { title: 'Gait: Trunk Lean',        unit: '°', lowerIsWorse: false, tests: ['gait'],                      views: ['lateral'],
    keys: ['gait_trunk_lean_b',   'gait_trunk_lean_c',   'gait_trunk_lean_d'  ] },
  { title: 'Gait: Tibial Angle',      unit: '°', lowerIsWorse: true,  tests: ['gait'],                      views: ['lateral'],
    keys: ['gait_tibial_b',       'gait_tibial_c',       'gait_tibial_d'      ] },
];

const THRESH_FILTER_LABELS = { all: 'All', squat: 'Squat', lunge: 'Split Squat', overhead: 'Overhead', gait: 'Gait' };
const THRESH_VIEW_LABELS   = { all: 'All', anterior: 'Anterior', lateral: 'Lateral' };

/**
 * Render threshold sliders for all metrics, filterable by test.
 * No recording data required. Optionally enriched with userMeans from history.
 */
function renderThresholdSliders(container, userMeans = {}, activeFilter = 'all', activeView = 'all') {
  if (!container) return;
  const current = getThresholds();

  function fmt(v, unit = '') {
    if (v == null) return '—';
    const s = Math.abs(v) < 1 ? v.toFixed(3) : v.toFixed(1);
    return unit ? s + unit : s;
  }

  // Filter by test
  const byTest = activeFilter === 'all'
    ? DIRECT_CALIB_GROUPS
    : DIRECT_CALIB_GROUPS.filter(g => g.tests.includes(activeFilter));

  // Determine which views are present for this test selection
  const availableViews = [...new Set(byTest.flatMap(g => g.views))].sort();

  // Filter by view
  const visible = activeView === 'all'
    ? byTest
    : byTest.filter(g => g.views.includes(activeView));

  // Test filter tabs
  let html = `<div class="thresh-filter-row">`;
  for (const [key, label] of Object.entries(THRESH_FILTER_LABELS)) {
    html += `<button class="thresh-filter-btn${activeFilter === key ? ' active' : ''}" data-filter="${key}">${label}</button>`;
  }
  html += `</div>`;

  // View filter tabs — only shown when multiple views exist for the current test
  if (availableViews.length > 1) {
    html += `<div class="thresh-filter-row thresh-view-row">`;
    html += `<button class="thresh-filter-btn thresh-view-btn${activeView === 'all' ? ' active' : ''}" data-view="all">All</button>`;
    for (const v of availableViews) {
      html += `<button class="thresh-filter-btn thresh-view-btn${activeView === v ? ' active' : ''}" data-view="${v}">${THRESH_VIEW_LABELS[v] ?? v}</button>`;
    }
    html += `</div>`;
  }

  if (visible.length === 0) {
    html += `<p class="calib-empty">No thresholds for this filter.</p>`;
  } else {
    for (const g of visible) {
      const userMean = userMeans[g.title] ?? null;

      if (g.bidirectional) {
        // ── Bidirectional card (e.g. Varus ← | A | → Valgus) ──────────────
        const [pbKey, pcKey, pdKey] = g.positiveKeys;
        const [nbKey, ncKey, ndKey] = g.negativeKeys;
        const posB = current[pbKey], posC = current[pcKey], posD = current[pdKey];
        const negB = current[nbKey], negC = current[ncKey], negD = current[ndKey];
        if (posB == null || negB == null) continue;

        const { html: bandHtml, hi: hiPos, lo: loBand } = renderCalibBandBi(userMean, posB, posC, posD, negB, negC, negD);
        const hiNeg = Math.abs(loBand);
        const step  = 0.001;

        const sliderRow = (key, th, label, max) => {
          const v = current[key] ?? 0;
          return `
            <div class="calib-slider-row">
              <span class="calib-slider-label cband-label-${th.split('-')[1]}">${label}</span>
              <input class="calib-range" type="range"
                data-key="${key}" data-thresh="${th}"
                min="0" max="${max.toFixed(3)}" step="${step}" value="${v}"/>
              <input class="calib-input" type="number"
                data-key="${key}" data-thresh="${th}"
                step="${step}" value="${v.toFixed(3)}"/>
            </div>`;
        };

        html += `
          <div class="calib-card" data-bidir="1">
            <div class="calib-card-header">
              <span class="calib-card-title">${g.title}</span>
              ${userMean != null ? `<span class="calib-card-mean">Avg: ${fmt(userMean, g.unit)}</span>` : ''}
            </div>
            ${bandHtml}
            <div class="calib-bi-dir-labels">
              <span>← ${g.negativeLabel}</span>
              <span>${g.positiveLabel} →</span>
            </div>
            <p class="calib-bi-section">← ${g.negativeLabel} thresholds</p>
            <div class="calib-sliders">
              ${sliderRow(nbKey, 'neg-b', 'Grade B', hiNeg)}
              ${sliderRow(ncKey, 'neg-c', 'Grade C', hiNeg)}
              ${sliderRow(ndKey, 'neg-d', 'Grade D', hiNeg)}
            </div>
            <p class="calib-bi-section">${g.positiveLabel} thresholds →</p>
            <div class="calib-sliders">
              ${sliderRow(pbKey, 'pos-b', 'Grade B', hiPos)}
              ${sliderRow(pcKey, 'pos-c', 'Grade C', hiPos)}
              ${sliderRow(pdKey, 'pos-d', 'Grade D', hiPos)}
            </div>
          </div>`;

      } else {
        // ── Standard unidirectional card ───────────────────────────────────
        const [bKey, cKey, dKey] = g.keys;
        const bVal = current[bKey], cVal = current[cKey], dVal = current[dKey];
        if (bVal == null) continue;

        const isSmall = Math.abs(bVal) < 1;
        const step    = isSmall ? 0.001 : 0.5;
        const { html: bandHtml, lo, hi } = renderCalibBand(g.lowerIsWorse, userMean, bVal, cVal, dVal);

        html += `
          <div class="calib-card">
            <div class="calib-card-header">
              <span class="calib-card-title">${g.title}</span>
              ${userMean != null ? `<span class="calib-card-mean">Recorded avg: ${fmt(userMean, g.unit)}</span>` : ''}
            </div>
            ${bandHtml}
            <div class="calib-sliders">
              ${[{ key: bKey, th: 'b', label: 'Grade B' }, { key: cKey, th: 'c', label: 'Grade C' }, { key: dKey, th: 'd', label: 'Grade D' }].map(({ key, th, label }) => {
                const v = current[key] ?? 0;
                return `
                  <div class="calib-slider-row">
                    <span class="calib-slider-label cband-label-${th}">${label}</span>
                    <input class="calib-range" type="range"
                      data-key="${key}" data-thresh="${th}"
                      min="${lo}" max="${hi}" step="${step}" value="${v}"/>
                    <input class="calib-input" type="number"
                      data-key="${key}" data-thresh="${th}"
                      step="${step}" value="${fmt(v, '')}"/>
                    ${g.unit ? `<span class="calib-input-unit">${g.unit}</span>` : ''}
                  </div>`;
              }).join('')}
            </div>
          </div>`;
      }
    }
  }

  html += `
    <div style="display:flex;gap:8px;margin-top:4px;flex-wrap:wrap">
      <button class="btn-primary" id="thresh-apply-btn">Save Changes</button>
      <button class="btn-ghost"   id="thresh-reset-btn">Reset to Defaults</button>
    </div>
  `;
  container.innerHTML = html;

  // Test filter tab switching
  container.querySelectorAll('.thresh-filter-btn:not(.thresh-view-btn)').forEach(btn =>
    btn.addEventListener('click', () => renderThresholdSliders(container, userMeans, btn.dataset.filter, 'all'))
  );
  // View filter tab switching — preserve active test filter
  container.querySelectorAll('.thresh-view-btn').forEach(btn =>
    btn.addEventListener('click', () => renderThresholdSliders(container, userMeans, activeFilter, btn.dataset.view))
  );

  // Wire sliders ↔ number inputs with live band refresh
  container.querySelectorAll('.calib-card').forEach(card => {
    const refresh = card.dataset.bidir ? () => refreshBandBi(card) : () => refreshBand(card);
    card.querySelectorAll('.calib-range').forEach(rangeEl => {
      const th    = rangeEl.dataset.thresh;
      const numEl = card.querySelector(`.calib-input[data-thresh="${th}"]`);
      const small = Math.abs(parseFloat(rangeEl.value)) < 1;
      rangeEl.addEventListener('input', () => {
        if (numEl) numEl.value = small ? parseFloat(rangeEl.value).toFixed(3) : parseFloat(rangeEl.value).toFixed(1);
        refresh();
      });
      numEl?.addEventListener('input', () => { rangeEl.value = numEl.value; refresh(); });
    });
  });

  document.getElementById('thresh-apply-btn')?.addEventListener('click', () => {
    const updates = {};
    container.querySelectorAll('.calib-input').forEach(inp => {
      const v = parseFloat(inp.value);
      if (!isNaN(v)) updates[inp.dataset.key] = v;
    });
    try {
      saveThresholdOverrides(updates);
      showToast('Thresholds saved');
    } catch { showToast('Failed to save', 'error'); }
  });

  document.getElementById('thresh-reset-btn')?.addEventListener('click', () => {
    try {
      localStorage.removeItem('ms_thresholds');
      showToast('Thresholds reset to defaults');
      renderThresholdSliders(container, userMeans, activeFilter, activeView);
    } catch { showToast('Failed to reset', 'error'); }
  });
}

/**
 * Compute calibration groups from captured stats.
 * Left/right variants with the same title are averaged into one group.
 * Returns [{title, unit, lowerIsWorse, userMean, thresholds:[{key,label,current,suggested}]}]
 */
function computeCalibrationSuggestions(stats, screenType, sensitivity) {
  const m = SENS_MULT[sensitivity] || 1.0;
  const current = getThresholds();
  const groupMap = new Map(); // title → { group, means[] }

  for (const stat of stats) {
    const fn = CALIBRATION_MAP[stat.field];
    if (!fn || stat.mean == null) continue;
    const group = fn(screenType);
    if (!groupMap.has(group.title)) groupMap.set(group.title, { group, means: [] });
    groupMap.get(group.title).means.push(stat.mean);
  }

  return Array.from(groupMap.values()).map(({ group, means }) => {
    const avgMean = means.reduce((a, b) => a + b, 0) / means.length;
    const baseline = group.absRef ? Math.abs(avgMean) : avgMean;
    const thresholds = group.keys.map((key, i) => ({
      key,
      label: ['Grade B', 'Grade C', 'Grade D'][i],
      current: current[key] ?? null,
      suggested: group.lowerIsWorse
        ? baseline - group.offsets[i] * m
        : baseline + group.offsets[i] * m,
    }));
    return { title: group.title, unit: group.unit, lowerIsWorse: group.lowerIsWorse, userMean: avgMean, thresholds };
  });
}

/**
 * Render a horizontal grade-band for a calibration metric.
 * Returns { html, lo, hi } — lo/hi are the display scale used for range slider min/max.
 * bSug/cSug/dSug are the initial (suggested) threshold positions shown on the band.
 */
function renderCalibBand(lowerIsWorse, userMean, bSug, cSug, dSug) {
  if (bSug == null || cSug == null || dSug == null) return { html: '', lo: 0, hi: 1 };
  let lo, hi;
  if (lowerIsWorse) {
    hi = Math.max(bSug * 1.35, userMean != null ? userMean * 1.2 : bSug * 1.35);
    lo = Math.min(dSug * 0.6,  userMean != null ? userMean * 0.75 : dSug * 0.6);
  } else {
    lo = 0;
    hi = Math.max(dSug * 1.5, userMean != null ? userMean * 1.3 : dSug * 1.5, dSug + 0.001);
  }
  const range = hi - lo;
  if (range <= 0) return { html: '', lo, hi };
  const pct = v => Math.max(0, Math.min(100, ((v - lo) / range) * 100));

  const zones = lowerIsWorse
    ? [{ c: 'd', f: lo, t: dSug }, { c: 'c', f: dSug, t: cSug }, { c: 'b', f: cSug, t: bSug }, { c: 'a', f: bSug, t: hi }]
    : [{ c: 'a', f: lo, t: bSug }, { c: 'b', f: bSug, t: cSug }, { c: 'c', f: cSug, t: dSug }, { c: 'd', f: dSug, t: hi }];

  const zoneHtml = zones.map(({ c, f, t }) => {
    const l = pct(f), w = Math.max(0, pct(t) - l);
    return `<div class="cband-zone cband-${c}" data-zone="${c}" style="left:${l.toFixed(1)}%;width:${w.toFixed(1)}%"></div>`;
  }).join('');

  // Thin tick lines showing current threshold positions (updated by refreshBand)
  const tickHtml = [['b', bSug], ['c', cSug], ['d', dSug]].map(([k, v]) =>
    `<div class="cband-tick cband-tick-${k}" data-thresh-tick="${k}" style="left:${pct(v).toFixed(1)}%"></div>`
  ).join('');

  const markerHtml = userMean != null
    ? `<div class="cband-marker" style="left:${pct(userMean).toFixed(1)}%"></div>`
    : '';

  const html = `<div class="calib-band" aria-hidden="true"
    data-lo="${lo}" data-hi="${hi}" data-liw="${lowerIsWorse ? 1 : 0}"
    >${zoneHtml}${tickHtml}${markerHtml}</div>`;
  return { html, lo, hi };
}

/** Update band zones and tick lines in-place when slider values change. */
function refreshBand(card) {
  const band = card.querySelector('.calib-band');
  if (!band) return;
  const lo  = parseFloat(band.dataset.lo);
  const hi  = parseFloat(band.dataset.hi);
  const liw = band.dataset.liw === '1';
  const range = hi - lo;
  if (range <= 0) return;
  const pct = v => Math.max(0, Math.min(100, ((v - lo) / range) * 100));

  const bVal = parseFloat(card.querySelector('.calib-input[data-thresh="b"]')?.value);
  const cVal = parseFloat(card.querySelector('.calib-input[data-thresh="c"]')?.value);
  const dVal = parseFloat(card.querySelector('.calib-input[data-thresh="d"]')?.value);
  if (isNaN(bVal) || isNaN(cVal) || isNaN(dVal)) return;

  const zones = liw
    ? [{ z: 'd', f: lo, t: dVal }, { z: 'c', f: dVal, t: cVal }, { z: 'b', f: cVal, t: bVal }, { z: 'a', f: bVal, t: hi }]
    : [{ z: 'a', f: lo, t: bVal }, { z: 'b', f: bVal, t: cVal }, { z: 'c', f: cVal, t: dVal }, { z: 'd', f: dVal, t: hi }];

  for (const { z, f, t } of zones) {
    const el = band.querySelector(`[data-zone="${z}"]`);
    if (!el) continue;
    const l = pct(f), w = Math.max(0, pct(t) - l);
    el.style.left  = `${l.toFixed(1)}%`;
    el.style.width = `${w.toFixed(1)}%`;
  }
  for (const [k, val] of [['b', bVal], ['c', cVal], ['d', dVal]]) {
    const tick = band.querySelector(`[data-thresh-tick="${k}"]`);
    if (tick) tick.style.left = `${pct(val).toFixed(1)}%`;
  }
}

/**
 * Render a bidirectional grade-band (e.g. Varus ← | A | → Valgus).
 * negB/C/D are threshold magnitudes for the negative side (stored positive).
 * posB/C/D are thresholds for the positive side.
 * Returns { html, lo, hi } where lo < 0 and hi > 0.
 */
function renderCalibBandBi(userMean, posB, posC, posD, negB, negC, negD) {
  if (posB == null || negB == null) return { html: '', lo: -1, hi: 1 };
  const hiPos = Math.max(posD * 1.5, posD + 0.02, userMean > 0 ? userMean * 1.3 : 0, 0.01);
  const hiNeg = Math.max(negD * 1.5, negD + 0.02, userMean < 0 ? Math.abs(userMean) * 1.3 : 0, 0.01);
  const lo = -hiNeg, hi = hiPos;
  const range = hi - lo;
  if (range <= 0) return { html: '', lo, hi };
  const pct = v => Math.max(0, Math.min(100, ((v - lo) / range) * 100));

  // 7 zones left-to-right: neg-d, neg-c, neg-b, a, pos-b, pos-c, pos-d
  const zones = [
    { z: 'neg-d', grade: 'd', f: lo,    t: -negD },
    { z: 'neg-c', grade: 'c', f: -negD, t: -negC },
    { z: 'neg-b', grade: 'b', f: -negC, t: -negB },
    { z: 'a',     grade: 'a', f: -negB, t:  posB },
    { z: 'pos-b', grade: 'b', f:  posB, t:  posC },
    { z: 'pos-c', grade: 'c', f:  posC, t:  posD },
    { z: 'pos-d', grade: 'd', f:  posD, t:  hi   },
  ];
  const zoneHtml = zones.map(({ z, grade, f, t }) => {
    const l = pct(f), w = Math.max(0, pct(t) - l);
    return `<div class="cband-zone cband-${grade}" data-zone="${z}" style="left:${l.toFixed(1)}%;width:${w.toFixed(1)}%"></div>`;
  }).join('');

  const tickHtml = [
    ['neg-b', -negB], ['neg-c', -negC], ['neg-d', -negD],
    ['pos-b',  posB], ['pos-c',  posC], ['pos-d',  posD],
  ].map(([k, v]) =>
    `<div class="cband-tick" data-thresh-tick="${k}" style="left:${pct(v).toFixed(1)}%"></div>`
  ).join('');

  const zeroHtml = `<div class="cband-zero" style="left:${pct(0).toFixed(1)}%"></div>`;
  const markerHtml = userMean != null
    ? `<div class="cband-marker" style="left:${pct(userMean).toFixed(1)}%"></div>`
    : '';

  const html = `<div class="calib-band calib-band-bi" aria-hidden="true"
    data-lo="${lo}" data-hi="${hi}"
    >${zoneHtml}${tickHtml}${zeroHtml}${markerHtml}</div>`;
  return { html, lo, hi };
}

/** Update a bidirectional band in-place when slider values change. */
function refreshBandBi(card) {
  const band = card.querySelector('.calib-band-bi');
  if (!band) return;
  const lo    = parseFloat(band.dataset.lo);
  const hi    = parseFloat(band.dataset.hi);
  const range = hi - lo;
  if (range <= 0) return;
  const pct = v => Math.max(0, Math.min(100, ((v - lo) / range) * 100));
  const get = th => parseFloat(card.querySelector(`.calib-input[data-thresh="${th}"]`)?.value ?? 'NaN');

  const negB = get('neg-b'), negC = get('neg-c'), negD = get('neg-d');
  const posB = get('pos-b'), posC = get('pos-c'), posD = get('pos-d');
  if ([negB, negC, negD, posB, posC, posD].some(isNaN)) return;

  const zones = [
    { z: 'neg-d', f: lo,    t: -negD },
    { z: 'neg-c', f: -negD, t: -negC },
    { z: 'neg-b', f: -negC, t: -negB },
    { z: 'a',     f: -negB, t:  posB },
    { z: 'pos-b', f:  posB, t:  posC },
    { z: 'pos-c', f:  posC, t:  posD },
    { z: 'pos-d', f:  posD, t:  hi   },
  ];
  for (const { z, f, t } of zones) {
    const el = band.querySelector(`[data-zone="${z}"]`);
    if (!el) continue;
    const l = pct(f), w = Math.max(0, pct(t) - l);
    el.style.left  = `${l.toFixed(1)}%`;
    el.style.width = `${w.toFixed(1)}%`;
  }
  for (const [k, v] of [['neg-b', -negB], ['neg-c', -negC], ['neg-d', -negD],
                         ['pos-b',  posB], ['pos-c',  posC], ['pos-d',  posD]]) {
    const tick = band.querySelector(`[data-thresh-tick="${k}"]`);
    if (tick) tick.style.left = `${pct(v).toFixed(1)}%`;
  }
}

function renderCalibrationPanel(data, containerEl) {
  const container = containerEl ?? document.getElementById('calibration-panel');
  if (!container) return;

  let sensitivity = 'normal';

  function fmt(v, unit = '') {
    if (v == null) return '—';
    const s = Math.abs(v) < 1 ? v.toFixed(3) : v.toFixed(1);
    return unit ? s + unit : s;
  }

  function drawPanel() {
    const groups = computeCalibrationSuggestions(data.stats, data.screen_type, sensitivity);

    if (groups.length === 0) {
      container.innerHTML = `<p class="calib-empty">No calibratable metrics captured for this recording. Try a lateral view for sagittal metrics (tibial angle, trunk lean), or anterior for frontal-plane metrics (valgus, pelvic tilt).</p>`;
      return;
    }

    let html = `
      <div class="sens-row">
        <span class="sens-label">Sensitivity</span>
        <div class="sens-btns">
          ${['strict', 'normal', 'lenient'].map(s =>
            `<button class="sens-btn${sensitivity === s ? ' active' : ''}" data-sens="${s}">${s[0].toUpperCase() + s.slice(1)}</button>`
          ).join('')}
        </div>
      </div>
      <p class="sens-desc-text">${SENS_DESC[sensitivity]}</p>
    `;

    for (const g of groups) {
      const [bT, cT, dT] = g.thresholds;
      const isSmall = Math.abs(bT.suggested) < 1;
      const step = isSmall ? 0.001 : 0.5;
      const { html: bandHtml, lo, hi } = renderCalibBand(g.lowerIsWorse, g.userMean, bT.suggested, cT.suggested, dT.suggested);

      html += `
        <div class="calib-card">
          <div class="calib-card-header">
            <span class="calib-card-title">${g.title}</span>
            <span class="calib-card-mean">Your avg: ${fmt(g.userMean, g.unit)}</span>
          </div>
          ${bandHtml}
          <div class="calib-sliders">
            ${g.thresholds.map((t, i) => {
              const th = 'bcd'[i];
              return `
                <div class="calib-slider-row">
                  <span class="calib-slider-label cband-label-${th}">${t.label}</span>
                  <input class="calib-range" type="range"
                    data-key="${t.key}" data-thresh="${th}"
                    min="${lo}" max="${hi}" step="${step}" value="${t.suggested}"/>
                  <input class="calib-input" type="number"
                    data-key="${t.key}" data-thresh="${th}"
                    step="${step}" value="${fmt(t.suggested, '')}"/>
                  ${g.unit ? `<span class="calib-input-unit">${g.unit}</span>` : ''}
                </div>
              `;
            }).join('')}
          </div>
          <div class="calib-cur-row">
            ${g.thresholds.map(t => `<span class="calib-cur-item">Saved ${t.label}: ${fmt(t.current, g.unit)}</span>`).join('')}
          </div>
        </div>
      `;
    }

    html += `<button class="btn-primary" id="apply-calib-btn" style="margin-top:12px">Apply Calibration</button>`;
    container.innerHTML = html;

    // Wire up sliders ↔ number inputs with live band refresh
    container.querySelectorAll('.calib-card').forEach(card => {
      card.querySelectorAll('.calib-range').forEach(rangeEl => {
        const th = rangeEl.dataset.thresh;
        const numEl = card.querySelector(`.calib-input[data-thresh="${th}"]`);
        const small = Math.abs(parseFloat(rangeEl.value)) < 1;
        rangeEl.addEventListener('input', () => {
          if (numEl) numEl.value = small ? parseFloat(rangeEl.value).toFixed(3) : parseFloat(rangeEl.value).toFixed(1);
          refreshBand(card);
        });
        numEl?.addEventListener('input', () => {
          rangeEl.value = numEl.value;
          refreshBand(card);
        });
      });
    });

    container.querySelectorAll('.sens-btn').forEach(btn =>
      btn.addEventListener('click', () => { sensitivity = btn.dataset.sens; drawPanel(); })
    );

    document.getElementById('apply-calib-btn').addEventListener('click', () => {
      const updates = {};
      container.querySelectorAll('.calib-input').forEach(inp => {
        const v = parseFloat(inp.value);
        if (!isNaN(v)) updates[inp.dataset.key] = v;
      });
      try {
        saveThresholdOverrides(updates);
        showToast('Thresholds calibrated from recording');
        drawPanel();
      } catch {
        showToast('Failed to apply', 'error');
      }
    });
  }

  drawPanel();
}

// ── Report ───────────────────────────────────────────────

const RECOMMENDATIONS = {
  'Knee Valgus': {
    what: 'Your knee is collapsing inward (toward the midline) during the movement.',
    means: 'This places excess stress on the knee ligaments and cartilage. It often indicates weakness in the glutes or hip abductors, and/or tightness in the hip flexors.',
    tips: [
      'Strengthen glutes: clamshells, side-lying hip abduction, glute bridges, hip thrusts',
      'Add lateral band walks and monster walks to build hip stability',
      'Practice single-leg squats in front of a mirror to improve knee tracking awareness',
      'Check ankle mobility — limited dorsiflexion can force knees inward',
    ],
  },
  'Forward Trunk Lean': {
    what: 'Your upper body is leaning forward more than expected during the movement.',
    means: 'Excessive forward lean can increase load on the lower back and may indicate tight hip flexors, limited ankle mobility, or weakness in the core and posterior chain.',
    tips: [
      'Strengthen your core: planks, dead bugs, Pallof press',
      'Improve ankle dorsiflexion with calf stretches and ankle mobility drills',
      'Stretch hip flexors with couch stretches and lunging hip flexor stretches',
      'Practise goblet squats to reinforce an upright torso',
    ],
  },
  'Lateral Trunk Shift': {
    what: 'Your shoulders are shifting to one side rather than staying centred over your hips.',
    means: 'A lateral shift can signal unilateral hip weakness, leg-length discrepancy, or pain-avoidance behaviour. It concentrates load on one side of the spine.',
    tips: [
      'Strengthen the hip abductors on the weak side: side-lying raises, cable hip abduction',
      'Check for and address any leg-length difference with a physiotherapist',
      'Single-leg balance and single-leg deadlift progressions help correct asymmetry',
    ],
  },
  'Heel Rise': {
    what: 'Your heel is lifting off the floor, or your ankle is not bending enough during the movement.',
    means: 'Limited ankle dorsiflexion is often the culprit. This forces compensations upstream — knees cave in, trunk leans forward, or the lower back rounds.',
    tips: [
      'Daily calf and Achilles stretches (both straight-knee and bent-knee)',
      'Ankle circles, banded ankle mobilisation, and wall ankle stretches',
      'Elevate your heels temporarily while you build mobility',
      'Consider manual therapy if mobility does not improve after 4–6 weeks',
    ],
  },
  'Dorsiflexion': {
    what: 'Your ankle is not bending enough during the movement.',
    means: 'Restricted ankle dorsiflexion limits how far your knee can travel over your toes. This forces the heel up or the trunk to lean forward to compensate.',
    tips: [
      'Perform daily ankle mobility drills: wall ankle stretches, banded joint mobilisation',
      'Foam roll and stretch the calf and Achilles complex',
      'Work on soft tissue release of the peroneals and anterior shin muscles',
    ],
  },
  'Pelvic Tilt': {
    what: 'One side of your pelvis is dropping lower than the other during the movement.',
    means: 'This is often a sign of hip abductor weakness (Trendelenburg sign) on the standing or loaded leg. It can also indicate a leg-length difference.',
    tips: [
      'Strengthen hip abductors: clamshells, side-lying raises, hip thrusts with band',
      'Single-leg balance training and single-leg deadlifts to build stability',
      'Consult a physiotherapist if the pelvic drop is consistent and pronounced',
    ],
  },
  'Lateral Spinal Flexion': {
    what: 'Your spine is bending sideways during the movement.',
    means: 'Side-bending of the spine during loading can indicate lateral core weakness or a pain avoidance pattern. It increases asymmetric compressive forces on the discs.',
    tips: [
      'Strengthen the lateral core: side planks, Copenhagen planks, suitcase carries',
      'Address any hip tightness that may cause the trunk to deviate',
      'Unilateral exercises (single-arm carries, split squats) help expose and correct asymmetry',
    ],
  },
  'Spinal Segmental Curvature': {
    what: 'There is an increased curve (bend) detected between your upper and lower back segments.',
    means: 'This may reflect thoracic kyphosis (rounding in the upper back) or lumbar lordosis. Sustained postures like desk work can reinforce these patterns over time.',
    tips: [
      'Thoracic extension mobility work: foam rolling the thoracic spine, cat-cow stretches',
      'Strengthen the lower and middle trapezius: face pulls, rows, Y-T-W exercises',
      'Work on hip flexor length to reduce anterior pelvic tilt and lumbar compensation',
      'Consider a posture assessment with a physiotherapist or chiropractor',
    ],
  },
  'Head Forward Posture': {
    what: 'Your head is positioned noticeably in front of your shoulders.',
    means: 'Forward head posture increases the effective weight the neck must support. It is commonly associated with tight upper traps and pec minor, and weak deep neck flexors.',
    tips: [
      'Chin tucks: 3 × 10–15 reps daily to strengthen deep neck flexors',
      'Stretch the upper traps, scalenes, and pec minor',
      'Strengthen mid/lower traps and rhomboids: face pulls, band pull-aparts, rows',
      'Review your workstation setup — screen height and seating posture matter',
    ],
  },
  'Upper Trunk Flexion': {
    what: 'Your upper back (thoracic spine) is rounded or flexed forward more than expected.',
    means: 'Thoracic kyphosis or poor upper-back mobility can restrict overhead movement and increase load on the cervical spine and shoulders.',
    tips: [
      'Thoracic spine mobilisation: foam roller extensions, thoracic rotation stretches',
      'Strengthen upper-back postural muscles: face pulls, band pull-aparts',
      'Overhead mobility work: lat stretches, doorway shoulder stretches',
    ],
  },
  'Asymmetry': {
    what: 'There is a meaningful difference between the left and right side of the movement.',
    means: 'Bilateral asymmetry can reflect an old injury, muscle imbalance, or habitual movement pattern. Left–right imbalances increase injury risk over time, especially under load.',
    tips: [
      'Include unilateral exercises in your training: single-leg squats, split squats, single-arm rows',
      'Start unilateral sets with your weaker side and match reps on the stronger side',
      'Video yourself from the front to monitor symmetry over time',
      'Consider a professional movement screen with a physiotherapist or strength coach',
    ],
  },
  'Swing Phase Knee Flexion': {
    what: 'Your knee is not bending enough during the swing (airborne) phase of your walk.',
    means: 'Reduced swing-phase knee flexion is often called a stiff-legged or antalgic gait. It may reflect pain avoidance, quadriceps weakness, or restricted knee range of motion.',
    tips: [
      'Knee flexion mobility work: prone heel-to-glute stretches, supine knee bends',
      'Hamstring strengthening: leg curls, Nordic curls, Romanian deadlifts',
      'Gait retraining: conscious cues to "kick your heel up" during swing',
      'Consult a physiotherapist if pain is limiting knee bend during walking',
    ],
  },
  'Forward Trunk Lean (Gait)': {
    what: 'Your upper body is leaning forward more than expected while walking.',
    means: 'Excessive trunk lean during gait is often linked to hip extensor weakness, tight hip flexors, or an antalgic posture to avoid pain at heel strike.',
    tips: [
      'Hip extensor strengthening: glute bridges, hip thrusts, cable pull-throughs',
      'Stretch hip flexors: couch stretch, kneeling hip flexor stretch',
      'Core stability work: dead bugs, Pallof press, anti-rotation exercises',
      'Walk tall — imagine a string pulling the crown of your head upward',
    ],
  },
  'Ankle Dorsiflexion (Gait)': {
    what: 'Your ankle is not bending forward enough during the mid-stance phase of your walk.',
    means: 'Restricted ankle dorsiflexion limits forward tibial progression, reducing push-off power and forcing compensations higher up the kinetic chain.',
    tips: [
      'Daily calf and Achilles stretching — both straight-knee and bent-knee variations',
      'Banded ankle mobilisation and wall ankle stretches',
      'Soft tissue work on the calf, Achilles, and plantar fascia',
      'Consider orthotics or heel lifts as a short-term aid while building mobility',
    ],
  },
};

function getRecommendationInfo(findingName) {
  for (const [keyword, info] of Object.entries(RECOMMENDATIONS)) {
    if (findingName.includes(keyword)) return info;
  }
  return null;
}

function generateSummary(data) {
  const sev = data.worst_severity;
  const count = data.findings.length;
  const screenName = data.screen_name || 'movement screen';

  const name = getUserFirstName();
  const you  = name ? name : null; // used for personalised openers

  if (sev === 'A' || sev === 'none') {
    return (you ? `Great work, ${you}! ` : '') +
      `Your ${screenName} showed no significant compensation patterns. Your movement quality looks great — keep up the good work and continue monitoring over time.`;
  }

  const sevText = { B: 'minimal', C: 'minor', D: 'moderate', E: 'significant', F: 'notable', mild: 'minor', moderate: 'moderate', severe: 'notable' }[sev] || sev;
  const findingNames = data.findings.map(f => f.name.replace(/ \(.*\)$/, '')).filter((v, i, a) => a.indexOf(v) === i);
  const listText = findingNames.length <= 2
    ? findingNames.join(' and ')
    : findingNames.slice(0, 2).join(', ') + ` and ${findingNames.length - 2} other area${findingNames.length - 2 > 1 ? 's' : ''}`;

  return `Your ${screenName} identified ${count} compensation pattern${count !== 1 ? 's' : ''}, with ${sevText} concerns in: ${listText}. These findings are not a diagnosis — they highlight areas to focus on in your training and mobility work. Use the recommendations below as a starting point, and consider working with a qualified physiotherapist or movement coach for a personalised programme.`;
}

function renderReport(data, source) {
  const sev   = data.worst_severity;
  const color = SEV_COLOR[sev];
  const icon = { A: '✓', B: '~', C: '~', D: '!', E: '▲', F: '▲', none: '✓', mild: '~', moderate: '!', severe: '▲' }[sev] ?? '?';
  const grade = {
    A: 'Excellent', B: 'Good — minimal notes', C: 'Good — minor notes',
    D: 'Fair — attention needed', E: 'Fair — significant concerns', F: 'Needs improvement',
    none: 'Excellent', mild: 'Good — minor notes', moderate: 'Fair — attention needed', severe: 'Needs improvement',
  }[sev] ?? sev;
  const gradeDesc = {
    A: 'No significant compensations detected.',
    B: 'Minimal compensations detected — keep monitoring.',
    C: 'Small compensations present — address in your routine.',
    D: 'Moderate compensations found — prioritise the recommendations below.',
    E: 'Significant compensations found — prioritise the recommendations below.',
    F: 'Significant compensations found — consider professional guidance.',
    none: 'No significant compensations detected.',
    mild: 'Small compensations present — address in your routine.',
    moderate: 'Moderate compensations found — prioritise the recommendations below.',
    severe: 'Significant compensations found — consider professional guidance.',
  }[sev] ?? '';

  const dateStr = data.recorded_at
    ? new Date(data.recorded_at).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' })
    : new Date().toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' });

  let html = `<div class="report-wrap">`;

  // Masthead
  html += `
    <div class="report-masthead">
      <div class="report-logo-row">
        <span class="report-logo-mark" aria-hidden="true"></span>
        <span>MovementScreen</span>
      </div>
      <h2>Movement Assessment Report</h2>
      <p>${data.screen_name} · ${ANGLE_LABEL[data.camera_angle] ?? data.camera_angle} view · ${dateStr}</p>
    </div>
  `;

  // Grade
  html += `
    <div class="card" style="margin-bottom:16px">
      <div class="report-grade-row">
        <div class="report-grade-circle" style="color:${color};border-color:${color}">${icon}</div>
        <div class="report-grade-text">
          <h3>${grade}</h3>
          <p>${gradeDesc}</p>
        </div>
      </div>
    </div>
  `;

  // Summary
  html += `
    <p class="report-section-title">Summary</p>
    <div class="report-summary-card">${generateSummary(data)}</div>
  `;

  // Findings
  html += `<p class="report-section-title">Findings &amp; Recommendations</p>`;

  if (data.findings.length === 0) {
    html += `
      <div class="report-no-findings">
        <span class="icon">✓</span>
        <p>No compensation patterns were detected in this assessment.</p>
      </div>
    `;
  } else {
    for (const f of data.findings) {
      const c    = SEV_COLOR[f.severity];
      const info = getRecommendationInfo(f.name);
      html += `
        <div class="report-finding" style="--border-color:${c}">
          <div class="report-finding-header">
            <span class="severity-badge" style="background:${c}">${SEV_LABEL[f.severity]}</span>
            <span class="report-finding-name">${f.name}</span>
          </div>
          ${info ? `<p class="report-what">${info.what}</p>` : `<p class="report-what">${f.description}</p>`}
          ${f.metric_value != null ? `<p style="font-size:12px;color:var(--text-3);margin-bottom:8px">${f.metric_label}: ${typeof f.metric_value === 'number' ? f.metric_value.toFixed(1) : f.metric_value}</p>` : ''}
          ${info ? `
            <p class="report-tips-title">What to do</p>
            <ul class="report-tips">${info.tips.map(t => `<li>${t}</li>`).join('')}</ul>
          ` : ''}
        </div>
      `;
    }
  }

  // Stats table
  if (data.stats && data.stats.length > 0) {
    html += `
      <p class="report-section-title">Measurement Data</p>
      <table class="report-stats-table">
        <thead><tr><th>Measurement</th><th>Min</th><th>Mean</th><th>Max</th></tr></thead>
        <tbody>
          ${data.stats.map(s => { const u = ['left_knee_frontal_angle','right_knee_frontal_angle','lateral_trunk_shift','head_forward_offset'].includes(s.field) ? '' : '°'; return `<tr><td>${s.name}</td><td>${s.min}${u}</td><td>${s.mean}${u}</td><td>${s.max}${u}</td></tr>`; }).join('')}
        </tbody>
      </table>
    `;
  }

  // Disclaimer
  html += `
    <p class="report-disclaimer">
      <strong>Disclaimer:</strong> This report is generated automatically from video-based pose estimation and is intended for informational and training purposes only. It is not a medical diagnosis. Measurement accuracy depends on camera angle, lighting, and body visibility. Consult a qualified physiotherapist, sports medicine physician, or movement specialist before making changes to your training or rehabilitation programme.
    </p>
  `;

  // Actions
  html += `
    <div class="report-actions">
      <button class="btn-primary" id="report-print-btn">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 6 2 18 2 18 9"/><path d="M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"/><rect x="6" y="14" width="12" height="8"/></svg>
        Print / Save PDF
      </button>
      <button class="btn-ghost" id="report-back-btn">← Back</button>
    </div>
  </div>`;

  views.report.innerHTML = html;
  views.report.scrollTop = 0;
  document.getElementById('report-print-btn').addEventListener('click', () => window.print());
  document.getElementById('report-back-btn').addEventListener('click', source === 'history' ? loadHistory : () => showView('results'));
  showView('report');
}

// ── Personalization ───────────────────────────────────────

/** Returns the user's first name, or null if none saved. */
function getUserFirstName() {
  const name = (getProfile().name || '').trim();
  return name ? name.split(/\s+/)[0] : null;
}

/** Time-appropriate greeting with optional name. */
function buildGreeting(name) {
  const h = new Date().getHours();
  const tod = h < 12 ? 'Good morning' : h < 17 ? 'Good afternoon' : 'Good evening';
  return name ? `${tod}, ${name}` : tod;
}

/** Refresh the setup-view hero text with personalized greeting + reminder banner. */
function updateSetupHero() {
  const heroH1 = document.querySelector('#view-setup .hero h1');
  const heroP  = document.querySelector('#view-setup .hero p');
  if (!heroH1 || !heroP) return;
  const name = getUserFirstName();
  heroH1.innerHTML = name ? buildGreeting(name) : 'Movement<br/>Analysis';
  heroP.textContent = 'Choose an assessment to get started.';
}

// ── Reminder settings ─────────────────────────────────────
const REMINDER_KEY = 'ms_reminder';
const REMINDER_FREQUENCIES = [
  { label: 'Daily',       days: 1  },
  { label: '2 days',      days: 2  },
  { label: 'Weekly',      days: 7  },
  { label: '2 weeks',     days: 14 },
  { label: 'Monthly',     days: 30 },
];

function getReminderSettings() {
  try { return { enabled: false, frequencyDays: 7, lastAssessmentAt: null, ...JSON.parse(localStorage.getItem(REMINDER_KEY) || '{}') }; }
  catch { return { enabled: false, frequencyDays: 7, lastAssessmentAt: null }; }
}
function saveReminderSettings(s) {
  try { localStorage.setItem(REMINDER_KEY, JSON.stringify(s)); } catch {}
}

/** Compute days since last assessment. Returns null if unknown. */
function daysSinceLastAssessment(settings) {
  const ts = settings.lastAssessmentAt;
  if (!ts) return null;
  return Math.floor((Date.now() - new Date(ts).getTime()) / 86400000);
}

/** Format the next-due date string for display. */
function nextDueLabel(settings) {
  const ts = settings.lastAssessmentAt;
  if (!ts) return 'Now';
  const nextMs = new Date(ts).getTime() + settings.frequencyDays * 86400000;
  const diff = Math.ceil((nextMs - Date.now()) / 86400000);
  if (diff <= 0) return 'Now (overdue)';
  if (diff === 1) return 'Tomorrow';
  return `In ${diff} days`;
}

/** Show an in-app reminder banner on the setup view if the user is overdue. */
async function checkAndShowReminder() {
  const settings = getReminderSettings();
  if (!settings.enabled) return;

  // Populate lastAssessmentAt from IndexedDB if not cached
  if (!settings.lastAssessmentAt) {
    try {
      const recent = await getAssessments(1);
      if (recent.length) {
        settings.lastAssessmentAt = recent[0].recorded_at;
        saveReminderSettings(settings);
      }
    } catch { /* offline / no DB — skip */ }
  }

  const days = daysSinceLastAssessment(settings);
  const overdue = days === null || days >= settings.frequencyDays;
  if (!overdue) return;

  // Inject banner into setup view hero
  const hero = document.querySelector('#view-setup .hero');
  if (hero && !document.getElementById('reminder-banner')) {
    const name = getUserFirstName();
    const msg = days === null
      ? `Time to start your movement screens${name ? `, ${name}` : ''}!`
      : `It's been ${days} day${days !== 1 ? 's' : ''} since your last assessment${name ? `, ${name}` : ''}.`;
    const banner = document.createElement('div');
    banner.id = 'reminder-banner';
    banner.className = 'reminder-banner';
    banner.innerHTML = `
      <div class="reminder-banner-inner">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.73 21a2 2 0 0 1-3.46 0"/></svg>
        <span>${msg} Time for your next screen.</span>
        <button class="reminder-dismiss" aria-label="Dismiss">✕</button>
      </div>
    `;
    banner.querySelector('.reminder-dismiss').addEventListener('click', () => {
      banner.remove();
      // Snooze: update lastAssessmentAt to now so it won't fire again until next cycle
      saveReminderSettings({ ...getReminderSettings(), lastAssessmentAt: new Date().toISOString() });
    });
    hero.after(banner);
  }

  // Browser notification (if permission granted)
  if (typeof Notification !== 'undefined' && Notification.permission === 'granted') {
    const days2 = days ?? 0;
    const body = days2 === 0
      ? 'Open MovementScreen to run your next evaluation.'
      : `It's been ${days2} day${days2 !== 1 ? 's' : ''} — time for your next movement screen.`;
    new Notification('MovementScreen', { body, icon: '/static/icons/icon-192.png' });
  }
}

// ── Angle overlay setting ─────────────────────────────────
const ANGLE_OVERLAY_KEY = 'ms_show_angle_overlay';

function getShowAngleOverlay() {
  return localStorage.getItem(ANGLE_OVERLAY_KEY) === '1';
}
function setShowAngleOverlay(val) {
  if (val) localStorage.setItem(ANGLE_OVERLAY_KEY, '1');
  else localStorage.removeItem(ANGLE_OVERLAY_KEY);
}

// ── Profile ───────────────────────────────────────────────
const PROFILE_KEY    = 'ms_profile';
const ONBOARDING_KEY = 'ms_onboarding_done';

function getProfile() {
  try { return JSON.parse(localStorage.getItem(PROFILE_KEY)) || {}; } catch { return {}; }
}
function saveProfile(data) { localStorage.setItem(PROFILE_KEY, JSON.stringify(data)); }

// ── Disabled findings ─────────────────────────────────────
const DISABLED_FINDINGS_KEY = 'ms_disabled_findings';

/**
 * All detectable compensation categories.
 * `match` is compared via String.includes() against finding.name.
 */
const FINDING_CATEGORIES = [
  // Frontal plane
  { key: 'knee_valgus',     label: 'Knee Valgus',               desc: 'Knee collapsing inward toward the midline',         match: 'Knee Valgus',               group: 'Frontal Plane' },
  { key: 'knee_varus',      label: 'Knee Varus',                desc: 'Knee bowing outward from the midline',              match: 'Knee Varus',                group: 'Frontal Plane' },
  { key: 'pelvic_tilt',     label: 'Pelvic Tilt',               desc: 'Hip dropping lower on one side',                    match: 'Pelvic Tilt',               group: 'Frontal Plane' },
  { key: 'lateral_flexion', label: 'Lateral Trunk Flexion',     desc: 'Trunk angling sideways in the frontal plane',       match: 'Lateral Trunk Flexion',     group: 'Frontal Plane' },
  { key: 'hip_shift',       label: 'Hip Lateral Shift',         desc: 'Pelvis translating sideways over the base of support', match: 'Hip Lateral Shift',      group: 'Frontal Plane' },
  { key: 'shoulder_tilt',   label: 'Shoulder Tilt',             desc: 'Shoulder girdle tilting from horizontal',           match: 'Shoulder Tilt',             group: 'Frontal Plane' },
  { key: 'foot_pronation',  label: 'Foot Pronation',            desc: 'Arch collapse / heel rolling inward',               match: 'Foot Pronation',            group: 'Frontal Plane' },
  { key: 'foot_supination', label: 'Foot Supination',           desc: 'Lateral heel loading / foot inverting outward',     match: 'Foot Supination',           group: 'Frontal Plane' },
  // Sagittal plane
  { key: 'trunk_lean',      label: 'Forward Trunk Lean',        desc: 'Excessive forward lean of the trunk from vertical', match: 'Forward Trunk Lean',        group: 'Sagittal Plane' },
  { key: 'dorsiflexion',    label: 'Restricted Dorsiflexion',   desc: 'Limited ankle mobility / tibial forward lean',      match: 'Restricted Dorsiflexion',   group: 'Sagittal Plane' },
  { key: 'heel_rise',       label: 'Heel Rise',                 desc: 'Heels lifting off the floor during the squat',      match: 'Heel Rise',                 group: 'Sagittal Plane' },
  { key: 'head_posture',    label: 'Head Forward Posture',      desc: 'Ear positioned significantly ahead of the shoulder', match: 'Head Forward Posture',     group: 'Sagittal Plane' },
  { key: 'upper_trunk',     label: 'Upper Trunk Flexion',       desc: 'Thoracic kyphosis / cervical hyperlordosis',        match: 'Upper Trunk Flexion',       group: 'Sagittal Plane' },
  { key: 'spine_curve',     label: 'Spinal Segmental Curvature', desc: 'Segmental bend through the spine',                 match: 'Spinal Segmental Curvature', group: 'Sagittal Plane' },
  // Other
  { key: 'bilateral_asym',  label: 'Bilateral Asymmetry',       desc: 'Significant left vs right side difference',         match: 'Bilateral',                 group: 'Other' },
  { key: 'squat_depth',     label: 'Squat Depth Warning',       desc: 'Insufficient or reduced squat depth',               match: 'Squat Depth',               group: 'Other' },
  { key: 'gait',            label: 'Gait Findings',             desc: 'All gait-specific compensations',                   match: 'Gait',                      group: 'Other' },
];

function getDisabledFindings() {
  try { return new Set(JSON.parse(localStorage.getItem(DISABLED_FINDINGS_KEY) || '[]')); }
  catch { return new Set(); }
}
function saveDisabledFindings(disabledSet) {
  localStorage.setItem(DISABLED_FINDINGS_KEY, JSON.stringify([...disabledSet]));
}
/** On first launch, seed the default-disabled set (findings too noisy before calibration). */
function initDisabledFindings() {
  if (localStorage.getItem(DISABLED_FINDINGS_KEY) === null) {
    saveDisabledFindings(new Set(['foot_pronation', 'foot_supination']));
  }
}

// ── Dispute tracking ──────────────────────────────────────
const DISPUTES_KEY = 'ms_disputes';
const DISPUTE_SUGGEST_COUNT = 3; // show adaptive suggestion after N disputes of same type

/** Strip Left/Right prefix and trailing parenthetical to get groupable base type */
function findingBaseType(name) {
  return name
    .replace(/^(Left|Right) /, '')
    .replace(/\s*\([^)]*\)$/, '')
    .trim();
}

function getDisputes() {
  try { return JSON.parse(localStorage.getItem(DISPUTES_KEY) || '[]'); } catch { return []; }
}
function saveDisputes(arr) {
  try { localStorage.setItem(DISPUTES_KEY, JSON.stringify(arr)); } catch {}
}
function isDisputed(findingName, recordedAt) {
  return getDisputes().some(d => d.findingName === findingName && d.recordedAt === recordedAt);
}
function addDispute(findingName, metricValue, recordedAt) {
  const arr = getDisputes();
  if (arr.some(d => d.findingName === findingName && d.recordedAt === recordedAt)) return;
  arr.push({ findingName, baseType: findingBaseType(findingName), metricValue, recordedAt });
  saveDisputes(arr);
}
function removeDispute(findingName, recordedAt) {
  saveDisputes(getDisputes().filter(d => !(d.findingName === findingName && d.recordedAt === recordedAt)));
}
function getDisputesByBase(baseType) {
  return getDisputes().filter(d => d.baseType === baseType);
}

/** Returns { baseType, count, disputes } for the type with most disputes if >= DISPUTE_SUGGEST_COUNT, else null */
function getAdaptiveSuggestion(findingNames) {
  // Only suggest for finding types present in the current result
  const presentBases = new Set(findingNames.map(findingBaseType));
  let best = null;
  for (const base of presentBases) {
    const disputes = getDisputesByBase(base);
    if (disputes.length >= DISPUTE_SUGGEST_COUNT) {
      if (!best || disputes.length > best.count) {
        best = { baseType: base, count: disputes.length, disputes };
      }
    }
  }
  return best;
}

function disputeBtnHtml(findingName, metricValue, recordedAt) {
  if (!recordedAt) return '';
  const disputed = isDisputed(findingName, recordedAt);
  const escapedName = findingName.replace(/"/g, '&quot;');
  return `<button class="dispute-btn${disputed ? ' is-disputed' : ''}"
    data-finding-name="${escapedName}"
    data-metric-value="${metricValue ?? ''}"
    data-recorded-at="${recordedAt}"
    title="${disputed ? 'Undo dispute' : 'Flag this finding as incorrect'}">
    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"/><line x1="4" y1="22" x2="4" y2="15"/></svg>
    ${disputed ? 'Disputed' : 'Dispute'}
  </button>`;
}

// Maps finding base type → Grade B threshold key + direction
// Used to compute an auto-suggested threshold from disputed metric values.
const FINDING_THRESHOLD_B = {
  'Knee Valgus':                  { key: 'knee_valgus_b',      lowerIsWorse: false },
  'Knee Varus':                   { key: 'knee_varus_b',       lowerIsWorse: false },
  'Heel Rise':                    { key: 'heel_rise_b',        lowerIsWorse: false },
  'Foot Pronation':               { key: 'foot_pronation_b',   lowerIsWorse: false },
  'Foot Supination':              { key: 'foot_supination_b',  lowerIsWorse: false },
  'Restricted Dorsiflexion':      { key: 'tibial_angle_b',     lowerIsWorse: true  },
  'Reduced Ankle Dorsiflexion':   { key: 'gait_tibial_b',      lowerIsWorse: true  },
  'Pelvic Tilt':                  { key: 'pelvic_tilt_b',      lowerIsWorse: false },
  'Lateral Trunk Flexion':        { key: 'lateral_flexion_b',  lowerIsWorse: false },
  'Shoulder Tilt':                { key: 'shoulder_tilt_b',    lowerIsWorse: false },
  'Hip Lateral Shift':            { key: 'hip_shift_b',        lowerIsWorse: false },
  'Excessive Forward Trunk Lean': { key: 'squat_trunk_lean_b', lowerIsWorse: false },
  'Forward Trunk Lean':           { key: 'trunk_lean_b',       lowerIsWorse: false },
  'Head Forward Posture':         { key: 'head_forward_b',     lowerIsWorse: false },
  'Upper Trunk Flexion':          { key: 'upper_trunk_b',      lowerIsWorse: false },
  'Spinal Segmental Curvature':   { key: 'spine_curve_b',      lowerIsWorse: false },
};

/**
 * Compute a suggested Grade B threshold from disputed metric values.
 * For higher-is-worse: suggest = max(disputed) × 1.10 (10 % above worst false-positive).
 * For lower-is-worse:  suggest = min(disputed) × 0.90 (10 % more lenient than worst false-positive).
 * Returns { key, current, suggested } or null if not computable.
 */
function computeSuggestedThreshold(suggestion) {
  const mapping = FINDING_THRESHOLD_B[suggestion.baseType];
  if (!mapping) return null;
  const vals = suggestion.disputes.map(d => d.metricValue).filter(v => v != null && Number.isFinite(v));
  if (!vals.length) return null;
  const current = getThresholds()[mapping.key];
  const suggested = mapping.lowerIsWorse
    ? Math.round(Math.min(...vals) * 0.90 * 1000) / 1000
    : Math.round(Math.max(...vals) * 1.10 * 1000) / 1000;
  return { key: mapping.key, current, suggested };
}

function adaptiveBannerHtml(suggestion) {
  if (!suggestion) return '';
  const thresh = computeSuggestedThreshold(suggestion);
  const suggestLine = thresh
    ? `<div class="adaptive-suggest">Suggested Grade B threshold: <strong>${thresh.suggested}</strong> <span class="adaptive-current">(current: ${thresh.current})</span></div>`
    : '';
  const applyBtn = thresh
    ? `<button class="adaptive-apply-btn" data-key="${thresh.key}" data-value="${thresh.suggested}">Apply</button>`
    : '';
  return `
    <div class="adaptive-banner" id="adaptive-banner">
      <div class="adaptive-banner-inner">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M12 8v4l3 3"/></svg>
        <div class="adaptive-banner-text">
          <strong>${suggestion.baseType}</strong> disputed ${suggestion.count} time${suggestion.count !== 1 ? 's' : ''} — threshold may be too sensitive for you.
          ${suggestLine}
        </div>
        <div class="adaptive-banner-actions">
          ${applyBtn}
          <button class="adaptive-recalib-btn" data-base-type="${suggestion.baseType}">Adjust</button>
        </div>
      </div>
    </div>
  `;
}

/**
 * Wire dispute button clicks on .dispute-btn elements within `container`.
 * After each dispute change, re-checks for adaptive suggestions and
 * updates the adaptive banner if present.
 */
function wireDisputeButtons(container, findingNames, onDisputeChange) {
  container.querySelectorAll('.dispute-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const { findingName, metricValue, recordedAt } = btn.dataset;
      const disputed = isDisputed(findingName, recordedAt);
      if (disputed) {
        removeDispute(findingName, recordedAt);
        btn.classList.remove('is-disputed');
        btn.innerHTML = btn.innerHTML.replace('Disputed', 'Dispute');
        btn.title = 'Flag this finding as incorrect';
      } else {
        addDispute(findingName, metricValue ? parseFloat(metricValue) : null, recordedAt);
        btn.classList.add('is-disputed');
        btn.innerHTML = btn.innerHTML.replace('Dispute', 'Disputed');
        btn.title = 'Undo dispute';
      }
      if (onDisputeChange) onDisputeChange();
    });
  });
}

function wireAdaptiveBtn(container, onApply) {
  container.querySelectorAll('.adaptive-recalib-btn').forEach(btn => {
    btn.addEventListener('click', () => loadSettings('advanced'));
  });
  container.querySelectorAll('.adaptive-apply-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const { key, value } = btn.dataset;
      saveThresholdOverrides({ [key]: parseFloat(value) });
      btn.textContent = 'Applied ✓';
      btn.disabled = true;
      btn.style.opacity = '0.6';
      showToast(`Grade B threshold updated to ${value}`);
      if (onApply) onApply();
    });
  });
}

// ── Suggest missing compensations ─────────────────────────
// Lets users flag compensations that were present but not detected,
// mirroring the dispute system but in the opposite direction (threshold too strict).
const SUGGESTIONS_KEY    = 'ms_suggestions';
const SUGGESTION_TRIGGER = 3;

function getSuggestions() {
  try { return JSON.parse(localStorage.getItem(SUGGESTIONS_KEY) || '[]'); } catch { return []; }
}
function saveSuggestions(arr) {
  try { localStorage.setItem(SUGGESTIONS_KEY, JSON.stringify(arr)); } catch {}
}
function hasSuggested(baseType, recordedAt) {
  return getSuggestions().some(s => s.baseType === baseType && s.recordedAt === recordedAt);
}
function addSuggestion(baseType, recordedAt) {
  const arr = getSuggestions();
  if (arr.some(s => s.baseType === baseType && s.recordedAt === recordedAt)) return;
  arr.push({ baseType, recordedAt });
  saveSuggestions(arr);
}
function removeSuggestion(baseType, recordedAt) {
  saveSuggestions(getSuggestions().filter(s => !(s.baseType === baseType && s.recordedAt === recordedAt)));
}

/** Return the most-suggested missing compensation if it exceeds the trigger count. */
function getAdaptiveFromSuggestions(currentFindingNames) {
  const presentBases = new Set(currentFindingNames.map(findingBaseType));
  const counts = {};
  for (const s of getSuggestions()) {
    if (!presentBases.has(s.baseType)) {
      counts[s.baseType] = (counts[s.baseType] || 0) + 1;
    }
  }
  let best = null;
  for (const [baseType, count] of Object.entries(counts)) {
    if (count >= SUGGESTION_TRIGGER && (!best || count > best.count)) {
      best = { baseType, count };
    }
  }
  return best;
}

function computeSuggestedThresholdFromSuggestion(baseType) {
  const mapping = FINDING_THRESHOLD_B[baseType];
  if (!mapping) return null;
  const current = getThresholds()[mapping.key];
  if (current == null) return null;
  // Lower the B threshold so more cases get caught (opposite of dispute)
  const suggested = mapping.lowerIsWorse
    ? Math.round(current * 1.15 * 1000) / 1000  // raise = easier to trigger for lower-is-worse
    : Math.round(current * 0.85 * 1000) / 1000; // lower = easier to trigger for higher-is-worse
  return { key: mapping.key, current, suggested };
}

function suggestionBannerHtml(sugg) {
  if (!sugg) return '';
  const thresh = computeSuggestedThresholdFromSuggestion(sugg.baseType);
  const suggestLine = thresh
    ? `<div class="adaptive-suggest">Suggested Grade B threshold: <strong>${thresh.suggested}</strong> <span class="adaptive-current">(current: ${thresh.current})</span></div>`
    : '';
  const applyBtn = thresh
    ? `<button class="sugg-apply-btn" data-key="${thresh.key}" data-value="${thresh.suggested}">Apply</button>`
    : '';
  return `
    <div class="adaptive-banner" id="suggestion-banner">
      <div class="adaptive-banner-inner">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>
        <div class="adaptive-banner-text">
          <strong>${sugg.baseType}</strong> flagged as missed ${sugg.count} time${sugg.count !== 1 ? 's' : ''} — threshold may be too strict.
          ${suggestLine}
        </div>
        <div class="adaptive-banner-actions">
          ${applyBtn}
          <button class="adaptive-recalib-btn" data-base-type="${sugg.baseType}">Adjust</button>
        </div>
      </div>
    </div>
  `;
}

/**
 * Build the "Missed a compensation?" collapsible panel.
 * Shows FINDING_CATEGORIES entries not already present in currentFindingNames.
 */
function missedFindingsPanelHtml(currentFindingNames, recordedAt) {
  if (!recordedAt) return '';
  const disabled = getDisabledFindings();
  const presentMatches = new Set(currentFindingNames.flatMap(n =>
    FINDING_CATEGORIES.filter(c => n.includes(c.match)).map(c => c.key)
  ));
  // Exclude structural/meta categories that can't meaningfully be "missed"
  const EXCLUDE_KEYS = new Set(['bilateral_asym', 'squat_depth', 'gait', 'knee_varus']);
  const available = FINDING_CATEGORIES.filter(c =>
    !presentMatches.has(c.key) && !disabled.has(c.key) && !EXCLUDE_KEYS.has(c.key)
  );
  if (available.length === 0) return '';

  const pills = available.map(c => {
    const suggested = hasSuggested(c.label, recordedAt);
    return `<button class="suggest-pill${suggested ? ' is-suggested' : ''}"
      data-base-type="${c.label}" data-recorded-at="${recordedAt}"
      title="${c.desc}">${c.label}</button>`;
  }).join('');

  return `
    <div class="missed-section">
      <button class="missed-toggle-btn">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>
        Missed a compensation?
      </button>
      <div class="missed-panel hidden">
        <p class="missed-label">Tap any that were present but not detected:</p>
        <div class="suggest-pills">${pills}</div>
      </div>
    </div>
  `;
}

function wireMissedPanel(container, currentFindingNames, onSuggestChange, onApply) {
  const toggle = container.querySelector('.missed-toggle-btn');
  const panel  = container.querySelector('.missed-panel');
  if (toggle && panel) {
    toggle.addEventListener('click', () => panel.classList.toggle('hidden'));
  }

  function wireApplyBtns(el) {
    el.querySelectorAll('.sugg-apply-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const { key, value } = btn.dataset;
        saveThresholdOverrides({ [key]: parseFloat(value) });
        btn.textContent = 'Applied ✓';
        btn.disabled = true;
        btn.style.opacity = '0.6';
        showToast(`Grade B threshold updated to ${value}`);
        if (onApply) onApply();
      });
    });
  }

  function refreshCalibRows() {
    if (!panel) return;
    let rows = panel.querySelector('.missed-calib-rows');
    if (!rows) {
      rows = document.createElement('div');
      rows.className = 'missed-calib-rows';
      panel.appendChild(rows);
    }
    const selected = panel.querySelectorAll('.suggest-pill.is-suggested');
    if (selected.length === 0) { rows.innerHTML = ''; return; }
    let html = '';
    for (const pill of selected) {
      const thresh = computeSuggestedThresholdFromSuggestion(pill.dataset.baseType);
      if (!thresh) continue;
      html += `
        <div class="missed-calib-row">
          <span class="missed-calib-label">${pill.dataset.baseType}</span>
          <span class="missed-calib-thresh">Grade B: <strong>${thresh.suggested}</strong> <span class="adaptive-current">(current: ${thresh.current})</span></span>
          <button class="sugg-apply-btn" data-key="${thresh.key}" data-value="${thresh.suggested}">Apply</button>
        </div>`;
    }
    rows.innerHTML = html;
    wireApplyBtns(rows);
  }

  container.querySelectorAll('.suggest-pill').forEach(btn => {
    btn.addEventListener('click', () => {
      const { baseType, recordedAt } = btn.dataset;
      if (hasSuggested(baseType, recordedAt)) {
        removeSuggestion(baseType, recordedAt);
        btn.classList.remove('is-suggested');
      } else {
        addSuggestion(baseType, recordedAt);
        btn.classList.add('is-suggested');
      }
      refreshCalibRows();
      if (onSuggestChange) onSuggestChange();
    });
  });

  // Wire apply button for suggestion banner (outside the missed panel)
  container.querySelectorAll('.sugg-apply-btn').forEach(btn => {
    // Skip buttons inside missed-calib-rows — those are handled by wireApplyBtns
    if (btn.closest('.missed-calib-rows')) return;
    btn.addEventListener('click', () => {
      const { key, value } = btn.dataset;
      saveThresholdOverrides({ [key]: parseFloat(value) });
      btn.textContent = 'Applied ✓';
      btn.disabled = true;
      btn.style.opacity = '0.6';
      showToast(`Grade B threshold updated to ${value}`);
      if (onApply) onApply();
    });
  });
}

/** Filter a result object's findings by the current disabled set, recomputing worstSeverity. */
function applyDisabledFindings(result) {
  const disabled = getDisabledFindings();
  if (disabled.size === 0) return result;
  const filtered = result.findings.filter(f =>
    !FINDING_CATEGORIES.some(cat => disabled.has(cat.key) && f.name.includes(cat.match))
  );
  if (filtered.length === result.findings.length) return result;
  const GRADE_ORD = { A: 0, B: 1, C: 2, D: 3, E: 4, F: 5 };
  let worstSeverity = 'A';
  for (const f of filtered) {
    if (GRADE_ORD[f.severity] > GRADE_ORD[worstSeverity]) worstSeverity = f.severity;
  }
  return { ...result, findings: filtered, worst_severity: worstSeverity, has_findings: filtered.length > 0 };
}

// ── Onboarding ────────────────────────────────────────────
const TUTORIAL_SLIDES = [
  {
    title: 'Position your device',
    body: 'Place your phone at hip height, about 6–8 feet (2m) away. Prop it against something stable — a chair or water bottle works well.',
    gifLabel: 'Camera positioning demo',
    icon: `<svg width="56" height="56" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="2" width="14" height="20" rx="2"/><line x1="12" y1="18" x2="12" y2="18.01"/></svg>`,
  },
  {
    title: 'Stand in frame',
    body: 'Step back until your entire body — head to toes — is clearly visible. Even lighting significantly improves detection accuracy.',
    gifLabel: 'Full body framing demo',
    icon: `<svg width="56" height="56" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="4" r="2"/><path d="M12 6v5"/><path d="M9 11l-2 6"/><path d="M15 11l2 6"/><path d="M9 17h6"/><path d="M9 11l-2-2"/><path d="M15 11l2-2"/></svg>`,
  },
  {
    title: 'Perform the movement',
    body: 'Select an assessment, then perform 3–5 slow, controlled reps. Tap Stop when finished — your results appear instantly on-device.',
    gifLabel: 'Movement recording demo',
    icon: `<svg width="56" height="56" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polygon points="10 8 16 12 10 16 10 8" fill="currentColor" stroke="none"/></svg>`,
  },
  {
    title: 'Your data stays private',
    body: 'All analysis happens on your device. Nothing is ever uploaded or shared. Your assessments are stored locally and belong only to you.',
    gifLabel: 'Privacy illustration',
    icon: `<svg width="56" height="56" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><polyline points="9 12 11 14 15 10"/></svg>`,
  },
];

function showOnboarding() {
  let step = 0; // 0=disclaimer, 1=profile, 2..=tutorial

  function render() {
    obOverlay.innerHTML = '';
    if (step === 0)      renderDisclaimer();
    else if (step === 1) renderProfile();
    else                 renderTutorial(step - 2);
  }

  function renderDisclaimer() {
    obOverlay.innerHTML = `
      <div class="ob-page ob-disclaimer">
        <div class="ob-logo-mark">
          <span class="logo-mark" aria-hidden="true"></span>
          <span class="ob-app-name">MovementScreen</span>
        </div>
        <div class="ob-disclaimer-content">
          <h1>Welcome</h1>
          <p>MovementScreen uses your camera and on-device AI to screen movement patterns and detect potential compensation strategies.</p>
          <div class="ob-disclaimer-box">
            <p><strong>Not a medical device.</strong> This app does not provide medical diagnoses or treatment recommendations. Always consult a qualified healthcare professional before changing your training or rehabilitation programme.</p>
          </div>
          <p class="ob-privacy-note">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>
            All data stays on your device. Nothing is uploaded.
          </p>
        </div>
        <div class="ob-actions">
          <button class="btn-primary ob-wide-btn" id="ob-accept">I understand &amp; agree</button>
          <p class="ob-sub-note">By continuing you accept these terms of use.</p>
        </div>
      </div>
    `;
    document.getElementById('ob-accept').addEventListener('click', () => { step = 1; render(); });
  }

  function renderProfile() {
    const p = getProfile();
    let unit = 'cm';
    let selectedSex = p.sex || '';
    let selectedAge = p.ageRange || '';

    obOverlay.innerHTML = `
      <div class="ob-page ob-profile-page">
        <button class="ob-back" id="ob-back" aria-label="Back">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M19 12H5M12 5l-7 7 7 7"/></svg>
        </button>
        <div class="ob-profile-content">
          <h1>About you</h1>
          <p class="ob-profile-sub">Helps calibrate your assessment accuracy.</p>
          <div class="ob-form">
            <div class="ob-field">
              <label for="ob-name">Name</label>
              <input type="text" id="ob-name" placeholder="Your name" value="${p.name || ''}" autocomplete="given-name" />
            </div>
            <div class="ob-field">
              <label>Height</label>
              <div class="ob-unit-toggle" id="ob-unit-toggle">
                <button class="ob-unit-btn active" data-unit="cm">cm</button>
                <button class="ob-unit-btn" data-unit="ft">ft / in</button>
              </div>
              <div id="ob-height-cm-wrap" class="ob-height-wrap">
                <input type="number" id="ob-height-cm" placeholder="175" min="100" max="250" value="${p.heightCm ? Math.round(p.heightCm) : ''}" inputmode="numeric" />
                <span class="ob-unit-label">cm</span>
              </div>
              <div id="ob-height-ft-wrap" class="ob-height-wrap hidden">
                <input type="number" id="ob-height-ft" placeholder="5" min="3" max="8" inputmode="numeric" />
                <span class="ob-unit-label">ft</span>
                <input type="number" id="ob-height-in" placeholder="9" min="0" max="11" inputmode="numeric" />
                <span class="ob-unit-label">in</span>
              </div>
            </div>
            <div class="ob-field">
              <label>Biological sex <span class="ob-opt">(optional)</span></label>
              <div class="ob-chip-row" id="ob-sex-chips">
                <button class="ob-chip${selectedSex === 'male' ? ' active' : ''}" data-val="male">Male</button>
                <button class="ob-chip${selectedSex === 'female' ? ' active' : ''}" data-val="female">Female</button>
                <button class="ob-chip${!selectedSex ? ' active' : ''}" data-val="">Prefer not to say</button>
              </div>
            </div>
            <div class="ob-field">
              <label>Age range <span class="ob-opt">(optional)</span></label>
              <div class="ob-chip-row" id="ob-age-chips">
                ${['Under 18','18–29','30–39','40–49','50–59','60+'].map(a =>
                  `<button class="ob-chip${selectedAge === a ? ' active' : ''}" data-val="${a}">${a}</button>`
                ).join('')}
              </div>
            </div>
          </div>
        </div>
        <div class="ob-actions">
          <button class="btn-primary ob-wide-btn" id="ob-profile-next">Continue</button>
          <button class="ob-text-btn" id="ob-skip-profile">Skip for now</button>
        </div>
      </div>
    `;

    obOverlay.querySelectorAll('#ob-unit-toggle .ob-unit-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        obOverlay.querySelectorAll('#ob-unit-toggle .ob-unit-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        unit = btn.dataset.unit;
        document.getElementById('ob-height-cm-wrap').classList.toggle('hidden', unit !== 'cm');
        document.getElementById('ob-height-ft-wrap').classList.toggle('hidden', unit !== 'ft');
      });
    });
    obOverlay.querySelectorAll('#ob-sex-chips .ob-chip').forEach(btn => {
      btn.addEventListener('click', () => {
        obOverlay.querySelectorAll('#ob-sex-chips .ob-chip').forEach(b => b.classList.remove('active'));
        btn.classList.add('active'); selectedSex = btn.dataset.val;
      });
    });
    obOverlay.querySelectorAll('#ob-age-chips .ob-chip').forEach(btn => {
      btn.addEventListener('click', () => {
        obOverlay.querySelectorAll('#ob-age-chips .ob-chip').forEach(b => b.classList.remove('active'));
        btn.classList.add('active'); selectedAge = btn.dataset.val;
      });
    });

    function collectAndSave() {
      const name = document.getElementById('ob-name').value.trim();
      let heightCm = null;
      if (unit === 'cm') {
        const v = parseFloat(document.getElementById('ob-height-cm').value);
        if (!isNaN(v) && v > 0) heightCm = v;
      } else {
        const ft = parseFloat(document.getElementById('ob-height-ft').value) || 0;
        const ins = parseFloat(document.getElementById('ob-height-in').value) || 0;
        if (ft > 0) heightCm = Math.round((ft * 12 + ins) * 2.54);
      }
      saveProfile({ name, heightCm, sex: selectedSex || null, ageRange: selectedAge || null });
    }

    document.getElementById('ob-profile-next').addEventListener('click', () => { collectAndSave(); step = 2; render(); });
    document.getElementById('ob-skip-profile').addEventListener('click', () => { step = 2; render(); });
    document.getElementById('ob-back').addEventListener('click', () => { step = 0; render(); });
  }

  function renderTutorial(slideIdx, onDone) {
    const slide    = TUTORIAL_SLIDES[slideIdx];
    const isLast   = slideIdx === TUTORIAL_SLIDES.length - 1;
    const total    = TUTORIAL_SLIDES.length;
    const doneCallback = onDone || complete;

    obOverlay.innerHTML = `
      <div class="ob-page ob-tutorial-page">
        <button class="ob-skip-link" id="ob-skip-tut">Skip</button>
        <div class="ob-slide-media">
          <div class="ob-gif-box">
            ${slide.icon}
            <span class="ob-gif-label">${slide.gifLabel}</span>
          </div>
        </div>
        <div class="ob-slide-body">
          <div class="ob-dots">
            ${Array.from({ length: total }, (_, i) =>
              `<span class="ob-dot${i === slideIdx ? ' active' : ''}"></span>`
            ).join('')}
          </div>
          <h2>${slide.title}</h2>
          <p>${slide.body}</p>
        </div>
        <div class="ob-actions ob-slide-actions">
          <button class="btn-ghost" id="ob-prev">← Back</button>
          <button class="btn-primary" id="ob-next">${isLast ? 'Get Started' : 'Next →'}</button>
        </div>
      </div>
    `;
    document.getElementById('ob-skip-tut').addEventListener('click', doneCallback);
    document.getElementById('ob-prev').addEventListener('click', () => {
      if (slideIdx === 0 && !onDone) { step = 1; render(); }
      else if (slideIdx > 0) { step--; render(); }
      else doneCallback();
    });
    document.getElementById('ob-next').addEventListener('click', () => {
      if (isLast) doneCallback();
      else { step++; render(); }
    });
  }

  function complete() {
    localStorage.setItem(ONBOARDING_KEY, '1');
    obOverlay.classList.add('hidden');
  }

  obOverlay.classList.remove('hidden');
  render();
}

function showTutorialOnly(onDone) {
  let slideIdx = 0;
  const done = onDone || (() => obOverlay.classList.add('hidden'));

  function render() {
    const slide  = TUTORIAL_SLIDES[slideIdx];
    const isLast = slideIdx === TUTORIAL_SLIDES.length - 1;
    const total  = TUTORIAL_SLIDES.length;

    obOverlay.innerHTML = `
      <div class="ob-page ob-tutorial-page">
        <button class="ob-skip-link" id="ob-skip-tut">Skip</button>
        <div class="ob-slide-media">
          <div class="ob-gif-box">
            ${slide.icon}
            <span class="ob-gif-label">${slide.gifLabel}</span>
          </div>
        </div>
        <div class="ob-slide-body">
          <div class="ob-dots">
            ${Array.from({ length: total }, (_, i) =>
              `<span class="ob-dot${i === slideIdx ? ' active' : ''}"></span>`
            ).join('')}
          </div>
          <h2>${slide.title}</h2>
          <p>${slide.body}</p>
        </div>
        <div class="ob-actions ob-slide-actions">
          ${slideIdx > 0 ? `<button class="btn-ghost" id="ob-prev">← Back</button>` : `<div style="flex:1"></div>`}
          <button class="btn-primary" id="ob-next">${isLast ? 'Done' : 'Next →'}</button>
        </div>
      </div>
    `;
    document.getElementById('ob-skip-tut').addEventListener('click', done);
    if (slideIdx > 0) document.getElementById('ob-prev').addEventListener('click', () => { slideIdx--; render(); });
    document.getElementById('ob-next').addEventListener('click', () => {
      if (isLast) done();
      else { slideIdx++; render(); }
    });
  }

  obOverlay.classList.remove('hidden');
  render();
}

// ── Settings ──────────────────────────────────────────────
function loadSettings(activeTab = 'profile') {
  const p   = getProfile();
  const rem = getReminderSettings();
  let unit = 'cm';
  let selectedSex = p.sex || '';
  let selectedAge = p.ageRange || '';
  const disabled = getDisabledFindings();

  // Build findings tab HTML grouped by category
  const groups = [...new Set(FINDING_CATEGORIES.map(c => c.group))];
  const findingsHtml = groups.map(group => {
    const cats = FINDING_CATEGORIES.filter(c => c.group === group);
    const rows = cats.map(cat => {
      const isEnabled = !disabled.has(cat.key);
      return `
        <div class="finding-toggle-row">
          <div class="finding-toggle-info">
            <div class="finding-toggle-label${isEnabled ? '' : ' disabled'}" id="ftl-${cat.key}">${cat.label}</div>
            <div class="finding-toggle-desc">${cat.desc}</div>
          </div>
          <label class="sw-toggle">
            <input type="checkbox" data-finding-key="${cat.key}" ${isEnabled ? 'checked' : ''} />
            <span class="sw-slider"></span>
          </label>
        </div>`;
    }).join('');
    return `<p class="finding-group-label">${group}</p>${rows}`;
  }).join('');

  views.settings.innerHTML = `
    <div class="settings-wrap">
      <h2 class="settings-title">Settings</h2>

      <div class="settings-tabs">
        <button class="stab-btn${activeTab === 'profile' ? ' active' : ''}" data-tab="profile">Profile</button>
        <button class="stab-btn${activeTab === 'findings' ? ' active' : ''}" data-tab="findings">Findings</button>
        <button class="stab-btn${activeTab === 'advanced' ? ' active' : ''}" data-tab="advanced">Advanced</button>
      </div>

      <!-- Profile tab -->
      <div class="stab-panel${activeTab === 'profile' ? ' active' : ''}" id="stab-profile">
        <div class="settings-section">
          <p class="settings-section-title">Your Profile</p>
          <div class="ob-form">
            <div class="ob-field">
              <label for="s-name">Name</label>
              <input type="text" id="s-name" value="${p.name || ''}" placeholder="Your name" autocomplete="given-name" />
            </div>
            <div class="ob-field">
              <label>Height</label>
              <div class="ob-unit-toggle" id="s-unit-toggle">
                <button class="ob-unit-btn active" data-unit="cm">cm</button>
                <button class="ob-unit-btn" data-unit="ft">ft / in</button>
              </div>
              <div id="s-height-cm-wrap" class="ob-height-wrap">
                <input type="number" id="s-height-cm" placeholder="175" min="100" max="250" value="${p.heightCm ? Math.round(p.heightCm) : ''}" inputmode="numeric" />
                <span class="ob-unit-label">cm</span>
              </div>
              <div id="s-height-ft-wrap" class="ob-height-wrap hidden">
                <input type="number" id="s-height-ft" placeholder="5" min="3" max="8" inputmode="numeric" />
                <span class="ob-unit-label">ft</span>
                <input type="number" id="s-height-in" placeholder="9" min="0" max="11" inputmode="numeric" />
                <span class="ob-unit-label">in</span>
              </div>
            </div>
            <div class="ob-field">
              <label>Biological sex <span class="ob-opt">(optional)</span></label>
              <div class="ob-chip-row" id="s-sex-chips">
                <button class="ob-chip${selectedSex === 'male' ? ' active' : ''}" data-val="male">Male</button>
                <button class="ob-chip${selectedSex === 'female' ? ' active' : ''}" data-val="female">Female</button>
                <button class="ob-chip${!selectedSex ? ' active' : ''}" data-val="">Prefer not to say</button>
              </div>
            </div>
            <div class="ob-field">
              <label>Age range <span class="ob-opt">(optional)</span></label>
              <div class="ob-chip-row" id="s-age-chips">
                ${['Under 18','18–29','30–39','40–49','50–59','60+'].map(a =>
                  `<button class="ob-chip${selectedAge === a ? ' active' : ''}" data-val="${a}">${a}</button>`
                ).join('')}
              </div>
            </div>
            <button class="btn-primary" id="s-save-profile">Save Profile</button>
          </div>
        </div>

        <div class="settings-section">
          <p class="settings-section-title">Reminders</p>
          <p class="settings-section-desc">Get notified when it's time for your next set of evaluations.</p>
          <label class="settings-toggle-row">
            <span class="settings-toggle-label">
              <span>Assessment reminders</span>
              <span class="settings-toggle-desc">Show a reminder when your next screen is due</span>
            </span>
            <input type="checkbox" id="s-reminder-toggle" class="settings-toggle" ${rem.enabled ? 'checked' : ''} />
          </label>
          <div id="s-reminder-config" class="${rem.enabled ? '' : 'hidden'}" style="margin-top:12px">
            <p class="option-label" style="margin-bottom:8px">Frequency</p>
            <div class="toggle-group" id="s-freq-group">
              ${REMINDER_FREQUENCIES.map(f =>
                `<button class="toggle-btn${rem.frequencyDays === f.days ? ' active' : ''}" data-freq="${f.days}">${f.label}</button>`
              ).join('')}
            </div>
            <p class="reminder-next-label">Next reminder: <strong id="s-reminder-next">${nextDueLabel(rem)}</strong></p>
          </div>
        </div>
      </div>

      <!-- Findings tab -->
      <div class="stab-panel${activeTab === 'findings' ? ' active' : ''}" id="stab-findings">
        <div class="settings-section">
          <p class="settings-section-title">Compensation Findings</p>
          <p class="settings-section-desc">Toggle which compensation types are reported. Disabled findings are still detected but hidden from results.</p>
          ${findingsHtml}
        </div>
      </div>

      <!-- Advanced tab -->
      <div class="stab-panel${activeTab === 'advanced' ? ' active' : ''}" id="stab-advanced">
        <div class="settings-section">
          <p class="settings-section-title">Recording</p>
          <label class="settings-toggle-row">
            <span class="settings-toggle-label">
              <span>Angle overlay</span>
              <span class="settings-toggle-desc">Show live joint angles on the camera feed during recording</span>
            </span>
            <input type="checkbox" id="s-angle-overlay" class="settings-toggle" ${getShowAngleOverlay() ? 'checked' : ''} />
          </label>
        </div>
        <div class="settings-section">
          <p class="settings-section-title">Tracking accuracy</p>
          <label class="settings-toggle-row">
            <span class="settings-toggle-label">
              <span>High accuracy</span>
              <span class="settings-toggle-desc">Tracks joints more precisely but runs slower. Downloads about 30 MB once. Gait always uses standard.</span>
            </span>
            <input type="checkbox" id="s-heavy-model" class="settings-toggle" ${getPoseModel() === 'heavy' ? 'checked' : ''} />
          </label>
          <details class="cmp-details">
            <summary>Compare both on a video</summary>
            <p class="settings-section-desc">Choose a short clip of one movement. It stays on this device. Only the first 30 seconds are used.</p>
            <div class="cmp-form">
              <label>Movement
                <select id="cmp-screen"><option value="squat">Squat</option><option value="lunge">Split squat</option><option value="overhead">Overhead reach</option></select>
              </label>
              <label>View
                <select id="cmp-angle"><option value="anterior">Front</option><option value="lateral">Side</option></select>
              </label>
              <label>Near side / lead leg
                <select id="cmp-side"><option value="left">Left</option><option value="right">Right</option></select>
              </label>
              <label>Video <input type="file" id="cmp-file" accept="video/*" /></label>
            </div>
            <button class="btn-primary" id="cmp-run">Compare</button>
            <div id="cmp-output" role="status"></div>
          </details>
        </div>
        <div class="settings-section">
          <p class="settings-section-title">Tutorial</p>
          <p class="settings-section-desc">Watch the getting started walkthrough again.</p>
          <button class="btn-ghost" id="s-replay-tutorial">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="5 3 19 12 5 21 5 3"/></svg>
            Replay Tutorial
          </button>
        </div>
        <div class="settings-section">
          <p class="settings-section-title">Threshold Calibration</p>
          <p class="settings-section-desc">Adjust detection thresholds based on your recorded movement data.</p>
          <div id="s-calib-panel"></div>
        </div>
      </div>
    </div>
  `;

  // Tab switching
  views.settings.querySelectorAll('.stab-btn').forEach(btn => {
    btn.addEventListener('click', () => loadSettings(btn.dataset.tab));
  });

  // Profile tab interactions
  views.settings.querySelectorAll('#s-unit-toggle .ob-unit-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      views.settings.querySelectorAll('#s-unit-toggle .ob-unit-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      unit = btn.dataset.unit;
      document.getElementById('s-height-cm-wrap').classList.toggle('hidden', unit !== 'cm');
      document.getElementById('s-height-ft-wrap').classList.toggle('hidden', unit !== 'ft');
    });
  });
  views.settings.querySelectorAll('#s-sex-chips .ob-chip').forEach(btn => {
    btn.addEventListener('click', () => {
      views.settings.querySelectorAll('#s-sex-chips .ob-chip').forEach(b => b.classList.remove('active'));
      btn.classList.add('active'); selectedSex = btn.dataset.val;
    });
  });
  views.settings.querySelectorAll('#s-age-chips .ob-chip').forEach(btn => {
    btn.addEventListener('click', () => {
      views.settings.querySelectorAll('#s-age-chips .ob-chip').forEach(b => b.classList.remove('active'));
      btn.classList.add('active'); selectedAge = btn.dataset.val;
    });
  });
  const saveProfileBtn = document.getElementById('s-save-profile');
  if (saveProfileBtn) {
    saveProfileBtn.addEventListener('click', () => {
      const name = document.getElementById('s-name').value.trim();
      let heightCm = p.heightCm || null;
      if (unit === 'cm') {
        const v = parseFloat(document.getElementById('s-height-cm').value);
        if (!isNaN(v) && v > 0) heightCm = v;
      } else {
        const ft = parseFloat(document.getElementById('s-height-ft').value) || 0;
        const ins = parseFloat(document.getElementById('s-height-in').value) || 0;
        if (ft > 0) heightCm = Math.round((ft * 12 + ins) * 2.54);
      }
      saveProfile({ name, heightCm, sex: selectedSex || null, ageRange: selectedAge || null });
      showToast('Profile saved');
      updateSetupHero();
    });
  }

  // Findings tab — toggle switches
  views.settings.querySelectorAll('[data-finding-key]').forEach(checkbox => {
    checkbox.addEventListener('change', () => {
      const key = checkbox.dataset.findingKey;
      const d = getDisabledFindings();
      if (checkbox.checked) { d.delete(key); } else { d.add(key); }
      saveDisabledFindings(d);
      const label = document.getElementById(`ftl-${key}`);
      if (label) label.classList.toggle('disabled', !checkbox.checked);
    });
  });

  // Reminder toggle + frequency wiring (Profile tab)
  const reminderToggle = document.getElementById('s-reminder-toggle');
  const reminderConfig = document.getElementById('s-reminder-config');
  if (reminderToggle) {
    reminderToggle.addEventListener('change', async () => {
      const enabled = reminderToggle.checked;
      if (enabled && typeof Notification !== 'undefined' && Notification.permission === 'default') {
        const perm = await Notification.requestPermission();
        if (perm === 'denied') showToast('Notification permission denied — reminders will show in-app only');
      }
      const s = getReminderSettings();
      saveReminderSettings({ ...s, enabled });
      reminderConfig?.classList.toggle('hidden', !enabled);
    });
  }
  document.getElementById('s-freq-group')?.querySelectorAll('.toggle-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.getElementById('s-freq-group').querySelectorAll('.toggle-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const days = parseInt(btn.dataset.freq, 10);
      const s = getReminderSettings();
      saveReminderSettings({ ...s, frequencyDays: days });
      const nextEl = document.getElementById('s-reminder-next');
      if (nextEl) nextEl.textContent = nextDueLabel(getReminderSettings());
    });
  });

  // Advanced tab interactions
  const angleOverlayToggle = document.getElementById('s-angle-overlay');
  if (angleOverlayToggle) {
    angleOverlayToggle.addEventListener('change', () => setShowAngleOverlay(angleOverlayToggle.checked));
  }

  wireTrackingSettings();

  const replayBtn = document.getElementById('s-replay-tutorial');
  if (replayBtn) {
    replayBtn.addEventListener('click', () => {
      showTutorialOnly(() => { obOverlay.classList.add('hidden'); showView('settings'); });
    });
  }
  // Render threshold sliders immediately on Advanced tab (no recording needed)
  if (activeTab === 'advanced') {
    const calibPanel = document.getElementById('s-calib-panel');
    if (calibPanel) {
      // Render sliders immediately with current thresholds
      renderThresholdSliders(calibPanel);
      // Then try to enrich with avg markers from the most recent recording
      getAssessments().then(assessments => {
        const recent = [...assessments].reverse().find(a => a.stats?.length > 0);
        if (!recent) return;
        // Build a title → userMean map from the recording stats
        const userMeans = {};
        for (const stat of recent.stats) {
          const fn = CALIBRATION_MAP[stat.field];
          if (!fn || stat.mean == null) continue;
          const { title, absRef } = fn(recent.screen_type);
          const existing = userMeans[title];
          const val = absRef ? Math.abs(stat.mean) : stat.mean;
          userMeans[title] = existing == null ? val : (existing + val) / 2;
        }
        if (Object.keys(userMeans).length > 0) {
          renderThresholdSliders(calibPanel, userMeans);
        }
      }).catch(() => {}); // silently skip if no DB
    }
  }

  showView('settings');
}

function wireTrackingSettings() {
  const toggle = document.getElementById('s-heavy-model');
  toggle.addEventListener('change', async () => {
    const model = toggle.checked ? 'heavy' : 'full';
    toggle.disabled = true;
    if (model === 'heavy') showToast('Downloading high accuracy tracking…');
    try {
      await loadLandmarker(model);
      setPoseModel(model);
      showToast(model === 'heavy' ? 'High accuracy is on' : 'Standard tracking is on');
    } catch {
      toggle.checked = !toggle.checked;
      showToast('Could not load it. Check your connection and try again.', 'error');
    }
    toggle.disabled = false;
  });

  const runBtn = document.getElementById('cmp-run');
  const output = document.getElementById('cmp-output');
  const value  = id => document.getElementById(id).value;
  runBtn.addEventListener('click', async () => {
    const file = document.getElementById('cmp-file').files[0];
    if (!file) { output.textContent = 'Choose a video first.'; return; }
    runBtn.disabled = true;
    output.textContent = 'Loading both models…';
    try {
      const runs = await compareModels(file, {
        screen: value('cmp-screen'), angle: value('cmp-angle'), side: value('cmp-side'), thresholds: getThresholds(),
      }, p => { output.textContent = `Analysing… ${Math.round(p * 100)}%`; });
      renderComparison(output, runs);
    } catch (err) {
      output.textContent = `Comparison failed. ${err.message}`;
    }
    runBtn.disabled = false;
  });
}

function renderComparison(output, runs) {
  const row = (label, cell) => `<tr><th scope="row">${label}</th>${runs.map(r => `<td>${cell(r)}</td>`).join('')}</tr>`;
  const findings = r => r.result.findings
    .map(f => `${f.name}: ${SEV_LABEL[f.severity]}, ${f.metric_value}`).join('<br>') || 'None';
  output.innerHTML = `
    <div class="cmp-frames"></div>
    <table class="cmp-table">
      <thead><tr><td></td>${runs.map(r => `<th scope="col">${r.label}</th>`).join('')}</tr></thead>
      <tbody>
        ${row('Body found', r => `${Math.round(r.tracked * 100)}% of frames`)}
        ${row('Joint shake', r => (r.jitter == null ? '—' : `${r.jitter.toFixed(2)}%`))}
        ${row('Time per frame', r => `${Math.round(r.ms)} ms`)}
        ${row('Frames at depth', r => r.result.frame_count)}
        ${row('Findings', findings)}
      </tbody>
    </table>
    <p class="settings-section-desc">Check which skeleton sits closer to the real joints. Less shake is steadier. Above 100 ms per frame is too slow for live recording.</p>`;
  const frames = output.querySelector('.cmp-frames');
  for (const r of runs) {
    if (!r.canvas) continue;
    const fig = document.createElement('figure');
    fig.innerHTML = `<figcaption>${r.label}</figcaption>`;
    fig.prepend(r.canvas);
    frames.append(fig);
  }
}

// ── Body measurements ─────────────────────────────────────
const bodyView = createBodyView(views.body, {
  getProfile,
  saveProfile,
  getLandmarker: async () => { await initPoseLandmarker().catch(() => {}); return poseLandmarker; },
  showToast,
});

// ── Boot ─────────────────────────────────────────────────
initDisabledFindings();
updateHeader();
updateSetupHero();
if (!localStorage.getItem(ONBOARDING_KEY)) { showOnboarding(); }
showView('setup');
checkAndShowReminder();
