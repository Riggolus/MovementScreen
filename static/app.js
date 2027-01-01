'use strict';

import {
  PoseLandmarker,
  DrawingUtils,
} from '/static/mediapipe/vision_bundle.mjs';

import { LM } from './analysis/joint_angles.js';
import { icon, mountIcons } from './icons.js';
import { movementScene, mirrored, describe, TUTORIAL_SCENES } from './demos/scenes.js';
import { playDemo } from './demos/player.js';
import { ANGLE_LABEL, createPart, rateRecording } from './analysis/session.js';
import { createTrace } from './calibration/trace.js';
import { mountTruthCard } from './calibration/truth_card.js';
import { getCalibrating } from './calibration/calibration_panel.js';
import { testLabel } from './analysis/progress.js';
import { createReplayRecorder } from './replay/replay_data.js';
import { mountReplay } from './replay/replay_view.js';
import { confidenceText } from './analysis/confidence.js';
import { mountDataPanel } from './data/data_panel.js';
import { renderByTest, changeHtml } from './progress_view.js';
import { testKey } from './analysis/progress.js';
import { say, hush, primeVoice, createGuide, repCall, numberWord, getVoiceOn, setVoiceOn, voiceSupported } from './voice.js';
import { toSquare } from './analysis/geometry.js';
import { getPoseModel, setPoseModel, loadLandmarker } from './pose/models.js';
import { compareModels } from './pose/compare_models.js';
import { getThresholds, saveThresholdOverrides, resetThresholds } from './analysis/thresholds.js';
import {
  SCORING_VERSION, RATING_ORDER, RATING_LABEL, RATING_COLOR, worstRating, bySeverity,
  statusText, groupByRegion, formatMeasurement, repsText, formatStat, visibleStats,
} from './analysis/ratings.js';
import {
  saveAssessment, saveReplay, getReplay, saveTruth,
  getAssessments,
  getAssessment,
  deleteAssessment,
  getWorkouts, deleteWorkout,
} from './db/local_db.js';
import { computeGlobalSummary } from './analysis/movement_summary.js';
import { getBody, createBodyScale } from './analysis/body_measurements.js';
import { getSpine, saveSpine } from './spine/baseline.js';
import { createSpineTracker } from './spine/spine_tracker.js';
import { roundingHtml } from './spine/rounding_card.js';
import { BACK_TESTS, isBackTest, toRecord } from './spine/back_tests.js';
import { measuredHtml } from './spine/measured_card.js';
import { REACH_SOURCE } from './analysis/overhead.js';
import { typicalHold } from './spine/back_ratings.js';
import { startSpineScan } from './spine/spine_scan.js';
import { GAIT_ENABLED, isOffered } from './features.js';
import { createGuidedView, mountFullCard, screenThumb, wholeBodyHtml } from './guided/guided_view.js';
import { createExerciseView, mountExerciseList } from './exercises/exercise_view.js';
import { createDraftView } from './reference/draft_view.js';
import { createPlanView } from './plans/plan_view.js';
import { PAIN_AREAS } from './exercises/schema.js';
import { mountWorkouts } from './exercises/history.js';
import { FULL_TESTS, getExcluded, setIncluded, getSession, markStep, groupFull } from './guided/plan.js';
import { createBodyView } from './body/body_view.js';
import { faceHtml, mountToday } from './home/today_view.js';
import { mountMe } from './me/me_view.js';
import { loadingHtml } from './demos/loader.js';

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
// Whole-session counts, across all views of a multi-view recording
let trackedFrames   = 0;
let untrackedFrames = 0;
let lostFrames      = 0; // since the person was last seen; ignored if they never return
let lastSeenAt      = 0;
let recordingStart  = 0;
let trace           = null; // every frame, while calibration mode is on
let replayRecorder  = null;
let guide           = null;
let walkTowardFrames    = 0;
const WALK_TOWARD_THRESHOLD = 0.92;
const WALK_TOWARD_FRAMES    = 20;
const MIN_FRAMES_BEFORE_AUTOSTOP = 60;

let part           = null; // the camera view being recorded, from createPart()
let timerInterval  = null;


// ── Landmark smoothing (EMA, alpha=0.35 at 30 fps — lower = smoother but more lag)
// Scaled by elapsed time so slower devices and models get the same smoothing.
const SMOOTH_ALPHA = 0.35;
const smoothAlpha  = dtMs => 1 - Math.pow(1 - SMOOTH_ALPHA, dtMs / (1000 / 30));
let smoothedLms = null;
let smoothedAt  = 0;

// ── Saved body measurements (null when the user has none) ──────────────────
let bodyLengths    = null;
let spine          = null; // { tracker, baseline } while back rounding is being measured
let guidedStep     = null; // the full assessment step being filmed, if any
let stopBackTest   = null; // set while a hinge, plank or cat-cow is being filmed
let spineProblem   = null; // why it was switched off part way
let bodyScale      = null;
let secondsElapsed = 0;

// ── 3D capture state ──────────────────────────────────────
let is3D           = false;
let phase3DIndex   = 0;
const PHASES_3D    = [
  { angle: 'anterior',  lateralSide: null,    label: 'Front',    turnMsg: 'Now turn your right side to the camera' },
  { angle: 'lateral',   lateralSide: 'right', label: 'Right side', turnMsg: 'Now turn your left side to the camera' },
  { angle: 'lateral',   lateralSide: 'left',  label: 'Left side',  turnMsg: null },
];
let finishedParts  = []; // completed views
const MIN_3D_PHASE_FRAMES = 20;

// ── DOM refs ─────────────────────────────────────────────
const views = {
  setup:      document.getElementById('view-setup'),
  recording:  document.getElementById('view-recording'),
  processing: document.getElementById('view-processing'),
  results:    document.getElementById('view-results'),
  history:    document.getElementById('view-history'),
  pain:       document.getElementById('view-pain'),
  report:     document.getElementById('view-report'),
  settings:   document.getElementById('view-settings'),
  body:       document.getElementById('view-body'),
  backtest:   document.getElementById('view-backtest'),
  guided:     document.getElementById('view-guided'),
  exercise:   document.getElementById('view-exercise'),
  me:         document.getElementById('view-me'),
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
/** The three parts of the home view. Leaving an exercise goes back to the one it was opened from. */
const HOME_PARTS = ['today', 'checks', 'exercises'];
let homePart = 'today', listScroll = 0;
const TAB_OF = { history: 'progress', report: 'progress', me: 'me', settings: 'me', body: 'me' };

function showView(name, part = 'today') {
  if (name !== 'body') bodyView.close(); // releases the camera if a scan is running
  if (name !== 'backtest') { stopBackTest?.(); stopBackTest = null; }
  if (name !== 'exercise') { exerciseView.close(); draftView.close(); }
  if (name === 'setup') {
    homePart = part;
    for (const p of HOME_PARTS) document.getElementById(`home-${p}`).classList.toggle('hidden', p !== part);
    if (part === 'today') showToday();
    if (part === 'checks') {
      mountFullCard(document.getElementById('full-slot'), () => openGuided());
      // Drawn each time, as their athlete may have changed
      document.querySelectorAll('[data-thumb]').forEach(el => { el.innerHTML = screenThumb(el.dataset.thumb); });
    }
  }
  Object.values(views).forEach(v => v.classList.remove('active'));
  views[name].classList.add('active');
  const tab = TAB_OF[name] ?? (homePart === 'exercises' && ['setup', 'exercise'].includes(name) ? 'exercises' : 'home');
  headerNav.querySelectorAll('.nav-btn').forEach(b => { if (b.id === `nav-${tab}-btn`) b.setAttribute('aria-current', 'page'); else b.removeAttribute('aria-current'); });
}
/** Back to where the exercise was opened from, at the same place in the list. */
function leaveExercise() {
  showView('setup', homePart);
  window.scrollTo(0, homePart === 'exercises' ? listScroll : 0);
}
const go = (name, part) => { showView(name, part); window.scrollTo(0, 0); };

// ── Going back, with the phone's own gesture or button ────
const AGAIN_MS = 3000;
let backAskedAt = -Infinity;
/** Something would stop or be lost, so it takes a second swipe. */
function reallyBack(words) {
  const now = performance.now(), sure = now - backAskedAt < AGAIN_MS;
  backAskedAt = sure ? -Infinity : now;
  if (!sure) showToast(words);
  return sure;
}
const viewName = () => Object.keys(views).find(name => views[name].classList.contains('active'));
const onboarding = () => !obOverlay.classList.contains('hidden');
const atStart = () => (onboarding() ? !!document.getElementById('ob-accept') : viewName() === 'setup' && homePart === 'today');
/** One step back. @returns {boolean} false when there is nowhere further back, so the app may close */
function goBack() {
  const press = (root, ...selectors) => { const el = selectors.map(q => root.querySelector(q)).find(Boolean); el?.click(); return !!el; };
  if (atStart()) return false;
  if (onboarding()) { press(obOverlay, '#ob-back', '#ob-prev', '#ob-skip-tut'); return true; }
  const name = viewName(), root = views[name];
  const filming = { recording: '#cancel-btn', backtest: '#sp-cancel', body: '#b-cancel, #sp-cancel' }[name];
  if (filming && root.querySelector(filming)) { if (reallyBack('Go back again to stop this test')) press(root, filming); return true; }
  if (name === 'exercise') {
    if (exerciseView.running) { if (reallyBack('Go back again to stop. Finished sets are kept')) exerciseView.stopNow(); return true; }
    if (root.querySelector('[data-go=cancel]')) { if (reallyBack('Go back again to close without saving')) press(root, '[data-go=cancel]'); return true; }
    if (!press(root, '[data-go=keep]', '[data-go=list]', '[data-go=back]', '[data-go=home]')) leaveExercise();
    return true;
  }
  if (name === 'pain') showToast('Answer this first, so your test is saved');
  else if (name === 'report') press(root, '#report-back-btn');
  else if (name === 'settings') showMe();
  else if (name === 'body') { if (!press(root, '#b-back')) showMe(); }
  else if (['results', 'guided', 'error'].includes(name)) { resetApp(); go('setup', 'checks'); }
  else if (name !== 'processing') go('setup');
  return true;
}
window.goBack = goBack; // called by the Android app
if (!window.Capacitor?.isNativePlatform?.()) {
  // In a browser one extra entry in its history catches the gesture. It's put back while there is somewhere to go
  let waiting = false;
  const catchNext = () => { if (!waiting && !atStart()) { waiting = true; history.pushState({ app: true }, ''); } };
  document.addEventListener('click', () => setTimeout(catchNext, 50));
  window.addEventListener('popstate', () => { waiting = false; if (goBack()) catchNext(); else history.back(); });
}

mountIcons();

function updateHeader() {
  const tabs = [['home', 'home', 'Today'], ['exercises', 'dumbbell', 'Exercises'], ['progress', 'progress', 'Progress'], ['me', 'me', 'Me']];
  headerNav.innerHTML = tabs.map(([id, picture, name]) => `<button class="nav-btn" id="nav-${id}-btn">${icon(picture, 24)}<span>${name}</span></button>`).join('');
  document.getElementById('nav-home-btn').addEventListener('click', () => go('setup'));
  document.getElementById('nav-exercises-btn').addEventListener('click', () => go('setup', 'exercises'));
  document.getElementById('nav-progress-btn').addEventListener('click', loadHistory);
  document.getElementById('nav-me-btn').addEventListener('click', showMe);
  document.getElementById('checks-back').addEventListener('click', () => go('setup'));
}

function showMe() {
  mountMe(document.getElementById('me-slot'), { body: () => { bodyView.open(); go('body'); }, settings: () => { loadSettings('profile'); window.scrollTo(0, 0); } });
  go('me');
}

function showToday() {
  mountToday(document.getElementById('home-today'), {
    greeting: getUserFirstName() ? buildGreeting(getUserFirstName()) : 'Let\'s move',
    me: showMe, checks: () => go('setup', 'checks'),
    plan: () => openExercisePage(planView.open), workout: () => openExercisePage(() => exerciseView.openStarter()),
  });
}

// ── Assessment instructions ───────────────────────────────
const SCREEN_INSTRUCTIONS = {
  squat: {
    title: 'Bodyweight Squat',
    desc: 'Squat slowly, as low as is comfortable.',
    cues: [
      'Stand with your feet shoulder-width apart and your toes turned out a little',
      'Push your hips back and bend your knees, with your heels flat on the floor',
      'Keep your knees in line with your toes',
      'Go down until your thighs are level with the floor, or as low as is comfortable',
    ],
    camera: 'At hip height, about 2 m away. The front view shows your knees and whether you shift to one side. The side view shows your ankles and how far you lean.',
  },
  lunge: {
    title: 'Split Squat',
    desc: side => `One foot in front of the other, with your <strong>${side}</strong> foot forward. Both feet stay where they are.`,
    cues: side => [
      `Put your ${side} foot forward and the other one back`,
      'Lower straight down, without stepping',
      'Keep your front knee over your ankle and your body upright',
      'Bring your back knee close to the floor, then push back up',
    ],
    camera: 'At hip height, about 2 m away, with all of you in the picture at the bottom. The front view shows your knees and whether you shift to one side. The side view shows your ankles and how far you lean.',
  },
  overhead: {
    title: 'Overhead Reach',
    desc: 'Raise both arms forward and up, as high as they will go.',
    cues: [
      'Stand with your feet hip-width apart and your arms by your sides',
      'Lift both arms together, with your thumbs up and elbows straight',
      'Keep your ribs down, and don\'t lean back to get higher',
      'Pause for a second at the top, then lower slowly',
      'Stop where it hurts, if it does',
    ],
    camera: 'At chest height, far enough back to leave room for your hands above your head. Only a side view shows how high you reach, so choose Side or All views for that.',
  },
  body: {
    title: 'Body measurements',
    desc: 'Face the camera and hold still for a few seconds while it measures you from joint to joint. You\'ll need your height.',
    cues: [
      'Stand with your legs straight and your arms slightly out',
      'Keep your whole body in the picture',
      'Check the lengths afterwards, then save them',
    ],
    camera: 'Set the camera upright at hip height, about 2 m away. Fitted clothing gives the best result.',
  },
  baseline: {
    title: 'Spine baseline',
    desc: 'Stand side-on. A voice asks you to stand tall, bend forward with a flat back, stand up, then bend forward again with a rounded back.',
    cues: [
      'Hold each position still until it moves on by itself',
      'Bend to about the same height both times',
      'Let your arms hang straight down, clear of your back',
      'Round only as far as is comfortable. Skip this if your back hurts',
    ],
    camera: 'Set the camera at hip height, about 2 m away. Wear something fitted so your back can be seen.',
  },
  hinge: {
    title: 'Hip Hinge',
    desc: 'Stand tall, then push your hips back and bend forward with a flat back and soft knees. Stand up again by driving your hips forward.',
    cues: [
      'Stand side-on, with your arms hanging straight down',
      'Push your hips back as if closing a door behind you',
      'Keep your back flat and your knees slightly bent',
      'Only bend as far as is comfortable. Skip this if your back hurts',
    ],
    camera: 'Set the camera at hip height, about 2 m away. Wear something fitted so your back can be seen.',
  },
  plank: {
    title: 'Plank',
    desc: 'Hold yourself up on your forearms or hands with your body in one straight line. The clock starts by itself, and stops when you come down.',
    cues: [
      'Lie side-on to the camera, then lift into your plank',
      'Keep your shoulders, hips and ankles in one line',
      'Breathe normally. The time is called out every 15 seconds',
      'Stop when your form goes, or straight away if anything hurts',
    ],
    camera: 'Set the phone low, near floor height, about 2 m away. Turning it sideways makes you larger in the picture.',
  },
  catcow: {
    title: 'Cat-Cow',
    desc: 'On your hands and knees, slowly round your back up as far as you can, then let it sink as far as you can.',
    cues: [
      'Hands under your shoulders and knees under your hips, side-on',
      'Round up: push the floor away and tuck your hips under',
      'Sink down: let your belly drop and lift your chest',
      'Pause for a second at each end, and stay within comfort',
    ],
    camera: 'Set the phone low, near floor height, about 2 m away and sideways. Wear something fitted so your back can be seen.',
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

/** Instructions and demo for a movement, view and side. */
function fillInstructions(card, screen, { view, nearSide, leadSide }) {
  const side  = screen === 'lunge' ? leadSide : nearSide;
  const instr = SCREEN_INSTRUCTIONS[screen];
  if (!instr) { card.innerHTML = ''; return; }

  const desc = typeof instr.desc === 'function' ? instr.desc(side) : instr.desc;
  const cues = typeof instr.cues === 'function' ? instr.cues(side) : instr.cues;

  card.innerHTML = `
    <div class="tile is-sun demo-tile"><div class="movement-demo"></div></div>
    <p class="guided-lead">${desc}</p>
    <ol class="exercise-steps">${cues.map(c => `<li><span>${c}</span></li>`).join('')}</ol>
    <details class="more"><summary>Where to put the phone</summary><p>${instr.camera}</p></details>
  `;
  // The front camera's picture is mirrored, so the demo is too, or copying it means facing the wrong way
  const scene = movementScene(screen, { view, nearSide, leadSide });
  playDemo(card.querySelector('.movement-demo'), facingMode === 'user' ? mirrored(scene) : scene, describe(screen));
}

const renderInstructions = () => fillInstructions(document.getElementById('instructions-card'), currentScreen,
  { view: currentAngle, nearSide: currentLateralSide, leadSide: currentSide });

// ── Screen / angle / side selectors ──────────────────────
const angleOptionGroup = document.getElementById('angle-option-group');

document.querySelector('.screen-item[data-screen=gait]').classList.toggle('hidden', !GAIT_ENABLED);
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

    const isGait = currentScreen === 'gait' || isBackTest(currentScreen); // filmed from the side only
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

    if (currentScreen === 'overhead') {
      // How high the arms go can't be seen from the front, so start on the view that shows everything
      currentAngle = '3d';
      is3D = true;
      document.querySelectorAll('.angle-btn').forEach(b => b.classList.toggle('active', b.dataset.angle === '3d'));
    }

    if (angleOptionGroup) angleOptionGroup.classList.toggle('hidden', isGait);
    document.querySelectorAll('.angle-btn-3d').forEach(b => b.classList.toggle('hidden', isGait));
    lungeOptions.classList.toggle('hidden', currentScreen !== 'lunge');
    lateralSideOptions.classList.toggle('hidden', isGait || is3D || currentAngle !== 'lateral');

    renderInstructions();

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
    renderInstructions();
  });
});

document.querySelectorAll('.lunge-options .toggle-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.lunge-options .toggle-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentSide = btn.dataset.side;
    renderInstructions();
  });
});

document.querySelectorAll('.lateral-side-options .toggle-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.lateral-side-options .toggle-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentLateralSide = btn.dataset.side;
    renderInstructions();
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
  const overhead = currentScreen === 'overhead';
  if (bodyH < (overhead ? 0.40 : 0.50)) return 'Move closer';
  if (bodyH > 0.88) return 'Move further away';
  if (overhead) {
    // Raised hands need room: about 1.2 torso lengths above the shoulders
    const hipY = Math.min(...[LM.LEFT_HIP, LM.RIGHT_HIP].map(i => lms[i].y)), top = Math.min(...shoulderYs);
    if (top - (hipY - top) * 1.2 < 0.01) return bodyH < 0.66 && Math.max(...ankleYs) < 0.88 ? 'Point the camera a little higher' : 'Move further away';
  }

  // Facing the right way: shoulders look wide from the front, narrow from the side
  const [ls, rs, lh, rh] = [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_HIP, LM.RIGHT_HIP].map(i => lms[i]);
  const aspect = preview.videoWidth / preview.videoHeight;
  const torso  = Math.abs((lh.y + rh.y) - (ls.y + rs.y)) / 2;
  const sideOn = Math.abs(ls.x - rs.x) * aspect < torso * 0.42;
  if (!isLateral && sideOn) return 'Turn to face the camera';
  if (isLateral) {
    const nearIsLeft = ls.z + lh.z < rs.z + rh.z; // smaller z is closer to the camera
    if (!sideOn || nearIsLeft !== (currentLateralSide === 'left')) return `Turn so your ${currentLateralSide} side faces the camera`;
  }

  // Horizontal centering (frontal views only)
  if (!isLateral) {
    const visShoulders = [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER].filter(i => lms[i].visibility > 0.5);
    const midX = visShoulders.reduce((s, i) => s + lms[i].x, 0) / visShoulders.length;
    // They face the camera, so the left of the picture is their right
    if (midX < 0.35) return 'Step to your left';
    if (midX > 0.65) return 'Step to your right';
  }

  return null; // good
}

// ── Recording ─────────────────────────────────────────────
document.getElementById('start-btn').addEventListener('click', () => { guidedStep = null; startRecording(); });

const newPart = () => createPart(currentScreen, {
  angle: currentAngle, lateralSide: currentAngle === 'lateral' ? currentLateralSide : null, leadSide: currentSide, ...(is3D && { label: PHASES_3D[phase3DIndex].label }),
});

/** What the scoring knows about the person, kept with a calibration recording. Never their name. */
function calibrationContext() {
  const { ageRange, sex } = getProfile();
  return { profile: { ageRange, sex }, lengths: getBody()?.lengths ?? null, baseline: getSpine(), hidden: hiddenFindings(), scoring_version: SCORING_VERSION };
}
const hiddenFindings = () => { const off = getDisabledFindings(); return FINDING_CATEGORIES.filter(c => off.has(c.key)).map(c => c.match); };

/** The movement in the corner, from the view being filmed. */
function showRecordingDemo() {
  const scene = movementScene(currentScreen, { view: currentAngle, nearSide: currentLateralSide, leadSide: currentSide });
  playDemo(document.getElementById('recording-demo'), facingMode === 'user' ? mirrored(scene) : scene, describe(currentScreen));
}

async function startRecording() {
  if (isBackTest(currentScreen)) { startBackTest(currentScreen); return; }
  restoreChoices();
  primeVoice();
  const startBtn = document.getElementById('start-btn');
  if (startBtn.disabled) return;
  startBtn.disabled = true; // a first high accuracy load can take a while
  const slowLoad = setTimeout(() => showToast('Loading body tracking…'), 600);
  await initPoseLandmarker(currentScreen).catch(() => {});
  await startSpine();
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

  // Initialise 3D or single-angle mode
  if (is3D) {
    phase3DIndex  = 0;
    finishedParts = [];
    // Set angle/side to match first phase
    currentAngle       = PHASES_3D[0].angle;
    currentLateralSide = PHASES_3D[0].lateralSide ?? currentLateralSide;
    updatePhaseIndicator();
  }
  part = newPart();
  trace = getCalibrating() ? createTrace(calibrationContext()) : null;

  bodyLengths    = currentScreen === 'gait' ? null : getBody()?.lengths ?? null;
  bodyScale      = bodyLengths ? createBodyScale(bodyLengths) : null;

  replayRecorder = createReplayRecorder();
  guide = createGuide();
  updateRepCount();
  updateVoiceButton();
  showRecordingDemo();

  isPositioning = true;
  positionGoodFrames = 0;
  setPositionOverlay('Looking for you…', 0);

  if (poseLandmarker) {
    drawingUtils = new DrawingUtils(skeletonCtx);
    startSkeletonLoop();
  }
}

// ── Full assessment ───────────────────────────────────────
/** Back to where the test was started from. */
function leaveTest(message) {
  if (guidedStep) { guidedStep = null; openGuided(message && { message }); return; }
  go('setup', 'checks');
  if (message) showToast(message, 'error');
}

function openGuided(last) {
  guidedView.open(last);
  showView('guided');
}

/** Set up the home screen's choices for a step, since recording reads them from there. */
function chooseTest({ screen, view = 'lateral', lead }) {
  document.querySelectorAll('.screen-row, .screen-item').forEach(el => el.classList.remove('active'));
  setupOptions.classList.remove('open');
  currentScreen = screen;
  currentAngle = view;
  is3D = view === '3d';
  document.querySelectorAll('.angle-btn').forEach(b => b.classList.toggle('active', b.dataset.angle === view));
  if (!lead) return;
  currentSide = lead;
  document.querySelectorAll('.lunge-options .toggle-btn').forEach(b => b.classList.toggle('active', b.dataset.side === lead));
}

function runGuidedStep(step) {
  guidedStep = step;
  if (step.screen) { chooseTest(step); startRecording(); return; }
  if (step.key === 'body') {
    showView('body');
    window.scrollTo(0, 0);
    bodyView.open({ onSaved: () => guidedStepDone(), onBack: () => leaveTest() });
    return;
  }
  showView('backtest');
  window.scrollTo(0, 0);
  stopBackTest = startSpineScan(views.backtest, {
    onStop: message => { stopBackTest = null; leaveTest(message); },
    onDone: ({ baseline }) => { stopBackTest = null; saveSpine(baseline); guidedStepDone(); },
  });
}

/** Results wait until the end, where they can be read together. */
function guidedStepDone(record) {
  const step = guidedStep;
  guidedStep = null;
  markStep(step.key, 'done');
  openGuided({ step, name: step.name, record });
}
/** Ties a recording to the full assessment it belongs to. */
const fullId = () => (guidedStep && getSession() ? { full_id: getSession().id } : {});

async function showFull(id, back) {
  const { records } = groupFull(await getAssessments(Infinity)).find(g => g.id === id) ?? { records: [] };
  if (records.length === 0) { showToast('No tests were recorded in this one.', 'error'); showView('setup'); return; }
  // Trying a test again replaces the earlier go
  const latest = [...new Map(records.map(r => [testKey(r), r])).values()].map(applyDisabledFindings);
  views.report.innerHTML = `
    <div class="report-wrap">
      <button type="button" class="back-link" id="report-back-btn">${icon('arrowLeft', 20)}${back ? 'Back' : 'Today'}</button>
      <h1 class="page-title">Your results</h1>
      <p class="page-lead">Full assessment, ${new Date(records[0].recorded_at).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' })}. ${latest.length} test${latest.length === 1 ? '' : 's'}.</p>
      ${wholeBodyHtml(latest)}
      <p class="report-disclaimer"><strong>Disclaimer:</strong> ${SCREENING_NOTE} The links between tests are possible explanations, not causes that were measured. Ask a physiotherapist or movement specialist before changing your training or rehabilitation.</p>
      <div class="report-actions">
        <button class="btn-primary" id="report-plan-btn">See my plan</button>
        <button class="guided-link" id="report-print-btn">Print or save as a PDF</button>
      </div>
    </div>`;
  document.getElementById('report-print-btn').addEventListener('click', () => {
    views.report.querySelectorAll('details').forEach(d => { d.open = true; });
    window.print();
  });
  document.getElementById('report-back-btn').addEventListener('click', back ?? resetApp);
  document.getElementById('report-plan-btn').addEventListener('click', () => { homePart = 'today'; openExercisePage(planView.open); });
  views.report.querySelectorAll('[data-record]').forEach(b => b.addEventListener('click', () => renderReport(latest[b.dataset.record], () => showFull(id, back))));
  showView('report');
  window.scrollTo(0, 0);
}

/** Hinge, plank and cat-cow follow the back outline, on their own camera screen. */
function startBackTest(screen) {
  const recorder = createReplayRecorder(), extra = getCalibrating() ? createTrace(calibrationContext()) : null;
  const { create, hint } = BACK_TESTS[screen];
  let began = null;
  showView('backtest');
  window.scrollTo(0, 0); // Start is far down the page
  stopBackTest = startSpineScan(views.backtest, {
    onStop: message => { stopBackTest = null; leaveTest(message); },
    onDone: measured => {
      stopBackTest = null;
      askAboutPain(pain => saveBackTest(screen, measured, { ...recorder.finish(), ...(began !== null && { trace: extra.finish() }) }, pain));
    },
  }, {
    hint, canFinish: true,
    create: () => create({ target: getRepTarget(), baseline: getSpine(), typical: typicalHold(getProfile()) }),
    onStart: info => recorder.startSegment(info),
    onEveryFrame: extra && ((now, landmarks, back, started, aspect) => {
      if (began === null) { began = now; extra.startView({ angle: 'lateral', aspect }); }
      extra.add(now - began, landmarks, back, started);
    }),
    onFrame: (t, landmarks, back) => { recorder.add(t, landmarks); recorder.addBack(t, back); },
  });
}

async function saveBackTest(screen, measured, replay, pain) {
  try {
    const record = toRecord(screen, measured, {
      pain, pose_model: 'full', scoring_version: SCORING_VERSION, recorded_at: new Date().toISOString(), synced: false, server_id: null, ...fullId(),
    }, getProfile());
    const id = await saveAssessment(record);
    await saveReplay(id, replay).catch(() => showToast('Results saved, but there was no room for the replay.', 'error'));
    const rem = getReminderSettings();
    if (rem.enabled) saveReminderSettings({ ...rem, lastAssessmentAt: record.recorded_at });
    if (guidedStep) { guidedStepDone(record); return; }
    const shown = applyDisabledFindings(record);
    const sameTest = (await getAssessments(200)).filter(a => testKey(a) === testKey(record));
    renderMeasured(shown, replay, sameTest);
    if (replay.trace) askWhatHappened(views.results, { ...record, id });
    showView('results');
    window.scrollTo(0, 0);
  } catch (err) { showError(err.message); }
}

function backFindingHtml(f, data) {
  const c = RATING_COLOR[f.severity], rec = getRecommendationInfo(f.name);
  return `
    <div class="finding-card${isDisputed(f.name, data.recorded_at) ? ' is-disputed' : ''}" style="--border-color:${c}">
      <div class="finding-header">
        <span class="severity-badge" style="background:${c}">${RATING_LABEL[f.severity]}</span>
        <span class="finding-name">${f.name}</span>
      </div>
      ${measureHtml(f, data.views[0].reps.some(r => r.findings.some(x => x.name === f.name)))}
      <p class="finding-desc">${f.description}</p>
      <p class="finding-what"><strong>What it means:</strong> ${rec.means}</p>
      <ul class="finding-tips">${rec.tips.map(t => `<li>${t}</li>`).join('')}</ul>
      <div class="finding-footer">${disputeBtnHtml(f.name, f.metric_value, data.recorded_at)}</div>
    </div>`;
}

function renderMeasured(data, replay, sameTest) {
  views.results.innerHTML = `
    <div class="results-body">
      ${resultsHeadHtml(data)}
      ${confidenceNote(data)}
      ${data.findings.map(f => backFindingHtml(f, data)).join('')}
      ${measuredHtml(data, true)}
      ${sameTest.length > 1 ? `<div class="round-card"><h2>Compared with last time</h2>${changeHtml(sameTest, getThresholds())}</div>` : ''}
      <div data-replay></div>
      <p class="screening-note">${SCREENING_NOTE}</p>
      <div class="results-actions">
        <button class="btn-primary" id="again-btn">${icon('repeat', 18)} Do another test</button>
        <div class="guided-row"><button class="guided-link" id="history-from-results-btn">See my progress</button></div>
      </div>
    </div>`;
  wireReplay(views.results, data, replay);
  wireSpineSetup();
  wireDisputeButtons(views.results, [], null);
  wireResultsHead();
  document.getElementById('history-from-results-btn').addEventListener('click', loadHistory);
}

/** Back rounding needs a side-view squat and the person's own baseline. */
async function startSpine() {
  spine = spineProblem = null;
  const baseline = getSpine();
  if (!baseline || currentScreen !== 'squat' || (currentAngle !== 'lateral' && !is3D)) return;
  try {
    spine = { baseline, tracker: await createSpineTracker(activePoseModel, baseline.delegate) };
  } catch { spineProblem = 'the outline tracking could not load'; }
}

/** Carry on without it: the assessment itself doesn't need the outline. */
function dropSpine(problem) {
  spine.tracker.release();
  spine = null;
  spineProblem = problem;
}

function getBodyH(lms) {
  const shoulderYs = [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER]
    .filter(i => lms[i].visibility > 0.5).map(i => lms[i].y);
  const ankleYs = [LM.LEFT_ANKLE, LM.RIGHT_ANKLE]
    .filter(i => lms[i].visibility > 0.5).map(i => lms[i].y);
  if (!shoulderYs.length || !ankleYs.length) return 0;
  return Math.max(...ankleYs) - Math.min(...shoulderYs);
}

/**
 * A multi-view recording steps through the views by changing the angle and side,
 * so read the choices back from the buttons before each start.
 */
function restoreChoices() {
  if (currentScreen === 'gait') return;
  currentAngle = document.querySelector('.angle-btn.active').dataset.angle;
  is3D = currentAngle === '3d';
  currentLateralSide = document.querySelector('.lateral-side-options .toggle-btn.active').dataset.side;
}

const REPS_KEY = 'ms_rep_target';
/** Reps before a recording stops itself; 0 means it's stopped by hand. */
function getRepTarget() {
  const saved = localStorage.getItem(REPS_KEY);
  return saved === null ? 5 : Number(saved);
}
/** Three per view is enough for multi-view, which is three recordings in one. */
const repTarget = () => (currentScreen === 'gait' ? 0 : is3D ? Math.min(3, getRepTarget()) : getRepTarget());

function updateRepCount() {
  const el = document.getElementById('rep-count');
  el.classList.toggle('hidden', currentScreen === 'gait');
  const target = repTarget(), done = part?.count ?? 0;
  el.textContent = target ? `Rep ${done} of ${target}` : `Reps ${done}`;
  document.getElementById('stop-hint').textContent = currentScreen === 'gait' ? 'Stops when you walk out of view'
    : target ? `Stops by itself after ${target} reps` : "Press stop when you've finished your reps";
}

function updateVoiceButton() {
  const btn = document.getElementById('voice-btn');
  const on = getVoiceOn();
  btn.classList.toggle('hidden', !voiceSupported);
  btn.innerHTML = `${icon(on ? 'voice' : 'voiceOff', 24)}<span>Voice ${on ? 'on' : 'off'}</span>`;
  btn.setAttribute('aria-pressed', on);
}
document.getElementById('voice-btn').addEventListener('click', () => {
  setVoiceOn(!getVoiceOn());
  updateVoiceButton();
});

/** Call out the rep, and finish once there are enough. */
function onRepDone() {
  updateRepCount();
  const target = repTarget(), done = part.count;
  if (!target || done < target) { say(repCall(done, target)); return; }
  if (is3D) nextAngle();
  else { stopRecording(); }
}

function startMessage() {
  const target = repTarget();
  const NAME = { squat: 'squat', lunge: 'split squat', overhead: 'reach' };
  if (currentScreen === 'gait') return 'Go. Walk past the camera.';
  return target ? `Go. Do ${numberWord(target)} slow ${NAME[currentScreen]}${currentScreen === 'overhead' ? 'es, arms forward and up. Pause at the top' : 's'}.` : 'Go.';
}

function beginRecording() {
  isPositioning = false;
  if (!is3D || phase3DIndex === 0) trackedFrames = untrackedFrames = 0;
  lostFrames = 0;
  recordingStart = lastSeenAt = performance.now();
  const aspect = preview.videoWidth / preview.videoHeight;
  replayRecorder.startSegment({ aspect, mirrored: facingMode === 'user' });
  trace?.startView({ ...part.view, aspect, scaleSamples: bodyScale?.samples ?? [] });
  updateRepCount();
  say(startMessage());
  recordingFrameCount = 0;
  walkTowardFrames = 0;
  debugCapturedFrames = 0;
  smoothedLms        = null;
  document.getElementById('position-overlay').classList.add('hidden');
  views.recording.classList.remove('is-positioning');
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
  finishedParts.push(part);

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
    askAboutPain();
    return;
  }

  // Advance to next phase
  phase3DIndex++;
  const phase = PHASES_3D[phase3DIndex];
  currentAngle       = phase.angle;
  currentLateralSide = phase.lateralSide ?? currentLateralSide;

  part = newPart();

  bodyScale?.reset();

  // Transition: stop recording, restart positioning for new angle
  isRecording    = false;
  isPositioning  = true;
  positionGoodFrames = 0;
  nextAngleBtn.classList.add('hidden');
  updatePhaseIndicator();
  showRecordingDemo();

  // Show turn instruction in overlay
  const prevPhase = PHASES_3D[phase3DIndex - 1];
  setPositionOverlay(`${prevPhase.label} done. ${prevPhase.turnMsg}`, 0);
  updateRepCount();
  guide = createGuide();
  say(`Good. Now turn so your ${phase.lateralSide} side faces the camera.`);
}

nextAngleBtn.addEventListener('click', nextAngle);

const SPOKEN = {
  'Step fully into frame': 'I need to see your whole body.',
  'Move closer': 'Move closer to the camera.',
  'Move further away': 'Step back a little.',
};

function setPositionOverlay(msg, progress) {
  document.getElementById('position-overlay').classList.remove('hidden');
  views.recording.classList.add('is-positioning');
  document.getElementById('position-message').textContent = msg;
  document.getElementById('position-bar').style.width = `${Math.round(progress * 100)}%`;
  document.getElementById('position-hint').style.opacity = progress > 0 ? '1' : '0';
}

// ── Debug overlay ─────────────────────────────────────────
let debugCapturedFrames = 0;

function row(label, value, cls = '') {
  return `<div class="dbg-row"><span class="dbg-label">${label}</span><span class="dbg-val ${cls}">${value}</span></div>`;
}

function updateDebugOverlay(angles, atDepth, capturedFrames) {
  if (!getShowAngleOverlay()) return;
  const fmt = v => (v == null ? '—' : v.toFixed(3));
  const fmtDeg = v => (v == null ? '—' : v.toFixed(1) + '°');

  const lv = angles.leftKneeFrontalAngle;
  const rv = angles.rightKneeFrontalAngle;
  const lCls = lv == null ? '' : lv > 0.10 ? 'bad' : lv > 0.04 ? 'warn' : '';
  const rCls = rv == null ? '' : rv > 0.10 ? 'bad' : rv > 0.04 ? 'warn' : '';

  debugOverlay.innerHTML =
    row('hip drop', fmt(angles.hipDrop) + (atDepth ? ' ●' : ' ○'), atDepth ? 'capturing' : '') +
    row('captured', capturedFrames) +
    '<hr class="dbg-sep">' +
    row('L valgus', fmt(lv), lCls) +
    row('R valgus', fmt(rv), rCls) +
    '<hr class="dbg-sep">' +
    row('trunk lean', fmtDeg(angles.trunkLeanDegrees)) +
    row('lat shift', fmt(angles.lateralTrunkShift)) +
    row('pelvic tilt', fmtDeg(angles.pelvicTiltDegrees));
}

// ── Skeleton loop ─────────────────────────────────────────
let loopErrorLogged = false;
/** A camera that is still opening can report a picture of a few dots, with the wrong shape. */
const MIN_PICTURE = 32;
function startSkeletonLoop() {
  loopErrorLogged = false;
  let lastTs = -1;
  function loop() {
    if (!poseLandmarker) return;
    // The same shape as the picture, so the lines stay on the person however the screen is shaped
    const ready = preview.videoWidth > MIN_PICTURE, w = ready ? preview.videoWidth : skeletonCanvas.offsetWidth, h = ready ? preview.videoHeight : skeletonCanvas.offsetHeight, thick = Math.max(2.5, Math.min(w, h) / 180);
    if (skeletonCanvas.width !== w || skeletonCanvas.height !== h) {
      skeletonCanvas.width = w; skeletonCanvas.height = h;
    }
    skeletonCtx.clearRect(0, 0, w, h);
    const now = performance.now();
    if (now !== lastTs && preview.readyState >= 2 && preview.videoWidth > MIN_PICTURE) {
      lastTs = now;
      try {
        if (spine?.tracker.tooSlow()) dropSpine('this device is too slow to follow your outline');
        const result = spine ? spine.tracker.detect(preview, now) : poseLandmarker.detectForVideo(preview, now);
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

          // Skeleton colour: green when position is good, indigo otherwise
          const skelColor = (isPositioning && positionGoodFrames > 0)
            ? 'rgba(16,185,129,.85)' : 'rgba(122,79,201,.85)';
          drawingUtils.drawConnectors(lms, PoseLandmarker.POSE_CONNECTIONS, {
            color: skelColor, lineWidth: thick,
          });
          drawingUtils.drawLandmarks(lms, {
            color: '#ffffff', fillColor: isPositioning && positionGoodFrames > 0
              ? 'rgba(16,185,129,.7)' : 'rgba(122,79,201,.7)',
            lineWidth: thick / 2.5, radius: thick * 1.5,
          });

          poseStatus.textContent = 'Pose detected';
          poseStatus.classList.add('detected');

          if (isPositioning) {
            bodyScale?.update(square, 1, currentAngle === 'lateral' ? currentLateralSide : null);
            const guidance = checkPosition(lms);
            if (guidance === null) {
              if (positionGoodFrames === 0) positionGoodSince = now;
              positionGoodFrames++;
              const pct = (now - positionGoodSince) / POSITION_HOLD_MS;
              setPositionOverlay('Good. Hold still', Math.min(pct, 1));
              guide.update('Good. Hold still.', now);
              if (pct >= 1) beginRecording();
            } else {
              positionGoodFrames = 0;
              setPositionOverlay(guidance, 0);
              guide.update(SPOKEN[guidance] ?? guidance, now);
            }
          } else if (isRecording && part) {
            recordingFrameCount++;
            trackedFrames++;
            untrackedFrames += lostFrames;
            lostFrames = 0;
            lastSeenAt = now;
            guide.update(null, now);
            const t = now - recordingStart;
            replayRecorder.add(t, lms);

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

            const back = spine && currentAngle === 'lateral' ? spine.tracker.measure(now) : null;
            if (back) replayRecorder.addBack(t, back);
            trace?.add(t, lms, back);
            const { repDone, angles, atDepth, tooShallow } = part.add(t, square, { back, bodyScale });
            if (tooShallow) {
              say("Not low enough to count. Go lower only if it's comfortable.");
              showToast("That one wasn't low enough to count");
            }
            if (repDone) {
              onRepDone();
              if (!isRecording && !isPositioning) return; // that was the last one
              if (isPositioning) { animFrameId = requestAnimationFrame(loop); return; }
            }
            if (atDepth) debugCapturedFrames++;
            if (angles && recordingFrameCount % 4 === 0) updateDebugOverlay(angles, atDepth, debugCapturedFrames);

            // 3D mode: reveal Next/Finish button once minimum frames collected
            if (is3D && part.frames >= MIN_3D_PHASE_FRAMES) {
              const isLastPhase = phase3DIndex >= PHASES_3D.length - 1;
              nextAngleBtn.textContent = isLastPhase ? 'Finish' : 'Next';
              nextAngleBtn.classList.remove('hidden');
            }
          }
        } else {
          poseStatus.textContent = 'Looking for you…';
          poseStatus.classList.remove('detected');
          if (isRecording) {
            lostFrames++;
            const lostFor = now - lastSeenAt;
            // Walking out of the picture is how a gait recording ends
            if (currentScreen === 'gait' && recordingFrameCount >= 20 && lostFor > 2500) { stopRecording(); return; }
            if (lostFor > 1500) guide.update("I can't see you. Step back into view.", now);
          }
          if (isPositioning) {
            positionGoodFrames = 0;
            setPositionOverlay('Step fully into frame', 0);
            guide.update(SPOKEN['Step fully into frame'], now);
          }
        }
      } catch (err) {
        // Skip the frame, but leave a trace: a repeated error would look like a freeze
        if (!loopErrorLogged) console.error('Pose loop', err);
        loopErrorLogged = true;
      }
    }
    animFrameId = requestAnimationFrame(loop);
  }
  animFrameId = requestAnimationFrame(loop);
}

function stopSkeletonLoop() {
  spine?.tracker.release();
  if (animFrameId) { cancelAnimationFrame(animFrameId); animFrameId = null; }
  skeletonCtx.clearRect(0, 0, skeletonCanvas.width, skeletonCanvas.height);
}

document.getElementById('stop-btn').addEventListener('click', stopRecording);

function stopRecording() {
  const wasPositioning = isPositioning;
  stopTimer(); stopSkeletonLoop();
  isRecording = isPositioning = false;
  nextAngleBtn.classList.add('hidden');
  phaseIndicator.classList.add('hidden');
  debugOverlay.classList.add('hidden');
  // Stopped while turning to a view that never started: nothing to add
  if (is3D && part && !wasPositioning) finishedParts.push(part);
  mediaStream?.getTracks().forEach(t => t.stop());
  askAboutPain();
}

document.getElementById('cancel-btn').addEventListener('click', () => {
  hush();
  isPositioning = false; positionGoodFrames = 0;
  recordingFrameCount = 0; walkTowardFrames = 0;
  finishedParts = [];
  stopTimer(); stopSkeletonLoop();
  isRecording = false;
  nextAngleBtn.classList.add('hidden');
  phaseIndicator.classList.add('hidden');
  debugOverlay.classList.add('hidden');
  mediaStream?.getTracks().forEach(t => t.stop());
  leaveTest();
});

document.getElementById('flip-btn').addEventListener('click', async () => {
  facingMode = facingMode === 'environment' ? 'user' : 'environment';
  renderInstructions();
  showRecordingDemo();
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

/** Pain matters however good the movement looks, so ask before showing results. */
function askAboutPain(then = analyseLocally) {
  say(guidedStep ? 'Done. Come back to the screen.' : 'All done. Come back to the screen for your results.');
  const areas = new Set();
  const finish = reported => {
    showView('processing');
    then({ reported, areas: [...areas] });
  };
  views.pain.innerHTML = `
    <div class="guided pain-ask">
      ${faceHtml('is-big')}
      <h1>Did anything hurt?</h1>
      <p class="guided-lead">Pain matters more than how the movement looked.</p>
      <div class="pain-choices">
        <button class="tile is-sky is-link" id="pain-no"><strong>No pain</strong>${icon('check', 24)}</button>
        <button class="tile is-peach is-link" id="pain-yes"><strong>Yes, I had pain</strong>${icon('chevronRight', 20)}</button>
      </div>
      <div id="pain-where" class="hidden">
        <h2 class="section-title">Where? Choose all that apply</h2>
        <div class="ob-chip-row">
          ${PAIN_AREAS.map(p => `<button class="ob-chip" aria-pressed="false" data-pain="${p}">${p}</button>`).join('')}
        </div>
        <div class="guided-actions"><button class="btn-primary" id="pain-continue">${guidedStep ? 'Continue' : 'See results'}</button></div>
      </div>
    </div>`;
  document.getElementById('pain-no').addEventListener('click', () => finish(false));
  document.getElementById('pain-yes').addEventListener('click', () => {
    views.pain.querySelector('.pain-choices').classList.add('hidden');
    document.getElementById('pain-where').classList.remove('hidden');
  });
  views.pain.querySelectorAll('[data-pain]').forEach(chip => chip.addEventListener('click', () => {
    const { pain } = chip.dataset;
    if (!areas.delete(pain)) areas.add(pain);
    chip.classList.toggle('active', areas.has(pain));
    chip.setAttribute('aria-pressed', areas.has(pain));
  }));
  document.getElementById('pain-continue').addEventListener('click', () => finish(true));
  showView('pain');
  window.scrollTo(0, 0);
}

function painBannerHtml(pain) {
  if (!pain?.reported) return '';
  const where = pain.areas.length ? `: ${pain.areas.join(', ').toLowerCase()}` : '';
  return `
    <div class="pain-banner">
      <strong>Pain reported${where}</strong>
      <p>Pain matters more than any rating here. Avoid loading this movement and see a doctor or physiotherapist.</p>
    </div>`;
}

async function analyseLocally(pain) {
  try {
    if (!part) { showError('No recording data found. Please try again.'); return; }
    const multi = is3D && finishedParts.length > 0, trackedFraction = trackedFrames / Math.max(1, trackedFrames + untrackedFrames);
    const replay = replayRecorder.finish();
    const result = {
      ...rateRecording({
        screen: currentScreen, parts: multi ? finishedParts : [part], multi, trackedFraction, replay,
        settings: { thresholds: getThresholds(), profile: getProfile(), lengths: bodyLengths, baseline: spine?.baseline, spineProblem },
      }),
      pain, pose_model: activePoseModel,
    };
    // Only what the scoring really used
    const extra = trace?.finish({ lengths: bodyLengths, baseline: spine?.baseline ?? null, spineProblem, multi, trackedFraction });

    const record = {
      ...result,
      recorded_at: new Date().toISOString(),
      synced:      false,
      server_id:   null,
      ...fullId(),
    };

    const localId = await saveAssessment(record);
    // The result matters more than its replay, so a full device doesn't lose it
    await saveReplay(localId, extra?.views.length ? { ...replay, trace: extra } : replay).catch(() => showToast('Results saved, but there was no room for the replay.', 'error'));
    result.id = localId;
    result.recorded_at = record.recorded_at;
    result.saved = true;

    // Update reminder's last-assessment timestamp
    const rem = getReminderSettings();
    if (rem.enabled) saveReminderSettings({ ...rem, lastAssessmentAt: record.recorded_at });

    if (guidedStep) { guidedStepDone(applyDisabledFindings(record)); return; }
    renderResults(applyDisabledFindings(result), replay);
    if (extra?.views.length) askWhatHappened(views.results, result);
    showView('results');
    window.scrollTo(0, 0);
    if (activePoseModel === 'heavy' && recordingFrameCount / Math.max(1, secondsElapsed) < 10) {
      showToast('High accuracy tracking is slow on this device. Standard may work better.');
    }

  } catch (err) {
    showError(err.message);
  }
}

// ── Results rendering ─────────────────────────────────────

const SCREENING_NOTE = 'This is a screening tool, not a diagnosis. Its cutoffs have not been clinically validated.';

const repTotal = data => (data.views ?? []).reduce((n, v) => n + v.reps.length, 0);

/** Things seen on one rep only: worth a mention, not a rating. */
function oneOffHtml(data) {
  if (!data.one_off?.length) return '';
  return `<p class="one-off">Seen on one rep only, so not rated: ${data.one_off.map(o => `${o.name.toLowerCase()} (rep ${o.rep + 1})`).join(', ')}.</p>`;
}

/** "9% of hip width (limit 4%)" plus how often, and a link into the replay. */
function measureHtml(f, canWatch) {
  return `<p class="finding-measure">${formatMeasurement(f)}</p>
    ${repsText(f) ? `<p class="finding-reps">${repsText(f)}</p>` : ''}
    ${f.confidence ? `<p class="finding-confidence"><span class="conf-bars" data-level="${f.confidence.level}" aria-hidden="true"><i></i><i></i><i></i></span>${confidenceText(f)}</p>` : ''}
    ${canWatch ? `<button type="button" class="watch-btn" data-watch="${f.name}">${icon('play', 14)} Watch this</button>` : ''}`;
}

/** Shown once wherever findings carry a confidence. */
const confidenceNote = data => (data.findings.some(f => f.confidence)
  ? '<p class="confidence-note">Confidence is how sure the tracking is, not how serious the finding is.</p>' : '');

/** Calibration mode. Takes the full record, as hidden findings are judged separately. */
function askWhatHappened(container, record) {
  mountTruthCard(container.querySelector('[data-truth]'), record, { hidden: hiddenFindings(), save: truth => saveTruth(record.id, truth) });
}

/** Fill a [data-replay] slot and connect the "Watch this" buttons around it. */
function wireReplay(container, data, replay) {
  const slot = container.querySelector('[data-replay]');
  const player = slot && mountReplay(slot, data, replay);
  container.querySelectorAll('[data-watch]').forEach(btn => {
    if (player) btn.addEventListener('click', () => player.watch(btn.dataset.watch));
    else btn.remove();
  });
}

function wireSpineSetup() {
  views.results.querySelector('[data-spine-setup]')?.addEventListener('click', () => {
    bodyView.open();
    showView('body');
    bodyView.showSpine();
  });
}

/** How high each arm went, against what's usual for the person's age. */
function reachHtml(data) {
  const arms = (data.views ?? []).filter(v => Number.isFinite(v.metrics.reachDegrees));
  if (data.screen_type !== 'overhead' || arms.length === 0) return '';
  const usual = data.limits?.reachDegrees;
  return `
    <div class="round-card">
      <h2>How high you reached</h2>
      <dl class="measured">${arms.map(v => `<div><dt>${v.near_side === 'right' ? 'Right' : 'Left'} arm</dt><dd>${Math.round(v.metrics.reachDegrees)}°</dd></div>`).join('')}</dl>
      <p class="round-note">Straight up is 180°, measured from your trunk so leaning back doesn't add to it.${usual ? ` Rated below ${usual}°, from 2,404 people without shoulder trouble${getProfile().ageRange ? '' : '. Set your age in Settings for a closer comparison'}. Source: <a href="${REACH_SOURCE.url}" target="_blank" rel="noopener">${REACH_SOURCE.text}</a>.` : ''}</p>
    </div>`;
}

/** The top of every result: what was done, how it went, and that in words. */
function resultsHeadHtml(data) {
  const reps = repTotal(data), steps = data.screen_type === 'gait' ? data.step_count : null, count = data.findings.length, rated = !['not_assessable', 'measured'].includes(data.worst_severity);
  const facts = [steps != null && `${steps} step${steps === 1 ? '' : 's'}`, reps && `${reps} rep${reps === 1 ? '' : 's'}`, data.is_3d ? 'all views' : data.camera_angle && `${(ANGLE_LABEL[data.camera_angle] ?? '').toLowerCase()} view`].filter(Boolean).join(', ');
  return `
      <button type="button" class="back-link" id="results-back">${icon('arrowLeft', 20)}Movement check</button>
      <h1 class="page-title">${data.screen_name}</h1>
      <p class="page-lead">${facts.replace(/^./, c => c.toUpperCase())}. Saved to your history.</p>
      ${painBannerHtml(data.pain)}<div data-truth></div>
      ${rated ? `<div class="tiles score">
        <div class="tile is-sky"><strong class="tile-number">${count}</strong><p>${count === 1 ? 'thing' : 'things'} to look at</p></div>
        <div class="tile is-lilac"><strong class="tile-status">${statusText(data)}</strong><p>overall</p></div>
      </div>` : ''}
      <div class="tile is-sun coach-tip">${faceHtml('is-light')}<p>${generateSummary(data)}</p></div>`;
}

const wireResultsHead = () => { for (const id of ['again-btn', 'results-back']) document.getElementById(id).addEventListener('click', () => { resetApp(); go('setup', 'checks'); }); };

function renderResults(data, replay) {
  const notAssessable = data.worst_severity === 'not_assessable';

  // ── Header ──────────────────────────────────────────────
  let html = `
    <div class="results-body">
      ${resultsHeadHtml(data)}
    ${reachHtml(data)}
    ${data.skipped_views?.length && !notAssessable ? `<p class="body-used">Not enough was captured to rate: ${data.skipped_views.join(', ')}.</p>` : ''}
    ${data.body_measurements_used ? '<p class="body-used">Scored using your body measurements.</p>' : ''}
  `;

  html += `${oneOffHtml(data)}<div data-replay></div>${notAssessable ? '' : roundingHtml(data, !getSpine())}`;

  // ── Findings ─────────────────────────────────────────────
  if (data.findings.length > 0) {
    // Build Left/Right pair map to detect side-to-side asymmetries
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
    // Only flag as asymmetric when both sides are present and ratings differ
    const asymTypes = new Set();
    for (const [base, pair] of sideMap) {
      if (pair.left && pair.right && pair.left.severity !== pair.right.severity) {
        asymTypes.add(base);
      }
    }

    html += confidenceNote(data);
    for (const [region, regionFindings] of groupByRegion(data.findings)) {
    html += `<h2 class="section-title">${region}</h2>`;
    for (const f of regionFindings) {
      const c = RATING_COLOR[f.severity];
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
          if (otherF && RATING_ORDER[f.severity] > RATING_ORDER[otherF.severity]) {
            asymHtml = `<span class="side-asym-badge">
              ${icon('warning', 12)}
              Worse than ${otherSide} side (${RATING_LABEL[otherF.severity].toLowerCase()})
            </span>`;
          }
        }
      }

      html += `
        <div class="finding-card${isDisputed(f.name, data.recorded_at) ? ' is-disputed' : ''}" style="--border-color:${c}">
          <div class="finding-header">
            <span class="severity-badge" style="background:${c}">${RATING_LABEL[f.severity]}</span>
            <span class="finding-name">${f.name}</span>
          </div>
          ${measureHtml(f, true)}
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
    }
    const suggestion     = getAdaptiveSuggestion(data.findings.map(f => f.name));
    const suggFromMissed = getAdaptiveFromSuggestions(data.findings.map(f => f.name));
    html += adaptiveBannerHtml(suggestion);
    html += suggestionBannerHtml(suggFromMissed);
  }
  if (!notAssessable) html += missedFindingsPanelHtml(data.findings.map(f => f.name), data.recorded_at);

  // ── Biomechanical Measurements (collapsible) ──────────────
  let statsHtml = '';
  if (data.stats.length > 0) {
    statsHtml += `<div class="stats-grid">`;
    for (const s of visibleStats(data)) {
      statsHtml += `
        <div class="stat-card">
          <div class="stat-name">${s.name}</div>
          <div class="stat-values">
            <div class="stat-item"><span class="stat-label">Min</span><span class="stat-value">${formatStat(s.field, s.min)}</span></div>
            <div class="stat-item mean"><span class="stat-label">Mean</span><span class="stat-value">${formatStat(s.field, s.mean)}</span></div>
            <div class="stat-item"><span class="stat-label">Max</span><span class="stat-value">${formatStat(s.field, s.max)}</span></div>
          </div>
        </div>
      `;
    }
    statsHtml += `</div>`;
  }

  if (data.stats.length > 0) html += `
    <details class="bio-details">
      <summary class="bio-summary">
        ${icon('ruler', 16)}
        All measurements
        ${icon('chevronDown', 16, 'bio-chevron')}
      </summary>
      <div class="bio-body">
        <p class="bio-intro">Joint angles through the recording: the lowest, the average and the highest.</p>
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
      <p class="screening-note">${SCREENING_NOTE}</p>
      <div class="results-actions">
        <button class="btn-primary" id="again-btn">${icon('repeat', 18)} Do another test</button>
        <div class="guided-row">
          <button class="guided-link" id="report-from-results-btn">See the report</button>
          <button class="guided-link" id="history-from-results-btn">See my progress</button>
        </div>
      </div>
    </div>
  `;

  views.results.innerHTML = html;
  views.results.scrollTop = 0;
  wireReplay(views.results, data, replay);
  wireSpineSetup();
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
  wireResultsHead();
  document.getElementById('report-from-results-btn').addEventListener('click', () => renderReport(data, 'results'));
  document.getElementById('history-from-results-btn').addEventListener('click', loadHistory);
  renderCalibrationPanel(data);
}

// ── History / Progress ────────────────────────────────────

// ── Global Movement Summary ───────────────────────────────

async function loadHistory() {
  showView('history');
  views.history.innerHTML = loadingHtml('Getting your progress…');

  try {
    const assessments = await getAssessments(200);
    const summary = computeGlobalSummary(assessments.filter(isOffered).map(applyDisabledFindings));

    renderHistory(assessments, summary);

  } catch (err) {
    views.history.innerHTML = `<div class="error-content"><div class="error-icon">${icon('warning', 44)}</div><p>${err.message}</p></div>`;
  }
}

function renderHistory(assessments, summary) {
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
    const chainCards = summary.chains.map(chain => {
      const isPassing  = !(chain.priority > 0);
      const confirmedHtml = chain.confirmedIn.length
        ? `<div class="chain-confirmed">Seen in: ${chain.confirmedIn.map(s => `<span class="chain-tag">${s}</span>`).join('')}</div>`
        : '';
      const correctionsHtml = !isPassing
        ? `<div class="chain-corrections"><p class="chain-corrections-label">Recommended focus</p><ul>${chain.corrections.map(c => `<li>${c}</li>`).join('')}</ul></div>`
        : '';
      return `
        <div class="chain-card ${isPassing ? 'chain-passing' : ''}">
          <div class="chain-header">
            <span class="chain-icon">${icon(chain.id, 34)}</span>
            <div class="chain-title-group"><span class="chain-label">${chain.label}</span>${confirmedHtml}</div>
            <div class="chain-grade-wrap">
              <span class="chain-rating" style="background:${RATING_COLOR[chain.rating]}">${RATING_LABEL[chain.rating]}</span>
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
            <div class="summary-score-meta">
              <span class="summary-score-label">${summary.activeChainCount
                ? `${summary.activeChainCount} area${summary.activeChainCount !== 1 ? 's' : ''} to work on`
                : summary.ratedCount ? 'Tested areas within normal limits' : 'No rated tests yet'}</span>
              ${summary.painCount ? `<span class="summary-score-sublabel">Pain reported in ${summary.painCount} of ${summary.testCount} test${summary.testCount !== 1 ? 's' : ''}</span>` : ''}
            </div>
          </div>
        </div>
        <div class="summary-meta-row">
          <span>Latest result of ${summary.testCount} test${summary.testCount !== 1 ? 's' : ''}</span>
          <span>·</span>
          <span>${sameDay ? fromDate : `${fromDate} – ${toDate}`}</span>
        </div>
        <h2 class="summary-section-title">Movement Chains</h2>
        <div class="summary-chains">${chainCards}</div>
      </div>
    `;
  } else {
    overviewHtml = `<p class="empty-state">Complete at least one assessment to see your movement summary.</p>`;
  }

  // ── Sessions tab content ───────────────────────────────────
  let sessionsHtml = '';
  const fulls = groupFull(assessments);
  if (fulls.length) {
    sessionsHtml += `<h2 class="section-title">Full assessments</h2>${fulls.map((g, i) => `
      <button type="button" class="full-row" data-full="${i}"><span><strong>${new Date(g.records[0].recorded_at).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' })}</strong><small>${g.records.length} recording${g.records.length === 1 ? '' : 's'}</small></span>${icon('chevronRight', 18)}</button>`).join('')}`;
  }
  sessionsHtml += `<h2 class="section-title">${assessments.length} Assessment${assessments.length !== 1 ? 's' : ''}</h2>`;
  if (assessments.length === 0) {
    sessionsHtml += `<p class="empty-state">No assessments recorded yet.</p>`;
  } else {
    sessionsHtml += `<div class="assessments-list">`;
    for (const a of assessments) {
      const displayA   = applyDisabledFindings(a);
      const color      = RATING_COLOR[displayA.worst_severity];
      const date  = new Date(a.recorded_at).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' });
      sessionsHtml += `
        <div class="assessment-card">
          <div class="assessment-card-header" data-id="${a.id}">
            <div class="assessment-screen-badge">${icon(a.screen_type, 26)}</div>
            <div class="assessment-info">
              <div class="assessment-title">${testLabel(a)}</div>
              <div class="assessment-date">${date}</div>
            </div>
            <span class="assessment-sev-pill" style="background:${color}">${statusText(displayA)}${a.pain?.reported ? ' · Pain' : ''}</span>
            <button class="delete-btn" data-delete-id="${a.id}" title="Delete assessment" aria-label="Delete assessment">
              ${icon('trash', 16)}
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
        ${icon('plus', 18)}
        New Assessment
      </button>
    </div>
  `;

  // ── Assemble ───────────────────────────────────────────────
  const html = headerHtml + `
    <div class="settings-tabs prog-tabs">
      <button class="stab-btn active" data-prog-tab="overview">Overview</button>
      <button class="stab-btn" data-prog-tab="tests">By test</button>
      <button class="stab-btn" data-prog-tab="workouts">Workouts</button>
      <button class="stab-btn" data-prog-tab="sessions">All sessions</button>
    </div>
    <div class="stab-panel active" id="prog-tab-overview">${overviewHtml}</div>
    <div class="stab-panel" id="prog-tab-tests"></div>
    <div class="stab-panel" id="prog-tab-workouts"></div>
    <div class="stab-panel" id="prog-tab-sessions">${sessionsHtml}</div>
  `;

  views.history.innerHTML = html;
  renderByTest(document.getElementById('prog-tab-tests'), assessments.filter(isOffered).map(applyDisabledFindings), getThresholds());

  const workoutsPanel = document.getElementById('prog-tab-workouts');
  getWorkouts().then(records => mountWorkouts(workoutsPanel, records, { remove: deleteWorkout }))
    .catch(() => { workoutsPanel.innerHTML = '<p class="empty-state">Your workouts could not be loaded.</p>'; });

  // Tab switching
  views.history.querySelectorAll('[data-prog-tab]').forEach(btn => {
    btn.addEventListener('click', () => {
      views.history.querySelectorAll('[data-prog-tab]').forEach(b => b.classList.remove('active'));
      views.history.querySelectorAll('.stab-panel').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(`prog-tab-${btn.dataset.progTab}`)?.classList.add('active');
    });
  });

  views.history.querySelectorAll('[data-full]').forEach(b => b.addEventListener('click', () => showFull(fulls[b.dataset.full].id, loadHistory)));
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
    const [data, replay] = await Promise.all([getAssessment(parseInt(id, 10)), getReplay(parseInt(id, 10))]);
    if (!data) {
      body.innerHTML = `<p style="padding:16px;color:var(--text-3);font-size:13px">Assessment not found.</p>`;
      return;
    }
    const displayData = applyDisabledFindings(data);
    let inner = `${painBannerHtml(data.pain)}<div data-truth></div><div data-replay></div>${replay ? '' : '<p class="test-note">No replay: this was recorded before replays were added.</p>'}${oneOffHtml(displayData)}`;
    const measured = displayData.worst_severity === 'measured', backTest = isBackTest(data.screen_type);
    if (measured) {
      // Nothing was rated, so the measurements below are the result
    } else if (displayData.findings.length === 0) {
      inner += `<div class="no-findings" style="margin-top:10px"><p>${displayData.not_assessable_reason ?? 'All measurements within normal limits.'}</p></div>`;
    } else {
      inner += confidenceNote(displayData);
      for (const f of [...displayData.findings].sort(bySeverity)) {
        const c = RATING_COLOR[f.severity];
        inner += `
          <div class="finding-card${isDisputed(f.name, data.recorded_at) ? ' is-disputed' : ''}" style="--border-color:${c}">
            <div class="finding-header">
              <span class="severity-badge" style="background:${c}">${RATING_LABEL[f.severity]}</span>
              <span class="finding-name">${f.name}</span>
            </div>
            ${measureHtml(f, !!replay && (!backTest || data.views[0].reps.some(r => r.findings.some(x => x.name === f.name))))}
            <p class="finding-desc">${f.description}</p>
            <div class="finding-footer">
              ${disputeBtnHtml(f.name, f.metric_value, data.recorded_at)}
            </div>
          </div>
        `;
      }
    }
    inner += reachHtml(displayData);
    if (backTest) inner += measuredHtml(displayData);
    else if (displayData.worst_severity !== 'not_assessable') inner += roundingHtml(displayData) + missedFindingsPanelHtml(displayData.findings.map(f => f.name), data.recorded_at);
    inner += `
      <div style="padding:10px 0 4px">
        <button class="btn-ghost report-btn-history" style="font-size:13px;display:flex;align-items:center;gap:6px" data-assessment-id="${id}">
          ${icon('report', 18)}
          View Full Report
        </button>
      </div>
    `;
    body.innerHTML = inner;
    wireReplay(body, displayData, replay);
    if (replay?.trace) askWhatHappened(body, data);
    wireDisputeButtons(body, displayData.findings.map(f => f.name), null);
    wireAdaptiveBtn(body);
    wireMissedPanel(body, displayData.findings.map(f => f.name), null);
    body.querySelector('.report-btn-history').addEventListener('click', () => renderReport(displayData, 'history'));
  } catch {
    body.innerHTML = `<p style="padding:16px;color:var(--severe);font-size:13px">Failed to load details.</p>`;
  }
}

// ── Error ─────────────────────────────────────────────────
function showError(msg) {
  document.getElementById('error-message').textContent = msg;
  showView('error');
  document.getElementById('error-retry-btn').onclick = resetApp;
}

// ── Reset ─────────────────────────────────────────────────
function resetApp() {
  part = null; isRecording = false;
  is3D = false; phase3DIndex = 0; finishedParts = [];
  showView('setup');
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
// (screenType) → { title, unit, lowerIsWorse, absRef, offsets, keys (mild, moderate, severe) }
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
      ? ['squat_trunk_lean_mild', 'squat_trunk_lean_moderate', 'squat_trunk_lean_severe']
      : ['trunk_lean_mild', 'trunk_lean_moderate', 'trunk_lean_severe'],
  }),
  tibial_angle_left: () => ({
    title:        'Tibial Angle (Ankle DF Proxy)',
    unit:         '°',
    lowerIsWorse: true,
    absRef:       false,
    offsets:      [5, 10, 15],
    keys:         ['tibial_angle_mild', 'tibial_angle_moderate', 'tibial_angle_severe'],
  }),
  tibial_angle_right: () => ({
    title:        'Tibial Angle (Ankle DF Proxy)',
    unit:         '°',
    lowerIsWorse: true,
    absRef:       false,
    offsets:      [5, 10, 15],
    keys:         ['tibial_angle_mild', 'tibial_angle_moderate', 'tibial_angle_severe'],
  }),
  left_knee_frontal_angle: () => ({
    title:        'Knee Valgus',
    unit:         '',
    lowerIsWorse: false,
    absRef:       false,
    offsets:      [0.025, 0.05, 0.09],
    keys:         ['knee_valgus_mild', 'knee_valgus_moderate', 'knee_valgus_severe'],
  }),
  right_knee_frontal_angle: () => ({
    title:        'Knee Valgus',
    unit:         '',
    lowerIsWorse: false,
    absRef:       false,
    offsets:      [0.025, 0.05, 0.09],
    keys:         ['knee_valgus_mild', 'knee_valgus_moderate', 'knee_valgus_severe'],
  }),
  pelvic_tilt_degrees: () => ({
    title:        'Pelvic Tilt',
    unit:         '°',
    lowerIsWorse: false,
    absRef:       true,
    offsets:      [2, 4, 7],
    keys:         ['pelvic_tilt_mild', 'pelvic_tilt_moderate', 'pelvic_tilt_severe'],
  }),
  lateral_flexion_degrees: () => ({
    title:        'Lateral Trunk Flexion',
    unit:         '°',
    lowerIsWorse: false,
    absRef:       true,
    offsets:      [2, 4, 7],
    keys:         ['lateral_flexion_mild', 'lateral_flexion_moderate', 'lateral_flexion_severe'],
  }),
  upper_trunk_angle: () => ({
    title:        'Upper Trunk Angle',
    unit:         '°',
    lowerIsWorse: false,
    absRef:       false,
    offsets:      [5, 10, 18],
    keys:         ['upper_trunk_mild', 'upper_trunk_moderate', 'upper_trunk_severe'],
  }),
  lateral_trunk_shift: () => ({
    title:        'Lateral Trunk Shift',
    unit:         '',
    lowerIsWorse: false,
    absRef:       true,
    offsets:      [0.015, 0.025, 0.04],
    keys:         ['lateral_shift_mild', 'lateral_shift_moderate', 'lateral_shift_severe'],
  }),
  hip_lateral_shift: () => ({
    title:        'Hip Lateral Shift',
    unit:         '',
    lowerIsWorse: false,
    absRef:       true,
    offsets:      [0.04, 0.08, 0.14],
    keys:         ['hip_shift_mild', 'hip_shift_moderate', 'hip_shift_severe'],
  }),
  shoulder_tilt_degrees: () => ({
    title:        'Shoulder Tilt',
    unit:         '°',
    lowerIsWorse: false,
    absRef:       true,
    offsets:      [2, 3, 5],
    keys:         ['shoulder_tilt_mild', 'shoulder_tilt_moderate', 'shoulder_tilt_severe'],
  }),
  heel_rise_left: () => ({
    title:        'Heel Rise',
    unit:         '',
    lowerIsWorse: false,
    absRef:       false,
    offsets:      [0.04, 0.07, 0.11],
    keys:         ['heel_rise_mild'],
  }),
  heel_rise_right: () => ({
    title:        'Heel Rise',
    unit:         '',
    lowerIsWorse: false,
    absRef:       false,
    offsets:      [0.04, 0.07, 0.11],
    keys:         ['heel_rise_mild'],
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
    positiveKeys: ['knee_valgus_mild', 'knee_valgus_moderate', 'knee_valgus_severe'],
    negativeKeys: ['knee_varus_mild',  'knee_varus_moderate',  'knee_varus_severe'] },
  { title: 'Foot Frontal Deviation',  unit: '',  bidirectional: true,
    positiveLabel: 'Pronation', negativeLabel: 'Supination',
    tests: ['squat','lunge'], views: ['anterior'],
    positiveKeys: ['foot_pronation_mild', 'foot_pronation_moderate', 'foot_pronation_severe'],
    negativeKeys: ['foot_supination_mild','foot_supination_moderate','foot_supination_severe'] },
  { title: 'Pelvic Tilt',             unit: '°', lowerIsWorse: false, tests: ['squat','lunge','overhead'],   views: ['anterior'],
    keys: ['pelvic_tilt_mild',       'pelvic_tilt_moderate',       'pelvic_tilt_severe' ] },
  { title: 'Lateral Trunk Flexion',   unit: '°', lowerIsWorse: false, tests: ['squat','lunge','overhead'],   views: ['anterior'],
    keys: ['lateral_flexion_mild',   'lateral_flexion_moderate',   'lateral_flexion_severe' ] },
  { title: 'Shoulder Tilt',           unit: '°', lowerIsWorse: false, tests: ['squat','lunge','overhead'],   views: ['anterior'],
    keys: ['shoulder_tilt_mild',     'shoulder_tilt_moderate',     'shoulder_tilt_severe' ] },
  { title: 'Hip Lateral Shift',       unit: '',  lowerIsWorse: false, tests: ['squat','lunge'],              views: ['anterior'],
    keys: ['hip_shift_mild',         'hip_shift_moderate',         'hip_shift_severe' ] },
  { title: 'Lateral Trunk Shift',     unit: '',  lowerIsWorse: false, tests: ['squat','lunge'],              views: ['anterior'],
    keys: ['lateral_shift_mild',     'lateral_shift_moderate',     'lateral_shift_severe' ] },
  // ── Sagittal plane (lateral) ─────────────────────────────
  { title: 'Squat Trunk Lean',        unit: '°', lowerIsWorse: false, tests: ['squat'],                     views: ['lateral'],
    keys: ['squat_trunk_lean_mild',  'squat_trunk_lean_moderate',  'squat_trunk_lean_severe' ] },
  { title: 'Trunk Lean',              unit: '°', lowerIsWorse: false, tests: ['lunge'],                      views: ['lateral'],
    keys: ['trunk_lean_mild',        'trunk_lean_moderate',        'trunk_lean_severe' ] },
  { title: 'Tibial Angle (Ankle DF)', unit: '°', lowerIsWorse: true,  tests: ['squat','lunge'],              views: ['lateral'],
    keys: ['tibial_angle_mild',      'tibial_angle_moderate',      'tibial_angle_severe' ] },
  { title: 'Upper Trunk Angle',       unit: '°', lowerIsWorse: false, tests: ['squat','lunge'],              views: ['lateral'],
    keys: ['upper_trunk_mild',       'upper_trunk_moderate',       'upper_trunk_severe' ] },
  { title: 'Spine Curvature',         unit: '°', lowerIsWorse: false, tests: ['squat','lunge'],              views: ['lateral'],
    keys: ['spine_curve_mild',       'spine_curve_moderate',       'spine_curve_severe' ] },
  { title: 'Head Forward Posture',    unit: '',  lowerIsWorse: false, tests: ['squat','lunge'],              views: ['lateral'],
    keys: ['head_forward_mild',      'head_forward_moderate',      'head_forward_severe' ] },
  { title: 'Heel Rise',               unit: '',  lowerIsWorse: false, tests: ['squat','lunge'],              views: ['lateral'],
    keys: ['heel_rise_mild'] },
  { title: 'Leaning Back Overhead',   unit: '°', lowerIsWorse: false, tests: ['overhead'],                  views: ['lateral'],
    keys: ['back_arch_mild',         'back_arch_moderate',         'back_arch_severe' ] },
  { title: 'Elbow Bend Overhead',     unit: '°', lowerIsWorse: false, tests: ['overhead'],                  views: ['lateral'],
    keys: ['elbow_bend_mild'] },
  // ── Gait (lateral) ───────────────────────────────────────
  { title: 'Gait: Swing Knee',        unit: '°', lowerIsWorse: false, tests: ['gait'],                      views: ['lateral'],
    keys: ['gait_swing_knee_mild',   'gait_swing_knee_moderate',   'gait_swing_knee_severe' ] },
  { title: 'Gait: Trunk Lean',        unit: '°', lowerIsWorse: false, tests: ['gait'],                      views: ['lateral'],
    keys: ['gait_trunk_lean_mild',   'gait_trunk_lean_moderate',   'gait_trunk_lean_severe' ] },
  { title: 'Gait: Tibial Angle',      unit: '°', lowerIsWorse: true,  tests: ['gait'],                      views: ['lateral'],
    keys: ['gait_tibial_mild',       'gait_tibial_moderate',       'gait_tibial_severe' ] },
];

const THRESH_FILTER_LABELS = { all: 'All', squat: 'Squat', lunge: 'Split Squat', overhead: 'Overhead', ...(GAIT_ENABLED && { gait: 'Gait' }) };
const THRESH_VIEW_LABELS   = { all: 'All', anterior: 'Front', lateral: 'Side' };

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
    ? DIRECT_CALIB_GROUPS.filter(g => g.tests.some(t => t in THRESH_FILTER_LABELS))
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
        // ── Bidirectional card (e.g. Varus ← normal → Valgus) ──────────────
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
              ${sliderRow(nbKey, 'neg-b', 'Mild', hiNeg)}
              ${sliderRow(ncKey, 'neg-c', 'Moderate', hiNeg)}
              ${sliderRow(ndKey, 'neg-d', 'Severe', hiNeg)}
            </div>
            <p class="calib-bi-section">${g.positiveLabel} thresholds →</p>
            <div class="calib-sliders">
              ${sliderRow(pbKey, 'pos-b', 'Mild', hiPos)}
              ${sliderRow(pcKey, 'pos-c', 'Moderate', hiPos)}
              ${sliderRow(pdKey, 'pos-d', 'Severe', hiPos)}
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
              ${[{ key: bKey, th: 'b', label: 'Mild' }, { key: cKey, th: 'c', label: 'Moderate' }, { key: dKey, th: 'd', label: 'Severe' }].filter(row => row.key).map(({ key, th, label }) => {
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
      resetThresholds();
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
    if (group.keys.length < 3) continue; // on/off findings aren't set from an average
    if (!groupMap.has(group.title)) groupMap.set(group.title, { group, means: [] });
    groupMap.get(group.title).means.push(stat.mean);
  }

  return Array.from(groupMap.values()).map(({ group, means }) => {
    const avgMean = means.reduce((a, b) => a + b, 0) / means.length;
    const baseline = group.absRef ? Math.abs(avgMean) : avgMean;
    const thresholds = group.keys.map((key, i) => ({
      key,
      label: ['Mild', 'Moderate', 'Severe'][i],
      current: current[key] ?? null,
      suggested: group.lowerIsWorse
        ? baseline - group.offsets[i] * m
        : baseline + group.offsets[i] * m,
    }));
    return { title: group.title, unit: group.unit, lowerIsWorse: group.lowerIsWorse, userMean: avgMean, thresholds };
  });
}

/**
 * Render a horizontal rating band for a calibration metric.
 * Returns { html, lo, hi } — lo/hi are the display scale used for range slider min/max.
 * bSug/cSug/dSug are the initial (suggested) threshold positions shown on the band.
 */
// In the band code below, b / c / d are the mild / moderate / severe cutoffs and
// zone 'a' is the normal range.
function renderCalibBand(lowerIsWorse, userMean, bSug, cSug, dSug) {
  if (bSug == null) return { html: '', lo: 0, hi: 1 };
  // Metrics with a single cutoff show everything past it as mild
  if (cSug == null) cSug = dSug = bSug * 1.5;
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
  // Single-cutoff metrics have no moderate or severe input: run mild to the end
  const cVal = parseFloat(card.querySelector('.calib-input[data-thresh="c"]')?.value ?? hi);
  const dVal = parseFloat(card.querySelector('.calib-input[data-thresh="d"]')?.value ?? hi);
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
 * Render a bidirectional rating band (e.g. Varus ← normal → Valgus).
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
    const groups = computeCalibrationSuggestions(visibleStats(data), data.screen_type, sensitivity);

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
  'Shoulder Reach Limited': {
    what: 'Your arm stopped short of the usual overhead range for your age.',
    means: 'The shoulder joint, tight muscles under the arm and a stiff upper back can each cut a reach short. This test sees the total, not which one it is.',
    tips: [
      'Wall slides: back against a wall, slide your arms up as far as is comfortable, 10 slow reps',
      'Kneel and rest your hands on a bench, then let your chest sink for 30 seconds',
      'Extend your upper back over a foam roller for a minute',
      'See a professional if it hurts or came on suddenly',
    ],
  },
  'Shoulder Reach Uneven': {
    what: 'One arm reached noticeably higher than the other.',
    means: 'Most people are nearly even. A clear gap can follow an old injury or using one arm more. Each arm was filmed separately, so check that it repeats.',
    tips: [
      'Do wall slides one arm at a time, starting with the lower side',
      'Record it again, standing in the same place for both sides',
    ],
  },
  'Back Arching': {
    what: 'You leaned back as your arms went up.',
    means: 'Leaning back makes a reach look higher than your shoulders allow, and moves the work to your low back.',
    tips: [
      'Reach with your back against a wall and stop when your low back lifts off',
      'Breathe out and bring your ribs down before you lift',
      'Practise dead bugs, keeping your low back still while your arms move',
    ],
  },
  'Bent Elbows': {
    what: 'Your elbows were bent at the top of the reach.',
    means: 'Bending the elbows can hide a limit at the shoulder. It can also just mean the arms weren\'t held straight.',
    tips: [
      'Record it again with your elbows locked straight',
      'Stretch the backs of your upper arms for 30 seconds each',
    ],
  },
  'Hip Hinge': {
    what: 'You bent forward less than a hip hinge usually reaches.',
    means: 'Tight hamstrings or an unfamiliar movement can both stop a hinge early. Going slowly to protect your back does too.',
    tips: [
      'Stand a foot away from a wall and reach your hips back to touch it',
      'Keep a small bend in your knees so your hamstrings don\'t stop you',
      'Stretch your hamstrings gently for 30 seconds each side',
    ],
  },
  'Back Rounding': {
    what: 'Your back rounded as you bent, instead of the movement coming from your hips.',
    means: 'Some rounding is normal. A lot of it means your back is doing work your hips could share, which matters most when you lift something.',
    tips: [
      'Hold a broomstick along your back, touching your head, upper back and hips, and hinge without losing contact',
      'Bend only as far as your back stays flat, then add depth slowly',
      'Keep loads light until you can hinge without rounding',
    ],
  },
  'Plank Hold': {
    what: 'You held your plank for less time than most people in the comparison group.',
    means: 'This is about how long your trunk can hold steady. The comparison group was students aged about 20, so your own progress matters more than the rating.',
    tips: [
      'Do three or four short holds with good form, resting between them',
      'Start from your knees if your hips drop early',
      'Add five seconds a week',
    ],
  },
  'in Plank': {
    what: 'Your hips were out of line with your shoulders and ankles during the plank.',
    means: 'Hips that drop put more bend in your low back. Hips that rise make the plank easier, so it trains your trunk less.',
    tips: [
      'Squeeze your glutes and draw your ribs towards your hips',
      'Film yourself from the side, or use a mirror, to learn what straight feels like',
      'Stop the hold when your hips start to move',
    ],
  },
  'Back Movement': {
    what: 'Your back moved less between fully rounded and fully arched than healthy backs usually do.',
    means: 'Your back may be stiff, or you may not have gone as far as you could. Loose clothing can also hide movement. This rating is provisional.',
    tips: [
      'Do ten slow cat-cows a day, only as far as is comfortable',
      'Breathe out as you round and in as you arch',
      'Record it again in fitted clothing before reading much into it',
    ],
  },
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
  if (data.worst_severity === 'not_assessable') return data.not_assessable_reason;
  if (data.worst_severity === 'measured') return `Your ${data.screen_name.toLowerCase()} was measured but not rated.${data.limits ? ' Rating it needs your back rounding, which wasn\'t measured.' : ''}`;

  const frontOnly = data.screen_type === 'overhead' && data.camera_angle === 'anterior';
  const count = data.findings.length;
  const screenName = data.screen_name || 'movement screen';
  if (count === 0 && frontOnly) return 'You stayed even and steady. The front view can\'t show how high your arms go, so use Multi-View or a side view to check that.';
  if (count === 0) {
    return `Everything measured in your ${screenName.toLowerCase()} was within normal limits.`;
  }

  const findingNames = [...data.findings].sort(bySeverity).map(f => f.name.replace(/ \(.*\)$/, '')).filter((v, i, a) => a.indexOf(v) === i);
  const listText = findingNames.length <= 2
    ? findingNames.join(' and ')
    : findingNames.slice(0, 2).join(', ') + ` and ${findingNames.length - 2} other area${findingNames.length - 2 > 1 ? 's' : ''}`;

  return `Your ${screenName.toLowerCase()} showed ${count === 1 ? 'one thing' : `${count} things`} to look at${count > 2 ? ', mainly' : ':'} ${listText.toLowerCase()}. This isn't a diagnosis. Use the tips below as a starting point.`;
}

function renderReport(data, source) {
  const dateStr = data.recorded_at
    ? new Date(data.recorded_at).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' })
    : new Date().toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' });

  let html = `<div class="report-wrap">`;

  // Masthead
  html += `
    <button type="button" class="back-link" id="report-back-btn">${icon('arrowLeft', 20)}Back</button>
    <div class="report-masthead">
      <div class="report-logo-row">
        <span class="logo-mark">${icon('squat', 20)}</span>
        <span>MovementScreen</span>
      </div>
      <h2>Movement Assessment Report</h2>
      <p>${data.screen_name} · ${ANGLE_LABEL[data.camera_angle] ?? data.camera_angle} view · ${dateStr}</p>
    </div>
  `;

  // Status
  html += `
    <div class="card report-status">
      <h3>${statusText(data)}</h3>
    </div>
    ${painBannerHtml(data.pain)}
  `;

  // Summary
  html += `
    <p class="report-section-title">Summary</p>
    <div class="report-summary-card">${generateSummary(data)}</div>
  `;

  // Findings
  if (data.findings.length > 0) html += `<p class="report-section-title">Findings &amp; Recommendations</p>`;

  if (data.worst_severity === 'none') {
    html += `
      <div class="report-no-findings">
        <span class="icon">✓</span>
        <p>All measurements were within normal limits.</p>
      </div>
    `;
  } else {
    html += confidenceNote(data);
    for (const f of [...data.findings].sort(bySeverity)) {
      const c    = RATING_COLOR[f.severity];
      const info = getRecommendationInfo(f.name);
      html += `
        <div class="report-finding" style="--border-color:${c}">
          <div class="report-finding-header">
            <span class="severity-badge" style="background:${c}">${RATING_LABEL[f.severity]}</span>
            <span class="report-finding-name">${f.name}</span>
          </div>
          ${info ? `<p class="report-what">${info.what}</p>` : `<p class="report-what">${f.description}</p>`}
          ${measureHtml(f, false)}
          ${info ? `
            <p class="report-tips-title">What to do</p>
            <ul class="report-tips">${info.tips.map(t => `<li>${t}</li>`).join('')}</ul>
          ` : ''}
        </div>
      `;
    }
  }

  html += reachHtml(data);
  if (isBackTest(data.screen_type)) html += measuredHtml(data);
  else if (data.worst_severity !== 'not_assessable') html += roundingHtml(data);

  // Stats table
  if (data.stats && data.stats.length > 0) {
    html += `
      <p class="report-section-title">Measurement Data</p>
      <table class="report-stats-table">
        <thead><tr><th>Measurement</th><th>Min</th><th>Mean</th><th>Max</th></tr></thead>
        <tbody>
          ${visibleStats(data).map(s => `<tr><td>${s.name}</td>${[s.min, s.mean, s.max].map(v => `<td>${formatStat(s.field, v)}</td>`).join('')}</tr>`).join('')}
        </tbody>
      </table>
    `;
  }

  // Disclaimer
  html += `
    <p class="report-disclaimer">
      <strong>Disclaimer:</strong> This report is generated automatically from video-based pose estimation and is intended for informational and training purposes only. It is not a medical diagnosis, and its cutoffs have not been clinically validated. Measurement accuracy depends on camera angle, lighting, and body visibility. Consult a qualified physiotherapist, sports medicine physician, or movement specialist before making changes to your training or rehabilitation programme.
    </p>
  `;

  // Actions
  html += `
    <div class="report-actions">
      <button class="btn-primary" id="report-print-btn">
        ${icon('print', 16)}
        Print or save as a PDF
      </button>
    </div>
  </div>`;

  views.report.innerHTML = html;
  views.report.scrollTop = 0;
  window.scrollTo(0, 0);
  document.getElementById('report-print-btn').addEventListener('click', () => window.print());
  document.getElementById('report-back-btn').addEventListener('click', typeof source === 'function' ? source : source === 'history' ? loadHistory : () => showView('results'));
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
  const today = document.getElementById('home-today');
  if (!document.getElementById('reminder-banner')) {
    const name = getUserFirstName();
    const msg = days === null
      ? `Time to start your movement screens${name ? `, ${name}` : ''}!`
      : `It's been ${days} day${days !== 1 ? 's' : ''} since your last assessment${name ? `, ${name}` : ''}.`;
    const banner = document.createElement('div');
    banner.id = 'reminder-banner';
    banner.className = 'reminder-banner';
    banner.innerHTML = `
      <div class="reminder-banner-inner">
        ${icon('bell', 16)}
        <span>${msg} Time for your next screen.</span>
        <button class="reminder-dismiss" aria-label="Dismiss">${icon('close', 14)}</button>
      </div>
    `;
    banner.querySelector('.reminder-dismiss').addEventListener('click', () => {
      banner.remove();
      // Snooze: update lastAssessmentAt to now so it won't fire again until next cycle
      saveReminderSettings({ ...getReminderSettings(), lastAssessmentAt: new Date().toISOString() });
    });
    today.before(banner);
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
  // Overhead reach
  { key: 'shoulder_reach',  label: 'Shoulder Reach Limited',    desc: 'Arm stopping short of the usual range for your age', match: 'Shoulder Reach Limited',   group: 'Overhead' },
  { key: 'reach_uneven',    label: 'Shoulder Reach Uneven',     desc: 'One arm reaching higher than the other',            match: 'Shoulder Reach Uneven',     group: 'Overhead' },
  { key: 'back_arch',       label: 'Back Arching Overhead',     desc: 'Leaning back to get the arms higher',               match: 'Back Arching',              group: 'Overhead' },
  { key: 'elbow_bend',      label: 'Bent Elbows Overhead',      desc: 'Elbows bent at the top of the reach',               match: 'Bent Elbows',               group: 'Overhead' },
  // Hip hinge, plank and cat-cow
  { key: 'hinge_depth',     label: 'Shallow Hip Hinge',         desc: 'Bending forward less than a hinge usually reaches', match: 'Hip Hinge',                 group: 'Back and Core' },
  { key: 'hinge_rounding',  label: 'Back Rounding in Hinge',    desc: 'Back rounding instead of bending at the hips',      match: 'Back Rounding',             group: 'Back and Core' },
  { key: 'plank_hold',      label: 'Short Plank Hold',          desc: 'Holding for less time than usual',                  match: 'Plank Hold',                group: 'Back and Core' },
  { key: 'plank_hips',      label: 'Hip Position in Plank',     desc: 'Hips dropping below or rising above a straight line', match: 'in Plank',                group: 'Back and Core' },
  { key: 'catcow_range',    label: 'Limited Back Movement',     desc: 'Little movement between rounded and arched',        match: 'Back Movement',             group: 'Back and Core' },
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
  arr.push({ findingName, baseType: findingBaseType(findingName), metricValue, recordedAt, scoring: SCORING_VERSION });
  saveDisputes(arr);
}
function removeDispute(findingName, recordedAt) {
  saveDisputes(getDisputes().filter(d => !(d.findingName === findingName && d.recordedAt === recordedAt)));
}
/** Only disputes measured the current way can be used to suggest a cutoff. */
function getDisputesByBase(baseType) {
  return getDisputes().filter(d => d.baseType === baseType && d.scoring === SCORING_VERSION);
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
    ${icon('flag', 13)}
    ${disputed ? 'Disputed' : 'Dispute'}
  </button>`;
}

// Maps finding base type → mild cutoff key + direction
// Used to compute an auto-suggested threshold from disputed metric values.
const FINDING_THRESHOLD = {
  'Knee Valgus':                  { key: 'knee_valgus_mild',      lowerIsWorse: false },
  'Knee Varus':                   { key: 'knee_varus_mild',       lowerIsWorse: false },
  'Heel Rise':                    { key: 'heel_rise_mild',        lowerIsWorse: false },
  'Foot Pronation':               { key: 'foot_pronation_mild',   lowerIsWorse: false },
  'Foot Supination':              { key: 'foot_supination_mild',  lowerIsWorse: false },
  'Restricted Dorsiflexion':      { key: 'tibial_angle_mild',     lowerIsWorse: true  },
  'Reduced Ankle Dorsiflexion':   { key: 'gait_tibial_mild',      lowerIsWorse: true  },
  'Pelvic Tilt':                  { key: 'pelvic_tilt_mild',      lowerIsWorse: false },
  'Lateral Trunk Flexion':        { key: 'lateral_flexion_mild',  lowerIsWorse: false },
  'Shoulder Tilt':                { key: 'shoulder_tilt_mild',    lowerIsWorse: false },
  'Hip Lateral Shift':            { key: 'hip_shift_mild',        lowerIsWorse: false },
  'Excessive Forward Trunk Lean': { key: 'squat_trunk_lean_mild', lowerIsWorse: false },
  'Forward Trunk Lean':           { key: 'trunk_lean_mild',       lowerIsWorse: false },
  'Head Forward Posture':         { key: 'head_forward_mild',     lowerIsWorse: false },
  'Upper Trunk Flexion':          { key: 'upper_trunk_mild',      lowerIsWorse: false },
  'Spinal Segmental Curvature':   { key: 'spine_curve_mild',      lowerIsWorse: false },
  'Back Arching Overhead':        { key: 'back_arch_mild',        lowerIsWorse: false },
  'Bent Elbows Overhead':         { key: 'elbow_bend_mild',       lowerIsWorse: false },
};

/**
 * Compute a suggested mild cutoff from disputed metric values.
 * For higher-is-worse: suggest = max(disputed) × 1.10 (10 % above worst false-positive).
 * For lower-is-worse:  suggest = min(disputed) × 0.90 (10 % more lenient than worst false-positive).
 * Returns { key, current, suggested } or null if not computable.
 */
function computeSuggestedThreshold(suggestion) {
  const mapping = FINDING_THRESHOLD[suggestion.baseType];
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
    ? `<div class="adaptive-suggest">Suggested cutoff: <strong>${thresh.suggested}</strong> <span class="adaptive-current">(current: ${thresh.current})</span></div>`
    : '';
  const applyBtn = thresh
    ? `<button class="adaptive-apply-btn" data-key="${thresh.key}" data-value="${thresh.suggested}">Apply</button>`
    : '';
  return `
    <div class="adaptive-banner" id="adaptive-banner">
      <div class="adaptive-banner-inner">
        ${icon('settings', 16)}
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
      showToast(`Cutoff updated to ${value}`);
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
  arr.push({ baseType, recordedAt, scoring: SCORING_VERSION });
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
    if (s.scoring === SCORING_VERSION && !presentBases.has(s.baseType)) {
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
  const mapping = FINDING_THRESHOLD[baseType];
  if (!mapping) return null;
  const current = getThresholds()[mapping.key];
  if (current == null) return null;
  // Lower the mild cutoff so more cases get caught (opposite of dispute)
  const suggested = mapping.lowerIsWorse
    ? Math.round(current * 1.15 * 1000) / 1000  // raise = easier to trigger for lower-is-worse
    : Math.round(current * 0.85 * 1000) / 1000; // lower = easier to trigger for higher-is-worse
  return { key: mapping.key, current, suggested };
}

function suggestionBannerHtml(sugg) {
  if (!sugg) return '';
  const thresh = computeSuggestedThresholdFromSuggestion(sugg.baseType);
  const suggestLine = thresh
    ? `<div class="adaptive-suggest">Suggested cutoff: <strong>${thresh.suggested}</strong> <span class="adaptive-current">(current: ${thresh.current})</span></div>`
    : '';
  const applyBtn = thresh
    ? `<button class="sugg-apply-btn" data-key="${thresh.key}" data-value="${thresh.suggested}">Apply</button>`
    : '';
  return `
    <div class="adaptive-banner" id="suggestion-banner">
      <div class="adaptive-banner-inner">
        ${icon('settings', 16)}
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
 * Build the "Did it miss something?" collapsible panel.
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
    !presentMatches.has(c.key) && !disabled.has(c.key) && !EXCLUDE_KEYS.has(c.key) && !['Back and Core', 'Overhead'].includes(c.group)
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
        ${icon('plus', 14)}
        Did it miss something?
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
        showToast(`Cutoff updated to ${value}`);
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
          <span class="missed-calib-thresh">Cutoff: <strong>${thresh.suggested}</strong> <span class="adaptive-current">(current: ${thresh.current})</span></span>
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
      showToast(`Cutoff updated to ${value}`);
      if (onApply) onApply();
    });
  });
}

/** Filter a result object's findings by the current disabled set, recomputing worstSeverity. */
function applyDisabledFindings(result) {
  const disabled = getDisabledFindings();
  if (disabled.size === 0 || ['not_assessable', 'measured'].includes(result.worst_severity)) return result;
  const isOn = f => !FINDING_CATEGORIES.some(cat => disabled.has(cat.key) && f.name.includes(cat.match));
  const filtered = result.findings.filter(isOn);
  return { ...result, findings: filtered, one_off: result.one_off?.filter(isOn), worst_severity: worstRating(filtered), has_findings: filtered.length > 0 };
}

// ── Onboarding ────────────────────────────────────────────
const TUTORIAL_SLIDES = [
  {
    title: 'Set your phone down',
    body: 'Put it at hip height, about 2 m (6 to 8 feet) away. Lean it against something that won\'t move, like a water bottle on a chair.',
    scene: TUTORIAL_SCENES.placePhone,
    sceneText: 'A phone on a stand at hip height, about 2 metres from a person',
  },
  {
    title: 'Step back',
    body: 'Step back until all of you is in the picture, from head to toes. Good, even light helps.',
    scene: TUTORIAL_SCENES.stepBack,
    sceneText: 'A person stepping back until their whole body is in the camera frame',
  },
  {
    title: 'Move slowly',
    body: 'A voice tells you what to do and counts your reps. It stops by itself after the last one.',
    scene: TUTORIAL_SCENES.allMovements,
    sceneText: GAIT_ENABLED ? 'A squat, a split squat, an overhead reach and a walk' : 'A squat, a split squat and an overhead reach',
  },
  {
    title: 'It stays with you',
    body: 'Your videos and results stay on this phone. They are never uploaded or shared.',
    icon: icon('lock', 96),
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
        <div class="ob-slide-media"><div id="ob-demo"></div></div>
        <div class="ob-disclaimer-content">
          <h1>Welcome to MovementScreen</h1>
          <p>Your phone's camera checks how you move, then coaches you through exercises that suit you.</p>
          <p class="tile is-peach exercise-safety"><strong>Not a medical device.</strong> It doesn't diagnose or treat anything. Talk to a doctor or physiotherapist before you change your training or rehabilitation.</p>
          <p class="ob-privacy-note">${icon('lock', 16)} Your videos and results stay on this phone.</p>
        </div>
        <div class="ob-actions">
          <button class="btn-primary ob-wide-btn" id="ob-accept">I understand and agree</button>
          <p class="ob-sub-note">By continuing you accept these terms of use.</p>
        </div>
      </div>
    `;
    playDemo(document.getElementById('ob-demo'), { ...TUTORIAL_SCENES.allMovements, label: () => '' }, 'The athlete going through the movements');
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
          ${icon('arrowLeft', 20)}
        </button>
        <div class="ob-profile-content">
          <h1>About you</h1>
          <p class="ob-profile-sub">So your results fit your age and build.</p>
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
      saveProfile({ ...getProfile(), name, heightCm, sex: selectedSex || null, ageRange: selectedAge || null });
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
        <div class="ob-slide-media"><div id="ob-demo">${slide.icon ?? ''}</div></div>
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
          <button class="btn-ghost" id="ob-prev">Back</button>
          <button class="btn-primary" id="ob-next">${isLast ? 'Get Started' : 'Next'}</button>
        </div>
      </div>
    `;
    if (slide.scene) playDemo(document.getElementById('ob-demo'), slide.scene, slide.sceneText);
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
    openGuided(); // new people are best served by the full assessment, with a way out to single tests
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
        <div class="ob-slide-media"><div id="ob-demo">${slide.icon ?? ''}</div></div>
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
          ${slideIdx > 0 ? `<button class="btn-ghost" id="ob-prev">Back</button>` : `<div style="flex:1"></div>`}
          <button class="btn-primary" id="ob-next">${isLast ? 'Done' : 'Next'}</button>
        </div>
      </div>
    `;
    if (slide.scene) playDemo(document.getElementById('ob-demo'), slide.scene, slide.sceneText);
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
    const cats = FINDING_CATEGORIES.filter(c => c.group === group && (GAIT_ENABLED || c.key !== 'gait'));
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
        <button class="stab-btn${activeTab === 'tests' ? ' active' : ''}" data-tab="tests">Tests</button>
        <button class="stab-btn${activeTab === 'findings' ? ' active' : ''}" data-tab="findings">Findings</button>
        <button class="stab-btn${activeTab === 'advanced' ? ' active' : ''}" data-tab="advanced">Advanced</button>
        <button class="stab-btn${activeTab === 'data' ? ' active' : ''}" data-tab="data">Data</button>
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

      <!-- Tests tab -->
      <div class="stab-panel${activeTab === 'tests' ? ' active' : ''}" id="stab-tests">
        <div class="settings-section">
          <p class="settings-section-title">Full assessment</p>
          <p class="settings-section-desc">Choose which movements the guided full assessment includes. Every test can still be done on its own under Movement check.</p>
          ${FULL_TESTS.map((t, i) => `${t.stage !== FULL_TESTS[i - 1]?.stage ? `<p class="finding-group-label">${t.stage}</p>` : ''}
          <label class="settings-toggle-row">
            <span class="settings-toggle-label"><span>${t.name}</span></span>
            <input type="checkbox" class="settings-toggle" data-full-test="${t.test}" ${getExcluded().has(t.test) ? '' : 'checked'} />
          </label>`).join('')}
          <button class="btn-primary" id="s-full-open">Go to full assessment</button>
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
          <p class="settings-section-title">Guidance</p>
          ${voiceSupported ? `<label class="settings-toggle-row">
            <span class="settings-toggle-label">
              <span>Voice guidance</span>
              <span class="settings-toggle-desc">Helps you get into position, counts reps and tells you when to turn or stop</span>
            </span>
            <input type="checkbox" id="s-voice" class="settings-toggle" ${getVoiceOn() ? 'checked' : ''} />
          </label>` : ''}
          <label class="settings-select-row">
            <span class="settings-toggle-label">
              <span>Stop after</span>
              <span class="settings-toggle-desc">Multi-view uses up to 3 reps per view.${GAIT_ENABLED ? ' Gait stops when you walk out of view.' : ''}</span>
            </span>
            <select id="s-reps">${[[3, '3 reps'], [5, '5 reps'], [8, '8 reps'], [0, 'I stop it']].map(([v, l]) => `<option value="${v}" ${getRepTarget() === v ? 'selected' : ''}>${l}</option>`).join('')}</select>
          </label>
        </div>
        <div class="settings-section">
          <p class="settings-section-title">Tracking accuracy</p>
          <label class="settings-toggle-row">
            <span class="settings-toggle-label">
              <span>High accuracy</span>
              <span class="settings-toggle-desc">Tracks joints more precisely but runs slower. Downloads about 30 MB once.${GAIT_ENABLED ? ' Gait always uses standard.' : ''}</span>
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
            ${icon('play', 14)}
            Replay Tutorial
          </button>
        </div>
        <div class="settings-section">
          <p class="settings-section-title">Threshold Calibration</p>
          <p class="settings-section-desc">Adjust detection thresholds based on your recorded movement data.</p>
          <div id="s-calib-panel"></div>
        </div>
      </div>

      <!-- Data tab -->
      <div class="stab-panel${activeTab === 'data' ? ' active' : ''}" id="stab-data"></div>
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
      saveProfile({ ...getProfile(), name, heightCm, sex: selectedSex || null, ageRange: selectedAge || null });
      showToast('Profile saved');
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
  mountDataPanel(document.getElementById('stab-data'), { thresholds: getThresholds(), visible: applyDisabledFindings, adminChanged: showExerciseList });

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
        const recent = assessments.find(a => a.scoring_version === SCORING_VERSION && a.stats?.length > 0);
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
  document.getElementById('s-voice')?.addEventListener('change', e => setVoiceOn(e.target.checked));
  views.settings.querySelectorAll('[data-full-test]').forEach(box => box.addEventListener('change', () => {
    if (setIncluded(box.dataset.fullTest, box.checked)) return;
    box.checked = true;
    showToast('Keep at least one movement.', 'error');
  }));
  document.getElementById('s-full-open').addEventListener('click', () => openGuided());
  document.getElementById('s-reps').addEventListener('change', e => localStorage.setItem(REPS_KEY, e.target.value));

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
    .map(f => `${f.name}: ${RATING_LABEL[f.severity]}, ${formatMeasurement(f)}`).join('<br>') || 'None';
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

// ── Full assessment screens ───────────────────────────────
const guidedView = createGuidedView(views.guided, {
  run: runGuidedStep,
  instructions: (el, step) => fillInstructions(el, step.screen ?? step.key, { view: step.view ?? 'lateral', nearSide: 'right', leadSide: step.lead ?? 'left' }),
  finish: id => showFull(id),
  home: () => { resetApp(); go('setup', 'checks'); },
  settings: () => { loadSettings('tests'); showView('settings'); window.scrollTo(0, 0); },
});

// ── Exercises ─────────────────────────────────────────────
const exerciseView = createExerciseView(views.exercise, { home: leaveExercise, getLimits: getThresholds, getSpine, getProfile, saveProfile });
const planView = createPlanView(views.exercise, {
  home: leaveExercise, run: exerciseView.run,
  // Findings they turned off or marked as wrong shouldn't choose exercises
  getAssessments: async () => (await getAssessments(Infinity)).filter(isOffered).map(applyDisabledFindings)
    .map(a => ({ ...a, findings: (a.findings ?? []).filter(f => !isDisputed(f.name, a.recorded_at)) })),
});
const draftView = createDraftView(views.exercise, {
  home: () => { leaveExercise(); showExerciseList(); }, // approved ones are in the list now
  tryIt: exerciseView.tryDraft, record: exerciseView.recordDraft, review: exerciseView.reviewDraft, open: item => exerciseView.open({ name: item.name, items: [item] }),
});
/** Only one of them may write to the page. */
const openExercisePage = then => { listScroll = window.scrollY; exerciseView.close(); draftView.close(); showView('exercise'); then(); };
function showExerciseList() {
  mountExerciseList(document.getElementById('exercise-slot'), plan => openExercisePage(() => exerciseView.open(plan)), () => openExercisePage(draftView.open));
}
showExerciseList();

// ── Boot ─────────────────────────────────────────────────
initDisabledFindings();
updateHeader();
if (!localStorage.getItem(ONBOARDING_KEY)) { showOnboarding(); }
showView('setup');
checkAndShowReminder();
