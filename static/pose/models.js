/**
 * models.js
 * Pose model choice and loading. Both models output the same 33 landmarks;
 * 'heavy' tracks more accurately but is a ~30 MB download and runs slower.
 */
import { PoseLandmarker, FilesetResolver } from '/static/mediapipe/vision_bundle.mjs';

const MODEL_KEY = 'ms_pose_model';
const MODEL_PATH = {
  full:  '/static/mediapipe/pose_landmarker_full.task',
  heavy: '/static/mediapipe/pose_landmarker_heavy.task',
};

export function getPoseModel() {
  try { return localStorage.getItem(MODEL_KEY) === 'heavy' ? 'heavy' : 'full'; } catch { return 'full'; }
}
export function setPoseModel(model) { localStorage.setItem(MODEL_KEY, model); }

let filesetPromise = null;

/**
 * Create a separate landmarker. The caller owns it and should close() it.
 * `outline` also returns the shape of the body in each frame.
 */
export async function createLandmarker(model, { outline = false, delegate = 'GPU' } = {}) {
  filesetPromise ??= FilesetResolver.forVisionTasks('/static/mediapipe/wasm')
    .catch(err => { filesetPromise = null; throw err; });
  return PoseLandmarker.createFromOptions(await filesetPromise, {
    baseOptions: { modelAssetPath: MODEL_PATH[model], delegate },
    runningMode: 'VIDEO',
    numPoses: 1,
    outputSegmentationMasks: outline,
  });
}

const shared = {};

/** Load a model once and reuse it for live recording. Failed loads can be retried. */
export function loadLandmarker(model, options = {}) {
  const key = [model, options.outline, options.delegate].join();
  shared[key] ??= createLandmarker(model, options).catch(err => { delete shared[key]; throw err; });
  return shared[key];
}

export function drawPose(ctx, landmarks, width, height, color) {
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(2, height / 200);
  ctx.beginPath();
  for (const { start, end } of PoseLandmarker.POSE_CONNECTIONS) {
    ctx.moveTo(landmarks[start].x * width, landmarks[start].y * height);
    ctx.lineTo(landmarks[end].x * width, landmarks[end].y * height);
  }
  ctx.stroke();
}
