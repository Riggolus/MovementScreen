/**
 * compare_models.js
 * Run the full and heavy pose models over the same video file and show how they
 * differ. Everything happens on the device; the video is never uploaded.
 */
import { createLandmarker, drawPose } from './models.js';
import { computeJointAngles, LM } from '../analysis/joint_angles.js';
import { toSquare } from '../analysis/geometry.js';
import { createDepthGate } from '../analysis/depth.js';
import { createAggregator } from '../analysis/aggregator.js';

const SAMPLE_FPS  = 10;
const MAX_SECONDS = 30;
const MODELS = [['full', 'Standard'], ['heavy', 'High accuracy']];
const TRACKED = [LM.LEFT_HIP, LM.RIGHT_HIP, LM.LEFT_KNEE, LM.RIGHT_KNEE, LM.LEFT_ANKLE, LM.RIGHT_ANKLE];

/**
 * How much the hips, knees and ankles shake between frames, as a % of frame
 * height. Uses the change in velocity, so smooth movement scores near zero.
 */
export function jitterPercent(frames) {
  let sum = 0, n = 0;
  for (let i = 2; i < frames.length; i++) {
    const [a, b, c] = [frames[i - 2], frames[i - 1], frames[i]];
    if (!a || !b || !c) continue;
    for (const j of TRACKED) {
      sum += Math.hypot(a[j].x - 2 * b[j].x + c[j].x, a[j].y - 2 * b[j].y + c[j].y);
      n++;
    }
  }
  return n ? (sum / n) * 100 : null;
}

function seek(video, time) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('This video could not be read.')), 10000);
    video.addEventListener('seeked', () => { clearTimeout(timer); resolve(); }, { once: true });
    video.currentTime = time;
  });
}

function openVideo(file) {
  return new Promise((resolve, reject) => {
    const video = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    video.preload = 'auto';
    video.onloadeddata = () => resolve(video);
    video.onerror = () => reject(new Error('This video format is not supported by your browser.'));
    video.src = URL.createObjectURL(file);
  });
}

/**
 * @param {File} file
 * @param {{screen: string, angle: string, side: string, thresholds: Object}} setup
 * @param {(fraction: number) => void} onProgress
 */
export async function compareModels(file, { screen, angle, side, thresholds }, onProgress) {
  const video = await openVideo(file);
  const landmarkers = [];
  try {
    if (!Number.isFinite(video.duration)) throw new Error('This video has no length information. Try one from your camera app.');
    for (const [model] of MODELS) landmarkers.push(await createLandmarker(model));

    const aspect = video.videoWidth / video.videoHeight;
    const count  = Math.max(1, Math.floor(Math.min(video.duration, MAX_SECONDS) * SAMPLE_FPS));
    const runs   = MODELS.map(([, label]) => ({ label, frames: [], ms: [], aggregator: createAggregator(screen), gate: createDepthGate(screen, { angle, lateralSide: side, leadSide: side }) }));

    for (let i = 0; i < count; i++) {
      await seek(video, i / SAMPLE_FPS);
      runs.forEach((run, m) => {
        const t0  = performance.now();
        const lms = landmarkers[m].detectForVideo(video, (i * 1000) / SAMPLE_FPS + 1).landmarks?.[0] ?? null;
        run.ms.push(performance.now() - t0);
        const square = lms && toSquare(lms, aspect);
        run.frames.push(square);
        if (square) {
          const { accepted, depthRatio, drop } = run.gate(square, (i * 1000) / SAMPLE_FPS);
          if (accepted) run.aggregator.addFrame({ ...computeJointAngles(square), hipDrop: drop }, depthRatio);
        }
      });
      onProgress((i + 1) / count);
    }

    // Show both skeletons on the lowest frame both models tracked.
    let deepest = -1, lowest = -Infinity;
    for (let i = 0; i < count; i++) {
      if (!runs.every(r => r.frames[i])) continue;
      const hipY = runs[0].frames[i][LM.LEFT_HIP].y + runs[0].frames[i][LM.RIGHT_HIP].y;
      if (hipY > lowest) { lowest = hipY; deepest = i; }
    }
    if (deepest >= 0) await seek(video, deepest / SAMPLE_FPS);

    return runs.map(run => {
      let canvas = null;
      if (deepest >= 0) {
        canvas = document.createElement('canvas');
        canvas.height = Math.min(720, video.videoHeight);
        canvas.width  = Math.round(canvas.height * aspect);
        const ctx = canvas.getContext('2d');
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        // Frames are stored square-scaled; undo that to draw on the picture.
        drawPose(ctx, run.frames[deepest].map(l => ({ x: l.x / aspect, y: l.y })), canvas.width, canvas.height, '#22d3ee');
      }
      const ms = [...run.ms].sort((a, b) => a - b)[Math.floor(run.ms.length / 2)];
      return {
        label:    run.label,
        canvas,
        tracked:  run.frames.filter(Boolean).length / count,
        jitter:   jitterPercent(run.frames),
        ms,
        result:   run.aggregator.finalize(angle, screen, thresholds, angle === 'lateral' ? side : null),
      };
    });
  } finally {
    landmarkers.forEach(l => l.close());
    URL.revokeObjectURL(video.src);
  }
}
