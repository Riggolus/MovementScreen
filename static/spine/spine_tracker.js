/**
 * spine_tracker.js
 * Pose tracking that also gives the body outline.
 */
import { loadLandmarker } from '../pose/models.js';
import { measureBack } from './outline.js';

const LONG_SIDE = 640;     // plenty for the model, and quick to read back
const READ_GAP_MS = 60;
const WARM_UP = 4, TIMED = 9, TOO_SLOW_MS = 80;

export async function createSpineTracker(model = 'full', delegate = 'GPU') {
  const landmarker = await loadLandmarker(model, { outline: true, delegate });
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  const times = [];
  let result = null, lastRead = -Infinity;
  const release = () => { result?.close(); result = null; };

  return {
    delegate,
    /** Track a video frame. Returns MediaPipe's result, with landmarks as usual. */
    detect(video, now) {
      release();
      const scale = Math.min(1, LONG_SIDE / Math.max(video.videoWidth, video.videoHeight));
      const w = Math.round(video.videoWidth * scale), h = Math.round(video.videoHeight * scale);
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      const start = performance.now();
      ctx.drawImage(video, 0, 0, w, h);
      // Use the returned result: with the GPU, the callback form gives blank outlines
      result = landmarker.detectForVideo(canvas, now);
      if (times.length < WARM_UP + TIMED) times.push(performance.now() - start);
      return result;
    },
    /** The back in the last tracked frame, or null when one was read very recently. */
    measure(now) {
      if (now - lastRead < READ_GAP_MS) return null;
      lastRead = now;
      const landmarks = result?.landmarks?.[0], mask = result?.segmentationMasks?.[0];
      if (!landmarks) return { reason: 'noBody' };
      if (!mask) return { reason: 'blank' };
      return measureBack({ data: mask.getAsFloat32Array(), width: mask.width, height: mask.height }, landmarks);
    },
    tooSlow() {
      const timed = times.slice(WARM_UP).sort((a, b) => a - b);
      return timed.length === TIMED && timed[TIMED >> 1] > TOO_SLOW_MS;
    },
    /** Start tracking afresh, in case it has settled on the wrong shape. */
    restart: () => landmarker.setOptions({ numPoses: 1 }),
    release,
  };
}
