/**
 * replay_data.js
 * Compact storage of tracked joints so any assessment can be replayed. Only
 * joint positions are kept, never video: about 10 KB per 4 seconds.
 */

const JOINTS = 33;
const MIN_GAP_MS = 60;            // about 15 frames a second
const MAX_FRAMES = 3 * 60 * 15;   // three minutes per view
const SCALE = 10000;

/** One segment per camera view, in recording order. */
export function createReplayRecorder() {
  const segments = [];
  let current = null, last = -Infinity;

  return {
    /** @param {{aspect: number, mirrored: boolean}} info - aspect is width / height */
    startSegment(info) {
      current = { info, t: [], xy: [], vis: [] };
      segments.push(current);
      last = -Infinity;
    },
    add(t, landmarks) {
      if (!current || t - last < MIN_GAP_MS || current.t.length >= MAX_FRAMES) return;
      last = t;
      current.t.push(t);
      for (const l of landmarks) {
        current.xy.push(clamp16(l.x * SCALE), clamp16(l.y * SCALE));
        current.vis.push(Math.round(Math.min(1, Math.max(0, l.visibility ?? 0)) * 255));
      }
    },
    finish() {
      return {
        version: 1,
        segments: segments.map(s => ({
          ...s.info, t: Uint32Array.from(s.t), xy: Int16Array.from(s.xy), vis: Uint8Array.from(s.vis),
        })),
      };
    },
  };
}

const clamp16 = v => Math.max(-32768, Math.min(32767, Math.round(v)));

/** Joints at time t, blended between stored frames. Null for an empty segment. */
export function poseAt(segment, t) {
  const { t: times, xy, vis } = segment;
  if (times.length === 0) return null;
  let hi = times.findIndex(v => v >= t);
  if (hi === -1) hi = times.length - 1;
  const lo = Math.max(0, hi - 1);
  const span = times[hi] - times[lo];
  // Don't blend across a stretch where tracking was lost
  const k = span === 0 ? 0 : span > 500 ? Math.round((t - times[lo]) / span) : Math.min(1, Math.max(0, (t - times[lo]) / span));
  const at = (f, j, c) => xy[(f * JOINTS + j) * 2 + c] / SCALE;
  return Array.from({ length: JOINTS }, (_, j) => ({
    x: at(lo, j, 0) * (1 - k) + at(hi, j, 0) * k,
    y: at(lo, j, 1) * (1 - k) + at(hi, j, 1) * k,
    visibility: Math.min(vis[lo * JOINTS + j], vis[hi * JOINTS + j]) / 255,
  }));
}
