/**
 * replay_data.js
 * Compact storage of tracked joints so any assessment can be replayed. Only
 * joint positions are kept, never video: about 10 KB per 4 seconds.
 */

const JOINTS = 33;
const MIN_GAP_MS = 60;            // about 15 frames a second
const MAX_FRAMES = 3 * 60 * 15;   // three minutes per view
const SCALE = 10000;
export const BACK_POINTS = 9;     // kept along the back line, when it was measured

/** One segment per camera view, in recording order. */
export function createReplayRecorder() {
  const segments = [];
  let current = null, last = -Infinity;

  return {
    /** @param {{aspect: number, mirrored: boolean}} info - aspect is width / height */
    startSegment(info) {
      current = { info, t: [], xy: [], vis: [], backT: [], backXY: [], backTotal: [] };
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
    /** @param {{line?: {x: number, y: number}[], curve?: {total: number}}} back - from measureBack() */
    addBack(t, { line, curve }) {
      if (!current || !line || !curve || current.backT.length >= MAX_FRAMES) return;
      current.backT.push(t);
      current.backTotal.push(clamp16(curve.total * 10));
      for (let i = 0; i < BACK_POINTS; i++) {
        const p = line[Math.round((i * (line.length - 1)) / (BACK_POINTS - 1))];
        current.backXY.push(clamp16(p.x * SCALE), clamp16(p.y * SCALE));
      }
    },
    finish() {
      return {
        version: 1,
        segments: segments.map(s => ({
          ...s.info, t: Uint32Array.from(s.t), xy: Int16Array.from(s.xy), vis: Uint8Array.from(s.vis),
          ...(s.backT.length && { backT: Uint32Array.from(s.backT), backXY: Int16Array.from(s.backXY), backTotal: Int16Array.from(s.backTotal) }),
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

const BLEND_MS = 130;
/**
 * The back line around time t, averaged over a few frames to calm the outline.
 * @returns {{line: {x: number, y: number}[], total: number}|null} null where the back wasn't clear
 */
export function backAt({ backT, backXY, backTotal }, t) {
  if (!backT) return null;
  let sum = 0, total = 0;
  const line = Array.from({ length: BACK_POINTS }, () => ({ x: 0, y: 0 }));
  for (let f = 0; f < backT.length; f++) {
    const w = 1 - Math.abs(backT[f] - t) / BLEND_MS;
    if (w <= 0) continue;
    sum += w;
    total += w * backTotal[f] / 10;
    line.forEach((p, i) => { p.x += w * backXY[(f * BACK_POINTS + i) * 2] / SCALE; p.y += w * backXY[(f * BACK_POINTS + i) * 2 + 1] / SCALE; });
  }
  return sum === 0 ? null : { line: line.map(p => ({ x: p.x / sum, y: p.y / sum })), total: total / sum };
}
