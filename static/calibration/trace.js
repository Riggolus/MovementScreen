/**
 * trace.js
 * Calibration mode keeps every tracked frame and back measurement, plus what
 * the scoring knew about the person, so a recording can be scored again later.
 * Still only joint positions and the back line, never video.
 */
import { REASONS, backHeights } from '../spine/outline.js';
import { toBase64, fromBase64 } from '../data/binary.js';

const JOINTS = 33, SCALE = 10000;
const MAX_FRAMES = 6 * 60 * 30;
const LEAD_IN_MS = 5000; // kept from before a back test starts, as its start is judged too
const HEIGHTS = backHeights(), BACK = 4 + HEIGHTS.length; // total, lower, upper, lean, then the outline
const KINDS = [null, 'measured', ...Object.keys(REASONS)];
const TYPES = { t: Uint32Array, xyz: Int16Array, vis: Uint8Array, kind: Uint8Array, back: Float32Array };
const clamp16 = v => Math.max(-32768, Math.min(32767, Math.round(v)));

/** @param {Object} context - {lengths, baseline, profile, hidden, ...}, see calibrationContext() in app.js */
export function createTrace(context) {
  const views = [];
  let current = null;
  return {
    /** @param {Object} info - angle, sides, aspect and body scale of this view */
    startView(info) { views.push(current = { info, frames: [] }); },
    /** @param {boolean} [started] - false while still getting into position */
    add(t, landmarks, back = null, started = true) {
      if (!current || current.frames.length >= MAX_FRAMES) return;
      const kind = !back ? 0 : back.curve ? 1 : Math.max(0, KINDS.indexOf(back.reason));
      current.frames.push({
        t, kind,
        xyz: landmarks ? landmarks.flatMap(l => [clamp16(l.x * SCALE), clamp16(l.y * SCALE), clamp16((l.z ?? 0) * SCALE)]) : null,
        vis: landmarks?.map(l => Math.round(Math.min(1, Math.max(0, l.visibility ?? 0)) * 255)),
        back: kind === 1 ? [back.curve.total, back.curve.lower, back.curve.upper, back.lean, ...back.points.map(p => p.d)] : [],
      });
      if (!started) while (current.frames[0].t < t - LEAD_IN_MS) current.frames.shift();
    },
    finish(extra = {}) {
      const NOBODY = { xyz: new Array(JOINTS * 3).fill(0), vis: new Array(JOINTS).fill(0) };
      return {
        version: 1, context: { ...context, ...extra },
        views: views.map(({ info, frames }) => ({
          info,
          t: Uint32Array.from(frames, f => f.t), kind: Uint8Array.from(frames, f => f.kind),
          xyz: Int16Array.from(frames.flatMap(f => f.xyz ?? NOBODY.xyz)), vis: Uint8Array.from(frames.flatMap(f => f.vis ?? NOBODY.vis)),
          back: Float32Array.from(frames.flatMap(f => f.back)),
        })),
      };
    },
  };
}

/** @returns {{t: number, landmarks: Object[]|null, back: Object|null}[]} */
export function framesOf(view) {
  let b = 0;
  return Array.from(view.t, (t, f) => {
    const seen = view.vis.subarray(f * JOINTS, (f + 1) * JOINTS).some(v => v > 0);
    const landmarks = seen ? Array.from({ length: JOINTS }, (_, j) => {
      const i = (f * JOINTS + j) * 3;
      return { x: view.xyz[i] / SCALE, y: view.xyz[i + 1] / SCALE, z: view.xyz[i + 2] / SCALE, visibility: view.vis[f * JOINTS + j] / 255 };
    }) : null;
    let back = null;
    if (view.kind[f] === 1) {
      const [total, lower, upper, lean, ...d] = view.back.subarray(b, b += BACK);
      back = { curve: { total, lower, upper }, lean, points: d.map((v, i) => ({ u: HEIGHTS[i], d: v })) };
    } else if (view.kind[f]) back = { reason: KINDS[view.kind[f]] };
    return { t, landmarks, back };
  });
}

// ── The calibration file ──────────────────────────────────
const FORMAT = 'movementscreen-calibration';
// Pain isn't needed to check the scoring, so it stays on the device
const withoutPain = ({ pain, id, server_id, synced, ...rest }) => rest;

/** @param {{record: Object, trace: Object}[]} recordings */
export function writeCalibration(recordings, now = new Date()) {
  const items = recordings.map(({ record, trace }, i) => (i ? ',\n' : '') + JSON.stringify({
    record: withoutPain(record),
    trace: { ...trace, views: trace.views.map(v => ({ info: v.info, ...Object.fromEntries(Object.keys(TYPES).map(k => [k, toBase64(v[k])])) })) },
  }));
  return [JSON.stringify({ format: FORMAT, version: 1, created_at: now.toISOString() }).slice(0, -1), ',"recordings":[\n', ...items, '\n]}'];
}

export function readCalibration(text) {
  const data = JSON.parse(text);
  if (data?.format !== FORMAT) throw new Error('not a MovementScreen calibration file');
  if (data.version > 1) throw new Error('made by a newer version of the app');
  return data.recordings.map(({ record, trace }) => ({
    record,
    trace: { ...trace, views: trace.views.map(v => {
      const out = { info: v.info, ...Object.fromEntries(Object.entries(TYPES).map(([k, Type]) => [k, fromBase64(v[k], Type)])) }, n = out.t.length;
      const measured = out.kind.filter(k => k === 1).length;
      if (out.xyz.length !== n * JOINTS * 3 || out.vis.length !== n * JOINTS || out.kind.length !== n || out.back.length !== measured * BACK) throw new Error('a recording is damaged');
      return out;
    }) },
  }));
}
