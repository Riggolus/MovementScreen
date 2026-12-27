/**
 * body_measurements.js
 * Joint-to-joint body lengths: measuring them from a standing pose, storing
 * them, and applying them during an assessment.
 *
 * MediaPipe x is a fraction of frame WIDTH and y a fraction of frame HEIGHT, so
 * lengths are only meaningful once x is multiplied by the aspect ratio. Lengths
 * here are in "frame heights" until converted to centimetres.
 */

import { LM } from './joint_angles.js';
import { angleBetween } from './geometry.js';

const STORAGE_KEY = 'ms_body';

/**
 * `ratio` is a typical length as a fraction of standing height (anthropometric
 * averages, joint centre to joint centre). Used for the starting figure and to
 * bound edits; never used to grade anyone.
 */
export const SEGMENTS = Object.freeze([
  { key: 'shoulders', label: 'Shoulders', ratio: 0.210 },
  { key: 'upperArm',  label: 'Upper arm', ratio: 0.186 },
  { key: 'forearm',   label: 'Forearm',   ratio: 0.146 },
  { key: 'torso',     label: 'Torso',     ratio: 0.288 },
  { key: 'hips',      label: 'Hips',      ratio: 0.130 },
  { key: 'thigh',     label: 'Thigh',     ratio: 0.245 },
  { key: 'shin',      label: 'Shin',      ratio: 0.246 },
]);

const SEGMENT_BY_KEY = Object.fromEntries(SEGMENTS.map(s => [s.key, s]));

// Eye level is ~93.6 % of height and the ankle joint ~3.9 %.
const EYE_TO_ANKLE_RATIO = 0.897;
// Head + neck above the shoulders, plus ankle joint to floor.
const UNMEASURED_HEIGHT_RATIO = 0.221;

const UPRIGHT_DEGREES = 165;

// ── Small helpers ─────────────────────────────────────────
const vis  = lm => lm.visibility > 0.5;
const pt   = (lm, aspect) => [lm.x * aspect, lm.y];
const mid  = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const avg  = (a, b) => (a + b) / 2;

function medianOf(values) {
  const s = [...values].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

const SIDE = {
  left:  { shoulder: LM.LEFT_SHOULDER,  elbow: LM.LEFT_ELBOW,  wrist: LM.LEFT_WRIST,
           hip: LM.LEFT_HIP,  knee: LM.LEFT_KNEE,  ankle: LM.LEFT_ANKLE },
  right: { shoulder: LM.RIGHT_SHOULDER, elbow: LM.RIGHT_ELBOW, wrist: LM.RIGHT_WRIST,
           hip: LM.RIGHT_HIP, knee: LM.RIGHT_KNEE, ankle: LM.RIGHT_ANKLE },
};

function sidePoints(lms, side, aspect) {
  return Object.fromEntries(
    Object.entries(SIDE[side]).map(([name, idx]) => [name, pt(lms[idx], aspect)]),
  );
}

// ── Lengths ───────────────────────────────────────────────
export function defaultLengths(heightCm) {
  return Object.fromEntries(SEGMENTS.map(s => [s.key, s.ratio * heightCm]));
}

/** Keep an edited length within a humanly possible range for this height. */
export function clampLength(key, cm, heightCm) {
  const typical = SEGMENT_BY_KEY[key].ratio * heightCm;
  return Math.min(typical * 1.6, Math.max(typical * 0.55, cm));
}

/** Standing height implied by the torso and leg lengths. */
export function impliedHeight(lengths, heightCm) {
  return lengths.torso + lengths.thigh + lengths.shin + UNMEASURED_HEIGHT_RATIO * heightCm;
}

// ── Scanning ──────────────────────────────────────────────
/**
 * Is this frame usable for measuring? Returns null when it is, or guidance.
 * Expects a front-facing, upright stance with arms held slightly away.
 */
export function checkScanPose(lms, aspect) {
  const needed = [LM.LEFT_EYE, LM.RIGHT_EYE, ...Object.values(SIDE.left), ...Object.values(SIDE.right)];
  const inFrame = i => vis(lms[i]) && lms[i].x > 0.01 && lms[i].x < 0.99 && lms[i].y > 0.01 && lms[i].y < 0.99;
  if (!needed.every(inFrame)) return 'Step back until your whole body is in frame';

  const l = sidePoints(lms, 'left', aspect);
  const r = sidePoints(lms, 'right', aspect);

  if (avg(l.ankle[1], r.ankle[1]) - avg(lms[LM.LEFT_EYE].y, lms[LM.RIGHT_EYE].y) < 0.45) return 'Move closer';

  const torso = dist(mid(l.shoulder, r.shoulder), mid(l.hip, r.hip));
  if (dist(l.shoulder, r.shoulder) < torso * 0.45) return 'Face the camera';

  for (const s of [l, r]) {
    if (angleBetween(s.hip, s.knee, s.ankle) < UPRIGHT_DEGREES ||
        angleBetween(s.shoulder, s.hip, s.knee) < UPRIGHT_DEGREES - 5) return 'Stand up tall, legs straight';
    if (angleBetween(s.shoulder, s.elbow, s.wrist) < 150) return 'Straighten your arms';
    if (angleBetween(s.hip, s.shoulder, s.elbow) < 10) return 'Hold your arms slightly away from your body';
  }
  return null;
}

/** Segment lengths for one frame, in frame heights, plus the eye-to-ankle span. */
export function measureFrame(lms, aspect) {
  const l = sidePoints(lms, 'left', aspect);
  const r = sidePoints(lms, 'right', aspect);
  const eyes = mid(pt(lms[LM.LEFT_EYE], aspect), pt(lms[LM.RIGHT_EYE], aspect));
  return {
    shoulders: dist(l.shoulder, r.shoulder),
    upperArm:  avg(dist(l.shoulder, l.elbow), dist(r.shoulder, r.elbow)),
    forearm:   avg(dist(l.elbow, l.wrist),    dist(r.elbow, r.wrist)),
    torso:     dist(mid(l.shoulder, r.shoulder), mid(l.hip, r.hip)),
    hips:      dist(l.hip, r.hip),
    thigh:     avg(dist(l.hip, l.knee),   dist(r.hip, r.knee)),
    shin:      avg(dist(l.knee, l.ankle), dist(r.knee, r.ankle)),
    eyeToAnkle: avg(l.ankle[1], r.ankle[1]) - eyes[1],
  };
}

/** Combine frames into centimetre lengths, using known height for scale. */
export function summariseScan(samples, heightCm) {
  const cmPerUnit = (EYE_TO_ANKLE_RATIO * heightCm) / medianOf(samples.map(s => s.eyeToAnkle));
  return Object.fromEntries(SEGMENTS.map(({ key }) => [
    key,
    clampLength(key, medianOf(samples.map(s => s[key])) * cmPerUnit, heightCm),
  ]));
}

// ── Storage ───────────────────────────────────────────────
/** @returns {{lengths: Object, scanned: Object|null, scannedAt: string|null}|null} */
export function getBody() {
  try {
    const b = JSON.parse(localStorage.getItem(STORAGE_KEY));
    return b && SEGMENTS.every(s => b.lengths?.[s.key] > 0) ? b : null;
  } catch { return null; }
}
export function saveBody(body) { localStorage.setItem(STORAGE_KEY, JSON.stringify(body)); }
export function clearBody()    { localStorage.removeItem(STORAGE_KEY); }

// ── Use during assessments ────────────────────────────────
/**
 * Extra forward trunk lean (degrees) to allow in a squat for this build.
 *
 * To stay balanced at depth the shoulders must come forward over the feet, so
 * long thighs or a short torso need more lean. The allowance is the lean this
 * build needs beyond an average build. It only ever loosens the limit, and is
 * capped, because it is a simple geometric model rather than a clinical norm.
 */
const MAX_LEAN_ALLOWANCE = 8;
const DEPTH_SHIN_ANGLE   = (35 * Math.PI) / 180;

function balancedLean({ thigh, shin, torso }) {
  const hipBehindAnkle = thigh - shin * Math.sin(DEPTH_SHIN_ANGLE);
  return (Math.asin(Math.min(1, Math.max(0, hipBehindAnkle / torso))) * 180) / Math.PI;
}

export function leanAllowance(lengths) {
  const extra = balancedLean(lengths) - balancedLean(defaultLengths(1));
  return Math.min(MAX_LEAN_ALLOWANCE, Math.max(0, extra));
}

const SCALE_WINDOW      = 45;
const MIN_SCALE_SAMPLES = 10;
// Bones can look shorter (angled toward the camera) but not much longer.
const MAX_STRETCH       = 1.3;
const MAX_REJECT_STREAK = 15;

/**
 * Tracks how large the person appears in frame so saved lengths can be turned
 * into image units. The scale is refreshed whenever they stand upright.
 */
export function createBodyScale(lengths, earlier = []) {
  const legsAndTorso = lengths.torso + lengths.thigh + lengths.shin;
  let samples = [...earlier];
  let unitsPerCm = samples.length >= MIN_SCALE_SAMPLES ? medianOf(samples) : null;
  let rejectStreak = 0;

  function reset() { samples = []; unitsPerCm = null; rejectStreak = 0; }

  function observed(lms, aspect, nearSide) {
    const l = sidePoints(lms, 'left', aspect);
    const r = sidePoints(lms, 'right', aspect);
    const sides = nearSide ? [nearSide === 'right' ? r : l] : [l, r];
    return {
      sides,
      torso: nearSide
        ? dist(sides[0].shoulder, sides[0].hip)
        : dist(mid(l.shoulder, r.shoulder), mid(l.hip, r.hip)),
      thigh: medianOf(sides.map(s => dist(s.hip, s.knee))),
      shin:  medianOf(sides.map(s => dist(s.knee, s.ankle))),
    };
  }

  const legsVisible = (lms, nearSide) =>
    (nearSide ? [nearSide] : ['left', 'right']).every(side =>
      ['shoulder', 'hip', 'knee', 'ankle'].every(j => vis(lms[SIDE[side][j]])));

  /**
   * Feed one frame. `nearSide` is 'left' | 'right' for lateral views, else null.
   * @returns {{ plausible: boolean, body: {shinY:number, hipWidthX:number}|null }}
   */
  function update(lms, aspect, nearSide = null) {
    if (legsVisible(lms, nearSide)) {
      const o = observed(lms, aspect, nearSide);
      const upright = o.sides.every(s =>
        angleBetween(s.hip, s.knee, s.ankle) > UPRIGHT_DEGREES &&
        angleBetween(s.shoulder, s.hip, s.knee) > UPRIGHT_DEGREES);

      if (upright) {
        samples.push((o.torso + o.thigh + o.shin) / legsAndTorso);
        if (samples.length > SCALE_WINDOW) samples.shift();
        if (samples.length >= MIN_SCALE_SAMPLES) unitsPerCm = medianOf(samples);
      }

      if (unitsPerCm) {
        const stretched = ['torso', 'thigh', 'shin']
          .some(k => o[k] > lengths[k] * unitsPerCm * MAX_STRETCH);
        rejectStreak = stretched ? rejectStreak + 1 : 0;
        // A long run of "impossible" frames means the scale is stale (they moved
        // closer), not that tracking failed: drop it rather than lose the set.
        if (rejectStreak > MAX_REJECT_STREAK) reset();
        else if (stretched) return { plausible: false, body: null };
      }
    }
    return {
      plausible: true,
      body: unitsPerCm
        ? { shinY: lengths.shin * unitsPerCm, hipWidthX: (lengths.hips * unitsPerCm) / aspect }
        : null,
    };
  }

  /** What it has learned so far, to carry on from with `earlier`. */
  return { update, reset, get samples() { return [...samples]; } };
}
