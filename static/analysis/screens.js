/**
 * screens.js
 * Depth-gate (accept_frame) logic for each movement screen type.
 * Direct port of:
 *   movementscreen/screens/squat.py     → acceptFrameSquat()
 *   movementscreen/screens/overhead_reach.py → acceptFrameOverhead()
 */

import { angleBetween } from './geometry.js';
import { measureReach } from './overhead.js';
import { LM } from './joint_angles.js';

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/**
 * Returns true if the landmark at `idx` has visibility > 0.5.
 * Mirrors: Landmark.visible in landmarks.py
 *
 * @param {Array} landmarks - MediaPipe landmark array
 * @param {number} idx
 * @returns {boolean}
 */
function vis(landmarks, idx) {
  return landmarks[idx].visibility > 0.5;
}

/**
 * Returns the [x, y] position of the landmark at `idx`.
 * Mirrors: Landmark.as_array() in landmarks.py
 *
 * @param {Array} landmarks
 * @param {number} idx
 * @returns {number[]}
 */
function xy(landmarks, idx) {
  return [landmarks[idx].x, landmarks[idx].y];
}

// ---------------------------------------------------------------------------
// Constants (mirror Python module-level constants)
// ---------------------------------------------------------------------------

/** Lateral-camera knee angle below which a squat is considered at-depth. */
const SQUAT_DEPTH_THRESHOLD_DEGREES = 115.0;

/** Lead-knee angle below which a split squat (lateral view) is at depth. */
const LUNGE_DEPTH_THRESHOLD_DEGREES = 105.0;

// ---------------------------------------------------------------------------
// Squat depth gate
// ---------------------------------------------------------------------------

/**
 * Side view of a squat: is the near knee bent enough? The far leg's landmarks
 * are unreliable from the side. Front views are handled in depth.js.
 *
 * @param {Array}  landmarks
 * @param {string} [lateralSide='left'] - the leg nearest the camera
 * @returns {{ accepted: boolean, depthRatio: number }}
 */
export function acceptFrameSquat(landmarks, lateralSide = 'left') {
  const accepted = kneeBentBelow(landmarks, lateralSide, SQUAT_DEPTH_THRESHOLD_DEGREES);
  return { accepted, depthRatio: accepted ? 1 : 0 };
}

function kneeBentBelow(landmarks, side, degrees) {
  const S = side === 'right' ? 'RIGHT' : 'LEFT', leg = ['HIP', 'KNEE', 'ANKLE'].map(j => LM[`${S}_${j}`]);
  return leg.every(i => vis(landmarks, i)) && angleBetween(...leg.map(i => xy(landmarks, i))) < degrees;
}

// ---------------------------------------------------------------------------
// Overhead reach depth gate
// ---------------------------------------------------------------------------

/**
 * True while an arm is raised to about 75 degrees or more. Low enough that
 * someone who can't reach overhead is still measured. In side views only the
 * near arm counts.
 */
export function acceptFrameOverhead(landmarks, view = {}) {
  return measureReach(landmarks, view)?.raised ?? false;
}

// ---------------------------------------------------------------------------
// Gait (walk-past) frame gate
// ---------------------------------------------------------------------------

/**
 * Determine whether landmarks are usable for gait analysis.
 * Unlike squat/lunge there is no depth gate — all in-frame frames are collected.
 * Returns a relAnkleY value (heel Y minus hip Y) used for heel-strike detection.
 *
 * @param {Array}  landmarks   - MediaPipe 33-landmark array
 * @param {string} [lateralSide='left'] - 'left' | 'right' — near leg (closest to camera)
 * @returns {{ inFrame: boolean, relAnkleY: number|null }}
 */
export function acceptFrameGait(landmarks, lateralSide = 'left') {
  const [hipIdx, kneeIdx, ankleIdx, heelIdx] = lateralSide === 'right'
    ? [LM.RIGHT_HIP, LM.RIGHT_KNEE, LM.RIGHT_ANKLE, LM.RIGHT_HEEL]
    : [LM.LEFT_HIP,  LM.LEFT_KNEE,  LM.LEFT_ANKLE,  LM.LEFT_HEEL];

  if (!vis(landmarks, hipIdx) || !vis(landmarks, kneeIdx) ||
      !vis(landmarks, ankleIdx) || !vis(landmarks, heelIdx)) {
    return { inFrame: false, relAnkleY: null };
  }

  // Heel Y relative to hip Y (same side). Larger = foot near ground (stance); smaller = foot lifted (swing).
  const relAnkleY = landmarks[heelIdx].y - landmarks[hipIdx].y;
  return { inFrame: true, relAnkleY };
}

// ---------------------------------------------------------------------------
// Shared entry point
// ---------------------------------------------------------------------------

/**
 * Is this frame in the working position? Squats and split squats from the side,
 * overhead from any view. Use createDepthGate() in depth.js, which covers the rest.
 * @returns {{ accepted: boolean, depthRatio: number }}
 */
export function acceptFrame(screen, landmarks, { angle, lateralSide, leadSide }) {
  if (screen === 'squat')    return acceptFrameSquat(landmarks, lateralSide);
  if (screen === 'lunge')    return { accepted: kneeBentBelow(landmarks, leadSide, LUNGE_DEPTH_THRESHOLD_DEGREES), depthRatio: 1 };
  if (screen === 'overhead') return { accepted: acceptFrameOverhead(landmarks, { angle, lateralSide }), depthRatio: 1 };
  return { accepted: false, depthRatio: 1 };
}
