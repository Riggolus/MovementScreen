/**
 * depth.js
 * Is the person down in the movement?
 *
 * From the side the knee angle answers that. From the front it can't be seen,
 * so there it is how far the hips have come down towards the ankles, as a share
 * of that person's own standing hip height. The torso is left out on purpose:
 * leaning forward shortens it on screen, which hides depth.
 */
import { LM } from './joint_angles.js';
import { acceptFrame } from './screens.js';

// Close to the side view, which counts from a knee angle of 115 degrees. In a simulated
// person this is about 115 to 120, depending on how high the camera stands
export const COUNTS_FROM = 0.15;
const STAYS_UNTIL = 0.11;  // a little higher, so hovering at the line isn't several reps
const DIPPED = 0.07;       // more than swaying: they were trying
const RISEN = 0.05;
const WINDOW_MS = 12000, TALLEST = 0.9, MIN_SAMPLES = 5;

const seen = l => l.visibility > 0.5;

/** Follows hip height over time. Feed it every tracked frame. */
export function createHipDrop(sides) {
  const heights = []; // { t, h }, recent ones only
  const ankleY = {};  // feet stay planted, so a hidden ankle is where it was last seen
  return (landmarks, t) => {
    const now = sides.map(side => {
      const hip = landmarks[LM[`${side}_HIP`]], ankle = landmarks[LM[`${side}_ANKLE`]];
      if (seen(ankle)) ankleY[side] = ankle.y;
      return seen(hip) && side in ankleY ? ankleY[side] - hip.y : null;
    });
    if (now.includes(null)) return null;
    const h = now.reduce((a, b) => a + b, 0) / now.length;
    heights.push({ t, h });
    while (heights[0].t < t - WINDOW_MS) heights.shift();
    if (heights.length < MIN_SAMPLES) return null;
    // Near the tallest, but not one stray frame
    const standing = heights.map(x => x.h).sort((a, b) => a - b)[Math.floor((heights.length - 1) * TALLEST)];
    return standing > 0.05 ? Math.max(0, 1 - h / standing) : null;
  };
}

/**
 * @param {string} screen - squat, lunge or overhead
 * @param {{angle: string, lateralSide: string|null, leadSide: string}} view
 * @returns {(landmarks: Array, t: number) => {accepted: boolean, depthRatio: number, drop?: number, tooShallow?: boolean}}
 *   drop is only given in front views. tooShallow is true once, after a dip that didn't count
 */
export function createDepthGate(screen, view) {
  if (view.angle === 'lateral' || screen === 'overhead') return landmarks => acceptFrame(screen, landmarks, view);
  const hipDrop = createHipDrop(screen === 'lunge' ? [view.leadSide === 'right' ? 'RIGHT' : 'LEFT'] : ['LEFT', 'RIGHT']);
  let down = false, dip = 0;
  return (landmarks, t) => {
    const drop = hipDrop(landmarks, t);
    if (drop === null) return { accepted: false, depthRatio: 0 };
    down = drop >= (down ? STAYS_UNTIL : COUNTS_FROM);
    dip = Math.max(dip, drop);
    let tooShallow = false;
    if (drop < RISEN) {
      tooShallow = dip >= DIPPED && dip < COUNTS_FROM;
      dip = 0;
    }
    return { accepted: down, depthRatio: 1, drop, tooShallow };
  };
}

/** Below these, a front-view squat is shallow. About 100 and 108 degrees at the knee, as from the side. */
export const SHALLOW = { mild: 0.23, moderate: 0.19 };

const BOTTOM = 0.8;
/** The lowest part of a rep. The way down and up says little about form at depth. */
export function bottomOfRep(frames) {
  const drop = f => f.angles.hipDrop ?? 0, lowest = Math.max(...frames.map(drop));
  return lowest === 0 ? frames : frames.filter(f => drop(f) >= lowest * BOTTOM);
}
