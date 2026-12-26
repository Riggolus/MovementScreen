/**
 * reps.js
 * Finds individual reps from when the person enters and leaves the working
 * position (the depth gate in screens.js). Times are ms since recording began.
 */

const LEAVE_MS = 250; // out of position this long ends a rep; shorter is jitter
const MIN_REP_MS = 200;

export function createRepTracker() {
  const reps = [];
  let start = null, lastIn = null;
  const longEnough = () => start !== null && lastIn - start >= MIN_REP_MS;

  return {
    get count() { return reps.length; },

    /** @returns {boolean} true on the frame a rep is completed */
    update(t, inPosition) {
      if (inPosition) {
        start ??= t;
        lastIn = t;
        return false;
      }
      if (start === null || t - lastIn < LEAVE_MS) return false;
      const completed = longEnough();
      if (completed) reps.push({ start, end: lastIn });
      start = null;
      return completed;
    },

    /**
     * All completed reps. An unfinished one is usually someone bending to stop
     * the recording, so it only counts when there is nothing else.
     */
    finish() {
      if (reps.length === 0 && longEnough()) reps.push({ start, end: lastIn });
      return reps;
    },
  };
}
