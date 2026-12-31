/**
 * tempo.js
 * How long someone took to go down and how long they paused, next to what was asked.
 * The way up isn't timed: a rep is counted before they are standing again.
 *
 * The camera can't see the exact moment a rep starts, and nobody moves at an even speed.
 * So the middle of the way down is timed and scaled up, and only a clear difference is
 * mentioned. Being slower than asked never is.
 */
const KEEP_MS = 20000, SMOOTH = 5;
const FROM = 0.1, TO = 0.9, SHARE = 0.7;  // the time from 10% to 90% of the depth is about this much of the whole way down
const TURNING = 0.15;                     // being near the bottom for this share of the moving time isn't a pause
const DOWN_LEAST = 0.65, PAUSE_LEAST = 0.5; // of what was asked. Less than this is mentioned
const CHECK_FROM_S = 2;                   // "1 second down" just means at normal speed
const LEAST_RISE = 0.5;                   // they have to come up this far between reps for the way down to be clear

const median = v => { const s = [...v].sort((a, b) => a - b), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const tenth = v => Math.round(v * 10) / 10;

/** Which parts of a tempo can be checked. */
export const checksDown = tempo => tempo[0] >= CHECK_FROM_S, checksPause = tempo => tempo[1] >= 1;

/** @param {number[]} tempo - [lowering, bottom, lifting, top] */
export function createPace([askedDown, askedPause, askedUp, askedTop]) {
  const tempo = [askedDown, askedPause, askedUp, askedTop];
  let trail = [];
  return {
    /** Every frame where the depth was seen. */
    add(t, depth) {
      trail.push({ t, depth });
      while (trail[0].t < t - KEEP_MS) trail.shift();
    },
    /** @returns {{down: number, pause: number, fast?: 'down' | 'pause'}|null} in seconds, once a rep is counted. Null when it wasn't clear */
    rep() {
      const seen = trail.map(({ t }, i) => ({ t, depth: median(trail.slice(Math.max(0, i - (SMOOTH >> 1)), i + (SMOOTH >> 1) + 1).map(f => f.depth)) }));
      trail = trail.slice(-1);
      if (seen.length < SMOOTH * 2) return null;
      const deepest = Math.max(...seen.map(f => f.depth)), turn = seen.findIndex(f => f.depth === deepest), top = Math.min(...seen.slice(0, turn + 1).map(f => f.depth));
      if (deepest - top < deepest * LEAST_RISE) return null;
      const at = share => top + (deepest - top) * share, low = seen.findIndex(f => f.depth >= at(TO)), start = seen.slice(0, low).findLastIndex(f => f.depth <= at(FROM));
      if (start < 0) return null;
      const down = (seen[low].t - seen[start].t) / 1000 / SHARE, left = seen.findLast(f => f.depth >= at(TO)).t;
      const pause = Math.max(0, (left - seen[low].t) / 1000 - TURNING * (down + Math.max(1, askedUp)));
      const fast = checksDown(tempo) && down < askedDown * DOWN_LEAST ? 'down' : checksPause(tempo) && pause < askedPause * PAUSE_LEAST ? 'pause' : null;
      return { down: tenth(down), pause: tenth(pause), ...(fast && { fast }) };
    },
  };
}

export const PACE_CUE = { down: 'Slower on the way down.', pause: 'Pause longer at the bottom.' };
export const PACE_SHOWN = { down: 'Slower down', pause: 'Pause longer' };

/** A whole set: the usual times, and how many reps were clearly too fast. Null when none could be timed. */
export function paceOf(reps) {
  const timed = reps.map(r => r.pace).filter(Boolean), count = part => timed.filter(p => p.fast === part).length;
  return timed.length ? { down: tenth(median(timed.map(p => p.down))), pause: tenth(median(timed.map(p => p.pause))), fast_down: count('down'), fast_pause: count('pause'), of: timed.length } : null;
}
export const isPace = p => !!p && ['down', 'pause', 'fast_down', 'fast_pause', 'of'].every(k => Number.isFinite(p[k]) && p[k] >= 0 && p[k] < 1000) && p.of > 0;

/** "About 1.4 s down, asked for 3. Too fast on 5 of 8 reps." */
export function paceText(tempo, pace) {
  if (!pace) return null;
  const parts = [checksDown(tempo) && `${pace.down} s down, asked for ${tempo[0]}`, checksPause(tempo) && `${pace.pause} s pause, asked for ${tempo[1]}`].filter(Boolean), fast = pace.fast_down + pace.fast_pause;
  return parts.length ? `About ${parts.join(', and ')}. ${fast ? `Too fast on ${fast} of ${pace.of} rep${pace.of === 1 ? '' : 's'}.` : 'Well paced.'}` : null;
}
/** What to work on in the next set, if it was more than a slip. */
export function paceFocus(pace) {
  if (!pace) return null;
  const part = pace.fast_down >= pace.fast_pause ? 'down' : 'pause', n = pace[`fast_${part}`];
  return n >= Math.max(2, pace.of / 3) ? PACE_CUE[part] : null;
}
