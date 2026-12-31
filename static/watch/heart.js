/**
 * heart.js
 * Heart rate from the user's watch, in the installed Android app: the readings, and
 * what they say about each set. The watch app is android/watch, and WatchPlugin.java
 * passes its messages on. On the website there is no watch.
 *
 * A reading is [time in ms, beats a minute, accuracy], once a second. Accuracy is
 * Android's: 0 or less means the watch doesn't trust it. Those are kept too, to see how
 * well a watch copes with gripping a weight, but never shown or counted.
 */
const LIVE_MS = 5000, KEEP_MS = 4 * 60 * 60 * 1000;
const NEAR_MS = 1500, SMOOTH_MS = 2500;
/**
 * The watch shows an effort late: in real sets the highest came 5 to 40 seconds after
 * the end. So the peak is looked for after the set, and the fall is counted from the peak.
 */
const PEAK_MS = 45000, FALL_MS = 30000;
/** How long after the last set readings are still needed. */
export const AFTER_LAST_MS = PEAK_MS + FALL_MS + SMOOTH_MS;
const isGood = ([, bpm, accuracy]) => accuracy > 0 && bpm >= 30 && bpm <= 240;

/** @param {{addListener: Function}|null} plugin */
export function createHeart(plugin, clock = Date.now) {
  let readings = [], ahead = Infinity, heardAt = -Infinity;
  const listeners = new Set();
  plugin?.addListener('heart', ({ now, s }) => {
    if (!Number.isFinite(now) || !Array.isArray(s)) return;
    // Their clocks can differ. The message that took least time shows by how much
    ahead = Math.min(ahead, clock() - now);
    heardAt = clock();
    const have = new Set(readings.slice(-3700).map(r => r[0])); // it sends again what may not have arrived
    readings.push(...s.filter(r => Array.isArray(r) && r.length === 3 && r.every(Number.isFinite) && !have.has(r[0])));
    readings.sort((a, b) => a[0] - b[0]);
    while (readings.length && readings[0][0] < now - KEEP_MS) readings.shift();
    listeners.forEach(f => f());
  });
  const phoneTime = r => [r[0] + ahead, r[1], r[2]];
  return {
    available: !!plugin,
    get connected() { return clock() - heardAt < LIVE_MS; },
    /** Beats a minute now, or null. */
    get now() { const r = readings.at(-1) && phoneTime(readings.at(-1)); return r && isGood(r) && clock() - r[0] < LIVE_MS ? Math.round(r[1]) : null; },
    since: from => readings.map(phoneTime).filter(r => r[0] >= from),
    /** Calls back on each message. Returns how to stop. */
    listen(f) { listeners.add(f); return () => listeners.delete(f); },
  };
}
export const heart = createHeart(globalThis.Capacitor?.isNativePlatform?.() ? globalThis.Capacitor.Plugins.Watch : null);

/**
 * One set and the rest after it. Times in ms.
 * @param {number} [next] - when the next set started
 * @returns {{read: number, peak?: number, late?: number, drop?: number}|null} read is the share of the set
 *   with a trusted reading, in percent. late is how many seconds after the set the peak came, and drop
 *   how far it fell in the 30 seconds after that, if they were still resting
 */
export function heartOf(readings, start, end, next = Infinity) {
  if (!(end > start) || !readings.some(r => r[0] >= start - NEAR_MS && r[0] <= end + NEAR_MS)) return null;
  const good = readings.filter(isGood);
  let read = 0, of = 0;
  for (let t = start; t < end; t += 1000, of++) if (good.some(r => Math.abs(r[0] - t) <= NEAR_MS)) read++;
  const result = { read: Math.round(read / of * 100) };
  /** Averaged over a few seconds, so one odd reading doesn't decide. */
  const around = t => { const near = good.filter(r => Math.abs(r[0] - t) <= SMOOTH_MS && r[0] < next); return near.length > 1 ? near.reduce((n, r) => n + r[1], 0) / near.length : null; };
  let peak = null;
  for (const [t] of good) {
    if (t < Math.max(start, end - 10000) || t > Math.min(end + PEAK_MS, next)) continue;
    const bpm = around(t);
    if (bpm !== null && !(peak?.bpm >= bpm)) peak = { t, bpm };
  }
  if (!peak) return result;
  Object.assign(result, { peak: Math.round(peak.bpm), late: Math.max(0, Math.round((peak.t - end) / 1000)) });
  const later = peak.t + FALL_MS <= next ? around(peak.t + FALL_MS) : null;
  if (later !== null) result.drop = Math.round(peak.bpm - later);
  return result;
}

/**
 * The record with heart rate added, or the same record if there was none.
 * @param {{start: number, end: number}[]} times - of each set in the record, in ms
 */
export function withHeart(record, times, readings) {
  if (!readings.length || !times.length) return record;
  const from = times[0].start, second = t => Math.round((t - from) / 100) / 10;
  return {
    ...record, heart: readings.map(r => [second(r[0]), Math.round(r[1]), r[2]]),
    sets: record.sets.map((s, i) => (times[i] ? { ...s, heart: { start: second(times[i].start), end: second(times[i].end) } } : s)),
  };
}

/** What the readings say about each set of a saved workout, worked out when shown. */
export function heartsOf({ heart, sets }) {
  const readings = (heart ?? []).map(([s, ...rest]) => [s * 1000, ...rest]);
  return sets.map((s, i) => (s.heart ? heartOf(readings, s.heart.start * 1000, s.heart.end * 1000, sets[i + 1]?.heart ? sets[i + 1].heart.start * 1000 : Infinity) : null));
}

/** "Heart rate: peak 126, 17 seconds after the set. It fell 12 in the next 30 seconds." */
export function heartText(h) {
  if (!h) return null;
  if (!h.peak) return 'Heart rate: the watch got no clear reading for this set.';
  const rest = h.drop === undefined ? '' : h.drop > 0 ? ` It fell ${h.drop} in the next 30 seconds.` : " It hadn't fallen 30 seconds later.";
  return `Heart rate: peak ${h.peak}, ${h.late ? `${h.late} second${h.late === 1 ? '' : 's'} after the set` : 'during the set'}.${rest}${h.read < 80 ? ` Clear for only ${h.read}% of the set.` : ''}`;
}

// ── Reading a backup ──────────────────────────────────────
export const readSetHeart = h => (Number.isFinite(h?.start) && h.end > h.start ? { start: h.start, end: h.end } : null);
export const readReadings = list => (Array.isArray(list) ? list.filter(r => Array.isArray(r) && r.length === 3 && r.every(Number.isFinite)) : []);
