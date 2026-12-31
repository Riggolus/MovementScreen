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
export const RECOVERY_S = 60;
const LEAST_REST_S = 30, NEAR_MS = 1500;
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

const middle = values => { const s = [...values].sort((a, b) => a - b); return s.length ? s[s.length >> 1] : null; };

/**
 * One set and the rest after it. Times in ms.
 * @param {number} [next] - when the next set started
 * @returns {{read: number, average?: number, peak?: number, drop?: number, after?: number}|null} read is the
 *   share of the set with a trusted reading, in percent. drop is how far it fell in `after` seconds of rest
 */
export function heartOf(readings, start, end, next = Infinity) {
  if (!(end > start) || !readings.some(r => r[0] >= start - NEAR_MS && r[0] <= end + NEAR_MS)) return null;
  const good = readings.filter(isGood), within = (a, b) => good.filter(r => r[0] >= a && r[0] <= b).map(r => r[1]);
  let read = 0, of = 0;
  for (let t = start; t < end; t += 1000, of++) if (good.some(r => Math.abs(r[0] - t) <= NEAR_MS)) read++;
  const during = within(start, end), result = { read: Math.round(read / of * 100) };
  if (!during.length) return result;
  // The wrist is some seconds behind, so the highest often comes just after the set
  const peak = Math.max(...during, ...within(end, Math.min(end + 15000, next)));
  Object.assign(result, { average: Math.round(during.reduce((a, b) => a + b, 0) / during.length), peak: Math.round(peak) });
  const after = Math.min(RECOVERY_S, Math.floor((next - end) / 1000));
  const top = Math.max(-Infinity, ...within(end - 5000, Math.min(end + 15000, next))), later = middle(within(end + after * 1000 - 5000, Math.min(end + after * 1000 + 5000, next)));
  if (after >= LEAST_REST_S && top > 0 && later !== null) Object.assign(result, { drop: Math.round(top - later), after });
  return result;
}

/**
 * The record with heart rate added, or the same record if there was none.
 * @param {{start: number, end: number}[]} times - of each set in the record, in ms
 */
export function withHeart(record, times, readings) {
  if (!readings.length || !times.length) return record;
  const from = times[0].start, second = t => Math.round((t - from) / 100) / 10;
  const sets = record.sets.map((s, i) => {
    const { heart: _, ...rest } = s, t = times[i], found = t && heartOf(readings, t.start, t.end, times[i + 1]?.start);
    return found ? { ...rest, heart: { start: second(t.start), end: second(t.end), ...found } } : rest;
  });
  return sets.some(s => s.heart) ? { ...record, sets, heart: readings.map(r => [second(r[0]), Math.round(r[1]), r[2]]) } : record;
}

/** "Heart rate: average 128, peak 151. It fell 27 in the first 60 seconds of rest." */
export function heartText(h) {
  if (!h) return null;
  if (!h.average) return 'Heart rate: the watch got no clear reading in this set.';
  const rest = h.drop === undefined ? '' : h.drop > 0 ? ` It fell ${h.drop} in ${h.after} seconds of rest.` : ` It hadn't fallen after ${h.after} seconds of rest.`;
  return `Heart rate: average ${h.average}, peak ${h.peak}.${rest}${h.read < 80 ? ` Clear for only ${h.read}% of the set.` : ''}`;
}

// ── Reading a backup ──────────────────────────────────────
export function readSetHeart(h) {
  if (!Number.isFinite(h?.read)) return null;
  return Object.fromEntries(['start', 'end', 'read', 'average', 'peak', 'drop', 'after'].filter(k => Number.isFinite(h[k])).map(k => [k, h[k]]));
}
export const readReadings = list => (Array.isArray(list) ? list.filter(r => Array.isArray(r) && r.length === 3 && r.every(Number.isFinite)) : []);
