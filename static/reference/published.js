/**
 * published.js
 * The baselines everyone's reps are compared with. The last ones are kept for
 * offline use. Without any, only the app's own limits apply.
 */
import { readApi } from '../server.js';
import { readReference } from './reference.js';

const FRESH_MS = 10 * 60 * 1000, WAIT_MS = 6000;
let byExercise = new Map(), loading = null, loadedAt = -Infinity;

/** Never fails. What was there before is kept when the server can't be reached. */
export function loadPublished({ force = false } = {}) {
  if (!force && (loading || Date.now() - loadedAt < FRESH_MS)) return loading ?? Promise.resolve();
  const mine = loading = (async () => {
    try {
      const response = await readApi('/api/baselines', { cache: 'no-store', signal: AbortSignal.timeout(WAIT_MS) });
      if (!response.ok) return;
      const { baselines } = await response.json();
      byExercise = new Map(baselines.map(b => readReference(b.record)).filter(Boolean).map(r => [r.exercise, r]));
      loadedAt = Date.now();
    } catch { /* offline, or a server without a database */ } finally { if (loading === mine) loading = null; }
  })();
  return mine;
}
export const publishedFor = exercise => byExercise.get(exercise) ?? null;
