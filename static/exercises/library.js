/**
 * library.js
 * Finds and downloads exercises, from the database or else from the app's own files.
 * The address holds the version, so sw.js can keep a download for offline use and a
 * new version replaces it.
 */
import { readApi } from '../server.js';
import { FORMAT, isId, problemsIn } from './schema.js';

const API = '/api/exercises', ROOT = '/static/exercises/library';
const WAIT_MS = 6000;
const loaded = new Map();

async function getJson(url, options) {
  const response = await (url.startsWith(API) ? readApi : fetch)(url, options);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return response.json();
}

/** Every exercise on offer: [{ id, version, name, summary, coaching, in_plans? }], where in_plans is false for ones only to do by themselves */
export async function listExercises() {
  const { exercises } = await getJson(API, { signal: AbortSignal.timeout(WAIT_MS) }).catch(() => getJson(`${ROOT}/index.json`));
  return exercises.filter(e => isId(e.id) && Number.isInteger(e.version));
}

/** Download one exercise, or open the saved copy. Errors have a message for the user. */
export async function getExercise({ id, version }) {
  const key = `${id}@${version}`;
  if (loaded.has(key)) return loaded.get(key);
  let exercise;
  try { exercise = await getJson(`${API}/${id}?v=${version}`, { signal: AbortSignal.timeout(WAIT_MS) }).catch(() => getJson(`${ROOT}/${id}.json?v=${version}`)); } catch {
    throw new Error('This exercise could not be downloaded. Connect to the internet and try again.');
  }
  if (exercise?.format > FORMAT) throw new Error('This exercise needs a newer version of the app.');
  const problems = problemsIn(exercise);
  if (exercise?.id !== id || exercise?.version !== version) problems.push('it is not the one that was asked for');
  if (problems.length) {
    console.warn(`Exercise ${key} was refused:`, problems);
    throw new Error("This exercise can't be used in this version of the app.");
  }
  loaded.set(key, exercise);
  return exercise;
}
