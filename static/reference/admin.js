/**
 * admin.js
 * Signing in as the admin, and the parts of the API only they can use. The server
 * checks the passphrase every time: hiding buttons here only keeps the app tidy.
 */
// Not "ms_", as those are saved in backups
const KEY = 'movementscreen_admin';

const passphrase = () => { try { return localStorage.getItem(KEY); } catch { return null; } };
export const isAdmin = () => !!passphrase();
export const signOut = () => localStorage.removeItem(KEY);

async function call(path, { method = 'GET', body, secret = passphrase() } = {}) {
  let response;
  try {
    response = await fetch(`/api/admin/${path}`, {
      method, headers: { Authorization: `Bearer ${secret}`, ...(body && { 'Content-Type': 'application/json' }) },
      cache: 'no-store', signal: AbortSignal.timeout(75000), ...(body && { body: JSON.stringify(body) }), // the free server can take a minute to wake
    });
  } catch { throw new Error('The server could not be reached. Try again in a minute.'); }
  const answer = response.status === 204 ? null : await response.json().catch(() => null);
  if (response.ok) return answer;
  throw new Error(typeof answer?.detail === 'string' ? answer.detail : `The server answered with an error (${response.status}).`);
}

/** Keeps the passphrase on this phone if the server accepts it. */
export async function signIn(given) {
  const secret = given.trim();
  if (!/^[\x20-\x7e]+$/.test(secret)) throw new Error("That passphrase isn't right."); // a header can't hold anything else
  await call('check', { secret });
  localStorage.setItem(KEY, secret);
}

export const listVersions = async exercise => (await call(`baselines/${exercise}`)).versions;
export const getVersion = (exercise, version) => call(`baselines/${exercise}/${version}`);
/** @returns {Promise<number>} its version. The same recording twice gives the same one */
export const saveDraft = async record => (await call('baselines', { method: 'POST', body: record })).version;
export const publish = (exercise, version) => call(`baselines/${exercise}/${version}/publish`, { method: 'POST' });
export const withdraw = exercise => call(`baselines/${exercise}/withdraw`, { method: 'POST' });
export const exportAll = () => call('export');

// Exercises waiting for approval
export const listDrafts = async () => (await call('drafts')).drafts;
export const getDraft = id => call(`drafts/${id}`);
/** @returns {Promise<Object>} the exercise as it was saved */
export const changeDraft = async exercise => (await call(`drafts/${exercise.id}`, { method: 'PUT', body: exercise })).exercise;
export const approveDraft = id => call(`drafts/${id}/approve`, { method: 'POST' });
export const rejectDraft = (id, note) => call(`drafts/${id}/reject`, { method: 'POST', body: { note } });
export const reopenDraft = id => call(`drafts/${id}/reopen`, { method: 'POST' });
