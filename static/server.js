/**
 * server.js
 * Where the API is. The website shares its address with the server. The installed app
 * carries its own files, so it needs the server's full address.
 */
/** The server's web address, without a slash at the end. Only the installed app uses it. */
export const SERVER = 'https://movementscreen.onrender.com';

const native = globalThis.Capacitor;
export const inApp = !!native?.isNativePlatform?.();
const KEPT = 'movementscreen-api';
const isVersioned = path => /[?&]v=/.test(path); // never changes, so the copy is as good

/**
 * Reads a public part of the API. On the website sw.js keeps copies for offline use. That
 * doesn't run in the installed app, so they are kept here.
 * @returns {Promise<Response>} rejects when there is neither an answer nor a copy
 */
export async function readApi(path, options, { app = inApp, server = SERVER, store = globalThis.caches } = {}) {
  if (!app) return fetch(path, options);
  if (!server) throw new Error('The address of the server is not set.');
  const url = server + path, cache = await store?.open(KEPT).catch(() => null);
  const kept = await cache?.match(url);
  if (kept && isVersioned(path)) return kept;
  try {
    const response = await fetch(url, options);
    if (!response.ok) throw new Error(`${path}: ${response.status}`);
    await cache?.put(url, response.clone()).catch(() => {});
    return response;
  } catch (err) {
    if (kept) return kept;
    throw err;
  }
}

/**
 * Asks an admin part of the API. The server refuses these from other sites' pages, which is
 * what the installed app looks like, so there the request goes through Android instead.
 * @returns {Promise<{ok: boolean, status: number, answer: any}>}
 */
export async function askAdmin(path, { method, headers, body, wait }, { app = inApp, server = SERVER, http = native?.Plugins?.CapacitorHttp } = {}) {
  if (app) {
    if (!server) throw new Error('The address of the server is not set.');
    const { status, data } = await http.request({ url: server + path, method, headers, connectTimeout: wait, readTimeout: wait, disableRedirects: true, ...(body && { data: body }) });
    return { ok: status >= 200 && status < 300, status, answer: data || null };
  }
  const response = await fetch(path, { method, headers, cache: 'no-store', signal: AbortSignal.timeout(wait), ...(body && { body: JSON.stringify(body) }) });
  return { ok: response.ok, status: response.status, answer: response.status === 204 ? null : await response.json().catch(() => null) };
}
