import test from 'node:test';
import assert from 'node:assert/strict';
import { askAdmin, readApi } from '../../static/server.js';

const server = 'https://server.test';
function fakeStore() {
  const kept = new Map();
  return { open: async () => ({ match: async url => kept.get(url)?.clone(), put: async (url, r) => { kept.set(url, r); } }) };
}
/** Runs with fetch replaced. `answer` may throw, as when offline. */
async function withFetch(answer, job) {
  const real = globalThis.fetch, asked = [];
  globalThis.fetch = async (url, options) => { asked.push(url); return answer(url, options); };
  try { await job(asked); } finally { globalThis.fetch = real; }
}
const offline = () => { throw new TypeError('offline'); };

test('the website asks its own address', () => withFetch(() => Response.json({}), async asked => {
  await readApi('/api/exercises', {}, { app: false, server });
  assert.deepEqual(asked, ['/api/exercises']);
}));

test('the app asks the server, and uses the last answer offline', async () => {
  const how = { app: true, server, store: fakeStore() };
  await withFetch(() => Response.json({ n: 1 }), async asked => {
    assert.deepEqual(await (await readApi('/api/exercises', {}, how)).json(), { n: 1 });
    assert.deepEqual(asked, [`${server}/api/exercises`]);
  });
  await withFetch(offline, async () => {
    assert.deepEqual(await (await readApi('/api/exercises', {}, how)).json(), { n: 1 });
    await assert.rejects(readApi('/api/baselines', {}, how));
  });
  // An error isn't an answer either
  await withFetch(() => new Response('', { status: 503 }), async () => assert.deepEqual(await (await readApi('/api/exercises', {}, how)).json(), { n: 1 }));
  await withFetch(() => Response.json({ n: 2 }), async () => assert.deepEqual(await (await readApi('/api/exercises', {}, how)).json(), { n: 2 }));
});

test('a version already kept is not downloaded again', async () => {
  const how = { app: true, server, store: fakeStore() };
  await withFetch(() => Response.json({}), async asked => {
    await readApi('/api/exercises/squat?v=1', {}, how);
    await readApi('/api/exercises/squat?v=1', {}, how);
    await readApi('/api/exercises/squat?v=2', {}, how);
    assert.equal(asked.length, 2);
  });
});

test('without an address the app asks nobody', () => withFetch(() => Response.json({}), async asked => {
  await assert.rejects(readApi('/api/exercises', {}, { app: true, server: '' }));
  await assert.rejects(askAdmin('/api/admin/check', { method: 'GET' }, { app: true, server: '' }));
  assert.equal(asked.length, 0);
}));

test('admin requests in the app go through Android', async () => {
  let sent;
  const http = { request: async options => { sent = options; return { status: 201, data: { version: 3 } }; } };
  const headers = { Authorization: 'Bearer x', 'Content-Type': 'application/json' };
  assert.deepEqual(await askAdmin('/api/admin/baselines', { method: 'POST', headers, body: { a: 1 }, wait: 9 }, { app: true, server, http }), { ok: true, status: 201, answer: { version: 3 } });
  assert.deepEqual(sent, { url: `${server}/api/admin/baselines`, method: 'POST', headers, connectTimeout: 9, readTimeout: 9, disableRedirects: true, data: { a: 1 } });
  http.request = async () => ({ status: 401, data: { detail: 'no' } });
  assert.equal((await askAdmin('/api/admin/check', { method: 'GET', headers, wait: 9 }, { app: true, server, http })).ok, false);
});
