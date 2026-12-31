import test from 'node:test';
import assert from 'node:assert/strict';
import { saveFile } from '../../static/data/save_file.js';

function fakeFiles(saved) {
  let bytes = Buffer.alloc(0), pieces = 0;
  return {
    begin: async () => { bytes = Buffer.alloc(0); pieces = 0; },
    add: async ({ data }) => { bytes = Buffer.concat([bytes, Buffer.from(data, 'base64')]); pieces++; },
    save: async how => ({ saved, how }),
    text: () => bytes.toString('utf8'), pieces: () => pieces,
  };
}

test('the app gets every character, in more than one piece', async () => {
  const files = fakeFiles(true), text = ['{"name":"Zoë 🏋️"}', 'é🙂'.repeat(200000)];
  assert.match(await saveFile(text, 'application/json', 'a.json', { files }), /where you chose/);
  assert.equal(files.text(), text.join(''));
  assert.ok(files.pieces() > 2);
});

test('going back without choosing a place is not a save', async () => {
  assert.equal(await saveFile(['x'], 'text/csv', 'a.csv', { files: fakeFiles(false) }), null);
});

test('a failure is passed on', async () => {
  const files = { ...fakeFiles(true), save: async () => { throw new Error('full'); } };
  await assert.rejects(saveFile(['x'], 'text/csv', 'a.csv', { files }), /full/);
});
