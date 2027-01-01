import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { bodyWeight, canTime, fast, isOn, keepOf, readSpeed, speedChange, speedHtml, speedLines, speedOfSets } from '../../static/speed/speed.js';
import { prescribe } from '../../static/exercises/dose.js';
import { withFeel } from '../../static/exercises/effort.js';
import { lastSpeed, readWorkout, recordOf, workoutsHtml } from '../../static/exercises/history.js';

const DIR = new URL('../../static/exercises/library/', import.meta.url), read = f => JSON.parse(fs.readFileSync(new URL(f, DIR), 'utf8'));
const library = read('index.json').exercises.map(e => read(`${e.id}.json`)), goblet = library.find(e => e.id === 'goblet-squat');
const lifts = (...seconds) => seconds.map(s => (s ? { cm: 50, s } : null));
const done = (speed, set = 1) => ({ step: { exercise: goblet, set, view: 'lateral' }, result: { reps: speed.reps.map(() => ({ faults: [] })), faults: {}, speed }, report: { worked: true, checked: true, faults: [] } });
const store = values => { globalThis.localStorage = { getItem: k => values[k] ?? null, setItem: (k, v) => { values[k] = v; } }; };

test('only weighted squats seen from the side can be timed', () => assert.deepEqual(library.filter(canTime).map(e => e.id), ['goblet-squat']));

test('damaged settings count as off and not known', () => {
  for (const bad of ['{', '{}', '"goblet-squat"', 'null', '5']) { store({ ms_speed_on: bad, ms_body_weight: bad }); assert.equal(isOn(goblet), false); assert.equal(bodyWeight(), null); }
  store({ ms_speed_on: '["goblet-squat"]', ms_body_weight: '80' });
  assert.ok(isOn(goblet)); assert.equal(bodyWeight(), 80);
  delete globalThis.localStorage;
});

test('it says to stand up fast, and keeps the tempo on the way down', () => {
  assert.equal(fast(goblet).tracking.start_say, 'Go. Lower under control, then stand up fast. Keep your feet on the floor.');
  const say = tempo => fast(prescribe(goblet, { sets: 1, reps: 5, rest_s: 60, tempo })).tracking.start_say;
  assert.equal(say([3, 2, 1, 0]), 'Go. Each time, take three seconds to go down, hold for two seconds, then stand up fast. Keep your feet on the floor.');
  assert.match(say([3, 0, 1, 0]), /take three seconds to go down, then stand up fast\./);
  assert.deepEqual(fast(goblet).tracking.faults, goblet.tracking.faults);
});

test('power appears once the weight is known, with the body only when that is known too', () => {
  const sets = body => [{ exercise: goblet.id, set: 1, speed: keepOf({ reps: lifts(1, 1, 1, 1) }, body) }], load = s => withFeel({ sets: s }, goblet.id, { load: 20 }).sets;
  assert.deepEqual(speedOfSets(sets(null)), { speed: 0.5, load: null, weight: null, total: null });
  assert.match(speedHtml(sets(null)), /Add the weight below/);
  assert.deepEqual([speedOfSets(load(sets(null))).weight, speedOfSets(load(sets(null))).total], [100, null]); // 20 × 9.81 × 0.5
  assert.equal(speedOfSets(load(sets(80))).total, 445); // (20 + 80 × 0.88) × 9.81 × 0.5
  assert.match(speedHtml(load(sets(80))), /445<small> W<\/small>.*100 W of it on the weight/s);
});

test('slowing down is told for each set, and nothing is made of a small change', () => {
  const [a, b] = speedLines([{ set: 1, speed: { reps: lifts(1, 1, 1, 1) } }, { set: 2, speed: { reps: lifts(1, 1, 1.4, 1.4) } }]);
  assert.equal(a, 'Set 1: 0.50 m/s on average');
  assert.match(b, /29% slower than your fastest, a good point to stop$/);
  const at = (speed, load = 20) => ({ speed, load });
  assert.match(speedChange(at(0.52), at(0.5)), /About the same now/);
  assert.match(speedChange(at(0.6), at(0.5)), /20% faster now/);
  assert.match(speedChange(at(0.4), at(0.5)), /20% slower now/);
  for (const [x, y] of [[at(0.6), at(0.5, 24)], [at(0.6, null), at(0.5)], [at(0.6), null]]) assert.equal(speedChange(x, y), null);
});

test('it is saved with each set, survives a backup, and shows in Progress', () => {
  const record = withFeel(recordOf('Goblet squat', [done({ reps: lifts(1, null, 1, 1, 1), advised: 4 }), done({ reps: [], problem: 'unseen' }, 2)]), goblet.id, { load: 20, effort: null });
  assert.equal(record.sets[0].speed.reps[1], null); assert.equal(record.sets[1].speed, undefined);
  assert.deepEqual(readWorkout(JSON.parse(JSON.stringify(record))), record);
  const html = workoutsHtml([{ ...record, id: 2 }, { ...record, id: 1 }]);
  assert.match(html, /Speed in set 1: 0\.50 m\/s/); assert.match(html, /Power: about 100 W to move the weight/); assert.match(html, /About the same now/);
  assert.equal(lastSpeed([{ sets: [] }, record], goblet.id).weight, 100);
  for (const bad of [{ reps: '<b>' }, { reps: [{ cm: '5', s: 1 }] }, { reps: [null] }, { reps: [{ cm: -1, s: 1 }] }, 7]) assert.equal(readSpeed(bad), null);
  assert.deepEqual(readSpeed({ reps: [{ cm: 50, s: 1, x: '<b>' }], body: '<b>', advised: '<b>' }), { reps: [{ cm: 50, s: 1 }] });
});
