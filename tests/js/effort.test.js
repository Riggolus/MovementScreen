import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { asksEffort, asksWeight, lastLoad, withFeel } from '../../static/exercises/effort.js';
import { convert, fromKg, getUnit, loadText, toKg } from '../../static/exercises/units.js';
import { comparison, readWorkout, totalsOf, workoutsHtml } from '../../static/exercises/history.js';

const load = id => JSON.parse(fs.readFileSync(new URL(`../../static/exercises/library/${id}.json`, import.meta.url), 'utf8'));
const set = (exercise, n, more = {}) => ({ exercise, version: 1, name: exercise, set: n, side: null, view: null, unit: 'reps', target: 8, done: 8, checked: true, good: 7, faults: [], ...more });
const record = (day, ...sets) => ({ recorded_at: `2026-01-0${day}T10:00:00.000Z`, name: 'Test', sets });

test('asks only where it makes sense', () => {
  assert.deepEqual(['goblet-squat', 'romanian-deadlift', 'squat', 'band-row', 'march'].map(id => [asksWeight(load(id)), asksEffort(load(id))]), [[true, true], [true, true], [false, true], [false, true], [false, false]]);
});

test('kept on every set of that exercise, and can be taken away', () => {
  const before = record(1, set('a', 1), set('a', 2), set('b', 1)), r = withFeel(before, 'a', { load: 22.5, effort: 3 });
  assert.deepEqual(r.sets.map(s => [s.load, s.effort]), [[22.5, 3], [22.5, 3], [undefined, undefined]]);
  assert.deepEqual(withFeel(r, 'a', { load: null, effort: null }), before);
  assert.deepEqual([totalsOf(r, 'a').load, totalsOf(r, 'a').effort, totalsOf(r, 'b').load], [22.5, 3, null]);
  assert.equal(lastLoad([record(3, set('a', 1)), r], 'a'), 22.5);
  assert.equal(lastLoad([r], 'b'), null);
});

test('shown next to last time', () => {
  const old = withFeel(record(1, set('a', 1)), 'a', { load: 20, effort: 4 }), now = withFeel(record(2, set('a', 1)), 'a', { load: 22.5, effort: 2 });
  assert.equal(comparison(now, [old], 'a'), 'Last time: 8 reps with 20 kg, 7 with good form, felt all out. Now: 8 reps with 22.5 kg, 7 with good form, felt medium.');
  assert.equal(comparison(record(2, set('a', 1)), [record(1, set('a', 1))], 'a'), 'Last time: 8 reps, 7 with good form. Now: 8 reps, 7 with good form.');
  assert.match(workoutsHtml([now]), /8 reps with 22\.5 kg, 7 of 8 with good form, felt medium/);
});

test('a backup keeps good values and drops damaged ones', () => {
  const good = withFeel(record(1, set('a', 1)), 'a', { load: 20, effort: 4 });
  assert.deepEqual(readWorkout(JSON.parse(JSON.stringify(good))), good);
  for (const bad of [{ load: '<b>', effort: '3' }, { load: -5, effort: 5 }, { load: 1e9, effort: 2.5 }, { load: { a: 1 }, effort: null }]) assert.deepEqual(readWorkout(record(1, set('a', 1, bad))), record(1, set('a', 1)));
});

test('pounds are only for reading and typing', () => {
  for (const lb of [2.5, 5, 12, 22.5, 45, 97.5, 225, 1000]) { assert.equal(loadText(toKg(lb, 'lb'), 'lb'), `${lb} lb`); assert.equal(fromKg(toKg(lb, 'lb'), 'lb'), lb); }
  assert.deepEqual([loadText(20, 'kg'), loadText(20, 'lb'), loadText(22.5, 'kg')], ['20 kg', '44.1 lb', '22.5 kg']);
  assert.deepEqual([convert('45', 'lb', 'kg'), convert('', 'lb', 'kg'), convert('20', 'kg', 'lb')], ['20.4', '', '44.1']);
  assert.equal(getUnit(), 'kg');
});
