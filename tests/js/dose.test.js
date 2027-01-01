import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { canChange, chosenDose, isSquat, isTempo, prescribe, readDose, takesTempo, tempoText } from '../../static/exercises/dose.js';
import { createWorkout, minutesOf } from '../../static/exercises/workout.js';
import { comparison, readWorkout, recordOf, workoutsHtml } from '../../static/exercises/history.js';
import { makePlan, workoutItems } from '../../static/plans/plan.js';
import { historyOf } from '../../static/plans/request.js';
import { DEFAULT_THRESHOLDS as limits } from '../../static/analysis/thresholds.js';
import { squatFront } from '../helpers/people.js';

const DIR = new URL('../../static/exercises/library/', import.meta.url), read = f => JSON.parse(fs.readFileSync(new URL(f, DIR), 'utf8'));
const library = read('index.json').exercises.map(e => read(`${e.id}.json`)), get = id => library.find(e => e.id === id);
const squat = get('squat'), goblet = get('goblet-squat'), swing = get('kettlebell-swing');

/** Squats of 2.6 s, or `hold` ms longer at the bottom, until the workout is over. */
function squats(exercise, { hold = 0, stopAt = Infinity } = {}) {
  const workout = createWorkout([{ exercise, views: Array(exercise.dose.sets).fill('anterior') }], limits), said = [], messages = [];
  let from = null;
  for (let t = 0; t < 300000; t += 33) {
    const at = from === null ? 0 : (t - from) % (2600 + hold), k = at < 1300 ? at / 1300 : at < 1300 + hold ? 1 : 1 - (at - 1300 - hold) / 1300;
    const s = workout.tick(squatFront(from === null || t - from > stopAt ? 0 : (1 - Math.cos(k * Math.PI)) / 2), t, 1);
    if (s.say) said.push(s.say);
    if (s.mode === 'work') messages.push(s.message);
    if (s.mode === 'work' && s.started && from === null) from = t + 100;
    if (s.mode === 'rest') from = null;
    if (s.mode === 'done') break;
  }
  return { workout, said, messages };
}

test('everything with reps can be changed, and only squats and hinges on both feet take a tempo', () => {
  assert.deepEqual(library.filter(canChange).map(e => e.id), library.filter(e => e.tracking?.reps || e.id === 'kettlebell-swing').map(e => e.id));
  assert.deepEqual(library.filter(takesTempo).map(e => e.id).sort(), ['goblet-squat', 'hip-hinge', 'romanian-deadlift', 'squat']);
  assert.deepEqual(library.filter(takesTempo).map(e => e.id).sort(), ['goblet-squat', 'hip-hinge', 'romanian-deadlift', 'squat']);
});

test('a damaged choice is ignored', () => {
  const good = { sets: 3, reps: 5, rest_s: 90, tempo: [3, 2, 1, 0] };
  assert.deepEqual(readDose(squat, good), good);
  assert.deepEqual(readDose(swing, { sets: 3, reps: 15, rest_s: 90, tempo: [3, 2, 1, 0] }), { sets: 3, reps: 15, rest_s: 90 });
  for (const bad of [null, [], {}, { ...good, sets: 0 }, { ...good, sets: 99 }, { ...good, reps: 2.5 }, { ...good, reps: '5' }, { ...good, rest_s: 1e9 }, { sets: 1, rest_s: 30 }]) assert.equal(readDose(squat, bad), null);
  for (const bad of ['3-1', [3, 1, 1], [0, 2, 0, 0], [-1, 0, 1, 0], [3, '<b>', 1, 0]]) { assert.ok(!isTempo(bad)); assert.equal(readDose(squat, { ...good, tempo: bad }).tempo, undefined); }
  assert.equal(readDose(get('plank'), good), null);
  globalThis.localStorage = { getItem: () => JSON.stringify({ squat: good, 'goblet-squat': { sets: 99 } }) };
  assert.deepEqual([chosenDose(squat), chosenDose(goblet), chosenDose(swing)], [good, null, null]);
  delete globalThis.localStorage;
});

test('without a choice the squat is exactly as it was', () => {
  assert.deepEqual(prescribe(squat, squat.dose), squat);
  assert.deepEqual(prescribe(goblet, goblet.dose), goblet);
});

test('a tempo is said at the start of each set, and slow reps still count', () => {
  const slow = prescribe(goblet, { sets: 2, reps: 3, rest_s: 15, tempo: [3, 2, 1, 0] }), { workout, said } = squats(slow, { hold: 2000 });
  assert.equal(said.filter(s => /take three seconds to go down, hold for two seconds, then come up/.test(s)).length, 2);
  assert.deepEqual(workout.done.map(d => d.result.reps.length), [3, 3]);
  assert.equal(tempoText([3, 0, 1, 0]), '3 s down, 1 s up');
  assert.ok(minutesOf([{ exercise: prescribe(squat, { sets: 6, reps: 20, rest_s: 60, tempo: [3, 2, 1, 0] }) }]) > minutesOf([{ exercise: prescribe(squat, { sets: 6, reps: 20, rest_s: 60 }) }]));
});

test('squats by time count as many as they do, and a rep that has begun may finish', () => {
  const { workout, said, messages } = squats(prescribe(squat, { sets: 1, seconds: 20, rest_s: 60 })), [{ result, report }] = workout.done;
  assert.ok(result.reps.length === 7 || result.reps.length === 8, `${result.reps.length}`);
  assert.match(report.did, /^\d reps in 20 seconds$/);
  assert.ok(messages.some(m => /^0:1\d, 3 reps$/.test(m)) && said.includes('Ten seconds left.') && !said.some(s => /One more/.test(s)));
  assert.equal(squats(prescribe(squat, { sets: 1, seconds: 20, rest_s: 60 }), { stopAt: 5000 }).workout.done[0].result.reps.length, 2, 'it ends on time when they stop');
});

test('swings by reps wait for them to say the set is done', () => {
  const workout = createWorkout([{ exercise: prescribe(swing, { sets: 2, reps: 15, rest_s: 15 }) }], limits);
  let t = 0;
  const run = s => { let last; for (const end = t + s * 1000; t < end; t += 100) last = workout.tick(null, t); return last; };
  assert.equal(run(60).message, '15 reps');
  assert.ok(workout.selfCounted);
  workout.setDone();
  assert.equal(run(1).mode, 'rest');
  assert.ok(!workout.selfCounted);
  workout.setDone(); // does nothing while resting
  assert.equal(run(20).mode, 'work');
  workout.end(); // Finish instead of Set done
  assert.deepEqual(workout.done.map(d => [d.result.count, d.report.did, d.report.checked]), [[15, '15 of 15 reps', false], [15, '15 of 15 reps', false]]);
  const barely = createWorkout([{ exercise: prescribe(swing, { sets: 1, reps: 15, rest_s: 15 }) }], limits);
  barely.tick(null, 0); barely.tick(null, 1000); barely.end();
  assert.equal(recordOf('Swing', barely.done), null, 'leaving at once is not a set');
});

test('what was done is saved, compared fairly, and comes back from a backup', () => {
  const done = dose => recordOf('Squat', squats(prescribe(squat, dose)).workout.done), timed = done({ sets: 1, seconds: 20, rest_s: 60 }), counted = done({ sets: 1, reps: 4, rest_s: 60, tempo: [3, 0, 1, 0] });
  assert.deepEqual([timed.sets[0].unit, timed.sets[0].timed, timed.sets[0].target], ['reps', 20, timed.sets[0].done]);
  assert.deepEqual([counted.sets[0].tempo, counted.sets[0].timed, counted.sets[0].target], [[3, 0, 1, 0], undefined, 4]);
  for (const r of [timed, counted]) assert.deepEqual(readWorkout(JSON.parse(JSON.stringify(r))), r);
  assert.equal(readWorkout({ ...counted, sets: [{ ...counted.sets[0], tempo: ['<b>'] }] }).sets[0].tempo, undefined);
  assert.equal(comparison(timed, [counted], 'squat'), null);
  assert.match(comparison(timed, [timed], 'squat'), /in 20-second sets/);
  assert.match(workoutsHtml([{ ...counted, id: 1 }]), /Tempo: 3 s down, 1 s up/);
  assert.deepEqual(historyOf([timed], library), [], 'no target, so it neither earns nor loses a step');
  assert.equal(historyOf([counted], library)[0].recent[0].target, 4);
});

test('a plan sets the tempo from the goal, and first from what the screen found', () => {
  const base = { format: 1, findings: [], pain: [], health_ok: true, goals: ['strength'], minutes: 25, days_per_week: 3, equipment: ['mat'], level: 1, history: [] };
  const squatIn = change => { const plan = makePlan({ ...base, ...change }, library); return { plan, item: plan.items.find(i => ['squat', 'goblet-squat'].includes(i.exercise)) }; };
  assert.deepEqual(squatIn({}).item.tempo, [3, 0, 1, 0]);
  const knees = squatIn({ equipment: ['mat', 'kettlebell'], level: 2, findings: [{ code: 'forward_trunk_lean', side: null, severity: 'moderate', confidence: 'high', seen_in: ['squat'], age_days: 1 }] });
  assert.deepEqual(knees.item.tempo, [3, 2, 1, 0]);
  const items = workoutItems(knees.plan, library);
  assert.ok(items.every(i => !i.exercise.dose.tempo || isSquat(i.exercise)));
  assert.match(items.find(i => i.exercise.id === knees.item.exercise).exercise.tracking.start_say, /three seconds/);
});
