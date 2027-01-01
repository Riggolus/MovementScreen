import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { exerciseScene } from '../../static/demos/scenes.js';
import { CHOICES, angleOf, drawAthlete, isFront, jointOf, readLook } from '../../static/demos/athlete.js';
import { DRAW } from '../../static/demos/loader.js';
import { weekOf, weekStart } from '../../static/home/today_view.js';

const json = path => JSON.parse(readFileSync(new URL(`../../${path}`, import.meta.url)));
const guides = [
  ...readdirSync(new URL('../../static/exercises/library/', import.meta.url)).filter(f => f !== 'index.json').map(f => [f, json(`static/exercises/library/${f}`)]).map(([f, e]) => [f, e.guide ?? e]),
  ...json('backend/drafts/batch-01.json').drafts.map(d => [d.exercise.id, d.exercise.guide]),
];
const broken = /NaN|undefined|null|Infinity/;

test('every exercise and draft can be drawn, from every view it has', () => {
  assert.ok(guides.length > 130);
  for (const [name, { demo, views }] of guides) for (const view of views ?? [null]) {
    const scene = exerciseScene(demo, { view, side: 'left' });
    for (let i = 0; i < 12; i++) assert.doesNotMatch(scene.draw(i / 12 * scene.duration), broken, `${name} ${view}`);
  }
});

test('every choice of athlete can be drawn from the front and the side', () => {
  const front = exerciseScene(json('static/exercises/library/goblet-squat.json').guide.demo, { view: 'anterior' }).pose(0), side = exerciseScene(json('static/exercises/library/goblet-squat.json').guide.demo, { view: 'lateral' }).pose(0);
  assert.ok(isFront(front) && !isFront(side));
  for (const [key, { options }] of Object.entries(CHOICES)) for (const name of Object.keys(options)) for (const pose of [front, side]) {
    assert.doesNotMatch(drawAthlete(pose, null, readLook({ [key]: name })), broken, `${key} ${name}`);
  }
});

test('an unknown or damaged saved athlete falls back to the usual one', () => {
  const usual = readLook(null);
  assert.deepEqual(readLook({ skin: 'constructor', hair: 'mohawk', extra: '<b>' }), usual);
  assert.equal(readLook({ hair: 'curls', top: 'no' }).hair, 'curls');
  assert.equal(readLook({ hair: 'curls', top: 'no' }).top, usual.top);
});

test('the squat follows the knee from the side, and nothing from the front', () => {
  const { demo } = json('static/exercises/library/goblet-squat.json').guide;
  const turn = jointOf(exerciseScene(demo, { view: 'lateral' }));
  assert.equal(turn.joint, 'knee');
  assert.ok(Math.max(...turn.angles) > 160 && Math.min(...turn.angles) < 110);
  assert.equal(jointOf(exerciseScene(demo, { view: 'anterior' })), null);
});

test('a straight leg is 180 degrees and a right angle is 90', () => {
  const pose = knee => ({ nearLeg: [[0, -80], [0, -40], knee, [9, 0]] });
  assert.equal(Math.round(angleOf(pose([0, 0]), 'knee')), 180);
  assert.equal(Math.round(angleOf(pose([40, -40]), 'knee')), 90);
});

test('the loaders draw at every stage', () => {
  for (let t = 0; t < 2; t += 0.1) assert.doesNotMatch(DRAW.swing(t), broken);
  for (let on = 0; on <= 4; on += 0.5) for (const up of [0, 0.5, 1]) assert.doesNotMatch(DRAW.plates(on, up), broken);
});

test('the week starts on Monday and counts each day once', () => {
  const now = new Date(2026, 11, 30, 12), day = d => new Date(2026, 11, d, 9).toISOString(); // a Wednesday
  assert.equal(weekStart(now).getDate(), 28);
  assert.equal(weekStart(new Date(2027, 0, 3, 23)).getDate(), 28); // Sunday is the end of the same week
  const sets = [{ unit: 'reps', done: 10, good: 8 }, { unit: 'seconds', done: 30 }, { unit: 'reps', done: 5 }];
  const week = weekOf([{ name: 'A', recorded_at: day(29), sets }, { name: 'B', recorded_at: day(29), sets: [] }, { name: 'C', recorded_at: day(27), sets: [] }], now);
  assert.equal(week.count, 2);
  assert.deepEqual([...week.days], [1]);
  assert.deepEqual(week.form, { good: 8, of: 10, name: 'A' });
  assert.equal(weekOf([], now).form, null);
});

test('every choice has a tab, and athletes saved before the newer choices keep their look', () => {
  for (const [key, { part }] of Object.entries(CHOICES)) assert.ok(['Body', 'Head', 'Clothes'].includes(part), key);
  const look = readLook({ hair: 'bun' }), first = key => Object.keys(CHOICES[key].options)[0];
  for (const key of ['beard', 'extra', 'sleeves', 'legs', 'shoes']) assert.equal(look[key], first(key), key);
});
