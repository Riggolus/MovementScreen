import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { follow } from '../helpers/demo_people.js';

const all = new Map(JSON.parse(fs.readFileSync(new URL('../../backend/drafts/batch-01.json', import.meta.url), 'utf8')).drafts.map(d => [d.exercise.id, d.exercise])), get = id => all.get(id);
const coached = [...all.values()].filter(e => e.coaching === 'coached' && e.guide.demo.poses);

for (const side of ['left', 'right']) test(`someone who moves like the demo is counted and has nothing to correct: ${side}`, () => {
  assert.ok(coached.length > 80);
  for (const e of coached) for (const view of e.guide.views) {
    const r = follow(e, view, { side });
    assert.equal(r.stuck, null, `${e.id} ${view} can start`);
    assert.deepEqual(r.faults, {}, `${e.id} ${view}: ${r.said}`);
    if (e.dose.reps) assert.equal(r.count, 4, `${e.id} ${view}`); else assert.ok(r.held >= e.dose.seconds - 1, `${e.id} ${view} held ${r.held}`);
  }
});

const shift = (names, [x, y, z = 0]) => (j, { S, O }, k) => { for (const n of names) for (const name of n.startsWith('both ') ? ['LEFT', 'RIGHT'].map(s => `${s}_${n.slice(5)}`) : [n.replace('S_', `${S}_`).replace('O_', `${O}_`)]) { const p = j[name]; j[name] = [p[0] + x * k, p[1] + y * k, p[2] + z * k * Math.sign(p[2])]; } };
const TOP = ['both SHOULDER', 'both ELBOW', 'both WRIST', 'both EAR'];
/** [exercise, view, what goes wrong, the fault it should be] */
const MISTAKES = [
  ['sumo-squat', 'anterior', { change: shift(['both KNEE'], [0, 0, -20]) }, 'knees-in'], ['sumo-deadlift', 'anterior', { change: shift(['both KNEE'], [0, 0, -18]) }, 'knees-in'],
  ['reverse-lunge', 'anterior', { change: shift(['S_KNEE'], [0, 0, -14]) }, 'knee-in'], ['forward-lunge', 'lateral', { change: shift(TOP, [34, 12]) }, 'chest-down'], ['curtsy-lunge', 'anterior', { change: shift(['S_KNEE'], [0, 0, -14]) }, 'knee-in'],
  ['single-leg-sit-to-stand', 'anterior', { change: shift(['S_KNEE'], [0, 0, -15]) }, 'knee-in'], ['single-leg-balance', 'anterior', { change: shift(['O_HIP'], [0, 5]) }, 'hip-drop'], ['step-up', 'lateral', { change: shift(TOP, [34, 14]) }, 'chest-down'],
  ['hip-thrust', 'lateral', { change: shift(['both HIP'], [0, 8]) }, 'hips-short'], ['marching-bridge', 'lateral', { change: shift(['both HIP'], [0, 9]) }, 'hips-drop'], ['hamstring-walkout', 'lateral', { change: shift(['both HIP'], [0, 9]) }, 'hips-drop'],
  ['floor-press', 'lateral', { change: shift(['both WRIST'], [-18, 4]) }, 'wrists'], ['single-arm-press', 'anterior', { change: shift(TOP.slice(3), [0, 0]) }, null], ['bench-dip', 'lateral', { change: shift(['both SHOULDER', 'both HIP', 'both EAR'], [0, 14]) }, 'deep'],
  ['biceps-curl', 'lateral', { change: shift(['both ELBOW', 'both WRIST'], [20, -10]) }, 'elbows-forward'], ['lateral-raise', 'anterior', { change: shift(['LEFT_WRIST'], [0, 18]) }, 'left-behind'], ['triceps-extension', 'lateral', { change: shift(['both ELBOW'], [22, 14]) }, 'elbows-drift'],
  ['pull-up', 'lateral', { change: shift(['both HIP', 'both KNEE', 'both ANKLE'], [40, 0]) }, 'swinging'], ['donkey-kick', 'lateral', { change: shift(['S_ANKLE'], [-30, 40]) }, 'straight-leg'],
  ['knee-plank', 'lateral', { change: shift(['both HIP'], [0, 14]) }, 'hips-low'], ['shoulder-tap', 'lateral', { change: shift(['both HIP'], [0, 16]) }, 'hips-low'], ['scapular-push-up', 'lateral', { change: shift(['both ELBOW'], [-14, 0]) }, 'bent-arms'],
  ['inchworm', 'lateral', { change: shift(['both HIP'], [0, 18]) }, 'hips-low'], ['inchworm', 'lateral', { seconds: 4 }, 'too-fast'], ['hip-switch', 'anterior', { change: j => { for (const n of ['LEFT_SHOULDER', 'RIGHT_SHOULDER']) j[n] = [j[n][0], j[n][1], j[n][2] + 16]; } }, 'leaning'],
  ['wall-sit', 'lateral', { change: shift(TOP, [26, 4]) }, 'leaning'], ['deep-squat-hold', 'lateral', { change: shift(TOP, [24, 16]) }, 'chest-down'], ['bear-hold', 'lateral', { change: shift(['both HIP'], [0, -26]) }, 'hips-high'],
];
test('a mistake is noticed and named, with one thing to change', () => {
  const missed = [];
  for (const [id, view, how, fault] of MISTAKES) {
    const r = follow(get(id), view, how);
    if (!fault) { assert.deepEqual(r.faults, {}, id); continue; }
    if (!(r.faults[fault] >= 1)) { missed.push(`${id} ${view}: wanted ${fault}, got ${JSON.stringify(r.faults)} (${r.stuck ?? r.said.slice(0, 4)})`); continue; }
    assert.ok(r.said.some(s => s.includes(get(id).tracking.faults.find(f => f.id === fault).cue) || s === get(id).tracking.faults.find(f => f.id === fault).now), `${id} says it`);
  }
  assert.deepEqual(missed, []);
});

test('lifting a foot to step is not a rep by itself', () => {
  for (const id of ['reverse-lunge', 'forward-lunge', 'alternating-reverse-lunge', 'alternating-forward-lunge', 'curtsy-lunge']) for (const view of get(id).guide.views) {
    const { demo } = get(id).guide, steps = { ...get(id), guide: { ...get(id).guide, demo: { ...demo, seconds: 2, poses: [0, 1, 0, 1].map(i => demo.poses[i]), ...(Array.isArray(demo.wide) && { wide: [0, 1, 0, 1].map(i => demo.wide[i]) }) } } };
    assert.equal(follow(steps, view).count, 0, `${id} ${view}`);
  }
});
