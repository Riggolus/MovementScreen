import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { canChange, isSquat, prescribe, takesTempo } from '../../static/exercises/dose.js';
import { createWorkout } from '../../static/exercises/workout.js';
import { asksWeight } from '../../static/exercises/effort.js';
import { problemsIn } from '../../static/exercises/schema.js';
import { canTime } from '../../static/speed/speed.js';
import { DEFAULT_THRESHOLDS as limits } from '../../static/analysis/thresholds.js';
import { squatSide } from '../helpers/people.js';

const read = p => JSON.parse(fs.readFileSync(new URL(`../../${p}`, import.meta.url), 'utf8'));
const all = new Map([...read('static/exercises/library/index.json').exercises.map(e => read(`static/exercises/library/${e.id}.json`)), ...read('backend/drafts/batch-01.json').drafts.map(d => d.exercise)].map(e => [e.id, e])), get = id => all.get(id);
const SOFT = ['hip-hinge', 'romanian-deadlift', 'good-morning', 'barbell-good-morning'], FLOOR = ['barbell-deadlift', 'kettlebell-deadlift', 'trap-bar-deadlift'], SUMO = ['sumo-deadlift', 'kettlebell-sumo-deadlift'];

/** One set from the side. @returns {{faults: Object, count: number, said: string[], pace: Object}} */
function set(exercise, body, { seconds = 2.6, hold = 0 } = {}) {
  const workout = createWorkout([{ exercise: { ...exercise, dose: { ...exercise.dose, sets: 1, reps: 5 } }, view: 'lateral' }], limits), said = [], half = seconds * 500;
  let from = null;
  for (let t = 0; t < 120000; t += 33) {
    const at = from === null ? 0 : (t - from) % (half * 2 + hold), k = at < half ? at / half : at < half + hold ? 1 : 1 - (at - half - hold) / half;
    const s = workout.tick(squatSide(from === null ? 0 : (1 - Math.cos(k * Math.PI)) / 2, body), t, 1);
    if (s.say) said.push(s.say);
    if (s.mode === 'work' && s.started && from === null) from = t + 100;
    if (s.mode === 'done' || from && t - from > half * 2 * 7 + hold * 7) break;
  }
  workout.end();
  const [done] = workout.done;
  return { faults: done?.result.faults ?? {}, count: done?.result.reps.length ?? 0, said, pace: done?.report.pace };
}
// Averages from the studies in docs/exercise-structure.md
const ROMANIAN = { knee: 180 - 34, lean: 65 }, TRADITIONAL = { knee: 180 - 85, lean: 58 }, POWERLIFTER = { knee: 180 - 55, lean: 60 }, DEEP = { knee: 180 - 105, lean: 55 }, SQUAT = { knee: 180 - 105, lean: 38 };

test('each family has one parent, and its members are judged like it', () => {
  const family = id => [...all.values()].filter(e => e.parent === id).map(e => e.id).sort();
  assert.deepEqual([family('hip-hinge'), family('barbell-deadlift')], [['barbell-good-morning', 'good-morning', 'romanian-deadlift', 'stiff-leg-deadlift'], ['kettlebell-deadlift', 'trap-bar-deadlift']]);
  for (const [root, ...rest] of [SOFT, FLOOR]) for (const id of rest) for (const key of ['reps', 'position', 'faults']) assert.deepEqual(get(id).tracking[key], get(root).tracking[key], `${id} ${key}`);
  for (const id of [...SUMO, 'hip-hinge', 'barbell-deadlift', 'kettlebell-swing', 'single-leg-deadlift', 'hip-thrust', 'glute-bridge']) assert.equal(get(id).parent, undefined, `${id} is a movement of its own`);
});

test('a soft-knee hinge and a traditional deadlift are told apart', () => {
  for (const id of SOFT) {
    assert.deepEqual([set(get(id), ROMANIAN).count, set(get(id), ROMANIAN).faults], [5, {}], id);
    assert.equal(set(get(id), TRADITIONAL).faults.squatting, 5, `${id} done with bent knees`);
  }
  for (const id of FLOOR) {
    for (const body of [TRADITIONAL, POWERLIFTER, DEEP]) { const r = set(get(id), body); assert.deepEqual([r.count, r.faults], [5, {}], `${id} ${JSON.stringify(body)}: ${r.said}`); }
    assert.deepEqual(set(get(id), ROMANIAN).faults, { 'straight-legs': 5 }, `${id} done like a Romanian`);
    assert.deepEqual(set(get(id), SQUAT).faults, { upright: 5 }, `${id} done like a squat`);
    assert.deepEqual(set(get(id), { knee: 55, lean: 40 }).faults, { squatting: 5 }, `${id} sitting right down is mentioned once`);
  }
});

test('hinges take a tempo from the person, and the camera times it', () => {
  for (const id of [...SOFT, ...FLOOR]) assert.ok(takesTempo(get(id)) && canChange(get(id)), id);
  for (const [id, body] of [['romanian-deadlift', ROMANIAN], ['barbell-deadlift', TRADITIONAL]]) {
    const slow = prescribe(get(id), { sets: 1, reps: 5, rest_s: 60, tempo: [3, 2, 1, 0] });
    assert.match(slow.tracking.start_say, /three seconds to go down/);
    assert.match(set(slow, body).pace, /Too fast on 5 of 5/, id);
    assert.match(set(slow, body, { seconds: 6, hold: 2000 }).pace, /Well paced/, id);
  }
});

test('only squats get a tempo from My plan or a speed switch, and wide deadlifts have checks of their own', () => {
  for (const id of [...SOFT, ...FLOOR, ...SUMO]) assert.ok(!isSquat(get(id)) && !canTime(get(id)), id);
  for (const id of SUMO) assert.ok(canChange(get(id)) && !takesTempo(get(id)) && get(id).coaching === 'coached' && get(id).guide.views.length === 2, id);
});

test('a stiff-leg deadlift is a Romanian with a tighter limit for the knees', () => {
  const stiff = get('stiff-leg-deadlift'), root = get('hip-hinge'), rest = e => e.tracking.faults.filter(f => f.id !== 'squatting');
  assert.deepEqual([stiff.tracking.reps, stiff.tracking.position, rest(stiff)], [root.tracking.reps, root.tracking.position, rest(root)]);
  assert.deepEqual(set(stiff, { knee: 168, lean: 68 }).faults, {});
  assert.deepEqual(set(stiff, { knee: 140, lean: 65 }).faults, { squatting: 5 });
  assert.deepEqual(set(get('romanian-deadlift'), { knee: 140, lean: 65 }).faults, {}, 'which is fine in a Romanian');
});

test('staggered and one-legged movements are categories of their own, under their pattern', () => {
  const placed = [...all.values()].filter(e => e.planning.family);
  for (const e of placed.filter(x => x.parent)) assert.deepEqual([e.planning.family, e.planning.stance], [get(e.parent).planning.family, get(e.parent).planning.stance], `${e.id} isn't judged like one on both feet`);
  const of = (family, stance) => placed.filter(e => e.planning.family === family && e.planning.stance === stance).map(e => e.id).sort();
  assert.deepEqual([of('hinge', 'staggered'), of('hinge', 'single'), of('bridge', 'single')], [['opposite-side-staggered-deadlift', 'same-side-staggered-deadlift', 'staggered-deadlift'], ['dumbbell-single-leg-deadlift', 'opposite-side-single-leg-deadlift', 'same-side-single-leg-deadlift', 'single-leg-deadlift'], ['marching-bridge', 'single-leg-glute-bridge']]);
  assert.ok(of('squat', 'staggered').includes('split-squat') && of('squat', 'single').includes('single-leg-sit-to-stand'));
  const own = family => of(family, undefined);
  assert.deepEqual(['lunge', 'step-up', 'side-lunge', 'balance'].map(own), [['alternating-forward-lunge', 'alternating-reverse-lunge', 'curtsy-lunge', 'forward-lunge', 'reverse-lunge', 'walking-lunge'], ['step-up'], ['side-lunge'], ['single-leg-balance']]);
  assert.deepEqual([...all.values()].filter(e => e.planning.pattern === 'single-leg' && !e.planning.family), [], 'everything has a place');
  const bad = change => problemsIn({ ...get('split-squat'), planning: { ...get('split-squat').planning, ...change } });
  assert.deepEqual([bad({}), bad({ stance: 'wide' }).length, bad({ family: undefined }).length], [[], 1, 1]);
  assert.ok(asksWeight(get('trap-bar-deadlift')));
});
