import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { execFileSync } from 'node:child_process';
import { PAIN_AREAS, problemsIn } from '../../static/exercises/schema.js';
import { fieldsOf, limitOf, withFields } from '../../static/reference/draft_edit.js';
import { exerciseScene, placementOf, viewsOf } from '../../static/demos/scenes.js';
import { boneLengths } from '../helpers/demo_people.js';

const root = new URL('../../', import.meta.url), read = p => JSON.parse(fs.readFileSync(new URL(p, root), 'utf8'));
const batches = fs.readdirSync(new URL('backend/drafts/', root)).filter(f => f.endsWith('.json')).sort();
const drafts = batches.flatMap(f => read(`backend/drafts/${f}`).drafts), exercises = drafts.map(d => d.exercise);
const library = read('static/exercises/library/index.json').exercises.map(e => read(`static/exercises/library/${e.id}.json`));
const all = new Map([...library, ...exercises].map(e => [e.id, e])), get = id => structuredClone(all.get(id));

test('every draft is valid, is marked as a draft, and has an id of its own', () => {
  assert.equal(exercises.length, 112);
  assert.equal(all.size, library.length + exercises.length);
  assert.equal(new Set([...all.values()].map(e => e.name.toLowerCase())).size, all.size, 'names differ too');
  for (const { exercise: e, like } of drafts) {
    assert.deepEqual(problemsIn(e), [], e.id);
    assert.deepEqual([e.review, e.version, e.planning.helps], [{ status: 'draft' }, 1, []], e.id);
    assert.equal(e.coaching === 'coached', like !== null, e.id);
    if (like) assert.deepEqual(e.tracking.reps, all.get(like).tracking.reps, e.id);
    assert.equal(withFields(e, fieldsOf(e)).problem, null, e.id);
    assert.deepEqual(e.planning.avoid_with_pain, PAIN_AREAS.filter(a => e.planning.avoid_with_pain.includes(a)), e.id);
    assert.deepEqual(withFields(e, fieldsOf(e)).exercise, e, `${e.id}: saving without a change changes nothing`);
  }
});

test('a variation moves like its parent, and is judged like it', () => {
  const family = [...all.values()].filter(e => e.parent === 'squat').map(e => e.id).sort(), root = all.get('squat');
  assert.deepEqual(family, ['back-squat', 'box-squat', 'dumbbell-squat', 'front-squat', 'goblet-squat', 'heel-elevated-squat']);
  for (const id of family) {
    const e = all.get(id), left = new Set(e.tracking.faults.map(f => f.id));
    assert.deepEqual([e.tracking.reps, e.tracking.position, e.guide.views], [root.tracking.reps, root.tracking.position, root.guide.views], id);
    assert.deepEqual(e.tracking.faults, root.tracking.faults.filter(f => left.has(f.id)), id);
    assert.equal(root.tracking.faults.length - e.tracking.faults.length, id === 'heel-elevated-squat' ? 1 : 0, id);
    if (e.planning.equipment.length && id !== 'box-squat') assert.doesNotMatch(e.guide.camera, /arms out/, id);
  }
  assert.ok(!all.get('sumo-squat').parent, 'it is its own movement');
  for (const e of all.values()) if (e.parent) assert.ok(all.has(e.parent) && !all.get(e.parent).parent, e.id);
  assert.match(problemsIn({ ...get('goblet-squat'), parent: 'goblet-squat' }).join(), /parent/);
});

test('easier and harder ones exist, and are in the right order', () => {
  for (const e of exercises) for (const [key, right] of [['easier', o => o <= e.planning.level], ['harder', o => o >= e.planning.level]]) for (const id of e.planning[key]) {
    assert.ok(all.has(id) && id !== e.id, `${e.id}: ${id}`);
    assert.ok(right(all.get(id).planning.level), `${e.id}: ${id} is not ${key}`);
  }
  for (const e of exercises.filter(x => x.planning.pattern === 'power')) assert.ok(e.planning.level > 1 && e.planning.avoid_with_pain.length >= 4, e.id);
});

test('words suit the exercise', () => {
  for (const e of exercises) {
    const text = JSON.stringify([e.name, e.summary, e.guide.steps, e.guide.safety, e.guide.camera, e.prompts, e.tracking]);
    if (!e.dose.each_side) assert.doesNotMatch(text, /\{\w*side\}/i, e.id);
    else assert.match(text, /\{side\}/, `${e.id} says which side`);
    assert.doesNotMatch(text, /[—–]|undefined|cure|guarantee/i, e.id);
  }
});

test('demos stay on the picture, above the floor, and never stretch a limb', () => {
  const LENGTH = { nearArm: 3, farArm: 3, nearLeg: 4, farLeg: 4 };
  for (const e of exercises.filter(x => x.guide.demo.poses)) {
    const { poses, props = [] } = e.guide.demo;
    for (const p of poses) for (const [part, value] of Object.entries(p)) for (const [x, y] of part === 'head' ? [value] : value) assert.ok(Math.abs(x) <= 102 && y >= -198 && y <= 0.6, `${e.id} ${part} ${x},${y}`);
    for (const [x, y] of props.flat()) assert.ok(Math.abs(x) <= 100 && y >= -198 && y <= 0, `${e.id} prop ${x},${y}`);
    // A bone keeps its length in every pose
    if (e.guide.demo.wide) { const first = boneLengths(e.guide.demo, 0); poses.forEach((_, n) => boneLengths(e.guide.demo, n).forEach((b, i) => assert.ok(b > 20 && b < 52 && Math.abs(b - first[i]) < 2.5, `${e.id} bone ${i}: ${b.toFixed(1)} and ${first[i].toFixed(1)}`))); continue; }
    if (poses.some(p => p.trunk.length > 2) || poses.some(p => Object.entries(LENGTH).some(([l, n]) => p[l].length !== n))) continue;
    const bones = p => Object.keys(LENGTH).flatMap(l => p[l].slice(1, 3).map(([x, y], i) => Math.hypot(x - p[l][i][0], y - p[l][i][1])));
    if (['clamshell', 'side-leg-raise', 'open-book', 'lying-figure-four'].includes(e.id)) continue; // limbs come towards the viewer
    for (const p of poses) bones(p).forEach((b, i) => assert.ok(b > 20 && b < 50 && Math.abs(b - bones(poses[0])[i]) < 1.5, `${e.id} bone ${i}: ${b.toFixed(1)} and ${bones(poses[0])[i].toFixed(1)}`));
  }
  for (const e of exercises) { const s = exerciseScene(e.guide.demo, { view: e.guide.views?.[0] ?? null, side: 'left', mirror: true }); for (let t = 0; t < s.duration; t += s.duration / 24) assert.doesNotMatch(s.draw(t), /NaN|undefined/, e.id); }
});

test('the files are what the script makes', () => {
  for (const f of batches) {
    const before = fs.readFileSync(new URL(`backend/drafts/${f}`, root), 'utf8'), out = execFileSync(process.execPath, ['--no-warnings', '--experimental-detect-module', 'scripts/drafts/build.mjs', f.replace('.json', ''), '--print'], { cwd: root, encoding: 'utf8', maxBuffer: 1e8 });
    assert.ok(out.replace(/\r/g, '') === before.replace(/\r/g, ''), `run: node scripts/drafts/build.mjs ${f.replace('.json', '')}`);
  }
});

test('an edit changes what was asked for, and says what is wrong', () => {
  const e = get('bent-over-row'), f = fieldsOf(e), i = e.tracking.faults.findIndex(x => x.id === 'short-pull');
  assert.deepEqual(limitOf(e.tracking.faults[i]), { text: 'Elbow height under', unit: '%', value: 85 });
  const changed = structuredClone(f);
  Object.assign(changed, { name: ' Row ', steps: 'One.\n\n Two. \n', pain: ['Knee'], amount: '12' });
  changed.faults[i].limit = '80';
  const { exercise, problem } = withFields(e, changed);
  assert.equal(problem, null);
  assert.deepEqual([exercise.name, exercise.guide.steps, exercise.planning.avoid_with_pain, exercise.dose.reps, exercise.tracking.faults[i].under], ['Row', ['One.', 'Two.'], ['Knee'], 12, 0.8]);
  assert.deepEqual(exercise.tracking.faults[0], e.tracking.faults[0]);
  assert.equal(e.name, 'Bent-over row', 'the original is untouched');
  const bad = change => withFields(e, { ...structuredClone(f), ...change }).problem;
  assert.match(bad({ name: '' }), /name/);
  assert.match(bad({ steps: ' \n ' }), /steps/);
  assert.match(bad({ safety: '' }), /empty/);
  assert.match(bad({ amount: '' }), /reps/);
  assert.match(bad({ summary: 'Use your {side} arm' }), /one side at a time/);
  assert.match(bad({ faults: f.faults.map((x, n) => (n === i ? { ...x, limit: '' } : x)) }), /limit/);
  const each = get('staggered-deadlift');
  assert.equal(withFields(each, fieldsOf(each)).problem, null);
  assert.match(withFields(each, { ...fieldsOf(each), summary: 'Your {sde} leg' }).problem, /isn't known/);
});

test('a new length moves what is said along with it', () => {
  const e = get('curl-up'), at = amount => withFields(e, { ...fieldsOf(e), amount }).exercise.prompts.map(p => p.at_s);
  assert.deepEqual([at('30'), at('60'), at('20')], [[0, 15, 25], [0, 30, 55], [0, 10, 15]]);
  assert.match(withFields(e, { ...fieldsOf(e), amount: '5' }).problem, /15 seconds/);
});

test('a demo seen from above says so, and lies on a mat', () => {
  const s = exerciseScene(get('open-book').guide.demo, { view: null, side: 'left' });
  assert.equal(s.label(0), 'Seen from above');
  assert.match(s.draw(1), /d-mat/);
  assert.doesNotMatch(s.draw(1), /d-shadow|NaN/);
  const e = get('open-book');
  e.guide.demo.wide = {};
  assert.equal(problemsIn(e).length, 1);
});

test('weights are shown where there are any, and from every side', () => {
  for (const e of all.values()) {
    const { demo, weight } = e.guide, heavy = e.planning.equipment.flat().some(x => ['dumbbell', 'kettlebell', 'barbell', 'trap bar'].includes(x));
    if (heavy) assert.ok(demo.hold?.some(h => h.kind !== 'band') || demo.scene === 'goblet', `${e.id} shows its weight`);
    for (const view of viewsOf(e.guide)) { const s = exerciseScene(demo, { view, side: 'right' }); for (let t = 0; t < s.duration; t += s.duration / 12) assert.doesNotMatch(s.draw(t), /NaN|undefined/, `${e.id} ${view}`); }
    const close = placementOf(demo);
    assert.equal(close.length > 0, !!weight, `${e.id}: a close-up, and words for it`);
    if (demo.hold?.some(h => ['back', 'rack', 'hips'].includes(h.at))) assert.ok(weight, e.id);
  }
  const sides = e => ['anterior', 'lateral', 'angle'].map(view => exerciseScene(get(e).guide.demo, { view, side: 'right' }).draw(1));
  assert.equal(new Set(sides('back-squat')).size, 3);
  for (const [a, b] of [['same-side', 'opposite-side']]) for (const m of ['split-squat', 'staggered-deadlift', 'single-leg-deadlift']) assert.notEqual(sides(`${a}-${m}`)[0], sides(`${b}-${m}`)[0], m);
  const bad = change => { const e = get('back-squat'); Object.assign(e.guide.demo, change); return problemsIn(e).length; };
  assert.deepEqual([bad({}), bad({ hold: [{ kind: 'anvil', at: 'back' }] }), bad({ hold: [{ kind: 'barbell', at: 'head' }] }), bad({ wide: { nearArm: [1] } }), bad({ wide: [] })], [0, 1, 1, 1, 1]);
});
