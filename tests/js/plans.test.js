import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { makePlan, workoutItems, problemsInRequest, PLAN_GOALS } from '../../static/plans/plan.js';
import { requestFrom, findingsOf, recentPain, historyOf, nextSession, planName } from '../../static/plans/request.js';
import { readAnswers, withStarts } from '../../static/plans/questions.js';
import * as R from '../../static/plans/rules.js';
import { problemsIn, EQUIPMENT, PAIN_AREAS } from '../../static/exercises/schema.js';
import { createWorkout, stepsOf, minutesOf } from '../../static/exercises/workout.js';
import { recordOf, readWorkout } from '../../static/exercises/history.js';
import { squatFront } from '../helpers/people.js';
import { DEFAULT_THRESHOLDS as limits } from '../../static/analysis/thresholds.js';

const read = f => JSON.parse(fs.readFileSync(new URL(`../../static/exercises/library/${f}.json`, import.meta.url), 'utf8'));
const library = read('index').exercises.map(e => read(e.id)), get = id => library.find(e => e.id === id);
const DRAFTS = JSON.parse(fs.readFileSync(new URL('../../backend/drafts/batch-01.json', import.meta.url), 'utf8')).drafts.map(d => d.exercise), everything = [...library, ...DRAFTS], anyOf = id => everything.find(e => e.id === id);
const GYM = EQUIPMENT;
const base = { format: 1, findings: [], pain: [], health_ok: true, goals: ['strength'], minutes: 25, days_per_week: 3, session: 1, equipment: ['mat'], level: 1, core_first: false, core_first_sets: 2, history: [] };
const finding = (code, severity = 'moderate', more = {}) => ({ code, side: null, severity, confidence: 'high', seen_in: ['squat'], age_days: 1, ...more });
const did = (exercise, ...recent) => ({ exercise, recent: recent.map(s => ({ sets: 2, target: 12, done: 12, good_share: 1, faults: {}, spare: null, ...s })) });
const plan = change => makePlan({ ...base, ...change }, library);
const byKey = (list, key) => list.reduce((all, x) => ({ ...all, [key(x)]: [...(all[key(x)] ?? []), x] }), {});
const ids = p => p.items.map(i => i.exercise), dose = (p, id) => p.items.find(i => i.exercise === id);

test('the rules only name exercises, faults and findings that exist', () => {
  const named = [...Object.values(R.CORRECTIVES).flat().map(([id]) => id), ...R.MOBILITY_DRILLS.map(([id]) => id), ...R.FINDINGS.flatMap(f => [...f.train.map(([id]) => id), ...(f.blocks ?? [])]), ...Object.entries(R.UNLOCK).flatMap(([id, u]) => [id, ...u.after]), ...R.JUMPS, ...R.CONDITIONING, ...Object.keys(R.DOSE_BY_USE)];
  for (const id of named) assert.ok(anyOf(id), id);
  const faults = new Set(library.flatMap(e => e.tracking?.faults.map(f => f.id) ?? []));
  for (const code of [...Object.keys(R.CORRECTIVES), ...Object.values(R.FAULT_FINDING)]) assert.ok(R.FINDINGS.some(f => f.code === code) && R.CORRECTIVES[code], code);
  for (const d of [...Object.values(R.CORRECTIVES).flat(), ...R.MOBILITY_DRILLS]) assert.notEqual(get(d[0]).planning.pattern, 'stretch', 'active drills only');
  for (const id of [...R.POSTURE_FAULTS, ...R.KNEE_FAULTS, ...Object.keys(R.FAULT_FINDING)]) assert.ok(faults.has(id), id);
  for (const f of R.FINDINGS) if (f.blocks) assert.ok(f.until, f.code);
  // Every finding the app can give is known, one way or the other
  const names = ['Left Knee Valgus', 'Reduced Squat Depth', 'Excessive Forward Trunk Lean', 'Right Heel Rise', 'Left Restricted Dorsiflexion', 'Hip Lateral Shift (left)', 'Pelvic Tilt (left drop)', 'Lateral Trunk Flexion (left)', 'Bilateral Hip Asymmetry', 'Back Rounding in Hinge', 'Shallow Hip Hinge', 'Short Plank Hold', 'Hips Low in Plank', 'Hips High in Plank', 'Limited Back Movement', 'Left Shoulder Reach Limited', 'Shoulder Reach Uneven', 'Back Arching Overhead', 'Left Foot Pronation', 'Left Foot Supination', 'Shoulder Tilt (left drop)', 'Head Forward Posture', 'Upper Trunk Flexion', 'Spinal Segmental Curvature', 'Bent Elbows Overhead', 'Excessive Forward Trunk Lean (Gait)', 'Reduced Swing Phase Knee Flexion', 'Reduced Ankle Dorsiflexion (Gait)'];
  for (const n of names) assert.equal(new Set([...R.FINDINGS.map(f => [f.code, f.name]), ...R.NOT_TARGETED].filter(([, re]) => re.test(n)).map(([c]) => c)).size, 1, n);
});

test('safety comes first', () => {
  for (const change of [{ health_ok: false }, { pain: ['Other'] }, { pain: ['Knee', 'Hip'] }]) {
    const p = plan(change);
    assert.deepEqual([p.status, p.items], ['see_professional', undefined]);
  }
  assert.equal(plan({ findings: [{ code: 'made_up' }] }).status, 'invalid');
  assert.equal(makePlan(null, library).status, 'invalid');
  assert.deepEqual(problemsInRequest(base), []);
});

test('poor posture blocks, a doubtful camera only warns', () => {
  const gym = { level: 2, equipment: GYM }, rounding = more => ({ ...gym, findings: [finding('back_rounding_hinge', 'severe', more)] });
  assert.ok(ids(plan(gym)).includes('romanian-deadlift'));
  const blocked = plan(rounding());
  for (const id of R.FINDINGS.find(f => f.code === 'back_rounding_hinge').blocks) assert.ok(!ids(blocked).includes(id), id);
  assert.ok(ids(blocked).includes('hip-hinge'));
  // Still blocked when the screen is old: it holds until a better one
  assert.ok(!ids(plan(rounding({ age_days: 300 }))).includes('romanian-deadlift'));
  assert.ok(ids(plan({ ...gym, findings: [finding('back_rounding_hinge', 'mild')] })).includes('single-arm-row'));
  assert.ok(!ids(plan({ level: 2, findings: [finding('hips_low_plank')] })).includes('push-up'));
  assert.ok(ids(plan({ level: 2, findings: [finding('hips_low_plank')] })).includes('knee-push-up'));
  // Rows need a dumbbell here, and are the only pull there is
  const unsure = plan({ level: 2, equipment: ['mat', 'dumbbell'], findings: [finding('back_rounding_hinge', 'severe', { confidence: 'low' })] });
  assert.ok(ids(unsure).includes('single-arm-row') && unsure.advice.some(a => /camera wasn't sure/.test(a)));
});

test('jumps and swings have to be earned', () => {
  const power = { level: 3, goals: ['power'], equipment: GYM }, squats = did('squat', {});
  const locked = ids(plan(power));
  for (const id of ['squat-jump', 'skater-hop', 'kettlebell-swing']) assert.ok(!locked.includes(id), id);
  const jumps = p => ids(p).filter(id => R.JUMPS.includes(id));
  assert.deepEqual(jumps(plan({ ...power, history: [squats] })), ['skater-hop']);
  assert.deepEqual(jumps(plan({ ...power, level: 2, history: [squats] })), ['squat-jump']);
  for (const bad of [{ history: [did('squat', { good_share: 0.7 })] }, { history: [did('squat', { faults: { 'knees-in': 1 } })] }, { history: [squats], findings: [finding('knee_valgus', 'mild')] }])
    assert.ok(!ids(plan({ ...power, level: 2, ...bad })).includes('squat-jump'));
  assert.equal(plan({ ...power, level: 1 }).items.some(i => i.role === 'power'), false);
  // Four or more days a week: only every other session
  assert.equal(plan({ ...power, days_per_week: 5, session: 2, history: [squats] }).items.some(i => i.role === 'power'), false);
});

test('one exercise, two uses', () => {
  const ready = { level: 3, minutes: 40, equipment: GYM, history: [did('romanian-deadlift', {})] };
  const power = dose(plan({ ...ready, goals: ['power'] }), 'kettlebell-swing'), finish = plan({ ...ready, goals: ['conditioning'] }), swings = dose(finish, 'kettlebell-swing');
  assert.deepEqual([power.role, power.rest_s, power.seconds], ['power', 90, 15]);
  assert.deepEqual([swings.role, swings.rest_s, swings.seconds], ['conditioning', 30, 20]);
  assert.ok(swings.sets >= 3);
  assert.ok(ids(finish).indexOf('kettlebell-swing') > ids(finish).indexOf('romanian-deadlift'));
});

test('core goes where the person wants it', () => {
  const at = p => p.items.map(i => i.role).filter((r, i, a) => r !== a[i - 1]);
  assert.deepEqual(at(plan({})), ['warm-up', 'main', 'core', 'stretch']);
  const first = plan({ core_first: true });
  assert.deepEqual(at(first), ['warm-up', 'core', 'main', 'stretch']);
  for (const n of [1, 2, 3]) assert.equal(plan({ core_first: true, core_first_sets: n }).items.find(i => i.role === 'core').sets, n);
  assert.equal(plan({ core_first: true, core_first_sets: 3, minutes: 10 }).items.find(i => i.role === 'core').sets, 1);
});

test('findings decide the exercises, worst first and two at most', () => {
  const p = plan({ equipment: ['mat', 'band'], findings: [finding('short_plank_hold', 'mild'), finding('knee_valgus', 'severe', { side: 'right' }), finding('heel_rise', 'moderate'), finding('foot_pronation', 'severe')] });
  assert.deepEqual(p.focus, [{ code: 'knee_valgus', side: 'right' }, { code: 'heel_rise', side: null }]);
  assert.deepEqual(p.not_targeted.sort(), ['foot_pronation', 'short_plank_hold']);
  assert.match(dose(p, 'glute-bridge').reason, /^Your right knee moved inward, so this/);
  assert.ok(ids(p).includes('ankle-rock'));
  // Both sides, two tests, doubt and age
  const both = plan({ findings: ['left', 'right'].map(side => finding('knee_valgus', 'mild', { side })) });
  assert.deepEqual(both.focus, [{ code: 'knee_valgus', side: null }]);
  assert.equal(plan({ findings: [finding('heel_rise', 'mild'), finding('knee_valgus', 'mild'), finding('knee_valgus', 'mild', { seen_in: ['lunge'] })] }).focus[0].code, 'knee_valgus');
  assert.equal(plan({ findings: [finding('heel_rise', 'moderate', { confidence: 'low' }), finding('knee_valgus', 'moderate')] }).focus[0].code, 'knee_valgus');
  const old = plan({ findings: [finding('knee_valgus', 'severe', { age_days: 90 })] });
  assert.ok(old.focus.length === 0 && old.advice.some(a => /Screen again/.test(a)));
  const oneSide = plan({ level: 2, findings: [finding('asymmetry', 'severe', { side: 'left' })] });
  assert.equal(dose(oneSide, 'split-squat').first_side, 'left');
});

test('doses follow what they managed', () => {
  const squat = (...recent) => dose(plan({ history: [did('squat', ...recent)] }), 'squat')?.reps, at = (target, more = {}) => ({ target, done: target, ...more });
  assert.equal(squat(at(8)), 8, 'once is not enough');
  assert.equal(squat(at(8), at(8)), 10);
  assert.equal(squat(at(10), at(8)), 10, 'each step is earned twice');
  assert.equal(squat(at(10), at(10, { good_share: 0.7 })), 10);
  assert.equal(squat(at(10, { faults: { 'back-rounding': 2 } }), at(10)), 10, 'posture holds it back');
  assert.equal(squat(at(10, { spare: 0 }), at(10)), 10, 'nothing left in the tank');
  assert.equal(squat(at(10, { done: 5 }), at(10, { done: 6 })), 8);
  // At the top, the harder one opens for a beginner
  assert.ok(ids(plan({ history: [did('squat', at(12), at(12))] })).includes('split-squat'));
  assert.ok(!ids(plan({ history: [did('squat', at(8), at(8))] })).includes('split-squat'));
  // Weights go up instead, and reps start again
  const heavy = dose(plan({ level: 2, equipment: GYM, history: [did('romanian-deadlift', at(12), at(12))] }), 'romanian-deadlift');
  assert.deepEqual([heavy.reps, /2 to 10% more/.test(heavy.effort)], [6, true]);
  // Two bad sessions of push-ups lead back to the easier one
  assert.ok(ids(plan({ level: 2, history: [did('push-up', at(8, { done: 3 }), at(8, { done: 4 }))] })).includes('knee-push-up'));
});

test('empty slots say why', () => {
  const why = (change, slot) => plan(change).left_out.find(l => l.slot === slot)?.reason;
  assert.match(why({}, 'pull'), /needs a band/);
  assert.match(why({ pain: ['Knee'], equipment: ['mat', 'band'] }, 'legs'), /pain/);
  assert.match(why({ minutes: 15 }, 'push'), /other session/);
  const [a, b] = [1, 2].map(session => ids(plan({ minutes: 15, session, equipment: ['mat', 'band'] })));
  const main = list => list.map(id => get(id).planning.pattern);
  assert.ok(main(a).includes('squat') && main(b).includes('push') && main(b).includes('pull'), 'two sessions cover the whole body');
});

/** n different people choosing from a library. */
function crowd(library, count, start) {
  const get = id => library.find(e => e.id === id), tally = {};
  let seed = start; const rnd = n => { seed = (seed * 1103515245 + 12345) % 2147483648; return Math.floor((seed / 2147483648) * n); };
  const some = (list, most) => list.filter(() => rnd(list.length) < most), codes = [...R.FINDINGS.map(f => f.code), ...R.NOT_TARGETED.map(([c]) => c)];
  const coached = library.filter(e => e.tracking).map(e => e.id);
  for (let n = 0; n < count; n++) {
    const r = {
      ...base, level: 1 + rnd(3), minutes: 10 + rnd(81), pairs: [undefined, 'auto', 'correctives', 'none'][rnd(4)], session: 1 + rnd(2), days_per_week: 1 + rnd(7), core_first: !!rnd(2), core_first_sets: 1 + rnd(3),
      equipment: some(EQUIPMENT, 4), pain: rnd(2) ? [PAIN_AREAS[rnd(6)]] : [], goals: [PLAN_GOALS[rnd(7)], ...some(PLAN_GOALS, 1)],
      findings: some(codes, 3).map(code => finding(code, ['mild', 'moderate', 'severe'][rnd(3)], { side: [null, 'left', 'right'][rnd(3)], confidence: ['high', 'medium', 'low'][rnd(3)], age_days: rnd(80) })),
      history: some(coached, 4).map(id => did(id, ...Array.from({ length: rnd(4) }, () => ({ target: 6 + rnd(7), done: rnd(13), good_share: get(id).dose.reps ? rnd(11) / 10 : null })))),
    };
    const p = makePlan(r, library), at = JSON.stringify(r);
    tally[p.status] = (tally[p.status] ?? 0) + 1;
    if (p.status === 'nothing_fits') continue;
    assert.equal(p.status, 'ok', at);
    assert.deepEqual(makePlan(structuredClone(r), library), p, 'same answers, same plan');
    const work = p.items.filter(i => i.role !== 'warm-up').map(i => i.exercise);
    assert.equal(new Set(work).size, work.length, `only a warm-up can come back as a drill ${at}`);
    const main = p.items.filter(i => i.role === 'main' && !i.drill).map(i => get(i.exercise)), kinds = main.map(e => (e.planning.family ? `${e.planning.family} ${e.planning.stance}` : e.parent ?? e.id));
    assert.equal(new Set(kinds).size, kinds.length, `no movement twice ${kinds} ${at}`);
    const groups = byKey(p.items.filter(i => i.group), i => i.group);
    for (const g of Object.values(groups)) {
      const first = p.items.indexOf(g[0]), main = g.filter(i => !i.drill);
      assert.deepEqual(p.items.slice(first, first + g.length), g, `together ${at}`);
      assert.ok(r.pairs !== 'none' && main.length <= 3 && g.length >= 2 && g.length - main.length <= 1 && new Set(main.map(i => i.sets)).size === 1 && g.filter(i => i.drill).every(d => d.sets === main[0].sets - 1 && d === g.at(-1)), at);
      if (r.level === 1 || r.pairs === 'correctives') assert.ok(main.length === 1 || (main.length === 2 && main.some(i => Object.values(R.CORRECTIVES).some(c => c.some(([id]) => id === i.exercise)))), `only correctives ${at}`);
      assert.ok(main.filter(i => R.BACK_LOADED.includes(i.exercise)).length < 2 && !g.some(i => i.role === 'power'), at);
    }
    assert.ok(p.minutes <= r.minutes + R.TIME.over, `${p.minutes} of ${r.minutes} ${at}`);
    assert.ok(p.items.filter(i => R.JUMPS.includes(i.exercise)).length < 2 && p.items.filter(i => i.role === 'power').length < 3, at);
    for (const i of p.items) {
      const ex = get(i.exercise), { planning } = ex;
      assert.ok(!planning.avoid_with_pain.some(a => r.pain.includes(a)), `${i.exercise} with pain ${at}`);
      assert.ok(planning.equipment.every(e => [e].flat().some(x => r.equipment.includes(x))), `${i.exercise} equipment ${at}`);
      assert.ok(planning.level <= r.level || (r.level === 1 && planning.level === 2 && planning.pattern !== 'power'), `${i.exercise} level ${at}`);
      assert.ok(!r.findings.some(f => f.severity !== 'mild' && f.confidence !== 'low' && R.FINDINGS.find(x => x.code === f.code)?.blocks?.includes(i.exercise)), `${i.exercise} blocked ${at}`);
      assert.ok(i.reason && !/[{}]|undefined|null/.test(i.reason), i.reason);
      assert.ok(i.sets >= (i.use === 'conditioning' ? 3 : 1) && i.sets <= 6 && (!i.views || i.views.length === i.sets), at);
    }
    const items = workoutItems(p, library);
    for (const { exercise } of [...items, ...items.flatMap(i => Object.values(i.live ?? {}).map(exercise => ({ exercise })))]) assert.ok(exercise && !exercise.planning.avoid_with_pain.some(a => r.pain.includes(a)), at);
    for (const { exercise } of items) assert.deepEqual(problemsIn(exercise), [], exercise.id);
    assert.ok(stepsOf(items).length && minutesOf(items) === p.minutes, at);
  }
  assert.ok(tally.ok > count * 0.9, JSON.stringify(tally));
}
test('thousands of different people all get a safe plan they can play', () => crowd(library, 3000, 7));

test('a request is made from what the app has saved, and holds nothing personal', () => {
  const now = new Date('2026-06-20T10:00:00Z'), on = d => `2026-06-${d}T10:00:00Z`, level = l => ({ level: l, reasons: ['x'] });
  const assessments = [
    { id: 1, screen_type: 'squat', recorded_at: on('01'), worst_severity: 'severe', findings: [{ name: 'Reduced Squat Depth', severity: 'severe' }], pain: { reported: true, areas: ['Knee'] } },
    { id: 2, screen_type: 'squat', recorded_at: on('18'), worst_severity: 'moderate', notes: 'Private note', pain: { reported: false, areas: [] },
      findings: [{ name: 'Left Knee Valgus · Front', severity: 'mild', confidence: level('high') }, { name: 'Left Knee Valgus · Side', severity: 'moderate', confidence: level('low') }, { name: 'Something New', severity: 'mild' }] },
    { id: 3, screen_type: 'gait', recorded_at: on('19'), worst_severity: 'mild', findings: [{ name: 'Excessive Forward Trunk Lean (Gait)', severity: 'mild' }], pain: { reported: true, areas: [] } },
    { id: 4, screen_type: 'plank', recorded_at: on('19'), worst_severity: 'not_assessable', findings: [] },
  ];
  assert.deepEqual(findingsOf(assessments, now), [
    { code: 'walking', side: null, severity: 'mild', confidence: 'medium', seen_in: ['gait'], age_days: 1 },
    { code: 'knee_valgus', side: 'left', severity: 'moderate', confidence: 'low', seen_in: ['squat'], age_days: 2 },
  ]);
  assert.deepEqual(recentPain(assessments, now), ['Other']);
  const set = (exercise, n, more) => ({ exercise, name: exercise, set: n, unit: 'reps', target: 8, done: 8, good: 7, checked: true, faults: [], ...more });
  const workouts = [{ recorded_at: on('10'), name: 'Mine', sets: [
    set('split-squat', 1, { side: 'left', faults: [{ name: 'Left knee moved inward', count: 1 }] }), set('split-squat', 1, { side: 'right', done: 6, good: 3 }),
    set('romanian-deadlift', 1, { back: { kind: 'reps', percent: 90, shapes: [] } }), set('march', 1, { unit: 'seconds', checked: false, good: undefined }), set('gone', 1)] }];
  assert.deepEqual(historyOf(workouts, library), [
    { exercise: 'split-squat', recent: [{ sets: 1, target: 8, done: 6, good_share: 10 / 14, faults: { 'knee-in': 1 }, spare: null }] },
    { exercise: 'romanian-deadlift', recent: [{ sets: 1, target: 8, done: 8, good_share: 7 / 8, faults: { 'back-rounding': 1 }, spare: null }] },
  ]);
  const answers = { health_ok: true, goals: ['strength'], minutes: 25, days_per_week: 3, equipment: ['mat'], level: 1, pain: [], name: 'Someone' };
  const request = requestFrom({ assessments, workouts, library, answers, now });
  assert.deepEqual(problemsInRequest(request), []);
  assert.ok(!/Private|Mine|Someone|2026/.test(JSON.stringify(request)));
  assert.equal(makePlan(request, library).status, 'ok');
});

test('the workout plays what the plan says', () => {
  const p = plan({ level: 2, equipment: ['mat', 'dumbbell'], core_first: true, findings: [finding('knee_valgus', 'severe', { side: 'right' })] }), items = workoutItems(p, library), steps = stepsOf(items);
  const split = steps.filter(s => s.exercise.id === 'split-squat');
  assert.deepEqual(split.slice(0, 3).map(s => [s.set, s.side, s.view]), [[1, 'right', 'anterior'], [1, 'left', 'anterior'], [2, 'right', 'lateral']]);
  assert.ok(split[1].rest_s <= 8, 'changing side is quick');
  assert.equal(split.length, dose(p, 'split-squat').sets * 2);
  assert.ok(steps.some(s => /still have some left/.test(s.effort)));
  // Without a plan, sides start on the left as before
  assert.equal(stepsOf([{ exercise: get('split-squat') }])[0].side, 'left');
});

test('sessions take turns, and old answers are checked', () => {
  const done = (name, day) => ({ name, recorded_at: `2026-06-${day}T10:00:00Z`, sets: [] });
  assert.equal(nextSession([]), 1);
  assert.equal(nextSession([done(planName(1), 10), done('Hands-free workout', 12)]), 2);
  assert.equal(nextSession([done(planName(1), 10), done(planName(2), 11)]), 1);
  const good = { goals: ['power'], level: 2, minutes: 25, days_per_week: 3, equipment: [], core: 0 };
  assert.deepEqual(readAnswers(JSON.stringify({ ...good, pain: ['Knee'], health_ok: true })), good);
  assert.deepEqual(readAnswers(JSON.stringify({ ...good, minutes: 7, goals: [], equipment: ['rocket'] })), { level: 2, days_per_week: 3, core: 0 });
  for (const bad of [null, 'null', '[', '5']) assert.deepEqual(readAnswers(bad), {});
});

// ── Long sessions, supersets and correctives ──────────────
const gym = { level: 2, equipment: GYM }, grouped = p => Object.values(byKey(p.items.filter(i => i.group), i => i.group)).map(g => g.map(i => i.exercise + (i.drill ? '*' : '')));

test('sessions can be longer than an hour, and are never padded', () => {
  const long = [60, 75, 90].map(minutes => plan({ ...gym, minutes }));
  for (const [i, p] of long.entries()) assert.ok(p.minutes >= [58, 73, 88][i] && p.minutes <= [62, 77, 92][i], `${p.minutes}`);
  assert.ok(long[2].items.filter(i => i.role === 'main').every(i => i.sets <= 4));
  assert.ok(!(ids(long[2]).includes('squat') && ids(long[2]).includes('goblet-squat')), 'not the same movement twice');
  const thin = plan({ minutes: 90 });
  assert.ok(thin.minutes < 60 && thin.advice.some(a => /isn't padded out/.test(a)));
  assert.equal(plan({ minutes: 95 }).status, 'invalid');
});

test('supersets follow the goal, and leave heavy leg work alone', () => {
  const strong = plan({ ...gym, minutes: 60 }), pairs = grouped(strong);
  assert.ok(pairs.length >= 2 && pairs.every(g => g.length === 2));
  for (const id of ['goblet-squat', 'romanian-deadlift']) assert.ok(!pairs.flat().includes(id), id);
  assert.ok(grouped(plan({ ...gym, minutes: 40, goals: ['endurance'] })).some(g => g.length === 3), 'a triset');
  assert.deepEqual(grouped(plan({ minutes: 40, goals: ['endurance'] })), [], 'not for beginners');
  for (const goals of [['mobility'], ['balance']]) assert.ok(grouped(plan({ ...gym, goals })).every(g => g.at(-1).endsWith('*')), goals[0]);
  for (const g of pairs) { const [a, b] = g.map(get); assert.ok(!a.planning.muscles.some(m => b.planning.muscles.includes(m)), g.join()); }
  assert.deepEqual(grouped(plan({ ...gym, minutes: 60, pairs: 'none', findings: [finding('heel_rise')] })), []);
});

test('a finding gets a corrective in the rests, for beginners too', () => {
  assert.deepEqual(grouped(plan({ findings: [finding('heel_rise')] })), [['squat', 'ankle-rock*']]);
  assert.deepEqual(grouped(plan({ findings: [finding('knee_valgus')] })), [['squat', 'glute-bridge']], 'the glute bridge is in it already, so they take turns');
  assert.ok(grouped(plan({ equipment: ['mat', 'band'], findings: [finding('knee_valgus')] })).some(g => g.includes('squat') && g.length === 2));
  const drill = plan({ findings: [finding('heel_rise', 'moderate', { side: 'right' })] }).items.find(i => i.drill);
  assert.equal(drill.first_side, 'right');
  assert.match(drill.reason, /^Your right heel came up, so this/);
  assert.ok(!plan({ pain: ['Foot or ankle'], findings: [finding('heel_rise')] }).items.some(i => i.exercise === 'ankle-rock'));
});

test('taking turns: one set of each, and the drill is part of the rest', () => {
  const p = plan({ findings: [finding('heel_rise', 'moderate', { side: 'right' })] }), steps = stepsOf(workoutItems(p, library)), n = dose(p, 'squat').sets;
  const at = steps.findIndex(s => s.exercise.id === 'squat'), turn = steps.slice(at, at + 2 * n - 1);
  assert.deepEqual(turn.map(s => s.exercise.id), Array.from({ length: 2 * n - 1 }, (_, i) => (i % 2 ? 'ankle-rock' : 'squat')));
  assert.deepEqual(turn.filter(s => s.drill).map(s => s.side), ['right', 'left', 'right'].slice(0, n - 1), 'one side each time');
  assert.ok(turn[2].rest_s >= 20 && turn[2].rest_s < dose(p, 'squat').rest_s);
  assert.equal(turn[2].full_rest_s, dose(p, 'squat').rest_s);
  // Left without its partner, an exercise goes back to sets with a full rest
  const alone = workoutItems(p, library).filter(i => i.exercise.id === 'squat');
  assert.deepEqual(stepsOf(alone).slice(1).map(s => s.rest_s), Array(n - 1).fill(dose(p, 'squat').rest_s));
});

/** Plays a workout at ten frames a second. body: what the camera sees at a time. act: called with the workout at each frame. */
function play(items, body = () => null, act = () => {}) {
  const w = createWorkout(items, limits), said = [];
  for (let t = 0, s = null; t < 30 * 60e3; t += 50) {
    s = w.tick(body(t, s), t, 1.2);
    if (s.say) said.push(s.say);
    const more = act(w, t); if (more) said.push(more);
    if (s.mode === 'done') break;
  }
  return { w, said, order: w.done.map(d => d.step.exercise.id) };
}
const guided = (id, more) => ({ exercise: get(id), ...more });

test('the workout plays a triset in turn, and explains each exercise once', () => {
  const items = ['band-row', 'calf-raise', 'dead-bug'].map(id => guided(id, { group: 'A', between_s: 15 })), { order, said } = play(items);
  assert.deepEqual(order, ['band-row', 'calf-raise', 'dead-bug', 'band-row', 'calf-raise', 'dead-bug']);
  assert.ok(said.some(s => /Next, before you repeat it: Calf raise/.test(s)), said.join(' | '));
  assert.ok(said.some(s => /Band row, set 2 of 2/.test(s)));
  for (const id of ['calf-raise', 'dead-bug']) assert.equal(said.filter(s => s.includes(get(id).guide.steps[0])).length, 1, id);
});

test('a drill can be skipped, before it or during it, and the full rest comes back', () => {
  const items = [guided('band-row', { group: 'A', between_s: 12 }), { exercise: { ...get('wall-slide'), dose: { sets: 1, seconds: 30, rest_s: 12 } }, group: 'A', between_s: 12, drill: true }];
  assert.deepEqual(play(items).order, ['band-row', 'wall-slide', 'band-row']);
  let skipped = false;
  const before = play(items, undefined, (w, t) => { if (!skipped && w.inDrill) { skipped = true; return w.skipDrill(t); } return ''; });
  assert.deepEqual(before.order, ['band-row', 'band-row']);
  assert.equal(before.w.steps[1].rest_s, get('band-row').dose.rest_s);
  let begun = 0;
  const during = play(items, undefined, (w, t) => (w.inDrill && ++begun === 500 ? w.skipDrill(t) : ''));
  assert.deepEqual(during.order, ['band-row', 'band-row']);
});

test('when the camera keeps seeing a fault, the next rest gets a drill for it', () => {
  const p = plan({ equipment: ['mat', 'band'], goals: ['strength'] }), item = workoutItems(p, library).find(i => i.exercise.id === 'squat');
  assert.equal(item.live['knees-in'].id, 'band-walk');
  const two = { ...item, views: undefined, sets: 2, exercise: { ...item.exercise, dose: { sets: 2, reps: 5, rest_s: 60 } } };
  const mover = bad => { let from = null; return (t, s) => { if (s?.mode !== 'work' || !s.started) { from = null; return squatFront(0); } from ??= t; return squatFront((1 - Math.cos((t - from) / 3000 * 2 * Math.PI)) / 2, bad ? { cave: 8 } : {}); }; };
  const good = play([two], mover(false));
  assert.deepEqual(good.order, ['squat', 'squat'], good.said.join(' | '));
  const bad = play([two], mover(true));
  assert.deepEqual(bad.order, ['squat', 'band-walk', 'squat'], `${JSON.stringify(bad.w.done[0].result.faults)} ${bad.said.join(' | ')}`);
  assert.ok(bad.said.some(s => /on some reps, so here is something to help. While you rest: Sideways band walk/.test(s)), bad.said.join(' | '));
  const record = recordOf('x', bad.w.done);
  assert.deepEqual(readWorkout(record).sets.map(s => !!s.drill), [false, true, false]);
});

test('an easy drill between sets does not count as progress', () => {
  const set = (n, more) => ({ exercise: 'glute-bridge', name: 'x', set: n, unit: 'reps', target: 12, done: 12, good: 12, checked: true, faults: [], ...more });
  const [h] = historyOf([{ recorded_at: '2026-06-02T10:00:00Z', name: 'x', sets: [set(1, { target: 8, done: 8, good: 8, drill: true })] }, { recorded_at: '2026-06-01T10:00:00Z', name: 'x', sets: [set(1)] }], library);
  assert.deepEqual(h.recent.map(r => r.target), [12]);
});

test('people who answered before get the new question answered for them', () => {
  assert.equal(withStarts({ minutes: 25 }).pairs, 'auto');
  assert.equal(withStarts({ pairs: 'none' }).pairs, 'none');
  assert.equal(readAnswers(JSON.stringify({ minutes: 90, pairs: 'sometimes' })).pairs, undefined);
});

// ── Exercises the coach approves later ────────────────────
test('with every new exercise approved, plans are still safe', () => crowd(everything, 1000, 11));

test('new exercises are held back by the same posture rules', () => {
  const blocks = code => R.FINDINGS.find(f => f.code === code).blocks, loaded = e => e.planning.equipment.flat().some(x => ['dumbbell', 'kettlebell', 'barbell', 'trap bar'].includes(x));
  const lying = ['glute-bridge', 'weighted-glute-bridge', 'barbell-glute-bridge', 'hip-thrust', 'barbell-hip-thrust'];
  const hinge = everything.filter(e => e.planning.family === 'hinge' || (e.planning.pattern === 'hinge' && loaded(e) && !lying.includes(e.id)) || (e.planning.pattern === 'pull' && loaded(e) && /bent-over|^single-arm-row/.test(e.id)));
  for (const e of hinge) assert.ok(blocks('back_rounding_hinge').includes(e.id), `${e.id} needs a flat back`);
  const press = everything.filter(e => e.planning.pattern === 'push' && e.planning.muscles[0] === 'shoulders');
  assert.ok(press.length > 4);
  for (const e of press) for (const code of ['shoulder_reach', 'back_arch_overhead']) assert.ok(blocks(code).includes(e.id), `${e.id} goes overhead`);
  for (const e of everything.filter(x => /push-up/.test(x.id) && x.planning.phase === 'main' && !/knee|incline|wall/.test(x.id))) assert.ok(blocks('hips_low_plank').includes(e.id), e.id);
  for (const e of everything.filter(x => x.planning.pattern === 'power' && x.planning.level === 3)) assert.ok(R.UNLOCK[e.id], `${e.id} has to be earned`);
  for (const e of everything.filter(x => x.planning.pattern === 'power' && /jump|hop/.test(x.id))) assert.ok(R.JUMPS.includes(e.id), e.id);
});

test('new exercises are used where they fit, and people stay with what they know', () => {
  const make = change => makePlan({ ...base, equipment: GYM, minutes: 60, ...change }, everything), main = p => p.items.filter(i => i.role === 'main').map(i => i.exercise);
  assert.ok(main(make({ level: 3 })).some(id => DRAFTS.some(e => e.id === id)));
  const thin = [library, everything].map(lib => makePlan({ ...base, minutes: 60 }, lib).minutes);
  assert.ok(thin[1] > thin[0] + 10, `a beginner's hour gets fuller: ${thin}`);
  assert.ok(main(make({ level: 2, history: [did('goblet-squat', { done: 8, good_share: 0.85 })] })).includes('goblet-squat'));
  assert.equal(make({ level: 2, minutes: 15 }).items[0].exercise, 'march', 'an easy start');
});
