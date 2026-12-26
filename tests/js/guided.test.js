import test, { beforeEach } from 'node:test';
import assert from 'node:assert/strict';
const store = new Map();
globalThis.localStorage = { getItem: k => store.get(k) ?? null, setItem: (k, v) => store.set(k, String(v)), removeItem: k => store.delete(k) };
const P = await import('../../static/guided/plan.js');
const { computeWholeBody } = await import('../../static/guided/whole_body.js');
const { readBackup, writeBackup } = await import('../../static/data/backup.js');
beforeEach(() => store.clear());

test('runs the baselines, then the floor, then standing', () => {
  const steps = P.plannedSteps();
  assert.deepEqual(steps.slice(0, 2).map(s => s.key), ['body', 'baseline']);
  assert.deepEqual([...new Set(steps.map(s => s.stage))], ['Standing baseline', 'On the floor', 'Standing']);
  assert.equal(steps.at(-1).test, 'lunge');
});

test('settings leave tests out, but never all of them', () => {
  assert.ok(P.setIncluded('lunge', false));
  assert.ok(!P.plannedSteps().some(s => s.screen === 'lunge'), 'both legs go together');
  for (const t of ['catcow', 'plank', 'hinge', 'overhead']) assert.ok(P.setIncluded(t, false));
  assert.equal(P.setIncluded('squat', false), false);
  assert.deepEqual(P.plannedSteps().map(s => s.key), ['body', 'baseline', 'squat']);
  assert.ok(P.setIncluded('lunge', true));
});

test('a session is picked up where it was left, until it is too old', () => {
  const s = P.startSession();
  assert.equal(P.nextStep(s).key, 'body');
  P.markStep('body', 'done');
  P.markStep('baseline', 'skipped');
  P.setIncluded('plank', false); // changing settings part way doesn't disturb it
  assert.equal(P.nextStep(P.markStep('catcow', 'done')).key, 'plank');
  assert.equal(P.getSession(Date.now() + 13 * 3600e3), null);
  store.set('ms_full_session', '{"id":"x","steps":[1]}');
  assert.equal(P.getSession(), null);
  assert.equal(P.hasFinishedOne(), false);
  P.endSession(true);
  assert.equal(P.hasFinishedOne(), true);
});

const f = (name, severity = 'mild') => ({ name, severity });
const rec = (screen_type, findings = [], extra = {}) => ({
  screen_type, screen_name: screen_type, camera_angle: '3d', recorded_at: '2026-12-27T10:00:00.000Z', stats: [], findings,
  worst_severity: findings.length ? 'mild' : 'none', views: ['anterior', 'lateral'].map(angle => ({ label: angle, angle, metrics: {}, reps: [] })), ...extra });
const lunge = (lead_side, findings) => rec('lunge', findings, { lead_side, camera_angle: 'anterior', views: [{ label: 'Anterior', angle: 'anterior', metrics: {}, reps: [] }] });
const bent = (screen, total) => rec(screen, [], { worst_severity: screen === 'hinge' ? 'measured' : 'none', views: [{ label: 'Lateral', angle: 'lateral', metrics: {}, reps: [], spine: { total, reps: [total] } }] });
const ids = records => computeWholeBody(records).links.map(l => l.id);

test('links findings across tests, and names what they rest on', () => {
  const { links, focus } = computeWholeBody([rec('squat', [f('Left Heel Rise · Lateral (L)', 'moderate'), f('Excessive Forward Trunk Lean')])]);
  assert.equal(links[0].id, 'ankle_up');
  assert.deepEqual(links[0].evidence, ['Squat: left heel rise (moderate)', 'Squat: excessive forward trunk lean (mild)']);
  assert.match(focus[0].text, /heels on a thin book/);
  assert.deepEqual(ids([rec('squat', [f('Left Knee Valgus')]), lunge('left', [f('Left Knee Valgus')])]), ['hip_control', 'side_left']);
  assert.deepEqual(ids([rec('squat', [f('Left Knee Valgus')]), lunge('right', [f('Right Knee Valgus')])]), ['hip_control']);
});

test('does not invent links from a single finding or a clean result', () => {
  assert.deepEqual(ids([rec('squat', [f('Left Knee Valgus')]), rec('overhead')]), []);
  assert.equal(computeWholeBody([rec('squat', [f('Left Knee Valgus')])]).focus.length, 1, 'still says where to start');
  const clean = computeWholeBody([rec('squat'), rec('overhead')]);
  assert.deepEqual([clean.links, clean.focus, clean.findingCount], [[], [], 0]);
});

test('compares rounding between bends without rating it', () => {
  const [link] = computeWholeBody([bent('hinge', 5), bent('squat', 60)]).links;
  assert.match(link.title, /flat in a hinge/);
  assert.equal(link.experimental, true);
  assert.match(computeWholeBody([bent('hinge', 80), bent('squat', 70)]).links[0].title, /both/);
  assert.deepEqual(ids([bent('hinge', 10), bent('squat', 20)]), []);
});

test('the body map tells normal from not looked at', () => {
  const { grid, unrateable, pain } = computeWholeBody([
    rec('overhead'), rec('squat', [f('Left Knee Valgus', 'severe')], { skipped_views: ['lateral'] }), lunge('left', []),
    rec('squat', [], { worst_severity: 'not_assessable', pain: { reported: true, areas: ['Knee'] } })]);
  const row = name => grid.regions.find(r => r.name === name).cells;
  assert.deepEqual(grid.tests, ['Overhead reach', 'Squat', 'Split squat, left']);
  assert.deepEqual(row('Knee'), [null, 'severe', 'none']);
  assert.deepEqual(row('Ankle and foot'), [null, null, null], 'the side view was skipped');
  assert.deepEqual(unrateable, ['Squat']);
  assert.deepEqual(pain, [{ test: 'Squat', areas: ['Knee'] }]);
});

test('full assessments are found in history and survive a backup', () => {
  const a = rec('squat', [], { full_id: '2026-12-27T09:00:00.000Z' }), b = rec('hinge', [], { full_id: '2026-12-20T09:00:00.000Z' });
  assert.deepEqual(P.groupFull([b, rec('squat'), a]).map(g => g.id), [a.full_id, b.full_id]);
  assert.equal(readBackup(writeBackup([{ record: a, replay: null }], {}).join('')).entries[0].record.full_id, a.full_id);
});

test('back tests join the body map and the links', () => {
  const back = (type, findings) => rec(type, findings, { camera_angle: 'lateral', views: [{ label: 'Lateral', angle: 'lateral', metrics: {}, reps: [] }] });
  const all = [back('catcow', [f('Limited Back Movement')]), back('plank', [f('Hips Low in Plank')]), rec('overhead', [f('Upper Trunk Flexion')]), rec('squat', [f('Lateral Trunk Flexion')])];
  assert.ok(['core_carry', 'back_reach'].every(id => ids(all).includes(id)));
  const { tests, regions } = computeWholeBody(all).grid;
  assert.deepEqual(tests.slice(0, 2), ['Cat-cow', 'Plank']);
  assert.deepEqual(regions.find(r => r.name === 'Trunk').cells.slice(0, 2), ['mild', 'none']);
  assert.equal(regions.find(r => r.name === 'Hip and pelvis').cells[1], 'mild');
  assert.deepEqual(ids([back('plank', [f('Short Plank Hold')])]), []);
});
