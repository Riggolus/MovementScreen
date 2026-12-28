import test from 'node:test';
import assert from 'node:assert/strict';
import { confidenceOf, addConfidence, confidenceText } from '../../static/analysis/confidence.js';
import { writeBackup, readBackup, newEntries, newWorkouts, writeCsv } from '../../static/data/backup.js';
import { createReplayRecorder } from '../../static/replay/replay_data.js';
import { DEFAULT_THRESHOLDS as D } from '../../static/analysis/thresholds.js';
import { LM } from '../../static/analysis/joint_angles.js';

const NAME = 'Left Knee Valgus';
const finding = (over = {}) => ({
  name: NAME, severity: 'moderate', description: 'd', metric_value: 0.12, metric_label: 'knee medial deviation (normalized)',
  limit: 0.04, reps_flagged: 5, reps_total: 5, ...over,
});
const view = (over = {}) => ({
  label: 'Anterior', angle: 'anterior', near_side: null, metrics: { leftKneeFrontalAngle: 0.12, pelvicTiltDegrees: -7 },
  reps: [{ start: 0, end: 500, bottom: 250, findings: [{ name: NAME, severity: 'moderate' }] }, { start: 600, end: 1000, bottom: 800, findings: [] }], ...over,
});
/** visibility(joint, t) */
function replay(visibility = () => 1) {
  const rec = createReplayRecorder();
  rec.startSegment({ aspect: 0.5, mirrored: true });
  for (let t = 0; t <= 1000; t += 70) rec.add(t, Array.from({ length: 33 }, (_, j) => ({ x: 0.5, y: j / 33, visibility: visibility(j, t) })));
  return rec.finish();
}
const level = (f, r = replay(), v = view(), steps) => confidenceOf(finding(f), v, r.segments[0], steps).level;

test('clear, repeated and well tracked is high confidence', () => {
  assert.equal(level({}), 'high');
  assert.equal(confidenceText({ confidence: confidenceOf(finding(), view(), replay().segments[0]) }), 'High confidence.');
  assert.equal(confidenceText({}), '');
});

test('each doubt lowers confidence', () => {
  assert.equal(level({ reps_flagged: 3 }), 'medium');
  assert.equal(level({ metric_value: 0.05 }), 'medium');
  assert.equal(level({ reps_total: 1, reps_flagged: 1 }), 'medium');
  assert.equal(level({ reps_flagged: 2, metric_value: 0.05 }), 'low');
  assert.equal(level({ name: 'Left Foot Pronation' }), 'medium');
});

test('tracking only counts for the joints measured, on the reps flagged', () => {
  const hidden = j => (j === LM.LEFT_ANKLE ? 0.4 : 1);
  assert.equal(level({}, replay(hidden)), 'low');
  assert.equal(level({}, replay(j => (j === LM.RIGHT_ANKLE ? 0.1 : 1))), 'high', 'other leg');
  assert.equal(level({}, replay((j, t) => (t > 550 ? hidden(j) : 1))), 'high', 'other rep');
  assert.equal(level({ name: 'Excessive Forward Trunk Lean', metric_label: 'trunk lean (deg)', metric_value: 60, limit: 45 },
    replay(j => (j === LM.RIGHT_HIP ? 0.1 : 1)), view({ angle: 'lateral', near_side: 'left', reps: [] })), 'high', 'far side');
});

test('walking is judged on steps, not reps', () => {
  const gait = { reps_total: undefined, reps_flagged: undefined };
  assert.equal(level(gait, replay(), view({ reps: [] }), 6), 'high');
  assert.equal(level(gait, replay(), view({ reps: [] }), 2), 'medium');
});

test('multi-view findings use their own view', () => {
  const views = [view(), view({ label: 'Lateral (R)', angle: 'lateral', near_side: 'right' })];
  const [bad, good] = [replay(() => 0.2).segments[0], replay().segments[0]];
  const r = addConfidence({ findings: [finding(), finding({ name: `${NAME} · Lateral (R)` })] }, views, { segments: [good, bad] });
  assert.deepEqual(r.findings.map(f => f.confidence.level), ['high', 'low']);
});

const record = (over = {}) => ({
  id: 7, screen_type: 'squat', camera_angle: 'anterior', worst_severity: 'moderate', recorded_at: '2026-01-05T10:00:00.000Z',
  findings: [finding({ confidence: { level: 'high', reasons: [] } })], stats: [], views: [view()], pain: { reported: false, areas: [] }, ...over,
});
const roundTrip = (entries, settings = {}) => readBackup(writeBackup(entries, settings).join(''));

test('a backup restores records, replays and settings', () => {
  const original = replay();
  const old = { screen_type: 'squat', camera_angle: 'anterior', worst_severity: 'C', recorded_at: '2025-01-05T10:00:00.000Z', findings: [], stats: [] };
  const b = roundTrip([{ record: record(), replay: original }, { record: old, replay: null }], { ms_profile: '{"name":"Jo","heightCm":170}', ms_voice: 'off' });
  assert.equal(b.entries.length, 2);
  assert.equal(b.entries[0].record.id, undefined);
  assert.deepEqual(b.entries[0].record.views, record().views);
  assert.deepEqual(b.entries[0].replay, original);
  assert.equal(b.entries[1].record.worst_severity, 'C');
  assert.deepEqual(b.settings, { ms_profile: '{"name":"Jo","heightCm":170}', ms_voice: 'off' });
  assert.equal(readBackup(writeBackup([], {}).join('')).entries.length, 0);
});

test('a backup restores workouts, and refuses damaged ones', () => {
  const set = { exercise: 'plank', version: 4, name: 'Forearm plank', set: 1, side: null, view: 'lateral', unit: 'seconds', target: 20, done: 18, checked: true, faults: [{ name: 'Hips dropped', count: 1 }], back: { problem: 'an arm was in front of your back' } };
  const workout = { recorded_at: '2026-01-05T10:00:00.000Z', name: 'Test', sets: [set] };
  const b = readBackup(writeBackup([], {}, [{ ...workout, id: 3 }, { ...workout, sets: [{ ...set, done: 'lots' }] }, { ...workout, recorded_at: 'x' }]).join(''));
  assert.deepEqual([b.workouts, b.skipped], [[workout], 2]);
  assert.deepEqual([newWorkouts(b.workouts, [workout]).length, newWorkouts(b.workouts, []).length], [0, 1]);
  assert.deepEqual(readBackup('{"format":"movementscreen-backup","version":1,"assessments":[]}').workouts, []);
});

test('restoring twice adds nothing the second time', () => {
  const { entries } = roundTrip([{ record: record(), replay: null }]);
  assert.equal(newEntries(entries, []).length, 1);
  assert.equal(newEntries(entries, [record()]).length, 0);
  assert.equal(newEntries([...entries, ...entries], []).length, 1);
});

test('bad files are refused and bad entries dropped', () => {
  assert.throws(() => readBackup('hello'), /isn't a MovementScreen/);
  assert.throws(() => readBackup('{"format":"movementscreen-backup","version":99,"assessments":[]}'), /newer version/);
  const b = roundTrip([{ record: record({ screen_type: 'dance' }), replay: null }, { record: record({ recorded_at: 'soon' }), replay: null }]);
  assert.deepEqual([b.entries.length, b.skipped], [0, 2]);
  const text = writeBackup([{ record: record(), replay: replay() }], {}).join('').replace(/"vis":"[^"]*"/, '"vis":"AAAA"');
  assert.equal(readBackup(text).entries[0].replay, null);
});

test('a tampered backup cannot add HTML', () => {
  const evil = '"><img src=x onerror=alert(1)>';
  const b = roundTrip([{ record: record({ findings: [finding({ name: evil, metric_value: evil })], lead_side: evil }), replay: null }],
    { ms_profile: JSON.stringify({ name: evil }), ms_voice: evil, other: 'x' });
  assert.doesNotMatch(JSON.stringify([b.entries, Object.values(b.settings).map(v => { try { return JSON.parse(v); } catch { return v; } })]), /<|>|\\"/);
  assert.equal('other' in b.settings, false);
});

test('the spreadsheet has a row per recording', () => {
  const lines = writeCsv([record(), record({ views: undefined, findings: [], worst_severity: 'none', pain: { reported: true, areas: ['Knee', 'Hip'] } })], D)
    .replace('\uFEFF', '').trim().split('\r\n');
  assert.equal(lines.length, 3);
  assert.match(lines[0], /^Date,Time,Test,Result,Pain,Reps,Findings,Left knee caving in \(%\),Pelvis tilt \(degrees\)$/);
  assert.match(lines[1], /"Squat, front view",Moderate,No,2,"Left Knee Valgus: moderate, 12% of hip width \(limit 4%\), on 5 of 5 reps, high confidence",12,7$/);
  assert.match(lines[2], /Within normal limits,Knee; Hip,,,,$/);
  assert.match(writeCsv([record({ lead_side: null, findings: [finding({ name: '=HYPERLINK(1)' })] })], D), /"'=HYPERLINK/);
});
