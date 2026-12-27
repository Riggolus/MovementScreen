/**
 * truth.js
 * What really happened in a recording, as told by the person, and whether a
 * result agrees with it.
 */
import { shownPercent } from '../spine/baseline.js';

const finding = pattern => r => r.findings.some(f => pattern.test(f.name));
const F = (key, label, view, test) => ({ key, label, view, seen: test instanceof RegExp ? finding(test) : test });
const roundedSquat = r => r.views.some(v => shownPercent(v.spine?.total ?? 0) >= 40); // same line as the hinge rating

/** Things to do on purpose, and how the app should notice. `view` is the camera view that can show it. */
export const FAULTS = {
  squat: [
    F('knees', 'Let my knees cave in', 'anterior', /Knee Valgus/), F('shift', 'Shifted my hips to one side', 'anterior', /Hip Lateral Shift/),
    F('side', 'Bent sideways', 'anterior', /Lateral Trunk Flexion/),
    F('shallow', 'Stopped high', 'anterior', r => r.worst_severity === 'not_assessable' || finding(/Squat Depth/)(r)),
    F('lean', 'Leaned far forward', 'lateral', /Forward Trunk Lean/), F('heels', 'Lifted my heels', 'lateral', /Heel Rise/),
    F('round', 'Rounded my back', 'lateral', roundedSquat),
  ],
  lunge: [
    F('knees', 'Let my knee cave in', 'anterior', /Knee Valgus/), F('side', 'Bent sideways', 'anterior', /Lateral Trunk Flexion/),
    F('drop', 'Dropped one hip', 'anterior', /Pelvic Tilt/), F('lean', 'Leaned forward', 'lateral', /Forward Trunk Lean/),
  ],
  overhead: [
    F('side', 'Bent sideways', 'anterior', /Lateral Trunk Flexion/), F('short', 'Stopped my arms short', 'lateral', /Shoulder Reach Limited/),
    F('arch', 'Leaned back', 'lateral', /Back Arching/), F('elbows', 'Bent my elbows', 'lateral', /Bent Elbows/),
  ],
  hinge:  [F('round', 'Rounded my back', 'lateral', /Back Rounding/), F('shallow', 'Barely bent forward', 'lateral', /Shallow Hip Hinge/)],
  plank:  [F('low', 'Let my hips sag', 'lateral', /Hips Low/), F('high', 'Held my hips too high', 'lateral', /Hips High/)],
  catcow: [F('small', 'Barely moved my back', 'lateral', /Limited Back Movement/)],
};
export const faultsFor = r => {
  const seen = new Set((r.views ?? []).map(v => v.angle));
  return (FAULTS[r.screen_type] ?? []).filter(f => seen.has(f.view));
};

// How far off still counts as right. Measuring a joint by hand is itself only good to about 5 degrees
const MEASURED = {
  overhead: [{ key: 'reachDegrees', label: 'arm height', unit: '°', within: 8 }],
  hinge:    [{ key: 'hingeLean', label: 'Forward bend', unit: '°', within: 8 }],
  plank:    [{ key: 'plankHold', label: 'Time held', unit: ' s', within: 3 }],
};
/** Values the person may have measured themselves. */
export const measuredFor = r => (r.views ?? []).flatMap((v, i) => (v.angle !== 'lateral' ? [] : (MEASURED[r.screen_type] ?? [])
  .map(m => ({ ...m, id: `${i}:${m.key}`, view: i, label: r.screen_type === 'overhead' ? `${v.near_side === 'right' ? 'Right' : 'Left'} ${m.label}` : m.label }))));
export const countsReps = screen => screen !== 'plank' && screen !== 'gait';

export const FORMS = {
  good:  'Good form, nothing should be flagged',
  usual: 'My usual movement, not sure',
  fault: 'I did something on purpose',
};

const plain = (v, max) => String(v ?? '').replace(/[\u0000-\u001f\u007f-\u009f]/g, ' ').slice(0, max); // the script prints these
const count = v => (Number.isInteger(v) && v >= 0 && v <= 100 ? v : null);
/** Only what the rest of the code can rely on, or null. */
export function readTruth(raw, record) {
  if (!raw || !(raw.form in FORMS)) return null;
  const known = faultsFor(record).map(f => f.key), measured = raw.measured ?? {};
  return {
    form: raw.form,
    faults: raw.form === 'fault' && Array.isArray(raw.faults) ? raw.faults.filter(k => known.includes(k)) : [],
    reps: (record.views ?? []).map((_, i) => count(raw.reps?.[i])),
    measured: Object.fromEntries(measuredFor(record).filter(m => Number.isFinite(measured[m.id])).map(m => [m.id, measured[m.id]])),
    note: plain(raw.note, 200), person: plain(raw.person, 12), at: plain(raw.at, 30),
  };
}

/**
 * @param {Object} result - an assessment, or {problem}
 * @param {Object} record - the recording it was made from, which the truth describes
 * @param {string[]} [hidden] - findings switched off in the app, which can't be false alarms
 * @returns {{id: string, ok: boolean, text: string}[]}
 */
export function judge(result, record, truth, hidden = []) {
  const checks = [], add = (id, ok, text) => checks.push({ id, ok, text });
  const failed = !!result.problem;
  const viewName = i => (record.views.length > 1 ? ` (${record.views[i].label.toLowerCase()})` : '');
  if (countsReps(record.screen_type)) truth.reps.forEach((want, i) => {
    if (want === null) return;
    const got = failed ? 0 : result.views[i]?.reps.length ?? 0;
    add(`reps${i}`, got === want, `${got} of ${want} reps counted${viewName(i)}`);
  });
  for (const key of truth.faults) {
    const fault = FAULTS[record.screen_type].find(f => f.key === key), ok = !failed && fault.seen(result);
    add(`fault:${key}`, ok, `${ok ? 'Noticed' : 'Missed'}: ${fault.label.toLowerCase()}`);
  }
  if (truth.form === 'good') {
    // A short plank is still a good plank
    const extra = failed ? [] : result.findings.filter(f => !hidden.some(h => f.name.includes(h)) && !/Short Plank Hold/.test(f.name)).map(f => f.name);
    const unrated = failed ? result.problem : result.worst_severity === 'not_assessable' ? result.not_assessable_reason : null;
    add('clean', extra.length === 0 && !unrated, unrated ? `Not rated: ${unrated}` : extra.length ? `False alarm: ${extra.join(', ')}` : 'Nothing flagged, as expected');
  }
  for (const m of measuredFor(record)) {
    const want = truth.measured[m.id], got = failed ? NaN : result.views[m.view]?.metrics[m.key];
    if (want === undefined) continue;
    add(m.id, Math.abs(got - want) <= m.within, `${m.label}: ${Number.isFinite(got) ? Math.round(got) + m.unit : 'not measured'}, really ${want}${m.unit}`);
  }
  return checks;
}
