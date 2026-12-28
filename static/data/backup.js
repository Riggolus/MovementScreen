/**
 * backup.js
 * The backup file, and the spreadsheet export. No storage access in here.
 */
import { RATING_LABEL, formatMeasurement, repsText } from '../analysis/ratings.js';
import { measurementsOf, testLabel } from '../analysis/progress.js';
import { BACK_POINTS } from '../replay/replay_data.js';
import { toBase64, fromBase64 } from './binary.js';
import { isShape } from '../spine/back_shape.js';
import { readWorkout } from '../exercises/history.js';

const FORMAT = 'movementscreen-backup';
const VERSION = 1;
const JOINTS = 33;

// ── Replays as text ───────────────────────────────────────
const TYPES = { t: Uint32Array, xy: Int16Array, vis: Uint8Array };
const BACK_TYPES = { backT: Uint32Array, backXY: Int16Array, backTotal: Int16Array }; // only when the back was followed

const packReplay = replay => ({
  version: replay.version,
  segments: replay.segments.map(s => ({ ...s, ...Object.fromEntries(Object.keys({ ...TYPES, ...(s.backT && BACK_TYPES) }).map(k => [k, toBase64(s[k])])) })),
});

/** The back line, or nothing if it's missing or damaged. The rest still plays without it. */
function unpackBack(s) {
  try {
    const out = Object.fromEntries(Object.entries(BACK_TYPES).map(([key, Type]) => [key, fromBase64(s[key], Type)])), n = out.backT.length;
    return n > 0 && out.backTotal.length === n && out.backXY.length === n * BACK_POINTS * 2 ? out : {};
  } catch { return {}; }
}

/** Null if anything about it is off: a lost replay beats a broken page. */
function unpackReplay(replay) {
  try {
    const segments = replay.segments.map(s => {
      const out = { aspect: s.aspect, mirrored: !!s.mirrored };
      for (const [key, Type] of Object.entries(TYPES)) out[key] = fromBase64(s[key], Type);
      const n = out.t.length;
      if (!(s.aspect > 0) || out.xy.length !== n * JOINTS * 2 || out.vis.length !== n * JOINTS) throw new Error('Bad replay');
      return { ...out, ...unpackBack(s) };
    });
    return { version: 1, segments };
  } catch { return null; }
}

// ── Writing ───────────────────────────────────────────────
/**
 * @param {{record: Object, replay: Object|null}[]} entries
 * @param {Object} settings - localStorage keys and values
 * @param {Object[]} [workouts]
 * @returns {string[]} pieces of the file, for a Blob
 */
export function writeBackup(entries, settings, workouts = [], now = new Date()) {
  const head = JSON.stringify({ format: FORMAT, version: VERSION, created_at: now.toISOString(), settings, workouts: workouts.map(({ id, ...w }) => w) }).slice(0, -1);
  const items = entries.map(({ record, replay }, i) =>
    (i ? ',\n' : '') + JSON.stringify({ record, replay: replay && packReplay(replay) }));
  return [head, ',"assessments":[\n', ...items, '\n]}'];
}

// ── Reading ───────────────────────────────────────────────
// Saved text is shown as HTML, so a tampered file must not be able to add any.
const cleanText = s => s.replace(/[<>"`]/g, '');
function clean(value) {
  if (typeof value === 'string') return cleanText(value);
  if (Array.isArray(value)) return value.map(clean);
  if (value && typeof value === 'object') return Object.fromEntries(Object.entries(value).map(([k, v]) => [cleanText(k), clean(v)]));
  return value;
}
function cleanSetting(text) {
  try { return JSON.stringify(clean(JSON.parse(text))); } catch { return cleanText(text); }
}

const SCREENS = ['squat', 'lunge', 'overhead', 'gait', 'hinge', 'plank', 'catcow'];
const SEVERITIES = ['none', 'mild', 'moderate', 'severe', 'not_assessable', 'measured', 'A', 'B', 'C', 'D', 'E', 'F'];
const list = v => (Array.isArray(v) ? v.filter(x => x && typeof x === 'object') : []);
const named = v => list(v).filter(x => typeof x.name === 'string');
const numbers = v => Object.fromEntries(Object.entries(v ?? {}).filter(([, n]) => Number.isFinite(n)));

/** A record the rest of the app can rely on, or null. */
function readRecord(raw) {
  if (!raw || !SCREENS.includes(raw.screen_type) || !SEVERITIES.includes(raw.worst_severity)) return null;
  if (typeof raw.recorded_at !== 'string' || Number.isNaN(Date.parse(raw.recorded_at))) return null;
  const { id, ...rest } = clean(raw); // ids are given out again by this device
  const rated = f => SEVERITIES.includes(f.severity);
  const findings = named(rest.findings).filter(rated)
    .map(f => ({ ...f, confidence: Array.isArray(f.confidence?.reasons) && typeof f.confidence.level === 'string' ? f.confidence : undefined }));
  return {
    ...rest,
    findings,
    stats: named(rest.stats).filter(s => typeof s.field === 'string' && [s.min, s.max, s.mean].every(Number.isFinite)),
    limits: rest.limits && typeof rest.limits === 'object' ? numbers(rest.limits) : undefined,
    one_off: named(rest.one_off),
    pain: rest.pain && typeof rest.pain === 'object'
      ? { reported: !!rest.pain.reported, areas: Array.isArray(rest.pain.areas) ? rest.pain.areas.map(String) : [] } : undefined,
    skipped_views: Array.isArray(rest.skipped_views) ? rest.skipped_views.map(String) : undefined,
    views: rest.views && list(rest.views).map(v => ({
      label: String(v.label), angle: v.angle, near_side: v.near_side ?? null, metrics: numbers(v.metrics),
      reps: list(v.reps).filter(r => [r.start, r.end, r.bottom].every(Number.isFinite))
        .map(r => ({ start: r.start, end: r.end, bottom: r.bottom, findings: named(r.findings).filter(rated) })),
      ...(readRounding(v.spine) && { spine: readRounding(v.spine) }),
      ...(list(v.back_shapes).some(isShape) && { back_shapes: list(v.back_shapes).filter(isShape) }),
    })),
  };
}

/**
 * @param {string} text - contents of the chosen file
 * @returns {{createdAt: string, entries: {record, replay}[], workouts: Object[], settings: Object, skipped: number}}
 * @throws with a message for the user when the file can't be used
 */
export function readBackup(text) {
  let data;
  try { data = JSON.parse(text); } catch { /* reported below */ }
  if (data?.format !== FORMAT || !Array.isArray(data.assessments)) throw new Error("This isn't a MovementScreen backup file.");
  if (data.version > VERSION) throw new Error('This backup was made by a newer version of the app. Update the app and try again.');
  const read = data.assessments.map(a => ({ record: readRecord(a?.record), replay: a?.replay ? unpackReplay(a.replay) : null }));
  const entries = read.filter(e => e.record);
  const saved = list(data.workouts), workouts = saved.map(w => readWorkout(clean(w))).filter(Boolean);
  return {
    createdAt: Number.isNaN(Date.parse(data.created_at)) ? null : data.created_at,
    entries,
    workouts,
    settings: Object.fromEntries(Object.entries(data.settings ?? {})
      .filter(([k, v]) => /^ms_[a-z0-9_]+$/.test(k) && typeof v === 'string').map(([k, v]) => [k, cleanSetting(v)])),
    skipped: read.length - entries.length + saved.length - workouts.length,
  };
}

const identity = r => `${r.recorded_at}|${r.screen_type}`;
/** Entries that aren't on this device yet. */
export function newEntries(entries, existing) {
  const seen = new Set(existing.map(identity));
  return entries.filter(({ record }) => !seen.has(identity(record)) && seen.add(identity(record)));
}

const sameWorkout = w => `${w.recorded_at}|${w.name}`;
/** Workouts that aren't on this device yet. */
export function newWorkouts(workouts, existing) {
  const seen = new Set(existing.map(sameWorkout));
  return workouts.filter(w => !seen.has(sameWorkout(w)) && seen.add(sameWorkout(w)));
}

/** Percentages from baseline.js, or null for anything unexpected. */
function readRounding(s) {
  const percent = v => (Number.isFinite(v) ? v : null);
  if (typeof s?.problem === 'string') return { problem: s.problem };
  if (!Number.isFinite(s?.total) || !Array.isArray(s.reps)) return null;
  return { total: s.total, lower: percent(s.lower), upper: percent(s.upper), reps: s.reps.map(percent) };
}

// ── Spreadsheet ───────────────────────────────────────────
function cell(value) {
  if (value == null) return '';
  if (typeof value === 'number') return String(value);
  // A leading = + - @ would run as a formula
  const text = /^[=+\-@\t\r]/.test(value) ? `'${value}` : value;
  return /[",\n\r]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

const findingText = f => [`${f.name}: ${RATING_LABEL[f.severity].toLowerCase()}`, formatMeasurement(f), repsText(f).toLowerCase(),
  f.confidence && `${f.confidence.level} confidence`].filter(Boolean).join(', ');

/** One row per recording, newest first, with a column for every measurement. */
export function writeCsv(assessments, thresholds) {
  const rows = assessments.map(a => ({ a, values: [...measurementsOf(a, thresholds).values()] }));
  const whole = m => m.unit.includes('(deg)') || m.unit === 'seconds';
  const heading = m => `${m.label} (${m.unit === 'seconds' ? 'seconds' : whole(m) ? 'degrees' : '%'})`;
  const measures = [...new Set(rows.flatMap(r => r.values.map(heading)))];
  const pad = n => String(n).padStart(2, '0');
  const lines = [['Date', 'Time', 'Test', 'Result', 'Pain', 'Reps', 'Findings', ...measures]];
  for (const { a, values } of rows) {
    const d = new Date(a.recorded_at);
    const byHeading = new Map(values.map(m => [heading(m), Math.round(m.value * (whole(m) ? 1 : 100) * 10) / 10]));
    lines.push([
      `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`, `${pad(d.getHours())}:${pad(d.getMinutes())}`,
      testLabel(a), RATING_LABEL[a.worst_severity],
      !a.pain ? 'Not asked' : a.pain.reported ? a.pain.areas.join('; ') || 'Yes' : 'No',
      (a.views ?? []).reduce((n, v) => n + v.reps.length, 0) || null,
      a.findings.map(findingText).join('; '),
      ...measures.map(m => byHeading.get(m)),
    ]);
  }
  // The leading mark makes Excel read ° and · correctly
  return `\uFEFF${lines.map(l => l.map(cell).join(',')).join('\r\n')}\r\n`;
}
