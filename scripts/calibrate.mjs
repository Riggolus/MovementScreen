/**
 * calibrate.mjs
 * Scores calibration recordings with the code as it is now, and compares the
 * results with what the person said really happened.
 *
 *   npm run calibrate                    every .json file in calibration/
 *   npm run calibrate -- file.json       only these files or folders
 *   npm run calibrate -- --accept        remember today's results as the ones to beat
 *   npm run calibrate -- --all           list every recording, not only the wrong ones
 *
 * Exits with 1 when something that was right at the last --accept is now wrong.
 * Uses the app's default limits, not any the person changed.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { readCalibration } from '../static/calibration/trace.js';
import { rerun } from '../static/calibration/rerun.js';
import { FAULTS, judge, readTruth } from '../static/calibration/truth.js';
import { DEFAULT_THRESHOLDS } from '../static/analysis/thresholds.js';
import { measurementsOf, shortValue, testLabel } from '../static/analysis/progress.js';

const HOME = process.env.CALIBRATION_DIR ?? path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'calibration');
const ACCEPTED = path.join(HOME, 'accepted', 'results.json');
const args = process.argv.slice(2), flags = args.filter(a => a.startsWith('--')), given = args.filter(a => !a.startsWith('--'));
const unknown = flags.filter(f => !['--accept', '--all'].includes(f));
if (unknown.length) { console.error(`Unknown option: ${unknown.join(', ')}`); process.exit(2); }

// ── Reading ───────────────────────────────────────────────
const files = (given.length ? given : [HOME]).flatMap(p => {
  if (!fs.existsSync(p)) return [];
  return fs.statSync(p).isDirectory() ? fs.readdirSync(p).filter(f => f.endsWith('.json')).map(f => path.join(p, f)) : [p];
});
const recordings = new Map();
let unreadable = 0;
for (const file of files) {
  try {
    for (const { record, trace } of readCalibration(fs.readFileSync(file, 'utf8'))) {
      const truth = readTruth(record.truth, record);
      if (!truth) continue;
      // The same recording can be in several exports. The latest answer counts
      const id = `${record.recorded_at} ${record.screen_type}`, old = recordings.get(id);
      if (!old || truth.at >= old.truth.at) recordings.set(id, { id, record, trace, truth });
    }
  } catch (err) { unreadable++; console.error(`Skipped ${file}: ${err.message}`); }
}
if (recordings.size === 0) {
  console.log(`No calibration recordings found. Export them in the app (Settings > Data) and put the files in ${path.normalize(HOME)}`);
  process.exit(unreadable ? 2 : 0);
}

// ── Scoring ───────────────────────────────────────────────
const plainLimits = { ...DEFAULT_THRESHOLDS };
const runs = [...recordings.values()].sort((a, b) => a.id.localeCompare(b.id)).map(rec => {
  const hidden = rec.trace.context.hidden ?? [];
  let now;
  try { now = rerun(rec.record.screen_type, rec.trace, plainLimits); } catch (err) { now = { problem: `the code failed: ${err.message}` }; }
  return { ...rec, now, checks: judge(now, rec.record, rec.truth, hidden), before: judge(rec.record, rec.record, rec.truth, hidden) };
});

const tag = r => `${testLabel(r.record)}, ${r.record.recorded_at.slice(0, 16).replace('T', ' ')}${r.truth.person ? `, person ${r.truth.person}` : ''}`;
const did = r => (r.truth.form === 'fault' ? r.truth.faults.map(k => FAULTS[r.record.screen_type].find(f => f.key === k).label.toLowerCase()).join(' + ') : r.truth.form === 'good' ? 'good form' : 'usual movement');

console.log(`${runs.length} recording${runs.length === 1 ? '' : 's'} from ${new Set(runs.map(r => r.truth.person)).size} person code(s)\n`);
for (const r of runs) {
  if (!flags.includes('--all') && r.checks.every(c => c.ok) && !r.now.problem) continue;
  console.log(`${tag(r)}  [${did(r)}]${r.truth.note ? `  "${r.truth.note}"` : ''}`);
  if (r.now.problem) console.log(`  !     Could not be scored: ${r.now.problem}`);
  for (const c of r.checks) {
    const was = r.before.find(b => b.id === c.id);
    console.log(`  ${c.ok ? 'ok   ' : 'WRONG'} ${c.text}${was && was.ok !== c.ok ? `  (the app got this ${was.ok ? 'right' : 'wrong'} when it was recorded)` : ''}`);
  }
  if (r.checks.length === 0) console.log('  -     Nothing to check it against');
}

// ── Summary ───────────────────────────────────────────────
const kindOf = id => (id.startsWith('reps') ? 'reps' : id.startsWith('fault:') ? 'faults' : id === 'clean' ? 'clean' : 'numbers');
const KINDS = [['reps', 'Reps right'], ['faults', 'Faults noticed'], ['clean', 'No false alarm'], ['numbers', 'Numbers close']];
console.log(`\n${'Test'.padEnd(12)}${KINDS.map(([, l]) => l.padStart(17)).join('')}`);
for (const screen of Object.keys(FAULTS)) {
  const mine = runs.filter(r => r.record.screen_type === screen);
  if (mine.length === 0) continue;
  const share = kind => { const c = mine.flatMap(r => r.checks).filter(x => kindOf(x.id) === kind); return c.length ? `${c.filter(x => x.ok).length} of ${c.length}` : '-'; };
  console.log(screen.padEnd(12) + KINDS.map(([k]) => share(k).padStart(17)).join(''));
}

// What each measurement read when it should and shouldn't have been flagged: where a limit belongs is between them
const spread = new Map();
for (const r of runs) {
  if (r.now.problem || r.truth.form === 'usual') continue;
  for (const m of measurementsOf(r.now, plainLimits).values()) {
    if (m.limit === null) continue;
    const key = `${r.record.screen_type}: ${m.label}`, entry = spread.get(key) ?? { m, limits: new Set(), rows: new Map() };
    entry.limits.add(shortValue(m, m.limit));
    entry.rows.set(did(r), [...(entry.rows.get(did(r)) ?? []), m.value]);
    spread.set(key, entry);
  }
}
if (spread.size) console.log('\nWhat was measured (lowest to highest)');
for (const [key, { m, limits, rows }] of spread) {
  console.log(`  ${key}, flagged ${m.lowerIsWorse ? 'below' : 'above'} ${[...limits].join(' / ')}`);
  for (const [what, values] of rows) {
    const s = [...values].sort((a, b) => a - b);
    console.log(`    ${what}: ${shortValue(m, s[0])}${s.length > 1 ? ` to ${shortValue(m, s.at(-1))}` : ''}  (${s.length})`);
  }
}

// ── Compared with the accepted results ────────────────────
const results = Object.fromEntries(runs.map(r => [r.id, Object.fromEntries(r.checks.map(c => [c.id, c.ok]))]));
let worse = [];
if (fs.existsSync(ACCEPTED)) {
  const accepted = JSON.parse(fs.readFileSync(ACCEPTED, 'utf8'));
  const changed = want => runs.flatMap(r => r.checks.filter(c => c.ok === want && accepted[r.id]?.[c.id] === !want).map(c => `  ${tag(r)}: ${c.text}`));
  const better = changed(true);
  worse = changed(false);
  if (better.length) console.log(`\nFixed since the accepted results:\n${better.join('\n')}`);
  if (worse.length) console.log(`\nBROKEN since the accepted results:\n${worse.join('\n')}`);
  if (!better.length && !worse.length) console.log('\nNothing changed since the accepted results.');
} else if (!flags.includes('--accept')) console.log('\nRun again with --accept to remember these results, so later changes can be compared with them.');

if (flags.includes('--accept')) {
  // Keep earlier results for recordings that aren't part of this run
  const earlier = fs.existsSync(ACCEPTED) ? JSON.parse(fs.readFileSync(ACCEPTED, 'utf8')) : {};
  fs.mkdirSync(path.dirname(ACCEPTED), { recursive: true });
  fs.writeFileSync(ACCEPTED, JSON.stringify({ ...earlier, ...results }, null, 1));
  console.log('\nAccepted. Later runs are compared with these results.');
}
process.exit(unreadable ? 2 : worse.length && !flags.includes('--accept') ? 1 : 0);
