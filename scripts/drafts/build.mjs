/**
 * build.mjs
 * Turns a batch of definitions into drafts the server offers to the admin: node scripts/drafts/build.mjs batch-01
 */
import fs from 'node:fs';
import { PAIN_AREAS, problemsIn } from '../../static/exercises/schema.js';

const at = p => new URL(`../../${p}`, import.meta.url), batch = process.argv[2];
if (!/^batch-\d+$/.test(batch ?? '')) throw new Error('Which batch? For example: batch-01');
const made = new Map(); // a draft can be the parent of the ones after it
const library = id => made.get(id) ?? JSON.parse(fs.readFileSync(at(`static/exercises/library/${id}.json`), 'utf8'));
const { COACHED, GUIDED, STANCES = {} } = await import(`./${batch}.mjs`), { SHOW = {}, CAMERA = {} } = await import(`./${batch.replace('batch', 'camera')}.mjs`).catch(err => { if (err.code === 'ERR_MODULE_NOT_FOUND') return {}; throw err; });

function coached(d) {
  const e = structuredClone(library(d.parent ?? d.like)), { planning: p, guide: g, tracking: t } = e;
  delete e.parent; // copied rules don't make it the same movement
  Object.assign(e, { id: d.id, version: 1, name: d.name, summary: d.summary, review: { status: 'draft' }, ...(d.parent && { parent: d.parent }) });
  Object.assign(p, { level: d.level, easier: d.easier ?? [], harder: d.harder ?? [], helps: [], ...(d.equipment && { equipment: d.equipment }), ...(d.muscles && { muscles: d.muscles }), ...(d.goals && { goals: d.goals }), phase: 'main' });
  if (d.pain) p.avoid_with_pain = [...new Set([...p.avoid_with_pain, ...d.pain])];
  delete g.weight;
  Object.assign(g, { steps: d.steps, safety: d.safety, ...(d.demo && { demo: d.demo }), ...(d.camera && { camera: d.camera }) });
  if (d.without) t.faults = t.faults.filter(f => !d.without.includes(f.id));
  if (d.tracking) Object.assign(t, d.tracking);
  if (d.change) t.faults = t.faults.map(f => ({ ...f, ...d.change[f.id] }));
  if (d.dose) e.dose = d.dose;
  if (d.start) t.start_say = d.start;
  // Hands on a chair leave the body more upright than on the floor
  if (d.lean) t.position.find(c => c.measure === 'trunk_lean').min = d.lean;
  if (!d.both) return e;
  // Both arms at once, so nothing is left or right
  delete e.dose.each_side;
  g.camera = 'Phone at about knee height, 2.5 m away. Stand side-on.';
  return JSON.parse(JSON.stringify(e).replace('Let your {side} arm hang', 'Let your arms hang').replaceAll('elbow up', 'elbows up'));
}
const guided = ([id, name, summary, planning, steps, safety, dose, cues, demo, more = {}]) => ({
  format: 1, id, version: 1, name, summary, coaching: 'guided', review: { status: 'draft' }, planning, guide: { demo, steps, safety }, ...more, dose,
  prompts: [{ at_s: 0, say: cues[0] }, { at_s: Math.round(dose.seconds / 2), say: cues[1] }, { at_s: dose.seconds - 5, say: 'Five more seconds.' }],
});

/** Every view of a demo, and its weights. */
function shown(e) {
  const { demo, wide, hold, weight } = SHOW[e.id] ?? {}, { guide: g } = e;
  if (demo) g.demo = demo;
  if (wide || hold) g.demo = { ...g.demo, ...(wide && { wide }), ...(hold && { hold }) };
  if (weight) g.weight = weight;
  return e;
}
/** One that was only a demo and a timer, with what the camera checks. */
function watched([id, name, summary, planning, steps, safety, dose, cues, demo]) {
  const c = CAMERA[id].as ? { ...CAMERA[CAMERA[id].as], ...CAMERA[id] } : CAMERA[id], from = c.like ? structuredClone(library(c.like)) : null;
  const tracking = from ? from.tracking : { start_say: c.start, ...(c.missed && { missed_say: c.missed }), ...c.more, position: c.position, ...(c.reps && { reps: c.reps }), faults: c.faults };
  if (c.start) tracking.start_say = c.start;
  const own = c.dose ?? dose, held = !!own.seconds;
  return { format: 1, id, version: 1, name, summary, coaching: 'coached', review: { status: 'draft' }, planning, guide: { demo, views: c.views ?? from.guide.views, camera: c.camera ?? from.guide.camera, steps, safety }, dose: own, tracking: structuredClone(tracking),
    ...(held && { prompts: [{ at_s: Math.round(own.seconds / 2), say: cues[1] }, { at_s: own.seconds - 5, say: 'Five more seconds.' }] }) };
}
const keep = (like, exercise) => { made.set(exercise.id, shown(exercise)); return { like, exercise }; };
// A parent is made before its variations, and comes before them in the list
const first = GUIDED.map(d => (CAMERA[d[0]] ? keep(CAMERA[d[0]].like ?? d[0], watched(d)) : { like: null, exercise: shown(guided(d)) }));
const rest = COACHED.map(d => keep(d.parent ?? (d.tracking ? d.id : d.like), coached(d)));
const drafts = [...rest.filter(x => !first.some(f => f.exercise.id === x.exercise.parent)), ...first.flatMap(f => [f, ...rest.filter(x => x.exercise.parent === f.exercise.id)])];
const unknown = [...Object.keys(SHOW), ...Object.keys(CAMERA)].filter(id => !drafts.some(d => d.exercise.id === id));
if (unknown.length) throw new Error(`Not in the batch: ${unknown}`);
for (const { exercise: { id, planning: p } } of drafts) { delete p.family; delete p.stance; const [family, stance] = STANCES[id] ?? []; Object.assign(p, family && { family }, stance && { stance }); }
// In the order the edit form uses, so saving without a change changes nothing
for (const { exercise: { planning: p } } of drafts) p.avoid_with_pain = PAIN_AREAS.filter(a => p.avoid_with_pain.includes(a));
const bad = drafts.map(d => [d.exercise.id, problemsIn(d.exercise)]).filter(([, p]) => p.length);
if (bad.length) { console.error(bad); process.exit(1); }
const text = `${JSON.stringify({ drafts }, null, 1).replace(/\[\s+(-?[\d.]+),\s+(-?[\d.]+)\s+\]/g, '[$1, $2]')}\n`;
if (process.argv[3] === '--print') process.stdout.write(text); // for the test
else {
  fs.writeFileSync(at(`backend/drafts/${batch}.json`), text);
  console.log(`${drafts.length} drafts, ${drafts.filter(d => d.like).length} coached by the camera`);
}
