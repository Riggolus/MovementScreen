/**
 * Prints plans for made-up people, to check the rules by reading them.
 *   npm run plans
 */
import fs from 'node:fs';
import { makePlan, workoutItems } from '../static/plans/plan.js';
import { tempoText } from '../static/exercises/dose.js';

const DIR = new URL('../static/exercises/library/', import.meta.url), read = f => JSON.parse(fs.readFileSync(new URL(f, DIR), 'utf8'));
const library = read('index.json').exercises.map(e => read(`${e.id}.json`)), name = id => library.find(e => e.id === id).name;
const base = { format: 1, findings: [], pain: [], health_ok: true, goals: ['strength'], minutes: 25, days_per_week: 3, equipment: ['mat'], level: 1, history: [] };
const f = (code, severity = 'moderate', side = null, more = {}) => ({ code, side, severity, confidence: 'high', seen_in: ['squat'], age_days: 2, ...more });
const good = (exercise, target = 12, n = 2) => ({ exercise, recent: Array.from({ length: n }, () => ({ sets: 2, target, done: target, good_share: 0.95, faults: {}, spare: null })) });
const GYM = ['mat', 'chair', 'bench', 'band', 'dumbbell', 'kettlebell', 'barbell'];

const PEOPLE = [
  ['Beginner, right knee moves inward, 15 minutes, mat only', { minutes: 15, findings: [f('knee_valgus', 'moderate', 'right'), f('short_plank_hold', 'mild', null, { seen_in: ['plank'] })] }],
  ['The same person, second session of the pair', { minutes: 15, session: 2, findings: [f('knee_valgus', 'moderate', 'right'), f('short_plank_hold', 'mild', null, { seen_in: ['plank'] })] }],
  ['Beginner, nothing found, 10 minutes, no equipment', { minutes: 10, equipment: [] }],
  ['Intermediate, strength, dumbbells and a band, core first', { level: 2, equipment: ['mat', 'dumbbell', 'band'], core_first: true, core_first_sets: 2 }],
  ['Intermediate, back rounds in the hinge, full gym', { level: 2, equipment: GYM, findings: [f('back_rounding_hinge', 'severe', null, { seen_in: ['hinge'] })] }],
  ['Intermediate, power, squat form proven, 40 minutes', { level: 2, minutes: 40, goals: ['power', 'strength'], equipment: GYM, history: [good('squat')] }],
  ['Advanced, conditioning with swings, Romanian deadlift proven', { level: 3, goals: ['conditioning', 'strength'], equipment: GYM, history: [good('romanian-deadlift')] }],
  ['Beginner, stiff ankles and short overhead reach, mobility goal', { goals: ['mobility'], findings: [f('restricted_dorsiflexion', 'severe', 'left'), f('shoulder_reach', 'moderate', 'right', { seen_in: ['overhead'] })] }],
  ['Beginner with knee pain, band and mat', { pain: ['Knee'], equipment: ['mat', 'band'] }],
  ['Intermediate with lower back pain, full gym', { level: 2, pain: ['Lower back'], equipment: GYM }],
  ['Intermediate, strength, 75 minutes, full gym, knees move inward and stiff ankles', { level: 2, minutes: 75, equipment: GYM, findings: [f('knee_valgus'), f('heel_rise')] }],
  ['Intermediate, endurance, 40 minutes, trisets', { level: 2, minutes: 40, goals: ['endurance'], equipment: GYM, findings: [f('shoulder_reach', 'moderate', 'right', { seen_in: ['overhead'] })] }],
  ['Advanced, strength, 90 minutes, full gym, nothing found', { level: 3, minutes: 90, equipment: GYM, history: [good('squat'), good('romanian-deadlift')] }],
  ['Beginner, one hour, mat only', { minutes: 60 }],
];

for (const [who, change] of PEOPLE) {
  const plan = makePlan({ ...base, ...change }, library);
  console.log(`\n### ${who}\n`);
  if (plan.status !== 'ok') { console.log(plan.message ?? plan.problems); continue; }
  console.log(`Asked for ${change.minutes ?? base.minutes} minutes, takes about ${plan.minutes}. ${workoutItems(plan, library).length} exercises.\n\n| Part | Exercise | Dose | Rest | Why |\n|---|---|---|---|---|`);
  for (const i of plan.items) {
    const side = library.find(e => e.id === i.exercise).dose.each_side ? ` ${i.drill ? 'one side each time' : 'each side'}${i.first_side ? `, ${i.first_side} first` : ''}` : '';
    console.log(`| ${i.role}${i.group ? ` ${i.group}` : ''}${i.drill ? ', while resting' : ''} | ${name(i.exercise)} | ${i.sets} × ${i.reps ?? `${i.seconds} s`}${side}${i.tempo ? `, ${tempoText(i.tempo)}` : ''} | ${i.rest_s} s | ${i.reason}${i.effort ? ` *${i.effort}*` : ''} |`);
  }
  if (plan.left_out.length) console.log(`\n**Left out**\n${plan.left_out.map(l => `- ${l.name}: ${l.reason}`).join('\n')}`);
  if (plan.advice.length) console.log(`\n**Advice**\n${plan.advice.map(a => `- ${a}`).join('\n')}`);
}
