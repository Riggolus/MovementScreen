/**
 * questions.js
 * What a plan needs to know, and which saved answers can still be used.
 */
import { PAIN_AREAS } from '../exercises/schema.js';

/** Asked every time, because these change from day to day. They are never saved. */
export const TODAY = [
  { key: 'health_ok', title: 'Do any of these apply to you?', note: 'Chest pain, fainting or dizziness, unusual breathlessness, or a heart, kidney or metabolic condition (such as diabetes) that a doctor hasn\'t cleared for exercise.', options: [[true, 'None of these'], [false, 'Yes, at least one']] },
  { key: 'pain', title: 'Does anything hurt today?', note: 'Choose every area that hurts.', many: true, none: 'Nothing hurts', options: PAIN_AREAS.map(a => [a, a]) },
];
export const ALWAYS = [
  { key: 'goals', title: 'What do you want most?', note: 'Choose one or two. The first one you tap counts most.', many: true, most: 2, options: [['strength', 'Get stronger'], ['mobility', 'Move more freely'], ['core', 'Stronger core'], ['balance', 'Better balance'], ['endurance', 'Last longer'], ['conditioning', 'Get fitter'], ['power', 'Speed and power']] },
  { key: 'level', title: 'How long have you done strength training?', options: [[1, 'Under 2 months'], [2, '2 months to a year'], [3, 'Over a year']] },
  { key: 'minutes', title: 'How long is a session?', options: [10, 15, 25, 40, 60, 75, 90].map(m => [m, m < 60 ? `${m} minutes` : m === 60 ? '1 hour' : `1 hour ${m - 60}`]) },
  { key: 'days_per_week', title: 'How many days a week?', options: [1, 2, 3, 4, 5].map(d => [d, `${d}`]) },
  { key: 'equipment', title: 'What do you have?', many: true, none: 'None of these', options: [['mat', 'Mat or soft floor'], ['chair', 'Chair'], ['band', 'Band'], ['dumbbell', 'Dumbbells'], ['kettlebell', 'Kettlebell'], ['barbell', 'Barbell'], ['trap bar', 'Trap bar'], ['bench', 'Bench'], ['pull-up bar', 'Pull-up bar']] },
  { key: 'core', title: 'When do you like to train your core?', options: [[0, 'At the end'], [1, 'After the warm-up, 1 set'], [2, 'After the warm-up, 2 sets'], [3, 'After the warm-up, 3 sets']] },
  { key: 'pairs', title: 'Do two or three exercises in turn?', note: 'Supersets and trisets save time. Correctives are easy drills for what your screens found, done while you rest between sets.', start: 'auto', options: [['auto', 'When it helps'], ['correctives', 'Only correctives while I rest'], ['none', 'One exercise at a time']] },
];
/** Questions added later have an answer to start with, so nobody has to go through them all again. */
export const withStarts = answers => ({ ...Object.fromEntries(ALWAYS.filter(q => q.start).map(q => [q.key, q.start])), ...answers });

/** Saved answers, leaving out anything this version doesn't offer. */
export function readAnswers(text) {
  let saved;
  try { saved = JSON.parse(text); } catch { return {}; }
  if (saved === null || typeof saved !== 'object') return {};
  return Object.fromEntries(ALWAYS.filter(({ key, many, most = 99, none, options }) => {
    const known = v => options.some(([value]) => value === v), v = saved[key];
    return many ? Array.isArray(v) && v.every(known) && v.length <= most && (v.length > 0 || none) : known(v);
  }).map(({ key }) => [key, saved[key]]));
}
export const isAnswered = (q, answers) => (q.many && !q.none ? answers[q.key]?.length > 0 : answers[q.key] !== undefined);
