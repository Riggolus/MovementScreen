/**
 * draft_edit.js
 * What the coach can change about a draft, and the check before it's sent. The server
 * takes only these parts from it (backend/drafts.py). No page needed, so tests can use it.
 */
import { problemsIn } from '../exercises/schema.js';

const lines = text => text.split('\n').map(s => s.trim()).filter(Boolean);
const hasNumber = f => typeof (f.over ?? f.under) === 'number';

/** What each limit measures, in words. `share` ones are kept as 0.85 and shown as 85%. */
const LIMIT = {
  arm_pull: ['Elbow height', true], elbow_up: ['How far down', true], hands_up: ['Hand height, as a share of the trunk', true], hands_uneven: ['Hands uneven, as a share of the trunk', true],
  hip_drop: ['How far down, as a share of standing height', true], knee_inside: ['Knee inside the foot, as a share of the trunk', true], knee_outside: ['Knee outside the toes, as a share of the trunk', true],
  back_change: ['Change in the bend of the back'], hip_bend: ['Bend at the hips'], hip_sag: ['Hips below the body line'], knee_bend: ['Bend at the knees'], trunk_lean: ['Lean of the trunk'], trunk_rise: ['Trunk lifted by'],
  elbow_bend: ['Bend at the elbows'], arm_raise: ['Upper arm from the trunk'], arm_lower: ['Upper arm down from overhead'], forearm_tilt: ['Forearm away from vertical'], arms_out: ['Arms out to the side'], arms_high: ['Arms out to the side'],
  reach: ['Hands in front, as a share of the trunk', true], hand_up: ['Hand height, as a share of the trunk', true], hips_up: ['Hips above the shoulders, as a share of the trunk', true], hips_low: ['How far down, as a share of standing height', true],
  hands_out: ['Hands in front of the feet, as a share of the trunk', true], hands_speed: ['Speed of the hands, as a share of the trunk each second', true], hands_apart: ['Distance between the hands, as a share of shoulder width', true],
  stand_up: ['Knee straightened from a right angle'], hip_open: ['Thigh opened from a right angle'], hip_close: ['Thigh past a right angle, towards the trunk'], hips_rise: ['Hip height, where 100% is level with the shoulders', true], foot_lift: ['Foot height, as a share of the trunk', true], hip_fall: ['Other hip lower by'], knees_over: ['Knees to the side, as a share of the trunk', true],
  tilt: ['Lean to the side'], legs_apart: ['Angle between the legs'], knees_apart: ['Distance between the knees, as a share of the trunk', true], feet_apart: ['Distance between the feet, as a share of the trunk', true], hip_sag_knees: ['Hips below the body line'], plank_sag: ['Hips below the body line in the plank'], hip_lift: ['Hips above the body line'],
};
const about = f => LIMIT[f.measure.replace(/_(\{side\}|left|right|both)$/, '')] ?? [f.measure.replaceAll('_', ' ')];

/** @returns {{text: string, unit: string, value: number|null}} value is null when the limit is the same as in the screening */
export function limitOf(f) {
  const [what, share] = about(f), limit = f.over ?? f.under, word = f.over !== undefined ? 'over' : 'under';
  if (!hasNumber(f)) return { text: 'Uses the same limit as the screening', unit: '', value: null };
  const value = share ? Math.round(limit * 1000) / 10 : limit, unit = share ? '%' : '°';
  return { text: `${what} ${word}`, unit, value };
}

/** What the form starts with. */
export const fieldsOf = e => ({
  name: e.name, summary: e.summary, steps: e.guide.steps.join('\n'), safety: e.guide.safety, camera: e.guide.camera ?? null, level: e.planning.level, pain: e.planning.avoid_with_pain,
  sets: e.dose.sets, amount: e.dose.reps ?? e.dose.seconds, rest: e.dose.rest_s, start: e.tracking?.start_say ?? null, prompts: (e.prompts ?? []).map(p => p.say),
  faults: (e.tracking?.faults ?? []).map(f => ({ name: f.name, cue: f.cue, limit: limitOf(f).value })),
});

/** @returns {{exercise: Object, problem: string|null}} the exercise with the form's answers, and what to fix */
export function withFields(stored, f) {
  const e = structuredClone(stored), was = stored.dose.seconds;
  Object.assign(e, { name: f.name.trim(), summary: f.summary.trim() });
  Object.assign(e.planning, { level: Number(f.level), avoid_with_pain: f.pain });
  Object.assign(e.guide, { steps: lines(f.steps), safety: f.safety.trim(), ...(f.camera !== null && { camera: f.camera.trim() }) });
  Object.assign(e.dose, { sets: Number(f.sets), rest_s: Number(f.rest), [was === undefined ? 'reps' : 'seconds']: Number(f.amount) });
  // The last line keeps its distance from the end, and the others their share of the time
  e.prompts?.forEach((p, i) => {
    p.say = f.prompts[i].trim();
    if (e.dose.seconds !== was) p.at_s = Math.max(0, was - p.at_s <= 5 ? e.dose.seconds - (was - p.at_s) : Math.round((p.at_s * e.dose.seconds) / was));
  });
  if (e.tracking) e.tracking.start_say = f.start.trim();
  e.tracking?.faults.forEach((fault, i) => {
    const given = f.faults[i], shown = limitOf(fault);
    Object.assign(fault, { name: given.name.trim(), cue: given.cue.trim() });
    if (shown.value === null || Number(given.limit) === shown.value) return;
    fault[fault.over !== undefined ? 'over' : 'under'] = given.limit === '' ? NaN : shown.unit === '%' ? Number(given.limit) / 100 : Number(given.limit);
  });
  return { exercise: e, problem: problemWith(e, f) };
}

function problemWith(e, f) {
  if (!e.name || e.name.length > 60) return 'The name needs 1 to 60 characters.';
  if (!e.summary || e.summary.length > 200) return 'The summary needs 1 to 200 characters.';
  if (!e.guide.steps.length || e.guide.steps.length > 8) return 'Write 1 to 8 steps, one on each line.';
  if (e.dose.seconds !== undefined && !(e.dose.seconds >= 15)) return 'A timed exercise needs at least 15 seconds.';
  if (f.faults.some((x, i) => limitOf(e.tracking.faults[i]).value !== null && (x.limit === '' || !Number.isFinite(Number(x.limit))))) return 'Every limit needs a number.';
  const said = [e.name, e.summary, ...e.guide.steps, e.guide.safety, e.guide.camera, e.tracking?.start_say, ...(e.prompts ?? []).map(p => p.say), ...(e.tracking?.faults ?? []).flatMap(x => [x.name, x.cue])].filter(s => s !== undefined);
  if (said.some(s => !s)) return 'Something is empty. Fill in every box.';
  if (said.some(s => s.length > 600)) return 'One of the boxes is too long. Use up to 600 characters.';
  const odd = said.join(' ').replace(/\{(side|Side|other_side)\}/g, (all) => (e.dose.each_side ? '' : all)).match(/\{[^}]*\}?/);
  if (odd) return e.dose.each_side ? `${odd[0]} isn't known. Use {side}, {Side} or {other_side}.` : `${odd[0]} only works in exercises done one side at a time.`;
  const problems = problemsIn(e);
  return problems.length ? `This can't be used yet: ${problems[0]}.` : null;
}
