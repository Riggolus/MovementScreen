/**
 * schema.js
 * The exercise format, and the check every exercise must pass before it's used.
 * Files may come from a server later, so nothing in them is trusted: they hold
 * data only, and anything this version of the app can't do is refused.
 *
 * {
 *   format, id, version, name, summary,
 *   coaching: 'coached' | 'counted' | 'guided',
 *   review:   { status: 'draft' | 'reviewed', by },
 *   planning: { goals, equipment, muscles, level, easier, harder, avoid_with_pain, helps },
 *   guide:    { demo, steps, camera?, views?, safety },
 *   dose:     { sets, reps | seconds, each_side?, rest_s },
 *   tracking: { start_say, position, reps?, faults? }   coached and counted only
 *   prompts:  [{ at_s, say }]                           timed exercises and holds
 * Any words may use {side} and {other_side} when the dose is for each side.
 * }
 *
 * tracking.position  what must be true to start (and to stay in a hold): [{ measure, min?, max?, say, view?, if_seen? }]
 *                    if_seen: skip the check while that part of the body is hidden
 * tracking.feet_optional  true when a side-on hold can be judged without seeing the feet
 * tracking.reps      per view: { measure, down_at, up_at, tried_at }, where a bigger value is deeper
 * tracking.faults    most important first: { id, name, cue, measure, over | under, during }
 *                    `now` is an optional cue of a few words, said during the rep
 *                    during: 'bottom' of the rep, its 'peak', or 'hold'. A limit is a number
 *                    or the name of a screening limit, so both always agree. A minus sign in
 *                    front means the other direction. `unless` names an earlier fault that
 *                    already covers this one.
 */
import { MEASURES } from './measures.js';
import { DEFAULT_THRESHOLDS } from '../analysis/thresholds.js';

export const FORMAT = 1;
export const COACHING = ['coached', 'counted', 'guided'];
export const GOALS = ['strength', 'mobility', 'core', 'balance', 'endurance'];
export const EQUIPMENT = ['mat', 'chair', 'bench', 'band', 'dumbbell', 'kettlebell', 'barbell', 'pull-up bar'];
export const PAIN_AREAS = ['Foot or ankle', 'Knee', 'Hip', 'Lower back', 'Upper back or neck', 'Shoulder', 'Other'];
export const SCENES = ['squat', 'lunge', 'overhead', 'hinge', 'plank', 'catcow'];
const VIEWS = ['anterior', 'lateral'], DURING = ['bottom', 'peak', 'hold'];
const LIMBS = ['trunk', 'nearArm', 'farArm', 'nearLeg', 'farLeg'];

const own = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
const isObject = v => v !== null && typeof v === 'object' && !Array.isArray(v);
const isText = v => typeof v === 'string' && v.trim() !== '' && v.length <= 600;
const isNumber = v => typeof v === 'number' && Number.isFinite(v);
const isPoint = p => Array.isArray(p) && p.length === 2 && p.every(isNumber);
export const isId = v => typeof v === 'string' && /^[a-z0-9]+(-[a-z0-9]+)*$/.test(v);

/** @returns {string[]} what is wrong with it; empty when it's fine */
export function problemsIn(ex) {
  if (!isObject(ex)) return ['not an exercise'];
  if (ex.format !== FORMAT) return [`format must be ${FORMAT}`];
  const problems = [], need = (ok, what) => { if (!ok) problems.push(what); return !!ok; };
  const part = name => (need(isObject(ex[name]), `${name} is missing`) ? ex[name] : {});
  const list = (v, ok, what, min = 0) => need(Array.isArray(v) && v.length >= min && v.every(ok), what);
  const count = (v, max) => Number.isInteger(v) && v >= 1 && v <= max;

  need(isId(ex.id), 'id must be lower-case words joined by hyphens');
  need(count(ex.version, 1e6), 'version must be a whole number from 1');
  need(isText(ex.name), 'name is missing');
  need(isText(ex.summary), 'summary is missing');
  need(COACHING.includes(ex.coaching), `coaching must be one of ${COACHING.join(', ')}`);
  const review = part('review');
  need(review.status === 'draft' || (review.status === 'reviewed' && isText(review.by)), 'review must be draft, or reviewed with who reviewed it');

  const plan = part('planning');
  list(plan.goals, g => GOALS.includes(g), 'planning.goals has an unknown goal', 1);
  list(plan.equipment, e => EQUIPMENT.includes(e), 'planning.equipment has unknown equipment');
  list(plan.muscles, isText, 'planning.muscles is missing', 1);
  need(count(plan.level, 3), 'planning.level must be 1, 2 or 3');
  for (const k of ['easier', 'harder']) list(plan[k], isId, `planning.${k} must list exercise ids`);
  list(plan.avoid_with_pain, a => PAIN_AREAS.includes(a), 'planning.avoid_with_pain has an unknown area');
  list(plan.helps, isText, 'planning.helps must list screening findings');

  const guide = part('guide'), guided = ex.coaching === 'guided';
  list(guide.steps, isText, 'guide.steps is missing', 1);
  need(isText(guide.safety), 'guide.safety is missing');
  const demo = guide.demo;
  need(isObject(demo) && (SCENES.includes(demo.scene) || (isNumber(demo.seconds) && demo.seconds >= 1 && Array.isArray(demo.poses) && demo.poses.length === 2
    && demo.poses.every(p => isObject(p) && isPoint(p.head) && LIMBS.every(l => Array.isArray(p[l]) && p[l].every(isPoint)))
    && LIMBS.every(l => demo.poses[0][l].length === demo.poses[1][l].length))), 'guide.demo needs a known scene, or two matching poses');

  const dose = part('dose');
  need(count(dose.sets, 10), 'dose.sets must be 1 to 10');
  need(isNumber(dose.rest_s) && dose.rest_s >= 0 && dose.rest_s <= 600, 'dose.rest_s must be 0 to 600');
  need(own(dose, 'reps') !== own(dose, 'seconds'), 'dose needs either reps or seconds');
  need(own(dose, 'reps') ? count(dose.reps, 100) : count(dose.seconds, 600), 'dose.reps or dose.seconds is out of range');

  if (guided || own(ex, 'prompts')) list(ex.prompts, p => isObject(p) && isNumber(p.at_s) && p.at_s >= 0 && p.at_s < dose.seconds && isText(p.say), 'prompts must each have a time within the hold and something to say', 1);
  if (guided) {
    need(own(dose, 'seconds'), 'a guided exercise is timed, so dose needs seconds');
    need(!own(ex, 'tracking'), "a guided exercise isn't tracked");
    return problems;
  }

  // ── Tracked by the camera ──
  need(isText(guide.camera), 'guide.camera is missing');
  const views = list(guide.views, v => VIEWS.includes(v), 'guide.views is missing', 1) ? guide.views : [];
  need(!dose.each_side || own(dose, 'seconds'), 'each_side is only supported for timed exercises so far');
  const track = part('tracking'), measureIn = (m, view) => own(MEASURES, m) && MEASURES[m].views.includes(view);
  need(isText(track.start_say), 'tracking.start_say is missing');
  need(track.feet_optional === undefined || (typeof track.feet_optional === 'boolean' && own(dose, 'seconds')), 'tracking.feet_optional is only for holds');
  list(track.position, c => isObject(c) && own(MEASURES, c.measure) && isText(c.say) && (isNumber(c.min) || isNumber(c.max))
    && (c.view === undefined ? views : [c.view]).every(v => measureIn(c.measure, v)), 'tracking.position has a check this app cannot make');
  if (own(dose, 'reps')) {
    for (const v of views) {
      const r = track.reps?.[v];
      need(isObject(r) && measureIn(r.measure, v) && [r.tried_at, r.up_at, r.down_at].every(isNumber) && r.tried_at < r.up_at && r.up_at < r.down_at,
        `tracking.reps.${v} needs a measure and tried_at < up_at < down_at`);
    }
  } else need(Array.isArray(track.position) && track.position.length > 0, 'a hold needs tracking.position');

  const faults = track.faults ?? [];
  need(ex.coaching !== 'coached' || faults.length > 0, 'a coached exercise needs tracking.faults');
  list(faults, f => {
    if (!isObject(f)) return false;
    const limit = own(f, 'over') ? f.over : f.under;
    return isId(f.id) && isText(f.name) && isText(f.cue) && own(MEASURES, f.measure) && views.some(v => measureIn(f.measure, v))
      && own(f, 'over') !== own(f, 'under') && (isNumber(limit) || (typeof limit === 'string' && own(DEFAULT_THRESHOLDS, limit.replace(/^-/, ''))))
      && (f.unless === undefined || faults.slice(0, faults.indexOf(f)).some(o => o.id === f.unless))
      && (f.now === undefined || (isText(f.now) && f.now.length <= 24 && f.during === 'bottom'))
      && DURING.includes(f.during) && (f.during === 'hold') === own(dose, 'seconds');
  }, 'tracking.faults has a fault this app cannot check');
  if (Array.isArray(faults)) need(new Set(faults.map(f => f?.id)).size === faults.length, 'fault ids must be different');
  return problems;
}
