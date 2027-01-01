/**
 * schema.js
 * The exercise format, and the check every exercise must pass before it's used.
 * Files may come from a server later, so nothing in them is trusted: they hold
 * data only, and anything this version of the app can't do is refused.
 *
 * {
 *   format, id, version, name, summary,
 *   parent?   the exercise this is a variation of. Same movement, so its recorded technique is used until this has its own
 *   coaching: 'coached' | 'counted' | 'guided',
 *   review:   { status: 'draft' | 'reviewed', by },
 *   planning: { phase: 'warm-up' | 'main' | 'cool-down', pattern, goals, equipment, muscles, level, easier, harder, avoid_with_pain, helps },
 *   guide:    { demo, steps, camera?, views?, safety },
 *   by_reps:  true when a timed exercise can also be counted, by the person themselves
 *   dose:     where to start, as the person's program decides (dose.js): { sets, reps | seconds, each_side?, rest_s },
 *   tracking: { start_say, position, reps?, faults?, ... }   coached and counted only
 *   prompts:  [{ at_s, say }]                           timed exercises and holds
 * Anything may use {side}, {Side} and {other_side} when the dose is for each side, even the name of a measure.
 * planning.family: the movement pattern, for those that planning.pattern calls 'single-leg'. planning.stance: its category, if it has them.
 * planning.equipment lists all that's needed. A list inside it means any one of those.
 * guide.demo is { scene } for a built-in one, or { seconds, poses }: two to move between, or more to go round.
 *            props draws lines behind them, such as a chair. wide and hold show it from other sides, and the weights (demos/turn.js)
 * guide.weight   where the weight goes, in words, next to a close-up
 * }
 *
 * tracking.position  what must be true to start (and to stay in a hold): [{ measure, min?, max?, say, view?, if_seen? }]
 *                    if_seen: skip the check while that part of the body is hidden
 * tracking.feet_optional  true when it can be judged without seeing the feet
 * tracking.on_floor       true for reps done lying down or on hands and feet
 * tracking.loose_angle    true when it can be judged a little away from side-on
 * tracking.one_leg        true when, from the front, only the leg of that side has to be seen
 * tracking.back           which moments show the shape of the back: 'bottom' of reps, 'steady' (between
 *                         reps, or a whole hold) or 'none'
 * tracking.missed_say     said after a rep that was too small to count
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
import { forSide } from './coach.js';
import { KINDS, PLACES } from '../demos/turn.js';

export const FORMAT = 1;
export const COACHING = ['coached', 'counted', 'guided'];
export const GOALS = ['strength', 'mobility', 'core', 'balance', 'endurance', 'power'];
export const EQUIPMENT = ['mat', 'chair', 'bench', 'band', 'dumbbell', 'kettlebell', 'barbell', 'trap bar', 'pull-up bar'];
/** The equipment someone can write a weight down for. */
export const WEIGHTS = ['dumbbell', 'kettlebell', 'barbell', 'trap bar'];
export const PAIN_AREAS = ['Foot or ankle', 'Knee', 'Hip', 'Lower back', 'Upper back or neck', 'Shoulder', 'Other'];
export const PHASES = ['warm-up', 'main', 'cool-down'];
/** What kind of movement it is, so a plan can cover all of them. */
export const PATTERNS = ['mobility', 'squat', 'single-leg', 'hinge', 'push', 'pull', 'accessory', 'core', 'power', 'stretch'];
/**
 * Movement patterns have categories by how the feet share the work: on both feet, staggered, or on one leg.
 * A category is judged in its own way, so it's never the `parent` of an exercise in another.
 */
export const FAMILIES = ['squat', 'hinge', 'bridge'], STANCES = ['staggered', 'single'];
/** Patterns without categories. */
export const OWN_PATTERNS = ['lunge', 'step-up', 'side-lunge', 'balance'];
export const SCENES = ['squat', 'goblet', 'lunge', 'overhead', 'hinge', 'plank', 'catcow'];
const VIEWS = ['anterior', 'lateral'], DURING = ['bottom', 'peak', 'hold'];
const LIMBS = ['trunk', 'nearArm', 'farArm', 'nearLeg', 'farLeg'];

const own = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
const isObject = v => v !== null && typeof v === 'object' && !Array.isArray(v);
const isText = v => typeof v === 'string' && v.trim() !== '' && v.length <= 600;
const isNumber = v => typeof v === 'number' && Number.isFinite(v);
const isPoint = p => Array.isArray(p) && p.length === 2 && p.every(isNumber);
export const isId = v => typeof v === 'string' && /^[a-z0-9]+(-[a-z0-9]+)*$/.test(v);

/** @returns {string[]} what is wrong with it; empty when it's fine */
const POSE = { trunk: [2, 2], nearArm: [3, 3], farArm: [3, 3], nearLeg: [3, 4], farLeg: [3, 4] }, MOST_RECORDED = 40;
/** A demo made from a recording. It has more poses than a drawn one, and a width for every joint. */
export function isDemo(d) {
  const lines = v => isObject(v) && Object.entries(POSE).every(([l, [a, b]]) => Array.isArray(v[l]) && v[l].length >= a && v[l].length <= b && v[l].every(isPoint));
  return isObject(d) && isNumber(d.seconds) && d.seconds >= 0.5 && d.seconds <= 60 && Array.isArray(d.poses) && d.poses.length > 2 && d.poses.length <= MOST_RECORDED && d.poses.every(p => lines(p) && isPoint(p.head))
    && Array.isArray(d.wide) && d.wide.length === d.poses.length && d.wide.every((w, i) => isObject(w) && Object.keys(POSE).slice(1).every(l => Array.isArray(w[l]) && w[l].length === d.poses[i][l].length && w[l].every(isNumber)))
    && (d.hold === undefined || isHold(d.hold));
}
const isHold = hold => Array.isArray(hold) && hold.length <= 4 && hold.every(h => isObject(h) && KINDS.includes(h.kind) && PLACES.includes(h.at) && (h.turn === undefined || ['fore', 'across', 'up'].includes(h.turn)) && (h.to === undefined || (Array.isArray(h.to) && h.to.length === 3 && h.to.every(isNumber))));

export function problemsIn(file) {
  if (!isObject(file)) return ['not an exercise'];
  const ex = file.dose?.each_side ? forSide(file, 'left') : file;
  if (ex.format !== FORMAT) return [`format must be ${FORMAT}`];
  const problems = [], need = (ok, what) => { if (!ok) problems.push(what); return !!ok; };
  const part = name => (need(isObject(ex[name]), `${name} is missing`) ? ex[name] : {});
  const list = (v, ok, what, min = 0) => need(Array.isArray(v) && v.length >= min && v.every(ok), what);
  const count = (v, max) => Number.isInteger(v) && v >= 1 && v <= max;

  need(isId(ex.id), 'id must be lower-case words joined by hyphens');
  need(count(ex.version, 1e6), 'version must be a whole number from 1');
  need(isText(ex.name), 'name is missing');
  need(isText(ex.summary), 'summary is missing');
  need(ex.parent === undefined || (isId(ex.parent) && ex.parent !== ex.id), 'parent must be the id of another exercise');
  need(COACHING.includes(ex.coaching), `coaching must be one of ${COACHING.join(', ')}`);
  const review = part('review');
  need(review.status === 'draft' || (review.status === 'reviewed' && isText(review.by)), 'review must be draft, or reviewed with who reviewed it');

  const plan = part('planning');
  need(PHASES.includes(plan.phase), `planning.phase must be one of ${PHASES.join(', ')}`);
  need(PATTERNS.includes(plan.pattern), `planning.pattern must be one of ${PATTERNS.join(', ')}`);
  list(plan.goals, g => GOALS.includes(g), 'planning.goals has an unknown goal', 1);
  list(plan.equipment, e => EQUIPMENT.includes(e) || (Array.isArray(e) && e.length > 1 && e.every(x => EQUIPMENT.includes(x))), 'planning.equipment has unknown equipment');
  list(plan.muscles, isText, 'planning.muscles is missing', 1);
  need((plan.family === undefined && plan.stance === undefined) || (FAMILIES.includes(plan.family) && STANCES.includes(plan.stance)) || (OWN_PATTERNS.includes(plan.family) && plan.stance === undefined), 'planning.family or planning.stance is not known');
  need(count(plan.level, 3), 'planning.level must be 1, 2 or 3');
  for (const k of ['easier', 'harder']) list(plan[k], isId, `planning.${k} must list exercise ids`);
  list(plan.avoid_with_pain, a => PAIN_AREAS.includes(a), 'planning.avoid_with_pain has an unknown area');
  list(plan.helps, isText, 'planning.helps must list screening findings');

  const guide = part('guide'), guided = ex.coaching === 'guided';
  list(guide.steps, isText, 'guide.steps is missing', 1);
  need(isText(guide.safety), 'guide.safety is missing');
  const demo = guide.demo;
  need(isObject(demo) && (SCENES.includes(demo.scene) || (isNumber(demo.seconds) && demo.seconds >= 1 && Array.isArray(demo.poses) && demo.poses.length >= 2 && demo.poses.length <= 12
    && demo.poses.every(p => isObject(p) && isPoint(p.head) && LIMBS.every(l => Array.isArray(p[l]) && p[l].every(isPoint)))
    && LIMBS.every(l => demo.poses.every(p => p[l].length === demo.poses[0][l].length)))), 'guide.demo needs a known scene, or matching poses');
  const isWide = w => isObject(w) && Object.entries(w).every(([l, v]) => LIMBS.includes(l) && Array.isArray(v) && v.length === demo.poses[0][l]?.length && v.every(isNumber));
  need(!isObject(demo) || (demo.wide === undefined && demo.hold === undefined) || (Array.isArray(demo.poses) && (demo.wide === undefined || (Array.isArray(demo.wide) ? demo.wide.length === demo.poses.length && demo.wide.every(isWide) : isWide(demo.wide)))
    && (demo.hold === undefined || isHold(demo.hold))), 'guide.demo.wide or guide.demo.hold is not known');
  need(guide.weight === undefined || isText(guide.weight), 'guide.weight must be words');
  need(!isObject(demo) || demo.above === undefined || (demo.above === true && !demo.wide && !demo.hold), 'guide.demo.above must be true, for a demo without widths or weights');
  need(!isObject(demo) || demo.props === undefined || (Array.isArray(demo.props) && demo.props.length <= 6 && demo.props.every(l => Array.isArray(l) && l.length >= 2 && l.length <= 12 && l.every(isPoint))), 'guide.demo.props must be lines');

  const dose = part('dose');
  need(count(dose.sets, 10), 'dose.sets must be 1 to 10');
  need(isNumber(dose.rest_s) && dose.rest_s >= 0 && dose.rest_s <= 600, 'dose.rest_s must be 0 to 600');
  need(own(dose, 'reps') !== own(dose, 'seconds'), 'dose needs either reps or seconds');
  need(own(dose, 'reps') ? count(dose.reps, 100) : count(dose.seconds, 600), 'dose.reps or dose.seconds is out of range');

  if (guided || own(ex, 'prompts')) list(ex.prompts, p => isObject(p) && isNumber(p.at_s) && p.at_s >= 0 && p.at_s < dose.seconds && isText(p.say), 'prompts must each have a time within the hold and something to say', 1);
  need(ex.by_reps === undefined || (ex.by_reps === true && guided), 'by_reps is only for timed exercises');
  if (guided) {
    need(own(dose, 'seconds'), 'a guided exercise is timed, so dose needs seconds');
    need(!own(ex, 'tracking'), "a guided exercise isn't tracked");
    return problems;
  }

  // ── Tracked by the camera ──
  need(isText(guide.camera), 'guide.camera is missing');
  const views = list(guide.views, v => VIEWS.includes(v), 'guide.views is missing', 1) ? guide.views : [];
  const track = part('tracking'), measureIn = (m, view) => own(MEASURES, m) && MEASURES[m].views.includes(view);
  need(isText(track.start_say), 'tracking.start_say is missing');
  need(track.feet_optional === undefined || typeof track.feet_optional === 'boolean', 'tracking.feet_optional must be true or false');
  for (const k of ['on_floor', 'loose_angle', 'one_leg']) need(track[k] === undefined || typeof track[k] === 'boolean', `tracking.${k} must be true or false`);
  need(track.back === undefined || ['steady', 'none', ...(own(dose, 'reps') ? ['bottom'] : [])].includes(track.back), 'tracking.back is not known');
  need(track.missed_say === undefined || isText(track.missed_say), 'tracking.missed_say must be words');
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
