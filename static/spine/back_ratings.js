/**
 * back_ratings.js
 * Ratings for the hip hinge, plank and cat-cow, and where each limit comes from.
 * Published numbers were measured with other tools, so these are screening
 * limits adapted to a phone camera, not clinically validated ones.
 */
import { RATING_ORDER, worstRating } from '../analysis/ratings.js';
import { shownPercent } from './baseline.js';

// ── Published numbers ─────────────────────────────────────
/**
 * Seconds at the 10th, 20th and 50th percentile, forearm plank, 471 students
 * aged about 20. Strand et al. 2014, table 2.
 */
const PLANK_SECONDS = { male: [62, 79, 110], female: [35, 48, 72] };

/**
 * Most the trunk moved during a plank in people without back pain: 8.5 ± 5.8°.
 * Turner et al. 2026, table 2. The limits are 1, 2 and 3 SD above that average.
 */
const PLANK_HIPS = [14, 20, 26];

/**
 * The "waiter's bow" is done correctly with 50–70° of hip bend and no movement
 * of the low back. Luomajoki et al. 2007, figure 1. It is pass or fail, so
 * there is one limit.
 */
const HINGE_BEND = 50;

/**
 * Share of a person's own flat-to-rounded range. Backs that look flat still
 * bend about 36% of their range in lifting studies, against the 60–100% often
 * quoted (Williams 2025, a commentary), so rating starts above that. The top
 * band is this app's own choice.
 */
export const HINGE_ROUNDING = [40, 60, 80];

/**
 * Nobody has published norms for cat-cow. Standing, the low back alone moves
 * 78 ± 12.6° from fully bent to fully arched (Mannion et al. 2004, table 1).
 * These are about 2 and 3 SD below that, applied to the whole back, which is
 * lenient on purpose. Never rated severe, because the match is indirect.
 */
const CATCOW_RANGE = [52, 40];
/** Low back movement by age against 20–35, from Consmüller et al. 2012. */
const AGE_SHARE = { '40–49': 0.87, '50–59': 0.78, '60+': 0.78 };

const paper = (text, url) => ({ text, url });
const STRAND = paper('Strand 2014', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC4096102/');
const TURNER = paper('Turner 2026', 'https://doi.org/10.26603/001c.171302');
const LUOMAJOKI = paper('Luomajoki 2007', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC2164955/');
const WILLIAMS = paper('Williams 2025', 'https://journal.parker.edu/article/138129');
const MANNION = paper('Mannion 2004', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC3476568');
const CONSMULLER = paper('Consmüller 2012', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC3481097');

/** Shown under the measurements. */
export const BASIS = {
  hinge: { text: 'The bend limit comes from a physiotherapy test, where a good hinge is at least 50° with a still low back. The rounding limits are looser than that test, because backs that look flat still bend a little.', papers: [LUOMAJOKI, WILLIAMS] },
  plank: { text: 'Time is compared with 471 students aged about 20, so expect less if you are older. Hip position is compared with how much healthy people move during a plank.', papers: [STRAND, TURNER] },
  catcow: { text: 'Provisional. There are no published norms for cat-cow, so this uses the low end of how far healthy backs move when standing, adjusted for age.', papers: [MANNION, CONSMULLER] },
};

// ── Rating ────────────────────────────────────────────────
const LEVELS = ['mild', 'moderate', 'severe'];
/** Worst band reached, or null. Limits run from mild to severe. */
const above = (value, limits) => LEVELS[limits.filter(l => value >= l).length - 1] ?? null;
const below = (value, limits) => LEVELS[limits.filter(l => value < l).length - 1] ?? null;

const plankTimes = sex => PLANK_SECONDS[sex] ?? PLANK_SECONDS.female; // the lower limits, when we don't know
/** Seconds that half of people manage, so nobody has to hold until they drop. */
export const typicalHold = profile => plankTimes(profile?.sex)[2];

function confidence(reasons, low = false) {
  return { level: low ? 'low' : reasons.length ? 'medium' : 'high', reasons };
}
const CLOSE = 'it is close to the limit';

/**
 * @param {string} screen - hinge, plank or catcow
 * @param {{metrics: Object, reps: Object[], spine?: Object}} view
 * @param {{sex?: string, ageRange?: string}} [profile]
 * @returns {{worst_severity, findings, limits: Object<string, number>, reps: Object[]}}
 *   limits are what this recording was held to; reps carry their own findings for the replay
 */
export function rateBackTest(screen, { metrics: m, reps, spine }, profile = {}) {
  const findings = [], limits = {};
  let shown = reps, complete = true;
  const add = (severity, name, description, value, unit, limit, isMinimum, sure, extra = {}) => {
    if (severity) findings.push({ name, severity, description, metric_value: value, metric_label: unit, limit, limit_is_minimum: isMinimum, confidence: sure, ...extra });
  };
  const markReps = (name, severityOf) => {
    shown = reps.map((r, i) => { const severity = severityOf(i); return severity ? { ...r, findings: [...r.findings, { name, severity }] } : r; });
  };

  if (screen === 'hinge') {
    if (Number.isFinite(m.hingeLean)) {
      limits.hingeLean = HINGE_BEND;
      add(below(m.hingeLean, [HINGE_BEND]), 'Shallow Hip Hinge', 'You bent forward less than a hip hinge usually reaches.', m.hingeLean, 'trunk bend (deg)', HINGE_BEND, true,
        confidence(HINGE_BEND - m.hingeLean < 5 ? [CLOSE] : []));
    }
    complete = Number.isFinite(spine?.total);
    if (complete) {
      const name = 'Back Rounding in Hinge', rate = v => (v === null ? null : above(shownPercent(v), HINGE_ROUNDING));
      const share = shownPercent(spine.total), clear = spine.reps.filter(v => v !== null), flagged = clear.filter(v => rate(v)).length;
      limits.rounding = HINGE_ROUNDING[0] / 100;
      const reasons = [...(share - HINGE_ROUNDING[0] < 15 ? [CLOSE] : []), ...(clear.length < reps.length ? ['your back was not clear on every rep'] : [])];
      add(rate(spine.total), name, 'Your back rounded as you bent, instead of the movement coming from your hips.', share / 100, 'share of own range', limits.rounding, false,
        confidence(reasons, reasons.length > 1), { reps_total: clear.length, reps_flagged: flagged });
      if (rate(spine.total)) markReps(name, i => rate(spine.reps[i] ?? null));
    }
  }

  if (screen === 'plank') {
    if (Number.isFinite(m.plankHold)) {
      const [tenth, twentieth] = plankTimes(profile.sex);
      limits.plankHold = twentieth;
      const reasons = [];
      if (!(profile.sex in PLANK_SECONDS)) reasons.push('your sex isn\'t set in your profile, which changes the usual time');
      if (profile.ageRange !== '18–29') reasons.push('the comparison is with people aged about 20');
      if (twentieth - m.plankHold < 5) reasons.push(CLOSE);
      add(below(m.plankHold, [twentieth, tenth]), 'Short Plank Hold', 'You held your plank for less time than most people in the comparison group.', m.plankHold, 'seconds', twentieth, true, confidence(reasons, reasons.length > 2));
    }
    if (Number.isFinite(m.plankSag)) {
      const [limit] = PLANK_HIPS, moved = m.plankSagChange ?? 0;
      limits.plankSag = limits.plankSagChange = limit;
      const rate = (name, where, value) => add(above(value, PLANK_HIPS), name, `Your hips were ${where} the line from your shoulders to your ankles, or moved that way as you held.`, value, 'hip position (deg)', limit, false, confidence(value - limit < 5 ? [CLOSE] : []));
      rate('Hips Low in Plank', 'below', Math.max(m.plankSag, moved));
      rate('Hips High in Plank', 'above', Math.max(-m.plankSag, -moved));
    }
  }

  if (screen === 'catcow' && Number.isFinite(m.catcowRange)) {
    const name = 'Limited Back Movement', share = AGE_SHARE[profile.ageRange] ?? 1, cutoffs = CATCOW_RANGE.map(v => Math.round(v * share));
    const rate = v => (Number.isFinite(v) ? below(v, cutoffs) : null);
    limits.catcowRange = cutoffs[0];
    const near = cutoffs[0] - m.catcowRange < 10;
    add(rate(m.catcowRange), name, 'Your back moved less between fully rounded and fully arched than healthy backs usually do.', m.catcowRange, 'back movement (deg)', cutoffs[0], true,
      confidence(['the limits are borrowed from standing tests', ...(near ? [CLOSE] : [])], near));
    if (rate(m.catcowRange)) markReps(name, i => rate(m[`catcowRep${i + 1}`]));
  }

  findings.sort((a, b) => RATING_ORDER[b.severity] - RATING_ORDER[a.severity]);
  const rated = Object.keys(limits).length > 0 && (complete || findings.length > 0);
  return { worst_severity: rated ? worstRating(findings) : 'measured', findings, limits, reps: shown };
}
