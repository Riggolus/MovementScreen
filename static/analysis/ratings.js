/**
 * ratings.js
 * The rating scale and how findings are worded, grouped and counted.
 *
 * These are screening ratings. The cutoffs have not been clinically validated.
 */

/** Bump when a change makes new measurements incomparable with old ones. */
export const SCORING_VERSION = 2;

export const RATING_ORDER = Object.freeze({ none: 0, mild: 1, moderate: 2, severe: 3 });

export const RATING_LABEL = Object.freeze({
  none:           'Within normal limits',
  mild:           'Mild',
  moderate:       'Moderate',
  severe:         'Severe',
  not_assessable: 'Not assessable',
  measured:       'Measured',
  not_tested:     'Not tested',
});

export const RATING_COLOR = Object.freeze({
  none:           'var(--sev-none)',
  mild:           'var(--sev-mild)',
  moderate:       'var(--sev-moderate)',
  severe:         'var(--sev-severe)',
  not_assessable: 'var(--sev-unknown)',
  measured:       'var(--sev-unknown)',
  not_tested:     'var(--sev-unknown)',
});

export function worstRating(findings) {
  return findings.reduce((w, f) => (RATING_ORDER[f.severity] > RATING_ORDER[w] ? f.severity : w), 'none');
}

export const bySeverity = (a, b) => RATING_ORDER[b.severity] - RATING_ORDER[a.severity];

/** "1 moderate, 2 mild" */
export function countRatings(findings) {
  return ['severe', 'moderate', 'mild']
    .map(r => [findings.filter(f => f.severity === r).length, r])
    .filter(([n]) => n > 0)
    .map(([n, r]) => `${n} ${r}`)
    .join(', ');
}

/** One-line status for an assessment. */
export function statusText(a) {
  if (['not_assessable', 'measured'].includes(a.worst_severity)) return RATING_LABEL[a.worst_severity];
  return countRatings(a.findings) || RATING_LABEL.none;
}

// ── Body regions ──────────────────────────────────────────
// First match wins, so "Hip Flexion" and "Upper Trunk" are tested before "Trunk".
const REGIONS = [
  ['Ankle and foot',     /Dorsiflexion|Heel Rise|Foot |Tibial/],
  ['Knee',               /Knee/],
  ['Hip and pelvis',     /Hip|Pelvic/],
  ['Shoulder and neck',  /Shoulder|Head|Upper Trunk|Elbow/],
  ['Trunk',              /Trunk|Spin|Back |Plank Hold/],
];

export function regionOf(findingName) {
  return REGIONS.find(([, pattern]) => pattern.test(findingName))?.[0] ?? 'Whole movement';
}

/** [[region, findings worst-first], ...] with the most serious region first. */
export function groupByRegion(findings) {
  const groups = new Map();
  for (const f of [...findings].sort(bySeverity)) {
    const region = regionOf(f.name);
    if (!groups.has(region)) groups.set(region, []);
    groups.get(region).push(f);
  }
  return [...groups];
}

// ── Measurements ──────────────────────────────────────────
const percent = v => `${Math.round(v * 100)}%`;
const degrees = v => `${Math.round(v * 10) / 10}°`;

const METRIC_FORMAT = {
  'knee medial deviation (normalized)': v => `${percent(v)} of hip width`,
  'heel medial deviation (normalized)': v => `${percent(v)} of hip width`,
  'heel lateral deviation (normalized)': v => `${percent(v)} of hip width`,
  'hip shift (normalized)':             v => `${percent(v)} of hip width`,
  'head offset (torso lengths)':        v => `${percent(v)} of torso length`,
  'heel rise (tibia-normalised)':       v => `${percent(v)} of shin length`,
  'asymmetry ratio':                    v => `${percent(v)} side-to-side difference`,
  'share of own range':                 percent,
  'seconds':                            v => `${Math.round(v)}s`,
  'hip drop (share of standing height)': v => `hips down ${percent(v)}`,
  'max depth ratio':                    v => `${percent(v)} of full depth`,
};

function formatValue(label, value) {
  if (METRIC_FORMAT[label]) return METRIC_FORMAT[label](value);
  return /\(deg\)/.test(label ?? '') ? degrees(value) : `${value}`;
}

/** "9% of hip width (limit 4%)", or just the measurement for older records. */
export function formatMeasurement(f) {
  if (f.metric_value == null) return '';
  const text = formatValue(f.metric_label, f.metric_value);
  if (f.limit == null) return text;
  const limit = formatValue(f.metric_label, f.limit).split(' ')[0];
  return `${text} (${f.limit_is_minimum ? 'minimum' : 'limit'} ${limit})`;
}

const PERCENT_FIELDS = /frontal_angle|trunk_shift|head_forward|pronation|hip_lateral_shift|heel_rise/;

export const isRatioField = field => PERCENT_FIELDS.test(field);
export const formatStat = (field, v) => (isRatioField(field) ? percent(v) : degrees(v));

/** "On 4 of 5 reps", or nothing when reps weren't counted. */
export const repsText = f => (f.reps_total > 1 ? `On ${f.reps_flagged} of ${f.reps_total} reps` : '');

const FRONT_ONLY_FIELDS = /frontal_angle|trunk_shift|pronation|hip_lateral_shift|pelvic_tilt|shoulder_tilt|lateral_flexion/;

/** Measurements worth showing: side-to-side ones mean nothing filmed from the side. */
export function visibleStats(a) {
  return a.camera_angle === 'lateral' && !a.is_3d
    ? a.stats.filter(s => !FRONT_ONLY_FIELDS.test(s.field))
    : a.stats;
}

// ── Can this recording be rated? ──────────────────────────
const MIN_REP_FRAMES = 5;
const MIN_GAIT_STEPS = 2;
const MIN_TRACKED    = 0.5;

/** Reason the recording can't be rated, or null when it can. */
export function whyNotAssessable({ screen, frameCount, stepCount, trackedFraction }) {
  if (trackedFraction < MIN_TRACKED) {
    return 'Your body was lost from view for much of the recording. Check the lighting and keep your whole body in frame.';
  }
  if (screen === 'gait') {
    return (stepCount ?? 0) < MIN_GAIT_STEPS ? 'Too few steps were detected. Walk further past the camera.' : null;
  }
  if (frameCount >= MIN_REP_FRAMES) return null;
  return screen === 'overhead'
    ? 'Your arms were not seen raised for long enough. Lift them as high as you can and pause at the top. If you cannot lift them to shoulder height, mention this to a professional.'
    : 'You did not go low enough, or stay there long enough, to be measured. If you cannot go lower, mention this to a professional.';
}

export function markNotAssessable(result, reason) {
  return { ...result, worst_severity: 'not_assessable', not_assessable_reason: reason, findings: [], has_findings: false };
}

// ── Older records ─────────────────────────────────────────
const LETTER_TO_RATING = { A: 'none', B: 'none', C: 'mild', D: 'moderate', E: 'severe', F: 'severe' };

/** Convert an A–F record for display. The stored record is left untouched. */
export function upgradeAssessment(a) {
  if (!a || !(a.worst_severity in LETTER_TO_RATING)) return a;
  const findings = (a.findings ?? [])
    .map(f => ({ ...f, severity: LETTER_TO_RATING[f.severity] ?? f.severity }))
    .filter(f => f.severity !== 'none');
  const upgraded = { ...a, findings, worst_severity: worstRating(findings), has_findings: findings.length > 0 };
  return a.depth_warning
    ? markNotAssessable(upgraded, 'Too little movement was captured to rate this recording.')
    : upgraded;
}
