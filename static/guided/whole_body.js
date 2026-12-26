/**
 * whole_body.js
 * Reads the tests of one full assessment together. Each link is a pattern seen
 * across tests, with the findings it rests on, and is worded as a possibility:
 * the camera sees where movement goes, not why.
 */
import { RATING_ORDER, RATING_LABEL, regionOf, worstRating } from '../analysis/ratings.js';
import { computeGlobalSummary } from '../analysis/movement_summary.js';
import { shownPercent } from '../spine/baseline.js';

const NAME = { squat: 'Squat', lunge: 'Split squat', overhead: 'Overhead reach', hinge: 'Hip hinge', plank: 'Plank', catcow: 'Cat-cow' };
export const shortName = a => (a.screen_type === 'lunge' && a.lead_side ? `Split squat, ${a.lead_side}` : NAME[a.screen_type] ?? a.screen_name);

const REGIONS = ['Shoulder and neck', 'Trunk', 'Hip and pelvis', 'Knee', 'Ankle and foot'];
/** What each camera view can say something about. */
const COVERS = {
  squat:    { anterior: ['Shoulder and neck', 'Trunk', 'Hip and pelvis', 'Knee'], lateral: ['Trunk', 'Ankle and foot'] },
  lunge:    { anterior: ['Shoulder and neck', 'Trunk', 'Hip and pelvis', 'Knee'], lateral: ['Shoulder and neck', 'Trunk', 'Ankle and foot'] },
  overhead: { anterior: ['Shoulder and neck', 'Trunk', 'Hip and pelvis'], lateral: ['Shoulder and neck', 'Trunk'] },
  hinge:    { lateral: ['Trunk', 'Hip and pelvis'] },
  plank:    { lateral: ['Trunk', 'Hip and pelvis'] },
  catcow:   { lateral: ['Trunk'] },
};
const plainName = f => f.name.split(' · ')[0];
const isRated = a => !['measured', 'not_assessable'].includes(a.worst_severity);

function gridOf(rated) {
  const cell = (a, region) => {
    const found = a.findings.filter(f => regionOf(f.name) === region);
    if (found.length) return worstRating(found);
    const seen = (a.views ?? []).filter(v => !a.skipped_views?.includes(v.label));
    return seen.some(v => COVERS[a.screen_type]?.[v.angle]?.includes(region)) ? 'none' : null;
  };
  return { tests: rated.map(shortName), regions: REGIONS.map(name => ({ name, cells: rated.map(a => cell(a, name)) })) };
}

/** The most rounded side view of one test, as a share of the person's own range. */
function roundingIn(records, screen) {
  const values = records.filter(a => a.screen_type === screen).flatMap(a => a.views ?? []).map(v => v.spine?.total).filter(Number.isFinite);
  return values.length ? shownPercent(Math.max(...values)) : null;
}
const ROUNDING_GAP = 30, ROUNDED = 50;

const ANKLE = /Dorsiflexion|Heel Rise/, LEAN = /Forward Trunk Lean|Squat Depth/, HIP_KNEE = /Knee Valgus|Pelvic Tilt|Hip Lateral Shift/;
const UPPER = /Upper Trunk|Head Forward|Shoulder/, SIDEWAYS = /Lateral Trunk Flexion/, HIPS = /Pelvic Tilt|Hip Lateral Shift/;

/** @returns {{id, title, text, focus, evidence: string[], weight: number, covers: string[], experimental?: boolean}[]} */
function linksOf(records, rated) {
  const all = rated.flatMap(a => a.findings.map(f => ({ test: shortName(a), record: a, name: plainName(f), severity: f.severity })));
  const like = (pattern, where = () => true) => all.filter(f => pattern.test(f.name) && where(f.record));
  const testsIn = found => new Set(found.map(f => f.record)).size;
  const links = [];
  const add = (id, covers, found, title, text, focus) => {
    const evidence = [...new Set(found.map(f => `${f.test}: ${f.name.toLowerCase()} (${RATING_LABEL[f.severity].toLowerCase()})`))];
    links.push({ id, title, text, focus, evidence, covers, weight: Math.max(...found.map(f => RATING_ORDER[f.severity])) * 10 + evidence.length });
  };

  const ankle = like(ANKLE), lean = like(LEAN, a => a.screen_type !== 'overhead');
  if (ankle.length && lean.length) {
    add('ankle_up', ['ankle_foot', 'hip_mobility'], [...ankle, ...lean], 'Your ankles may be affecting everything above them',
      'When an ankle can\'t bend far enough, the heel tends to lift, the trunk leans forward or the squat stops short. You showed signs at the ankle and higher up.',
      'Squat with your heels on a thin book. If you stay more upright, work on ankle mobility first: knee-to-wall stretches, a few minutes a day.');
  }
  const hipKnee = like(HIP_KNEE);
  if (testsIn(hipKnee) > 1) {
    add('hip_control', ['knee_hip_stability'], hipKnee, 'The same hip and knee pattern shows up in more than one movement',
      'Seeing it more than once suggests a habit in how your hips steer your legs, more than a quirk of one exercise.',
      'Build hip control with side-lying leg raises and slow step-downs, keeping your knee over your toes.');
  }
  for (const side of ['Left', 'Right']) {
    const here = like(new RegExp(`^${side} `)), there = like(new RegExp(`^${side === 'Left' ? 'Right' : 'Left'} `));
    if (testsIn(here) > 1 && there.length === 0) {
      add(`side_${side.toLowerCase()}`, [], here, `Your ${side.toLowerCase()} side stands out across tests`,
        `The findings that belong to one side are all on your ${side.toLowerCase()}. Both sides rarely match exactly, so look for whether this repeats next time.`,
        `Add single-leg work, starting with your ${side.toLowerCase()} side, and match the reps on the other.`);
    }
  }
  const upperReach = like(UPPER, a => a.screen_type === 'overhead'), upperElse = like(UPPER, a => a.screen_type !== 'overhead');
  if (upperReach.length && upperElse.length) {
    add('upper_carry', ['shoulder_thoracic'], [...upperReach, ...upperElse], 'Your shoulders and upper back follow you from test to test',
      'What shows when you reach overhead also shows when your legs are doing the work, so it may be more about posture than reaching.',
      'Open up your upper back over a foam roller, then practise wall slides.');
  }
  const sideways = like(SIDEWAYS), hips = like(HIPS);
  if (sideways.length && hips.length) {
    add('sideways', ['trunk_control'], [...sideways, ...hips], 'Your trunk and hips shift sideways together',
      'A trunk that tips often balances hips that have moved off centre. Changing one tends to change the other.',
      'Practise side planks and one-sided carries, keeping your ribs over your hips.');
  }

  const plank = like(/Plank/), wobble = like(/Lateral Trunk Flexion|Pelvic Tilt|Hip Lateral Shift/, a => a.screen_type !== 'plank');
  if (plank.length && wobble.length) {
    add('core_carry', ['trunk_control'], [...plank, ...wobble], 'Your trunk control may be showing up when you stand',
      'Your plank and your standing tests both showed your trunk or hips moving when they should be still.',
      'Build up short, clean planks and side planks, stopping each one before your form goes.');
  }
  const stiff = like(/Back Movement/);
  if (stiff.length && upperReach.length) {
    add('back_reach', ['back_mobility', 'shoulder_thoracic'], [...stiff, ...upperReach], 'A back that moves less may be limiting your reach',
      'Reaching overhead needs your upper back to straighten. Yours moved less than usual in the cat-cow, and your reach showed signs of it too.',
      'Do slow cat-cows and upper back stretches over a foam roller before overhead work.');
  }

  const hinge = roundingIn(records, 'hinge'), squat = roundingIn(records, 'squat');
  if (hinge !== null && squat !== null) {
    const evidence = [`Hip hinge: ${hinge}% rounded`, `Squat: ${squat}% rounded`], base = { id: 'rounding', evidence, covers: [], weight: 5, experimental: true };
    if (squat - hinge >= ROUNDING_GAP) {
      links.push({ ...base, title: 'You keep your back flat in a hinge, but it rounds in your squat',
        text: 'So you can hold it flat. Depth, ankles or hips may be running out in the squat before your back gives way.',
        focus: 'Squat only as low as your back stays flat, and add depth slowly.' });
    } else if (hinge - squat >= ROUNDING_GAP) {
      links.push({ ...base, title: 'Your back rounds more in a hinge than in your squat',
        text: 'Bending from the hips may be the less familiar movement for you.',
        focus: 'Practise hinging with a broomstick along your back, touching your head, upper back and hips.' });
    } else if (Math.min(hinge, squat) >= ROUNDED) {
      links.push({ ...base, title: 'Your back rounds in both the hinge and the squat',
        text: 'It happens whichever way you bend, so it may be how you usually move.',
        focus: 'Practise hinging with a broomstick along your back before adding load.' });
    }
  }
  // Which side is useful to know, but what to work on comes first
  const order = l => l.weight - (l.id.startsWith('side_') ? 100 : 0);
  return links.sort((a, b) => order(b) - order(a));
}

/** @param {Object[]} records - the tests of one full assessment, in the order they were done */
export function computeWholeBody(records) {
  const rated = records.filter(isRated), links = linksOf(records, rated);
  const covered = new Set(links.flatMap(l => l.covers));
  const chains = (computeGlobalSummary(rated)?.chains ?? []).filter(c => c.priority > 0 && !covered.has(c.id));
  return {
    pain: records.filter(a => a.pain?.reported).map(a => ({ test: shortName(a), areas: a.pain.areas ?? [] })),
    grid: gridOf(rated),
    links,
    focus: [...links.map(l => ({ title: l.title, text: l.focus })), ...chains.map(c => ({ title: c.label, text: c.corrections[0] }))].slice(0, 3),
    findingCount: rated.reduce((n, a) => n + a.findings.length, 0),
    ratedCount: rated.length,
    unrateable: records.filter(a => a.worst_severity === 'not_assessable').map(shortName),
  };
}
