/**
 * movement_summary.js
 *
 * Cross-assessment aggregation engine.
 * Takes a list of stored assessment objects and produces a GlobalSummary —
 * grouping individual findings into movement chains, computing trend
 * direction, and surfacing priority patterns with corrective guidance.
 */

import { RATING_ORDER, worstRating } from './ratings.js';
import { latestPerTest } from './progress.js';
import { GAIT_ENABLED } from '../features.js';

// ---------------------------------------------------------------------------
// Movement chain definitions
// ---------------------------------------------------------------------------
// Each chain maps a set of finding name substrings to an underlying dysfunction.
// A finding matches a chain if its name contains ANY of the chain's patterns.
// `screens` lists the assessments that can say anything about the chain; without
// one of them it is reported as not tested rather than normal.

export const MOVEMENT_CHAINS = [
  {
    id: 'ankle_foot',
    label: 'Ankle & Foot',
    description:
      'Ankle dorsiflexion restriction limits squat depth, disrupts gait push-off, ' +
      'and forces compensations upstream into the knee and hip.',
    patterns: ['Dorsiflexion', 'Heel Rise', 'Tibial Inclination', 'Foot Pronation', 'Foot Supination'],
    screens: ['squat', 'lunge', 'gait'],
    corrections: [
      'Knee-to-wall ankle mobilisation — aim for > 10 cm from wall',
      'Eccentric heel-drop protocol off a step, 3 × 15 reps daily',
      'Gastrocnemius and soleus stretching (straight and bent knee)',
    ],
  },
  {
    id: 'knee_hip_stability',
    label: 'Knee & Hip Stability',
    description:
      'Medial knee collapse and pelvic drop during loading tasks signal hip ' +
      'abductor and glute weakness, raising injury risk at the knee and lower back.',
    patterns: ['Valgus', 'Pelvic Tilt', 'Hip Lateral Shift', 'Swing Phase Knee'],
    screens: ['squat', 'lunge', 'gait'],
    corrections: [
      'Glute medius activation: clamshells, lateral band walks, side-lying abduction',
      'Single-leg stability progressions: step-ups, single-leg RDL, skater squat',
      'Squat cueing with resistance band above knees to reinforce knee tracking',
    ],
  },
  {
    id: 'hip_mobility',
    label: 'Hip Mobility',
    description:
      'Restricted hip flexion and bilateral asymmetry suggest hip flexor tightness ' +
      'or joint restriction, often manifesting as excessive trunk lean to compensate.',
    patterns: ['Hip Flexion', 'Forward Trunk Lean', 'Hip Hinge'],
    screens: ['squat', 'lunge', 'gait', 'hinge'],
    corrections: [
      'Hip flexor stretching: couch stretch, 90/90 hip mobility',
      'Hip hinge pattern: Romanian deadlift, good morning to lengthen posterior chain',
      'Thoracic extension mobility to decouple trunk lean from hip restriction',
    ],
  },
  {
    id: 'trunk_control',
    label: 'Trunk Control',
    description:
      'Lateral trunk shift and rotational asymmetry reflect core stability deficits ' +
      'that compromise load transfer between the lower and upper body.',
    patterns: ['Lateral Trunk', 'Spinal Segmental', 'Plank', 'Back Rounding', 'Back Arching'],
    screens: ['squat', 'lunge', 'overhead', 'plank', 'hinge'],
    corrections: [
      'Anti-lateral flexion work: suitcase carry, Pallof press, side plank progressions',
      'Rotary stability: bird-dog, dead-bug, contralateral reach patterns',
      'Address underlying hip restriction driving the compensatory shift',
    ],
  },
  {
    id: 'back_mobility',
    label: 'Back Mobility',
    description:
      'How far your back moves between rounded and arched with no load. A back ' +
      'that moves less can leave the hips and shoulders to make up the difference.',
    patterns: ['Back Movement'],
    screens: ['catcow'],
    corrections: [
      'Slow cat-cows, 10 a day, only as far as is comfortable',
      'Child\'s pose with slow breaths into your back',
      'Open-book rotations lying on your side, 8 each way',
    ],
  },
  {
    id: 'shoulder_thoracic',
    label: 'Shoulder & Thoracic',
    description:
      'Overhead reach limitation and shoulder asymmetry reflect thoracic stiffness ' +
      'or shoulder mobility restriction — critical for overhead pressing and throwing patterns.',
    patterns: ['Shoulder', 'Head Forward', 'Upper Trunk', 'Elbow'],
    screens: ['overhead'],
    corrections: [
      'Thoracic extension over foam roller: 60 s hold, 3 segments',
      'Lat and posterior capsule stretching: doorway pec stretch, sleeper stretch',
      'Overhead reach progressions: wall slide, lat pull-down, bar hang 30 s',
    ],
  },
  {
    id: 'gait_pattern',
    label: 'Gait Pattern',
    description:
      'Gait compensations reveal how upstream mobility and stability restrictions ' +
      'manifest during the demands of real-world locomotion.',
    patterns: ['Swing Phase', 'Trunk Lean (Gait)', 'Ankle Dorsiflexion (Gait)'],
    screens: ['gait'],
    corrections: [
      'Resolve upstream restrictions flagged in squat and lunge screens first',
      'Gait re-education drills: high-knee march, A-skip, heel-toe walking',
      'Single-leg stance training to improve stance-phase stability',
    ],
  },
];

// ---------------------------------------------------------------------------
// Screen-type display labels
// ---------------------------------------------------------------------------
const SCREEN_LABEL = { squat: 'Squat', lunge: 'Split squat', overhead: 'Overhead', gait: 'Gait', hinge: 'Hip hinge', plank: 'Plank', catcow: 'Cat-cow' };

// ---------------------------------------------------------------------------
// Main export
// ---------------------------------------------------------------------------

/**
 * Compute a GlobalSummary from an array of stored assessment objects.
 *
 * @param {object[]} assessments  - newest-first from IndexedDB
 * @returns {object|null}
 */
export function computeGlobalSummary(assessments) {
  // Where things stand now: only the latest result of each test counts
  assessments = latestPerTest(assessments ?? []);
  if (assessments.length === 0) return null;
  const screensDone = new Set(assessments.filter(a => a.worst_severity !== 'measured').map(a => a.screen_type));

  // Flatten all findings, enriched with assessment metadata
  const allFindings = [];
  for (const a of assessments) {
    for (const f of (a.findings || [])) {
      allFindings.push({
        name:        f.name,
        severity:    f.severity,
        screen_type: a.screen_type,
        camera_angle: a.camera_angle,
        recorded_at: a.recorded_at,
      });
    }
  }

  // Evaluate each chain
  const offered = MOVEMENT_CHAINS.filter(c => GAIT_ENABLED || c.id !== 'gait_pattern');
  const chains = offered.map(chain => {
    const matched = allFindings.filter(f =>
      chain.patterns.some(p => f.name.includes(p)),
    );

    if (matched.length === 0) {
      const tested = chain.screens.some(s => screensDone.has(s));
      return { ...chain, rating: tested ? 'none' : 'not_tested', confirmedIn: [], priority: tested ? 0 : -1 };
    }

    const rating = worstRating(matched);

    // Unique screen types that confirmed this chain
    const confirmedIn = [...new Set(matched.map(f => SCREEN_LABEL[f.screen_type] || f.screen_type))];

    // Priority: severity × confirmation breadth (cross-assessment credibility)
    const priority = RATING_ORDER[rating] * 10 + confirmedIn.length;

    return { ...chain, rating, confirmedIn, priority };
  });

  // Worst and most confirmed first, then normal, then not tested
  chains.sort((a, b) => b.priority - a.priority);

  const activeChains = chains.filter(c => c.priority > 0);

  // Date range
  const dates = assessments.map(a => new Date(a.recorded_at));
  const earliest = new Date(Math.min(...dates));
  const latest   = new Date(Math.max(...dates));

  return {
    testCount: assessments.length,
    ratedCount: assessments.filter(a => a.worst_severity !== 'measured').length,
    activeChainCount: activeChains.length,
    painCount: assessments.filter(a => a.pain?.reported).length,
    dateRange: { from: earliest, to: latest },
    chains,
  };
}
