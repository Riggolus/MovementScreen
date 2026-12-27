/**
 * compensation.js
 * Compensation pattern detection from joint angle data.
 * Direct port of movementscreen/analysis/compensation.py
 *
 * Each finding is rated mild, moderate or severe (see ratings.js). Values within
 * normal limits produce no finding.
 */

import { getThresholds } from './thresholds.js';
import { asymmetryRatio } from './geometry.js';
import { worstRating } from './ratings.js';

// ---------------------------------------------------------------------------
// Rating helper
// ---------------------------------------------------------------------------

/**
 * Rate `value` against a metric's mild / moderate / severe cutoffs.
 *
 * @param {Object}  t      - thresholds
 * @param {string}  metric - threshold prefix, e.g. 'knee_valgus'
 * @param {number}  value
 * @param {{lowerIsWorse?: boolean, offset?: number}} [opts] - offset is added to every cutoff
 * @returns {{severity: string, limit: number, limitIsMinimum: boolean}|null} null when within normal limits
 */
function rate(t, metric, value, { lowerIsWorse = false, offset = 0 } = {}) {
  const limit = t[`${metric}_mild`] + offset;
  for (const severity of ['severe', 'moderate', 'mild']) {
    const cutoff = t[`${metric}_${severity}`] + offset;
    if (lowerIsWorse ? value <= cutoff : value >= cutoff) return { severity, limit, limitIsMinimum: lowerIsWorse };
  }
  return null;
}

// ---------------------------------------------------------------------------
// Bilateral asymmetry helper
// ---------------------------------------------------------------------------

/**
 * Port of: _check_bilateral_asymmetry() in compensation.py
 *
 * @param {Array}  findings - mutable findings array
 * @param {Object} t        - threshold config
 * @param {string} label
 * @param {number|null} left
 * @param {number|null} right
 */
function checkBilateralAsymmetry(findings, t, label, left, right) {
  if (left == null || right == null) return;

  const ratio = asymmetryRatio(left, right);
  const sev = rate(t, 'asymmetry', ratio);
  if (!sev) return;

  findings.push({
    name: `Bilateral ${label} Asymmetry`,
    ...sev,
    description: `left (${left.toFixed(1)}°) vs right (${right.toFixed(1)}°) ${label.toLowerCase()} differ significantly`,
    metricValue: Math.round(ratio * 1000) / 1000,
    metricLabel: 'asymmetry ratio',
  });
}

// ---------------------------------------------------------------------------
// Overhead reach, from the side
// ---------------------------------------------------------------------------

/** The head isn't rated here: a raised arm hides the ear. */
function checkReach(findings, t, { reachDegrees, backArchDegrees, elbowBendDegrees }, side) {
  const Side = side === 'right' ? 'Right' : 'Left';
  const add = (sev, name, description, value, metricLabel) => {
    if (sev) findings.push({ name, ...sev, description, metricValue: Math.round(value * 10) / 10, metricLabel });
  };
  if (reachDegrees != null && t.shoulder_reach_mild != null) {
    add(rate(t, 'shoulder_reach', reachDegrees, { lowerIsWorse: true }), `${Side} Shoulder Reach Limited`,
      `${Side.toLowerCase()} arm stopped short of the usual overhead range for your age, measured from your trunk`, reachDegrees, 'arm reach (deg)');
  }
  if (backArchDegrees != null) {
    add(rate(t, 'back_arch', backArchDegrees), 'Back Arching Overhead', 'trunk leaned back as the arm went up, compared with how you stand', backArchDegrees, 'lean back (deg)');
  }
  if (elbowBendDegrees != null && elbowBendDegrees >= t.elbow_bend_mild) {
    add({ severity: 'mild', limit: t.elbow_bend_mild, limitIsMinimum: false }, 'Bent Elbows Overhead', 'elbow bent at the top of the reach', elbowBendDegrees, 'elbow bend (deg)');
  }
}

// ---------------------------------------------------------------------------
// Main export
// ---------------------------------------------------------------------------

/**
 * Evaluate a joint angles snapshot and return all compensation findings.
 *
 * Port of: detect_compensations() in compensation.py
 *
 * @param {Object}      angles               - camelCase angle fields (nulls allowed)
 * @param {string}      [cameraAngle='anterior']
 * @param {Object|null} [thresholds=null]    - threshold config (from getThresholds())
 * @param {string}      [screenType='']
 * @param {string|null} [lateralSide=null]   - 'left'|'right' — for lateral view, only analyse this side
 * @param {number}      [leanAllowance=0]    - extra squat trunk lean (deg) allowed for body proportions
 * @returns {{ findings: Array, worstSeverity: string, hasFindings: boolean }}
 */
export function detectCompensations(
  angles,
  cameraAngle = 'anterior',
  thresholds = null,
  screenType = '',
  lateralSide = null,
  leanAllowance = 0,
) {
  const t = thresholds ?? getThresholds();
  const findings = [];

  const isFrontal = cameraAngle === 'anterior';
  const isLateral = cameraAngle === 'lateral';

  // =========================================================
  // FRONTAL-PLANE CHECKS  (anterior / posterior camera only)
  // =========================================================
  if (isFrontal) {

    // 1. Knee valgus (frontal plane collapse)
    //    Not relevant for overhead — the lower limb is not loaded.
    //    Positive deviation = knee medial to hip-ankle line = valgus.
    //    Higher deviation = worse.
    for (const [side, deviation] of [
      ['Left',  angles.leftKneeFrontalAngle],
      ['Right', angles.rightKneeFrontalAngle],
    ]) {
      if (screenType === 'overhead') break;
      if (deviation != null) {
        const sev = rate(t, 'knee_valgus', deviation);
        if (sev) {
          findings.push({
            name: `${side} Knee Valgus`,
            ...sev,
            description: `${side.toLowerCase()} knee collapsing medially toward the midline`,
            metricValue: Math.round(deviation * 1000) / 1000,
            metricLabel: 'knee medial deviation (normalized)',
          });
        }
      }
    }

    // 2. Lateral trunk flexion (frontal-plane spine angle from vertical, in degrees)
    //    More robust than raw shift — normalises by trunk height so it is stable
    //    across camera distances. Higher = worse.
    if (angles.lateralFlexionDegrees != null) {
      const sev = rate(t, 'lateral_flexion', angles.lateralFlexionDegrees);
      if (sev) {
        const direction = angles.lateralTrunkShift != null
          ? (angles.lateralTrunkShift > 0 ? 'left' : 'right') // image-right = person's anatomical left
          : '';
        findings.push({
          name: `Lateral Trunk Flexion${direction ? ` (${direction})` : ''}`,
          ...sev,
          description: `trunk angled laterally${direction ? ` toward the ${direction}` : ''} — shoulder midpoint displaced from hip midpoint in the frontal plane`,
          metricValue: Math.round(angles.lateralFlexionDegrees * 10) / 10,
          metricLabel: 'lateral flexion (deg)',
        });
      }
    }

    // 4. Pelvic tilt (hip line from horizontal)
    //    Signed: positive = right hip drops lower; higher abs = worse.
    if (angles.pelvicTiltDegrees != null) {
      const tilt = Math.abs(angles.pelvicTiltDegrees);
      const sev = rate(t, 'pelvic_tilt', tilt);
      if (sev) {
        const dropSide = angles.pelvicTiltDegrees > 0 ? 'right' : 'left';
        findings.push({
          name: `Pelvic Tilt (${dropSide} drop)`,
          ...sev,
          description:
            `${dropSide.charAt(0).toUpperCase() + dropSide.slice(1)} hip dropping lower than the opposite side — ` +
            'suggests hip abductor weakness or leg-length difference',
          metricValue: Math.round(tilt * 10) / 10,
          metricLabel: 'pelvic tilt (deg)',
        });
      }
    }

    // 5. Foot pronation — not relevant for overhead (foot loading not assessed)
    for (const [side, pronation] of [
      ['Left',  angles.leftFootPronation],
      ['Right', angles.rightFootPronation],
    ]) {
      if (screenType === 'overhead') break;
      if (pronation != null) {
        const sev = rate(t, 'foot_pronation', pronation);
        if (sev) {
          findings.push({
            name: `${side} Foot Pronation`,
            ...sev,
            description:
              `${side.toLowerCase()} heel rolling inward relative to the ankle — ` +
              'may indicate arch collapse, tibial internal rotation, or limited hip external rotation',
            metricValue: Math.round(pronation * 1000) / 1000,
            metricLabel: 'heel medial deviation (normalized)',
          });
        }
      }
    }

    // 6. Foot supination — not relevant for overhead
    for (const [side, supination] of [
      ['Left',  angles.leftFootSupination],
      ['Right', angles.rightFootSupination],
    ]) {
      if (screenType === 'overhead') break;
      if (supination != null) {
        const sev = rate(t, 'foot_supination', supination);
        if (sev) {
          findings.push({
            name: `${side} Foot Supination`,
            ...sev,
            description:
              `${side.toLowerCase()} heel deviating outward relative to the ankle — ` +
              'weight bearing on the lateral edge; may indicate tibial external rotation or hip abductor tightness',
            metricValue: Math.round(supination * 1000) / 1000,
            metricLabel: 'heel lateral deviation (normalized)',
          });
        }
      }
    }

    // 7. Hip lateral shift over base of support
    //    Pelvis translating sideways relative to ankles — distinct from pelvic tilt
    //    (rotation) and lateral trunk flexion (spine angle).
    if (angles.hipLateralShift != null) {
      const shift = Math.abs(angles.hipLateralShift);
      const sev = rate(t, 'hip_shift', shift);
      if (sev) {
        const direction = angles.hipLateralShift > 0 ? 'left' : 'right'; // image-right = person's anatomical left
        findings.push({
          name: `Hip Lateral Shift (${direction})`,
          ...sev,
          description:
            `pelvis shifted laterally toward the ${direction} over the base of support — ` +
            'may indicate unilateral loading, hip abductor weakness, or Trendelenburg pattern',
          metricValue: Math.round(shift * 1000) / 1000,
          metricLabel: 'hip shift (normalized)',
        });
      }
    }

    // 8. Shoulder tilt
    //    Shoulder girdle tilted from horizontal — distinct from lateral trunk flexion.
    //    Can occur when lower-trunk bending is compensated above, or indicates
    //    structural asymmetry / thoracic rotation.
    if (angles.shoulderTiltDegrees != null) {
      const tilt = Math.abs(angles.shoulderTiltDegrees);
      const sev = rate(t, 'shoulder_tilt', tilt);
      if (sev) {
        const dropSide = angles.shoulderTiltDegrees > 0 ? 'right' : 'left';
        findings.push({
          name: `Shoulder Tilt (${dropSide} drop)`,
          ...sev,
          description:
            `${dropSide.charAt(0).toUpperCase() + dropSide.slice(1)} shoulder sitting lower than the opposite side — ` +
            'may indicate lateral trunk compensation, thoracic asymmetry, or structural scoliosis',
          metricValue: Math.round(tilt * 10) / 10,
          metricLabel: 'shoulder tilt (deg)',
        });
      }
    }

    // 9. Bilateral symmetry (L vs R) — only valid from a frontal camera
    // Hip flexion: skip for squat — 2D frontal projection of shoulder-hip-knee
    // is too noisy to reliably detect left-vs-right depth asymmetry.
    // Useful for lunge where one side is loaded significantly more.
    // Not for overhead: the legs are straight and only the arms move.
    if (screenType !== 'squat' && screenType !== 'overhead') {
      checkBilateralAsymmetry(findings, t, 'Hip Flexion', angles.leftHipFlexion, angles.rightHipFlexion);
    }
  }

  // =========================================================
  // SAGITTAL-PLANE CHECKS  (lateral camera only)
  // =========================================================
  if (isLateral && screenType === 'overhead') {
    checkReach(findings, t, angles, lateralSide);
  } else if (isLateral) {

    // When a lateralSide is specified, null out the far side's per-leg data so
    // only the near (visible) leg contributes to tibial angle, DF, and heel-rise checks.
    if (lateralSide === 'left') {
      angles = { ...angles, tibialAngleRight: null, rightAnkleDorsiflexion: null, heelRiseRight: null };
    } else if (lateralSide === 'right') {
      angles = { ...angles, tibialAngleLeft: null, leftAnkleDorsiflexion: null, heelRiseLeft: null };
    }

    // 6. Excessive forward trunk lean
    if (angles.trunkLeanDegrees != null) {
      const isSquat = screenType === 'squat';
      const note = !isSquat ? ''
        : leanAllowance >= 0.5
          ? ` (optimal squat range: 20–40°, plus ${leanAllowance.toFixed(0)}° allowed for your proportions)`
          : ' (optimal squat range: 20–40°)';
      const sev = rate(t, isSquat ? 'squat_trunk_lean' : 'trunk_lean', angles.trunkLeanDegrees, {
        offset: isSquat ? leanAllowance : 0,
      });
      if (sev) {
        findings.push({
          name: 'Excessive Forward Trunk Lean',
          ...sev,
          description: `trunk angled excessively forward from vertical${note}`,
          metricValue: Math.round(angles.trunkLeanDegrees * 10) / 10,
          metricLabel: 'trunk lean (deg)',
        });
      }
    }

    // 7. Ankle dorsiflexion — tibial angle (primary lateral proxy)
    //    Excluded from overhead: the tibia inclination during a standing arm raise
    //    carries no clinical relevance for shoulder mobility assessment.
    //    Tibia angle from vertical at squat depth. Optimal: 30–40°. Lower = worse.
    for (const [side, angle] of [
      ['Left',  angles.tibialAngleLeft],
      ['Right', angles.tibialAngleRight],
    ]) {
      if (screenType === 'overhead') break;
      if (angle != null) {
        const sev = rate(t, 'tibial_angle', angle, { lowerIsWorse: true });
        if (sev) {
          findings.push({
            name: `${side} Restricted Dorsiflexion`,
            ...sev,
            description:
              `${side.toLowerCase()} tibia inclination suggests limited ankle dorsiflexion ` +
              `(optimal at squat depth: 30–40°)`,
            metricValue: Math.round(angle * 10) / 10,
            metricLabel: 'tibial angle (deg)',
          });
        }
      }
    }

    // 9. Head forward posture
    // Excluded from squat: the ear sits above the shoulder along the spine, so any
    // forward trunk lean increases the horizontal ear-shoulder gap proportionally
    // (offset ≈ ear-shoulder-length × sin(lean)). At typical squat depth the offset
    // exceeds the mild cutoff even with perfect neck posture.
    if (screenType !== 'squat' && angles.headForwardOffset != null) {
      const offset = Math.abs(angles.headForwardOffset);
      const sev = rate(t, 'head_forward', offset);
      if (sev) {
        findings.push({
          name: 'Head Forward Posture',
          ...sev,
          description: 'ear positioned significantly ahead of shoulder in the sagittal plane',
          metricValue: Math.round(offset * 1000) / 1000,
          metricLabel: 'head offset (torso lengths)',
        });
      }
    }

    // 10. Upper trunk flexion
    // Excluded from squat: the ear-shoulder segment tilts forward with the trunk lean,
    // so this angle is dominated by overall forward lean rather than true kyphosis.
    // At 30° squat lean the segment is ~30° from vertical — a severe rating with perfect posture.
    if (screenType !== 'squat' && angles.upperTrunkAngle != null) {
      const sev = rate(t, 'upper_trunk', angles.upperTrunkAngle);
      if (sev) {
        findings.push({
          name: 'Upper Trunk Flexion',
          ...sev,
          description:
            'head and upper thoracic spine forward from vertical; ' +
            'may indicate thoracic kyphosis or cervical hyperlordosis',
          metricValue: Math.round(angles.upperTrunkAngle * 10) / 10,
          metricLabel: 'upper trunk angle (deg)',
        });
      }
    }

    // 11. Spinal segmental curvature
    //     Ear-shoulder-hip angle: 180° = straight; deviations = curvature.
    //     Excluded from squat: at depth, thoracolumbar flexion is a normal part
    //     of the movement and consistently exceeds the mild cutoff on
    //     healthy squatters. Overlaps with trunk lean and upper trunk checks.
    if (screenType !== 'squat' && angles.spineSegmentalAngle != null) {
      const deviation = 180.0 - angles.spineSegmentalAngle;
      if (deviation > 0) {
        const sev = rate(t, 'spine_curve', deviation);
        if (sev) {
          findings.push({
            name: 'Spinal Segmental Curvature',
            ...sev,
            description:
              'segmental bend between upper and lower spine; ' +
              'may indicate thoracic kyphosis or lumbar lordosis',
            metricValue: Math.round(deviation * 10) / 10,
            metricLabel: 'segmental deviation (deg)',
          });
        }
      }
    }

    // 12. Tibial bilateral asymmetry — not relevant for overhead
    if (!lateralSide && screenType !== 'overhead') {
      checkBilateralAsymmetry(findings, t, 'Tibial Inclination', angles.tibialAngleLeft, angles.tibialAngleRight);
    }

    // 13. Heel rise — binary: heels either lift or they don't.
    //     Graduated severity would imply "a little rise is OK", which it isn't —
    //     any clear heel-off indicates a mobility or loading fault.
    //     Not relevant for overhead (foot contact isn't assessed during arm raise).
    for (const [side, heelRise] of [
      ['Left',  angles.heelRiseLeft],
      ['Right', angles.heelRiseRight],
    ]) {
      if (screenType === 'overhead') break;
      if (heelRise != null && heelRise >= t.heel_rise_mild) {
        findings.push({
          name: `${side} Heel Rise`,
          severity: 'mild',
          limit: t.heel_rise_mild,
          limitIsMinimum: false,
          description:
            `${side.toLowerCase()} heel leaving the floor — ` +
            'indicates limited ankle dorsiflexion, tight calf complex, or compensatory forefoot loading',
          metricValue: Math.round(heelRise * 1000) / 1000,
          metricLabel: 'heel rise (tibia-normalised)',
        });
      }
    }
  }

  // =========================================================
  // GAIT  (screenType === 'gait')
  // =========================================================
  if (screenType === 'gait') {

    // 1. Stiff-legged gait: swing-phase knee doesn't flex enough.
    //    peakSwingKneeFlexion = minimum near-knee angle during swing.
    //    Higher value = knee barely bends = worse.
    if (angles.gaitSwingKneeFlexion != null) {
      const sev = rate(t, 'gait_swing_knee', angles.gaitSwingKneeFlexion);
      if (sev) {
        findings.push({
          name: 'Reduced Swing Phase Knee Flexion',
          ...sev,
          description:
            'Knee does not flex sufficiently during the swing phase — suggests a stiff-legged or antalgic gait pattern',
          metricValue: Math.round(angles.gaitSwingKneeFlexion * 10) / 10,
          metricLabel: 'min swing knee angle (deg)',
        });
      }
    }

    // 2. Excessive forward trunk lean during gait.
    //    Normal walking lean: ~5–8°. Higher = worse.
    if (angles.gaitTrunkLean != null) {
      const sev = rate(t, 'gait_trunk_lean', angles.gaitTrunkLean);
      if (sev) {
        findings.push({
          name: 'Excessive Forward Trunk Lean (Gait)',
          ...sev,
          description:
            'Trunk angled excessively forward during the stance phase of gait — may indicate hip extensor weakness or pain avoidance',
          metricValue: Math.round(angles.gaitTrunkLean * 10) / 10,
          metricLabel: 'mean stance trunk lean (deg)',
        });
      }
    }

    // 3. Restricted ankle dorsiflexion / limited push-off.
    //    Tibial angle at mid-stance: lower = tibia more vertical = restricted DF. Lower is worse.
    if (angles.gaitTibialAngle != null) {
      const sev = rate(t, 'gait_tibial', angles.gaitTibialAngle, { lowerIsWorse: true });
      if (sev) {
        findings.push({
          name: 'Reduced Ankle Dorsiflexion (Gait)',
          ...sev,
          description:
            'Tibia remains too upright at mid-stance — suggests restricted ankle dorsiflexion limiting forward progression',
          metricValue: Math.round(angles.gaitTibialAngle * 10) / 10,
          metricLabel: 'tibial angle at mid-stance (deg)',
        });
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Build result
  // ---------------------------------------------------------------------------
  return {
    findings,
    worstSeverity: worstRating(findings),
    hasFindings: findings.length > 0,
  };
}
