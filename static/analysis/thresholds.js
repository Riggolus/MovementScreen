/**
 * thresholds.js
 * Compensation-detection threshold configuration for the browser.
 * Each metric has a mild, moderate and severe cutoff. Users can override them;
 * overrides are stored on the device.
 *
 * localStorage key: 'ms_thresholds_v2'
 * Stored value: JSON object whose keys are a subset of DEFAULT_THRESHOLDS keys
 * and whose values are numbers that override the defaults.
 */

// ---------------------------------------------------------------------------
// Default threshold values — mirrors ThresholdConfig dataclass fields/defaults
// ---------------------------------------------------------------------------

/** @type {Readonly<Record<string, number>>} */
export const DEFAULT_THRESHOLDS = Object.freeze({
  // Knee valgus: medial deviation of knee from hip-ankle line, normalised by hip width.
  // Positive = valgus (knee collapses inward); higher = worse.
  knee_valgus_mild: 0.04,   // ~4 % — noticeable inward tracking
  knee_valgus_moderate: 0.08,   // ~8 % — clinically significant
  knee_valgus_severe: 0.13,   // ~13 % — marked collapse

  // Forward trunk lean (higher is worse)
  trunk_lean_mild: 20.0,
  trunk_lean_moderate: 35.0,
  trunk_lean_severe: 45.0,

  // Ankle dorsiflexion / heel rise (lower is worse)
  ankle_df_mild: 100.0,
  ankle_df_moderate: 90.0,
  ankle_df_severe: 80.0,

  // Lateral trunk shift — fraction of torso length (higher is worse)
  // Kept for stats reference; frontal compensation check now uses lateral_flexion_*.
  lateral_shift_mild: 0.045,
  lateral_shift_moderate: 0.11,
  lateral_shift_severe: 0.14,

  // Knee varus: lateral bow of knee from hip-ankle line, normalised by hip width.
  // Positive = varus (knee bows outward); higher = worse.
  // Thresholds raised vs valgus — varus proxy uses 40th-percentile of deep frames
  // so it needs a genuine persistent lateral bow, not just noise-floor fluctuation.
  knee_varus_mild: 0.07,   // ~7% — noticeable lateral tracking
  knee_varus_moderate: 0.11,   // ~11% — clinically significant
  knee_varus_severe: 0.15,

  // Foot pronation: heel medial deviation relative to ankle, normalised by hip width.
  // Positive = pronation (arch collapse / eversion); higher = worse.
  foot_pronation_mild: 0.04,
  foot_pronation_moderate: 0.08,
  foot_pronation_severe: 0.12,

  // Foot supination: heel lateral deviation relative to ankle, normalised by hip width.
  // Positive = supination (lateral weight shift / inversion); higher = worse.
  foot_supination_mild: 0.04,
  foot_supination_moderate: 0.08,
  foot_supination_severe: 0.12,

  // Hip lateral shift over base of support — normalised by hip width (higher is worse).
  // Positive = hips shifted right; detection uses absolute value.
  hip_shift_mild: 0.12,
  hip_shift_moderate: 0.22,
  hip_shift_severe: 0.30,

  // Shoulder tilt from horizontal — degrees (higher is worse).
  // Positive = right shoulder lower; detection uses absolute value.
  shoulder_tilt_mild: 5.0,
  shoulder_tilt_moderate: 8.0,
  shoulder_tilt_severe: 11.0,

  // Bilateral asymmetry ratio [0–1] (higher is worse)
  asymmetry_mild: 0.10,
  asymmetry_moderate: 0.20,
  asymmetry_severe: 0.28,

  // Lateral spinal flexion — degrees (higher is worse)
  // Used for frontal-view check (replaces raw lateral shift metric).
  lateral_flexion_mild: 3.5,
  lateral_flexion_moderate: 7.0,
  lateral_flexion_severe: 10.0,

  // Spine segmental curvature — deviation from 180° (higher is worse)
  spine_curve_mild: 10.0,
  spine_curve_moderate: 15.0,
  spine_curve_severe: 17.5,

  // Upper trunk / cervicothoracic angle from vertical (higher is worse)
  upper_trunk_mild: 15.0,
  upper_trunk_moderate: 25.0,
  upper_trunk_severe: 30.0,

  // Head forward offset — fraction of torso length, lateral view (higher is worse)
  head_forward_mild: 0.065,
  head_forward_moderate: 0.11,
  head_forward_severe: 0.13,

  // Squat-specific trunk lean (optimal: 20–40°; flag above 40°+; higher is worse)
  squat_trunk_lean_mild: 45.0,
  squat_trunk_lean_moderate: 55.0,
  squat_trunk_lean_severe: 60.0,

  // Tibial angle — lateral DF proxy; lower = more restricted (lower is worse)
  // Optimal forward tibial lean at squat depth: ≥ 30°.
  tibial_angle_mild: 23.0,
  tibial_angle_moderate: 18.0,
  tibial_angle_severe: 13.0,

  // Pelvic tilt from horizontal — anterior view (higher is worse)
  pelvic_tilt_mild: 5.0,
  pelvic_tilt_moderate: 8.0,
  pelvic_tilt_severe: 11.0,

  // Gait — swing-phase knee angle (minimum = peak flexion; higher = stiff leg = worse)
  // Normal peak swing knee flexion: ~60–80°. Higher value = knee not bending enough.
  gait_swing_knee_mild: 110.0,
  gait_swing_knee_moderate: 125.0,
  gait_swing_knee_severe: 140.0,

  // Gait — forward trunk lean during stance (higher = worse)
  // Normal walking lean: ~5–8°.
  gait_trunk_lean_mild: 14.0,
  gait_trunk_lean_moderate: 18.0,
  gait_trunk_lean_severe: 23.0,

  // Gait — tibial angle at mid-stance (lower = more restricted = worse)
  // Normal walking mid-stance tibial inclination: ~8–15°.
  gait_tibial_mild: 5.0,
  gait_tibial_moderate: 2.0,
  gait_tibial_severe: 0.0,

  // Heel rise — lateral squat; (foot_index.y - heel.y) / tibiaLen.
  // 0 = both at ground level; positive = heel risen above ball of foot.
  // Higher is worse. One cutoff only: heels either lift or they don't.
  heel_rise_mild: 0.60,   // heel clearly off the floor (user-calibrated)

  // Overhead reach, side views, at the top of the reach. How high the arm should
  // go depends on age, so that limit comes from overhead.js.
  // Leaning back from the person's own standing posture; higher is worse
  back_arch_mild: 10.0,
  back_arch_moderate: 15.0,
  back_arch_severe: 25.0,
  // Bend at the elbow; higher is worse. One cutoff, because it mostly means "try again with straight arms"
  elbow_bend_mild: 35.0,
});

// ---------------------------------------------------------------------------
// localStorage key
// ---------------------------------------------------------------------------

const STORAGE_KEY = 'ms_thresholds_v2';
const OLD_STORAGE_KEY = 'ms_thresholds'; // A–F cutoffs; left in place as a backup

// Older custom cutoffs that still mean the same thing: distances measured along
// one axis. Angles and symmetry were distorted by video shape, so those reset.
const STILL_VALID = ['knee_valgus', 'knee_varus', 'foot_pronation', 'foot_supination', 'hip_shift'];

function migrateOldOverrides() {
  try {
    if (localStorage.getItem(STORAGE_KEY) !== null) return;
    const old = JSON.parse(localStorage.getItem(OLD_STORAGE_KEY));
    if (!old) return;
    const kept = {};
    const keep = (to, from) => { if (Number.isFinite(old[from])) kept[to] = old[from]; };
    for (const metric of STILL_VALID) {
      keep(`${metric}_mild`, `${metric}_c`);
      keep(`${metric}_moderate`, `${metric}_d`);
      keep(`${metric}_severe`, `${metric}_e`);
    }
    // 0.05 was the old default, saved whenever any slider was; not a real choice.
    if (old.heel_rise_b !== 0.05) keep('heel_rise_mild', 'heel_rise_b');
    localStorage.setItem(STORAGE_KEY, JSON.stringify(kept));
  } catch {
    // storage unavailable or corrupt: use defaults
  }
}
migrateOldOverrides();

/** Remove every custom cutoff. */
export function resetThresholds() {
  localStorage.setItem(STORAGE_KEY, '{}');
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/**
 * Return the current effective thresholds: DEFAULT_THRESHOLDS merged with any
 * numeric overrides stored in localStorage.
 *
 * Only keys that exist in DEFAULT_THRESHOLDS and whose stored value parses as
 * a finite number are applied — invalid entries are silently ignored.
 *
 * Mirrors the behaviour of ThresholdConfig.from_db_overrides() but reads from
 * localStorage instead of a database.
 *
 * @returns {Record<string, number>}
 */
export function getThresholds() {
  const result = { ...DEFAULT_THRESHOLDS };

  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw !== null) {
      const overrides = JSON.parse(raw);
      if (overrides !== null && typeof overrides === 'object' && !Array.isArray(overrides)) {
        for (const [key, value] of Object.entries(overrides)) {
          if (Object.prototype.hasOwnProperty.call(DEFAULT_THRESHOLDS, key)) {
            const num = Number(value);
            if (Number.isFinite(num)) {
              result[key] = num;
            }
          }
        }
      }
    }
  } catch {
    // localStorage unavailable or JSON parse error — return defaults
  }

  return result;
}

/**
 * Merge `overrides` into the stored localStorage overrides.
 * Only keys present in DEFAULT_THRESHOLDS with finite numeric values are saved.
 * Existing stored overrides for keys not mentioned in `overrides` are preserved.
 *
 * @param {Record<string, number>} overrides
 */
export function saveThresholdOverrides(overrides) {
  let stored = {};
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw !== null) {
      const parsed = JSON.parse(raw);
      if (parsed !== null && typeof parsed === 'object' && !Array.isArray(parsed)) {
        stored = parsed;
      }
    }
  } catch {
    // start fresh if storage is corrupt
  }

  for (const [key, value] of Object.entries(overrides)) {
    if (Object.prototype.hasOwnProperty.call(DEFAULT_THRESHOLDS, key)) {
      const num = Number(value);
      if (Number.isFinite(num)) {
        stored[key] = num;
      }
    }
  }

  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(stored));
  } catch {
    // storage quota exceeded or unavailable — fail silently
  }
}
