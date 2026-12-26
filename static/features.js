/**
 * features.js
 * Parts of the app that are built but not offered yet.
 */

/**
 * The walking (gait) test. When off it can't be started and is left out of
 * settings, the tutorial and progress. Walks already recorded stay in
 * "All sessions", backups and exports.
 */
export const GAIT_ENABLED = false;

/** Whether an assessment belongs to a test that is currently offered. */
export const isOffered = a => GAIT_ENABLED || a.screen_type !== 'gait';
