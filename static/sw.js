const CACHE = 'movementscreen-v108';
// Optional 30 MB model: fetched only when turned on, and kept across app updates.
const MODEL_CACHE = 'movementscreen-models-1';
// Exercises are downloaded when first opened, and kept across app updates
const EXERCISE_CACHE = 'movementscreen-exercises-1';
const isExercise = url => /^\/(static\/exercises\/library\/.+\.json|api\/exercises\/[^/]+)$/.test(url.pathname) && url.searchParams.has('v');
const EXERCISE_LIST = '/static/exercises/library/index.json';
// These change without an app update, so the newest is asked for first. The last copy is for offline use
const CHANGES = [EXERCISE_LIST, '/api/exercises', '/api/baselines'];
const GIVE_UP_MS = 4000; // a sleeping server takes a minute, so don't wait when there is a copy
const isOptionalModel = url => url.pathname.endsWith('/pose_landmarker_heavy.task');

const ASSETS = [
  '/',
  '/manifest.json',
  '/static/style.css',
  '/static/app.js',
  '/static/icons.js',
  '/static/features.js',
  '/static/voice.js',
  '/static/server.js',
  '/static/progress_view.js',
  '/static/replay/joints.js',
  '/static/replay/curve_overlay.js',
  '/static/replay/replay_data.js',
  '/static/replay/replay_view.js',
  '/static/analysis/reps.js',
  '/static/analysis/progress.js',
  '/static/analysis/confidence.js',
  '/static/data/backup.js',
  '/static/data/binary.js',
  '/static/calibration/trace.js',
  '/static/calibration/truth.js',
  '/static/calibration/truth_card.js',
  '/static/calibration/calibration_panel.js',
  '/static/spine/outline.js',
  '/static/spine/outline_chart.js',
  '/static/spine/baseline.js',
  '/static/spine/back_shape.js',
  '/static/spine/spine_tracker.js',
  '/static/spine/spine_scan.js',
  '/static/spine/rounding_card.js',
  '/static/spine/back_tests.js',
  '/static/spine/measured_card.js',
  '/static/spine/back_ratings.js',
  '/static/guided/plan.js',
  '/static/guided/whole_body.js',
  '/static/guided/guided_view.js',
  '/static/data/data_panel.js',
  '/static/data/save_file.js',
  '/static/exercises/schema.js',
  '/static/exercises/measures.js',
  '/static/exercises/coach.js',
  '/static/exercises/library.js',
  '/static/exercises/workout.js',
  '/static/exercises/back_log.js',
  '/static/exercises/history.js',
  '/static/exercises/dose.js',
  '/static/exercises/tempo.js',
  '/static/exercises/effort.js',
  '/static/exercises/units.js',
  '/static/exercises/exercise_view.js',
  '/static/reference/reference.js',
  '/static/reference/reference_view.js',
  '/static/reference/demo_from.js',
  '/static/reference/range_overlay.js',
  '/static/reference/admin.js',
  '/static/reference/draft_edit.js',
  '/static/reference/draft_view.js',
  '/static/speed/rep_speed.js',
  '/static/speed/speed_view.js',
  '/static/speed/speed.js',
  '/static/reference/admin_panel.js',
  '/static/reference/published.js',
  '/static/plans/rules.js',
  '/static/plans/plan.js',
  '/static/plans/request.js',
  '/static/plans/questions.js',
  '/static/plans/plan_view.js',
  EXERCISE_LIST,
  '/static/demos/scenes.js',
  '/static/demos/player.js',
  '/static/demos/athlete.js',
  '/static/demos/turn.js',
  '/static/demos/thumb.js',
  '/static/demos/loader.js',
  '/static/demos/joint_chart.js',
  '/static/home/today_view.js',
  '/static/me/me_view.js',
  '/static/watch/heart.js',
  '/static/fonts/outfit.woff2',
  '/static/analysis/movement_summary.js',
  '/static/analysis/aggregator.js',
  '/static/analysis/overhead.js',
  '/static/analysis/session.js',
  '/static/analysis/depth.js',
  '/static/analysis/body_measurements.js',
  '/static/body/body_view.js',
  '/static/body/figure.js',
  '/static/pose/models.js',
  '/static/pose/camera.js',
  '/static/pose/compare_models.js',
  '/static/analysis/compensation.js',
  '/static/analysis/geometry.js',
  '/static/analysis/ratings.js',
  '/static/analysis/joint_angles.js',
  '/static/analysis/screens.js',
  '/static/analysis/thresholds.js',
  '/static/db/local_db.js',
  '/static/mediapipe/vision_bundle.mjs',
  '/static/mediapipe/wasm/vision_wasm_internal.js',
  '/static/mediapipe/wasm/vision_wasm_internal.wasm',
  '/static/mediapipe/wasm/vision_wasm_nosimd_internal.js',
  '/static/mediapipe/wasm/vision_wasm_nosimd_internal.wasm',
  '/static/mediapipe/pose_landmarker_full.task',
  '/static/icons/icon.svg',
  '/static/icons/icon-192.png',
  '/static/icons/icon-512.png',
];

// Install: cache all local assets (individual failures don't abort install)
self.addEventListener('install', event => {
  event.waitUntil(
    caches.open(CACHE).then(cache =>
      Promise.allSettled(ASSETS.map(url => cache.add(url)))
    )
  );
  self.skipWaiting();
});

// Activate: delete old caches
self.addEventListener('activate', event => {
  event.waitUntil(
    caches.keys().then(keys =>
      Promise.all(keys.filter(k => ![CACHE, MODEL_CACHE, EXERCISE_CACHE].includes(k)).map(k => caches.delete(k)))
    )
  );
  self.clients.claim();
});

// Fetch: cache-first for same-origin, network-only for CDN (MediaPipe)
self.addEventListener('fetch', event => {
  if (event.request.method !== 'GET') return;

  const url = new URL(event.request.url);

  // The test page changes often, so always load it fresh
  if (url.pathname.startsWith('/static/spine_test/')) return;

  // Let CDN requests (MediaPipe, Google Fonts) go straight to network
  if (url.origin !== self.location.origin) return;

  if (CHANGES.includes(url.pathname)) { event.respondWith(newestOf(event)); return; }
  if (url.pathname.startsWith('/api/') && !isExercise(url)) return;

  event.respondWith(
    caches.match(event.request).then(cached => {
      if (cached) return cached;
      return fetch(event.request).then(response => {
        if (response.ok) {
          // Clone now: once the page starts reading the response it can't be cloned
          const copy = response.clone();
          event.waitUntil(
            caches.open(isExercise(url) ? EXERCISE_CACHE : isOptionalModel(url) ? MODEL_CACHE : CACHE).then(async cache => {
              if (isExercise(url)) await cache.delete(event.request, { ignoreSearch: true }); // the older version
              return cache.put(event.request, copy);
            })
          );
        }
        return response;
      });
    })
  );
});

async function newestOf(event) {
  const kept = await caches.match(event.request);
  const fresh = fetch(event.request).then(response => {
    if (!response.ok) throw new Error(response.status);
    const copy = response.clone();
    return caches.open(EXERCISE_CACHE).then(cache => cache.put(event.request, copy)).then(() => response, () => response);
  });
  event.waitUntil(fresh.catch(() => {}));
  if (!kept) return fresh.catch(() => Response.error());
  const late = new Promise(done => setTimeout(() => done(kept), GIVE_UP_MS));
  return Promise.race([fresh.catch(() => kept), late]);
}
