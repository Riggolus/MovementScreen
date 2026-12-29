/**
 * local_db.js
 * IndexedDB wrapper for offline assessment storage.
 *
 * DB name    : MovementScreenDB
 * Version    : 3
 * Object store: assessments
 *   - keyPath      : id  (autoIncrement)
 *   - index recorded_at (not unique)
 *   - index synced      (not unique)
 * Object store: replays, one per assessment
 *   - keyPath      : assessment_id
 * Object store: workouts, as exercises/history.js makes them
 *   - keyPath      : id  (autoIncrement)
 *
 * All public functions return Promises.
 * Raw IDBRequest events are wrapped manually — no async/await over IDB calls.
 */

import { upgradeAssessment } from '../analysis/ratings.js';

const DB_NAME    = 'MovementScreenDB';
const DB_VERSION = 3;
const STORE      = 'assessments';
const REPLAYS    = 'replays';
const WORKOUTS   = 'workouts';

// ---------------------------------------------------------------------------
// openDB
// ---------------------------------------------------------------------------

/** @type {IDBDatabase|null} */
let _db = null;

/**
 * Open (or create) the IndexedDB database.
 * The resolved IDBDatabase instance is cached for subsequent calls.
 *
 * @returns {Promise<IDBDatabase>}
 */
export function openDB() {
  if (_db) return Promise.resolve(_db);

  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);

    req.onupgradeneeded = (event) => {
      const db = event.target.result;

      if (!db.objectStoreNames.contains(STORE)) {
        const store = db.createObjectStore(STORE, { keyPath: 'id', autoIncrement: true });
        store.createIndex('recorded_at', 'recorded_at', { unique: false });
        store.createIndex('synced',      'synced',      { unique: false });
      }
      if (!db.objectStoreNames.contains(REPLAYS)) db.createObjectStore(REPLAYS, { keyPath: 'assessment_id' });
      if (!db.objectStoreNames.contains(WORKOUTS)) db.createObjectStore(WORKOUTS, { keyPath: 'id', autoIncrement: true });
    };

    req.onsuccess = (event) => {
      _db = event.target.result;
      // Let a newer version of the app in another tab upgrade the database
      _db.onversionchange = () => { _db.close(); _db = null; };
      resolve(_db);
    };

    req.onerror = (event) => {
      reject(event.target.error);
    };

    req.onblocked = () => reject(new Error('MovementScreen is open in another tab. Close it and try again.'));
  });
}

// ---------------------------------------------------------------------------
// saveAssessment
// ---------------------------------------------------------------------------

/**
 * Save a new assessment record and return its auto-assigned id.
 *
 * Expected shape of `data`:
 * {
 *   screen_type, camera_angle, lead_side,
 *   frame_count, worst_severity, has_findings,
 *   recorded_at,   // ISO string
 *   screen_name,
 *   findings,      // array
 *   stats,         // array
 *   synced,        // boolean
 *   server_id,     // string|null
 * }
 *
 * @param {Object} data
 * @returns {Promise<number>} the new record id
 */
export function saveAssessment(data) {
  return openDB().then((db) => {
    return new Promise((resolve, reject) => {
      const tx  = db.transaction(STORE, 'readwrite');
      const req = tx.objectStore(STORE).add(data);

      req.onsuccess = (event) => {
        resolve(event.target.result);
      };

      req.onerror = (event) => {
        reject(event.target.error);
      };
    });
  });
}

// ---------------------------------------------------------------------------
// getAssessments
// ---------------------------------------------------------------------------

/**
 * Return up to `limit` assessments sorted by recorded_at descending.
 *
 * IndexedDB cursors iterate in ascending key order by default; we open the
 * recorded_at index with direction 'prev' to get newest-first.
 *
 * @param {number} [limit=50]
 * @returns {Promise<Object[]>}
 */
export function getAssessments(limit = 50) {
  return openDB().then((db) => {
    return new Promise((resolve, reject) => {
      const tx      = db.transaction(STORE, 'readonly');
      const index   = tx.objectStore(STORE).index('recorded_at');
      const results = [];

      const req = index.openCursor(null, 'prev');

      req.onsuccess = (event) => {
        const cursor = event.target.result;
        if (cursor && results.length < limit) {
          results.push(upgradeAssessment(cursor.value));
          cursor.continue();
        } else {
          resolve(results);
        }
      };

      req.onerror = (event) => {
        reject(event.target.error);
      };
    });
  });
}

// ---------------------------------------------------------------------------
// getAssessment
// ---------------------------------------------------------------------------

/**
 * Return a single assessment by id, or null if not found.
 *
 * @param {number} id
 * @returns {Promise<Object|null>}
 */
export function getAssessment(id) {
  return openDB().then((db) => {
    return new Promise((resolve, reject) => {
      const tx  = db.transaction(STORE, 'readonly');
      const req = tx.objectStore(STORE).get(id);

      req.onsuccess = (event) => {
        resolve(upgradeAssessment(event.target.result ?? null));
      };

      req.onerror = (event) => {
        reject(event.target.error);
      };
    });
  });
}

// ---------------------------------------------------------------------------
// deleteAssessment
// ---------------------------------------------------------------------------

/**
 * Delete a single assessment by id.
 *
 * @param {number} id
 * @returns {Promise<void>}
 */
export function deleteAssessment(id) {
  return openDB().then((db) => {
    return new Promise((resolve, reject) => {
      const tx = db.transaction([STORE, REPLAYS], 'readwrite');
      tx.objectStore(STORE).delete(id);
      tx.objectStore(REPLAYS).delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror    = () => reject(tx.error);
    });
  });
}

/** Add what really happened to a saved assessment, in calibration mode. */
export function saveTruth(id, truth) {
  return openDB().then((db) => new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, 'readwrite'), store = tx.objectStore(STORE), req = store.get(id);
    req.onsuccess = () => { if (req.result) store.put({ ...req.result, truth }); else tx.abort(); };
    tx.oncomplete = () => resolve();
    tx.onerror = tx.onabort = () => reject(tx.error ?? new Error('Not found'));
  }));
}

// ---------------------------------------------------------------------------
// Replays
// ---------------------------------------------------------------------------

/** Kept apart from assessments so listing history stays fast. */
export function saveReplay(assessmentId, replay) {
  return openDB().then((db) => new Promise((resolve, reject) => {
    const tx = db.transaction(REPLAYS, 'readwrite');
    tx.objectStore(REPLAYS).put({ ...replay, assessment_id: assessmentId });
    tx.oncomplete = () => resolve();
    tx.onerror = tx.onabort = () => reject(tx.error);
  }));
}

/** @returns {Promise<Object|null>} null for assessments recorded before replays */
export function getReplay(assessmentId) {
  return openDB().then((db) => new Promise((resolve, reject) => {
    const req = db.transaction(REPLAYS, 'readonly').objectStore(REPLAYS).get(assessmentId);
    req.onsuccess = () => resolve(req.result ?? null);
    req.onerror   = () => reject(req.error);
  }));
}

// ---------------------------------------------------------------------------
// Workouts
// ---------------------------------------------------------------------------

/** Add one or more. Adds all of them or none. @returns {Promise<number[]>} their ids */
export function addWorkouts(records) {
  return openDB().then((db) => new Promise((resolve, reject) => {
    const tx = db.transaction(WORKOUTS, 'readwrite');
    const added = records.map(r => tx.objectStore(WORKOUTS).add(r));
    tx.oncomplete = () => resolve(added.map(a => a.result));
    tx.onerror = tx.onabort = () => reject(tx.error ?? new Error('There may not be enough space.'));
  }));
}

/** Replaces a saved one, found by its id. */
export function changeWorkout(record) {
  return openDB().then((db) => new Promise((resolve, reject) => {
    const tx = db.transaction(WORKOUTS, 'readwrite');
    tx.objectStore(WORKOUTS).put(record);
    tx.oncomplete = () => resolve();
    tx.onerror = tx.onabort = () => reject(tx.error ?? new Error('There may not be enough space.'));
  }));
}

/** @returns {Promise<Object[]>} newest first */
export function getWorkouts() {
  return openDB().then((db) => new Promise((resolve, reject) => {
    const req = db.transaction(WORKOUTS, 'readonly').objectStore(WORKOUTS).getAll();
    req.onsuccess = () => resolve(req.result.sort((a, b) => Date.parse(b.recorded_at) - Date.parse(a.recorded_at)));
    req.onerror   = () => reject(req.error);
  }));
}

export function deleteWorkout(id) {
  return openDB().then((db) => new Promise((resolve, reject) => {
    const tx = db.transaction(WORKOUTS, 'readwrite');
    tx.objectStore(WORKOUTS).delete(id);
    tx.oncomplete = () => resolve();
    tx.onerror = tx.onabort = () => reject(tx.error);
  }));
}

// ---------------------------------------------------------------------------
// Backup
// ---------------------------------------------------------------------------

/** Every assessment exactly as stored, oldest first, with its replay or null. */
export function getAllEntries() {
  return openDB().then((db) => new Promise((resolve, reject) => {
    const tx = db.transaction([STORE, REPLAYS], 'readonly');
    const records = tx.objectStore(STORE).getAll();
    const replays = tx.objectStore(REPLAYS).getAll();
    tx.oncomplete = () => {
      const byId = new Map(replays.result.map(r => [r.assessment_id, r]));
      resolve(records.result.map(record => ({ record, replay: byId.get(record.id) ?? null })));
    };
    tx.onerror = tx.onabort = () => reject(tx.error);
  }));
}

/** Add assessments with their replays, under new ids. Adds all of them or none. */
export function addEntries(entries) {
  return openDB().then((db) => new Promise((resolve, reject) => {
    const tx = db.transaction([STORE, REPLAYS], 'readwrite');
    for (const { record, replay } of entries) {
      const req = tx.objectStore(STORE).add(record);
      if (replay) req.onsuccess = () => tx.objectStore(REPLAYS).put({ ...replay, assessment_id: req.result });
    }
    tx.oncomplete = () => resolve();
    tx.onerror = tx.onabort = () => reject(tx.error ?? new Error('There may not be enough space.'));
  }));
}

// ---------------------------------------------------------------------------
// markSynced
// ---------------------------------------------------------------------------

/**
 * Mark an assessment as synced and record the server-assigned id.
 *
 * @param {number} id       - local IndexedDB id
 * @param {string} serverId - server-side id returned after sync
 * @returns {Promise<void>}
 */
export function markSynced(id, serverId) {
  return openDB().then((db) => {
    return new Promise((resolve, reject) => {
      const tx    = db.transaction(STORE, 'readwrite');
      const store = tx.objectStore(STORE);
      const getReq = store.get(id);

      getReq.onsuccess = (event) => {
        const record = event.target.result;
        if (!record) {
          resolve();
          return;
        }
        record.synced    = true;
        record.server_id = serverId;

        const putReq = store.put(record);

        putReq.onsuccess = () => {
          resolve();
        };

        putReq.onerror = (putEvent) => {
          reject(putEvent.target.error);
        };
      };

      getReq.onerror = (event) => {
        reject(event.target.error);
      };
    });
  });
}

// ---------------------------------------------------------------------------
// getUnsynced
// ---------------------------------------------------------------------------

/**
 * Return all assessments where synced === false.
 *
 * Uses the synced index with a key range matching boolean false.
 * IndexedDB stores booleans as-is and IDBKeyRange works with them.
 *
 * @returns {Promise<Object[]>}
 */
export function getUnsynced() {
  return openDB().then((db) => {
    return new Promise((resolve, reject) => {
      const tx      = db.transaction(STORE, 'readonly');
      const index   = tx.objectStore(STORE).index('synced');
      const results = [];

      // IDBKeyRange.only(false) matches records where synced === false
      const range = IDBKeyRange.only(false);
      const req   = index.openCursor(range);

      req.onsuccess = (event) => {
        const cursor = event.target.result;
        if (cursor) {
          results.push(cursor.value);
          cursor.continue();
        } else {
          resolve(results);
        }
      };

      req.onerror = (event) => {
        reject(event.target.error);
      };
    });
  });
}
