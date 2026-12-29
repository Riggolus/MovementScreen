/**
 * calibration_panel.js
 * Settings > Data: calibration mode and its export.
 */
import { icon } from '../icons.js';
import { getAllEntries } from '../db/local_db.js';
import { writeCalibration } from './trace.js';
import { readTruth } from './truth.js';
import { isCoachMode, setCoachMode } from '../reference/reference.js';

const MODE_KEY = 'ms_calibration';
export const getCalibrating = () => localStorage.getItem(MODE_KEY) === '1';

export function mountCalibrationPanel(root, download) {
  root.innerHTML = `
    <div class="settings-section">
      <p class="settings-section-title">Coach mode (trial)</p>
      <label class="settings-toggle-row">
        <span class="settings-toggle-label">
          <span>Coach mode</span>
          <span class="settings-toggle-desc">Lets you record your own technique for the bodyweight squat, and compares later squats on this phone with it</span>
        </span>
        <input type="checkbox" id="d-coach" class="settings-toggle" ${isCoachMode() ? 'checked' : ''} />
      </label>
    </div>
    <div class="settings-section">
      <p class="settings-section-title">Calibration</p>
      <label class="settings-toggle-row">
        <span class="settings-toggle-label">
          <span>Calibration mode</span>
          <span class="settings-toggle-desc">Keeps extra tracking detail and asks what really happened after each test, to find where the app gets it wrong. Uses more storage</span>
        </span>
        <input type="checkbox" id="d-calibrating" class="settings-toggle" ${getCalibrating() ? 'checked' : ''} />
      </label>
      <p class="settings-section-desc">The file holds joint positions, back outlines, body lengths, age range and sex, with no video, name or pain answers. Ask other people before you record and share theirs. The extra detail isn't part of a normal backup.</p>
      <div class="data-actions">
        <button type="button" class="btn-ghost" id="d-calibration">${icon('download', 18)} Export calibration file</button>
      </div>
      <p class="data-status" id="d-calibration-status" role="status"></p>
    </div>`;
  const $ = id => root.querySelector(`#${id}`), status = $('d-calibration-status');
  $('d-coach').addEventListener('change', e => setCoachMode(e.target.checked));
  $('d-calibrating').addEventListener('change', e => localStorage.setItem(MODE_KEY, e.target.checked ? '1' : '0'));
  $('d-calibration').addEventListener('click', async () => {
    status.textContent = '';
    try {
      const traced = (await getAllEntries()).filter(e => e.replay?.trace);
      const ready = traced.map(({ record, replay }) => ({ record: { ...record, truth: readTruth(record.truth, record) }, trace: replay.trace })).filter(e => e.record.truth);
      const waiting = traced.length - ready.length, rest = waiting ? ` ${waiting} more still need${waiting === 1 ? 's' : ''} you to say what happened. Open ${waiting === 1 ? 'it' : 'them'} in Progress.` : '';
      if (ready.length === 0) { status.textContent = `There is nothing to export yet.${rest || ' Turn on calibration mode and record a test.'}`; return; }
      download(writeCalibration(ready), 'application/json', `movementscreen-calibration-${new Date().toLocaleDateString('en-CA')}.json`);
      status.textContent = `Exported ${ready.length} recording${ready.length === 1 ? '' : 's'}. Check your downloads.${rest}`;
    } catch (err) { status.textContent = `That didn't work. ${err?.message ?? ''}`; }
  });
}
