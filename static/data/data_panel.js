/**
 * data_panel.js
 * Settings > Data: back up, restore, and export to a spreadsheet.
 */
import { icon } from '../icons.js';
import { getAssessments, getAllEntries, addEntries } from '../db/local_db.js';
import { mountCalibrationPanel } from '../calibration/calibration_panel.js';
import { writeBackup, readBackup, newEntries, writeCsv } from './backup.js';

const LAST_BACKUP_KEY = 'ms_last_backup';
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
const longDate = iso => new Date(iso).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' });

function readSettings() {
  return Object.fromEntries(Object.keys(localStorage).filter(k => k.startsWith('ms_') && k !== LAST_BACKUP_KEY)
    .map(k => [k, localStorage.getItem(k)]));
}

function download(pieces, type, name) {
  const url = URL.createObjectURL(new Blob(pieces, { type }));
  const link = Object.assign(document.createElement('a'), { href: url, download: name });
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}
const today = () => new Date().toLocaleDateString('en-CA'); // 2026-12-26

/**
 * @param {HTMLElement} root
 * @param {{thresholds: Object, visible: (a: Object) => Object}} opts - visible() hides findings that are turned off
 */
export function mountDataPanel(root, { thresholds, visible }) {
  root.innerHTML = `
    <div class="settings-section">
      <p class="settings-section-title">Backup</p>
      <p class="settings-section-desc">Your assessments are only stored in this browser. Clearing its data or losing this device deletes them, so save a backup now and then. It holds your assessments, replays, profile and settings, and isn't encrypted, so keep it somewhere private.</p>
      <div class="data-actions">
        <button type="button" class="btn-ghost" id="d-backup">${icon('download', 18)} Save a backup</button>
        <button type="button" class="btn-ghost" id="d-restore">${icon('upload', 18)} Restore a backup</button>
      </div>
      <input type="file" id="d-file" class="hidden" accept=".json,application/json" />
      <p class="data-note" id="d-last"></p>
      <div id="d-confirm"></div>
      <p class="data-status" id="d-status" role="status"></p>
    </div>
    <div class="settings-section">
      <p class="settings-section-title">Export</p>
      <p class="settings-section-desc">A spreadsheet of every result and measurement, for yourself or your physiotherapist. It can't be restored into the app.</p>
      <div class="data-actions">
        <button type="button" class="btn-ghost" id="d-csv">${icon('report', 18)} Export spreadsheet (CSV)</button>
      </div>
      <p class="data-status" id="d-csv-status" role="status"></p>
    </div>
    <div id="d-calib"></div>`;
  mountCalibrationPanel(root.querySelector('#d-calib'), (pieces, type, name) => download(pieces, type, name));
  const $ = id => root.querySelector(`#${id}`);
  const status = $('d-status'), confirmBox = $('d-confirm'), file = $('d-file');

  const showLast = () => {
    const last = localStorage.getItem(LAST_BACKUP_KEY);
    $('d-last').textContent = last ? `Last backup: ${longDate(last)}` : 'No backup saved from this device yet.';
  };
  showLast();

  /** Run a button's job once at a time, and say so if it fails. */
  const onClick = (btn, out, job) => btn.addEventListener('click', async () => {
    btn.disabled = true;
    out.textContent = '';
    try { out.textContent = await job(); } catch (err) { out.textContent = `That didn't work. ${err?.message ?? ''}`; }
    btn.disabled = false;
  });

  onClick($('d-backup'), status, async () => {
    const entries = await getAllEntries();
    download(writeBackup(entries, readSettings()), 'application/json', `movementscreen-backup-${today()}.json`);
    localStorage.setItem(LAST_BACKUP_KEY, new Date().toISOString());
    showLast();
    return `Backup created with ${plural(entries.length, 'assessment')}. Check your downloads.`;
  });

  onClick($('d-csv'), $('d-csv-status'), async () => {
    const assessments = await getAssessments(Infinity);
    if (assessments.length === 0) return 'There are no assessments to export yet.';
    download([writeCsv(assessments.map(visible), thresholds)], 'text/csv', `movementscreen-results-${today()}.csv`);
    return `Exported ${plural(assessments.length, 'assessment')}. Check your downloads.`;
  });

  $('d-restore').addEventListener('click', () => file.click());
  file.addEventListener('change', async () => {
    const chosen = file.files[0];
    file.value = ''; // so the same file can be chosen again
    if (!chosen) return;
    confirmBox.innerHTML = '';
    status.textContent = '';
    try {
      const backup = readBackup(await chosen.text());
      const existing = await getAssessments(Infinity);
      showConfirm(backup, newEntries(backup.entries, existing), existing.length === 0);
    } catch (err) { status.textContent = err?.message ?? "This file couldn't be read."; }
  });

  function showConfirm(backup, fresh, deviceIsEmpty) {
    const already = backup.entries.length - fresh.length;
    const hasSettings = Object.keys(backup.settings).length > 0;
    confirmBox.innerHTML = `
      <div class="data-confirm">
        <p><strong>${backup.createdAt ? `Backup from ${longDate(backup.createdAt)}` : 'Backup'}</strong></p>
        <p>${plural(fresh.length, 'assessment')} to add${already ? `, ${already} already on this device` : ''}${backup.skipped ? `, ${backup.skipped} unreadable` : ''}. Nothing you have now is deleted.</p>
        ${hasSettings ? `<label class="data-check"><input type="checkbox" id="d-settings" ${deviceIsEmpty ? 'checked' : ''} /> Also replace my profile, body measurements, cutoffs and other settings with the ones in this backup</label>` : ''}
        <div class="data-actions">
          <button type="button" class="btn-ghost" id="d-go">Restore</button>
          <button type="button" class="btn-ghost" id="d-cancel">Cancel</button>
        </div>
      </div>`;
    $('d-cancel').addEventListener('click', () => { confirmBox.innerHTML = ''; });
    onClick($('d-go'), status, async () => {
      const withSettings = !!$('d-settings')?.checked;
      await addEntries(fresh);
      if (withSettings) for (const [k, v] of Object.entries(backup.settings)) localStorage.setItem(k, v);
      confirmBox.innerHTML = '';
      const done = `Restored ${plural(fresh.length, 'assessment')}${withSettings ? ' and your settings' : ''}.`;
      if (!withSettings) return done;
      setTimeout(() => location.reload(), 1500); // settings are read when the app starts
      return `${done} Restarting…`;
    });
  }
}
