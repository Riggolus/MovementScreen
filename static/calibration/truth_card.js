/**
 * truth_card.js
 * "What really happened?" under a result, in calibration mode.
 */
import { FORMS, countsReps, faultsFor, judge, measuredFor, readTruth } from './truth.js';

const PERSON_KEY = 'ms_calibration_person';
export const getPerson = () => localStorage.getItem(PERSON_KEY) ?? '';
export const savePerson = code => localStorage.setItem(PERSON_KEY, code.trim().slice(0, 12));

const escape = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);

/**
 * @param {HTMLElement} root
 * @param {Object} record - as stored, with its id
 * @param {{hidden: string[], save: (truth: Object) => Promise<void>}} opts
 */
export function mountTruthCard(root, record, { hidden, save }) {
  let truth = readTruth(record.truth, record);

  function showSaved() {
    const checks = judge(record, record, truth, hidden);
    root.innerHTML = `
      <div class="round-card truth-card">
        <h2>What really happened</h2>
        <p>Saved for calibration.${checks.length ? '' : ' There was nothing to check it against, but its numbers still help.'}</p>
        ${checks.length ? `<ul class="truth-checks">${checks.map(c => `<li data-ok="${c.ok}"><strong>${c.ok ? 'Right' : 'Wrong'}</strong> ${escape(c.text)}</li>`).join('')}</ul>` : ''}
        <button type="button" class="watch-btn" data-edit>Change</button>
      </div>`;
    root.querySelector('[data-edit]').addEventListener('click', showForm);
  }

  function showForm() {
    const old = truth ?? { form: null, faults: [], reps: [], measured: {}, note: '', person: getPerson() };
    const faults = faultsFor(record), chosen = new Set(old.faults);
    let form = old.form;
    const views = record.views ?? [];
    const number = (id, label, value, step = 1) => `<label>${label}<input type="number" inputmode="numeric" min="0" step="${step}" data-number="${id}" value="${value ?? ''}" /></label>`;
    root.innerHTML = `
      <div class="round-card truth-card">
        <h2>What really happened?</h2>
        <p>Calibration mode is on. Leave anything you're not sure of empty.</p>
        <div class="truth-options" role="group" aria-label="How you moved">
          ${Object.entries(FORMS).filter(([k]) => k !== 'fault' || faults.length).map(([k, label]) => `<button type="button" class="toggle-btn" data-form="${k}">${label}</button>`).join('')}
        </div>
        <div class="truth-options" data-faults role="group" aria-label="What you did on purpose">
          ${faults.map(f => `<button type="button" class="toggle-btn" data-fault="${f.key}">${f.label}</button>`).join('')}
        </div>
        <div class="truth-numbers">
          ${countsReps(record.screen_type) ? views.map((v, i) => number(`reps:${i}`, `Reps you did${views.length > 1 ? `, ${v.label.toLowerCase()}` : ''}`, old.reps[i])).join('') : ''}
          ${measuredFor(record).map(m => number(m.id, `${m.label}, if you measured it (${m.unit.trim() === '°' ? 'degrees' : 'seconds'})`, old.measured[m.id])).join('')}
          <label>Person code, not a name<input type="text" maxlength="12" data-person value="${escape(old.person)}" placeholder="A" /></label>
          <label>Note<input type="text" maxlength="200" data-note value="${escape(old.note)}" placeholder="Loose shirt, dark room…" /></label>
        </div>
        <p class="truth-error" role="alert"></p>
        <button type="button" class="btn-primary" data-save>Save</button>
      </div>`;
    const $ = s => root.querySelector(s);
    const paint = () => {
      $('.truth-error').textContent = '';
      root.querySelectorAll('[data-form]').forEach(b => { b.classList.toggle('active', b.dataset.form === form); b.setAttribute('aria-pressed', b.dataset.form === form); });
      root.querySelectorAll('[data-fault]').forEach(b => { b.classList.toggle('active', chosen.has(b.dataset.fault)); b.setAttribute('aria-pressed', chosen.has(b.dataset.fault)); });
      $('[data-faults]').classList.toggle('hidden', form !== 'fault');
    };
    paint();
    root.querySelectorAll('[data-form]').forEach(b => b.addEventListener('click', () => { form = b.dataset.form; paint(); }));
    root.querySelectorAll('[data-fault]').forEach(b => b.addEventListener('click', () => { if (!chosen.delete(b.dataset.fault)) chosen.add(b.dataset.fault); paint(); }));
    $('[data-save]').addEventListener('click', async () => {
      const problem = !form ? 'Choose how you moved.' : form === 'fault' && chosen.size === 0 ? 'Choose what you did on purpose.' : null;
      if (problem) { $('.truth-error').textContent = problem; return; }
      const value = id => { const v = root.querySelector(`[data-number="${id}"]`)?.value; return v ? Number(v) : null; };
      savePerson($('[data-person]').value);
      const next = readTruth({
        form, faults: [...chosen], reps: views.map((_, i) => value(`reps:${i}`)),
        measured: Object.fromEntries(measuredFor(record).map(m => [m.id, value(m.id)]).filter(([, v]) => v !== null)),
        note: $('[data-note]').value.trim(), person: getPerson(), at: new Date().toISOString(),
      }, record);
      try { await save(next); } catch { $('.truth-error').textContent = "That couldn't be saved. The device may be full."; return; }
      truth = record.truth = next;
      showSaved();
    });
  }
  if (truth) showSaved(); else showForm();
}
