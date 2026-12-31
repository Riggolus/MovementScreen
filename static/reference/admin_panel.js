/**
 * admin_panel.js
 * Settings > Data: signing in as the admin, and a copy of every baseline.
 */
import { icon } from '../icons.js';
import { exportAll, isAdmin, signIn, signOut } from './admin.js';

/** @param {() => void} changed - after signing in or out */
export function mountAdminPanel(root, download, changed = () => {}) {
  const show = (message = '') => {
    root.innerHTML = isAdmin() ? `
      <div class="settings-section">
        <p class="settings-section-title">Admin</p>
        <p class="settings-section-desc">You're signed in on this phone. Open any exercise where the app counts your reps with the camera to record your technique. Nobody else is affected until you publish it.</p>
        <div class="data-actions">
          <button type="button" class="btn-ghost" id="a-export">${icon('download', 18)} Download all baselines</button>
          <button type="button" class="btn-ghost" id="a-out">Sign out</button>
        </div>
        <p class="data-status" role="status"></p>
      </div>` : `
      <details class="settings-section admin-sign-in">
        <summary class="settings-section-title">Admin sign-in</summary>
        <form>
          <label for="a-pass" class="settings-section-desc">Passphrase</label>
          <input type="password" id="a-pass" autocomplete="current-password" required />
          <div class="data-actions"><button type="submit" class="btn-ghost">Sign in</button></div>
        </form>
        <p class="data-status" role="status"></p>
      </details>`;
    const status = root.querySelector('.data-status');
    status.textContent = message;
    const job = async (button, waiting, work) => {
      button.disabled = true;
      status.textContent = waiting;
      try { await work(); } catch (err) { status.textContent = err.message; }
      button.disabled = false;
    };
    root.querySelector('form')?.addEventListener('submit', e => {
      e.preventDefault();
      job(root.querySelector('[type=submit]'), 'Signing in. This can take a minute if the server was asleep…', async () => { await signIn(root.querySelector('#a-pass').value); show('To check new exercises, open Exercises.'); changed(); });
    });
    root.querySelector('#a-out')?.addEventListener('click', () => { signOut(); show(); changed(); });
    root.querySelector('#a-export')?.addEventListener('click', e => job(e.currentTarget, 'Getting them…', async () => {
      const all = await exportAll();
      const place = await download([JSON.stringify(all)], 'application/json', `movementscreen-baselines-${new Date().toLocaleDateString('en-CA')}.json`);
      status.textContent = !place ? 'Not saved, because no place was chosen.' : `Exported ${all.baselines.length} version${all.baselines.length === 1 ? '' : 's'}. ${place}`;
    }));
  };
  show();
}
