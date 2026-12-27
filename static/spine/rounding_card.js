/**
 * rounding_card.js
 * How the back rounding measurement is shown in results, history and reports.
 */
import { shownPercent } from './baseline.js';
import { backShapeHtml } from './back_shape.js';

const row = (label, v) => `
  <div class="round-row"><span>${label}</span>
    <span class="round-track" aria-hidden="true"><i style="width:${shownPercent(v)}%"></i></span>
    <strong>${shownPercent(v)}%</strong></div>`;

function viewHtml(view, showLabel) {
  const { spine } = view, title = showLabel ? `<p class="round-view">${view.label}</p>` : '';
  if (spine.problem) return `${title}<p>Not measured: ${spine.problem}.</p>`;
  const reps = spine.reps.map((v, i) => `rep ${i + 1}: ${v === null ? 'not clear' : `${shownPercent(v)}%`}`);
  return `${title}
    ${backShapeHtml(view.back_shapes)}
    ${row('Whole back', spine.total)}
    ${spine.lower === null ? '' : row('Lower back', spine.lower)}
    ${spine.upper === null ? '' : row('Upper back', spine.upper)}
    ${reps.length > 1 ? `<p class="round-reps">Whole back, ${reps.join(', ')}</p>` : ''}`;
}

/**
 * @param {Object} data - the assessment
 * @param {boolean} [invite] - suggest making a baseline when there is none
 */
export function roundingHtml(data, invite = false) {
  const views = (data.views ?? []).filter(v => v.spine);
  if (views.length === 0) {
    const could = ['squat', 'hinge'].includes(data.screen_type) && data.camera_angle !== 'anterior';
    return invite && could ? `
      <div class="round-card">
        <h2>Back rounding</h2>
        <p>Record your spine baseline once, and side-view squats and hip hinges will also show how much your back rounds.</p>
        <button type="button" class="watch-btn" data-spine-setup>Set up spine baseline</button>
      </div>` : '';
  }
  return `
    <div class="round-card">
      <h2>Back rounding <span class="round-tag">Experimental</span></h2>
      ${views.map(v => viewHtml(v, views.length > 1)).join('')}
      <p class="round-note">0% is your own flat back and 100% is your fully rounded back. It follows your outline, so clothing affects it. ${data.limits?.rounding ? `Rated from ${Math.round(data.limits.rounding * 100)}%.` : "It isn't rated and doesn't change your result."}</p>
    </div>`;
}
