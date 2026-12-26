/**
 * guided_view.js
 * The screens of the guided full assessment: start, each step, and the
 * whole-body report. Recording itself is left to the app.
 */
import { icon } from '../icons.js';
import { RATING_COLOR, RATING_LABEL, bySeverity, formatMeasurement, statusText } from '../analysis/ratings.js';
import { measuredHtml } from '../spine/measured_card.js';
import { getSpine } from '../spine/baseline.js';
import { getBody } from '../analysis/body_measurements.js';
import { isBackTest } from '../spine/back_tests.js';
import { STEPS, hasFinishedOne, getSession, startSession, endSession, markStep, nextStep, plannedSteps } from './plan.js';
import { computeWholeBody, shortName } from './whole_body.js';

const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

/** Home screen: start, or carry on with, a full assessment. */
export function fullCardHtml() {
  const session = getSession(), first = !hasFinishedOne();
  const done = session ? session.steps.filter(k => session.done[k]).length : 0;
  return `
    <button type="button" class="full-card${first || session ? ' is-first' : ''}" id="full-open">
      <span class="full-card-text">
        ${session ? '' : first ? '<span class="full-card-tag">Best place to start</span>' : ''}
        <strong>${session ? 'Continue your full assessment' : 'Full assessment'}</strong>
        <span>${session ? `${done} of ${session.steps.length} steps done` : 'A guided run through every movement, read together as one system'}</span>
      </span>
      ${icon('chevronRight', 20)}
    </button>`;
}

/**
 * @param {HTMLElement} root
 * @param {Object} app
 * @param {(step) => void} app.run - film a step
 * @param {(root, step) => void} app.instructions - fill in the demo and how-to
 * @param {(id: string) => void} app.finish - show the report
 * @param {() => void} app.home
 * @param {() => void} app.settings
 */
export function createGuidedView(root, app) {
  const on = (id, fn) => root.querySelector(id)?.addEventListener('click', fn);

  function renderStart() {
    const steps = plannedSteps(), stages = [...new Set(steps.map(s => s.stage))];
    root.innerHTML = `
      <div class="guided">
        <h1>Full assessment</h1>
        <p class="guided-lead">Your body moves as one system, so a problem in one place often shows up in another. This runs through ${plural(steps.length, 'step')} and then looks at them together.</p>
        <ol class="guided-plan">${stages.map(stage => `
          <li><h2>${stage}</h2><ul>${steps.filter(s => s.stage === stage).map(s => `<li>${s.screen ? icon(s.screen, 22) : icon('ruler', 22)}<span>${s.name}</span></li>`).join('')}</ul></li>`).join('')}
        </ol>
        <p class="guided-note">Wear fitted clothing and clear some floor space. You can skip any step, or stop and carry on later today. Leave out anything that hurts.</p>
        <div class="guided-actions">
          <button class="btn-primary" id="g-begin">Start</button>
          <button class="guided-link" id="g-choose">Choose which movements to include</button>
          <button class="guided-link" id="g-home">Do a single test instead</button>
        </div>
      </div>`;
    on('#g-begin', () => { startSession(); open(); });
    on('#g-choose', app.settings);
    on('#g-home', app.home);
  }

  /** What to say about the step that was just filmed. */
  function outcomeHtml(last) {
    if (!last) return '';
    if (last.message) return `<div class="guided-outcome is-warn"><p>${last.message}</p></div>`;
    const { record, name } = last;
    if (record?.pain?.reported) {
      return `<div class="pain-banner"><strong>You reported pain in the ${name.toLowerCase()}</strong><p>Think about stopping here and seeing a doctor or physiotherapist. If you carry on, skip anything that could bring it back.</p></div>`;
    }
    if (record?.worst_severity === 'not_assessable') {
      return `<div class="guided-outcome is-warn"><p><strong>${name} couldn't be rated.</strong> ${record.not_assessable_reason}</p><button class="guided-link" id="g-again">Try it again</button></div>`;
    }
    return `<div class="guided-outcome"><p>${icon('check', 18)} ${name} saved. Results come at the end.</p></div>`;
  }

  /** @param {{name, record?, step?, message?}} [last] - the step just filmed */
  function open(last) {
    const session = getSession();
    if (!session) { renderStart(); window.scrollTo(0, 0); return; }
    const step = nextStep(session);
    const number = step ? session.steps.indexOf(step.key) + 1 : session.steps.length;
    const started = STEPS.some(s => s.screen && session.done[s.key] === 'done');
    const keep = step?.key === 'body' ? getBody() && 'Keep my saved measurements' : step?.key === 'baseline' ? getSpine() && 'Keep my last baseline' : null;
    root.innerHTML = `
      <div class="guided">
        ${outcomeHtml(last)}
        <div class="guided-progress" role="progressbar" aria-valuemin="0" aria-valuemax="${session.steps.length}" aria-valuenow="${number}" aria-label="Step ${number} of ${session.steps.length}">
          ${session.steps.map(k => `<i class="${session.done[k] ?? (k === step?.key ? 'now' : '')}"></i>`).join('')}
        </div>
        ${step ? `
          <p class="guided-stage">Step ${number} of ${session.steps.length} · ${step.stage}</p>
          <h1>${step.name}</h1>
          <p class="guided-lead">${step.why}</p>
          <div class="guided-actions">
            <button class="btn-primary" id="g-go">${icon('camera', 20)} Start</button>
            <div class="guided-row">
              <button class="guided-link" id="g-skip">${keep || 'Skip this one'}</button>
              ${started ? '<button class="guided-link" id="g-end">Finish with what I have</button>' : '<button class="guided-link" id="g-cancel">Cancel</button>'}
            </div>
          </div>
          <div id="g-how"></div>` : `
          <h1>That's everything</h1>
          <div class="guided-actions"><button class="btn-primary" id="g-end">See your results</button></div>`}
      </div>`;
    if (step) app.instructions(root.querySelector('#g-how'), step);
    on('#g-go', () => app.run(step));
    on('#g-again', () => app.run(last.step));
    on('#g-skip', () => { markStep(step.key, 'skipped'); open(); });
    on('#g-cancel', () => { endSession(false); app.home(); });
    on('#g-end', () => { endSession(true); app.finish(session.id); });
    window.scrollTo(0, 0);
  }

  return { open };
}

// ── The report ────────────────────────────────────────────
function mapHtml({ tests, regions }) {
  if (tests.length === 0) return '';
  const cell = r => (r === null ? '<td><span class="map-dot is-blank" aria-hidden="true"></span><span class="sr-only">Not looked at</span></td>'
    : `<td><span class="map-dot" style="background:${RATING_COLOR[r]}" aria-hidden="true"></span><small>${r === 'none' ? 'Normal' : RATING_LABEL[r]}</small></td>`);
  return `
    <p class="report-section-title">Your body, test by test</p>
    <div class="map-scroll"><table class="body-map">
      <thead><tr><th></th>${tests.map(t => `<th scope="col">${t}</th>`).join('')}</tr></thead>
      <tbody>${regions.map(r => `<tr><th scope="row">${r.name}</th>${r.cells.map(cell).join('')}</tr>`).join('')}</tbody>
    </table></div>
    <p class="map-note">An empty circle means that test doesn't look at that area. "Normal" means within this app's limits.</p>`;
}

function testHtml(a, i) {
  const findings = [...a.findings].sort(bySeverity);
  const body = a.worst_severity === 'measured' ? ''
    : a.worst_severity === 'not_assessable' ? `<p>${a.not_assessable_reason}</p>`
    : findings.length === 0 ? '<p>All measurements were within normal limits.</p>'
    : `<ul class="full-findings">${findings.map(f => `<li><span class="severity-badge" style="background:${RATING_COLOR[f.severity]}">${RATING_LABEL[f.severity]}</span><span>${f.name}<small>${formatMeasurement(f)}</small></span></li>`).join('')}</ul>`;
  return `
    <details class="full-test">
      <summary>${icon(a.screen_type, 24)}<span>${shortName(a)}<small>${statusText(a)}${a.pain?.reported ? ' · Pain' : ''}</small></span></summary>
      <div>${body}${isBackTest(a.screen_type) ? measuredHtml(a) : ''}<button type="button" class="btn-ghost" data-record="${i}">See the full result</button></div>
    </details>`;
}

/** @param {Object[]} records - in the order they were done, with hidden findings already removed */
export function wholeBodyHtml(records) {
  const w = computeWholeBody(records);
  const summary = w.ratedCount === 0 ? 'Nothing here was rated, so there are only measurements to look at.'
    : w.findingCount === 0 ? 'Everything that was rated is within normal limits.'
    : w.links.length ? `${plural(w.links.length, 'pattern')} ${w.links.length === 1 ? 'connects' : 'connect'} what your tests found.`
    : `${plural(w.findingCount, 'finding')}, with nothing clearly connecting them. Take each on its own.`;
  return `
    ${w.pain.length ? `<div class="pain-banner"><strong>Pain reported</strong><p>${w.pain.map(p => `${p.test}${p.areas.length ? ` (${p.areas.join(', ').toLowerCase()})` : ''}`).join('; ')}. Pain matters more than any rating here. See a doctor or physiotherapist before loading these movements.</p></div>` : ''}
    <div class="card report-status"><h3>${summary}</h3></div>
    ${w.links.length ? `<p class="report-section-title">How it fits together</p>${w.links.map(l => `
      <section class="link-card">
        <h3>${l.title}${l.experimental ? ' <span class="round-tag">Experimental</span>' : ''}</h3>
        <p>${l.text}</p>
        <p class="link-from">Based on</p>
        <ul>${l.evidence.map(e => `<li>${e}</li>`).join('')}</ul>
      </section>`).join('')}` : ''}
    ${w.focus.length ? `<p class="report-section-title">Where to start</p><ol class="focus-list">${w.focus.map(f => `<li><strong>${f.title}</strong><p>${f.text}</p></li>`).join('')}</ol>` : ''}
    ${mapHtml(w.grid)}
    ${w.unrateable.length ? `<p class="map-note">Couldn't be rated: ${w.unrateable.join(', ')}.</p>` : ''}
    <p class="report-section-title">Each test</p>
    ${records.map(testHtml).join('')}`;
}
