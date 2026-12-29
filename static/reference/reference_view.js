/**
 * reference_view.js
 * Coach mode: the card on an exercise's page, checking a new recording, and how
 * a set compared with it.
 */
import { mountReplay } from '../replay/replay_view.js';
import { measureSegment, rangeOverlay } from './range_overlay.js';
import { FAMILIES, MIN_REPS, PARTS, amount, deleteReference, familyOf, getReference, isReady, openReplay, outlineOf, referenceFor, saveReference, variationIn } from './reference.js';

const escape = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
const VIEW = { anterior: 'From the front', lateral: 'From the side' };
const shortDate = iso => new Date(iso).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' });
const depthText = (measure, depth) => (measure === 'knee_bend' ? `Knees bent ${Math.round(depth)}°` : `Hips down ${Math.round(depth * 100)}% of standing height`);

/** @param {{record: () => void, review: (saved: Object) => void}} actions */
export function mountReferenceCard(el, exercise, actions) {
  const saved = getReference(exercise.id);
  const counts = saved && Object.entries(VIEW).map(([v, name]) => `${plural(saved.views[v]?.reps.filter(r => r.use).length ?? 0, 'rep')} ${name.toLowerCase()}${isReady(saved, v) ? '' : ' (not compared)'}`).join(', ');
  el.innerHTML = `
    <div class="link-card">
      <h3>Your technique</h3>
      ${saved ? `<p>Recorded ${shortDate(saved.recorded_at)}. ${counts}.</p>
        <label class="data-check"><input type="checkbox" data-ref="active" ${saved.active ? 'checked' : ''}><span>Compare reps with it on this phone</span></label>`
    : '<p>Record five good reps from the front and five from the side. Later reps are then compared with yours. You can then watch them back as a moving skeleton. Only joint positions are kept, never video, and they stay on this phone.</p>'}
      <div class="data-actions">
        <button type="button" class="btn-ghost" data-ref="record">${saved ? 'Record again' : 'Record my technique'}</button>
        ${saved ? '<button type="button" class="btn-ghost" data-ref="review">Review</button><button type="button" class="btn-ghost" data-ref="delete">Delete</button>' : ''}
      </div>
      <p class="data-status" role="status"></p>
    </div>`;
  const on = (name, event, job) => el.querySelector(`[data-ref=${name}]`)?.addEventListener(event, e => {
    try { job(e); } catch (err) { el.querySelector('.data-status').textContent = `That didn't work. ${err?.message ?? ''}`; }
  });
  on('active', 'change', e => { saved.active = e.target.checked; saveReference(saved); });
  on('record', 'click', actions.record);
  on('review', 'click', () => actions.review(saved));
  on('delete', 'click', ({ target }) => {
    if (!target.dataset.armed) {
      target.dataset.armed = '1';
      target.textContent = 'Tap again to delete';
      setTimeout(() => { delete target.dataset.armed; target.textContent = 'Delete'; }, 3000);
      return;
    }
    deleteReference(exercise.id);
    mountReferenceCard(el, exercise, actions);
  });
}

/** Choose the reps to keep and how much difference to allow. Nothing is saved until they say so. */
export function showReview(root, exercise, given, { done, record }) {
  const draft = structuredClone(given), faults = exercise.tracking.faults;
  const nameOf = id => faults.find(f => f.id === id)?.name ?? id;
  const views = Object.keys(VIEW).filter(v => draft.views[v]);
  const watched = v => [...new Set(faults.filter(f => f.during === 'bottom').map(f => familyOf(f.measure)).filter(Boolean))]
    .filter(k => draft.views[v].reps.some(r => FAMILIES[k].measures.some(m => r.down[m]?.some(x => x !== null))));
  const repRow = (view, v) => (r, i) => {
    const lean = view === 'lateral' ? r.down.trunk_lean?.findLast(x => x !== null) : null;
    return `<li><label><input type="checkbox" data-rep="${view} ${i}" ${r.use ? 'checked' : ''}><span>Rep ${i + 1}</span></label>
      <strong>${depthText(v.measure, r.depth)}${lean == null ? '' : `, leaning ${Math.round(lean)}°`}<small>${r.seconds} s${r.faults.length ? `. The app's own limits would flag: ${escape(r.faults.map(nameOf).join(', ').toLowerCase())}` : ''}</small></strong></li>`;
  };
  root.innerHTML = `
    <div class="guided">
      <h1>Check your recording</h1>
      <p class="guided-lead">${escape(exercise.name)}, ${shortDate(draft.recorded_at)}. Watch each rep, then untick any that wasn't your best technique. Each view needs at least ${MIN_REPS}.</p>
      <div data-replay></div>
      <p class="guided-note" data-replay-note hidden>Green is the range you allow at that moment, and it turns red when the movement leaves it. It changes with the numbers further down. Heels and sideways shift are checked too, but only shown in words.</p>
      ${Object.keys(VIEW).map(v => `<h2 class="section-title">${VIEW[v]}</h2>${draft.views[v] ? `<ul class="exercise-sets">${draft.views[v].reps.map(repRow(v, draft.views[v])).join('')}</ul>
        <p class="guided-note" role="status" data-short="${v}"></p>` : '<p class="guided-note">Nothing was recorded, so this view won\'t be compared.</p>'}`).join('')}
      <h2 class="section-title">How much difference to allow</h2>
      <p class="guided-note">Past this, a rep is flagged, anywhere on the way down or up. Left and right are treated the same, so your own small lean or shift isn't copied. The app's own limits still apply as well.</p>
      ${views.flatMap(v => watched(v).map(k => `
        <div class="link-card reference-margin">
          <label for="ref-${k}"><strong>${FAMILIES[k].label}</strong></label>
          <span><input type="number" inputmode="numeric" id="ref-${k}" data-margin="${k}" min="1" max="100" step="1" value="${Math.round(draft.margins[k] * FAMILIES[k].scale)}"> ${FAMILIES[k].unit}</span>
          <p data-path="${v} ${k}"></p>
        </div>`)).join('')}
      <div class="guided-actions">
        <button class="btn-primary" data-go="save">Save and compare reps with it</button>
        <button class="guided-link" data-go="again">Record again</button>
        <button class="guided-link" data-go="cancel">Close without saving</button>
      </div>
      <p class="data-status" role="alert"></p>
    </div>`;
  const $ = s => root.querySelector(s);
  let ranges = {}; // what each view allows, with the reps and numbers chosen so far
  const played = views.map(v => ({ v, ...draft.views[v], segment: openReplay(draft.views[v]) })).filter(p => p.segment);
  const replay = () => {
    if (!played.length) return;
    const overlays = played.map(p => rangeOverlay({
      frames: measureSegment(p.segment, p.v, p, faults.filter(f => f.during === 'bottom')), view: p.v, side: p.side, aspect: p.segment.aspect, faults, reference: () => ranges[p.v],
    }));
    const data = { findings: [], worst_severity: 'measured', views: played.map((p, i) => ({ label: VIEW[p.v], angle: p.v, near_side: p.side, index: i, reps: p.reps.map(r => ({ start: r.start, end: r.end, bottom: r.bottom, findings: [], of: r })) })) };
    mountReplay($('[data-replay]'), data, { segments: played.map(p => p.segment) }, {
      overlay: (ctx, now) => overlays[now.view.index](ctx, now),
      repText: ({ of }) => `${of.seconds} seconds${of.use ? '' : ', not used'}`,
    });
    $('[data-replay-note]').hidden = false;
  };
  function update() {
    ranges = Object.fromEntries(views.map(v => [v, referenceFor(draft, v, draft.lean_allowance)]));
    for (const v of views) $(`[data-short=${v}]`).textContent = isReady(draft, v) ? '' : `Fewer than ${MIN_REPS} reps, so this view won't be compared.`;
    root.querySelectorAll('[data-path]').forEach(p => {
      const [v, k] = p.dataset.path.split(' '), family = FAMILIES[k], measure = (family.pair ?? family.measures)[0];
      const path = isReady(draft, v) && !family.even && !family.neutral ? outlineOf(draft, v, measure) : null, spread = variationIn(draft, k);
      p.textContent = [family.even ? 'Measured from level.' : family.neutral ? 'Measured from knees in line with the feet, or from yours if they go further.' : path && `You: ${path.map((x, i) => `${Math.round(x * family.scale)} ${['halfway down', 'at the bottom', 'halfway up'][i]}`).join(', ')}.`,
        spread !== null && `Your reps differed by up to ${Math.round(spread * family.scale)}.`].filter(Boolean).join(' ');
    });
    $('[data-go=save]').disabled = !views.some(v => isReady(draft, v)) || [...root.querySelectorAll('[data-margin]')].some(i => !i.checkValidity() || !i.value);
  }
  root.querySelectorAll('[data-rep]').forEach(b => b.addEventListener('change', () => {
    const [v, i] = b.dataset.rep.split(' ');
    draft.views[v].reps[i].use = b.checked;
    update();
  }));
  root.querySelectorAll('[data-margin]').forEach(b => b.addEventListener('input', () => {
    if (b.checkValidity() && b.value) draft.margins[b.dataset.margin] = Number(b.value) / FAMILIES[b.dataset.margin].scale;
    update();
  }));
  $('[data-go=save]').addEventListener('click', () => {
    try { saveReference({ ...draft, active: true }); } catch (err) { $('.data-status').textContent = `This could not be saved. ${err?.message ?? ''}`; return; }
    done();
  });
  $('[data-go=again]').addEventListener('click', record);
  $('[data-go=cancel]').addEventListener('click', done);
  update();
  replay();
  window.scrollTo(0, 0);
}

/** For a coach trying it out: what the recording flagged, and whether the app's own limits agreed. */
export function comparisonHtml(sets) {
  const compared = sets.filter(s => s.result.compared && s.report.worked);
  if (!compared.length) return '';
  const lines = compared.flatMap(({ step, result, report }) => result.reps.flatMap((r, i) => {
    const { faults } = step.exercise.tracking;
    const past = r.past.map(p => ({ ...p, fault: faults.find(f => f.id === p.id) }));
    return [
      ...past.map(p => `${report.set}, rep ${i + 1}: ${p.fault.name.toLowerCase()} ${PARTS[p.part]}, ${amount(p.fault.measure, p.by)} past what you allow${r.limits.includes(p.id) ? '' : ' (only your recording caught this)'}`),
      ...r.limits.filter(id => r.faults.includes(id) && !past.some(p => p.id === id)).map(id => `${report.set}, rep ${i + 1}: ${faults.find(f => f.id === id).name.toLowerCase()}, flagged only by the app's own limits`),
    ];
  }));
  return `<div class="link-card"><h3>Compared with your recording</h3>${lines.length ? `<ul>${lines.map(l => `<li>${escape(l)}</li>`).join('')}</ul>` : `<p>All ${plural(compared.reduce((n, s) => n + s.result.reps.length, 0), 'rep')} stayed within what you allow.</p>`}</div>`;
}
