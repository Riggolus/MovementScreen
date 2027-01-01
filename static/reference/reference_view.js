/**
 * reference_view.js
 * For the admin: the card on an exercise's page, checking a new recording, and how
 * a set compared with it.
 */
import { demoFrom } from './demo_from.js';
import { playDemo } from '../demos/player.js';
import { exerciseScene } from '../demos/scenes.js';
import { mountReplay } from '../replay/replay_view.js';
import { measureSegment, rangeOverlay } from './range_overlay.js';
import { getVersion, listVersions, publish, saveDraft, withdraw } from './admin.js';
import { loadPublished } from './published.js';
import { forSide } from '../exercises/coach.js';
import { FAMILIES, MIN_REPS, STEP, amount, deleteReference, familyOf, getReference, isCompared, isReady, openReplay, outlineOf, partsOf, readReference, recordingViews, referenceFor, saveReference, usualDepth, variationIn } from './reference.js';

const escape = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
const VIEW = { anterior: 'From the front', lateral: 'From the side' };
const shortDate = iso => new Date(iso).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' });
const DEPTH = { knee_bend: d => `Knees bent ${Math.round(d)}°`, hip_drop: d => `Hips down ${Math.round(d * 100)}% of standing height`, arm_pull: d => `Elbow up ${Math.round(d * 100)}%`,
  trunk_lean: d => `Leaning ${Math.round(d)}°`, hip_lift: d => `Hips lifted ${Math.round(d)}°`, elbow_up: d => `Down ${Math.round(d * 100)}%`, hands_up: d => `Hands up ${Math.round(d * 100)}%` };
/** The others are a share of something, or degrees. */
const depthText = (measure, depth) => DEPTH[measure]?.(depth) ?? (STEP[measure] < 1 ? `${Math.round(depth * 100)}% of the way` : `Moved ${Math.round(depth)}°`);
const viewsOf = exercise => Object.entries(VIEW).filter(([v]) => exercise.guide.views.includes(v));
const KNEES = "How far you lean isn't compared, as that depends on how flexible someone is.", PUSH = "100% is your elbow level with your shoulder. How low someone goes isn't compared with you. The app checks that by its own limit.";
const NOTES = {
  squat: 'Heels and sideways shift are checked too, but only shown in words.',
  'goblet-squat': 'Heels and sideways shift are checked too, but only shown in words.',
  'split-squat': 'Only the front leg is checked. Its heel is checked too, but only shown in words.',
  'hip-hinge': KNEES, 'romanian-deadlift': KNEES, 'single-leg-deadlift': `Only the leg you stand on is checked. ${KNEES}`,
  'glute-bridge': 'How straight your hips are is only compared at the top.',
  'push-up': PUSH, 'knee-push-up': PUSH,
  'overhead-press': 'The dashed lines are how high your hands have to come. Percentages are of the length of your trunk, up from your shoulders.',
  'single-arm-row': "The dashed line from the shoulder is how high the elbow has to come. 100% is the upper arm level with your back. Rounding of the back isn't part of this. The app still checks it by its own limit.",
};

const STATUS = { draft: 'draft', published: 'published to everyone', retired: 'no longer used' };
/** The first tap only asks. */
function sure(button, question, job) {
  const label = button.textContent;
  let armed = false, timer;
  button.addEventListener('click', () => {
    clearTimeout(timer);
    if (armed) { armed = false; button.textContent = label; job(); return; }
    armed = true;
    button.textContent = question;
    timer = setTimeout(() => { armed = false; button.textContent = label; }, 4000);
  });
}

/** @param {{record: (side: string|null) => void, review: (saved: Object) => void}} actions */
export function mountReferenceCard(el, exercise, actions, { waiting = false } = {}) {
  const saved = getReference(exercise.id);
  const counts = saved && viewsOf(exercise).map(([v, name]) => `${plural(saved.views[v]?.reps.filter(r => r.use).length ?? 0, 'rep')} ${name.toLowerCase()}${isReady(saved, v) ? '' : ' (not compared)'}`).join(', ');
  el.innerHTML = `
    <div class="link-card">
      <h3>Your technique (admin)</h3>
      ${saved ? `<p>On this phone: recorded ${shortDate(saved.recorded_at)}. ${counts}.</p>
        <label class="data-check"><input type="checkbox" data-ref="active" ${saved.active ? 'checked' : ''}><span>Try it on this phone, instead of the published one</span></label>`
    : `<p>Record five good reps ${recordingViews(exercise).map(v => VIEW[v].toLowerCase()).join(' and five ')}. They set what good form is, and your best one becomes the demo. Only joint positions are kept, never video. ${waiting ? 'Users get them once you approve the exercise.' : 'Nobody else gets them until you publish.'}${exercise.dose.each_side ? ' One side is enough. It\'s used for both.' : ''}</p>`}
      <div class="data-actions">
        ${(exercise.dose.each_side ? ['left', 'right'] : ['']).map(side => `<button type="button" class="btn-ghost" data-ref="record" data-side="${side}">${side ? `Record ${saved ? 'again, ' : 'my '}${side} side` : saved ? 'Record again' : 'Record my technique'}</button>`).join('')}
        ${saved ? `<button type="button" class="btn-ghost" data-ref="review">${waiting ? 'Review' : 'Review and publish'}</button><button type="button" class="btn-ghost" data-ref="delete">Delete from this phone</button>` : ''}
      </div>
      ${exercise.parent ? `<p class="data-note">This is a variation of the ${escape(exercise.parent.replaceAll('-', ' '))}. Your technique for that is used here until you publish one for this.</p>` : ''}
      <div data-versions><p class="data-note">Looking up saved versions…</p></div>
      <p class="data-status" role="status"></p>
    </div>`;
  const $ = s => el.querySelector(s), again = () => mountReferenceCard(el, exercise, actions, { waiting });
  const attempt = async job => { try { await job(); } catch (err) { $('.data-status').textContent = err?.message ?? "That didn't work."; } };
  $('[data-ref=active]')?.addEventListener('change', e => attempt(() => { saved.active = e.target.checked; saveReference(saved); }));
  el.querySelectorAll('[data-ref=record]').forEach(b => b.addEventListener('click', () => actions.record(b.dataset.side || null)));
  $('[data-ref=review]')?.addEventListener('click', () => actions.review(saved));
  if (saved) sure($('[data-ref=delete]'), 'Tap again to delete', () => attempt(() => { deleteReference(exercise.id); again(); }));

  attempt(async () => {
    const box = $('[data-versions]');
    let versions;
    try { versions = await listVersions(exercise.id); } catch (err) { box.innerHTML = ''; throw err; }
    if (!box.isConnected) return;
    box.innerHTML = versions.length === 0 ? '<p class="data-note">Nothing is saved online yet.</p>' : `
      <ul class="exercise-sets">${versions.map(({ version, status, created_at }) => `
        <li><span>Version ${Number(version)}<small>${shortDate(created_at)}, ${STATUS[status] ?? ''}</small></span>
          <span class="data-actions"><button type="button" class="btn-ghost" data-open="${Number(version)}">Open</button>
          ${status === 'published' ? '<button type="button" class="btn-ghost" data-withdraw>Stop using</button>' : waiting ? '' : `<button type="button" class="btn-ghost" data-publish="${Number(version)}">Publish</button>`}</span></li>`).join('')}</ul>`;
    const change = job => attempt(async () => { await job(); await loadPublished({ force: true }); again(); });
    box.querySelectorAll('[data-open]').forEach(b => b.addEventListener('click', () => attempt(async () => {
      const record = readReference(await getVersion(exercise.id, b.dataset.open));
      if (!record) throw new Error("This version can't be opened in this version of the app.");
      if (box.isConnected) actions.review(record);
    })));
    box.querySelectorAll('[data-publish]').forEach(b => sure(b, 'Tap again to publish to everyone', () => change(() => publish(exercise.id, b.dataset.publish))));
    const stop = box.querySelector('[data-withdraw]');
    if (stop) sure(stop, 'Tap again to stop for everyone', () => change(() => withdraw(exercise.id)));
  });
}

/** Choose the reps to keep and how much difference to allow. Nothing is saved until they say so. */
export function showReview(root, file, given, { done, record, waiting = false }) {
  const exercise = forSide(file, file.dose.each_side ? Object.values(given.views)[0].side : null); // named after the side that was recorded
  const draft = structuredClone(given), faults = exercise.tracking.faults;
  const nameOf = id => faults.find(f => f.id === id)?.name ?? id;
  const views = Object.keys(VIEW).filter(v => draft.views[v]);
  const watched = v => [...new Set(faults.filter(isCompared).map(f => familyOf(f.measure)))]
    .filter(k => FAMILIES[k].reach || draft.views[v].reps.some(r => FAMILIES[k].measures.some(m => r.down[m]?.some(x => x !== null))));
  const repRow = (view, v) => (r, i) => {
    const lean = watched(view).includes('trunk_lean') ? r.down.trunk_lean?.findLast(x => x !== null) : null;
    return `<li><label><input type="checkbox" data-rep="${view} ${i}" ${r.use ? 'checked' : ''}><span>Rep ${i + 1}</span></label>
      <strong>${depthText(v.measure, r.depth)}${lean == null ? '' : `, leaning ${Math.round(lean)}°`}<small>${r.seconds} s${r.faults.length ? `. The app's own limits would flag: ${escape(r.faults.map(nameOf).join(', ').toLowerCase())}` : ''}</small></strong></li>`;
  };
  root.innerHTML = `
    <div class="guided">
      <h1>Check your recording</h1>
      <p class="guided-lead">${escape(exercise.name)}, ${shortDate(draft.recorded_at)}. Watch each rep, then untick any that wasn't your best technique. Each view needs at least ${MIN_REPS}.</p>
      <div data-replay></div>
      <p class="guided-note" data-replay-note hidden>Green is the range you allow at that moment, and it turns red when the movement leaves it. It changes with the numbers further down. ${NOTES[exercise.id] ?? ''}</p>
      <div data-demo></div>
      ${viewsOf(exercise).map(([v, name]) => `<h2 class="section-title">${name}</h2>${draft.views[v] ? `<ul class="exercise-sets">${draft.views[v].reps.map(repRow(v, draft.views[v])).join('')}</ul>
        <p class="guided-note" role="status" data-short="${v}"></p>` : '<p class="guided-note">Nothing was recorded, so this view won\'t be compared.</p>'}`).join('')}
      <h2 class="section-title">How much difference to allow</h2>
      <p class="guided-note">Past this, a rep is flagged, at any point of the movement. Left and right are treated the same, so your own small lean or shift isn't copied. The app's own limits still apply as well.</p>
      ${views.flatMap(v => watched(v).map(k => `
        <div class="link-card reference-margin">
          <label for="ref-${k}"><strong>${FAMILIES[k].label}</strong></label>
          <span><input type="number" inputmode="numeric" id="ref-${k}" data-margin="${k}" min="1" max="100" step="1" value="${Math.round(draft.margins[k] * FAMILIES[k].scale)}"> ${FAMILIES[k].unit}</span>
          <p data-path="${v} ${k}"></p>
        </div>`)).join('')}
      <div class="guided-actions">
        ${waiting ? '<button class="btn-primary" data-go="save">Save, and go back to approve</button>' : `<button class="btn-primary" data-go="publish">Publish to everyone</button>
        <button class="guided-link" data-go="save">Save a draft and try it on this phone</button>`}
        <button class="guided-link" data-go="again">Record again</button>
        <button class="guided-link" data-go="cancel">Close without saving</button>
      </div>
      <p class="data-status" role="alert"></p>
    </div>`;
  const $ = s => root.querySelector(s);
  const saves = () => [...root.querySelectorAll('[data-go=save], [data-go=publish]')];
  let made = {}, mine = draft.demo !== null, look = 'lateral'; // the demo made from these reps, and whether to use it
  /** Theirs next to the drawn one, so they can choose. */
  function demo() {
    const box = $('[data-demo]'), drawn = exercise.guide.drawn ?? exercise.guide.demo;
    try { made = demoFrom(draft, exercise); } catch (err) { console.error('Demo', err); made = { problem: "A demo couldn't be made from this recording." }; }
    if (!made.demo) { box.innerHTML = `<h2 class="section-title">Your demo</h2><p class="guided-note">${escape(made.problem)} The drawn demo stays.</p>`; return; }
    const sees = scene => (scene.wide ? ['lateral', 'anterior', 'angle'] : ['lateral']), names = { lateral: 'Side', anterior: 'Front', angle: 'Angle' };
    box.innerHTML = `<h2 class="section-title">Your demo</h2>
      <p class="guided-note">Made from your best rep, at your speed.${made.front ? '' : " The front view wasn't used, so how wide your hands and feet are comes from the drawn demo."}</p>
      <div class="unit-switch" role="group" aria-label="See it from">${sees(made.demo).map(v => `<button type="button" data-from="${v}" aria-pressed="${v === look}">${names[v]}</button>`).join('')}</div>
      <div class="demo-choice">${[['mine', 'Yours'], ['drawn', 'Drawn']].map(([key, name]) => `<label class="tile is-sun"><span class="movement-demo" data-shows="${key}"></span><span><input type="radio" name="demo" value="${key}" ${(key === 'mine') === mine ? 'checked' : ''}> ${name}</span></label>`).join('')}</div>`;
    const play = () => [['mine', made.demo], ['drawn', drawn]].forEach(([key, d]) => {
      const el = box.querySelector(`[data-shows=${key}]`);
      if (!sees(d).includes(look) && !(d.scene && exercise.guide.views.includes(look))) { el.innerHTML = '<span class="guided-note">Only drawn from the side</span>'; return; }
      playDemo(el, exerciseScene(d, { view: look, side: exercise.dose.each_side ? 'left' : null }), `${key === 'mine' ? 'Your' : 'Drawn'} demo of ${escape(exercise.name)}`);
    });
    box.querySelectorAll('[data-from]').forEach(b => b.addEventListener('click', () => { look = b.dataset.from; box.querySelectorAll('[data-from]').forEach(x => x.setAttribute('aria-pressed', x === b)); play(); }));
    box.querySelectorAll('[name=demo]').forEach(b => b.addEventListener('change', () => { mine = b.value === 'mine'; }));
    play();
  }
  let ranges = {}; // what each view allows, with the reps and numbers chosen so far
  const played = views.map(v => ({ v, ...draft.views[v], segment: openReplay(draft.views[v]) })).filter(p => p.segment);
  const replay = () => {
    if (!played.length) return;
    const overlays = played.map(p => rangeOverlay({
      frames: measureSegment(p.segment, p.v, { ...p, measure: exercise.tracking.reps[p.v].measure }, faults), view: p.v, side: p.side, aspect: p.segment.aspect, faults, reference: () => ranges[p.v],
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
      const [v, k] = p.dataset.path.split(' '), family = FAMILIES[k], measure = family.measures.find(m => draft.views[v].reps.some(r => r.down[m])) ?? family.measures[0];
      const ready = isReady(draft, v), path = ready && !family.even && !family.neutral && !family.reach ? outlineOf(draft, v, measure) : null, parts = partsOf(draft.views[v].measure), spread = variationIn(draft, k);
      p.textContent = [family.reach ? ready && `You: ${Math.round(usualDepth(draft, v) * family.scale)}${k === 'pull_height' ? ', where 100 is level with your back' : ' above your shoulders'}.` : family.end ? path && `You: ${Math.round(path[1] * family.scale)} at the top, where 0 is a straight body.` : family.even ? 'Measured from level.' : k === 'knee_inside' ? 'Measured from your knee over your foot, or from yours if it goes further in.' : k === 'trunk_rise' ? 'Measured from where your body is while your arm hangs, or from yours if it lifts.' : family.neutral ? 'Measured from knees in line with the feet, or from yours if they go further.' : path && `You: ${path.map((x, i) => `${Math.round(x * family.scale)} ${[parts.halfDown, parts.bottom, parts.halfUp][i]}`).join(', ')}.`,
        spread !== null && `Your reps differed by up to ${Math.round(spread * family.scale)}.`].filter(Boolean).join(' ');
    });
    const off = !views.some(v => isReady(draft, v)) || [...root.querySelectorAll('[data-margin]')].some(i => !i.checkValidity() || !i.value);
    saves().forEach(b => { b.disabled = off; });
  }
  root.querySelectorAll('[data-rep]').forEach(b => b.addEventListener('change', () => {
    const [v, i] = b.dataset.rep.split(' ');
    draft.views[v].reps[i].use = b.checked;
    update();
    demo();
  }));
  root.querySelectorAll('[data-margin]').forEach(b => b.addEventListener('input', () => {
    if (b.checkValidity() && b.value) draft.margins[b.dataset.margin] = Number(b.value) / FAMILIES[b.dataset.margin].scale;
    update();
  }));
  /** On this phone first, so nothing is lost if the server can't be reached. */
  async function keep(then) {
    const status = $('.data-status'), buttons = saves(), record = { ...draft, demo: mine && made.demo ? made.demo : null, active: true };
    try { saveReference(record); } catch (err) { status.textContent = `This could not be saved. ${err?.message ?? ''}`; return; }
    buttons.forEach(b => { b.disabled = true; });
    status.textContent = 'Saving…';
    try { await then(await saveDraft(record)); } catch (err) {
      status.textContent = `It's saved on this phone, but not online. ${err.message}`;
      buttons.forEach(b => { b.disabled = false; });
      return;
    }
    if (status.isConnected) done();
  }
  $('[data-go=save]').addEventListener('click', () => keep(() => {}));
  if (!waiting) sure($('[data-go=publish]'), 'Tap again to publish to everyone', () => keep(async version => { await publish(exercise.id, version); await loadPublished({ force: true }); }));
  $('[data-go=again]').addEventListener('click', record);
  $('[data-go=cancel]').addEventListener('click', done);
  update();
  replay();
  demo();
  window.scrollTo(0, 0);
}

/** For a coach trying it out: what the recording flagged, and whether the app's own limits agreed. */
export function comparisonHtml(sets) {
  const compared = sets.filter(s => s.result.compared && s.report.worked);
  if (!compared.length) return '';
  const lines = compared.flatMap(({ step, result, report }) => result.reps.flatMap((r, i) => {
    const { faults, reps } = step.exercise.tracking, parts = partsOf(reps[step.view].measure);
    const past = r.past.map(p => ({ ...p, fault: faults.find(f => f.id === p.id) }));
    return [
      ...past.map(p => `${report.set}, rep ${i + 1}: ${p.fault.name.toLowerCase()}${p.part ? ` ${parts[p.part]}` : ''}, ${amount(p.fault.measure, p.by)} past what you allow${r.limits.includes(p.id) ? '' : ' (only your recording caught this)'}`),
      ...r.limits.filter(id => r.faults.includes(id) && !past.some(p => p.id === id)).map(id => `${report.set}, rep ${i + 1}: ${faults.find(f => f.id === id).name.toLowerCase()}, flagged only by the app's own limits`),
    ];
  }));
  return `<div class="link-card"><h3>Compared with your recording</h3>${lines.length ? `<ul>${lines.map(l => `<li>${escape(l)}</li>`).join('')}</ul>` : `<p>All ${plural(compared.reduce((n, s) => n + s.result.reps.length, 0), 'rep')} stayed within what you allow.</p>`}</div>`;
}
