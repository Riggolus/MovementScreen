/**
 * draft_view.js
 * For the admin: checking drafts one at a time. Nobody else sees one until it's approved.
 */
import { exerciseScene, firstView } from '../demos/scenes.js';
import { playDemo } from '../demos/player.js';
import { PAIN_AREAS, PATTERNS } from '../exercises/schema.js';
import { doseText, needsText, viewSwitch, weightCard } from '../exercises/exercise_view.js';
import { forSide } from '../exercises/coach.js';
import { canRecord } from './reference.js';
import { mountReferenceCard } from './reference_view.js';
import { addNote, approveDraft, changeDraft, getDraft, listDrafts, rejectDraft, removeNote, reopenDraft } from './admin.js';
import { fieldsOf, limitOf, withFields } from './draft_edit.js';
import { icon } from '../icons.js';

const escape = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const TABS = [['draft', 'To check'], ['noted', 'With your notes'], ['approved', 'Approved'], ['rejected', 'Rejected']];
const PATTERN_OF = { squat: 'Squats', hinge: 'Hinges', bridge: 'Bridges', lunge: 'Lunges', 'step-up': 'Step-ups', 'side-lunge': 'Side lunges', balance: 'Balance' }, STANCE = { staggered: 'staggered', single: 'one leg' };
const PATTERN = { mobility: 'Warm-up and mobility', squat: 'Squats', 'single-leg': 'One leg', hinge: 'Hinges and bridges', push: 'Push', pull: 'Pull', accessory: 'Smaller muscles', core: 'Core', power: 'Power', stretch: 'Stretches' };
/** One waiting for a change isn't ready to check again yet. */
const tabOf = d => (d.status === 'draft' && d.notes ? 'noted' : d.status);
const LEVELS = ['', 'Easy', 'Medium', 'Hard'];
const words = list => list.map(w => `<strong>${escape(w)}</strong>`).join(', ');

/** @param {{home, tryIt: (exercise, back) => void, record: (exercise, side, back) => void, review: (exercise, saved, back) => void, open: (plan) => void}} app */
export function createDraftView(root, app) {
  let drafts = [], tab = 'draft', visit = 0;
  const $ = s => root.querySelector(s);
  const inOrder = status => PATTERNS.flatMap(p => drafts.filter(d => d.pattern === p && tabOf(d) === status));
  const page = html => { root.innerHTML = `<div class="guided">${html}</div>`; window.scrollTo(0, 0); };
  const close = () => { visit++; };

  /** Leaves the page alone if the coach has moved on by the time the answer comes. */
  async function fetching(job, again) {
    const mine = ++visit;
    page('<p class="guided-lead" role="status">Loading. This can take a minute if the server was asleep…</p>');
    try { const answer = await job(); return mine === visit ? answer : null; } catch (err) {
      if (mine !== visit) return null;
      page(`<h1>New exercises</h1><p class="guided-lead" role="alert">${escape(err.message)}</p>
        <div class="guided-actions"><button class="btn-primary" data-go="again">Try again</button><button class="guided-link" data-go="home">Home</button></div>`);
      $('[data-go=again]').addEventListener('click', again);
      $('[data-go=home]').addEventListener('click', app.home);
      return null;
    }
  }

  async function open() {
    const found = await fetching(listDrafts, open);
    if (found) { drafts = found; showList(); }
  }

  function showList(note = '') {
    close();
    const count = status => drafts.filter(d => tabOf(d) === status).length, left = count('draft'), noted = count('noted'), shown = inOrder(tab);
    const row = d => `<button type="button" class="exercise-row" data-draft="${escape(d.id)}"><span><strong>${escape(d.name)}</strong><small>${escape(d.summary)}</small>
      <small>${LEVELS[d.level]} · ${d.coaching === 'guided' ? 'demo and timer' : 'camera'}${d.notes ? ` · ${d.notes} note${d.notes === 1 ? '' : 's'} waiting` : ''}${d.edited ? ' · edited by you' : ''}${d.recorded ? ' · your technique is published' : ''}</small></span>${icon('chevronRight', 16)}</button>`;
    page(`
      <h1>New exercises</h1>
      <p class="guided-lead">${left || noted ? `${drafts.length - left - noted} of ${drafts.length} decided${noted ? `, and ${noted} waiting for changes you asked for` : ''}. Users only see the ones you approve.` : `All ${drafts.length} are decided.`}</p>
      <p class="guided-note" role="status">${escape(note)}</p>
      <div class="guided-actions">${left ? '<button class="btn-primary" data-go="next">Check the next one</button>' : ''}<button class="guided-link" data-go="home">Home</button></div>
      <div class="toggle-group" role="group" aria-label="Which ones to show">${TABS.map(([key, name]) => `<button class="toggle-btn${key === tab ? ' active' : ''}" aria-pressed="${key === tab}" data-tab="${key}">${name} (${count(key)})</button>`).join('')}</div>
      <div class="exercise-list">${PATTERNS.map(p => { const of = shown.filter(d => d.pattern === p); return of.length ? `<h3>${PATTERN[p]} (${of.length})</h3>${of.map(row).join('')}` : ''; }).join('') || '<p class="guided-note">Nothing here.</p>'}</div>`);
    root.querySelectorAll('[data-tab]').forEach(b => b.addEventListener('click', () => { tab = b.dataset.tab; showList(); }));
    root.querySelectorAll('[data-draft]').forEach(b => b.addEventListener('click', () => show(b.dataset.draft)));
    $('[data-go=next]')?.addEventListener('click', () => show(inOrder('draft')[0].id));
    $('[data-go=home]').addEventListener('click', app.home);
  }

  async function show(id, note = '') {
    const draft = await fetching(() => getDraft(id), () => show(id, note));
    if (draft) showDraft(draft, note);
  }

  function showDraft(draft, note = '') {
    close();
    const e = draft.content, { guide, dose, planning: p, tracking } = e, waiting = draft.status === 'draft';
    const spoken = forSide(e, dose.each_side ? 'left' : null), named = ids => ids.map(id => drafts.find(d => d.id === id)?.name ?? id.replaceAll('-', ' '));
    const facts = [['Works', words(p.muscles)], ['You need', escape(needsText([{ exercise: e }]).replace(/^You need: /, '').replace(/\.$/, '')) || 'nothing'], ['Left out with pain in', p.avoid_with_pain.length ? words(p.avoid_with_pain) : 'nothing'],
      ['Easier', words(named(p.easier)) || 'none'], ['Harder', words(named(p.harder)) || 'none']];
    page(`
      <h1>${escape(e.name)}</h1>
      <p class="guided-lead">${escape(e.summary)}</p>
      <p class="guided-note">${p.family ? [PATTERN_OF[p.family], STANCE[p.stance]].filter(Boolean).join(', ') : PATTERN[p.pattern]} · ${LEVELS[p.level]} · ${doseText(dose)}${draft.edited ? ' · edited by you' : ''}</p>
      ${waiting ? '' : `<div class="guided-outcome"><p>${draft.status === 'approved' ? 'Approved. Everyone can use it.' : `Rejected.${draft.note ? ` ${escape(draft.note)}` : ''}`}</p></div>`}
      <div class="demo-tile tile is-sun"><div class="movement-demo"></div>${viewSwitch(guide, firstView(guide))}</div>
      ${weightCard(guide)}
      <ol class="exercise-steps">${spoken.guide.steps.map(s => `<li>${escape(s)}</li>`).join('')}</ol>
      <p class="guided-note"><strong>${escape(guide.safety)}</strong></p>
      ${guide.camera ? `<p class="guided-note"><strong>Camera:</strong> ${escape(spoken.guide.camera)}</p>` : ''}
      <ul class="exercise-sets draft-facts">${facts.map(([k, v]) => `<li><span>${k}</span><span>${v}</span></li>`).join('')}</ul>
      <h2 class="section-title">What it says</h2>
      <ul class="exercise-sets">${(tracking ? [['Start', spoken.tracking.start_say]] : spoken.prompts.map(x => [`${x.at_s} s`, x.say])).map(([when, say]) => `<li><span>${when}</span><span>${escape(say)}</span></li>`).join('')}</ul>
      ${tracking ? `<h2 class="section-title">What the camera checks</h2>
        <p class="guided-note">${e.parent ? `A variation of the ${escape(e.parent.replaceAll('-', ' '))}, so it has the same checks, unless one doesn't apply. It uses your technique for that one until you record one for this.`
    : draft.based_on === e.id ? 'Written for this movement, and not tested on real people yet.' : `Copied from ${escape((draft.based_on ?? '').replaceAll('-', ' '))}, and not tested for this exercise yet.`}</p>
        ${spoken.tracking.faults.map(f => { const l = limitOf(f); return `<div class="link-card"><h3>${escape(f.name)}</h3><p>“${escape(f.cue)}”</p><p>${escape(l.text)}${l.value === null ? '' : ` ${l.value}${l.unit}`}</p></div>`; }).join('')}` : ''}
      ${waiting && canRecord(e) ? '<div data-technique></div>' : ''}
      <h2 class="section-title">Your notes</h2>
      <div data-notes></div>
      <form class="draft-form" data-note-form><label>What should change?<small>Users never see this. For example: same as the squat, so make it a tempo</small><textarea name="body" rows="3" maxlength="2000"></textarea></label>
        <div class="draft-actions"><button type="submit" class="btn-ghost">Save note</button></div></form>
      <p class="guided-note" role="status" data-status>${escape(note)}</p>
      ${waiting ? `
        <div class="draft-actions">
          ${draft.technique ? '<button class="btn-primary" data-go="approve-technique">Approve with my technique</button><button class="btn-ghost" data-go="approve">Approve without it</button>' : '<button class="btn-primary" data-go="approve">Approve</button>'}
          <button class="btn-ghost" data-go="edit">Edit</button>
          <button class="btn-ghost" data-go="try">Try it</button>
          <button class="btn-ghost" data-go="reject">Reject</button>
        </div>
        <form class="draft-form" data-reject hidden><label>Why? (optional, only for you)<textarea name="note" rows="2" maxlength="600"></textarea></label>
          <div class="draft-actions"><button type="submit" class="btn-primary">Reject it</button><button type="button" class="btn-ghost" data-go="keep">Cancel</button></div></form>` : `
        <div class="draft-actions">
          ${draft.status === 'approved' ? `<button class="btn-primary" data-go="open">${canRecord(e) ? 'Open it to record your technique' : 'Open it'}</button>` : ''}
          <button class="btn-ghost" data-go="reopen">${draft.status === 'approved' ? 'Take it away from users and edit it' : 'Move back to drafts'}</button>
        </div>`}
      <div class="guided-actions">${waiting && inOrder('draft').some(d => d.id !== e.id) ? '<button class="guided-link" data-go="skip">Go to the next one</button>' : ''}<button class="guided-link" data-go="list">All new exercises</button></div>`);
    const play = view => playDemo($('.movement-demo'), exerciseScene(guide.demo, { view, side: dose.each_side ? 'left' : null }), `Animated demo of ${escape(e.name)}`);
    play(firstView(guide));
    root.querySelectorAll('[data-view]').forEach(b => b.addEventListener('click', () => { root.querySelectorAll('[data-view]').forEach(x => x.setAttribute('aria-pressed', x === b)); play(b.dataset.view); }));

    const again = (note = '') => show(e.id, note), card = $('[data-technique]');
    if (card) mountReferenceCard(card, e, { record: side => { close(); app.record(e, side, again); }, review: saved => { close(); app.review(e, saved, again); } }, { waiting: true });

    const here = visit;
    /** A note that was typed but not saved would be lost by moving on. */
    const on = (name, does) => $(`[data-go=${name}]`)?.addEventListener('click', () => {
      if (!$('[name=body]').value.trim() || ['reject', 'keep'].includes(name)) { does(); return; }
      $('[data-status]').textContent = 'Save your note first, or clear it.';
      $('[name=body]').focus();
    });
    /** One decision at a time. The page stays as it was if the server says no. */
    const decide = async (waitingText, job, then) => {
      const buttons = [...root.querySelectorAll('button')];
      buttons.forEach(b => { b.disabled = true; });
      $('[data-status]').textContent = waitingText;
      try {
        const answer = await job();
        if (here === visit) then(answer);
      } catch (err) {
        if (here !== visit) return;
        $('[data-status]').textContent = err.message;
        buttons.forEach(b => { b.disabled = false; });
      }
    };
    const showNotes = () => {
      $('[data-notes]').innerHTML = (draft.notes ?? []).map(n => `<div class="link-card draft-note"><p>${escape(n.body)}</p>${n.answer ? `<p><strong>Changed:</strong> ${escape(n.answer)}</p>` : '<p class="guided-note">Waiting</p>'}
        <button type="button" class="guided-link" data-remove="${n.id}">Remove</button></div>`).join('');
      root.querySelectorAll('[data-remove]').forEach(b => b.addEventListener('click', () => decide('Removing…', () => removeNote(e.id, b.dataset.remove), notes => keepNotes(notes, 'Note removed.'))));
    };
    const keepNotes = (notes, said) => {
      draft.notes = notes;
      drafts.find(d => d.id === e.id).notes = notes.filter(n => !n.answer).length;
      root.querySelectorAll('button').forEach(b => { b.disabled = false; });
      $('[data-status]').textContent = said;
      showNotes();
    };
    showNotes();
    $('[data-note-form]').addEventListener('submit', event => {
      event.preventDefault();
      const box = $('[name=body]');
      if (!box.value.trim()) { $('[data-status]').textContent = 'Write the note first.'; box.focus(); return; }
      decide('Saving…', () => addNote(e.id, box.value), notes => { box.value = ''; keepNotes(notes, `Note saved.${waiting ? ' You can go on to the next one.' : ''}`); });
    });
    /** The next one to check, going on from this one's place even if it has a note. */
    const after = id => {
      const place = d => PATTERNS.indexOf(d.pattern) * 1000 + drafts.indexOf(d), from = place(drafts.find(d => d.id === id)), left = inOrder('draft').filter(d => d.id !== id);
      return (left.find(d => place(d) > from) ?? left[0])?.id;
    };
    const mark = (status, what) => {
      const next = after(e.id);
      Object.assign(drafts.find(d => d.id === e.id), { status });
      if (next) show(next, `${e.name} ${what}. This is the next one.`); else showList(`${e.name} ${what}. That was the last one.`);
    };
    on('approve', () => decide('Approving…', () => approveDraft(e.id), () => mark('approved', 'is approved')));
    on('approve-technique', () => decide('Approving…', () => approveDraft(e.id, draft.technique), () => mark('approved', 'is approved, with your technique')));
    on('reject', () => { $('[data-reject]').hidden = false; $('[name=note]').focus(); });
    on('keep', () => { $('[data-reject]').hidden = true; });
    $('[data-reject]')?.addEventListener('submit', event => { event.preventDefault(); if ($('[name=body]').value.trim()) { $('[data-status]').textContent = 'Save your note first, or clear it.'; return; } decide('Rejecting…', () => rejectDraft(e.id, $('[name=note]').value), () => mark('rejected', 'is rejected')); });
    on('reopen', () => decide('Moving it back…', () => reopenDraft(e.id), () => { Object.assign(drafts.find(d => d.id === e.id), { status: 'draft' }); showDraft({ ...draft, status: 'draft', offered_version: null }, 'This is a draft again.'); }));
    on('edit', () => showEdit(draft));
    on('try', () => { close(); app.tryIt(e, () => showDraft(draft)); });
    on('open', () => { close(); app.open({ id: e.id, name: e.name, version: draft.offered_version }); });
    on('skip', () => show(after(e.id)));
    on('list', () => showList());
  }

  function showEdit(draft) {
    close();
    const e = draft.content, f = fieldsOf(e), faults = e.tracking?.faults ?? [];
    const box = (label, name, value, hint = '') => `<label>${label}${hint && `<small>${hint}</small>`}<input name="${name}" value="${escape(value)}" /></label>`;
    const area = (label, name, value, rows, hint = '') => `<label>${label}${hint && `<small>${hint}</small>`}<textarea name="${name}" rows="${rows}">${escape(value)}</textarea></label>`;
    const number = (label, name, value, step = 1) => `<label>${label}<input type="number" inputmode="decimal" step="${step}" name="${name}" value="${value}" /></label>`;
    page(`
      <h1>Edit ${escape(e.name)}</h1>
      ${e.dose.each_side ? '<p class="guided-note">{side} becomes left or right. {other_side} is the opposite one.</p>' : ''}
      <form class="draft-form" novalidate>
        ${box('Name', 'name', f.name)}${area('Summary', 'summary', f.summary, 2)}${area('Steps', 'steps', f.steps, 7, 'One on each line')}${area('Safety', 'safety', f.safety, 2)}
        ${f.camera === null ? '' : area('Where to put the phone', 'camera', f.camera, 3)}
        <div class="draft-numbers">${number('Sets', 'sets', f.sets)}${number(e.dose.reps ? 'Reps' : 'Seconds', 'amount', f.amount)}${number('Rest, seconds', 'rest', f.rest)}
          <label>Level<select name="level">${[1, 2, 3].map(l => `<option value="${l}"${l === f.level ? ' selected' : ''}>${LEVELS[l]}</option>`).join('')}</select></label></div>
        <fieldset><legend>Leave it out of plans for people with pain in</legend>${PAIN_AREAS.map(a => `<label class="draft-tick"><input type="checkbox" name="pain" value="${a}"${f.pain.includes(a) ? ' checked' : ''} />${a}</label>`).join('')}</fieldset>
        <h2 class="section-title">What it says</h2>
        ${f.start === null ? '' : box('To start', 'start', f.start)}
        ${f.prompts.map((say, i) => box(`After ${e.prompts[i].at_s} seconds`, `prompt${i}`, say)).join('')}
        ${faults.length ? '<h2 class="section-title">What the camera checks</h2>' : ''}
        ${faults.map((fault, i) => { const l = limitOf(fault); return `<fieldset><legend>${escape(fault.name)}</legend>${box('Name', `fault${i}`, fault.name)}${area('What it says', `cue${i}`, fault.cue, 2)}
          ${l.value === null ? `<p class="guided-note">${l.text}.</p>` : number(`${l.text} (${l.unit === '%' ? '%' : 'degrees'})`, `limit${i}`, l.value, 'any')}</fieldset>`; }).join('')}
        <p class="guided-note" role="alert" data-status></p>
        <div class="draft-actions"><button type="submit" class="btn-primary">Save</button><button type="button" class="btn-ghost" data-go="cancel">Cancel</button></div>
      </form>`);
    const form = $('form'), here = visit;
    $('[data-go=cancel]').addEventListener('click', () => showDraft(draft));
    form.addEventListener('submit', async event => {
      event.preventDefault();
      const v = name => form.elements[name]?.value ?? null, status = $('[data-status]'), save = $('[type=submit]');
      const { exercise, problem } = withFields(e, {
        ...Object.fromEntries(['name', 'summary', 'steps', 'safety', 'camera', 'sets', 'amount', 'rest', 'level', 'start'].map(n => [n, v(n)])),
        pain: [...form.querySelectorAll('[name=pain]:checked')].map(b => b.value), prompts: f.prompts.map((_, i) => v(`prompt${i}`)),
        faults: faults.map((_, i) => ({ name: v(`fault${i}`), cue: v(`cue${i}`), limit: v(`limit${i}`) ?? '' })),
      });
      if (problem) { status.textContent = problem; return; }
      save.disabled = true;
      status.textContent = 'Saving…';
      try {
        const saved = await changeDraft(exercise), edited = draft.edited || JSON.stringify(saved) !== JSON.stringify(e);
        const known = drafts.find(d => d.id === e.id);
        Object.assign(known, { name: saved.name, summary: saved.summary, level: saved.planning.level, edited });
        if (here === visit) showDraft({ ...draft, content: saved, edited }, 'Saved. It is still a draft.');
      } catch (err) { if (here === visit) { status.textContent = err.message; save.disabled = false; } }
    });
  }

  return { open, close };
}
