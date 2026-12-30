/**
 * replay_view.js
 * Plays back the tracked skeleton of an assessment, rep by rep.
 */
import { icon } from '../icons.js';
import { LM } from '../analysis/joint_angles.js';
import { RATING_LABEL, RATING_COLOR, worstRating } from '../analysis/ratings.js';
import { backAt, poseAt } from './replay_data.js';
import { drawAngle, drawBack, isBackFinding } from './curve_overlay.js';
import { jointsFor } from './joints.js';

const SPEEDS = [1, 0.5, 0.25];
const LEAD_MS = 400;       // shown before and after a rep
const HOLD_MS = 1000;      // pause at the lowest point when showing a finding
// Brighter than the page's rating colours, for the dark background
const GLOW = { mild: '#facc15', moderate: '#fb923c', severe: '#f87171' };

const LIMBS = side => {
  const j = n => LM[`${side}_${n}`];
  return [[j('SHOULDER'), j('ELBOW')], [j('ELBOW'), j('WRIST')], [j('SHOULDER'), j('HIP')], [j('HIP'), j('KNEE')],
    [j('KNEE'), j('ANKLE')], [j('ANKLE'), j('HEEL')], [j('HEEL'), j('FOOT_INDEX')], [j('ANKLE'), j('FOOT_INDEX')]];
};
const ACROSS = [[LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER], [LM.LEFT_HIP, LM.RIGHT_HIP]];
const SHOWN = [...new Set([...LIMBS('LEFT'), ...LIMBS('RIGHT')].flat())];

/** The area the person moves through, so they fill the picture. */
function boundsOf(segment) {
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let f = 0; f < segment.t.length; f++) {
    for (const j of [LM.NOSE, LM.LEFT_EAR, LM.RIGHT_EAR, ...SHOWN]) {
      if (segment.vis[f * 33 + j] < 128) continue;
      const x = segment.xy[(f * 33 + j) * 2] / 10000 * segment.aspect, y = segment.xy[(f * 33 + j) * 2 + 1] / 10000;
      x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
    }
  }
  for (let i = 0; i < (segment.backXY?.length ?? 0); i += 2) {
    const x = segment.backXY[i] / 10000 * segment.aspect, y = segment.backXY[i + 1] / 10000;
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y);
  }
  const side = 0.14 * Math.max(x1 - x0, y1 - y0); // room for the head when lying or on all fours
  return x0 < x1 && y0 < y1 ? { x0: x0 - side, x1: x1 + side, y0: y0 - 0.15 * (y1 - y0), y1 } : { x0: 0, x1: segment.aspect, y0: 0, y1: 1 };
}

/**
 * @param {HTMLElement} root
 * @param {Object} data   - the assessment
 * @param {Object|null} replay - from getReplay()
 * @param {{overlay?: Function, repText?: Function}} [extra] - overlay(ctx, {view, pose, time, place}) draws on top
 * @returns {{watch: (findingName: string) => void}|null} null when there is nothing to play
 */
export function mountReplay(root, data, replay, { overlay = null, repText = null } = {}) {
  const views = (data.views ?? []).map((view, i) => ({ ...view, segment: replay?.segments[i] }))
    .filter(v => v.segment?.t.length > 1);
  if (views.length === 0) return null;

  // Chips reflect only findings still shown to the user
  const shown = new Set([...data.findings, ...(data.one_off ?? [])].map(f => f.name.split(' · ')[0]));
  const ratingOf = rep => (data.worst_severity === 'measured' ? 'measured' : worstRating(rep.findings.filter(f => shown.has(f.name))));

  root.className = 'replay';
  root.innerHTML = `
    ${views.length > 1 ? `<div class="replay-views">${views.map((v, i) => `<button type="button" class="toggle-btn" data-view="${i}">${v.label}</button>`).join('')}</div>` : ''}
    <canvas class="replay-canvas" role="img" aria-label="Replay of your tracked movement"></canvas>
    <p class="replay-key" hidden></p>
    <p class="replay-caption" role="status"></p>
    <div class="replay-controls">
      <button type="button" class="replay-btn replay-play"></button>
      <input type="range" class="replay-scrub" min="0" step="10" aria-label="Position in replay" />
      <button type="button" class="replay-btn replay-speed"></button>
    </div>
    <div class="replay-reps"></div>`;
  const $ = s => root.querySelector(s);
  const canvas = $('.replay-canvas'), scrub = $('.replay-scrub'), caption = $('.replay-caption');

  let view = views[0], bounds, from = 0, to = 0, time = 0, speed = 1, playing = false;
  let rep = null, finding = null, held = 0, frame = 0, last = null, visible = false;

  function draw() {
    const width = canvas.clientWidth, height = canvas.clientHeight, dpr = devicePixelRatio || 1;
    if (!width) return;
    canvas.width = width * dpr; canvas.height = height * dpr;
    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr);
    ctx.lineCap = 'round';
    const { aspect, mirrored } = view.segment;
    const pose = poseAt(view.segment, time);
    const scale = Math.min((width - 48) / (bounds.x1 - bounds.x0), (height - 48) / (bounds.y1 - bounds.y0));
    const midX = (bounds.x0 + bounds.x1) / 2, midY = (bounds.y0 + bounds.y1) / 2;
    const place = p => {
      const x = (p.x * aspect - midX) * scale;
      return [width / 2 + (mirrored ? -x : x), height / 2 + (p.y - midY) * scale];
    };
    const at = j => place(pose[j]);
    const seen = j => pose[j].visibility > 0.3;
    const side = view.angle === 'lateral' && view.near_side;
    const strokes = (pairs, color, w) => {
      ctx.strokeStyle = color; ctx.lineWidth = w;
      ctx.beginPath();
      for (const [a, b] of pairs) if (seen(a) && seen(b)) { ctx.moveTo(...at(a)); ctx.lineTo(...at(b)); }
      ctx.stroke();
    };
    const thick = Math.max(4, scale * 0.02);
    const FAR = '#6b665f', NEAR = '#f5f2ec';
    for (const s of side === 'left' ? ['RIGHT', 'LEFT'] : ['LEFT', 'RIGHT']) {
      strokes(LIMBS(s), side && s.toLowerCase() !== side ? FAR : NEAR, thick);
    }
    strokes(ACROSS, side ? FAR : NEAR, thick);
    const head = [LM.LEFT_EAR, LM.RIGHT_EAR].map(at);
    const shoulders = [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER].map(at), hips = [LM.LEFT_HIP, LM.RIGHT_HIP].map(at);
    const mid = ([a, b]) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    const torso = Math.hypot(mid(shoulders)[0] - mid(hips)[0], mid(shoulders)[1] - mid(hips)[1]);
    ctx.fillStyle = NEAR;
    ctx.beginPath(); ctx.arc(...mid(head), Math.max(6, torso * 0.2), 0, Math.PI * 2); ctx.fill();

    const back = backAt(view.segment, time);
    const drawn = finding && side && drawAngle(ctx, finding.name, at, GLOW[finding.severity]);
    if (back && !drawn) {
      drawBack(ctx, { line: back.line.map(place), total: back.total }, mid([mid(shoulders), mid(hips)]), view.back_shapes,
        finding && isBackFinding(finding.name) ? GLOW[finding.severity] : undefined);
    }

    if (finding && !drawn) {
      ctx.strokeStyle = GLOW[finding.severity]; ctx.lineWidth = 3;
      ctx.fillStyle = `${GLOW[finding.severity]}55`;
      for (const j of jointsFor(finding.name)) {
        ctx.beginPath(); ctx.arc(...at(j), Math.max(11, torso * 0.17), 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      }
    }
    overlay?.(ctx, { view, pose, time, place });
    if (!side) {
      ctx.fillStyle = '#b8b2a8'; ctx.font = '600 13px Outfit, sans-serif'; ctx.textAlign = 'center';
      for (const s of ['LEFT', 'RIGHT']) {
        const [x, y] = at(LM[`${s}_ANKLE`]);
        ctx.fillText(s[0], x, Math.min(height - 6, y + 26));
      }
    }
  }

  function refresh() {
    scrub.min = from; scrub.max = to; scrub.value = time;
    draw();
  }
  function step(now) {
    if (last !== null) {
      const dt = Math.min(100, now - last);
      const next = time + dt * speed;
      if (finding && rep && time < rep.bottom && next >= rep.bottom && held < HOLD_MS) {
        time = rep.bottom - 0.01; held += dt;
      } else {
        time = next;
        if (time >= to) { time = from; held = 0; }
      }
      refresh();
    }
    last = now;
    frame = requestAnimationFrame(step);
  }
  function update() {
    cancelAnimationFrame(frame);
    last = null;
    if (playing && visible) frame = requestAnimationFrame(step);
    $('.replay-play').innerHTML = icon(playing ? 'pause' : 'play', 20);
    $('.replay-play').setAttribute('aria-label', playing ? 'Pause' : 'Play');
    $('.replay-speed').textContent = { 1: '1×', 0.5: '½×', 0.25: '¼×' }[speed];
    $('.replay-speed').setAttribute('aria-label', `Speed ${speed}. Tap to change`);
    root.querySelectorAll('[data-rep]').forEach(b => b.setAttribute('aria-pressed', b.dataset.rep === String(rep ? view.reps.indexOf(rep) : 'all')));
    root.querySelectorAll('[data-view]').forEach(b => b.classList.toggle('active', views[b.dataset.view] === view));
    caption.textContent = finding ? `${finding.name}${rep ? `, rep ${view.reps.indexOf(rep) + 1}` : ''}`
      : rep ? `Rep ${view.reps.indexOf(rep) + 1}: ${repText ? repText(rep) : RATING_LABEL[ratingOf(rep)].toLowerCase()}` : 'Whole recording';
  }
  function show(nextRep, nextFinding = null) {
    const times = view.segment.t;
    rep = nextRep; finding = nextFinding; held = 0;
    from = Math.max(times[0], rep ? rep.start - LEAD_MS : 0);
    to = Math.min(times.at(-1), rep ? rep.end + LEAD_MS : Infinity);
    time = from;
    update(); refresh();
  }
  function openView(next) {
    view = next;
    bounds = boundsOf(view.segment);
    const key = $('.replay-key');
    key.hidden = !view.segment.backT;
    key.textContent = `Solid line: your back, from your outline. Dashed: ${view.back_shapes?.some(s => s.key === 'flat') ? 'your own flat back' : 'a straight line'}.`;
    const reps = view.reps ?? [];
    $('.replay-reps').innerHTML = reps.length === 0 ? '' : `
      <button type="button" class="replay-rep" data-rep="all">All</button>
      ${reps.map((r, i) => {
        const rating = ratingOf(r);
        return `<button type="button" class="replay-rep" data-rep="${i}" aria-label="Rep ${i + 1}, ${repText ? repText(r) : RATING_LABEL[rating]}"><span class="replay-dot" style="background:${RATING_COLOR[rating]}"></span>Rep ${i + 1}</button>`;
      }).join('')}`;
    root.querySelectorAll('[data-rep]').forEach(b => b.addEventListener('click', () => {
      playing = true;
      show(b.dataset.rep === 'all' ? null : reps[b.dataset.rep]);
    }));
    show(null);
    // Start on something more telling than someone standing still
    if (reps[0]) { time = reps[0].bottom; refresh(); }
  }

  $('.replay-play').addEventListener('click', () => { playing = !playing; update(); });
  $('.replay-speed').addEventListener('click', () => { speed = SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length]; update(); });
  scrub.addEventListener('input', () => { playing = false; time = Number(scrub.value); update(); draw(); });
  root.querySelectorAll('[data-view]').forEach(b => b.addEventListener('click', () => { playing = false; openView(views[b.dataset.view]); }));
  new IntersectionObserver(entries => {
    visible = entries.at(-1).isIntersecting;
    update();
    if (visible) draw();
  }).observe(canvas);

  openView(view);

  return {
    /** Loop the rep where this finding was worst, slowly, with its joints marked. */
    watch(name) {
      const [base, label] = name.split(' · ');
      const target = label ? views.find(v => v.label === label) : views[0];
      if (!target) return;
      if (target !== view) openView(target);
      const hits = (view.reps ?? []).map(r => ({ r, f: r.findings.find(f => f.name === base) })).filter(h => h.f);
      const severity = worstRating(hits.map(h => h.f));
      const hit = hits.find(h => h.f.severity === severity);
      const f = hit?.f ?? data.findings.find(x => x.name === name);
      speed = 0.5; playing = true;
      show(hit?.r ?? null, f);
      root.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'center' });
    },
  };
}
