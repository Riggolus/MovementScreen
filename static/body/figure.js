/**
 * figure.js
 * Draggable stick figure. Coordinates are centimetres with the hip centre at
 * (0, 0), y down. Left and right limbs share one length.
 */
import { SEGMENTS, clampLength } from '../analysis/body_measurements.js';

const rad = d => (d * Math.PI) / 180;
const DIR = { upperArm: rad(40), forearm: rad(28), thigh: rad(5), shin: rad(2) };
const LABEL = Object.fromEntries(SEGMENTS.map(s => [s.key, s.label]));

function joints(L) {
  const along = (from, len, key, sx) =>
    [from[0] + sx * len * Math.sin(DIR[key]), from[1] + len * Math.cos(DIR[key])];
  const side = sx => {
    const shoulder = [sx * L.shoulders / 2, -L.torso];
    const elbow    = along(shoulder, L.upperArm, 'upperArm', sx);
    const wrist    = along(elbow, L.forearm, 'forearm', sx);
    const hip      = [sx * L.hips / 2, 0];
    const knee     = along(hip, L.thigh, 'thigh', sx);
    const ankle    = along(knee, L.shin, 'shin', sx);
    return { shoulder, elbow, wrist, hip, knee, ankle };
  };
  return { neck: [0, -L.torso], l: side(-1), r: side(1) };
}

/** Which joint resizes which segment, measured from where, in which direction. */
function handleSpecs(L) {
  const j = joints(L);
  const specs = [{ id: 'neck', key: 'torso', at: j.neck, from: [0, 0], dir: [0, -1], factor: 1 }];
  for (const [name, sx] of [['l', -1], ['r', 1]]) {
    const s = j[name];
    const d = key => [sx * Math.sin(DIR[key]), Math.cos(DIR[key])];
    specs.push(
      { id: `${name}-shoulder`, key: 'shoulders', at: s.shoulder, from: j.neck,     dir: [sx, 0], factor: 2 },
      { id: `${name}-elbow`,    key: 'upperArm',  at: s.elbow,    from: s.shoulder, dir: d('upperArm'), factor: 1 },
      { id: `${name}-wrist`,    key: 'forearm',   at: s.wrist,    from: s.elbow,    dir: d('forearm'),  factor: 1 },
      { id: `${name}-hip`,      key: 'hips',      at: s.hip,      from: [0, 0],     dir: [sx, 0], factor: 2 },
      { id: `${name}-knee`,     key: 'thigh',     at: s.knee,     from: s.hip,      dir: d('thigh'), factor: 1 },
      { id: `${name}-ankle`,    key: 'shin',      at: s.ankle,    from: s.knee,     dir: d('shin'),  factor: 1 },
    );
  }
  return specs;
}

/**
 * @param {SVGSVGElement} svg
 * @param {{getLengths: Function, getHeight: Function, format: Function,
 *          onChange: (key: string, cm: number) => void}} opts
 */
export function createFigure(svg, { getLengths, getHeight, format, onChange }) {
  let drag = null; // { id, key, from, dir, factor, offset }

  // Handles are created once and only moved: replacing the element under a
  // finger can end the touch on some phones.
  svg.innerHTML = `<g></g><g>${handleSpecs(getLengths()).map(h => `
    <g class="bf-handle" data-id="${h.id}"><circle class="bf-hit" r="7"/><circle class="bf-dot" r="2.8"/></g>`).join('')}</g>`;
  const art     = svg.firstElementChild;
  const handles = new Map([...svg.querySelectorAll('.bf-handle')].map(el => [el.dataset.id, el]));

  function render() {
    const L = getLengths(), H = getHeight(), j = joints(L);
    const active = drag?.key;
    const bone = (key, a, b) =>
      `<line class="bf-bone${active === key ? ' active' : ''}" x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}"/>`;
    const label = (key, x, y, anchor) => `
      <text class="bf-label${active === key ? ' active' : ''}" x="${x}" y="${y}" text-anchor="${anchor}">
        <tspan class="bf-name">${LABEL[key]}</tspan><tspan class="bf-value" x="${x}" dy="7">${format(L[key])}</tspan>
      </text>`;
    const m = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    const headR = H * 0.06;

    const limbs = [j.l, j.r].map((s, i) => {
      const sx = i ? 1 : -1;
      return bone('upperArm', s.shoulder, s.elbow) + bone('forearm', s.elbow, s.wrist) +
             bone('thigh', s.hip, s.knee) + bone('shin', s.knee, s.ankle) +
             `<line class="bf-bone bf-fixed" x1="${s.ankle[0]}" y1="${s.ankle[1]}" x2="${s.ankle[0] + sx * 7}" y2="${s.ankle[1] + 4}"/>`;
    }).join('');

    const ua = m(j.r.shoulder, j.r.elbow), fa = m(j.r.elbow, j.r.wrist);
    const th = m(j.l.hip, j.l.knee),       sh = m(j.l.knee, j.l.ankle);

    // Hold the view still mid-drag so the joint stays under the finger.
    if (!drag) {
      const halfW = Math.max(j.r.wrist[0], j.r.elbow[0]) + 30;
      const top   = -L.torso - H * 0.182 - 5;
      const bot   = j.r.ankle[1] + 12;
      svg.setAttribute('viewBox', `${-halfW} ${top} ${halfW * 2} ${bot - top}`);
    }

    art.innerHTML = `
      <circle class="bf-head" cx="0" cy="${-L.torso - H * 0.182 + headR}" r="${headR}"/>
      <line class="bf-bone bf-fixed" x1="0" y1="${-L.torso}" x2="0" y2="${-L.torso - H * 0.182 + headR * 2}"/>
      ${bone('torso', j.neck, [0, 0])}
      ${bone('shoulders', j.l.shoulder, j.r.shoulder)}
      ${bone('hips', j.l.hip, j.r.hip)}
      ${limbs}
      ${label('shoulders', j.r.shoulder[0] + 3, j.r.shoulder[1] - 11, 'start')}
      ${label('upperArm', ua[0] + 6, ua[1] - 3, 'start')}
      ${label('forearm',  fa[0] + 6, fa[1] - 2, 'start')}
      ${label('torso', -3, -L.torso / 2 - 3, 'end')}
      ${label('hips', j.r.hip[0] + 6, 1, 'start')}
      ${label('thigh', th[0] - 6, th[1], 'end')}
      ${label('shin',  sh[0] - 6, sh[1], 'end')}
    `;
    for (const h of handleSpecs(L)) {
      const el = handles.get(h.id);
      el.setAttribute('transform', `translate(${h.at[0]} ${h.at[1]})`);
      el.classList.toggle('active', active === h.key);
    }
  }

  function toFigure(e) {
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse());
    return [p.x, p.y];
  }
  const project = (p, h) => (p[0] - h.from[0]) * h.dir[0] + (p[1] - h.from[1]) * h.dir[1];

  // touch-action isn't reliable on elements inside an SVG, so stop a touch that
  // starts on a joint from scrolling the page. Touches elsewhere still scroll.
  svg.addEventListener('touchstart', e => {
    if (e.target.closest?.('.bf-handle')) e.preventDefault();
  }, { passive: false });
  svg.addEventListener('pointerdown', e => {
    if (drag) return;
    const id = e.target.closest?.('.bf-handle')?.dataset.id;
    const h  = id && handleSpecs(getLengths()).find(s => s.id === id);
    if (!h) return;
    e.preventDefault();
    drag = { ...h, pointerId: e.pointerId, offset: project(toFigure(e), h) - getLengths()[h.key] / h.factor };
    svg.setPointerCapture(e.pointerId);
    render();
  });
  svg.addEventListener('pointermove', e => {
    if (!drag || e.pointerId !== drag.pointerId) return;
    onChange(drag.key, clampLength(drag.key, (project(toFigure(e), drag) - drag.offset) * drag.factor, getHeight()));
    render();
  });
  const end = e => {
    if (!drag || e.pointerId !== drag.pointerId) return;
    drag = null;
    render();
  };
  svg.addEventListener('pointerup', end);
  svg.addEventListener('pointercancel', end);

  return { render };
}
