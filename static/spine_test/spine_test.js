/**
 * spine_test.js
 * Test page for the back outline idea. Separate from the app: it reads no saved
 * data and saves none.
 */
import { PoseLandmarker, FilesetResolver } from '/static/mediapipe/vision_bundle.mjs';
import { measureBack, summarise, verdict } from './outline.js';
import { say, hush, primeVoice } from '../voice.js';

// Colours: first three slots of a palette checked for colour blindness
const STEPS = [
  { key: 'stand', title: '1. Stand tall', name: 'Standing', color: '#257de0', text: 'Your normal upright posture.', cue: 'Stand tall and still.', standing: true },
  { key: 'flat',  title: '2. Hinge with a flat back', name: 'Flat back', color: '#f47230', text: 'Push your hips back and bend forward, keeping your back flat. Hold for three seconds.', cue: 'Hinge forward with a flat back, and hold.' },
  { key: 'round', title: '3. Hinge with a rounded back', name: 'Rounded', color: '#00b894', text: 'Bend forward to about the same height, letting your back round. Hold for three seconds.', cue: 'Bend forward with a rounded back, and hold.' },
];
const LONG_SIDE = 640;        // pictures are shrunk to this, which is plenty for the model
const GET_READY_S = 8, RECORD_S = 8, MAX_VIDEO_S = 20, VIDEO_FPS = 10;

const $ = id => document.getElementById(id);
const results = {};           // step key → summary
const failures = {};          // step key → what went wrong
let speedText = '', testPicture = null, busy = false;

// ── Tracking ──────────────────────────────────────────────
let fileset = null;
let delegate = 'GPU';
async function createTracker(outline) {
  fileset ??= FilesetResolver.forVisionTasks('/static/mediapipe/wasm').catch(err => { fileset = null; throw err; });
  return PoseLandmarker.createFromOptions(await fileset, {
    baseOptions: { modelAssetPath: '/static/mediapipe/pose_landmarker_full.task', delegate },
    runningMode: 'VIDEO', numPoses: 1, outputSegmentationMasks: outline,
  });
}
let tracker = null, trackerNow = null;
const getTracker = () => (tracker ??= createTracker(true).then(t => (trackerNow = t)).catch(err => { tracker = null; throw err; }));

let clock = 0; // the tracker needs times that always increase
/**
 * Track one picture. Use the returned result: with the GPU, the callback form of
 * detectForVideo hands over blank outlines (tasks-vision bundle in this repo).
 */
function detect(landmarker, picture, useMask) {
  const result = landmarker.detectForVideo(picture, clock += 33);
  try {
    const mask = result.segmentationMasks?.[0];
    return useMask({
      landmarks: result.landmarks?.[0],
      mask: mask && { data: mask.getAsFloat32Array(), width: mask.width, height: mask.height },
    });
  } finally { result.close(); }
}
const measure = (landmarker, picture) => detect(landmarker, picture,
  ({ landmarks, mask }) => (mask && landmarks ? measureBack(mask, landmarks) : { reason: 'noBody' }));

/** Measure, moving to the slower CPU tracker if this device's GPU gives no outline. */
async function measureSafely(picture) {
  const frame = measure(await getTracker(), picture);
  if (frame.reason !== 'blank' || delegate === 'CPU') return frame;
  (await getTracker()).close();
  delegate = 'CPU';
  tracker = null;
  return measure(await getTracker(), picture);
}

function shrink(video) {
  const scale = Math.min(1, LONG_SIDE / Math.max(video.videoWidth, video.videoHeight));
  const c = document.createElement('canvas');
  c.width = Math.round(video.videoWidth * scale);
  c.height = Math.round(video.videoHeight * scale);
  c.getContext('2d').drawImage(video, 0, 0, c.width, c.height);
  return c;
}

// ── Getting pictures ──────────────────────────────────────
const once = (target, event, ms, message) => new Promise((resolve, reject) => {
  const timer = setTimeout(() => reject(new Error(message)), ms);
  target.addEventListener(event, () => { clearTimeout(timer); resolve(); }, { once: true });
  target.addEventListener('error', () => { clearTimeout(timer); reject(new Error(message)); }, { once: true });
});

/** @returns {Promise<{frame, picture}[]>} */
async function fromFile(file, onProgress) {
  await getTracker();
  const video = Object.assign(document.createElement('video'), { muted: true, playsInline: true, preload: 'auto' });
  const url = URL.createObjectURL(file);
  try {
    const loaded = once(video, 'loadeddata', 15000, "Your browser can't read this video.");
    video.src = url;
    await loaded;
    if (!Number.isFinite(video.duration)) throw new Error('This video has no length information. Try one from your camera app.');
    const count = Math.max(1, Math.floor(Math.min(video.duration, MAX_VIDEO_S) * VIDEO_FPS));
    const shots = [];
    for (let i = 0; i < count; i++) {
      const ready = once(video, 'seeked', 10000, "This video couldn't be read.");
      video.currentTime = i / VIDEO_FPS + 0.001;
      await ready;
      const picture = shrink(video);
      shots.push({ picture, frame: await measureSafely(picture) });
      onProgress((i + 1) / count);
    }
    return shots;
  } finally { URL.revokeObjectURL(url); }
}

/** Count down, then watch for a few seconds. Null if cancelled. */
async function fromCamera(step, facingMode) {
  primeVoice(); // must happen during the tap
  const video = $('cam-video');
  let stream, cancelled = false;
  const cancel = () => { cancelled = true; };
  $('cam-stop').addEventListener('click', cancel);
  $('cam-message').textContent = 'Starting…';
  $('camera').hidden = false;
  try {
    const open = video => navigator.mediaDevices.getUserMedia({ video, audio: false });
    stream = await open({ facingMode, width: { ideal: 1280 }, height: { ideal: 720 } }).catch(() => open(true));
    video.classList.toggle('mirrored', facingMode === 'user');
    video.srcObject = stream;
    await video.play();
    await getTracker();
    say(`Get into view, side-on. ${step.cue}`);
    for (let s = GET_READY_S; s > 0 && !cancelled; s--) {
      $('cam-message').textContent = `${step.cue} ${s}`;
      const wait = new Promise(r => setTimeout(r, 1000));
      await measureSafely(shrink(video)); // warms up, and finds GPU trouble before it matters
      await wait;
    }
    const shots = [], end = performance.now() + RECORD_S * 1000;
    if (!cancelled) say('Go.');
    let last = 0;
    while (!cancelled && performance.now() < end) {
      const now = await new Promise(requestAnimationFrame);
      if (now - last < 1000 / VIDEO_FPS) continue;
      last = now;
      const picture = shrink(video);
      shots.push({ picture, frame: await measureSafely(picture) });
      const { reason } = shots.at(-1).frame;
      $('cam-message').textContent = reason === 'notSide' ? 'Turn side-on' : reason === 'arm' ? 'Move your arm off your back'
        : reason ? "Can't see your back" : 'Measuring…';
    }
    if (cancelled) { hush(); return null; }
    say('Done.');
    return shots;
  } finally {
    stream?.getTracks().forEach(t => t.stop());
    video.srcObject = null;
    $('camera').hidden = true;
    $('cam-stop').removeEventListener('click', cancel);
  }
}

// ── Page ──────────────────────────────────────────────────
$('steps').innerHTML = STEPS.map(s => `
  <section class="st-card" data-step="${s.key}">
    <h2>${s.title}</h2>
    <p>${s.text}</p>
    <div class="st-actions">
      <button type="button" class="btn-ghost" data-cam="user">Front camera</button>
      <button type="button" class="btn-ghost" data-cam="environment">Back camera</button>
      <label class="btn-ghost st-file">Choose a video<input type="file" accept="video/*" /></label>
    </div>
    <p class="st-status" role="status"></p>
    <div class="st-picture"></div>
  </section>`).join('');

for (const step of STEPS) {
  const card = document.querySelector(`[data-step=${step.key}]`);
  const status = card.querySelector('.st-status');
  const run = async getShots => {
    if (busy) return;
    busy = true;
    status.textContent = 'Loading tracking…';
    try {
      const shots = await getShots(p => { status.textContent = `Measuring… ${Math.round(p * 100)}%`; });
      if (shots) finish(step, card, status, shots);
      else status.textContent = 'Cancelled.';
    } catch (err) {
      status.textContent = err?.name === 'NotAllowedError' ? 'Camera access was blocked. Allow it in your browser, or choose a video.' : `That didn't work. ${err?.message ?? ''}`;
    }
    busy = false;
  };
  card.querySelectorAll('[data-cam]').forEach(b => b.addEventListener('click', () => run(() => fromCamera(step, b.dataset.cam))));
  const input = card.querySelector('input');
  input.addEventListener('change', () => {
    const file = input.files[0];
    input.value = '';
    if (file) run(progress => fromFile(file, progress));
  });
}

const deg = v => `${Math.round(v)}°`;

function finish(step, card, status, shots) {
  const summary = summarise(shots.map(s => s.frame), !!step.standing);
  testPicture = shots[Math.floor(shots.length / 2)].picture;
  $('speed').disabled = false;
  const box = card.querySelector('.st-picture');
  box.replaceChildren();
  if (summary.problem) {
    delete results[step.key];
    failures[step.key] = summary;
    status.textContent = summary.problem;
    box.append(tinted(testPicture));
    box.insertAdjacentHTML('beforeend', '<p style="margin:8px 0 0">Blue is what was recognised as your body.</p>');
  } else {
    results[step.key] = summary;
    delete failures[step.key];
    status.textContent = `Measured. The back was clear in ${summary.clear} of ${summary.seen} pictures.`;
    box.append(drawLine(shots[summary.best], step.color));
  }
  showResults();
}

/** The picture with the recognised body in blue, so a problem can be spotted. */
function tinted(picture) {
  const c = document.createElement('canvas');
  c.width = picture.width; c.height = picture.height;
  c.className = 'st-shot';
  const ctx = c.getContext('2d');
  ctx.drawImage(picture, 0, 0);
  const image = ctx.getImageData(0, 0, c.width, c.height);
  trackerNow && detect(trackerNow, picture, ({ mask }) => {
    if (mask?.data.length * 4 !== image.data.length) return;
    mask.data.forEach((v, i) => { if (v >= 0.5) image.data[i * 4 + 2] = 255; });
  });
  ctx.putImageData(image, 0, 0);
  return c;
}

function drawLine({ picture, frame }, color) {
  const c = document.createElement('canvas');
  c.width = picture.width; c.height = picture.height;
  c.className = 'st-shot';
  const ctx = c.getContext('2d');
  ctx.drawImage(picture, 0, 0);
  ctx.lineCap = ctx.lineJoin = 'round';
  for (const [stroke, width] of [['#fff', 9], [color, 5]]) {
    ctx.strokeStyle = stroke; ctx.lineWidth = width;
    ctx.beginPath();
    frame.line.forEach((p, i) => ctx[i ? 'lineTo' : 'moveTo'](p.x * c.width, p.y * c.height));
    ctx.stroke();
  }
  return c;
}

const VERDICT = {
  yes:   ['Yes, it can tell them apart', 'Your rounded back measured clearly more curved than your flat one.'],
  maybe: ['Possibly', 'There is a difference, but it is small or unsteady. Try again in fitted clothing and better light.'],
  no:    ['No, not from these recordings', 'The two positions measured about the same.'],
};

function showResults() {
  const done = STEPS.filter(s => results[s.key]);
  $('results').hidden = done.length === 0;
  $('copy').disabled = done.length === 0 && Object.keys(failures).length === 0;
  if (done.length === 0) return;
  const v = results.flat && results.round && verdict(results.flat, results.round);
  const row = (label, cell) => `<tr><th scope="row">${label}</th>${done.map(s => `<td>${cell(results[s.key])}</td>`).join('')}</tr>`;
  $('results').innerHTML = `
    <h2>Can it tell a flat back from a rounded one?</h2>
    ${v ? `<p class="st-verdict">${VERDICT[v.level][0]}</p><p>${VERDICT[v.level][1]} Difference: ${deg(v.gap)}.${v.leanDiffers ? ' You leaned by different amounts, so repeat it at the same height for a fair test.' : ''}</p>`
    : '<p>Do both hinges to find out.</p>'}
    ${chart(done)}
    <div class="st-legend">${done.map(s => `<span><i style="background:${s.color}"></i>${s.name}</span>`).join('')}</div>
    <table class="st-table">
      <thead><tr><th></th>${done.map(s => `<th scope="col">${s.name}</th>`).join('')}</tr></thead>
      <tbody>
        ${row('Whole back curve', r => deg(r.curve.total))}
        ${row('Lower half', r => deg(r.curve.lower))}
        ${row('Upper half', r => deg(r.curve.upper))}
        ${row('Unsteadiness', r => `±${deg(r.spread)}`)}
        ${row('Forward lean', r => deg(r.lean))}
      </tbody>
    </table>
    <p style="margin:12px 0 0">Higher curve means more rounded, and below zero means hollow. This follows your skin or clothing, not your spine itself, so compare the columns rather than reading them as medical angles.</p>`;
}

/** The back outlines on top of each other, as if everyone stood upright facing right. */
function chart(done) {
  const all = done.flatMap(s => results[s.key].points.map(p => p.d));
  const deepest = Math.max(...all), W = 300, H = 250, scale = 240;
  const x = d => W / 2 + ((deepest + Math.min(...all)) / 2 - d) * scale, y = u => H - 5 - (u - 0.1) * scale * 1.1;
  return `<svg class="st-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Back outlines compared. The numbers are in the table below.">
    ${done.map(s => `<polyline fill="none" stroke="${s.color}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" points="${results[s.key].points.map(p => `${x(p.d).toFixed(1)},${y(p.u).toFixed(1)}`).join(' ')}"/>`).join('')}
    <text x="4" y="16">Shoulders</text><text x="4" y="${H - 8}">Hips</text>
    <text x="${W - 4}" y="${H / 2}" text-anchor="end">Front</text><text x="4" y="${H / 2}">Behind</text>
  </svg>`;
}

// ── Speed ─────────────────────────────────────────────────
const RUNS = 40, WARM_UP = 8;
async function timePerPicture(landmarker, job) {
  const times = [];
  for (let i = 0; i < RUNS; i++) {
    const start = performance.now();
    job(landmarker);
    if (i >= WARM_UP) times.push(performance.now() - start);
    if (i % 5 === 4) await new Promise(r => setTimeout(r)); // keep the page responsive
  }
  return times.sort((a, b) => a - b)[Math.floor(times.length / 2)];
}

$('speed').addEventListener('click', async () => {
  if (busy) return;
  busy = true;
  $('speed-out').textContent = 'Measuring…';
  let plain;
  try {
    plain = await createTracker(false);
    const without = await timePerPicture(plain, l => detect(l, testPicture, () => null));
    const withIt = await timePerPicture(await getTracker(), l => measure(l, testPicture));
    speedText = `Tracking alone: ${without.toFixed(0)} ms a picture. With the outline: ${withIt.toFixed(0)} ms, or up to ${Math.floor(1000 / withIt)} a second.`;
    $('speed-out').textContent = `${speedText} ${withIt <= 66 ? 'Fast enough for live use.' : 'Too slow for smooth live use. It could be run on every few pictures instead.'}`;
  } catch (err) { $('speed-out').textContent = `That didn't work. ${err?.message ?? ''}`; }
  plain?.close();
  busy = false;
});

$('copy').addEventListener('click', async () => {
  const lines = STEPS.filter(s => results[s.key]).map(s => {
    const r = results[s.key];
    return `${s.name}: curve ${r.curve.total.toFixed(1)}, lower ${r.curve.lower.toFixed(1)}, upper ${r.curve.upper.toFixed(1)}, spread ${r.spread.toFixed(1)}, lean ${r.lean.toFixed(0)}, clear ${r.clear}/${r.seen}, used ${r.used}`;
  });
  for (const s of STEPS) {
    const f = failures[s.key];
    if (f) lines.push(`${s.name}: failed, clear ${f.clear}/${f.seen}, ${JSON.stringify(f.counts)}`);
  }
  lines.push(`Tracker: ${delegate}, picture ${testPicture.width}x${testPicture.height}`);
  try {
    await navigator.clipboard.writeText([...lines, speedText].filter(Boolean).join('\n'));
    $('copy-out').textContent = 'Copied. No pictures are included.';
  } catch { $('copy-out').textContent = "Your browser didn't allow copying."; }
});
