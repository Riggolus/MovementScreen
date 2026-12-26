/**
 * progress_view.js
 * "By test" history: one card per test, compared only with itself.
 */
import { icon } from './icons.js';
import { RATING_COLOR, statusText } from './analysis/ratings.js';
import { groupByTest, compareRecordings, measurementsOf, shortValue } from './analysis/progress.js';

const VERDICT = {
  better: ['improving', 'Better than last time'],
  worse:  ['declining', 'Worse than last time'],
  mixed:  ['compare',   'Some better, some worse than last time'],
  same:   ['stable',    'About the same as last time'],
  changed: ['compare',  'Changed since last time'],
  ok:     ['check',     'Within limits, like last time'],
};
const CHANGE = { better: ['improving', 'Better'], worse: ['declining', 'Worse'], same: ['stable', 'Same'], changed: ['compare', 'Changed'] };
const day = (iso, withTime) => new Date(iso).toLocaleString('en-GB', { day: 'numeric', month: 'short', ...(withTime && { hour: '2-digit', minute: '2-digit' }) });
const time = iso => new Date(iso).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' });
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

/** Rows without a limit say so plainly when a difference is too small to mean anything. */
const unclear = r => (r.limit === null || r.own) && r.change === 'same';

/** What changed since the recording before. `sessions` are of one test, newest first. */
export function changeHtml(sessions, thresholds) {
  const usable = sessions.filter(s => s.worst_severity !== 'not_assessable');
  if (usable.length < 2) return '<p class="test-note">Record this test again to see what changes.</p>';
  const result = compareRecordings(usable[0], usable[1], thresholds);
  if (!result) return '<p class="test-note">Earlier recordings used older scoring, so they can\'t be compared in detail. Record this test again to start tracking.</p>';
  const [name, words] = result.verdict === 'same' && result.rows.every(r => r.limit === null || r.own)
    ? ['stable', 'No clear change from last time'] : VERDICT[result.verdict];
  const sameDay = day(usable[0].recorded_at) === day(usable[1].recorded_at);
  const when = s => (sameDay ? time : day)(s.recorded_at);
  const rows = result.rows.filter(r => r.change !== 'ok');
  return `
    <p class="test-verdict">${icon(name, 18)} ${words}</p>
    ${rows.length ? `<table class="test-changes">
      <thead><tr><th scope="col">${rows.some(r => r.limit === null || r.own) ? 'Measurement' : 'Outside the limit'}</th><th scope="col">${when(usable[1])}</th><th scope="col">${when(usable[0])}</th><th scope="col">Change</th></tr></thead>
      <tbody>${rows.map(r => `<tr><th scope="row">${r.label}${r.limit === null ? '' : `<small>Limit ${r.limit}</small>`}</th><td>${r.before}</td><td>${r.now}</td><td><span class="test-change">${icon(CHANGE[r.change][0], 14)} ${unclear(r) ? 'Not clear' : CHANGE[r.change][1]}</span></td></tr>`).join('')}</tbody>
    </table>${rows.some(unclear) ? '<p class="test-note">"Not clear" means the difference is no bigger than one set can vary from the next.</p>' : ''}` : ''}`;
}

/** Recordings of one test that share comparable measurements, oldest first. */
function seriesOf(sessions, thresholds) {
  const points = sessions.map(s => ({ at: s.recorded_at, values: measurementsOf(s, thresholds) })).filter(p => p.values.size).reverse();
  return points.length < 2 ? null : points;
}

function drawChart(root, points, key) {
  const data = points.filter(p => p.values.has(key)).map(p => ({ at: p.at, m: p.values.get(key) }));
  const latest = data.at(-1).m;
  const W = root.clientWidth || 300, H = 170, pad = { l: 44, r: 20, t: 22, b: 26 };
  const all = [...data.map(d => d.m.value), ...data.map(d => d.m.limit).filter(v => v !== null)];
  const room = (Math.max(...all) - Math.min(...all)) * 0.15 || 1;
  const lo = Math.min(...all) - room, hi = Math.max(...all) + room;
  // Recordings are evenly spaced: several in one day would overlap on a time axis
  const x = i => (data.length === 1 ? (pad.l + W - pad.r) / 2 : pad.l + (i / (data.length - 1)) * (W - pad.l - pad.r));
  const y = v => pad.t + ((hi - v) / (hi - lo)) * (H - pad.t - pad.b);
  const limitY = latest.limit === null ? null : y(latest.limit);
  const ends = [Math.min(...data.map(d => d.m.value)), Math.max(...data.map(d => d.m.value))]
    .filter((v, i, a) => i === 0 || Math.abs(y(v) - y(a[0])) > 14);

  root.innerHTML = `
    <p class="chart-readout" role="status"></p>
    <svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="group" aria-label="${latest.label} over ${data.length} recordings">
      ${ends.map(v => `<line class="c-grid" x1="${pad.l}" x2="${W - pad.r}" y1="${y(v)}" y2="${y(v)}"/><text class="c-text" x="${pad.l - 8}" y="${y(v) + 4}" text-anchor="end">${shortValue(latest, v)}</text>`).join('')}
      ${limitY === null ? '' : `<line class="c-limit" x1="${pad.l}" x2="${W - pad.r}" y1="${limitY}" y2="${limitY}"/>
      <text class="c-text" x="${W - pad.r}" y="${limitY + (latest.lowerIsWorse ? 14 : -6)}" text-anchor="end">${latest.lowerIsWorse ? 'Minimum' : 'Limit'} ${shortValue(latest, latest.limit)}</text>`}
      <polyline class="c-line" points="${data.map((d, i) => `${x(i)},${y(d.m.value)}`).join(' ')}"/>
      ${data.map((d, i) => `<g class="c-point" tabindex="0" role="button" data-i="${i}" aria-label="${day(d.at, true)}, ${shortValue(d.m)}"><circle r="18" cx="${x(i)}" cy="${y(d.m.value)}" fill="transparent"/><circle class="c-dot" r="5" cx="${x(i)}" cy="${y(d.m.value)}"/></g>`).join('')}
      <text class="c-text" x="${pad.l}" y="${H - 6}">${day(data[0].at)}</text>
      <text class="c-text" x="${W - pad.r}" y="${H - 6}" text-anchor="end">${day(data.at(-1).at)}</text>
    </svg>`;
  const readout = root.querySelector('.chart-readout');
  const pick = i => {
    readout.innerHTML = `<strong>${shortValue(data[i].m)}</strong> on ${day(data[i].at, true)}`;
    root.querySelectorAll('.c-point').forEach(p => p.classList.toggle('on', Number(p.dataset.i) === i));
  };
  root.querySelectorAll('.c-point').forEach(p => ['pointerenter', 'click', 'focus'].forEach(e => p.addEventListener(e, () => pick(Number(p.dataset.i)))));
  pick(data.length - 1);
}

export function renderByTest(root, assessments, thresholds) {
  const tests = groupByTest(assessments);
  if (tests.length === 0) {
    root.innerHTML = '<p class="empty-state">No assessments yet. Each test you record gets its own progress here.</p>';
    return;
  }
  root.innerHTML = `
    <p class="test-intro">Each test is only compared with earlier recordings of that same test. Small differences show as the same, because tracking varies a little each time.</p>
    ${tests.map((t, i) => {
      const latest = t.sessions[0];
      return `
        <section class="test-card" data-test="${i}">
          <div class="test-head">
            <div class="assessment-screen-badge">${icon(t.screen, 26)}</div>
            <div class="assessment-info">
              <h2 class="assessment-title">${t.label}</h2>
              <p class="assessment-date">${plural(t.sessions.length, 'recording')}, last ${day(latest.recorded_at)}</p>
            </div>
            <span class="assessment-sev-pill" style="background:${RATING_COLOR[latest.worst_severity]}">${statusText(latest)}</span>
          </div>
          ${changeHtml(t.sessions, thresholds)}
          <div class="test-trend"></div>
        </section>`;
    }).join('')}`;

  // Charts need a width, so draw them when the card is first seen
  const observer = new IntersectionObserver(entries => entries.filter(e => e.isIntersecting).forEach(({ target }) => {
    observer.unobserve(target);
    const { sessions } = tests[target.dataset.test];
    const points = seriesOf(sessions, thresholds);
    if (!points) return;
    // Offer measurements that have ever been outside the limit first
    const options = [...points.at(-1).values].map(([key, m]) => ({ key, label: m.label, limited: m.limit !== null, ever: points.some(p => p.values.get(key)?.over) }))
      .sort((a, b) => b.ever - a.ever);
    const box = target.querySelector('.test-trend');
    box.innerHTML = `
      <label class="test-pick">Measurement
        <select>${options.map(o => `<option value="${o.key}">${o.label}${o.ever || !o.limited ? '' : ' (within limit)'}</option>`).join('')}</select>
      </label>
      <div class="test-chart"></div>`;
    const select = box.querySelector('select'), chart = box.querySelector('.test-chart');
    const draw = () => drawChart(chart, points, select.value);
    select.addEventListener('change', draw);
    draw();
  }));
  root.querySelectorAll('.test-card').forEach(card => observer.observe(card));
}
