/**
 * icons.js
 * Every icon in the app, on a 24x24 grid in one line style.
 *
 * - Movements are a person in the end position of that movement.
 * - Body areas are the same standing person with that area picked out.
 * - Everything else uses familiar interface symbols.
 *
 * In static HTML use <span data-icon="squat"></span> and call mountIcons().
 */

const head = (x, y, r = 2.1) => `<circle cx="${x}" cy="${y}" r="${r}" fill="currentColor" stroke="none"/>`;

// Standing person facing the camera, in separate parts so one can be picked out
const PERSON = {
  head:      head(12, 3.2),
  shoulders: '<path d="M7 13V9.5A2 2 0 0 1 9 7.5h6a2 2 0 0 1 2 2V13"/>',
  trunk:     '<path d="M12 7.5v6"/>',
  hips:      '<path d="M9.5 13.5h5"/>',
  thighs:    '<path d="M9.5 13.5v4M14.5 13.5v4"/>',
  shins:     '<path d="M9.5 17.5V21M14.5 17.5V21"/>',
  feet:      '<path d="M9.5 21.5H7.3M14.5 21.5h2.2"/>',
};

/** The standing person with some parts bold and the rest faded. */
function person(bold, extra = '') {
  const parts = Object.entries(PERSON);
  const pick = on => parts.filter(([name]) => bold.includes(name) === on).map(([, svg]) => svg).join('');
  return `<g opacity=".3" stroke-width="1.8">${pick(false)}</g><g stroke-width="2.8">${pick(true)}${extra}</g>`;
}
const joint = (x, y) => `<circle cx="${x}" cy="${y}" r="2" fill="currentColor" stroke="none"/>`;

const ICONS = {
  // Movements
  squat:    head(13.6, 3.6) + '<path d="M11.6 8 7 14.2h7.6L12 21h3.4"/><path d="m11.6 8.6 7.9.9"/>',
  lunge:    head(11, 3.2) + '<path d="M11 7v6.2h6V21h2.6"/><path d="M11 13.2 9 19.6l-6 .9"/>',
  overhead: head(12, 6) + '<path d="M6.5 2 8.6 10h6.8l2.1-8"/><path d="M12 10v5.5L9.2 22M12 15.5l2.8 6.5"/>',
  gait:     head(13.2, 3.2) + '<path d="m12.6 7-1 6.4 3.6 3.2.8 5h2.2"/><path d="M11.6 13.4 9.6 18l-4 3"/><path d="m12.6 7.8 2.6 3.4 3 .4M12.5 7.8 9 9.6l-1 3.2"/>',
  hinge:    head(20, 8.6) + '<path d="M16.8 9.6 7.500 8.800 9 15l-.5 6h3.400"/><path d="m16 10 .3 7"/>',
  plank:    head(20.300, 9.500) + '<path d="M17 12 2.500 18.500V21"/><path d="M17 12v7.500h4.500"/>',
  catcow:   head(20.500, 12.500) + '<path d="M17.500 11.500C15 6.500 9 6.500 6.500 11.500V20H2"/><path d="M17.500 11.500V20"/>',

  // Camera views
  front: PERSON.head + PERSON.shoulders + PERSON.trunk + PERSON.hips + PERSON.thighs + PERSON.shins + PERSON.feet,
  side:  head(11.5, 3.6, 2.3) + '<path d="m13.2 2.8 2 1.3-2 .8z" fill="currentColor" stroke-width=".8"/><path d="M11.3 9v4.5" stroke-width="4.2"/><path d="M11.3 13.5v8h3.7"/>',
  multi: head(12, 3, 1.9) + '<path d="M8.6 10.5V8.3a1.5 1.5 0 0 1 1.5-1.5h3.8a1.5 1.5 0 0 1 1.5 1.5v2.2M12 6.8v5M12 11.8l-1.8 5M12 11.8l1.8 5"/><path d="M3.5 15.5c1.6 3.6 4.8 5 8.5 5s6.9-1.4 8.5-5" stroke-width="1.4" stroke-dasharray="1.5 2.6"/>' + joint(3.5, 14.5) + joint(12, 21) + joint(20.5, 14.5),

  // Body areas
  ankle_foot:        person(['feet'], '<path d="M9.5 19v2.500M14.5 19v2.5"/>'),
  knee_hip_stability: person(['thighs', 'hips'], joint(9.5, 17.6) + joint(14.5, 17.6)),
  hip_mobility:      person(['hips'], joint(9.2, 13.5) + joint(14.8, 13.5)),
  trunk_control:     person(['trunk']),
  back_mobility: person(['trunk'], '<path d="M16.5 8.5c1.800 1.500 1.800 4 0 5.500"/>'),
  shoulder_thoracic: person(['shoulders']),

  // Navigation
  home:     '<path d="M3 10.5 12 3l9 7.500V20a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1z"/><path d="M9.5 21v-7h5v7"/>',
  progress: '<path d="M3 3v17a1 1 0 0 0 1 1h17"/><path d="m7 15 4-4 3 3 6-7"/>',
  dumbbell: '<path d="M3 9.5v5M6.500 6.500v11M17.500 6.500v11M21 9.500v5M6.500 12h11"/>',
  me:       '<circle cx="12" cy="8" r="4"/><path d="M4.500 20.500c.8-4.500 3.800-6.500 7.500-6.500s6.700 2 7.500 6.500"/>',
  ruler:    '<rect x="1.5" y="7.5" width="21" height="9" rx="1.5"/><path d="M6 7.500v3.500M10 7.500v5M14 7.500v3.500M18 7.500v5"/>',
  settings: '<path d="M4 6h9M19 6h1M4 12h2M12 12h8M4 18h7M17 18h3"/><circle cx="16" cy="6" r="2.5"/><circle cx="9" cy="12" r="2.5"/><circle cx="14" cy="18" r="2.5"/>',

  // Actions
  camera:   '<rect x="2" y="6" width="13" height="12" rx="2"/><path d="m15 11 7-4v10l-7-4"/>',
  flip:     '<path d="M8.5 5 10 3h4l1.5 2H20a2 2 0 0 1 2 2v11a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2z"/><path d="M8.5 12a3.6 3.6 0 0 1 6.6-1.500M15.5 13a3.6 3.6 0 0 1-6.6 1.5"/><path d="M15.5 8.300v2.400h-2.400M8.5 16.700v-2.400h2.4"/>',
  close:    '<path d="M18 6 6 18M6 6l12 12"/>',
  plus:     '<path d="M12 5v14M5 12h14"/>',
  trash:    '<path d="M3 6h18M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2M19 6l-1 14a1 1 0 0 1-1 1H7a1 1 0 0 1-1-1L5 6M10 11v5M14 11v5"/>',
  repeat:   '<path d="M3 4v6h6"/><path d="M3.5 10A9 9 0 1 1 3 13.5"/>',
  report:   '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M8 13h8M8 17h5"/>',
  download: '<path d="M12 3v12M7 10.5l5 5 5-5M4 20.5h16"/>',
  upload:   '<path d="M12 16V4M7 8.5l5-5 5 5M4 20.5h16"/>',
  print:    '<path d="M6 9V3h12v6M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"/><rect x="6" y="14" width="12" height="7"/>',
  pause:    '<path d="M8 5v14M16 5v14"/>',
  play:     '<path d="m6 4 14 8-14 8z"/>',
  voice:    '<path d="M4 9v6h4l5 4V5L8 9z"/><path d="M16.5 9a4 4 0 0 1 0 6M19 6.5a8 8 0 0 1 0 11"/>',
  voiceOff: '<path d="M4 9v6h4l5 4V5L8 9z"/><path d="m17 9.5 5 5M22 9.5l-5 5"/>',
  flag:     '<path d="M5 22V4M5 4c5-3 9 3 14 0v10c-5 3-9-3-14 0"/>',
  chevronRight: '<path d="m9 18 6-6-6-6"/>',
  chevronDown:  '<path d="m6 9 6 6 6-6"/>',
  arrowLeft:    '<path d="M19 12H5M12 5l-7 7 7 7"/>',

  // Status
  check:     '<path d="m5 12.5 4.5 4.500L19 7"/>',
  warning:   '<path d="M12 3 1.8 20.500h20.400z"/><path d="M12 10v4.500M12 17.500v.01"/>',
  compare:   '<path d="M12 3v18M7 8l-4 4 4 4M17 8l4 4-4 4"/>',
  heart:     '<path d="M12 20.5C5 15.500 3 12 3 8.500A4.700 4.700 0 0 1 12 6.500 4.700 4.700 0 0 1 21 8.500C21 12 19 15.500 12 20.500z"/>',
  bell:      '<path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9M13.7 21a2 2 0 0 1-3.4 0"/>',
  lock:      '<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>',
  improving: '<path d="m3 17 6-6 4 4 8-9"/><path d="M15 6h6v6"/>',
  stable:    '<path d="M3 9.500h18M3 14.500h18"/>',
  declining: '<path d="m3 7 6 6 4-4 8 9"/><path d="M15 18h6v-6"/>',

  // Tutorial
  phone:   '<rect x="7" y="2" width="10" height="17" rx="2"/><circle cx="12" cy="6" r="1.3"/><path d="M4 22h16M10 19l-2 3M14 19l2 3"/>',
  inFrame: '<path d="M2 7V4a2 2 0 0 1 2-2h3M17 2h3a2 2 0 0 1 2 2v3M22 17v3a2 2 0 0 1-2 2h-3M7 22H4a2 2 0 0 1-2-2v-3"/>' + head(12, 6.5, 1.7) + '<path d="M8.7 13v-2.500h6.600V13M12 10.500V14l-1.8 5M12 14l1.8 5"/>',
};
ICONS.gait_pattern = ICONS.gait;

export function icon(name, size = 20, cls = '') {
  return `<svg class="icon-svg ${cls}" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name] ?? ''}</svg>`;
}

/** Fill every <span data-icon="name" data-size="20"> in static markup. */
export function mountIcons(root = document) {
  for (const el of root.querySelectorAll('[data-icon]')) el.innerHTML = icon(el.dataset.icon, el.dataset.size);
}

export const ICON_NAMES = Object.keys(ICONS);
