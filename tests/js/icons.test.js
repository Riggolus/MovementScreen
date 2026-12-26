import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { icon, ICON_NAMES } from '../../static/icons.js';
import { MOVEMENT_CHAINS } from '../../static/analysis/movement_summary.js';

const read = f => readFileSync(new URL(`../../static/${f}`, import.meta.url), 'utf8');

test('every icon the app asks for exists', () => {
  const used = [
    ...[...read('app.js').matchAll(/\bicon\('(\w+)'/g)].map(m => m[1]),
    ...[...read('index.html').matchAll(/data-icon="(\w+)"/g)].map(m => m[1]),
    ...MOVEMENT_CHAINS.map(c => c.id),
    'squat', 'lunge', 'overhead', 'gait', 'hinge', 'plank', 'catcow', 'improving', 'stable', 'declining',
  ];
  assert.ok(used.length > 30);
  assert.deepEqual(used.filter(n => !ICON_NAMES.includes(n)), []);
  assert.match(icon('home', 20), /^<svg.*<path.*<\/svg>$/);
});
