// Messprotokoll rules in the tools (R8 Festlegung 9, automation failures, foreign processes, night runner).
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';
import {
  BROWSERS, MODELS, PROFILE, ROOT, assertBrowserForWay, browserFor, cellKey, cellMatrix, coiDeviation, firefoxAppPath,
  isBenchProcess, isolationRequired, noteAutomationFailure, khThreads, noteAutomationSuccess, ortBestDeviation, ortBestFingerprint, parseFilters,
  preflightCells, preflightMissingFiles, requeueKeys, sampleSizes, threadKeySuffix, threadsMismatch,
} from '../bench/kbench/runner-lib.mjs';
import { retagKeys } from '../tools/kbench_retag.mjs';
import {
  RUNNER_PATHS, classifyExit, nextTime, nightStatus, parseNightArgs,
} from '../bench/kbench-night.mjs';

const NIGHT = resolve(dirname(fileURLToPath(import.meta.url)), '../bench/kbench-night.mjs');

test('matrix: firefox WASM ways route to firefox-reg, WebGPU stays on firefox (R8 Festlegung 9)', () => {
  const cells = cellMatrix(parseFilters(['--browsers', 'firefox', '--ways', 'f16,wasm', '--models', 'minilm', '--lengths', '128']));
  assert.deepEqual(cells.map((c) => `${c.browser}|${c.way}`), ['firefox|webgpu-f16', 'firefox-reg|wasm']);
  assert.equal(browserFor('firefox', 'wasm'), 'firefox-reg');
  assert.equal(browserFor('firefox', 'wasm-q8'), 'firefox-reg');
  assert.equal(browserFor('firefox', 'webgpu-q8'), 'firefox');
  assert.equal(browserFor('chromium', 'wasm'), 'chromium');
});

test('matrix: own cells first, then routed ones', () => {
  // ALL_WAYS puts wasm before webgpu-q8; the own firefox cell still comes first
  const cells = cellMatrix(parseFilters(['--browsers', 'firefox', '--ways', 'wasm,q8', '--models', 'minilm', '--lengths', '128']));
  assert.deepEqual(cells.map((c) => `${c.browser}|${c.way}`), ['firefox|webgpu-q8', 'firefox-reg|wasm']);
});

test('matrix: firefox and firefox-reg together give no duplicate cells', () => {
  const cells = cellMatrix({ browsers: ['firefox', 'firefox-reg'], ways: ['webgpu-f16', 'wasm'], models: [MODELS[0].slug], lengths: ['128'] });
  assert.deepEqual(cells.map((c) => `${c.browser}|${c.way}`), ['firefox|webgpu-f16', 'firefox-reg|wasm']);
});

test('matrix: the default matrix keeps 216 cells, firefox-reg among them', () => {
  const cells = cellMatrix({ browsers: BROWSERS, ways: ['webgpu-f16', 'webgpu-f32', 'wasm'], models: MODELS.map((m) => m.slug), lengths: ['128', '512', 'real'] });
  assert.equal(cells.length, 216);
  assert.equal(new Set(cells.map((c) => `${c.browser}|${c.way}|${c.slug}|${c.len}`)).size, 216);
  assert.equal(cells.filter((c) => c.browser === 'firefox-reg').length, 18);
  assert.equal(cells.filter((c) => c.browser === 'firefox' && isWasmWay(c.way)).length, 0);
});

const isWasmWay = (w) => w.startsWith('wasm');

test('assertBrowserForWay: no WASM in Playwright-Firefox outside the probe; firefox-reg WASM only', () => {
  for (const stage of ['table', 'mem', 'ab', 'wayab', 'preflight', 'screen']) {
    assert.throws(() => assertBrowserForWay('firefox', 'wasm', stage), /R8 Festlegung 9/);
    assert.throws(() => assertBrowserForWay('firefox', 'wasm-q8', stage), /docs\/MESSPROTOKOLL\.md/);
  }
  assert.doesNotThrow(() => assertBrowserForWay('firefox', 'wasm', 'probe'));
  assert.throws(() => assertBrowserForWay('firefox-reg', 'webgpu-f16', 'table'), /R8 Festlegung 9/);
  assert.doesNotThrow(() => assertBrowserForWay('firefox-reg', 'wasm', 'table'));
  assert.doesNotThrow(() => assertBrowserForWay('chromium', 'wasm', 'table'));
  assert.doesNotThrow(() => assertBrowserForWay('firefox', 'webgpu-q8', 'table'));
  assert.doesNotThrow(() => assertBrowserForWay('firefox', undefined, 'table'));
  assert.doesNotThrow(() => assertBrowserForWay('firefox-reg', undefined, 'wasm-probe'));
});

test('preflightCells: one cell per route, firefox f16 and firefox-reg wasm', () => {
  const cells = preflightCells({ browsers: ['firefox'], ways: ['webgpu-f16', 'wasm'] }, () => null);
  assert.deepEqual(cells.map((c) => [c.browser, c.way]), [['firefox', 'webgpu-f16'], ['firefox-reg', 'wasm']]);
  assert.equal(cells[0].slug, MODELS[0].slug);
  assert.equal(cells[0].len, '128');
  const both = preflightCells({ browsers: ['firefox', 'firefox-reg'], ways: ['webgpu-f16', 'wasm'] }, () => null);
  assert.equal(both.length, 2);
});

test('preflightCells: a rejected way is skipped; a route with no usable cell names its reasons', () => {
  const skip = preflightCells({ browsers: ['chromium'], ways: ['webgpu-f16', 'wasm'] }, (c) => (c.way === 'webgpu-f16' ? 'fehlt: x' : null));
  assert.deepEqual(skip.map((c) => [c.browser, c.way]), [['chromium', 'wasm']]);
  const none = preflightCells({ browsers: ['firefox'], ways: ['webgpu-f16', 'wasm'] }, () => 'fehlt: y');
  assert.deepEqual(none, [
    { browser: 'firefox', way: null, reasons: ['fehlt: y'] },
    { browser: 'firefox-reg', way: null, reasons: ['fehlt: y'] },
  ]);
});

test('isBenchProcess: executables, not command text', () => {
  assert.equal(isBenchProcess('/bin/zsh -c source ~/.zshrc; node bench/run-kbench.mjs table --ways wasm vite ms-playwright'), false);
  assert.equal(isBenchProcess('node bench/run-kbench.mjs table'), false);
  assert.equal(isBenchProcess('node /x/node_modules/.bin/vite --config bench/kbench/vite.kbench.config.ts'), true);
  assert.equal(isBenchProcess('/x/node_modules/.bin/vite'), true);
  assert.equal(isBenchProcess('/Users/x/Library/Caches/ms-playwright/chromium-1200/chrome-mac/Chromium.app/Contents/MacOS/Chromium --foo'), true);
});

test('automation failures: retry, then stop; a success in between resets', () => {
  const a = {};
  assert.equal(noteAutomationFailure(a, 'safari', 'x1'), 'retry');
  assert.equal(a.safari.fails, 1);
  assert.equal(noteAutomationFailure(a, 'safari', 'x2'), 'stop');
  assert.equal(a.safari.failed, 'x2');
  assert.equal(a.safari.last, 'x2');
  const b = {};
  assert.equal(noteAutomationFailure(b, 'safari', 'x1'), 'retry');
  noteAutomationSuccess(b, 'safari');
  assert.equal(b.safari.fails, 0);
  assert.equal(b.safari.last, undefined);
  assert.equal(noteAutomationFailure(b, 'safari', 'x3'), 'retry');
  assert.equal(b.safari.failed, undefined);
  noteAutomationSuccess(b, 'chromium'); // no entry: nothing happens
  assert.equal(b.chromium, undefined);
});

test('firefoxAppPath: env, own worktree, main worktree, shared default', () => {
  const root = '/r'; const main = '/m';
  const own = join(root, 'models/browsers/Firefox.app');
  const shared = join(main, 'models/browsers/Firefox.app');
  const at = (existing) => ({ env: {}, root, mainRoot: main, exists: (p) => existing.includes(p) });
  assert.equal(firefoxAppPath({ env: { KBENCH_FIREFOX_APP: '/x.app' }, root, mainRoot: main, exists: () => true }), '/x.app');
  assert.equal(firefoxAppPath(at([own, shared])), own);
  assert.equal(firefoxAppPath(at([shared])), shared);
  assert.equal(firefoxAppPath(at([])), shared);
});

test('kbench-night: parseNightArgs defaults, required flags, HH:MM', () => {
  const o = parseNightArgs(['start', '--run', '/r', '--tag', 'r5', '--ways', 'wasm']);
  assert.deepEqual(o, {
    mode: 'start', run: '/r', tag: 'r5', ways: 'wasm', browsers: 'chromium,safari,webkit,firefox',
    stop: null, at: null, maxLoad: null, log: '/tmp/kbench-night-r5.log', requeue: null,
  });
  const full = parseNightArgs(['run', '--run', '/r', '--tag', 'r5', '--ways', 'wasm', '--stop', '08:00', '--at', '22:30', '--max-load', '6', '--log', '/x.log']);
  assert.equal(full.stop, '08:00');
  assert.equal(full.at, '22:30');
  assert.equal(full.maxLoad, 6);
  assert.equal(full.log, '/x.log');
  assert.throws(() => parseNightArgs(['start', '--tag', 'r5', '--ways', 'wasm']), /--run is required/);
  assert.throws(() => parseNightArgs(['start', '--run', '/r', '--ways', 'wasm']), /--tag is required/);
  assert.throws(() => parseNightArgs(['start', '--run', '/r', '--tag', 'r5']), /--ways is required/);
  assert.throws(() => parseNightArgs(['start', '--run', '/r', '--tag', 'r5', '--ways', 'wasm', '--stop', '25:00']), /HH:MM/);
  assert.throws(() => parseNightArgs(['start', '--run', '/r', '--tag', 'r5', '--ways', 'wasm', '--at', '8am']), /HH:MM/);
  assert.throws(() => parseNightArgs(['start', '--run', '/r', '--tag', 'r5', '--ways', 'wasm', '--nope', '1']), /unknown flag/);
});

test('kbench-night: nextTime is today when still ahead, else tomorrow', () => {
  assert.equal(nextTime('08:00', new Date(2026, 9, 15, 7, 0)), new Date(2026, 9, 15, 8, 0).getTime());
  assert.equal(nextTime('08:00', new Date(2026, 9, 15, 9, 0)), new Date(2026, 9, 16, 8, 0).getTime());
});

test('kbench-night: classifyExit', () => {
  assert.equal(classifyExit(0), 'done');
  assert.equal(classifyExit(3), 'pause');
  assert.equal(classifyExit(6), 'failed');
  assert.equal(classifyExit(1), 'failed');
  assert.equal(classifyExit(null), 'failed');
});

test('kbench-night: nightStatus is ok only when every step is done', () => {
  assert.deepEqual(nightStatus([{ browser: 'chromium', outcome: 'done', code: 0 }, { browser: 'safari', outcome: 'done', code: 0 }]),
    { ok: true, line: 'end: ok' });
  const failed = nightStatus([{ browser: 'chromium', outcome: 'done', code: 0 }, { browser: 'safari', outcome: 'failed', code: 6 }]);
  assert.equal(failed.ok, false);
  assert.match(failed.line, /safari \(exit 6\)/);
  const stopped = nightStatus([{ browser: 'chromium', outcome: 'stopped', code: null }], '08:00');
  assert.equal(stopped.ok, false);
  assert.equal(stopped.line, 'end: STOPPED at 08:00 chromium');
  assert.equal(nightStatus([]).ok, false);
});

test('kbench-night: RUNNER_PATHS covers the runner files', () => {
  for (const p of ['bench/kbench', 'bench/run-kbench.mjs', 'bench/kbench-night.mjs', 'bench/metrics.ts', 'package.json']) {
    assert.ok(RUNNER_PATHS.includes(p), p);
  }
});

test('kbench-night run: refuses a start that is not from pid 1', { timeout: 30000 }, () => {
  const dir = mkdtempSync(join(tmpdir(), 'kbn-run-'));
  const r = spawnSync(process.execPath, [NIGHT, 'run', '--run', dir, '--tag', 't', '--ways', 'wasm', '--log', join(dir, 'log.txt')],
    { encoding: 'utf8', timeout: 25000 });
  assert.equal(r.status, 2, r.stderr);
  assert.match(`${r.stdout}${r.stderr}`, /not 1/);
});

function repoWith(files) {
  const dir = mkdtempSync(join(tmpdir(), 'kbn-repo-'));
  for (const [p, content] of Object.entries(files)) {
    mkdirSync(dirname(join(dir, p)), { recursive: true });
    writeFileSync(join(dir, p), content);
  }
  const git = (...a) => execFileSync('git', ['-C', dir, ...a], { encoding: 'utf8' });
  git('init', '-q');
  git('add', '-A');
  git('-c', 'user.name=test', '-c', 'user.email=test@example.invalid', 'commit', '-q', '-m', 'init');
  return dir;
}

test('kbench-night start: refuses a dirty run worktree, naming the file', () => {
  const dir = repoWith({ 'bench/kbench-night.mjs': '// night\n', 'package.json': '{}\n' });
  writeFileSync(join(dir, 'package.json'), '{"changed":true}\n');
  const r = spawnSync(process.execPath, [NIGHT, 'start', '--run', dir, '--tag', 't', '--ways', 'wasm', '--log', join(dir, 'log.txt')],
    { encoding: 'utf8' });
  assert.equal(r.status, 2);
  assert.match(`${r.stdout}${r.stderr}`, /package\.json/);
});

test('kbench-night start: refuses a run dir without bench/kbench-night.mjs', () => {
  const dir = repoWith({ 'package.json': '{}\n' });
  const r = spawnSync(process.execPath, [NIGHT, 'start', '--run', dir, '--tag', 't', '--ways', 'wasm', '--log', join(dir, 'log.txt')],
    { encoding: 'utf8' });
  assert.equal(r.status, 2);
  assert.match(`${r.stdout}${r.stderr}`, /predates the night script/);
});

test('preflightMissingFiles: names a missing dist, model folder or K28.8 inputs', () => {
  const slug = MODELS[0].slug;
  const has = (...paths) => (p) => paths.some((x) => p.endsWith(x));
  const all = has('dist/kleinhirn.js', `models/k28/${slug}`, 'k28.8/inputs-L128.json');
  assert.deepEqual(preflightMissingFiles('/w', slug, { exists: all }), []);
  const none = preflightMissingFiles('/w', slug, { exists: () => false });
  assert.equal(none.length, 2);
  assert.match(none[0], /npm run build/);
  assert.match(none[1], /link models\/k28/);
  const noInputs = preflightMissingFiles('/w', slug, { exists: has('dist/kleinhirn.js', `models/k28/${slug}`) });
  assert.deepEqual(noInputs.length, 1);
  assert.match(noInputs[0], /inputs-L128\.json/);
});

test('run-kbench keeps automation failures per process, never in state.json', () => {
  const src = readFileSync(resolve(dirname(fileURLToPath(import.meta.url)), '../bench/run-kbench.mjs'), 'utf8');
  assert.match(src, /delete state\.automation;/);
  assert.equal((src.match(/state\.automation/g) ?? []).length, 1);
});

test('kleinhirn-WASM threads: auto by default, an explicit count gets its own key', () => {
  assert.equal(khThreads({ threads: null }), 'auto');
  assert.equal(khThreads({}), 'auto');
  assert.equal(khThreads({ threads: 1 }), 1);
  assert.equal(threadKeySuffix('auto'), '');
  assert.equal(threadKeySuffix(null), '');
  assert.equal(threadKeySuffix(1), '|t1');
  assert.equal(threadKeySuffix(4), '|t4');
});

test('threadsMismatch: auto needs more than one thread, a count must match', () => {
  assert.equal(threadsMismatch('auto', 8), null);
  assert.match(threadsMismatch('auto', 1), /asked auto, ran with 1/);
  assert.match(threadsMismatch('auto', undefined), /reports none/);
  assert.equal(threadsMismatch(1, 1), null);
  assert.match(threadsMismatch(4, 8), /asked 4, ran with 8/);
});

test('retagKeys: moves only the named engine, ways and browsers; ORT and conflicts stay', () => {
  const slug = MODELS[0].slug;
  const runs = {
    [`r5-table|chromium|wasm|${slug}|128|kleinhirn`]: { a: 1 },
    [`r5-table|chromium|wasm|${slug}|128|ort`]: { a: 2 },
    [`r5-table|chromium|webgpu-f16|${slug}|128|kleinhirn`]: { a: 3 },
    [`r5-table|safari|wasm-q8|${slug}|real|words-rows|kleinhirn`]: { a: 4 },
    [`r5-table|firefox|wasm|${slug}|128|kleinhirn`]: { a: 5 },
    [`r5-mem|chromium|wasm|${slug}|128|kleinhirn`]: { a: 6 },
  };
  const { moves, conflicts } = retagKeys(runs, { from: 'r5', to: 'r5t1', engine: 'kleinhirn', ways: ['wasm', 'wasm-q8'], browsers: ['chromium', 'safari'] });
  assert.deepEqual(conflicts, []);
  assert.deepEqual(moves.map(([, t]) => t).sort(), [
    `r5t1-table|chromium|wasm|${slug}|128|kleinhirn`, `r5t1-table|safari|wasm-q8|${slug}|real|words-rows|kleinhirn`]);
  const taken = { ...runs, [`r5t1-table|chromium|wasm|${slug}|128|kleinhirn`]: {} };
  assert.equal(retagKeys(taken, { from: 'r5', to: 'r5t1', engine: 'kleinhirn', ways: ['wasm'] }).conflicts.length, 1);
});

// ---------------------------------------------------------------- Standardprofil (docs/MESSPROTOKOLL.md)

test('sampleSizes: the stage sample sizes of the standard profile for every combination (Messprotokoll, Standardprofil)', () => {
  // Literal n/warmup. Recorded from the function before it moved from run-kbench.mjs to runner-lib (checked there
  // for all 450 combinations of the old rules), so the move cannot change a sample size.
  const ab = (wasmChromium, wasmOther) => ({ chromium: wasmChromium, webkit: wasmOther, safari: wasmOther, firefox: wasmOther, 'firefox-reg': wasmOther });
  const wasm = {
    128: { screen: '20/3', mem: '10/2', control: '300/20', table: '50/5', ab: ab('50/5', '20/3') },
    512: { screen: '20/3', mem: '10/2', control: '300/20', table: '50/5', ab: ab('50/5', '20/3') },
    real: { screen: '40/3', mem: '40/2', control: '300/20', table: '200/5', ab: ab('50/5', '20/3') },
  };
  const webgpu = {
    128: { screen: '100/20', mem: '40/10', control: '300/20', table: '100/20', ab: ab('100/20', '100/20') },
    512: { screen: '100/20', mem: '40/10', control: '300/20', table: '100/20', ab: ab('100/20', '100/20') },
    real: { screen: '100/20', mem: '60/10', control: '300/20', table: '200/20', ab: ab('200/20', '200/20') },
  };
  const browsers = ['chromium', 'webkit', 'safari', 'firefox', 'firefox-reg'];
  for (const [cls, ways, table] of [['wasm', ['wasm', 'wasm-q8'], wasm], ['webgpu', ['webgpu-f16', 'webgpu-f32', 'webgpu-q8'], webgpu]]) {
    for (const way of ways) for (const len of ['128', '512', 'real']) {
      for (const kind of ['screen', 'mem', 'control', 'ab', 'table', 'probe']) for (const browser of browsers) {
        const want = kind === 'ab' ? table[len].ab[browser] : table[len][kind === 'probe' ? 'table' : kind];
        const got = sampleSizes(way, len, kind, browser);
        assert.equal(`${got.n}/${got.warmup}`, want, `${cls} ${way} ${len} ${kind} ${browser}`);
      }
    }
  }
  assert.deepEqual(sampleSizes('wasm', '128', 'ab'), { n: 50, warmup: 5 });
  assert.deepEqual(sampleSizes('webgpu-f16', 'real', 'ab'), { n: 200, warmup: 20 });
});

test('PROFILE: frozen, the standard values, the ORT sha of this worktree', () => {
  assert.ok(Object.isFrozen(PROFILE));
  assert.ok(Object.isFrozen(PROFILE.samples.table.wasm));
  assert.equal(PROFILE.khWasmThreads, 'auto');
  assert.equal(PROFILE.firefoxWasm, 'firefox-reg');
  assert.equal(PROFILE.crossOriginIsolated, true);
  assert.equal(PROFILE.ortBest.file, 'data/kbench/ort-best.json');
  assert.equal(PROFILE.ortBest.commit, 'f78f96b');
  assert.equal(ortBestFingerprint(JSON.parse(readFileSync(join(ROOT, PROFILE.ortBest.file), 'utf8'))), PROFILE.ortBest.fingerprint);
});

test('ortBestDeviation: null for the committed file, a message for a changed or missing file', () => {
  assert.equal(ortBestDeviation(ROOT), null);
  assert.match(ortBestDeviation(ROOT, { read: () => Buffer.from('{"changed":true}') }), /other ORT winners/);
  // a screen rewrites date and commit; with the same winners the file stays on the profile
  const doc = JSON.parse(readFileSync(join(ROOT, PROFILE.ortBest.file), 'utf8'));
  assert.equal(ortBestDeviation(ROOT, { read: () => Buffer.from(JSON.stringify({ ...doc, date: '2030-01-01', commit: 'abc' })) }), null);
  const k = Object.keys(doc.cells).find((x) => doc.cells[x].winner);
  const moved = { ...doc, cells: { ...doc.cells, [k]: { ...doc.cells[k], winner: { ...doc.cells[k].winner, capture: !doc.cells[k].winner.capture } } } };
  assert.match(ortBestDeviation(ROOT, { read: () => Buffer.from(JSON.stringify(moved)) }), /other ORT winners/);
  const missing = () => { throw Object.assign(new Error('ENOENT'), { code: 'ENOENT' }); };
  assert.match(ortBestDeviation(ROOT, { read: missing }), /missing/);
});

test('coiDeviation: no flag is fine; KBENCH_NO_COI=1 only with a nocoi tag', () => {
  assert.equal(coiDeviation({}, 'r5'), null);
  assert.equal(coiDeviation({ KBENCH_NO_COI: '1' }, 'r8nocoi'), null);
  assert.match(coiDeviation({ KBENCH_NO_COI: '1' }, 'r5'), /nocoi/);
  assert.equal(isolationRequired({}), true);
  assert.equal(isolationRequired({ KBENCH_NO_COI: '1' }), false);
});

test('requeueKeys: off-profile kleinhirn-WASM records move, on-profile ones stay', () => {
  const slug = MODELS[0].slug;
  const wasmCells = cellMatrix(parseFilters(['--browsers', 'chromium', '--ways', 'wasm', '--models', 'minilm', '--lengths', '128']));
  const key = `r5-table|chromium|wasm|${slug}|128|kleinhirn`;
  const dest = `r5a-table|chromium|wasm|${slug}|128|kleinhirn`;
  const off = { config: { threads: 1 }, isolated: true, medianMs: 1 };
  assert.deepEqual(requeueKeys({ [key]: off }, wasmCells, 'r5', 'r5a'), { moves: [[key, dest]], conflicts: [] });
  assert.deepEqual(requeueKeys({ [key]: { config: { threads: 8 }, isolated: true } }, wasmCells, 'r5', 'r5a').moves, []);
  assert.deepEqual(requeueKeys({ [key]: { config: { threads: 8 }, isolated: false } }, wasmCells, 'r5', 'r5a').moves, [[key, dest]]);
  assert.deepEqual(requeueKeys({ [key]: { ...off, error: 'x' } }, wasmCells, 'r5', 'r5a').moves, []);
  const orts = { [`r5-table|chromium|wasm|${slug}|128|ort`]: off };
  assert.deepEqual(requeueKeys(orts, wasmCells, 'r5', 'r5a').moves, []);
  // The tag r1 has no prefix, as in stageTable
  assert.deepEqual(requeueKeys({ [`table|chromium|wasm|${slug}|128|kleinhirn`]: off }, wasmCells, 'r1', 'r5a').moves,
    [[`table|chromium|wasm|${slug}|128|kleinhirn`, dest]]);
  // A second call on the moved result moves nothing
  const runs = { [key]: off };
  const { moves } = requeueKeys(runs, wasmCells, 'r5', 'r5a');
  const after = {};
  for (const [from, to] of moves) { after[to] = runs[from]; }
  assert.deepEqual(requeueKeys(after, wasmCells, 'r5', 'r5a').moves, []);
});

test('requeueKeys: a target that exists is a conflict and does not move', () => {
  const slug = MODELS[0].slug;
  const wasmCells = cellMatrix(parseFilters(['--browsers', 'chromium', '--ways', 'wasm', '--models', 'minilm', '--lengths', '128']));
  const key = `r5-table|chromium|wasm|${slug}|128|kleinhirn`;
  const dest = `r5a-table|chromium|wasm|${slug}|128|kleinhirn`;
  const r = requeueKeys({ [key]: { config: { threads: 1 } }, [dest]: { config: { threads: 8 } } }, wasmCells, 'r5', 'r5a');
  assert.deepEqual(r, { moves: [], conflicts: [dest] });
});

test('requeueKeys: routed cells use firefox-reg; webgpu cells are never moved', () => {
  const slug = MODELS[0].slug;
  const off = { config: { threads: 1 }, isolated: true };
  const fx = cellMatrix(parseFilters(['--browsers', 'firefox', '--ways', 'wasm', '--models', 'minilm', '--lengths', '128']));
  const key = `r5-table|firefox-reg|wasm|${slug}|128|kleinhirn`;
  assert.deepEqual(requeueKeys({ [key]: off }, fx, 'r5', 'r5a').moves, [[key, `r5a-table|firefox-reg|wasm|${slug}|128|kleinhirn`]]);
  const both = cellMatrix(parseFilters(['--browsers', 'chromium', '--ways', 'f16,wasm', '--models', 'minilm', '--lengths', '128']));
  const gpu = `r5-table|chromium|webgpu-f16|${slug}|128|kleinhirn`;
  assert.deepEqual(requeueKeys({ [gpu]: off }, both, 'r5', 'r5a').moves, []);
});

test('kbench-night: parseNightArgs reads --requeue', () => {
  assert.equal(parseNightArgs(['start', '--run', '/r', '--tag', 'r5a', '--ways', 'wasm', '--requeue', 'r5']).requeue, 'r5');
  assert.equal(parseNightArgs(['start', '--run', '/r', '--tag', 'r5a', '--ways', 'wasm']).requeue, null);
});
