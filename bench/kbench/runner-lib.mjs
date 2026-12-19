// R1 runner library (docs/R1_WORKORDER.md): constants, the cell matrix, the bucket rule, the
// table summary, and the process helpers shared by bench/run-kbench.mjs (load rule, foreign
// process check, Vite with isolation, runs.tsv, browser drivers). The pure parts have unit
// tests (tests/kbench.test.mjs). bench/run-k28-8.mjs stays untouched; its helpers are copied.

import { chromium, firefox, webkit } from '@playwright/test';
import { execFileSync, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
  appendFileSync, existsSync, mkdtempSync, readFileSync, renameSync, rmSync, statSync, writeFileSync,
} from 'node:fs';
import { createServer as createHttpServer } from 'node:http';
import { createConnection, createServer } from 'node:net';
import { loadavg, tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';

export const ROOT = resolve(fileURLToPath(new URL('../..', import.meta.url)));
export const RUNS = join(ROOT, 'data/hillclimb/runs.tsv');
export const RESULTS = join(ROOT, 'bench/results');
export const STATE_FILE = join(ROOT, 'data/kbench/state.json');
// The worktree Vite serves and builds from: ROOT, or ../kleinhirn-official for the stage official
// (committed code only). Results, state and runs.tsv stay under ROOT.
let serveRoot = ROOT;
export const serveFrom = (dir) => { serveRoot = dir; };
export const servedRoot = () => serveRoot;
export const VITE_CONFIG = 'bench/kbench/vite.kbench.config.ts';
// KBENCH_MAX_LOAD: only for the memory pass, whose footprint does not depend on CPU load.
export const MAX_LOAD = Number(process.env.KBENCH_MAX_LOAD ?? 4);
export const LOAD_WAIT_MS = 30 * 60000;

export const MODELS = [
  { slug: 'sentence-transformers__all-MiniLM-L6-v2', short: 'MiniLM', family: 'bert', task: 'embeddings', normalized: true },
  { slug: 'cardiffnlp__twitter-roberta-base-sentiment-latest', short: 'RoBERTa-base', family: 'roberta', task: 'sequence-classification' },
  { slug: 'cross-encoder__mmarco-mMiniLMv2-L12-H384-v1', short: 'mMiniLM', family: 'xlm-roberta', task: 'reranking' },
  { slug: 'distilbert__distilbert-base-uncased-finetuned-sst-2-english', short: 'DistilBERT', family: 'distilbert', task: 'sequence-classification' },
  { slug: 'protectai__deberta-v3-base-prompt-injection-v2', short: 'DeBERTa-v3-base', family: 'deberta-v2', task: 'sequence-classification' },
  { slug: 'ibm-granite__granite-embedding-small-english-r2', short: 'granite', family: 'modernbert', task: 'embeddings' },
];
export const BROWSERS = ['chromium', 'webkit', 'firefox', 'safari'];
// firefox-reg (R8 Festlegung 9): a regular Firefox without a debugger connection, WASM cells only.
// It also gets the WASM cells of firefox automatically (browserFor), so a firefox WASM filter runs there.
export const EXTRA_BROWSERS = ['firefox-reg'];
// Default ways of the table (R1 to R8). The R5 q8 ways run only when named (--ways q8 or wasm-q8).
export const WAYS = ['webgpu-f16', 'webgpu-f32', 'wasm'];
// R5 (docs/R5_WORKORDER.md Festlegung 11): int8 weights. webgpu-q8 with f16 activations,
// webgpu-q8f32 with f32 activations, wasm-q8 on the WASM plan. webgpu-q8 is the library default: the int8
// matrices decoded once at load (webgpuQ8 'decode', since the R5 close). webgpu-q8dec: the same, explicit.
// webgpu-q8int8: the int8 matrices stay on the GPU and the q8 kernels decode them per call (webgpuQ8 'int8').
export const Q8_WAYS = ['webgpu-q8', 'webgpu-q8f32', 'wasm-q8', 'webgpu-q8dec', 'webgpu-q8int8'];
export const ALL_WAYS = [...WAYS, ...Q8_WAYS];
export const isWasm = (way) => way.startsWith('wasm');
export const isQ8 = (way) => way.includes('q8');
// Command-line way names (f16, q8, wasm, wasm-q8) to the full names (webgpu-f16, webgpu-q8, wasm, wasm-q8).
export const fullWay = (w) => (isWasm(w) ? w : `webgpu-${w.replace('webgpu-', '')}`);
// The q8 WebGPU ways have no ORT q8 opponent: their ORT cell is the ORT cell of the f16 resp. f32 way.
export const ORT_OPPONENT = { 'webgpu-q8': 'webgpu-f16', 'webgpu-q8f32': 'webgpu-f32', 'webgpu-q8dec': 'webgpu-f16', 'webgpu-q8int8': 'webgpu-f16' };
export const LENGTHS = ['128', '512', 'real'];
export const BUCKETS = [128, 512];
export const ENGINES = ['kleinhirn', 'ort'];

function deepFreeze(o) {
  for (const v of Object.values(o)) if (v && typeof v === 'object') deepFreeze(v);
  return Object.freeze(o);
}

// Messprotokoll, Standardprofil (docs/MESSPROTOKOLL.md): the settings of the R8 table (FINDINGS §58, §61;
// engine 0d5caf8, ORT screen f78f96b), the best complete run. Every stage uses them unless a flag names a
// deviation, and a deviation lands in the state key (threads) or the tag (no isolation).
export const PROFILE = deepFreeze({
  khWasmThreads: 'auto',
  firefoxWasm: 'firefox-reg',
  crossOriginIsolated: true,
  // fingerprint: ortBestFingerprint of the file, over the winners only (a screen rewrites date and commit every time)
  ortBest: { file: 'data/kbench/ort-best.json', fingerprint: '196a41d414136bef185dc125ac97b49839f552eee62fdfba465e65b9fe098413', commit: 'f78f96b' },
  // Sample sizes per stage kind (n and warmup). An n object picks by length: real or short (L128, L512).
  samples: {
    screen: { wasm: { n: { real: 40, short: 20 }, warmup: 3 }, webgpu: { n: 100, warmup: 20 } },
    mem: { wasm: { n: { real: 40, short: 10 }, warmup: 2 }, webgpu: { n: { real: 60, short: 40 }, warmup: 10 } },
    control: { n: 300, warmup: 20 },
    // R8 step (Festlegung 1): Chromium n = 50, WebKit and the others n = 20, full length only
    ab: { wasmChromium: { n: 50, warmup: 5 }, wasmOther: { n: 20, warmup: 3 } },
    table: { wasm: { n: { real: 200, short: 50 }, warmup: 5 }, webgpu: { n: { real: 200, short: 100 }, warmup: 20 } },
  },
});

export const modelOf = (slug) => MODELS.find((m) => m.slug === slug);

// ---------------------------------------------------------------- pure helpers

// Smallest bucket that holds `length` tokens (Festlegung 1; same rule in bench/kbench/engine.ts).
export function bucketFor(length, buckets = BUCKETS) {
  const hit = [...buckets].sort((a, b) => a - b).find((b) => length <= b);
  if (hit === undefined) throw new Error(`length ${length} exceeds the largest bucket`);
  return hit;
}

// Block size from the timer step (Festlegung 5).
export const blockForTimerStep = (stepMs) => (stepMs > 0.1 ? 10 : 1);

// Filter values from the command line: comma lists; a missing filter keeps everything.
export function pick(all, value, label) {
  if (!value) return all;
  const want = value.split(',');
  for (const w of want) if (!all.includes(w)) throw new Error(`${label}: ${w} is none of ${all.join(', ')}`);
  return all.filter((a) => want.includes(a));
}

export function parseFilters(args) {
  const val = (k) => (args.includes(k) ? args[args.indexOf(k) + 1] : null);
  const models = val('--models');
  const slugs = MODELS.map((m) => m.slug);
  const shorts = Object.fromEntries(MODELS.map((m) => [m.short.toLowerCase(), m.slug]));
  const wanted = models ? models.split(',').map((m) => shorts[m.toLowerCase()] ?? m) : null;
  return {
    browsers: val('--browsers') ? pick([...BROWSERS, ...EXTRA_BROWSERS], val('--browsers'), 'browsers') : BROWSERS,
    ways: val('--ways')
      ? pick(ALL_WAYS, val('--ways').split(',').map(fullWay).join(','), 'ways')
      : WAYS,
    models: wanted ? pick(slugs, wanted.join(','), 'models') : slugs,
    lengths: pick(LENGTHS, val('--lengths'), 'lengths'),
    engines: pick(ENGINES, val('--engines'), 'engines'),
  };
}

// R8 Festlegung 9 (FINDINGS §58): WASM in Firefox runs in the regular Firefox; Playwright-Firefox
// compiles WASM with the baseline tier only. Implements PROFILE.firefoxWasm (Messprotokoll, Standardprofil).
export const browserFor = (browser, way) => (browser === 'firefox' && isWasm(way) ? 'firefox-reg' : browser);

// R8 Festlegung 9 (docs/MESSPROTOKOLL.md): no WASM cell runs in Playwright-Firefox, except in the R1
// capability probe, and firefox-reg runs WASM only. Env pages have no way and always pass.
export function assertBrowserForWay(browser, way, stage) {
  if (!way) return;
  if (browser === 'firefox' && isWasm(way) && stage !== 'probe') {
    throw new Error(`${way} in Playwright-Firefox (stage ${stage}): WASM runs in firefox-reg (R8 Festlegung 9, docs/MESSPROTOKOLL.md)`);
  }
  if (browser === 'firefox-reg' && !isWasm(way)) {
    throw new Error(`${way} in firefox-reg: firefox-reg runs WASM ways only (R8 Festlegung 9, docs/MESSPROTOKOLL.md)`);
  }
}

// Table cells in run order: browser, way, then model and length (Phase 2). Within one requested
// browser its own cells come first, then the routed ones (browserFor). A cell asked for twice appears once.
export function cellMatrix({ browsers, ways, models, lengths }) {
  const cells = [];
  const seen = new Set();
  const allowed = (b, w) => ways.includes(w) && (!EXTRA_BROWSERS.includes(b) || isWasm(w));
  for (const browser of [...BROWSERS, ...EXTRA_BROWSERS].filter((b) => browsers.includes(b))) {
    const wanted = ALL_WAYS.filter((w) => allowed(browser, w));
    const own = wanted.filter((w) => browserFor(browser, w) === browser);
    const routed = wanted.filter((w) => browserFor(browser, w) !== browser);
    for (const way of [...own, ...routed]) {
      for (const slug of models) for (const len of LENGTHS.filter((l) => lengths.includes(l))) {
        const cell = { browser: browserFor(browser, way), way, slug, len };
        if (seen.has(cellKey(cell))) continue;
        seen.add(cellKey(cell));
        cells.push(cell);
      }
    }
  }
  return cells;
}

// One preflight cell per browser route (Playwright-Firefox and firefox-reg count as two routes), in
// first-seen order. Per route: the first cell that `missing` accepts (null reason), or a route with way
// null and the reasons of its cells. Model MiniLM at L128, the shortest check.
export function preflightCells(f, missing) {
  const routes = new Map();
  for (const b of f.browsers) {
    for (const way of f.ways) {
      if (EXTRA_BROWSERS.includes(b) && !isWasm(way)) continue;
      const cell = { browser: browserFor(b, way), way, slug: MODELS[0].slug, len: '128' };
      if (!routes.has(cell.browser)) routes.set(cell.browser, []);
      routes.get(cell.browser).push(cell);
    }
  }
  return [...routes].map(([browser, cells]) => {
    const reasons = [];
    for (const c of cells) {
      const why = missing(c);
      if (!why) return c;
      reasons.push(why);
    }
    return { browser, way: null, reasons };
  });
}

// Files the kbench page needs from the served worktree, as messages for what is missing: the built
// bundle, the model folder and the K28.8 inputs (models/ is shared per symlink; a fresh worktree lacks
// both until linked and built). `exists` is injectable for tests.
export function preflightMissingFiles(root, slug, { exists = existsSync } = {}) {
  const out = [];
  if (!exists(join(root, 'dist/kleinhirn.js'))) out.push(`no dist/kleinhirn.js in ${root}: run npm run build there`);
  const model = join(root, 'models/k28', slug);
  if (!exists(model)) out.push(`no ${model}: link models/k28 into this worktree (ln -s ../kleinhirn-k28/models/k28 models/k28)`);
  else if (!exists(join(model, 'k28.8/inputs-L128.json'))) out.push(`no ${join(model, 'k28.8/inputs-L128.json')}: K28.8 inputs missing`);
  return out;
}

// Pids of running Safari apps (pgrep -x Safari), empty when none.
export function safariPids() {
  try { return sh('pgrep', ['-x', 'Safari']).split('\n').filter(Boolean).map(Number); } catch { return []; }
}

// kleinhirn-WASM threads of the table, mem and preflight stages: auto (all cores, at most 8) unless
// --threads names a count. The R5 table ran 14. to 16.10. without --threads and so with one thread, while
// R8 measured with auto and ORT runs with all cores; those cells were not comparable.
export const khThreads = (f) => f.threads ?? PROFILE.khWasmThreads;

// State key suffix: none for auto, |t<n> for an explicit count, so a one-thread cell never stands in
// for the standard one.
export const threadKeySuffix = (threads) => (threads === undefined || threads === null || threads === 'auto' ? '' : `|t${threads}`);

// Why the threads a kleinhirn-WASM run reports differ from the ones asked, or null. auto must give more
// than one thread (one means no cross-origin isolation or a wrong option); a count must match exactly.
export function threadsMismatch(asked, used) {
  if (typeof used !== 'number') return `asked ${asked}, the run reports ${used ?? 'none'}`;
  if (asked === 'auto') return used > 1 ? null : `asked auto, ran with ${used}`;
  return used === Number(asked) ? null : `asked ${asked}, ran with ${used}`;
}

// sha256 over the ORT winners of ort-best.json (cell key, graph, build, capture, dynamic, threads), sorted by key.
export function ortBestFingerprint(doc) {
  const rows = Object.keys(doc?.cells ?? {}).sort().map((k) => {
    const w = doc.cells[k]?.winner;
    return [k, w ? [w.graph ?? null, w.build ?? null, w.capture === true, w.dynamic === true, w.threads ?? null] : null];
  });
  return createHash('sha256').update(JSON.stringify(rows)).digest('hex');
}

// Messprotokoll, Standardprofil: data/kbench/ort-best.json must hold the ORT winners of the standard profile.
// A screen that picks other winners stops the table stages until a commit updates PROFILE.ortBest.
export function ortBestDeviation(root, { read = (p) => readFileSync(p) } = {}) {
  let doc;
  try { doc = JSON.parse(read(join(root, PROFILE.ortBest.file))); } catch (e) {
    return `${PROFILE.ortBest.file} ${e.code === 'ENOENT' ? 'missing' : 'unreadable'}: the standard profile needs the R8 screen setting (f78f96b)`;
  }
  if (ortBestFingerprint(doc) === PROFILE.ortBest.fingerprint) return null;
  return 'data/kbench/ort-best.json has other ORT winners than the standard profile (R8 screen f78f96b): take them over by updating PROFILE.ortBest.fingerprint in a commit';
}

// Messprotokoll, Standardprofil: isolation is the standard. KBENCH_NO_COI=1 is the one deviation, and it needs a
// tag with 'nocoi' (R8 used r8nocoi), so its numbers cannot pass for the standard table. null when allowed or unset.
export function coiDeviation(env, tag) {
  if (env.KBENCH_NO_COI !== '1' || String(tag).includes('nocoi')) return null;
  return `KBENCH_NO_COI=1 with tag ${tag}: the standard profile needs cross-origin isolation; the no-isolation deviation needs a tag with nocoi (Messprotokoll, Standardprofil)`;
}

export const isolationRequired = (env) => env.KBENCH_NO_COI !== '1';

// Messprotokoll, Standardprofil: kleinhirn-WASM records off the profile (threads other than PROFILE.khWasmThreads,
// or not cross-origin isolated) move from tag <tag> to tag <to>. Records on the profile stay, so a second call
// moves nothing. A target that exists is a conflict and that record does not move. Does not mutate.
export function requeueKeys(runs, cells, tag, to) {
  const key = (t, c) => `${t === 'r1' ? '' : `${t}-`}table|${cellKey(c)}|kleinhirn`;
  const moves = [];
  const conflicts = [];
  for (const c of cells) {
    if (!isWasm(c.way)) continue;
    const from = key(tag, c);
    const rec = runs[from];
    if (!rec || rec.error) continue;
    const off = threadsMismatch(PROFILE.khWasmThreads, rec.config?.threads) !== null || rec.isolated === false;
    if (!off) continue;
    const dest = key(to, c);
    if (runs[dest]) conflicts.push(dest);
    else moves.push([from, dest]);
  }
  return { moves, conflicts };
}

// Automation failures per browser (an object of this process, never persisted): the first failure is retried, the second in a
// row stops ('stop'). A success clears the count, so two failures count only in a row.
export function noteAutomationFailure(automation, browser, message) {
  const a = (automation[browser] ??= { fails: 0 });
  a.fails += 1;
  a.last = message;
  if (a.fails >= 2) { a.failed = message; return 'stop'; }
  return 'retry';
}

export function noteAutomationSuccess(automation, browser) {
  const a = automation[browser];
  if (!a) return;
  a.fails = 0;
  delete a.last;
}

// Engine order within a cell alternates with the cell index (Festlegung 4).
export const engineOrder = (index) => (index % 2 === 0 ? ['kleinhirn', 'ort'] : ['ort', 'kleinhirn']);

// R4: a rows or progressive cell has its own key, so it does not overwrite the full cell.
export const cellKey = (c) => `${c.browser}|${c.way}|${c.slug}|${c.len}${c.words ? `|words-${c.words}` : ''}`;

export function median(xs) {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

// Why an engine has no run in a cell, or null when it can run. `probe` is the entry of
// bench/results/r1-probe.json for the browser (null when not probed).
export function missingReason(browser, way, engine, probe) {
  if (!probe) return 'fehlt: Browser nicht geprobt';
  if (probe.automationError) return `fehlt: Automatisierung (${probe.automationError})`;
  if (!isWasm(way)) {
    if (!probe.env?.webgpu) return 'fehlt: kein WebGPU';
    if (way === 'webgpu-f16' && !probe.env?.adapter?.shaderF16) return 'fehlt: kein shader-f16';
  }
  const cap = probe.capability?.[engine === 'kleinhirn' ? 'kleinhirn' : 'ort']?.[way];
  if (cap && cap.startable === false) return `fehlt: ${engine === 'kleinhirn' ? 'kleinhirn' : 'ORT'} startet nicht (${String(cap.error ?? '').slice(0, 160)})`;
  return null;
}

export function gzipBytes(file) {
  return existsSync(file) ? gzipSync(readFileSync(file), { level: 9 }).byteLength : null;
}

// gzip -9 of the engine files a run loaded (paths as the page reports them).
export function engineGzip(root, engine, files) {
  if (engine === 'kleinhirn') return { bytes: gzipBytes(join(root, 'dist/kleinhirn.js')), files: ['dist/kleinhirn.js'] };
  if (engine === 'kleinhirn-ref') return { bytes: gzipBytes(join(root, 'dist-ref/kleinhirn.js')), files: ['dist-ref/kleinhirn.js'] };
  const used = [];
  let bytes = 0;
  for (const f of files ?? []) {
    const p = join(root, f.replace(/^\//, '').split('?')[0]);
    const g = gzipBytes(p);
    if (g !== null) { bytes += g; used.push(f); }
  }
  return { bytes: used.length ? bytes : null, files: used };
}

// Output rows (base64 float32) against the K28.8 CPU f32 reference of the full-length inputs
// (models/k28/<slug>/k28.8/cpu-f32-L<L>.bin, rows indexed by input number).
// logits: reference top-2 gap below which a bench row is a tie (R5, same zone as the reranking pairs)
export const TIE = 0.1;

export function compareToReference(outputs, refBuf, firstInput, width, task) {
  const raw = Buffer.from(outputs.base64, 'base64'); // pooled buffer: respect byteOffset
  const got = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
  const ref = new Float32Array(refBuf.buffer.slice(refBuf.byteOffset, refBuf.byteOffset + refBuf.byteLength));
  const w = outputs.width;
  if (w !== width) throw new Error(`output width ${w} != reference width ${width}`);
  // R5 (Noa, 13.10.): rows whose reference top-2 logits lie closer than TIE are no decision for the
  // q8 verdict (argmaxAgreementDecisive); they are counted in tieRows and tieFlips.
  let maxAbs = 0; let same = 0; let minCos = 1; let decisive = 0; let decisiveSame = 0; let tieFlips = 0;
  for (let r = 0; r < outputs.rows; r += 1) {
    const a = got.subarray(r * w, (r + 1) * w);
    const b = ref.subarray((firstInput + r) * w, (firstInput + r + 1) * w);
    let dot = 0; let na = 0; let nb = 0; let ia = 0; let ib = 0;
    for (let k = 0; k < w; k += 1) {
      maxAbs = Math.max(maxAbs, Math.abs(a[k] - b[k]));
      dot += a[k] * b[k]; na += a[k] * a[k]; nb += b[k] * b[k];
      if (a[k] > a[ia]) ia = k;
      if (b[k] > b[ib]) ib = k;
    }
    if (ia === ib) same += 1;
    let second = -Infinity;
    for (let k = 0; k < w; k += 1) if (k !== ib && b[k] > second) second = b[k];
    if (b[ib] - second >= TIE) { decisive += 1; if (ia === ib) decisiveSame += 1; } else if (ia !== ib) tieFlips += 1;
    minCos = Math.min(minCos, dot / Math.sqrt(na * nb));
  }
  return { rows: outputs.rows, maxAbsDiff: maxAbs,
    ...(task === 'sequence-classification' ? { argmaxAgreement: same / outputs.rows,
      argmaxAgreementDecisive: decisive ? decisiveSame / decisive : 1, tieRows: outputs.rows - decisive, tieFlips } : {}),
    ...(task === 'embeddings' ? { minCosine: minCos } : {}) };
}

// Parity rule for kleinhirn (Festlegung 6). f32: the K28 gate (argmax and best passage 100 %,
// embedding cosine >= 0.9999). f16: the largest deviation within 3 x delta_sim of the f16
// simulation (FINDINGS §42, bench/results/k28-f16-sim/<slug>.json), decisions at least 99.5 %
// (the "not close" rate of K28.S3), embedding cosine >= 0.9999. `acc` is the page's golden
// accuracy, `vsRef` the optional comparison against the CPU f32 reference. The simulation delta of
// an embedding model with an L2-normalizing head (MiniLM) is measured on the normalized vector, the
// page compares the vector before the norm, so there the absolute bound does not apply and the
// cosine decides.
// R5 q8 ways (Festlegung 11, Entscheidung 2): decisions at least 99.5 %, embedding cosine >= 0.999,
// and the 3 x delta_sim bound with delta_sim of the int8 simulation (q8SimDelta, the caller passes it).
export function parityVerdict(way, task, acc, vsRef, deltaSim, normalized = false) {
  const reasons = [];
  const f16 = way === 'webgpu-f16';
  const q8 = isQ8(way);
  const decision = acc.argmaxAgreement ?? acc.bestPassageAgreement;
  const need = f16 || q8 ? 0.995 : 1;
  const cosMin = q8 ? 0.999 : 0.9999;
  if (acc.finite === false) reasons.push('nicht endlich');
  if (typeof decision === 'number' && decision < need) reasons.push(`Entscheidung ${decision} < ${need}`);
  if (task === 'embeddings' && acc.minCosine < cosMin) reasons.push(`Kosinus ${acc.minCosine} < ${cosMin}`);
  const diff = acc.maxAbsLogitDiff ?? acc.maxAbsDiff;
  const absBound = (f16 || q8) && deltaSim && !normalized;
  if (absBound && typeof diff === 'number' && diff > 3 * deltaSim) reasons.push(`Abweichung ${diff} > 3 x ${deltaSim}`);
  if (vsRef) {
    if (absBound && vsRef.maxAbsDiff > 3 * deltaSim) reasons.push(`Abweichung gegen CPU f32 ${vsRef.maxAbsDiff} > 3 x ${deltaSim}`);
    const agree = q8 && typeof vsRef.argmaxAgreementDecisive === 'number' ? vsRef.argmaxAgreementDecisive : vsRef.argmaxAgreement;
    if (typeof agree === 'number' && agree < need) reasons.push(`Argmax gegen CPU f32 ${agree}`);
    if (typeof vsRef.minCosine === 'number' && vsRef.minCosine < cosMin) reasons.push(`Kosinus gegen CPU f32 ${vsRef.minCosine}`);
  }
  return { pass: reasons.length === 0, reasons };
}

// R5: delta_sim of the int8 simulation for a q8 way (f16 activations for webgpu-q8, webgpu-q8dec and webgpu-q8int8, f32 for the
// others), bench/results/r5-int8-sim/<slug>-<act>-g32-s16.json. null when the file is missing.
export function q8SimDelta(slug, way) {
  const act = ['webgpu-q8', 'webgpu-q8dec', 'webgpu-q8int8'].includes(way) ? 'f16' : 'f32';
  return readJson(join(RESULTS, 'r5-int8-sim', `${slug}-${act}-g32-s16.json`), {}).delta_sim ?? null;
}

// Geometric mean of the ratios new / ref minus 1 (the R8 step value, docs/R8_WORKORDER.md Festlegung 3).
export const geoChange = (rows) => Math.exp(rows.reduce((s, r) => s + Math.log(r.newMs / r.refMs), 0) / rows.length) - 1;

const fmt = (v, d = 2) => (typeof v === 'number' && Number.isFinite(v) ? v.toFixed(d).replace('.', ',') : '');

// Standard sample size of the table (Festlegung 4); cells below it are marked as shorter samples.
export const standardN = (way, len) => (len === 'real' ? 200 : isWasm(way) ? 50 : 100);

// Sample size and warmup of a stage cell (Messprotokoll, Probenumfang; the numbers are PROFILE.samples).
export function sampleSizes(way, len, kind, browser = 'chromium') {
  const S = PROFILE.samples;
  const wasm = isWasm(way);
  const real = len === 'real';
  const size = (s) => ({ n: typeof s.n === 'number' ? s.n : s.n[real ? 'real' : 'short'], warmup: s.warmup });
  if (kind === 'screen') return size(wasm ? S.screen.wasm : S.screen.webgpu);
  if (kind === 'mem') return size(wasm ? S.mem.wasm : S.mem.webgpu);
  if (kind === 'control') return size(S.control);
  if (kind === 'ab' && wasm) return size(browser === 'chromium' ? S.ab.wasmChromium : S.ab.wasmOther);
  return size(wasm ? S.table.wasm : S.table.webgpu);
}

// One table cell of an engine from its run record, or the missing reason.
export function cellEntry(run, missing) {
  if (missing) return { status: missing };
  if (!run) return { status: 'fehlt: nicht gelaufen' };
  if (run.error) return { status: `fehlt: ${run.error.slice(0, 200)}` };
  return {
    status: 'ok', medianMs: run.medianMs, p95Ms: run.p95Ms, downloadMb: run.downloadMb ?? null,
    peakMemMib: run.peakMemMib ?? null, memNote: run.memNote ?? null, engineGzipB: run.engineGzipB ?? null,
    parity: run.parity ?? null, block: run.block ?? 1, n: run.n ?? null, config: run.config ?? null, runId: run.runId, file: run.file ?? null,
  };
}

// Table from the run records. `get(cell, engine)` returns the table run of an engine (or
// undefined), `mem(cell, engine)` the memory pass record, `miss(cell, engine)` the reason.
export function summarizeTable(cells, get, mem, miss) {
  return cells.map((c) => {
    const row = { ...c, short: modelOf(c.slug)?.short };
    for (const engine of ENGINES) {
      const m = miss(c, engine);
      const run = get(c, engine);
      const memRun = mem(c, engine);
      row[engine] = cellEntry(run ? { ...run, ...(memRun ? { peakMemMib: memRun.peakMemMib, memNote: memRun.memNote } : {}) } : run, m);
      if (row[engine].status === 'ok' && !memRun && !row[engine].memNote) row[engine].memNote = 'nicht gemessen';
      row[engine].shortSample = row[engine].status === 'ok' && typeof row[engine].n === 'number' && row[engine].n < standardN(c.way, c.len);
    }
    const k = row.kleinhirn; const o = row.ort;
    row.factor = k.status === 'ok' && o.status === 'ok' ? o.medianMs / k.medianMs : null;
    return row;
  });
}

const waysLabel = {
  'webgpu-f16': 'WebGPU f16', 'webgpu-f32': 'WebGPU f32', wasm: 'WASM',
  'webgpu-q8': 'WebGPU q8', 'webgpu-q8f32': 'WebGPU q8, f32 Aktivierungen', 'wasm-q8': 'WASM q8',
  'webgpu-q8dec': 'WebGPU q8, beim Laden dekodiert', 'webgpu-q8int8': 'WebGPU q8, int8 im Kernel',
};
const lenLabel = { 128: 'L128 voll', 512: 'L512 voll', real: 'echte Länge' };

function cellText(e, withMem) {
  if (e.status !== 'ok') return [e.status.replace(/\|/g, '/'), '', '', ''];
  return [
    `${fmt(e.medianMs)}${e.block > 1 ? '*' : ''}${e.shortSample ? '†' : ''}`, fmt(e.p95Ms),
    typeof e.downloadMb === 'number' ? fmt(e.downloadMb, 1) : '',
    withMem ? (typeof e.peakMemMib === 'number' ? fmt(e.peakMemMib, 0) : (e.memNote ?? '')) : '',
  ];
}

// r1-table.md: per browser and way one table, one row per model and length.
export function renderMarkdown(table, meta) {
  const out = [];
  out.push('# R1 kleinhirn-Bench: Tabelle', '');
  out.push(`Stand ${meta.date}, Commit ${meta.commit}, Screening-Qualität (ein Lauf je Zelle und Engine, nicht offiziell). Quelle: \`bench/results/r1-table.json\`, erzeugt von \`node bench/run-kbench.mjs summary\`.`, '');
  out.push('Median und p95 in ms je Aufruf, Download in MB, Speicher-Spitze in MiB (Chromium, Methode von `run-official.mjs`), Faktor ORT durch kleinhirn. Ein Stern am Median: Blockmessung (10 Aufrufe je Messwert, Festlegung 5), der p95 ist dort ein p95 über Blockmittel. Ein Kreuz (†): kürzere Stichprobe als die Norm (Firefox-WASM, n = 10 bei voller Länge und 50 echte Fälle statt 50 und 200). Parität kleinhirn: ok oder der Grund.', '');
  out.push(`Engine gzip -9: kleinhirn ${meta.gzip?.kleinhirn ?? '?'} B (\`dist/kleinhirn.js\`); ORT Web ${meta.gzip?.ort ?? '?'} B (JS und Wasm des Builds, im Mittel der Gewinner-Builds).`, '');
  const byBrowser = new Map();
  for (const r of table) {
    const k = `${r.browser}|${r.way}`;
    if (!byBrowser.has(k)) byBrowser.set(k, []);
    byBrowser.get(k).push(r);
  }
  let lastBrowser = null;
  for (const [k, rows] of byBrowser) {
    const [browser, way] = k.split('|');
    if (browser !== lastBrowser) { out.push(`## ${browser}`, ''); lastBrowser = browser; }
    out.push(`### ${browser}, ${waysLabel[way]}`, '');
    if (ORT_OPPONENT[way]) out.push(`ORT-Gegner: die ORT-Zellen von ${waysLabel[ORT_OPPONENT[way]]} (kein ORT-q8 für WebGPU). Parität kleinhirn: Entscheidungen mindestens 99,5 %, Kosinus 0,999, Abweichung höchstens 3 x delta_sim.`, '');
    else if (isQ8(way)) out.push('ORT-Gegner: ORT-Web wasm mit dem int8-Graph (`*-q8.onnx`, `quantize_dynamic`, per Kanal). Parität kleinhirn wie oben; ORT-Zellen ohne Urteil, nur Entscheidungen und Kosinus.', '');
    out.push('| Modell | Länge | kleinhirn Median | p95 | MB | MiB | ORT Median | p95 | MB | MiB | Faktor | Parität kleinhirn | ORT-Einstellung |');
    out.push('|---|---|---|---|---|---|---|---|---|---|---|---|---|');
    for (const r of rows) {
      const kc = cellText(r.kleinhirn, true); const oc = cellText(r.ort, true);
      const parity = r.kleinhirn.status === 'ok' ? (r.kleinhirn.parity?.pass ? 'ok' : (r.kleinhirn.parity?.reasons ?? ['offen']).join('; ')) : '';
      const cfg = r.ort.status === 'ok' && r.ort.config
        ? Object.entries(r.ort.config).filter(([, v]) => v !== null && v !== undefined && v !== '').map(([a, b]) => `${a}=${b}`).join(' ') : '';
      out.push(`| ${r.short} | ${lenLabel[r.len]} | ${kc.join(' | ')} | ${oc.join(' | ')} | ${fmt(r.factor)} | ${parity} | ${cfg} |`);
    }
    out.push('');
  }
  out.push('## iPhone', '', 'fehlt: R3, Gerät (alle Zellen).', '');
  return out.join('\n');
}

// ---------------------------------------------------------------- state, runs.tsv

export function readJson(file, fallback) {
  return existsSync(file) ? JSON.parse(readFileSync(file, 'utf8')) : fallback;
}

export function writeJsonAtomic(file, data) {
  const tmp = `${file}.tmp-${process.pid}`;
  writeFileSync(tmp, `${JSON.stringify(data, null, 1)}\n`);
  renameSync(tmp, file);
}

export const COLS = [
  'date', 'run_id', 'change', 'commit', 'engine', 'model', 'bucket', 'precision',
  'argmax_agreement', 'max_abs_logit_diff', 'max_abs_prob_diff', 'median_ms',
  'p95_ms', 'model_only_median_ms', 'load_ms', 'download_mb', 'gpu_mb',
  'peak_mem_mb', 'browser', 'adapter', 'kept', 'note',
];

export function appendRun(runId, fields) {
  const cells = COLS.map(() => '');
  for (const [k, v] of Object.entries({ date: new Date().toISOString().slice(0, 10), run_id: runId, kept: 'pending', ...fields })) {
    cells[COLS.indexOf(k)] = String(v).replace(/[\t\n]/g, ' ');
  }
  appendFileSync(RUNS, cells.join('\t') + '\n');
}

export function finishRun(runId, fields) {
  const lines = readFileSync(RUNS, 'utf8').split('\n');
  const idx = lines.findIndex((l) => l.split('\t')[1] === runId);
  if (idx < 0) throw new Error(`run ${runId} missing in runs.tsv`);
  const cells = lines[idx].split('\t');
  for (const [k, v] of Object.entries(fields)) cells[COLS.indexOf(k)] = String(v).replace(/[\t\n]/g, ' ');
  lines[idx] = cells.join('\t');
  writeFileSync(RUNS, lines.join('\n'));
}

// ---------------------------------------------------------------- environment

export class PauseError extends Error {}
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
export const load1 = () => loadavg()[0];
export const sh = (cmd, a, opts = {}) => execFileSync(cmd, a, { encoding: 'utf8', ...opts }).trim();

// A Playwright browser or Vite, by the executable. A shell whose command text mentions vite is no bench
// process (the Claude shell that started a night run on 15.10. was reported as one).
export function isBenchProcess(command) {
  const tokens = command.trim().split(/\s+/);
  const exe = tokens[0] ?? '';
  if (exe.includes('/ms-playwright/')) return true;
  if (/(^|\/)vite(\.js)?$/.test(exe)) return true;
  return /(^|\/)node$/.test(exe) && /(^|\/)vite(\.js)?$/.test(tokens[1] ?? '');
}

function foreignBenchProcesses(own) {
  let out = '';
  try { out = sh('ps', ['-Ao', 'pid=,command=']); } catch { return []; }
  return out.split('\n').map((l) => l.trim().match(/^(\d+)\s+(.*)$/))
    .filter((m) => m && !own.has(Number(m[1])) && isBenchProcess(m[2]))
    .map((m) => `${m[1]} ${m[2]}`.slice(0, 160));
}

async function noForeignProcesses(ctx) {
  let foreign = foreignBenchProcesses(ctx.ownPids);
  for (let i = 0; i < 5 && foreign.length; i += 1) {
    await sleep(2000);
    foreign = foreignBenchProcesses(ctx.ownPids);
  }
  if (foreign.length) throw new PauseError(`foreign bench processes:\n${foreign.join('\n')}`);
}

// Start rule: no foreign bench process, 1-minute load below MAX_LOAD (wait up to 30 minutes, then pause).
// The foreign check runs again after the load wait: on 14.10. a Chrome started 00:16:25 during the wait
// and the first G8 f32 run measured next to it.
export async function checkEnvironment(ctx) {
  await noForeignProcesses(ctx);
  const t0 = Date.now();
  while (load1() >= MAX_LOAD) {
    if (Date.now() - t0 > LOAD_WAIT_MS) {
      throw new PauseError(`1-minute load stayed at or above ${MAX_LOAD} for 30 minutes (now ${load1().toFixed(2)})`);
    }
    await sleep(15000);
  }
  if (Date.now() - t0 > 1000) await noForeignProcesses(ctx);
  return { loadStart: Number(load1().toFixed(2)), waitedSeconds: Math.round((Date.now() - t0) / 1000) };
}

function portBusy(port) {
  return new Promise((res) => {
    const s = createConnection({ port, host: 'localhost' });
    s.on('connect', () => { s.destroy(); res(true); });
    s.on('error', () => res(false));
  });
}

export async function startVite(ctx) {
  let port = 5330;
  while (await portBusy(port)) port += 1;
  const proc = spawn(join(serveRoot, 'node_modules/.bin/vite'), ['--config', VITE_CONFIG, '--port', String(port), '--strictPort'],
    { cwd: serveRoot, stdio: 'ignore', detached: true });
  ctx.ownPids.add(proc.pid);
  ctx.vite = proc;
  for (let i = 0; i < 60; i += 1) {
    if (await portBusy(port)) { ctx.base = `http://localhost:${port}`; return { pid: proc.pid, port }; }
    await sleep(500);
  }
  throw new Error(`vite did not start on ${port}`);
}

export function stopVite(ctx) {
  if (!ctx.vite) return;
  try { process.kill(-ctx.vite.pid, 'SIGTERM'); } catch { /* gone */ }
  ctx.vite = null;
}

export function killStalePid(pid) {
  if (!pid) return;
  try { process.kill(pid, 0); process.kill(-pid, 'SIGTERM'); console.log(`stopped the own old vite (pid ${pid})`); } catch { /* gone */ }
}

export function buildIdOnDisk() {
  return readFileSync(join(serveRoot, 'dist/kleinhirn.js'), 'utf8').match(/buildId\s*:\s*["']([a-z0-9]+)["']/)?.[1];
}

export async function checkServedBuild(ctx) {
  const id = buildIdOnDisk();
  if (!id) throw new Error('no buildId in dist/kleinhirn.js');
  const served = await (await fetch(`${ctx.base}/dist/kleinhirn.js`)).text();
  if (!served.includes(id)) throw new Error(`vite serves a stale bundle (buildId ${id})`);
  return id;
}

export const bundleBytes = () => {
  const p = join(serveRoot, 'dist/kleinhirn.js');
  return { raw: statSync(p).size, gzip9: gzipBytes(p) };
};

// ---------------------------------------------------------------- browsers

// Direct children of this process with their process group.
export function ownChildren() {
  let out = '';
  try { out = sh('ps', ['-Ao', 'pid=,ppid=,pgid=,command=']); } catch { return []; }
  return out.split('\n').map((l) => l.trim().match(/^(\d+)\s+(\d+)\s+(\d+)\s+(.*)$/))
    .filter((m) => m && Number(m[2]) === process.pid)
    .map((m) => ({ pid: Number(m[1]), pgid: Number(m[3]), command: m[4] }));
}

export const groupMembers = (pgid) => {
  try { return sh('pgrep', ['-g', String(pgid)]).split('\n').filter(Boolean).map(Number); } catch { return []; }
};

// Playwright's own close gives up after 30 s and kills; this limit lies above it.
export const CLOSE_TIMEOUT_MS = 40000;

// Close a browser, then make sure its process group is gone. `close` gets timeoutMs; a group still
// alive 2 s after that gets SIGKILL. `pgid` must be the group of a browser this process started
// (Playwright launches it detached, so its pid leads its own group); null skips the group check.
// Never throws: errors and kills go to `log`, the result says what happened.
export async function closeBrowserTree(label, close, pgid, { timeoutMs = CLOSE_TIMEOUT_MS, log = console.error } = {}) {
  let error = null;
  let timer;
  try {
    await Promise.race([close(), new Promise((_, rej) => { timer = setTimeout(() => rej(new Error(`no close within ${timeoutMs} ms`)), timeoutMs); })]);
  } catch (e) {
    error = String(e?.message ?? e).slice(0, 200);
    log(`close ${label}: ${error}`);
  } finally {
    clearTimeout(timer);
  }
  if (!pgid) return { error, killed: [], survivors: [] };
  let left = groupMembers(pgid);
  for (let i = 0; i < 20 && left.length; i += 1) { await sleep(100); left = groupMembers(pgid); }
  if (!left.length) return { error, killed: [], survivors: [] };
  log(`close ${label}: process group ${pgid} still alive after close (${left.join(' ')}), SIGKILL`);
  try { process.kill(-pgid, 'SIGKILL'); } catch (e) { log(`close ${label}: kill -${pgid}: ${e.message}`); }
  let survivors = groupMembers(pgid);
  for (let i = 0; i < 50 && survivors.length; i += 1) { await sleep(100); survivors = groupMembers(pgid); }
  if (survivors.length) log(`close ${label}: process group ${pgid} survives SIGKILL (${survivors.join(' ')})`);
  return { error, killed: left, survivors };
}

// Resolves to { label, version, goto(url), state(), result(), close() }.
export async function openBrowser(name, globalName = 'khKbenchResult') {
  if (name === 'safari') return openSafari(globalName);
  if (name === 'firefox-reg') return openFirefoxRegular();
  const type = { chromium, webkit, firefox }[name];
  if (!type) throw new Error(`unknown browser ${name}`);
  const before = new Set(ownChildren().map((c) => c.pid));
  const browser = await type.launch({ headless: false });
  const fresh = ownChildren().filter((c) => !before.has(c.pid) && c.pgid === c.pid);
  if (fresh.length !== 1) console.error(`${name}: ${fresh.length} new process groups after launch, close checks no group`);
  const pgid = fresh.length === 1 ? fresh[0].pgid : null;
  let page;
  try {
    page = await browser.newPage();
  } catch (e) {
    await closeBrowserTree(name, () => browser.close(), pgid);
    throw e;
  }
  const crash = { error: null };
  page.on('crash', () => { crash.error = 'page crashed'; });
  page.on('pageerror', (e) => { crash.pageError = String(e).slice(0, 300); });
  return {
    label: `${name}-${browser.version()}`, version: browser.version(), rootProcess: true, pgid,
    goto: (url) => page.goto(url),
    async state() {
      if (crash.error) return { done: true, error: crash.error };
      try { return await page.evaluate((g) => { const r = window[g]; return r ? { stage: r.stage, done: r.done === true } : { stage: 'none', done: false }; }, globalName); } catch (e) { return { stage: 'nav', done: false, note: String(e).slice(0, 80) }; }
    },
    result: () => page.evaluate((g) => window[g], globalName),
    close: () => closeBrowserTree(`${name}-${browser.version()}`, () => browser.close(), pgid),
  };
}

// A port the OS reports free; a random pick can land on another app's listener
// (Universal Audio listens on 4710, 4720, 4793), which then answers the WebDriver calls.
function freePort() {
  return new Promise((res, rej) => {
    const srv = createServer();
    srv.once('error', rej);
    srv.listen(0, '127.0.0.1', () => { const { port } = srv.address(); srv.close(() => res(port)); });
  });
}

// Safari through safaridriver, raw WebDriver over HTTP (pattern of bench/run-site.mjs).
async function openSafari(globalName) {
  const dPort = await freePort();
  const driver = spawn('safaridriver', ['-p', String(dPort)], { stdio: 'ignore' });
  const root = `http://127.0.0.1:${dPort}`;
  const call = async (method, path, body) => {
    const res = await fetch(`${root}${path}`, { method, headers: { 'Content-Type': 'application/json' }, body: body ? JSON.stringify(body) : undefined });
    const json = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(`webdriver ${method} ${path}: ${res.status} ${JSON.stringify(json.value)}`);
    return json.value;
  };
  let sid = null;
  const cleanup = async () => {
    if (sid) { try { await call('DELETE', `/session/${sid}`); } catch { /* gone */ } sid = null; }
    driver.kill();
  };
  try {
    let ready = false;
    for (let i = 0; i < 100 && !ready; i += 1) {
      try { ready = (await (await fetch(`${root}/status`)).json()).value?.ready === true; } catch { /* not up yet */ }
      if (!ready) await sleep(100);
    }
    if (!ready) throw new Error(`safaridriver on port ${dPort} did not report ready`);
    const created = await call('POST', '/session', { capabilities: { alwaysMatch: { browserName: 'safari' } } });
    sid = created.sessionId;
    const version = created.capabilities.browserVersion;
    const exec = (script) => call('POST', `/session/${sid}/execute/sync`, { script, args: [] });
    return {
      label: `safari-${version}`, version, rootProcess: false,
      async goto(url) { await call('POST', `/session/${sid}/url`, { url }); },
      async state() {
        try { return JSON.parse(await exec(`var r = window.${globalName}; var s = r ? { stage: r.stage, done: r.done === true } : { stage: 'none', done: false }; s.vis = document.visibilityState; return JSON.stringify(s);`)); } catch (e) { return { stage: 'nav', done: false, note: String(e).slice(0, 80) }; }
      },
      result: async () => JSON.parse(await exec(`return JSON.stringify(window.${globalName})`)),
      close: cleanup,
    };
  } catch (e) {
    await cleanup();
    throw e;
  }
}

// ---------------------------------------------------------------- regular Firefox (R8)

// Firefox 157 lives once, in the main worktree's models/browsers (models/ is shared per symlink).
// KBENCH_FIREFOX_APP overrides; the own worktree's copy wins when it exists. Without any copy the
// shared path is returned, so the error names the shared place.
export function mainWorktreeRoot() {
  try { return dirname(sh('git', ['-C', ROOT, 'rev-parse', '--path-format=absolute', '--git-common-dir'])); } catch { return null; }
}

export function firefoxAppPath({ env = process.env, root = ROOT, mainRoot = mainWorktreeRoot(), exists = existsSync } = {}) {
  if (env.KBENCH_FIREFOX_APP) return env.KBENCH_FIREFOX_APP;
  const own = join(root, 'models/browsers/Firefox.app');
  const shared = mainRoot ? join(mainRoot, 'models/browsers/Firefox.app') : own;
  return exists(own) ? own : shared;
}

const FIREFOX_PREFS = [
  ['browser.shell.checkDefaultBrowser', false], ['browser.startup.homepage_override.mstone', 'ignore'],
  ['browser.aboutwelcome.enabled', false], ['browser.startup.page', 0], ['startup.homepage_welcome_url', ''],
  ['datareporting.policy.dataSubmissionEnabled', false], ['datareporting.healthreport.uploadEnabled', false],
  ['toolkit.telemetry.reportingpolicy.firstRun', false], ['toolkit.telemetry.enabled', false],
  ['app.update.auto', false], ['app.update.enabled', false], ['browser.sessionstore.resume_from_crash', false],
  ['browser.tabs.warnOnClose', false], ['browser.warnOnQuit', false], ['dom.disable_open_during_load', false],
];

// A regular Firefox (R8 Festlegung 9): started directly with a fresh profile, no Playwright, no
// WebDriver, so WASM compiles with the optimizing tier (FINDINGS 54). The page gets
// ?khpost=<collector> (bench/kbench/post.ts) and posts its stage and result; this process
// collects them. A result with navigator.webdriver true is an error.
async function openFirefoxRegular() {
  const app = firefoxAppPath();
  const bin = join(app, 'Contents/MacOS/firefox');
  if (!existsSync(bin)) throw new Error(`no Firefox at ${app}`);
  const version = sh('plutil', ['-extract', 'CFBundleShortVersionString', 'raw', join(app, 'Contents/Info.plist')]);
  const token = Math.random().toString(36).slice(2);
  let stage = { stage: 'none', done: false };
  let result = null;
  const server = createHttpServer((req, res) => {
    const cors = { 'Access-Control-Allow-Origin': '*', 'Connection': 'close' };
    if (req.method !== 'POST' || req.url !== `/${token}`) { res.writeHead(404, cors).end(); return; }
    let body = '';
    req.on('data', (d) => { body += d; });
    req.on('end', () => {
      res.writeHead(200, cors).end('ok');
      try {
        const msg = JSON.parse(body);
        if (msg.done) {
          result = msg;
          stage = msg.webdriver === true ? { stage: 'error', done: true, error: 'navigator.webdriver is true' } : { stage: msg.stage, done: true };
        } else stage = { stage: msg.stage, done: false };
      } catch (e) { stage = { stage: 'error', done: true, error: `bad post: ${String(e).slice(0, 100)}` }; }
    });
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const post = `http://127.0.0.1:${server.address().port}/${token}`;
  const profile = mkdtempSync(join(tmpdir(), 'kh-ff-reg-'));
  writeFileSync(join(profile, 'user.js'), FIREFOX_PREFS.map(([k, v]) => `user_pref(${JSON.stringify(k)}, ${JSON.stringify(v)});`).join('\n') + '\n');
  let ff = null;
  const close = async () => {
    if (ff && ff.exitCode === null) {
      try { process.kill(-ff.pid, 'SIGTERM'); } catch { /* gone */ }
      for (let i = 0; i < 50 && ff.exitCode === null; i += 1) await sleep(100);
      if (ff.exitCode === null) { try { process.kill(-ff.pid, 'SIGKILL'); } catch { /* gone */ } }
    }
    server.close();
    await sleep(500);
    rmSync(profile, { recursive: true, force: true });
  };
  return {
    label: `firefox-reg-${version}`, version, rootProcess: true,
    async goto(url) {
      const u = `${url}${url.includes('?') ? '&' : '?'}khpost=${encodeURIComponent(post)}`;
      ff = spawn(bin, ['--no-remote', '--new-instance', '--profile', profile, u], { stdio: 'ignore', detached: true });
      ff.on('exit', () => { if (!stage.done) stage = { stage: 'error', done: true, error: `firefox exited (${ff.exitCode})` }; });
    },
    async state() {
      return stage.error ? { stage: stage.stage, done: true, error: stage.error } : { stage: stage.stage, done: stage.done };
    },
    async result() {
      return stage.error ? { ...(result ?? {}), error: stage.error, done: true } : result;
    },
    close,
  };
}
