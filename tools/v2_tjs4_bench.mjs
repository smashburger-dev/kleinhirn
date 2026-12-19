#!/usr/bin/env node
// Direct end-to-end WebGPU head-to-head benchmark:
//   kleinhirn v2 (dist/kleinhirn.js) vs @huggingface/transformers 4.3.2 (Transformers.js v4)
// Both engines run inside fresh Playwright-Chromium contexts with WebGPU enabled,
// cross-origin isolation headers (COOP/COEP), identical 100 real texts from
// tests/corpus/texts1000.json, 15 warmup calls, 100 timed end-to-end calls
// (tokenization + inference + pooling/softmax), plus output parity verification.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { execSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DIST = path.join(ROOT, 'dist');
const TJS4_DIST = path.join(ROOT, 'models/tjs4-env/node_modules/@huggingface/transformers/dist');
const ORT_DIST = path.join(ROOT, 'models/tjs4-env/node_modules/onnxruntime-web/dist');
const MODELS_ROOT = path.join(ROOT, 'models/k28');
const OUT_FILE = path.join(ROOT, 'bench/results/v2-tjs4-head2head.json');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.bin': 'application/octet-stream',
  '.safetensors': 'application/octet-stream',
};

const MODELS = [
  {
    id: 'minilm',
    label: 'all-MiniLM-L6-v2',
    family: 'BERT',
    task: 'feature-extraction',
    khSlug: 'sentence-transformers__all-MiniLM-L6-v2',
    khPrecision: 'f16',
    tjsRepo: 'Xenova/all-MiniLM-L6-v2',
    tjsDtype: 'fp16',
    pooling: 'mean',
    normalize: true,
    compareLabel: 'fp16 vs fp16',
  },
  {
    id: 'granite',
    label: 'granite-embedding-small-english-r2',
    family: 'ModernBERT',
    task: 'feature-extraction',
    khSlug: 'ibm-granite__granite-embedding-small-english-r2',
    khPrecision: 'f16',
    tjsRepo: 'onnx-community/granite-embedding-small-english-r2-ONNX',
    tjsDtype: 'fp16',
    pooling: 'cls',
    normalize: true,
    compareLabel: 'fp16 vs fp16',
  },
  {
    id: 'roberta',
    label: 'twitter-roberta-base-sentiment-latest',
    family: 'RoBERTa',
    task: 'text-classification',
    khSlug: 'cardiffnlp__twitter-roberta-base-sentiment-latest',
    khPrecision: 'f16',
    tjsRepo: 'Xenova/twitter-roberta-base-sentiment-latest',
    tjsDtype: 'fp16',
    compareLabel: 'fp16 vs fp16',
  },
  {
    id: 'deberta-f32',
    label: 'deberta-v3-base-prompt-injection-v2',
    family: 'DeBERTa-v3',
    task: 'text-classification',
    khSlug: 'protectai__deberta-v3-base-prompt-injection-v2',
    khPrecision: 'f32',
    khExtraPrecision: 'f16',
    tjsRepo: 'protectai/deberta-v3-base-prompt-injection-v2',
    tjsDtype: 'fp32',
    compareLabel: 'fp32 vs fp32 (f16 kh recorded)',
  },
];

const WARMUP = 15;
const N_TEXTS = 100;

function loadTexts() {
  const raw = JSON.parse(fs.readFileSync(path.join(ROOT, 'tests/corpus/texts1000.json'), 'utf8'));
  const arr = (Array.isArray(raw) ? raw : raw.texts).map((x) => (typeof x === 'string' ? x : x.text));
  const out = [];
  for (let i = 0; i < N_TEXTS; i++) out.push(arr[i * 10]);
  return out;
}

function median(xs) {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}
function p95(xs) {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(s.length * 0.95))];
}
function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) || 1);
}

const PAGE_HTML = `<!doctype html>
<html>
<head><meta charset="utf-8"><title>tjs4-bench</title>
<script type="importmap">
{
  "imports": {
    "onnxruntime-web/webgpu": "/ort-wasm/ort.webgpu.bundle.min.mjs",
    "onnxruntime-web": "/ort-wasm/ort.bundle.min.mjs"
  }
}
</script>
</head>
<body><script type="module">
window.__runKh = async (cfg) => {
  const { EncoderModel } = await import('/dist/kleinhirn.js');
  const manifestUrl = '/models/' + cfg.khSlug + '/' + cfg.precision + '/manifest.json';
  const t0 = performance.now();
  const model = await EncoderModel.load({ manifestUrl, backend: 'webgpu', precision: cfg.precision });
  const loadMs = performance.now() - t0;
  const info = model.info();

  const callOne = async (txt) => {
    if (cfg.task === 'feature-extraction') {
      const [vec] = await model.embed([txt]);
      return Array.from(vec);
    }
    const res = await model.classify(txt);
    return res;
  };

  for (let i = 0; i < cfg.warmup; i++) await callOne(cfg.texts[i % cfg.texts.length]);
  const times = [];
  const outputs = [];
  for (let i = 0; i < cfg.texts.length; i++) {
    const a = performance.now();
    const out = await callOne(cfg.texts[i]);
    times.push(performance.now() - a);
    outputs.push(out);
  }
  await model.dispose?.();
  return { engine: 'kleinhirn', precision: cfg.precision, loadMs, times, outputs, info };
};

window.__runTjs = async (cfg) => {
  const { pipeline, env } = await import('/tjs4/transformers.min.js');
  env.backends.onnx.wasm.wasmPaths = '/ort-wasm/';
  env.allowLocalModels = false;
  const t0 = performance.now();
  const opts = { device: 'webgpu', dtype: cfg.tjsDtype };
  const pipe = await pipeline(cfg.task, cfg.tjsRepo, opts);
  const loadMs = performance.now() - t0;

  const callOne = async (txt) => {
    if (cfg.task === 'feature-extraction') {
      const out = await pipe(txt, { pooling: cfg.pooling, normalize: cfg.normalize });
      return Array.from(out.data);
    }
    const out = await pipe(txt);
    return Array.isArray(out) ? out[0] : out;
  };

  for (let i = 0; i < cfg.warmup; i++) await callOne(cfg.texts[i % cfg.texts.length]);
  const times = [];
  const outputs = [];
  for (let i = 0; i < cfg.texts.length; i++) {
    const a = performance.now();
    const out = await callOne(cfg.texts[i]);
    times.push(performance.now() - a);
    outputs.push(out);
  }
  await pipe.dispose?.();
  return { engine: 'transformers.js-v4', dtype: cfg.tjsDtype, loadMs, times, outputs };
};

window.__ready = true;
</script></body></html>`;

function resolveFile(urlPath) {
  const clean = decodeURIComponent(urlPath.split('?')[0]);
  if (clean === '/' || clean === '/index.html') return { html: PAGE_HTML };
  if (clean.startsWith('/dist/')) return { file: path.join(DIST, clean.slice(6)) };
  if (clean.startsWith('/tjs4/')) return { file: path.join(TJS4_DIST, clean.slice(6)) };
  if (clean.startsWith('/ort-wasm/')) return { file: path.join(ORT_DIST, clean.slice(10)) };
  if (clean.startsWith('/models/')) return { file: path.join(MODELS_ROOT, clean.slice(8)) };
  return null;
}

function startServer() {
  return new Promise((resolve) => {
    const srv = http.createServer((req, res) => {
      const r = resolveFile(req.url || '/');
      if (!r) { res.writeHead(404); res.end('not found'); return; }
      res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
      res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
      res.setHeader('Cross-Origin-Resource-Policy', 'cross-origin');
      if (r.html) {
        res.writeHead(200, { 'Content-Type': MIME['.html'] });
        res.end(r.html);
        return;
      }
      if (!fs.existsSync(r.file) || fs.statSync(r.file).isDirectory()) {
        res.writeHead(404); res.end('missing ' + req.url); return;
      }
      const ext = path.extname(r.file);
      res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
      fs.createReadStream(r.file).pipe(res);
    });
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address();
      resolve({ srv, url: `http://127.0.0.1:${port}/` });
    });
  });
}

function checkParity(m, khOut, tjsOut) {
  if (m.task === 'feature-extraction') {
    let minCos = 1, sumCos = 0;
    for (let i = 0; i < khOut.length; i++) {
      const c = cosine(khOut[i], tjsOut[i]);
      if (c < minCos) minCos = c;
      sumCos += c;
    }
    return { metric: 'minCosine', minCosine: minCos, meanCosine: sumCos / khOut.length, cases: khOut.length };
  }
  let match = 0;
  for (let i = 0; i < khOut.length; i++) {
    const khLabel = String(khOut[i]?.label ?? '').toLowerCase();
    const tjsLabel = String(tjsOut[i]?.label ?? '').toLowerCase();
    if (khLabel && tjsLabel && khLabel === tjsLabel) match++;
  }
  return { metric: 'argmaxAgreement', agree: match, cases: khOut.length, rate: match / khOut.length };
}

function gzipSize(filePath) {
  return Number(execSync(`gzip -9 -c ${JSON.stringify(filePath)} | wc -c`, { encoding: 'utf8' }).trim());
}

async function runInFreshPage(browser, url, fnName, cfg) {
  const ctx = await browser.newContext();
  const page = await ctx.newPage();
  const errs = [];
  page.on('pageerror', (e) => errs.push(e.message));
  page.on('console', (msg) => { if (msg.type() === 'error') errs.push(msg.text()); });
  try {
    await page.goto(url, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => window.__ready === true, null, { timeout: 30000 });
    const res = await page.evaluate(([name, c]) => window[name](c), [fnName, cfg]);
    return { ...res, consoleErrors: errs };
  } finally {
    await ctx.close();
  }
}

async function main() {
  const startLoad = os.loadavg()[0];
  console.log(`Starting v2 vs Transformers.js v4 (4.3.2) benchmark (1m load: ${startLoad.toFixed(2)})`);
  const texts = loadTexts();
  const { srv, url } = await startServer();

  const browser = await chromium.launch({
    headless: false,
    args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--use-angle=metal', '--enable-features=Vulkan'],
  });

  const tjsBundle = {
    transformersMinJsRaw: fs.statSync(path.join(TJS4_DIST, 'transformers.min.js')).size,
    transformersMinJsGz9: gzipSize(path.join(TJS4_DIST, 'transformers.min.js')),
    ortJsepMjsRaw: fs.statSync(path.join(TJS4_DIST, 'ort-wasm-simd-threaded.jsep.mjs')).size,
    ortJsepMjsGz9: gzipSize(path.join(TJS4_DIST, 'ort-wasm-simd-threaded.jsep.mjs')),
    ortJsepWasmRaw: fs.statSync(path.join(ORT_DIST, 'ort-wasm-simd-threaded.jsep.wasm')).size,
    ortJsepWasmGz9: gzipSize(path.join(ORT_DIST, 'ort-wasm-simd-threaded.jsep.wasm')),
  };
  tjsBundle.totalGz9 = tjsBundle.transformersMinJsGz9 + tjsBundle.ortJsepMjsGz9 + tjsBundle.ortJsepWasmGz9;
  tjsBundle.totalRaw = tjsBundle.transformersMinJsRaw + tjsBundle.ortJsepMjsRaw + tjsBundle.ortJsepWasmRaw;

  const khCoreFile = path.join(DIST, 'kleinhirn.js');
  const khGpuFile = path.join(DIST, fs.readdirSync(DIST).find((f) => /^webgpu-backend-.*\.js$/.test(f)));
  const khBundle = {
    coreGz9: gzipSize(khCoreFile),
    webgpuBackendGz9: gzipSize(khGpuFile),
  };
  khBundle.totalGz9 = khBundle.coreGz9 + khBundle.webgpuBackendGz9;

  const results = [];
  try {
    for (let idx = 0; idx < MODELS.length; idx++) {
      const m = MODELS[idx];
      const modelLoad = os.loadavg()[0];
      console.log(`\n[${idx + 1}/${MODELS.length}] ${m.label} (${m.family}, ${m.compareLabel}, load ${modelLoad.toFixed(2)})`);
      const khCfg = { ...m, precision: m.khPrecision, texts, warmup: WARMUP };
      const tjsCfg = { ...m, texts, warmup: WARMUP };

      // Alternate order per model index for fairness
      let khRes, tjsRes;
      if (idx % 2 === 0) {
        khRes = await runInFreshPage(browser, url, '__runKh', khCfg);
        tjsRes = await runInFreshPage(browser, url, '__runTjs', tjsCfg);
      } else {
        tjsRes = await runInFreshPage(browser, url, '__runTjs', tjsCfg);
        khRes = await runInFreshPage(browser, url, '__runKh', khCfg);
      }

      const khMed = median(khRes.times), khP95 = p95(khRes.times);
      const tjsMed = median(tjsRes.times), tjsP95 = p95(tjsRes.times);
      const parity = checkParity(m, khRes.outputs, tjsRes.outputs);
      const speedup = tjsMed / khMed;
      console.log(`  kleinhirn ${m.khPrecision}: ${khMed.toFixed(2)} ms (p95 ${khP95.toFixed(2)}, load ${khRes.loadMs.toFixed(0)} ms)`);
      console.log(`  tjs4 ${m.tjsDtype}:      ${tjsMed.toFixed(2)} ms (p95 ${tjsP95.toFixed(2)}, load ${tjsRes.loadMs.toFixed(0)} ms)`);
      console.log(`  speedup: ${speedup.toFixed(2)}x | parity: ${JSON.stringify(parity)}`);

      const row = {
        id: m.id,
        label: m.label,
        family: m.family,
        task: m.task,
        compareLabel: m.compareLabel,
        load1m: Number(modelLoad.toFixed(2)),
        kleinhirn: {
          precision: m.khPrecision,
          medianMs: Number(khMed.toFixed(3)),
          p95Ms: Number(khP95.toFixed(3)),
          loadMs: Number(khRes.loadMs.toFixed(1)),
          consoleErrors: khRes.consoleErrors,
        },
        transformersJsV4: {
          version: '4.3.2',
          repo: m.tjsRepo,
          dtype: m.tjsDtype,
          medianMs: Number(tjsMed.toFixed(3)),
          p95Ms: Number(tjsP95.toFixed(3)),
          loadMs: Number(tjsRes.loadMs.toFixed(1)),
          consoleErrors: tjsRes.consoleErrors,
        },
        speedup: Number(speedup.toFixed(3)),
        parity,
      };

      if (m.khExtraPrecision) {
        const extraCfg = { ...m, precision: m.khExtraPrecision, texts, warmup: WARMUP };
        const exRes = await runInFreshPage(browser, url, '__runKh', extraCfg);
        const exMed = median(exRes.times), exP95 = p95(exRes.times);
        const exParity = checkParity(m, exRes.outputs, tjsRes.outputs);
        console.log(`  kleinhirn ${m.khExtraPrecision}: ${exMed.toFixed(2)} ms (p95 ${exP95.toFixed(2)}) vs tjs4 ${m.tjsDtype} -> ${(tjsMed / exMed).toFixed(2)}x | parity: ${JSON.stringify(exParity)}`);
        row.kleinhirnExtra = {
          precision: m.khExtraPrecision,
          medianMs: Number(exMed.toFixed(3)),
          p95Ms: Number(exP95.toFixed(3)),
          loadMs: Number(exRes.loadMs.toFixed(1)),
          speedupVsTjs: Number((tjsMed / exMed).toFixed(3)),
          parity: exParity,
        };
      }
      results.push(row);
    }
  } finally {
    await browser.close();
    srv.close();
  }

  const ratios = results.map((r) => r.speedup);
  const geomean = Math.exp(ratios.reduce((s, x) => s + Math.log(x), 0) / ratios.length);
  const commit = execSync('git rev-parse --short HEAD', { cwd: ROOT, encoding: 'utf8' }).trim();
  const doc = {
    date: new Date().toISOString(),
    commit,
    hardware: 'Apple M1 Pro 16 GB',
    browser: 'Playwright-Chromium 151 (Metal WebGPU)',
    transformersJsVersion: '4.3.2',
    bundledOrtVersion: '1.31.0-dev.20260914-8d85527a0',
    corpus: 'tests/corpus/texts1000.json (100 evenly spaced real texts)',
    warmup: WARMUP,
    n: N_TEXTS,
    startLoad1m: Number(startLoad.toFixed(2)),
    bundle: { kleinhirn: khBundle, transformersJsV4: tjsBundle, ratio: Number((tjsBundle.totalGz9 / khBundle.totalGz9).toFixed(1)) },
    geomeanSpeedup: Number(geomean.toFixed(3)),
    models: results,
  };
  fs.mkdirSync(path.dirname(OUT_FILE), { recursive: true });
  fs.writeFileSync(OUT_FILE, JSON.stringify(doc, null, 2) + '\n');
  console.log(`\nSaved ${OUT_FILE} | geomean=${geomean.toFixed(2)}x | bundle ratio=${doc.bundle.ratio}x`);
}

main().catch((e) => { console.error(e); process.exit(1); });
