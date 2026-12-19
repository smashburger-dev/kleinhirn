// R5 stage 4 (WASM path, in Node): precision 'auto' on backend 'wasm' loads the q8 manifest when the
// f32 manifest recommends it, else f32; explicit 'f32' stays f32. The model folder is a temp tree of
// symlinks into models/k28/<MiniLM>/ with its own f16 and f32 manifests (only the recommendation
// differs), served over local HTTP as in tools/r4_node_equal.ts. Skipped without the model folder.
// Run with the Node hooks (npm test).

import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync, readdirSync } from 'node:fs';
import { createServer, type Server } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { EncoderModel } from '../src/encoder.ts';
import { createHost } from '../src/wasm-plan-host.ts';

const ROOT = new URL('..', import.meta.url).pathname.replace(/\/$/, '');
const SRC = join(ROOT, 'models/k28/sentence-transformers__all-MiniLM-L6-v2');
const present = existsSync(join(SRC, 'q8/manifest.json')) && existsSync(join(SRC, 'f32/manifest.json'));

const base = present ? mkdtempSync(join(tmpdir(), 'r5-precision-')) : '';
const servers: Server[] = [];
after(() => {
  for (const s of servers) s.close();
  if (base) rmSync(base, { recursive: true, force: true });
});

// One tree per case: f16/ and f32/ get their own manifest copy (recommendation as given), the shards
// and the word table are symlinks, q8/ is a symlink to the real folder.
function tree(name: string, f32Recommendation: string | undefined): string {
  const root = join(base, name);
  for (const dir of ['f16', 'f32']) {
    mkdirSync(join(root, dir), { recursive: true });
    for (const f of readdirSync(join(SRC, dir))) {
      if (f !== 'manifest.json') symlinkSync(join(SRC, dir, f), join(root, dir, f));
    }
    const m = JSON.parse(readFileSync(join(SRC, dir, 'manifest.json'), 'utf8')) as Record<string, unknown>;
    if (dir === 'f16' || f32Recommendation !== undefined) m.recommendedPrecision = dir === 'f16' ? 'q8' : f32Recommendation;
    else delete m.recommendedPrecision; // the real f32 manifest may carry it already (R5 stage 4)
    writeFileSync(join(root, dir, 'manifest.json'), `${JSON.stringify(m, null, 1)}\n`);
  }
  symlinkSync(join(SRC, 'q8'), join(root, 'q8'));
  return root;
}

async function serve(root: string): Promise<number> {
  const server = createServer((req, res) => {
    const path = join(root, decodeURIComponent(new URL(req.url ?? '/', 'http://x').pathname));
    if (!path.startsWith(root) || !existsSync(path)) { res.writeHead(404).end(); return; }
    res.writeHead(200, { Connection: 'close' }).end(readFileSync(path));
  });
  servers.push(server);
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', () => r()));
  return (server.address() as { port: number }).port;
}

const wasmBytes = present ? readFileSync(join(ROOT, 'src/wasm/plan.wasm')) : new Uint8Array();
const inline = () => {
  const host = createHost(async () => wasmBytes);
  return { request: (m: Parameters<typeof host>[0]) => host(m), close() {} };
};

async function loadWasm(name: string, f32Recommendation: string | undefined, precision?: 'auto' | 'f32') {
  const port = await serve(tree(name, f32Recommendation));
  const model = await EncoderModel.load({
    manifestUrl: `http://127.0.0.1:${port}/f16/manifest.json`, backend: 'wasm', buckets: [128, 512],
    ...(precision ? { precision } : {}),
  }, { wasmTransport: inline });
  const info = model.info();
  model.dispose();
  return info;
}

test('auto on wasm takes the q8 sibling of the f32 manifest when it recommends q8', { skip: !present }, async () => {
  const info = await loadWasm('recommend', 'q8');
  assert.equal(info.precision, 'q8');
  assert.equal(info.activations, 'f32');
  assert.equal(info.quant, 'q8-g32');
  assert.equal(info.recommendedPrecision, 'q8');
});

test('auto on wasm without the recommendation loads f32', { skip: !present }, async () => {
  const info = await loadWasm('plain', undefined);
  assert.equal(info.precision, 'f32');
  assert.equal(info.quant, undefined);
});

test('explicit f32 on wasm stays f32 even when the f32 manifest recommends q8', { skip: !present }, async () => {
  const info = await loadWasm('explicit', 'q8', 'f32');
  assert.equal(info.precision, 'f32');
});
