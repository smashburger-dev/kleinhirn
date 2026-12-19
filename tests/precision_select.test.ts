// K28.S3 step 4: an f16 manifest with recommendedPrecision "f32" makes EncoderModel.load (precision 'auto' or
// none) read the f32 manifest beside it. Explicit precisions, other manifests and a missing f32 manifest keep
// the f16 manifest; the missing case leaves a note that info() reports. Run with the Node hooks (npm test).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { resolveManifest, type Manifest } from '../src/weights.ts';

const f16 = { format: 'kleinhirn-weights-2', recommendedPrecision: 'f32', tensors: [], shards: [] } as unknown as Manifest;
const f32 = { format: 'kleinhirn-weights-2', tensors: [], shards: [] } as unknown as Manifest;
const plain = { ...f16, recommendedPrecision: undefined } as Manifest;
const url = '/models/k28/m/f16/manifest.json';
const fetcher = async (u: string): Promise<Manifest> => {
  if (u === '/models/k28/m/f32/manifest.json') return f32;
  throw new Error(`fetch ${u}: 404`);
};

test('auto and no precision follow the recommendation to the f32 manifest', async () => {
  for (const precision of ['auto', undefined] as const) {
    const r = await resolveManifest(url, precision, f16, fetcher);
    assert.equal(r.url, '/models/k28/m/f32/manifest.json');
    assert.equal(r.manifest, f32);
    assert.equal(r.note, undefined);
  }
});

test('an explicit precision, or a manifest without the recommendation, stays on the given manifest', async () => {
  for (const precision of ['f16', 'f32'] as const) {
    assert.equal((await resolveManifest(url, precision, f16, fetcher)).manifest, f16);
  }
  assert.equal((await resolveManifest(url, 'auto', plain, fetcher)).manifest, plain);
});

test('without an f32 manifest beside it the f16 manifest is used and the note says why', async () => {
  const r = await resolveManifest('/models/k28/other/f16/manifest.json', 'auto', f16, fetcher);
  assert.equal(r.manifest, f16);
  assert.match(r.note ?? '', /recommends f32, f32 manifest not available/);
  const odd = await resolveManifest('/models/k28/m/manifest.json', 'auto', f16, fetcher);
  assert.match(odd.note ?? '', /not .*f16\/manifest\.json/);
});

// R5: the q8 manifest beside the f16 or f32 manifest (precision 'q8', or 'auto' with recommendedPrecision 'q8').
const q8 = { ...f32, quant: { scheme: 'q8-g32' } } as unknown as Manifest;
const f16q8 = { ...f16, recommendedPrecision: 'q8' } as unknown as Manifest;
const q8Fetcher = async (u: string): Promise<Manifest> => {
  if (u === '/models/k28/m/q8/manifest.json') return q8;
  if (u === '/models/k28/m/f32/manifest.json') return f32;
  throw new Error(`fetch ${u}: 404`);
};

test('precision q8 maps the f16 and the f32 URL to the q8 manifest; the q8 URL stays', async () => {
  const fromF16 = await resolveManifest(url, 'q8', f16, q8Fetcher);
  assert.equal(fromF16.url, '/models/k28/m/q8/manifest.json');
  assert.equal(fromF16.manifest, q8);
  const fromF32 = await resolveManifest('/models/k28/m/f32/manifest.json', 'q8', f32, q8Fetcher);
  assert.equal(fromF32.url, '/models/k28/m/q8/manifest.json');
  const given = await resolveManifest('/models/k28/m/q8/manifest.json', 'q8', q8, q8Fetcher);
  assert.equal(given.url, '/models/k28/m/q8/manifest.json');
  assert.equal(given.manifest, q8);
});

test('precision q8 keeps a URL without f16 or f32 (EncoderModel reports the dtype) and throws when the q8 manifest is missing', async () => {
  const other = await resolveManifest('/models/k28/m/manifest.json', 'q8', f16, q8Fetcher);
  assert.equal(other.manifest, f16);
  await assert.rejects(resolveManifest('/models/k28/other/f16/manifest.json', 'q8', f16, q8Fetcher), /404/);
});

test('auto takes the q8 sibling when the f16 manifest recommends q8, else keeps it with a note', async () => {
  const r = await resolveManifest(url, 'auto', f16q8, q8Fetcher);
  assert.equal(r.url, '/models/k28/m/q8/manifest.json');
  assert.equal(r.manifest, q8);
  assert.equal(r.note, undefined);
  const missing = await resolveManifest('/models/k28/other/f16/manifest.json', 'auto', f16q8, q8Fetcher);
  assert.equal(missing.manifest, f16q8);
  assert.match(missing.note ?? '', /recommends q8, q8 manifest not available/);
});

test('an explicit f16 never maps to q8, even when the manifest recommends it', async () => {
  for (const precision of ['f16', 'f32'] as const) {
    const r = await resolveManifest(url, precision, f16q8, q8Fetcher);
    assert.equal(r.url, url);
    assert.equal(r.manifest, f16q8);
  }
});

// R5 stage 4: the WASM path loads the f32 manifest first, so 'auto' has to follow its recommendation
// to the q8 sibling from an .../f32/ URL too.
const f32q8 = { ...f32, recommendedPrecision: 'q8' } as unknown as Manifest;
const f32url = '/models/k28/m/f32/manifest.json';

test('auto from an f32 URL with recommendedPrecision q8 takes the q8 manifest', async () => {
  const r = await resolveManifest(f32url, 'auto', f32q8, q8Fetcher);
  assert.equal(r.url, '/models/k28/m/q8/manifest.json');
  assert.equal(r.manifest, q8);
  assert.equal(r.note, undefined);
  const undef = await resolveManifest(f32url, undefined, f32q8, q8Fetcher);
  assert.equal(undef.manifest, q8);
});

test('auto from an f32 URL without a recommendation keeps the f32 manifest', async () => {
  const r = await resolveManifest(f32url, 'auto', f32, q8Fetcher);
  assert.equal(r.url, f32url);
  assert.equal(r.manifest, f32);
  assert.equal(r.note, undefined);
});

test('a failing q8 fetch from an f32 URL keeps the f32 manifest the caller gave, with a note', async () => {
  const r = await resolveManifest(f32url, 'auto', f32q8, async () => { throw new Error('fetch q8: 404'); });
  assert.equal(r.url, f32url);
  assert.equal(r.manifest, f32q8);
  assert.match(r.note ?? '', /recommends q8, q8 manifest not available: fetch q8: 404/);
});
