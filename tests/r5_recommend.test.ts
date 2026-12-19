// R5 stage 4: tools/r5_q8.ts --recommend / --unrecommend on a temp copy of the MiniLM folder. Only
// the recommendedPrecision key changes in the f16 and the f32 manifest; every shard and the word
// table keep their bytes; --unrecommend restores the original bytes; a missing q8 manifest refuses.
// Run with the Node hooks (npm test). Skipped without the model folder.

import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const ROOT = new URL('..', import.meta.url).pathname.replace(/\/$/, '');
const SLUG = 'sentence-transformers__all-MiniLM-L6-v2';
const SRC = join(ROOT, 'models/k28', SLUG);
const present = existsSync(join(SRC, 'q8/manifest.json'));
const base = present ? mkdtempSync(join(tmpdir(), 'r5-recommend-')) : '';
after(() => { if (base) rmSync(base, { recursive: true, force: true }); });

// models-dir/<slug>/{f16,f32}: real manifests, symlinked shards and word table; q8/ symlinked unless withQ8 is false.
function models(name: string, withQ8: boolean): string {
  const dir = join(base, name);
  const slug = join(dir, SLUG);
  for (const f of ['f16', 'f32']) {
    mkdirSync(join(slug, f), { recursive: true });
    for (const file of readdirSync(join(SRC, f))) {
      if (file !== 'manifest.json') symlinkSync(join(SRC, f, file), join(slug, f, file));
    }
    // the real manifests may carry the recommendation already (R5 stage 4); the fixture starts without it
    const m = JSON.parse(readFileSync(join(SRC, f, 'manifest.json'), 'utf8')) as Record<string, unknown>;
    delete m.recommendedPrecision;
    writeFileSync(join(slug, f, 'manifest.json'), `${JSON.stringify(m, null, 1)}\n`);
  }
  if (withQ8) symlinkSync(join(SRC, 'q8'), join(slug, 'q8'));
  return dir;
}

// Runs the tool; returns the exit status and stderr. Stdout is not needed.
function tool(modelsDir: string, ...args: string[]): { status: number; stderr: string } {
  try {
    execFileSync(process.execPath, ['--import', './tests/helpers/node-hooks.mjs', 'tools/r5_q8.ts', '--models-dir', modelsDir, ...args],
      { cwd: ROOT, stdio: 'pipe' });
    return { status: 0, stderr: '' };
  } catch (e) {
    const err = e as { status: number; stderr: Buffer };
    return { status: err.status, stderr: String(err.stderr) };
  }
}

// sha256 of every f16 and f32 shard, through the symlinks
const shardHashes = (slugDir: string): string[] => ['f16', 'f32'].flatMap((f) => {
  const m = JSON.parse(readFileSync(join(slugDir, f, 'manifest.json'), 'utf8')) as { shards: { file: string }[] };
  return m.shards.map((s) => createHash('sha256').update(readFileSync(join(slugDir, f, s.file))).digest('hex'));
});

test('--recommend sets recommendedPrecision q8 in f16 and f32 and changes nothing else', { skip: !present }, () => {
  const dir = models('recommend', true);
  const slug = join(dir, SLUG);
  const before = ['f16', 'f32'].map((f) => readFileSync(join(slug, f, 'manifest.json'), 'utf8'));
  const shardsBefore = shardHashes(slug);
  assert.equal(tool(dir, '--recommend', SLUG).status, 0);
  ['f16', 'f32'].forEach((f, i) => {
    const text = readFileSync(join(slug, f, 'manifest.json'), 'utf8');
    const m = JSON.parse(text) as Record<string, unknown>;
    assert.equal(m.recommendedPrecision, 'q8');
    assert.equal(text, `${JSON.stringify(m, null, 1)}\n`);
    const old = JSON.parse(before[i]) as Record<string, unknown>;
    const rest = { ...m };
    delete rest.recommendedPrecision;
    assert.deepEqual(rest, old);
    assert.deepEqual(Object.keys(rest), Object.keys(old));
  });
  assert.deepEqual(shardHashes(slug), shardsBefore);
});

test('--unrecommend removes the field and restores the original bytes', { skip: !present }, () => {
  const dir = models('unrecommend', true);
  const slug = join(dir, SLUG);
  const original = ['f16', 'f32'].map((f) => readFileSync(join(slug, f, 'manifest.json'), 'utf8'));
  assert.equal(tool(dir, '--recommend', SLUG).status, 0);
  assert.equal(tool(dir, '--unrecommend', SLUG).status, 0);
  ['f16', 'f32'].forEach((f, i) => assert.equal(readFileSync(join(slug, f, 'manifest.json'), 'utf8'), original[i]));
});

test('--unrecommend leaves a recommendation of another value alone', { skip: !present }, () => {
  const dir = models('other-value', true);
  const path = join(dir, SLUG, 'f32/manifest.json');
  const m = JSON.parse(readFileSync(path, 'utf8')) as Record<string, unknown>;
  m.recommendedPrecision = 'f32';
  writeFileSync(path, `${JSON.stringify(m, null, 1)}\n`);
  assert.equal(tool(dir, '--unrecommend', SLUG).status, 0);
  assert.equal((JSON.parse(readFileSync(path, 'utf8')) as Record<string, unknown>).recommendedPrecision, 'f32');
});

test('--recommend refuses without the q8 manifest and touches nothing', { skip: !present }, () => {
  const dir = models('no-q8', false);
  const path = join(dir, SLUG, 'f16/manifest.json');
  const text = readFileSync(path, 'utf8');
  const r = tool(dir, '--recommend', SLUG);
  assert.notEqual(r.status, 0);
  assert.match(r.stderr, /q8\/manifest\.json is missing/);
  assert.equal(readFileSync(path, 'utf8'), text);
});

// R5 stage M4: --keep stores the matched q8 matrix as f16 (bytes of f16/, no scales entry) and records it in quant.
const KEPT = 'layers.0.qkv.weight';
const KEEP = '^layers\\.0\\.qkv\\.weight$';

// Entry of a folder by name: its dtype and its bytes, read through the manifest's shard offsets.
function folderTensor(dir: string, name: string): { dtype: string; bytes: Buffer } | undefined {
  const m = JSON.parse(readFileSync(join(dir, 'manifest.json'), 'utf8')) as {
    shards: { file: string }[];
    tensors: { name: string; dtype: string; shard: number; offset: number; byteLength: number }[];
  };
  const e = m.tensors.find((t) => t.name === name);
  if (!e) return undefined;
  return { dtype: e.dtype, bytes: readFileSync(join(dir, m.shards[e.shard].file)).subarray(e.offset, e.offset + e.byteLength) };
}

test('--keep stores the matched matrix as f16 with the f16 bytes and no scales entry', { skip: !present }, () => {
  const dir = models('keep', false);
  const slug = join(dir, SLUG);
  assert.equal(tool(dir, '--keep', KEEP, SLUG).status, 0);
  const kept = folderTensor(join(slug, 'q8'), KEPT);
  const f16 = folderTensor(join(slug, 'f16'), KEPT);
  assert.ok(kept && f16);
  assert.equal(kept.dtype, 'f16');
  assert.ok(kept.bytes.equals(f16.bytes));
  assert.equal(folderTensor(join(slug, 'q8'), `${KEPT}.scales`), undefined);
  const m = JSON.parse(readFileSync(join(slug, 'q8/manifest.json'), 'utf8')) as {
    quant: Record<string, unknown>; tensors: { dtype: string }[];
  };
  assert.equal(m.quant.keep, KEEP);
  assert.equal(m.quant.keptMatrices, 1);
  assert.ok(m.tensors.some((t) => t.dtype === 'q8'));
});

test('--check --keep skips the kept matrix and passes on the others', { skip: !present }, () => {
  const dir = models('keep-check', false);
  const slug = join(dir, SLUG);
  assert.equal(tool(dir, '--keep', KEEP, SLUG).status, 0);
  assert.equal(tool(dir, '--check', '--keep', KEEP, SLUG).status, 0);
});
