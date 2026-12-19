/// <reference lib="esnext.float16" />
// Quantizes any kleinhirn-weights-2 f16/f32 manifest's encoder matmuls to q4-g32.
// Usage: node --import ./tests/helpers/node-hooks.mjs tools/v2_q4.ts <in/manifest.json> <outDir>

import { copyFileSync, mkdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { dirname, join, resolve } from 'node:path';
import { quantizeQ4 } from '../src/convert/q4.ts';
import { extraFields, packShards, type ShardInput } from '../src/convert/manifest.ts';
const sha256Hex = (b: Uint8Array): string => createHash('sha256').update(b).digest('hex');
import { halfBitsToFloat32 } from '../src/half.ts';
import type { Manifest, TensorDesc } from '../src/weights.ts';

const Q4_NAMES = /^(layers\.\d+\.(qkv|attn_out|ffn_in|ffn_out|wqkv|mlp_in|mlp_out)\.weight|conv\.weight|embeddings\.project\.weight)$/;

const [, , inArg, outArg] = process.argv;
if (!inArg || !outArg) {
  console.error('Usage: node --import ./tests/helpers/node-hooks.mjs tools/v2_q4.ts <in/manifest.json> <outDir>');
  process.exit(1);
}

const inManifestPath = resolve(inArg);
const inDir = dirname(inManifestPath);
const outDir = resolve(outArg);
mkdirSync(outDir, { recursive: true });

const mf = JSON.parse(readFileSync(inManifestPath, 'utf8')) as Manifest;
if (mf.format !== 'kleinhirn-weights-2') {
  throw new Error(`Expected kleinhirn-weights-2, got ${mf.format}`);
}
const shardBufs = mf.shards.map((s) => readFileSync(join(inDir, s.file)));
const items: ShardInput[] = [];
let q4Count = 0;
let inBytes = 0;
let outBytes = 0;
let source: 'f16' | 'f32' = 'f16';

for (const t of mf.tensors) {
  const raw = shardBufs[t.shard].subarray(t.offset, t.offset + t.byteLength);
  inBytes += raw.byteLength;
  if (t.dtype === 'f32') source = 'f32';
  if (Q4_NAMES.test(t.name) && t.shape.length === 2 && t.shape[1] % 32 === 0 && (t.dtype === 'f16' || t.dtype === 'f32')) {
    const copy = raw.slice();
    const f32 = t.dtype === 'f16'
      ? halfBitsToFloat32(new Uint16Array(copy.buffer, copy.byteOffset, copy.byteLength / 2))
      : new Float32Array(copy.buffer, copy.byteOffset, copy.byteLength / 4);
    const { packed, meta } = quantizeQ4(f32, t.shape[0], t.shape[1]);
    const pBytes = new Uint8Array(packed.buffer, packed.byteOffset, packed.byteLength);
    const mBytes = new Uint8Array(meta.buffer, meta.byteOffset, meta.byteLength);
    items.push({ name: t.name, dtype: 'q4', shape: t.shape, bytes: pBytes });
    items.push({
      name: `${t.name}.scales`, dtype: 'q4', shape: [t.shape[0], Math.ceil(t.shape[1] / 32)],
      bytes: mBytes, extra: { scalesOf: t.name },
    });
    q4Count += 1;
    outBytes += pBytes.byteLength + mBytes.byteLength;
  } else {
    items.push({
      name: t.name, dtype: t.dtype as 'f16' | 'f32', shape: t.shape,
      bytes: new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength),
      extra: extraFields(t),
    });
    outBytes += raw.byteLength;
  }
}

const packed = packShards(items);
const shards: { file: string; bytes: number; sha256: string }[] = [];
for (let i = 0; i < packed.shards.length; i += 1) {
  const file = `shard-${i}.bin`;
  writeFileSync(join(outDir, file), packed.shards[i]);
  shards.push({ file, bytes: packed.shards[i].byteLength, sha256: sha256Hex(packed.shards[i]) });
}

if (mf.words && existsSync(join(inDir, mf.words.file))) {
  copyFileSync(join(inDir, mf.words.file), join(outDir, mf.words.file));
}
if (mf.tokenizer && existsSync(join(inDir, mf.tokenizer))) {
  copyFileSync(join(inDir, mf.tokenizer), join(outDir, mf.tokenizer));
}

const outManifest: Manifest = {
  ...mf,
  quant: { scheme: 'q4-g32', group: 32, scaleDtype: 'f16', source },
  tensors: packed.entries as unknown as TensorDesc[],
  shards,
};
writeFileSync(join(outDir, 'manifest.json'), JSON.stringify(outManifest, null, 2) + '\n');
console.log(JSON.stringify({
  outDir,
  q4Tensors: q4Count,
  encoderWeightsMB: { in: +(inBytes / 1e6).toFixed(2), out: +(outBytes / 1e6).toFixed(2), ratio: +(outBytes / inBytes).toFixed(3) },
}, null, 2));
