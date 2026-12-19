/// <reference lib="esnext.float16" />
// Converts a local Qwen/Qwen3-0.6B HF checkpoint (config.json + model.safetensors + tokenizer.json)
// into kleinhirn-weights-2 f16/ and q4/ manifests using Kleinhirn's own specFromHfConfig + planNames
// + quantizeQ4 + encodeWords pipeline. Streams individual tensors via fs.readSync so >2 GiB fp32
// checkpoints work effortlessly.
//
// Usage: node --import ./tests/helpers/node-hooks.mjs tools/v2_convert_qwen3.ts [hfDir] [outRoot]

import { closeSync, copyFileSync, mkdirSync, openSync, readFileSync, readSync, writeFileSync, existsSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join, resolve } from 'node:path';
import { planNames, type CanonicalTensor } from '../src/convert/names.ts';
import { specFromHfConfig } from '../src/plan/hf.ts';
import { quantizeQ4 } from '../src/convert/q4.ts';
import { packShards, type ShardInput } from '../src/convert/manifest.ts';
import { encodeWords } from '../src/words-encode.ts';
import { halfBitsToFloat32 } from '../src/half.ts';

const sha256Hex = (b: Uint8Array): string => createHash('sha256').update(b).digest('hex');
const Q4_NAMES = /^layers\.\d+\.(wqkv|attn_out|mlp_in|mlp_out)\.weight$/;
const toF16Bytes = (data: Float32Array): Uint8Array => {
  const h = new Float16Array(data.length);
  h.set(data);
  return new Uint8Array(h.buffer, h.byteOffset, h.byteLength);
};

interface StEntry { dtype: string; shape: number[]; data_offsets: [number, number] }

const hfDir = resolve(process.argv[2] ?? 'models/v2/qwen3-0.6b-hf');
const outRoot = resolve(process.argv[3] ?? 'models/v2/qwen3-0.6b');
const config = JSON.parse(readFileSync(join(hfDir, 'config.json'), 'utf8')) as Record<string, unknown>;
const { spec, head, task } = specFromHfConfig(config, { task: 'decision', decisionCandidates: 4 });

const fd = openSync(join(hfDir, 'model.safetensors'), 'r');
const lenBuf = Buffer.alloc(8);
readSync(fd, lenBuf, 0, 8, 0);
const headerLen = Number(lenBuf.readBigUInt64LE(0));
const headerBuf = Buffer.alloc(headerLen);
readSync(fd, headerBuf, 0, headerLen, 8);
const header = JSON.parse(headerBuf.toString('utf8')) as Record<string, StEntry>;
const dataBase = 8 + headerLen;
const names = Object.keys(header).filter((k) => k !== '__metadata__');
const plan = planNames(spec, head, names);
console.log(`Planned ${plan.tensors.length} canonical tensors (unused: ${plan.unused.join(', ') || 'none'})`);

function readTensor(name: string): Float32Array {
  const entry = header[name];
  if (!entry) throw new Error(`Missing tensor ${name}`);
  const [start, end] = entry.data_offsets;
  const len = end - start;
  const buf = Buffer.alloc(len);
  let got = 0;
  while (got < len) {
    const n = readSync(fd, buf, got, len - got, dataBase + start + got);
    if (n <= 0) throw new Error(`Short read on ${name}`);
    got += n;
  }
  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + len);
  if (entry.dtype === 'F32') return new Float32Array(ab);
  if (entry.dtype === 'F16') return halfBitsToFloat32(new Uint16Array(ab));
  if (entry.dtype === 'BF16') {
    const u16 = new Uint16Array(ab);
    const out = new Float32Array(u16.length);
    const u32 = new Uint32Array(out.buffer);
    for (let i = 0; i < u16.length; i += 1) u32[i] = u16[i] << 16;
    return out;
  }
  throw new Error(`Unsupported dtype ${entry.dtype} for ${name}`);
}

function readCanonical(t: CanonicalTensor): Float32Array {
  if (t.sources.length === 1) return readTensor(t.sources[0]);
  const parts = t.sources.map((s) => readTensor(s));
  const total = parts.reduce((acc, p) => acc + p.length, 0);
  const out = new Float32Array(total);
  let off = 0;
  for (const p of parts) { out.set(p, off); off += p.length; }
  return out;
}

const wordTensor = plan.tensors.find((t) => t.name === 'embeddings.word.weight');
if (!wordTensor) throw new Error('embeddings.word.weight missing');
const wordData = readCanonical(wordTensor);
const [vocab, width] = wordTensor.shape;
const words = await encodeWords(toF16Bytes(wordData), vocab, width, 'f16');
const wordsMeta = {
  file: 'words.bin',
  bytes: words.bytes.length,
  sha256: sha256Hex(words.bytes),
  dtype: 'f16' as const,
  rows: vocab,
  width,
  rowBytes: width * 2 + 4,
  salt: words.salt,
};

async function writeVariant(dirName: 'f16' | 'q4'): Promise<void> {
  const dir = join(outRoot, dirName);
  mkdirSync(dir, { recursive: true });
  const items: ShardInput[] = [];
  let weightBytes = 0;
  let q4Count = 0;
  for (const t of plan.tensors) {
    if (t.name === 'embeddings.word.weight') continue;
    const data = readCanonical(t);
    if (dirName === 'q4' && Q4_NAMES.test(t.name) && t.shape.length === 2 && t.shape[1] % 32 === 0) {
      const { packed, meta } = quantizeQ4(data, t.shape[0], t.shape[1]);
      const pBytes = new Uint8Array(packed.buffer, packed.byteOffset, packed.byteLength);
      const mBytes = new Uint8Array(meta.buffer, meta.byteOffset, meta.byteLength);
      items.push({ name: t.name, dtype: 'q4', shape: t.shape, bytes: pBytes });
      items.push({
        name: `${t.name}.scales`, dtype: 'q4', shape: [t.shape[0], Math.ceil(t.shape[1] / 32)],
        bytes: mBytes, extra: { scalesOf: t.name },
      });
      weightBytes += pBytes.byteLength + mBytes.byteLength;
      q4Count += 1;
    } else {
      const bytes = toF16Bytes(data);
      items.push({ name: t.name, dtype: 'f16', shape: t.shape, bytes });
      weightBytes += bytes.byteLength;
    }
  }
  const packed = packShards(items);
  const shards = packed.shards.map((bytes, i) => {
    const file = `shard-${i}.bin`;
    writeFileSync(join(dir, file), bytes);
    return { file, bytes: bytes.byteLength, sha256: sha256Hex(bytes) };
  });
  writeFileSync(join(dir, 'words.bin'), words.bytes);
  if (existsSync(join(hfDir, 'tokenizer.json'))) {
    copyFileSync(join(hfDir, 'tokenizer.json'), join(dir, 'tokenizer.json'));
  }
  const manifest = {
    format: 'kleinhirn-weights-2',
    version: 3,
    source: { repo: 'Qwen/Qwen3-0.6B' },
    encoder: {},
    spec,
    head,
    task,
    ...(dirName === 'q4' ? { quant: { scheme: 'q4-g32', group: 32, scaleDtype: 'f16', source: 'f16' } } : {}),
    tokenizer: existsSync(join(dir, 'tokenizer.json')) ? 'tokenizer.json' : undefined,
    maxLength: 4096,
    tensors: packed.entries,
    shards,
    words: wordsMeta,
  };
  writeFileSync(join(dir, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
  console.log(`[${dirName}] shards=${shards.length} q4Tensors=${q4Count} gpuWeights=${(weightBytes / 1e6).toFixed(2)} MB words=${(words.bytes.length / 1e6).toFixed(2)} MB`);
}

await writeVariant('f16');
await writeVariant('q4');
closeSync(fd);
