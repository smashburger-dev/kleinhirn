// R5 webgpuQ8 'decode': q8Decode with a fake GPUDevice. The buffers, pipelines, bind groups and
// dispatches are recorded; the bits are checked on the GPU (the decode kernel's own test is in
// tests/r5_wgsl.test.ts), so here: sizes, names, destroyed buffers, manifest dtypes, dispatch counts.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { q8Decode } from '../src/kernels/q8decode.ts';
import type { LoadedWeights, Manifest } from '../src/weights.ts';

const g = globalThis as Record<string, unknown>;
g.GPUBufferUsage ??= { STORAGE: 0x80, COPY_DST: 0x8, COPY_SRC: 0x4 };

type FakeBuffer = { size: number; usage: number; destroyed: boolean; destroy: () => void };

function fakeDevice() {
  const buffers: FakeBuffer[] = [];
  const codes: string[] = [];
  const pipelines: { K: number }[] = [];
  const binds: { entries: { binding: number; resource: { buffer: FakeBuffer } }[] }[] = [];
  const dispatches: [number, number][] = [];
  const device = {
    createBuffer({ size, usage }: { size: number; usage: number }): FakeBuffer {
      const b: FakeBuffer = { size, usage, destroyed: false, destroy() { b.destroyed = true; } };
      buffers.push(b);
      return b;
    },
    createShaderModule({ code }: { code: string }) {
      codes.push(code);
      return { code };
    },
    createComputePipeline({ compute }: { compute: { constants: { K: number } } }) {
      const p = { K: compute.constants.K };
      pipelines.push(p);
      return { getBindGroupLayout: () => ({}), ...p };
    },
    createBindGroup(desc: (typeof binds)[number]) {
      binds.push(desc);
      return desc;
    },
    createCommandEncoder() {
      return {
        beginComputePass() {
          return {
            setPipeline() {}, setBindGroup() {},
            dispatchWorkgroups(x: number, y: number) { dispatches.push([x, y]); },
            end() {},
          };
        },
        finish() { return {}; },
      };
    },
    queue: { submit() {}, async onSubmittedWorkDone() {} },
  };
  return { device: device as unknown as GPUDevice, buffers, codes, pipelines, binds, dispatches };
}

// two q8 matrices (K = 64 and K = 96, one with a scales entry each), one f16 vector
const tensor = (name: string, dtype: string, shape: number[], extra = {}) => ({
  name, dtype, shape, shard: 0, offset: 0, byteLength: 0, ...extra,
});

function fixture(f16Only = false) {
  const mf = {
    format: 'kleinhirn-weights-2', tensors: [
      tensor('a.q8', 'q8', [8, 64]),
      tensor('a.q8.scales', 'f16', [8, 2], { scalesOf: 'a.q8' }),
      tensor('b.q8', 'q8', [4, 96]),
      tensor('b.q8.scales', 'f16', [4, 3], { scalesOf: 'b.q8' }),
      tensor('ln.weight', 'f16', [64]),
    ],
  } as unknown as Manifest;
  if (f16Only) mf.tensors = mf.tensors.slice(4);
  const fake = fakeDevice();
  const sized: [string, number][] = [['a.q8', 512], ['a.q8.scales', 32], ['b.q8', 384], ['b.q8.scales', 24], ['ln.weight', 128]];
  const tensors = new Map<string, GPUBuffer>();
  for (const [name, size] of sized) {
    if (f16Only && name !== 'ln.weight') continue;
    const b: FakeBuffer = { size, usage: 0, destroyed: false, destroy() { b.destroyed = true; } };
    tensors.set(name, b as unknown as GPUBuffer);
  }
  const weights = {
    manifest: mf, tensors, words: undefined, downloadBytes: 0,
    gpuBytes: f16Only ? 128 : 1080,
    timing: { fetchMs: 0, bodyMs: 0, sha256Ms: 0, uploadMs: 0, embedJoinMs: 0, wordsFetchMs: 0, wordsSha256Ms: 0 },
  } as unknown as LoadedWeights;
  return { mf, fake, weights, original: new Map(tensors) as unknown as Map<string, FakeBuffer> };
}

test('q8Decode f16: new f16 buffers, scales freed, manifest dtypes f16, gpuBytes exact', async () => {
  const { mf, fake, weights, original } = fixture();
  await q8Decode(fake.device, weights, true);
  // N * K * 2 bytes per matrix
  assert.equal(weights.tensors.get('a.q8')!.size, 8 * 64 * 2);
  assert.equal(weights.tensors.get('b.q8')!.size, 4 * 96 * 2);
  assert.equal(weights.tensors.has('a.q8.scales'), false);
  assert.equal(weights.tensors.has('b.q8.scales'), false);
  // the f16 vector is the same buffer
  assert.equal(weights.tensors.get('ln.weight'), original.get('ln.weight'));
  for (const old of ['a.q8', 'a.q8.scales', 'b.q8', 'b.q8.scales']) assert.equal(original.get(old)!.destroyed, true, old);
  assert.equal(original.get('ln.weight')!.destroyed, false);
  // the new buffers are storage buffers, the outputs of the decode
  assert.equal(weights.tensors.get('a.q8')!.usage, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
  // gpuBytes: 128 (ln.weight) + 1024 + 768
  assert.equal(weights.gpuBytes, 128 + 1024 + 768);
  assert.deepEqual(mf.tensors.map((t) => [t.name, t.dtype]), [
    ['a.q8', 'f16'], ['a.q8.scales', 'f16'], ['b.q8', 'f16'], ['b.q8.scales', 'f16'], ['ln.weight', 'f16'],
  ]);
  assert.equal(mf.tensors.filter((t) => t.dtype === 'q8').length, 0);
  assert.match(fake.codes[0], /enable f16/);
  // one pipeline per K, one dispatch per matrix: ceil(N * K / 4 / 64) words groups
  assert.deepEqual(fake.pipelines.map((p) => p.K), [64, 96]);
  assert.deepEqual(fake.dispatches, [[Math.ceil(8 * 64 / 4 / 64), 1], [Math.ceil(4 * 96 / 4 / 64), 1]]);
  // the bind group: 0 = new buffer, 1 = the q8 buffer, 4 = the scales buffer
  const e = fake.binds[0].entries;
  assert.deepEqual(e.map((x) => x.binding), [0, 1, 4]);
  assert.equal(e[0].resource.buffer, weights.tensors.get('a.q8'));
  assert.equal(e[1].resource.buffer, original.get('a.q8'));
  assert.equal(e[2].resource.buffer, original.get('a.q8.scales'));
  assert.equal(typeof weights.timing.decodeMs, 'number');
});

test('q8Decode f32: storage f32, 4 bytes per value, f32 dtypes', async () => {
  const { mf, fake, weights } = fixture();
  await q8Decode(fake.device, weights, false);
  assert.equal(weights.tensors.get('a.q8')!.size, 8 * 64 * 4);
  assert.equal(weights.tensors.get('b.q8')!.size, 4 * 96 * 4);
  assert.equal(weights.gpuBytes, 128 + 2048 + 1536);
  assert.deepEqual(mf.tensors.filter((t) => t.dtype === 'q8').map((t) => t.name), []);
  assert.equal(mf.tensors[0].dtype, 'f32');
  assert.equal(mf.tensors[4].dtype, 'f16'); // the f16 vector is not touched by the decode
  assert.doesNotMatch(fake.codes[0], /enable f16/);
});

test('q8Decode: a manifest without q8 tensors dispatches nothing', async () => {
  const { fake, weights } = fixture(true);
  await q8Decode(fake.device, weights, true);
  assert.deepEqual(fake.dispatches, []);
  assert.equal(weights.gpuBytes, 128);
  assert.equal(typeof weights.timing.decodeMs, 'number');
});

test('q8Decode: groups above 65535 split into two dimensions', async () => {
  const fake = fakeDevice();
  const mf = { format: 'kleinhirn-weights-2', tensors: [
    tensor('big.q8', 'q8', [262144, 64]), tensor('big.q8.scales', 'f16', [262144, 2], { scalesOf: 'big.q8' }),
  ] } as unknown as Manifest;
  const tensors = new Map<string, GPUBuffer>([
    ['big.q8', { size: 262144 * 64, destroy() {} } as unknown as GPUBuffer],
    ['big.q8.scales', { size: 262144 * 2 * 2, destroy() {} } as unknown as GPUBuffer],
  ]);
  const weights = { manifest: mf, tensors, gpuBytes: 0, timing: {} } as unknown as LoadedWeights;
  await q8Decode(fake.device, weights, true);
  // words = 262144 * 64 / 4 = 4194304, groups = 65536
  assert.deepEqual(fake.dispatches, [[65535, 2]]);
});

test('q8Decode: K not a multiple of 4 throws', async () => {
  const fake = fakeDevice();
  const mf = { format: 'kleinhirn-weights-2', tensors: [
    tensor('odd.q8', 'q8', [4, 6]), tensor('odd.q8.scales', 'f16', [4, 1], { scalesOf: 'odd.q8' }),
  ] } as unknown as Manifest;
  const tensors = new Map<string, GPUBuffer>([
    ['odd.q8', { size: 24, destroy() {} } as unknown as GPUBuffer],
    ['odd.q8.scales', { size: 8, destroy() {} } as unknown as GPUBuffer],
  ]);
  const weights = { manifest: mf, tensors, gpuBytes: 0, timing: {} } as unknown as LoadedWeights;
  await assert.rejects(q8Decode(fake.device, weights, true), /K must be a multiple of 4/);
});
