// R5 W1: the WASM host decodes a q8 tensor to f32 as w = fround(f32(q) * f32(s)), one scale per 32
// consecutive k of a row, the last group of a row may be shorter; f16 tensors convert exactly.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { tensorF32 } from '../src/wasm-plan-host.ts';
import { halfBitsToFloat32 } from '../src/half.ts';
import type { Op, Plan } from '../src/plan/ir.ts';
import { WasmPlanRuntime } from '../src/plan/wasm.ts';
import type { TensorDesc } from '../src/weights.ts';

const WASM = readFileSync(new URL('../src/wasm/plan.wasm', import.meta.url));

const desc = (dtype: string, shape: number[], name = 'w'): TensorDesc => ({ name, dtype, shape, shard: 0, offset: 0, byteLength: 0 });

test('q8 decodes per 32-group scale, the short last group included', () => {
  const N = 2;
  const K = 40; // groups of 32 and 8
  const q = new Int8Array(N * K);
  for (let i = 0; i < q.length; i += 1) q[i] = ((i * 37) % 255) - 127;
  // f16 scales of row 0 (groups 0, 1) and row 1: 0.5, 2^-11, 1.25, 3.0
  const scales = new Uint16Array([0x3800, 0x2000, 0x3d00, 0x4200]);
  const out = tensorF32(desc('q8', [N, K]), q.buffer, scales.buffer);
  const s = halfBitsToFloat32(scales);
  for (let n = 0; n < N; n += 1) {
    for (let k = 0; k < K; k += 1) {
      const want = Math.fround(q[n * K + k] * s[n * 2 + (k >> 5)]);
      assert.equal(out[n * K + k], want, `[${n}, ${k}]`);
    }
  }
  assert.equal(out.length, N * K);
});

test('q8 rejects scales of another size', () => {
  const q = new Int8Array(4 * 33);
  assert.throws(() => tensorF32(desc('q8', [4, 33]), q.buffer, new Uint16Array(4).buffer), /q8 sizes/);
});

test('f16 converts exactly and f32 is the bytes', () => {
  const h = new Uint16Array([0x3c00, 0xc000, 0x0001]);
  assert.deepEqual([...tensorF32(desc('f16', [3]), h.buffer)], [...halfBitsToFloat32(h)]);
  const f = new Float32Array([0.1, -2.5]);
  assert.deepEqual([...tensorF32(desc('f32', [2]), f.buffer)], [...f]);
});

// R5 W2: GEMM_PQ (int8 panels, each 16-column panel decoded into the scratch block) gives the bits of
// the f32 panels that the W1 decode stores for the same w = fround(q * s). Shapes: a column tail,
// a short last k group (K = 70), a row tail.
for (const [N, K, M] of [[37, 70, 7], [16, 32, 4], [40, 64, 9]] as const) {
  test(`int8 matmul N=${N} K=${K} M=${M} equals the f32 panels bit for bit`, async () => {
    const G = Math.ceil(K / 32);
    let seed = 777;
    const rnd = (): number => { seed = (seed * 1103515245 + 12345) >>> 0; return seed / 4294967296 * 2 - 1; };
    const q = Int8Array.from({ length: N * K }, () => Math.round(rnd() * 127));
    // f16 scales in [2^-8, 2^-3): exponents 7 to 10, random mantissas
    const s = halfBitsToFloat32(Uint16Array.from({ length: N * G }, () => 0x1c00 + Math.floor((rnd() + 1) * 0x1000)));
    const W = Float32Array.from(q, (v, i) => Math.fround(v * s[Math.floor(i / K) * G + ((i % K) >> 5)]));
    const B = Float32Array.from({ length: N }, () => rnd());
    const A = Float32Array.from({ length: M * K }, () => rnd() * 2);
    const run = async (int8: boolean): Promise<Float32Array> => {
      const rt = await WasmPlanRuntime.create(WASM);
      if (int8) rt.addQ8('w', [N, K], q, s);
      else rt.addWeight({ name: 'w', shape: [N, K], data: W }, true);
      rt.addWeight({ name: 'b', shape: [N], data: B }, false);
      const op: Op = { name: 'mm', kernel: 'mmtile', constants: { M, N, K, ACT: 0 },
        bind: int8 ? ['a', 'w:w', 'w:b', 'c', 'w:w.scales'] : ['a', 'w:w', 'w:b', 'c'],
        dispatch: [1, 'rows32'], q8: int8 };
      const plan: Plan = {
        f16: false, length: M, batch: 1, markers: 0, embeddingSize: 1,
        buffers: [{ id: 'mask', bytes: 4 * M, usage: 'rw' }, { id: 'a', bytes: 4 * M * K, usage: 'rw' },
          { id: 'c', bytes: 4 * M * N, usage: 'rw' }],
        segments: [{ name: 's', prefix: '', ops: [op] }],
        inputs: { embeddings: 'mask', mask: 'mask' },
        output: { buffer: 'c', bytes: 4 * M * N, dtype: 'f32', rows: M * N, cols: 1 },
        captureSlots: 0, captureSlotBytes: 0,
      };
      const wp = rt.plan(plan);
      wp.view('a').set(A);
      wp.run(M);
      return Float32Array.from(wp.view('c').subarray(0, M * N));
    };
    const c1 = await run(false);
    const c2 = await run(true);
    assert.deepEqual(new Uint32Array(c2.buffer), new Uint32Array(c1.buffer));
    // and the values are the matmul (not two equal wrong results)
    for (let m = 0; m < M; m += 1) {
      for (let n = 0; n < N; n += 1) {
        let want = B[n];
        for (let k = 0; k < K; k += 1) want += A[m * K + k] * W[n * K + k];
        assert.ok(Math.abs(c2[m * N + n] - want) <= 1e-4 * Math.max(1, Math.abs(want)), `[${m}, ${n}]`);
      }
    }
  });
}
