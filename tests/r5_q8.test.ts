// R5 stage 1: int8 quantization of the matmul weights (src/convert/q8.ts), gate G2 vectors:
// rint ties, zero groups, a short last group, scales in the f16 subnormal range, negatives.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Q8_GROUP, Q8_NAMES, quantizeQ8, rintHalfEven } from '../src/convert/q8.ts';

const f16Value = (bits: number): number => {
  const u = new Uint16Array([bits]);
  return new Float16Array(u.buffer)[0];
};

const f16Bits = (x: number): number => {
  const h = new Float16Array([x]);
  return new Uint16Array(h.buffer)[0];
};

// Deterministic values in [-3, 3) (LCG, no randomness in the test).
function lcg(n: number, seed: number): Float32Array {
  const out = new Float32Array(n);
  let s = seed;
  for (let i = 0; i < n; i += 1) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    out[i] = Math.fround((s / 2 ** 32) * 6 - 3);
  }
  return out;
}

test('rintHalfEven rounds ties to the even integer', () => {
  assert.equal(rintHalfEven(0.5), 0);
  assert.equal(rintHalfEven(1.5), 2);
  assert.equal(rintHalfEven(2.5), 2);
  assert.equal(rintHalfEven(3.5), 4);
  assert.equal(rintHalfEven(-0.5), 0);
  assert.equal(rintHalfEven(-1.5), -2);
  assert.equal(rintHalfEven(-2.5), -2);
  assert.equal(rintHalfEven(2.4999), 2);
  assert.equal(rintHalfEven(2.5000001), 3);
  assert.equal(rintHalfEven(-3.7), -4);
  assert.equal(rintHalfEven(127), 127);
});

test('a group of zeros gets scale 1.0 (bits 0x3c00) and zero codes', () => {
  const { q, scales } = quantizeQ8(new Float32Array(32), 1, 32);
  assert.equal(scales.length, 1);
  assert.equal(scales[0], 0x3c00);
  assert.ok(q.every((v) => v === 0));
});

test('a value at a .5 tie of w / s rounds to even', () => {
  // amax 15.875 gives s = f16(15.875 / 127) = 0.125 exactly (bits 0x3000).
  const w = new Float32Array(32);
  w.set([15.875, 0.3125, -0.3125, 0.1875, 0.4375, 0.0625, -0.0625]);
  const { q, scales } = quantizeQ8(w, 1, 32);
  assert.equal(scales[0], 0x3000);
  assert.equal(q[0], 127);
  assert.equal(q[1], 2); // 2.5
  assert.equal(q[2], -2); // -2.5
  assert.equal(q[3], 2); // 1.5
  assert.equal(q[4], 4); // 3.5
  assert.equal(q[5], 0); // 0.5
  assert.equal(q[6], 0); // -0.5
});

test('a short last group gets its own scale (K = 40)', () => {
  const w = new Float32Array(40);
  w.fill(1.0, 0, 32);
  w.set([8, 0.5, -0.5, 0, 0, 0, 0, 0], 32);
  const { q, scales } = quantizeQ8(w, 1, 40);
  assert.equal(scales.length, 2);
  assert.equal(scales[0], f16Bits(1 / 127));
  const s1 = f16Value(scales[1]);
  assert.equal(scales[1], f16Bits(8 / 127));
  assert.equal(q[32], 127); // 8 / s1
  assert.equal(q[33], 8); // 0.5 / s1 = 7.94
  assert.equal(q[34], -8); // -0.5 / s1
  assert.ok(Math.abs(s1 - 8 / 127) < 8 / 127 / 1000);
});

test('an amax that gives an f16 subnormal scale (127 * 2^-20 gives s = 2^-20, bits 0x0010)', () => {
  const amax = 127 * 2 ** -20;
  const w = new Float32Array(32);
  w.set([amax, 2 ** -21, -1.5 * 2 ** -20]);
  const { q, scales } = quantizeQ8(w, 1, 32);
  assert.equal(scales[0], 0x0010);
  assert.equal(f16Value(0x0010), 2 ** -20);
  assert.equal(q[0], 127);
  assert.equal(q[1], 0); // 0.5 ties to 0
  assert.equal(q[2], -2); // -1.5 ties to -2
});

test('an amax too small for f16 rounds to a zero scale, which becomes 1.0', () => {
  const w = new Float32Array(32);
  w[0] = 1e-9;
  w[1] = -1e-9;
  const { q, scales } = quantizeQ8(w, 1, 32);
  assert.equal(scales[0], 0x3c00);
  assert.ok(q.every((v) => v === 0));
});

test('negative values quantize symmetrically and clamp stays inside [-127, 127]', () => {
  const N = 3;
  const K = 70;
  const w = lcg(N * K, 12345);
  const { q, scales } = quantizeQ8(w, N, K);
  const G = Math.ceil(K / Q8_GROUP);
  assert.equal(scales.length, N * G);
  for (let n = 0; n < N; n += 1) {
    for (let g = 0; g < G; g += 1) {
      const k0 = g * Q8_GROUP;
      const k1 = Math.min(K, k0 + Q8_GROUP);
      const s = f16Value(scales[n * G + g]);
      let top = 0;
      for (let k = k0; k < k1; k += 1) {
        const v = q[n * K + k];
        assert.ok(v >= -127 && v <= 127);
        top = Math.max(top, Math.abs(v));
        const w0 = w[n * K + k];
        assert.ok(Math.abs(w0 - v * s) <= s / 2 + 1e-9, `row ${n} k ${k}`);
      }
      assert.equal(top, 127, `largest code of group ${g} in row ${n}`);
    }
  }
});

test('Q8_NAMES matches the encoder matmul weights and nothing else', () => {
  for (const name of [
    'layers.0.qkv.weight', 'layers.11.attn_out.weight', 'layers.0.ffn_in.weight', 'layers.2.ffn_out.weight',
    'layers.0.wqkv.weight', 'layers.1.mlp_in.weight', 'layers.1.mlp_out.weight',
    'conv.weight', 'embeddings.project.weight',
  ]) {
    assert.ok(Q8_NAMES.test(name), name);
  }
  for (const name of [
    'head.classifier.weight', 'head.qkv.weight', 'embeddings.word.weight', 'layers.0.pos_key',
    'layers.0.pos_key.weight', 'layers.0.pos_query.weight', 'layers.0.attn_ln.weight',
    'layers.0.qkv.bias', 'conv.ln.weight', 'embeddings.position.weight',
  ]) {
    assert.ok(!Q8_NAMES.test(name), name);
  }
});
