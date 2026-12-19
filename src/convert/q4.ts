/// <reference lib="esnext.float16" />
// Portable asymmetric 4-bit quantization (group size 32).
// Layout:
//   packed: [N, G * 4] u32 (8 unsigned nibbles [0..15] per u32, little-endian: nibble j = k offset j)
//   meta:   [N, G] u32 (low 16 bits = scale f16, high 16 bits = min f16; decoded via unpack2x16float)
// Effective bits/weight: (4 + 32/32) = 5.0 bits/weight (31.25% of f16, 56% of q8-g32).

import { rintHalfEven } from './q8.ts';

export const Q4_GROUP = 32;

const f16 = new Float16Array(1);
const f16Bits = new Uint16Array(f16.buffer);

/**
 * Asymmetric uint4 quantization per output channel n and group of Q4_GROUP consecutive k.
 * w is row-major [N, K]. Returns packed nibbles [N, G * 4] u32 and packed [scale_f16, min_f16] meta [N, G] u32.
 */
export function quantizeQ4(
  w: Float32Array, N: number, K: number,
): { packed: Uint32Array; meta: Uint32Array } {
  if (w.length !== N * K) throw new Error(`quantizeQ4: ${w.length} values for ${N}x${K}`);
  const G = Math.ceil(K / Q4_GROUP);
  const W = G * 4;
  const packed = new Uint32Array(N * W);
  const meta = new Uint32Array(N * G);
  for (let n = 0; n < N; n += 1) {
    for (let g = 0; g < G; g += 1) {
      const k0 = g * Q4_GROUP;
      const k1 = Math.min(K, k0 + Q4_GROUP);
      let wmin = Infinity;
      let wmax = -Infinity;
      for (let k = k0; k < k1; k += 1) {
        const v = w[n * K + k];
        if (!Number.isFinite(v)) throw new Error(`quantizeQ4: non-finite weight at row ${n}, k ${k}`);
        if (v < wmin) wmin = v;
        if (v > wmax) wmax = v;
      }
      f16[0] = wmin;
      const minVal = f16[0];
      const minBits = f16Bits[0];
      if (!Number.isFinite(minVal)) throw new Error(`quantizeQ4: min overflows f16 at row ${n}, group ${g}`);

      let scaleVal = 0;
      let scaleBits = 0;
      if (wmax > minVal) {
        f16[0] = (wmax - minVal) / 15;
        scaleVal = f16[0];
        scaleBits = f16Bits[0];
        if (!Number.isFinite(scaleVal)) throw new Error(`quantizeQ4: scale overflows f16 at row ${n}, group ${g}`);
        if (scaleVal === 0) scaleBits = 0;
      }
      meta[n * G + g] = (scaleBits | (minBits << 16)) >>> 0;

      const rowBase = n * W;
      for (let k = k0; k < k1; k += 1) {
        const u = scaleVal === 0
          ? 0
          : Math.min(15, Math.max(0, rintHalfEven((w[n * K + k] - minVal) / scaleVal)));
        const wi = rowBase + (k >> 3);
        const shift = (k & 7) * 4;
        packed[wi] = (packed[wi] | (u << shift)) >>> 0;
      }
    }
  }
  return { packed, meta };
}

/** Exact reference decoder matching the GPU (and optional f16 storage rounding). */
export function dequantizeQ4(
  packed: Uint32Array, meta: Uint32Array, N: number, K: number, f16Out = false,
): Float32Array {
  const G = Math.ceil(K / Q4_GROUP);
  const W = G * 4;
  if (packed.length !== N * W || meta.length !== N * G) {
    throw new Error(`dequantizeQ4: sizes do not match [${N}, ${K}]`);
  }
  const out = new Float32Array(N * K);
  const sBuf = new Float16Array(1);
  const sBits = new Uint16Array(sBuf.buffer);
  for (let n = 0; n < N; n += 1) {
    for (let g = 0; g < G; g += 1) {
      const m = meta[n * G + g];
      sBits[0] = m & 0xffff;
      const scale = sBuf[0];
      sBits[0] = (m >>> 16) & 0xffff;
      const min = sBuf[0];
      const k0 = g * Q4_GROUP;
      const k1 = Math.min(K, k0 + Q4_GROUP);
      const rowBase = n * W;
      for (let k = k0; k < k1; k += 1) {
        const u = (packed[rowBase + (k >> 3)] >>> ((k & 7) * 4)) & 15;
        const val = Math.fround(Math.fround(u * scale) + min);
        if (f16Out) {
          f16[0] = val;
          out[n * K + k] = f16[0];
        } else {
          out[n * K + k] = val;
        }
      }
    }
  }
  return out;
}
