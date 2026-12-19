/// <reference lib="esnext.float16" />
// int8 quantization of the encoder matmul weights (R5 workorder, decisions 1 and 2). Pure
// functions: the same rounding as convert/k28_int8_sim.py, byte for byte (gate G2).

export const Q8_GROUP = 32;

// Same pattern as Q8_NAMES in convert/k28_int8_sim.py.
export const Q8_NAMES = /^(layers\.\d+\.(qkv|attn_out|ffn_in|ffn_out|wqkv|mlp_in|mlp_out)\.weight|conv\.weight|embeddings\.project\.weight)$/;

const F16_ONE = 0x3c00;
const f16 = new Float16Array(1);
const f16Bits = new Uint16Array(f16.buffer);

// Round to the nearest integer, ties to even (numpy rint).
export function rintHalfEven(x: number): number {
  const f = Math.floor(x);
  const d = x - f; // exact for |x| < 2^52
  if (d < 0.5) return f;
  if (d > 0.5) return f + 1;
  return f % 2 === 0 ? f : f + 1;
}

// Symmetric int8 per output channel n and group of Q8_GROUP consecutive k. w is row-major [N, K].
// Returns q [N, K] and the f16 bit patterns of the scales [N, G], G = ceil(K / Q8_GROUP).
export function quantizeQ8(w: Float32Array, N: number, K: number): { q: Int8Array; scales: Uint16Array } {
  if (w.length !== N * K) throw new Error(`quantizeQ8: ${w.length} values for ${N}x${K}`);
  const G = Math.ceil(K / Q8_GROUP);
  const q = new Int8Array(N * K);
  const scales = new Uint16Array(N * G);
  for (let n = 0; n < N; n += 1) {
    for (let g = 0; g < G; g += 1) {
      const k0 = g * Q8_GROUP;
      const k1 = Math.min(K, k0 + Q8_GROUP);
      let amax = 0;
      for (let k = k0; k < k1; k += 1) {
        const a = Math.abs(w[n * K + k]);
        if (!Number.isFinite(a)) throw new Error(`quantizeQ8: non-finite weight at row ${n}, k ${k}`);
        if (a > amax) amax = a;
      }
      // Storing a float64 into a Float16Array rounds once, ties to even.
      f16[0] = amax / 127;
      let s = f16[0];
      let bits = f16Bits[0];
      if (s === 0) {
        s = 1;
        bits = F16_ONE;
      }
      if (!Number.isFinite(s)) throw new Error(`quantizeQ8: scale overflows f16 at row ${n}, group ${g}`);
      scales[n * G + g] = bits;
      for (let k = k0; k < k1; k += 1) {
        q[n * K + k] = Math.min(127, Math.max(-127, rintHalfEven(w[n * K + k] / s)));
      }
    }
  }
  return { q, scales };
}
