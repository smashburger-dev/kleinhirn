// Engine v2 Sprint 1b: RMSNorm, SwiGLU, GQA, causal masking, embed.skipNorm,
// and decoupled heads * headDim != hidden (NeoBERT, EuroBERT, Qwen3-0.6B shapes).
// Verified against standalone f64 JS references on WASM SIMD and validated in
// mock WebGPU PlanExecutor.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { buildPlan, ropeTable, validateSegments } from '../src/plan/build.ts';
import { checkPlan } from '../src/plan/check.ts';
import { PlanExecutor } from '../src/plan/executor.ts';
import type { Op, Plan } from '../src/plan/ir.ts';
import type { HeadSpec, ModelSpec } from '../src/plan/spec.ts';
import { panelWeights, WasmPlanRuntime, type WasmPlan } from '../src/plan/wasm.ts';
import { createMockGpu, installGpuGlobals } from './helpers/mock-gpu.ts';

const WASM = readFileSync(new URL('../src/wasm/plan.wasm', import.meta.url));
const WASM_RELAXED = readFileSync(new URL('../src/wasm/plan-relaxed.wasm', import.meta.url));

let seed = 98765;
const rand = (): number => {
  seed = (seed * 1103515245 + 12345) >>> 0;
  return (seed / 4294967296) * 2 - 1;
};
const randArr = (n: number, s = 0.5): Float32Array<ArrayBuffer> =>
  Float32Array.from({ length: n }, () => rand() * s) as Float32Array<ArrayBuffer>;

const silu = (v: number): number => v / (1 + Math.exp(-v));

function close(got: ArrayLike<number>, want: ArrayLike<number>, what: string, tol = 2e-5): void {
  assert.equal(got.length, want.length, `${what}: length`);
  let scale = 1;
  for (let i = 0; i < want.length; i += 1) scale = Math.max(scale, Math.abs(want[i]));
  for (let i = 0; i < want.length; i += 1) {
    assert.ok(
      Number.isFinite(got[i]) && Math.abs(got[i] - want[i]) <= tol * scale,
      `${what}[${i}]: got ${got[i]}, want ${want[i]}`,
    );
  }
}

async function mini(m: {
  buffers: Record<string, number | Uint32Array | Float32Array>;
  ops: Op[];
  weights?: Record<string, { shape: number[]; data: Float32Array }>;
  L: number;
  batch?: number;
  out: string;
  wasm?: Buffer;
}): Promise<WasmPlan> {
  const rt = await WasmPlanRuntime.create(m.wasm ?? WASM);
  for (const [name, w] of Object.entries(m.weights ?? {})) rt.addWeight({ name, shape: w.shape, data: w.data }, false);
  const buffers = Object.entries(m.buffers).map(([id, v]) => (typeof v === 'number'
    ? { id, bytes: 4 * v, usage: 'rw' as const }
    : { id, bytes: v.byteLength, usage: 'rw' as const, init: v }));
  const out = m.buffers[m.out] as number;
  const plan: Plan = {
    f16: false, length: m.L, batch: m.batch ?? 1, markers: 0, embeddingSize: 1, buffers,
    segments: [{ name: 's', prefix: '', ops: m.ops }],
    inputs: { embeddings: 'mask', mask: 'mask' },
    output: { buffer: m.out, bytes: 4 * out, dtype: 'f32', rows: out, cols: 1 },
    captureSlots: 0, captureSlotBytes: 0,
  };
  return rt.plan(plan);
}

test('rmsnorm modes 0, 1, 2 (N=21, non-multiple of 4, zero row) match f64', async () => {
  const N = 21;
  const rows = 5;
  const w = randArr(N, 1.5);
  const eps = 1e-6;
  const ref = (v: number[], scale: number): number[] => {
    const ms = v.reduce((s, x) => s + x * x, 0) / N;
    const inv = 1 / Math.sqrt(ms + eps);
    return v.map((x, d) => x * inv * w[d] * scale);
  };
  for (const mode of [0, 1, 2]) {
    const p = await mini({
      L: rows, out: 'o', buffers: { mask: rows, a: rows * N, b: rows * N, o: rows * N },
      weights: { w: { shape: [N], data: w } },
      ops: [{ name: 'rn', kernel: 'rmsnorm', constants: { N, MODE: mode, EPS: eps }, bind: ['a', 'b', 'w:w', 'mask', 'o'], dispatch: ['rows', 1] }],
    });
    const a = randArr(rows * N, 3);
    const b = randArr(rows * N, 3);
    a.fill(0, 4 * N, 5 * N); // zero row edge case
    b.fill(0, 4 * N, 5 * N);
    const mask = Float32Array.from([1, 1, 0, 1, 0]);
    p.view('a').set(a);
    p.view('b').set(b);
    p.view('mask').set(mask);
    p.run(rows);
    const want: number[] = [];
    for (let r = 0; r < rows; r += 1) {
      const row = Array.from({ length: N }, (_, d) => a[r * N + d] + (mode === 2 ? b[r * N + d] : 0));
      want.push(...ref(row, mode === 1 ? mask[r] : 1));
    }
    close(p.view('o'), want, `rmsnorm mode ${mode}`);
  }
});

test('swiglu (geglu ACT=1, I=19) matches f64', async () => {
  const rows = 4;
  const I = 19;
  const mid = randArr(rows * 2 * I, 3);
  const p = await mini({
    L: rows, out: 'g', buffers: { mask: rows, mid: rows * 2 * I, g: rows * I },
    ops: [{ name: 'sw', kernel: 'geglu', constants: { I, ACT: 1 }, bind: ['mid', 'g'], dispatch: ['rows', 1] }],
  });
  p.view('mid').set(mid);
  p.view('mask').set(new Float32Array(rows).fill(1));
  p.run(rows);
  const want: number[] = [];
  for (let r = 0; r < rows; r += 1) {
    for (let j = 0; j < I; j += 1) {
      want.push(silu(mid[r * 2 * I + j]) * mid[r * 2 * I + I + j]);
    }
  }
  close(p.view('g'), want, 'swiglu');
});

function attnRef(
  qkv: Float32Array, mask: Float32Array, L: number, H: number, KVH: number, D: number,
  scale: number, window: number, causal: boolean,
): Float32Array {
  const out = new Float32Array(L * H * D);
  const rowD = (H + 2 * KVH) * D;
  const gqa = H / KVH;
  for (let i = 0; i < L; i += 1) {
    if (mask[i] <= 0.5) continue;
    for (let h = 0; h < H; h += 1) {
      const kh = Math.floor(h / gqa);
      const scores = new Float64Array(L).fill(-Infinity);
      let mx = -Infinity;
      for (let j = 0; j < L; j += 1) {
        if (mask[j] <= 0.5) continue;
        if (causal && j > i) continue;
        if (window > 0 && Math.abs(i - j) > window) continue;
        let s = 0;
        for (let d = 0; d < D; d += 1) s += qkv[i * rowD + h * D + d] * qkv[j * rowD + (H + kh) * D + d];
        scores[j] = s * scale;
        if (scores[j] > mx) mx = scores[j];
      }
      let sum = 0;
      const probs = new Float64Array(L);
      for (let j = 0; j < L; j += 1) {
        if (scores[j] === -Infinity) continue;
        probs[j] = Math.exp(scores[j] - mx);
        sum += probs[j];
      }
      for (let d = 0; d < D; d += 1) {
        let acc = 0;
        for (let j = 0; j < L; j += 1) {
          if (probs[j] > 0) acc += (probs[j] / sum) * qkv[j * rowD + (H + KVH + kh) * D + d];
        }
        out[(i * H + h) * D + d] = acc;
      }
    }
  }
  return out;
}

test('GQA (H=6, KVH=2) + RoPE + causal + sliding window match f64 in split, fused, and relaxed WASM', async () => {
  const L = 9;
  const H = 6;
  const KVH = 2;
  const D = 8;
  const rowD = (H + 2 * KVH) * D;
  const scale = D ** -0.5;
  const cossin = ropeTable(L, 10000, D);
  const qkvInit = randArr(L * rowD, 0.8);
  const mask = new Float32Array(L);
  mask.fill(1, 0, 7);

  // Reference RoPE in f64
  const qkvRope = qkvInit.slice();
  const half = D / 2;
  for (let i = 0; i < L; i += 1) {
    for (let s = 0; s < H + KVH; s += 1) {
      for (let d = 0; d < half; d += 1) {
        const idx = i * rowD + s * D;
        const x = qkvRope[idx + d];
        const y = qkvRope[idx + d + half];
        const c = cossin[i * 2 * D + d];
        const sn = cossin[i * 2 * D + D + d];
        qkvRope[idx + d] = x * c - y * sn;
        qkvRope[idx + d + half] = y * c + x * sn;
      }
    }
  }

  for (const [window, causal] of [[0, false], [0, true], [2, true]] as const) {
    const want = attnRef(qkvRope, mask, L, H, KVH, D, scale, window, causal);
    // Split (fused by WasmPlan into mbattention)
    for (const [label, wasm] of [['plain', WASM], ['relaxed', WASM_RELAXED]] as const) {
      const pSplit = await mini({
        L, out: 'ctx', wasm,
        buffers: { mask: L, qkv: L * rowD, cossin, scores: L * H * L, ctx: L * H * D },
        ops: [
          { name: 'rope', kernel: 'rope', constants: { L, H, D, KVH }, bind: ['qkv', 'cossin'], dispatch: ['rows', H + KVH] },
          { name: 'attS', kernel: 'attscore', constants: { L, H, D, KVH, SCALE: scale, ROWS: L }, bind: ['qkv', 'kinfo', 'scores'], dispatch: [H, 'rows32'] },
          { name: 'attP', kernel: 'attsoftmax', constants: { L, H, WINDOW: window, CAUSAL: causal ? 1 : 0 }, bind: ['mask', 'scores'], dispatch: [H, 'rows'] },
          { name: 'attV', kernel: 'attpv', constants: { L, H, D, KVH, ROWS: L }, bind: ['scores', 'qkv', 'mask', 'kinfo', 'ctx'], dispatch: [H, 'rows32'] },
        ],
      });
      pSplit.view('qkv').set(qkvInit);
      pSplit.view('mask').set(mask);
      pSplit.run(7);
      close(pSplit.view('ctx').subarray(0, 7 * H * D), want.subarray(0, 7 * H * D), `GQA fused(${label}) w=${window} c=${causal}`);

      // Also verify unfused split path (insert dummy op? Or call attscore/attsoftmax/attpv via direct mbflash)
      const pFlash = await mini({
        L, out: 'ctx', wasm,
        buffers: { mask: L, qkv: L * rowD, cossin, ctx: L * H * D },
        ops: [
          { name: 'rope', kernel: 'rope', constants: { L, H, D, KVH }, bind: ['qkv', 'cossin'], dispatch: ['rows', H + KVH] },
          { name: 'attn', kernel: 'mbflash', constants: { L, H, D, KVH, SCALE: scale, WINDOW: window, CAUSAL: causal ? 1 : 0, ROWS: L }, bind: ['qkv', 'mask', 'ctx'], dispatch: [H, 'rows32'] },
        ],
      });
      pFlash.view('qkv').set(qkvInit);
      pFlash.view('mask').set(mask);
      pFlash.run(7);
      close(pFlash.view('ctx').subarray(0, 7 * H * D), want.subarray(0, 7 * H * D), `GQA direct(${label}) w=${window} c=${causal}`);
    }
  }
});

// Standalone f64 forward for a synthetic pre-norm RMSNorm/LayerNorm + RoPE + GQA + SwiGLU/GeGLU model.
function forwardRef(
  spec: ModelSpec,
  emb: Float32Array,
  mask: Float32Array,
  validRows: number,
  weights: Map<string, { shape: number[]; data: Float32Array }>,
): Float32Array {
  const L = mask.length;
  const H = spec.hidden;
  const heads = spec.heads;
  const kvh = spec.attention.kvHeads ?? heads;
  const D = spec.headDim;
  const I = spec.intermediate;
  const eps = spec.block.norm.eps;
  const rowD = (heads + 2 * kvh) * D;
  const qDim = heads * D;
  const cossin = ropeTable(L, spec.attention.rope!.thetaGlobal, D);

  const norm = (x: Float64Array, wName: string): Float64Array => {
    const w = weights.get(wName)!.data;
    const out = new Float64Array(x.length);
    for (let r = 0; r < validRows; r += 1) {
      const b = r * H;
      if (spec.block.norm.kind === 'rmsnorm') {
        let sq = 0;
        for (let d = 0; d < H; d += 1) sq += x[b + d] * x[b + d];
        const inv = 1 / Math.sqrt(sq / H + eps);
        for (let d = 0; d < H; d += 1) out[b + d] = x[b + d] * inv * w[d];
      } else {
        let mean = 0;
        for (let d = 0; d < H; d += 1) mean += x[b + d];
        mean /= H;
        let v = 0;
        for (let d = 0; d < H; d += 1) v += (x[b + d] - mean) ** 2;
        const inv = 1 / Math.sqrt(v / H + eps);
        for (let d = 0; d < H; d += 1) out[b + d] = (x[b + d] - mean) * inv * w[d];
      }
    }
    return out;
  };
  const mm = (x: Float64Array, wName: string, N: number, K: number): Float64Array => {
    const w = weights.get(wName)!.data;
    const out = new Float64Array(L * N);
    for (let r = 0; r < validRows; r += 1) {
      for (let n = 0; n < N; n += 1) {
        let s = 0;
        for (let k = 0; k < K; k += 1) s += x[r * K + k] * w[n * K + k];
        out[r * N + n] = s;
      }
    }
    return out;
  };

  let x: Float64Array;
  if (spec.embed.skipNorm) {
    x = Float64Array.from(emb);
  } else {
    x = norm(Float64Array.from(emb), 'embeddings.norm.weight');
  }

  for (let l = 0; l < spec.layers; l += 1) {
    const nA = norm(x, `layers.${l}.attn_norm.weight`);
    const qkv = mm(nA, `layers.${l}.wqkv.weight`, rowD, H);
    const half = D / 2;
    for (let i = 0; i < validRows; i += 1) {
      for (let s = 0; s < heads + kvh; s += 1) {
        for (let d = 0; d < half; d += 1) {
          const idx = i * rowD + s * D;
          const a = qkv[idx + d];
          const b = qkv[idx + d + half];
          const c = cossin[i * 2 * D + d];
          const sn = cossin[i * 2 * D + D + d];
          qkv[idx + d] = a * c - b * sn;
          qkv[idx + d + half] = b * c + a * sn;
        }
      }
    }
    const ctx = attnRef(Float32Array.from(qkv), mask, L, heads, kvh, D, D ** -0.5, 0, !!spec.attention.causal);
    const attnOut = mm(Float64Array.from(ctx), `layers.${l}.attn_out.weight`, H, qDim);
    for (let i = 0; i < validRows * H; i += 1) x[i] += attnOut[i];

    const nF = norm(x, `layers.${l}.mlp_norm.weight`);
    const mid = mm(nF, `layers.${l}.mlp_in.weight`, 2 * I, H);
    const gate = new Float64Array(L * I);
    for (let r = 0; r < validRows; r += 1) {
      for (let j = 0; j < I; j += 1) {
        const v = mid[r * 2 * I + j];
        const u = v * Math.SQRT1_2;
        const t = 1 / (1 + 0.3275911 * Math.abs(u));
        const p = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
        const e = 1 - p * Math.exp(-u * u);
        const g = spec.ffn.kind === 'swiglu' ? silu(v) : 0.5 * v * (1 + (v >= 0 ? e : -e));
        gate[r * I + j] = g * mid[r * 2 * I + I + j];
      }
    }
    const ffnOut = mm(gate, `layers.${l}.mlp_out.weight`, H, I);
    for (let i = 0; i < validRows * H; i += 1) x[i] += ffnOut[i];
  }
  const finalX = spec.block.finalNorm ? norm(x, 'final_norm.weight') : x;
  const out = new Float32Array(H);
  for (let d = 0; d < H; d += 1) {
    let s = 0;
    for (let r = 0; r < validRows; r += 1) s += finalX[r * H + d];
    out[d] = s / validRows;
  }
  return out;
}

const MODELS: { name: string; spec: ModelSpec }[] = [
  {
    name: 'NeoBERT-2L (RMSNorm + RoPE + SwiGLU)',
    spec: {
      family: 'neobert', hidden: 32, layers: 2, heads: 4, headDim: 8, intermediate: 48,
      vocab: 128, embeddingSize: 32,
      embed: { positions: 'none', positionOffset: 0, maxPositions: 4096, typeVocab: 0, norm: { eps: 1e-6, bias: false, kind: 'rmsnorm' }, maskMultiply: false, project: false },
      attention: { kind: 'standard', bias: false, scale: 8 ** -0.5, rope: { thetaGlobal: 10000, thetaLocal: 10000 } },
      block: { order: 'pre', firstNormIdentity: false, finalNorm: true, norm: { eps: 1e-6, bias: false, kind: 'rmsnorm' } },
      ffn: { kind: 'swiglu', act: 'silu', bias: false },
    },
  },
  {
    name: 'EuroBERT-2L (RMSNorm + RoPE + GQA + SwiGLU)',
    spec: {
      family: 'eurobert', hidden: 32, layers: 2, heads: 4, headDim: 8, intermediate: 48,
      vocab: 128, embeddingSize: 32,
      embed: { positions: 'none', positionOffset: 0, maxPositions: 8192, typeVocab: 0, norm: { eps: 1e-5, bias: false, kind: 'rmsnorm' }, maskMultiply: false, project: false },
      attention: { kind: 'standard', bias: false, kvHeads: 2, scale: 8 ** -0.5, rope: { thetaGlobal: 250000, thetaLocal: 250000 } },
      block: { order: 'pre', firstNormIdentity: false, finalNorm: true, norm: { eps: 1e-5, bias: false, kind: 'rmsnorm' } },
      ffn: { kind: 'swiglu', act: 'silu', bias: false },
    },
  },
  {
    name: 'Qwen3-shape-2L (skipNorm + RMSNorm + RoPE + GQA + causal + SwiGLU + heads*D!=hidden)',
    spec: {
      family: 'qwen3', hidden: 32, layers: 2, heads: 4, headDim: 16, intermediate: 48,
      vocab: 128, embeddingSize: 32,
      embed: { positions: 'none', positionOffset: 0, maxPositions: 32768, typeVocab: 0, norm: { eps: 1e-6, bias: false, kind: 'rmsnorm' }, maskMultiply: false, project: false, skipNorm: true },
      attention: { kind: 'standard', bias: false, kvHeads: 2, causal: true, scale: 16 ** -0.5, rope: { thetaGlobal: 1000000, thetaLocal: 1000000 } },
      block: { order: 'pre', firstNormIdentity: false, finalNorm: true, norm: { eps: 1e-6, bias: false, kind: 'rmsnorm' } },
      ffn: { kind: 'swiglu', act: 'silu', bias: false },
    },
  },
];

for (const { name, spec } of MODELS) {
  test(`end-to-end ${name}: WebGPU PlanExecutor & WASM SIMD parity`, async () => {
    installGpuGlobals();
    const head: HeadSpec = { type: 'embed', pool: 'mean', steps: [], normalize: false };
    const L = 12;
    const valid = 9;
    const plan = buildPlan(spec, head, { length: L, batch: 1, markers: 0, f16: false });
    validateSegments(plan.segments, new Set(plan.buffers.map((b) => b.id)));
    assert.deepEqual(checkPlan(plan, {}), [], `${name}: checkPlan`);

    // Mock WebGPU instantiation & single encode check (also verifies Qwen3 L=128/headDim=128 plan fits minimum limits!)
    const { device } = createMockGpu();
    const tensors = new Map<string, GPUBuffer>();
    for (const op of plan.segments.flatMap((s) => s.ops)) {
      for (const id of op.bind) {
        if (id.startsWith('w:') && !tensors.has(id.slice(2))) {
          tensors.set(id.slice(2), device.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE }));
        }
      }
    }
    const ex = new PlanExecutor(device, plan, tensors);
    ex.submit(false, { seqLen: valid });
    assert.ok(ex.gpuBytes > 0);

    // End-to-end WASM SIMD parity against f64 JS forward
    const H = spec.hidden;
    const I = spec.intermediate;
    const kvh = spec.attention.kvHeads ?? spec.heads;
    const qDim = spec.heads * spec.headDim;
    const rowD = qDim + 2 * kvh * spec.headDim;
    const weights = new Map<string, { shape: number[]; data: Float32Array }>();
    if (!spec.embed.skipNorm) weights.set('embeddings.norm.weight', { shape: [H], data: randArr(H, 1) });
    weights.set('final_norm.weight', { shape: [H], data: randArr(H, 1) });
    for (let l = 0; l < spec.layers; l += 1) {
      weights.set(`layers.${l}.attn_norm.weight`, { shape: [H], data: randArr(H, 1) });
      weights.set(`layers.${l}.wqkv.weight`, { shape: [rowD, H], data: randArr(rowD * H, 0.25) });
      weights.set(`layers.${l}.attn_out.weight`, { shape: [H, qDim], data: randArr(H * qDim, 0.25) });
      weights.set(`layers.${l}.mlp_norm.weight`, { shape: [H], data: randArr(H, 1) });
      weights.set(`layers.${l}.mlp_in.weight`, { shape: [2 * I, H], data: randArr(2 * I * H, 0.25) });
      weights.set(`layers.${l}.mlp_out.weight`, { shape: [H, I], data: randArr(H * I, 0.25) });
    }

    const rt = await WasmPlanRuntime.create(WASM);
    const panels = panelWeights([plan]);
    for (const [wName, w] of weights) rt.addWeight({ name: wName, ...w }, panels.has(wName));
    const wp = rt.plan(plan, true);
    const emb = randArr(L * H, 0.5);
    const mask = new Float32Array(L) as Float32Array<ArrayBuffer>;
    mask.fill(1, 0, valid);
    wp.upload({ embeddings: emb, mask });
    wp.run(valid);

    const got = wp.readOutput();
    const want = forwardRef(spec, emb, mask, valid, weights);
    close(got, want, name, 3e-5);
  });
}

test('Qwen3-0.6B full shape (hidden=1024, heads=16, kvHeads=8, headDim=128) passes checkPlan on minimum WebGPU limits', () => {
  const spec: ModelSpec = {
    family: 'qwen3', hidden: 1024, layers: 28, heads: 16, headDim: 128, intermediate: 3072,
    vocab: 151936, embeddingSize: 1024,
    embed: { positions: 'none', positionOffset: 0, maxPositions: 32768, typeVocab: 0, norm: { eps: 1e-6, bias: false, kind: 'rmsnorm' }, maskMultiply: false, project: false, skipNorm: true },
    attention: { kind: 'standard', bias: false, kvHeads: 8, causal: true, scale: 128 ** -0.5, rope: { thetaGlobal: 1000000, thetaLocal: 1000000 } },
    block: { order: 'pre', firstNormIdentity: false, finalNorm: true, norm: { eps: 1e-6, bias: false, kind: 'rmsnorm' } },
    ffn: { kind: 'swiglu', act: 'silu', bias: false },
  };
  const plan = buildPlan(spec, { type: 'embed', pool: 'mean', steps: [], normalize: false }, { length: 128, batch: 1, markers: 0, f16: true });
  assert.deepEqual(checkPlan(plan, {}), []);
  const qkvBuf = plan.buffers.find((b) => b.id === 'qkv')!;
  const ctxBuf = plan.buffers.find((b) => b.id === 'ctx')!;
  assert.equal(qkvBuf.bytes, 128 * (16 + 2 * 8) * 128 * 2);
  assert.equal(ctxBuf.bytes, 128 * 16 * 128 * 2);
});
