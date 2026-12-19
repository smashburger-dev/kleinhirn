// Engine v2 Sprint 1c-1 unit & integration tests:
//   - pool MODE=2 (last valid token, B=1, B=2, all-masked row) in WASM vs f64
//   - Prefill-Only Decision Mode + sparse lm_head (dynamic [C, H] candidates)
//   - Progressive WebGPU subgroups WGSL transforms (raw & compacted)
//   - Combined Arena + flash2 activation VRAM savings across L512/L1024 models

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { KERNELS, wgsl } from '../src/kernels/index.ts';
import { withSubgroups } from '../src/kernels/subgroups.ts';
import { assertArenaValid, compileArena, planPinned } from '../src/plan/arena.ts';
import { buildPlan, ropeTable, validateSegments } from '../src/plan/build.ts';
import { checkPlan } from '../src/plan/check.ts';
import { PlanExecutor } from '../src/plan/executor.ts';
import type { Plan } from '../src/plan/ir.ts';
import { specFromJuliaManifest, type HeadSpec, type ModelSpec } from '../src/plan/spec.ts';
import { panelWeights, WasmPlanRuntime } from '../src/plan/wasm.ts';
import { compactWgsl } from '../tools/wgsl_compact.ts';
import { createMockGpu, installGpuGlobals } from './helpers/mock-gpu.ts';
import { JULIA_SPEC } from './helpers/plan-trace.ts';

const WASM = readFileSync(new URL('../src/wasm/plan.wasm', import.meta.url));

let seed = 31415;
const rand = (): number => {
  seed = (seed * 1103515245 + 12345) >>> 0;
  return (seed / 4294967296) * 2 - 1;
};
const randArr = (n: number, s = 0.5): Float32Array<ArrayBuffer> =>
  Float32Array.from({ length: n }, () => rand() * s) as Float32Array<ArrayBuffer>;

function close(got: ArrayLike<number>, want: ArrayLike<number>, what: string, tol = 3e-5): void {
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

test('pool MODE=2 (last valid token) matches f64 for B=1, B=2, and all-masked row', async () => {
  const L = 7;
  const N = 13;
  const batch = 2;
  const rt = await WasmPlanRuntime.create(WASM);
  const plan: Plan = {
    f16: false, length: L, batch, markers: 0, embeddingSize: N,
    buffers: [
      { id: 'x', bytes: batch * L * N * 4, usage: 'rw' },
      { id: 'mask', bytes: batch * L * 4, usage: 'rw' },
      { id: 'out', bytes: batch * N * 4, usage: 'logits' },
    ],
    segments: [{
      name: 's', prefix: '',
      ops: [{ name: 'pool', kernel: 'pool', constants: { L, N, MODE: 2 }, bind: ['x', 'mask', 'out'], dispatch: [1, batch] }],
    }],
    inputs: { embeddings: 'x', mask: 'mask' },
    output: { buffer: 'out', bytes: batch * N * 4, dtype: 'f32', rows: batch, cols: N },
    captureSlots: 0, captureSlotBytes: 0,
  };
  const wp = rt.plan(plan);
  const x = randArr(batch * L * N, 2);
  const mask = new Float32Array(batch * L) as Float32Array<ArrayBuffer>;
  mask.fill(1, 0, 5); // batch 0: last valid is 4
  // batch 1: all masked -> zeros
  wp.upload({ embeddings: x, mask });
  wp.run(batch * L);
  const got = wp.readOutput();
  const want = new Float32Array(batch * N);
  want.set(x.subarray(4 * N, 5 * N), 0);
  close(got, want, 'pool last', 0);

  // Also test batch 1 with valid last index 6
  mask.fill(1, L, L + 7);
  wp.upload({ embeddings: x, mask });
  wp.run(batch * L);
  const got2 = wp.readOutput();
  want.set(x.subarray((L + 6) * N, (L + 7) * N), N);
  close(got2, want, 'pool last b1', 0);
});

test('withSubgroups transforms raw and compacted WGSL cleanly without races or f16 bitcasts', () => {
  for (const kind of ['layernorm', 'rmsnorm', 'flash2'] as const) {
    for (const f16 of [false, true]) {
      const raw = wgsl(KERNELS[kind], f16);
      const compact = compactWgsl(raw);
      for (const [label, src] of [['raw', raw], ['compact', compact]] as const) {
        const out = withSubgroups(kind, src);
        assert.ok(out.includes('enable subgroups;'), `${kind} ${label} f16=${f16}: enable subgroups`);
        assert.ok(!/bitcast<(vec[234]<)?f16>?>/.test(out), `${kind} ${label}: no f16 bitcast`);
        if (kind === 'flash2') {
          assert.ok(out.includes('subgroupShuffleXor(x,4u)'), `${kind} ${label}: shuffle 4`);
          assert.ok(!/fn rowMax8\([^)]*\)\s*->\s*f32\s*\{[^}]*workgroupBarrier/.test(out), `${kind} ${label}: no barrier in rowMax8`);
          assert.ok(!/fn rowSum8\([^)]*\)\s*->\s*f32\s*\{[^}]*workgroupBarrier/.test(out), `${kind} ${label}: no barrier in rowSum8`);
        } else {
          assert.ok(out.includes('subgroupAdd(v)'), `${kind} ${label}: subgroupAdd`);
          assert.ok(out.includes('let t=red[0]+red[1];'), `${kind} ${label}: intact red[0] inside redSum64`);
          const afterCompute = out.slice(out.indexOf('@compute'));
          assert.ok(!afterCompute.includes('red[0]'), `${kind} ${label}: no leftover red[0] in body`);
          assert.ok(afterCompute.includes('_rt1'), `${kind} ${label}: _rt1 used`);
          if (kind === 'layernorm') assert.ok(afterCompute.includes('_rt2'), `${kind} ${label}: _rt2 used`);
        }
      }
    }
  }
});

test('Prefill-Only Decision Mode + sparse lm_head (Qwen3-shape 2L) matches f64 in WASM and builds in WebGPU', async () => {
  installGpuGlobals();
  const L = 32;
  const valid = 23;
  const H = 32;
  const heads = 4;
  const kvh = 2;
  const D = 16;
  const I = 48;
  const C = 5;
  const qDim = heads * D;
  const rowD = qDim + 2 * kvh * D;
  const spec: ModelSpec = {
    family: 'qwen3', hidden: H, layers: 2, heads, headDim: D, intermediate: I,
    vocab: 151936, embeddingSize: H,
    embed: { positions: 'none', positionOffset: 0, maxPositions: 32768, typeVocab: 0, norm: { eps: 1e-6, bias: false, kind: 'rmsnorm' }, maskMultiply: false, project: false, skipNorm: true },
    attention: { kind: 'standard', bias: false, kvHeads: kvh, causal: true, scale: D ** -0.5, rope: { thetaGlobal: 1000000, thetaLocal: 1000000 } },
    block: { order: 'pre', firstNormIdentity: false, finalNorm: true, norm: { eps: 1e-6, bias: false, kind: 'rmsnorm' } },
    ffn: { kind: 'swiglu', act: 'silu', bias: false },
  };
  const head: HeadSpec = { type: 'decision', pool: 'last', candidates: C };
  const plan = buildPlan(spec, head, { length: L, batch: 1, markers: 0, f16: false });
  validateSegments(plan.segments, new Set(plan.buffers.map((b) => b.id)));
  assert.deepEqual(checkPlan(plan, {}), []);
  // Verify flash2 was chosen automatically for causal Qwen3!
  assert.ok(plan.segments.some((s) => s.ops.some((o) => o.kernel === 'flash2')), 'causal plan uses flash2');
  assert.ok(!plan.buffers.some((b) => b.id === 'scores'), 'flash2 eliminates scores buffer');
  assert.equal(plan.inputs.candidates, 'candW');
  assert.equal(plan.buffers.find((b) => b.id === 'candW')!.bytes, C * H * 4);

  // Mock WebGPU PlanExecutor build & encode
  const { device } = createMockGpu();
  const tensors = new Map<string, GPUBuffer>();
  for (const op of plan.segments.flatMap((s) => s.ops)) {
    for (const id of op.bind) {
      if (id.startsWith('w:') && !tensors.has(id.slice(2))) {
        tensors.set(id.slice(2), device.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE }));
      }
    }
  }
  const ex = new PlanExecutor(device, plan, tensors, undefined, { arena: true, subgroups: true });
  ex.upload({ embeddings: randArr(L * H), mask: new Float32Array(L).fill(1), candidates: randArr(C * H) });
  ex.submit(false, { seqLen: valid });
  ex.destroy();

  // End-to-end WASM SIMD parity vs f64 JS reference
  const weights = new Map<string, { shape: number[]; data: Float32Array }>();
  weights.set('final_norm.weight', { shape: [H], data: randArr(H, 1) });
  for (let l = 0; l < 2; l += 1) {
    weights.set(`layers.${l}.attn_norm.weight`, { shape: [H], data: randArr(H, 1) });
    weights.set(`layers.${l}.wqkv.weight`, { shape: [rowD, H], data: randArr(rowD * H, 0.25) });
    weights.set(`layers.${l}.attn_out.weight`, { shape: [H, qDim], data: randArr(H * qDim, 0.25) });
    weights.set(`layers.${l}.mlp_norm.weight`, { shape: [H], data: randArr(H, 1) });
    weights.set(`layers.${l}.mlp_in.weight`, { shape: [2 * I, H], data: randArr(2 * I * H, 0.25) });
    weights.set(`layers.${l}.mlp_out.weight`, { shape: [H, I], data: randArr(H * I, 0.25) });
  }
  const rt = await WasmPlanRuntime.create(WASM);
  const panels = panelWeights([plan]);
  for (const [n, w] of weights) rt.addWeight({ name: n, ...w }, panels.has(n));
  const wp = rt.plan(plan, true);
  const emb = randArr(L * H, 0.5);
  const mask = new Float32Array(L) as Float32Array<ArrayBuffer>;
  mask.fill(1, 0, valid);
  const cand = randArr(C * H, 0.5);
  wp.upload({ embeddings: emb, mask, candidates: cand });
  wp.run(valid);
  const got = wp.readOutput();

  // Reference forward
  const cossin = ropeTable(L, 1000000, D);
  const rms = (x: Float64Array, wn: string): Float64Array => {
    const w = weights.get(wn)!.data;
    const o = new Float64Array(x.length);
    for (let r = 0; r < valid; r += 1) {
      let sq = 0;
      for (let d = 0; d < H; d += 1) sq += x[r * H + d] ** 2;
      const inv = 1 / Math.sqrt(sq / H + 1e-6);
      for (let d = 0; d < H; d += 1) o[r * H + d] = x[r * H + d] * inv * w[d];
    }
    return o;
  };
  const mm = (x: Float64Array, wn: string, N: number, K: number): Float64Array => {
    const w = weights.get(wn)!.data;
    const o = new Float64Array(L * N);
    for (let r = 0; r < valid; r += 1) {
      for (let n = 0; n < N; n += 1) {
        let s = 0;
        for (let k = 0; k < K; k += 1) s += x[r * K + k] * w[n * K + k];
        o[r * N + n] = s;
      }
    }
    return o;
  };
  const x = Float64Array.from(emb);
  const gqa = heads / kvh;
  for (let l = 0; l < 2; l += 1) {
    const nA = rms(x, `layers.${l}.attn_norm.weight`);
    const qkv = mm(nA, `layers.${l}.wqkv.weight`, rowD, H);
    for (let i = 0; i < valid; i += 1) {
      for (let s = 0; s < heads + kvh; s += 1) {
        for (let d = 0; d < D / 2; d += 1) {
          const idx = i * rowD + s * D;
          const a = qkv[idx + d];
          const b = qkv[idx + d + D / 2];
          const co = cossin[i * 2 * D + d];
          const si = cossin[i * 2 * D + D + d];
          qkv[idx + d] = a * co - b * si;
          qkv[idx + d + D / 2] = b * co + a * si;
        }
      }
    }
    const ctx = new Float64Array(L * qDim);
    for (let i = 0; i < valid; i += 1) {
      for (let h = 0; h < heads; h += 1) {
        const kh = Math.floor(h / gqa);
        const sc = new Float64Array(i + 1);
        let mx = -Infinity;
        for (let j = 0; j <= i; j += 1) {
          let s = 0;
          for (let d = 0; d < D; d += 1) s += qkv[i * rowD + h * D + d] * qkv[j * rowD + (heads + kh) * D + d];
          sc[j] = s * D ** -0.5;
          if (sc[j] > mx) mx = sc[j];
        }
        let sum = 0;
        for (let j = 0; j <= i; j += 1) { sc[j] = Math.exp(sc[j] - mx); sum += sc[j]; }
        for (let d = 0; d < D; d += 1) {
          let acc = 0;
          for (let j = 0; j <= i; j += 1) acc += (sc[j] / sum) * qkv[j * rowD + (heads + kvh + kh) * D + d];
          ctx[i * qDim + h * D + d] = acc;
        }
      }
    }
    const ao = mm(ctx, `layers.${l}.attn_out.weight`, H, qDim);
    for (let i = 0; i < valid * H; i += 1) x[i] += ao[i];
    const nF = rms(x, `layers.${l}.mlp_norm.weight`);
    const mid = mm(nF, `layers.${l}.mlp_in.weight`, 2 * I, H);
    const gate = new Float64Array(L * I);
    for (let r = 0; r < valid; r += 1) {
      for (let j = 0; j < I; j += 1) {
        const v = mid[r * 2 * I + j];
        gate[r * I + j] = (v / (1 + Math.exp(-v))) * mid[r * 2 * I + I + j];
      }
    }
    const fo = mm(gate, `layers.${l}.mlp_out.weight`, H, I);
    for (let i = 0; i < valid * H; i += 1) x[i] += fo[i];
  }
  const xf = rms(x, 'final_norm.weight');
  const want = new Float32Array(C);
  for (let c = 0; c < C; c += 1) {
    let s = 0;
    for (let d = 0; d < H; d += 1) s += xf[(valid - 1) * H + d] * cand[c * H + d];
    want[c] = s;
  }
  close(got, want, 'Qwen3 decision sparse lm_head');
});

test('Arena + flash2 activation VRAM savings on ModernBERT, Julia-1, and Qwen3-0.6B', () => {
  const modern1024: ModelSpec = {
    family: 'modernbert', hidden: 768, layers: 22, heads: 12, headDim: 64, intermediate: 1152,
    vocab: 50368, embeddingSize: 768,
    embed: { positions: 'none', positionOffset: 0, maxPositions: 8192, typeVocab: 0, norm: { eps: 1e-5, bias: false }, maskMultiply: false, project: false },
    attention: { kind: 'standard', bias: false, scale: 64 ** -0.5, rope: { thetaGlobal: 160000, thetaLocal: 10000 }, window: { half: 64, globalEvery: 3 } },
    block: { order: 'pre', firstNormIdentity: true, finalNorm: true, norm: { eps: 1e-5, bias: false } },
    ffn: { kind: 'geglu', act: 'gelu', bias: false },
  };
  const qwen3: ModelSpec = {
    family: 'qwen3', hidden: 1024, layers: 28, heads: 16, headDim: 128, intermediate: 3072,
    vocab: 151936, embeddingSize: 1024,
    embed: { positions: 'none', positionOffset: 0, maxPositions: 32768, typeVocab: 0, norm: { eps: 1e-6, bias: false, kind: 'rmsnorm' }, maskMultiply: false, project: false, skipNorm: true },
    attention: { kind: 'standard', bias: false, kvHeads: 8, causal: true, scale: 128 ** -0.5, rope: { thetaGlobal: 1000000, thetaLocal: 1000000 } },
    block: { order: 'pre', firstNormIdentity: false, finalNorm: true, norm: { eps: 1e-6, bias: false, kind: 'rmsnorm' } },
    ffn: { kind: 'swiglu', act: 'silu', bias: false },
  };
  const cases = [
    { name: 'Julia-1 L512 f16', ...specFromJuliaManifest(JULIA_SPEC), length: 512, markers: 20, f16: true },
    { name: 'ModernBERT-base L1024 f16', spec: modern1024, head: { type: 'embed' as const, pool: 'mean' as const, steps: [], normalize: false }, length: 1024, markers: 0, f16: true },
    { name: 'Qwen3-0.6B L512 decision(C=5) f16', spec: qwen3, head: { type: 'decision' as const, pool: 'last' as const, candidates: 5 }, length: 512, markers: 0, f16: true },
  ];
  const lines: string[] = [];
  for (const c of cases) {
    const plan = buildPlan(c.spec, c.head, { length: c.length, batch: 1, markers: c.markers, f16: c.f16 });
    const allOps = plan.segments.flatMap((s) => s.ops);
    const arena = compileArena(allOps, plan.buffers, planPinned(plan));
    assertArenaValid(allOps, arena);
    const pct = ((1 - arena.physicalBytes / arena.logicalBytes) * 100).toFixed(1);
    lines.push(`${c.name}: ${(arena.logicalBytes / 1048576).toFixed(2)} -> ${(arena.physicalBytes / 1048576).toFixed(2)} MiB (-${pct}%, ${plan.buffers.length} -> ${arena.slots.length} bufs)`);
  }
  // Qwen3-0.6B has NO scores buffer at all!
  const qp = buildPlan(qwen3, { type: 'decision', pool: 'last', candidates: 5 }, { length: 512, batch: 1, markers: 0, f16: true });
  assert.ok(!qp.buffers.some((b) => b.id === 'scores'));
  console.log('\n[Arena + flash2 activation VRAM]\n' + lines.map((l) => '  ' + l).join('\n'));
});
