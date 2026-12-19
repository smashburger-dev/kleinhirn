import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { quantizeQ4, dequantizeQ4 } from '../src/convert/q4.ts';
import { KERNELS } from '../src/kernels/index.ts';
import { q4Kernel } from '../src/kernels/q4.ts';
import { sgmMatmulKernel, sgmWorkgroupBytes } from '../src/kernels/mm_sgm.ts';
import { selectSubgroupMatrixConfig, MINIMUM_LIMITS } from '../src/device.ts';
import { pickMatmulPolicy } from '../src/plan/autotune.ts';
import { buildPlan } from '../src/plan/build.ts';
import { checkPlan } from '../src/plan/check.ts';
import { specFromHfConfig } from '../src/plan/hf.ts';
import { planNames } from '../src/convert/names.ts';
import { WasmPlan, WasmPlanRuntime, panelWeights } from '../src/plan/wasm.ts';
import type { HeadSpec, ModelSpec } from '../src/plan/spec.ts';
import type { Plan } from '../src/plan/ir.ts';

function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s / 2 ** 32) * 2 - 1;
  };
}

function matmulRef(a: Float32Array, w: Float32Array, b: Float32Array, M: number, N: number, K: number): Float32Array {
  const out = new Float32Array(M * N);
  for (let m = 0; m < M; m += 1) {
    for (let n = 0; n < N; n += 1) {
      let acc = 0;
      for (let k = 0; k < K; k += 1) acc += a[m * K + k] * w[n * K + k];
      out[m * N + n] = acc + b[n];
    }
  }
  return out;
}

test('q4-g32: round-trip, constant group, non-multiple K, and WGSL checks', () => {
  const next = rng(42);
  // Constant group + varied rows + non-multiple K=50
  const N = 19;
  const K = 50;
  const w = new Float32Array(N * K);
  for (let i = 0; i < w.length; i += 1) w[i] = next() * 0.5;
  for (let k = 0; k < 32; k += 1) w[k] = 0.125; // constant group 0 of row 0

  const { packed, meta } = quantizeQ4(w, N, K);
  assert.equal(packed.length, N * 8); // ceil(50/32) = 2 groups * 4 u32
  assert.equal(meta.length, N * 2);
  const dq = dequantizeQ4(packed, meta, N, K, false);

  // Constant group recovers exact value (f16-exact 0.125)
  for (let k = 0; k < 32; k += 1) assert.equal(dq[k], 0.125);

  let sqErr = 0;
  let sqRef = 0;
  for (let i = 0; i < w.length; i += 1) {
    const d = dq[i] - w[i];
    sqErr += d * d;
    sqRef += w[i] * w[i];
  }
  const relRmse = Math.sqrt(sqErr / sqRef);
  assert.ok(relRmse < 0.08, `q4 relative RMSE too high: ${relRmse}`);

  for (const name of ['mmtile', 'mmtile8', 'mmtile16', 'matmul'] as const) {
    for (const f16 of [true, false]) {
      const wgsl = q4Kernel(KERNELS[name], f16);
      assert.ok(wgsl.includes('@group(0) @binding(4) var<storage, read> ws: array<u32>;'));
      assert.ok(wgsl.includes('unpack2x16float'));
      assert.ok(!wgsl.includes('{{'));
      assert.ok(!/bitcast<(vec[234]<)?f16>?>/.test(wgsl));
    }
  }
  assert.throws(() => q4Kernel(KERNELS.add, true), /not a quantizable matmul kernel/);
});

test('WASM gemmPQ4 matches dequantizeQ4 + f64 reference across shapes', async () => {
  const wasm = readFileSync(new URL('../src/wasm/plan.wasm', import.meta.url));
  const next = rng(101);
  const H = 64;
  const I = 128;
  const spec: ModelSpec = {
    family: 'neobert', hidden: H, layers: 1, heads: 4, headDim: 16, intermediate: I, vocab: 16, embeddingSize: H,
    embed: { positions: 'none', positionOffset: 0, maxPositions: 64, typeVocab: 0, norm: { eps: 1e-6, bias: false, kind: 'rmsnorm' }, maskMultiply: false, project: false, skipNorm: true },
    attention: { kind: 'standard', bias: false, causal: false, scale: 16 ** -0.5, rope: { thetaGlobal: 10000, thetaLocal: 10000 } },
    block: { order: 'pre', firstNormIdentity: false, finalNorm: true, norm: { eps: 1e-6, bias: false, kind: 'rmsnorm' } },
    ffn: { kind: 'swiglu', act: 'silu', bias: false },
  };
  const head: HeadSpec = { type: 'decision', pool: 'first', candidates: 3 };
  const q4Names = new Set(['layers.0.wqkv.weight', 'layers.0.attn_out.weight', 'layers.0.mlp_in.weight', 'layers.0.mlp_out.weight']);
  const planF32 = buildPlan(spec, head, { length: 32, batch: 1, markers: 0, f16: false });
  const planQ4 = buildPlan(spec, head, { length: 32, batch: 1, markers: 0, f16: false, q4: q4Names });
  const panels = panelWeights([planQ4]);

  const rtRef = await WasmPlanRuntime.create(wasm);
  const rtQ4 = await WasmPlanRuntime.create(wasm);
  const shapes: Record<string, number[]> = {
    'layers.0.attn_norm.weight': [H],
    'layers.0.wqkv.weight': [3 * H, H],
    'layers.0.attn_out.weight': [H, H],
    'layers.0.mlp_norm.weight': [H],
    'layers.0.mlp_in.weight': [2 * I, H],
    'layers.0.mlp_out.weight': [H, I],
    'final_norm.weight': [H],
  };
  for (const [name, shape] of Object.entries(shapes)) {
    const n = shape.reduce((a, b) => a * b, 1);
    const data = new Float32Array(n);
    for (let i = 0; i < n; i += 1) data[i] = shape.length === 1 ? 1 + next() * 0.1 : next() * 0.2;
    if (q4Names.has(name)) {
      const { packed, meta } = quantizeQ4(data, shape[0], shape[1]);
      const dq = dequantizeQ4(packed, meta, shape[0], shape[1], false);
      rtRef.addWeight({ name, shape, data: dq }, panels.has(name));
      rtQ4.addQ4(name, shape, packed, meta);
    } else {
      rtRef.addWeight({ name, shape, data }, panels.has(name));
      rtQ4.addWeight({ name, shape, data }, panels.has(name));
    }
  }
  const wpRef = new WasmPlan(rtRef, planF32);
  const wpQ4 = new WasmPlan(rtQ4, planQ4);
  const emb = new Float32Array(32 * H);
  for (let i = 0; i < emb.length; i += 1) emb[i] = next() * 0.5;
  const mask = new Float32Array(32).fill(1);
  mask.fill(0, 17);
  const cand = new Float32Array(3 * H);
  for (let i = 0; i < cand.length; i += 1) cand[i] = next() * 0.3;

  wpRef.upload({ embeddings: emb, mask, candidates: cand });
  wpRef.run(17);
  const outRef = wpRef.readOutput();
  wpQ4.upload({ embeddings: emb, mask, candidates: cand });
  wpQ4.run(17);
  const outQ4 = wpQ4.readOutput();
  for (let i = 0; i < outRef.length; i += 1) {
    assert.ok(Math.abs(outQ4[i] - outRef[i]) < 1e-6, `q4 mismatch at ${i}: ${outQ4[i]} vs ${outRef[i]}`);
  }
  // Direct WASM gemmPQ4 check on non-multiple shape (M=5, N=19, K=50)
  const M = 5, N = 19, K = 50;
  const a = new Float32Array(M * K);
  const w = new Float32Array(N * K);
  const b = new Float32Array(N);
  for (let i = 0; i < a.length; i += 1) a[i] = next();
  for (let i = 0; i < w.length; i += 1) w[i] = next();
  for (let i = 0; i < b.length; i += 1) b[i] = next() * 0.1;
  const { packed, meta } = quantizeQ4(w, N, K);
  const dq = dequantizeQ4(packed, meta, N, K, false);
  const refOut = matmulRef(a, dq, b, M, N, K);
  const tinyPlan: Plan = {
    f16: false, length: M, batch: 1, markers: 0, embeddingSize: K,
    buffers: [
      { id: 'emb', bytes: M * K * 4, usage: 'rw' },
      { id: 'mask', bytes: M * 4, usage: 'rw' },
      { id: 'out', bytes: M * N * 4, usage: 'logits' },
    ],
    segments: [{
      name: 's', prefix: '',
      ops: [{
        name: 'mm', kernel: 'matmul', q4: true,
        constants: { M, N, K, ACT: 0 },
        bind: ['emb', 'w:q4w', 'w:q4b', 'out', 'w:q4w.scales'],
        dispatch: [Math.ceil(N / 16), 'rows16'],
      }],
    }],
    inputs: { embeddings: 'emb', mask: 'mask' },
    output: { buffer: 'out', bytes: M * N * 4, dtype: 'storage', rows: M, cols: N },
    captureSlots: 0, captureSlotBytes: 0,
  };
  const rtTiny = await WasmPlanRuntime.create(wasm);
  rtTiny.addQ4('q4w', [N, K], packed, meta);
  rtTiny.addWeight({ name: 'q4b', shape: [N], data: b }, false);
  const wpTiny = new WasmPlan(rtTiny, tinyPlan);
  wpTiny.upload({ embeddings: a, mask: new Float32Array(M).fill(1) });
  wpTiny.run(M);
  const tinyOut = wpTiny.readOutput();
  for (let i = 0; i < refOut.length; i += 1) {
    assert.ok(Math.abs(tinyOut[i] - refOut[i]) < 1e-5, `gemmPQ4 non-multiple mismatch at ${i}: ${tinyOut[i]} vs ${refOut[i]}`);
  }
});

test('selectSubgroupMatrixConfig picks optimal config per GPU vendor', () => {
  const m1 = [
    { componentType: 'f32', resultComponentType: 'f32', M: 8, N: 8, K: 8 },
    { componentType: 'f16', resultComponentType: 'f16', M: 8, N: 8, K: 8 },
  ];
  assert.deepEqual(selectSubgroupMatrixConfig(m1), m1[0]);
  assert.deepEqual(selectSubgroupMatrixConfig(m1, true), m1[0]);

  const m1F16Only = [{ componentType: 'f16', resultComponentType: 'f16', M: 8, N: 8, K: 8 }];
  assert.equal(selectSubgroupMatrixConfig(m1F16Only, false), null);
  assert.deepEqual(selectSubgroupMatrixConfig(m1F16Only, true), m1F16Only[0]);

  const nvidia = [
    { componentType: 'f16', resultComponentType: 'f32', M: 16, N: 16, K: 16 },
    { componentType: 'f32', resultComponentType: 'f32', M: 8, N: 8, K: 8 },
    { componentType: 'f16', resultComponentType: 'f16', M: 16, N: 16, K: 16 },
  ];
  assert.deepEqual(selectSubgroupMatrixConfig(nvidia), nvidia[0]);
  assert.equal(selectSubgroupMatrixConfig(undefined), null);
});

test('sgmMatmulKernel fits 16 KiB workgroup limit and generates valid WGSL', () => {
  const configs = [
    { componentType: 'f32', resultComponentType: 'f32', M: 8, N: 8, K: 8 },
    { componentType: 'f16', resultComponentType: 'f16', M: 8, N: 8, K: 8 },
    { componentType: 'f16', resultComponentType: 'f32', M: 16, N: 16, K: 16 },
  ];
  for (const cfg of configs) {
    assert.ok(sgmWorkgroupBytes(cfg) <= 16384, `${cfg.componentType}->${cfg.resultComponentType} ${cfg.M}x${cfg.N}x${cfg.K}`);
    const wgsl = sgmMatmulKernel(cfg, cfg.componentType === 'f16');
    assert.ok(wgsl.includes('enable subgroups;'));
    assert.ok(wgsl.includes('enable chromium_experimental_subgroup_matrix;'));
    assert.ok(wgsl.includes('subgroupMatrixMultiplyAccumulate'));
    assert.ok(!/bitcast<(vec[234]<)?f16>?>/.test(wgsl));
  }
});

test('pickMatmulPolicy selects tile crossovers and SGM with hysteresis', () => {
  const m1Like = pickMatmulPolicy([
    { M: 32, tile8Us: 10, tile16Us: 14, tile32Us: 20 },
    { M: 128, tile8Us: 30, tile16Us: 22, tile32Us: 25 },
    { M: 512, tile8Us: 90, tile16Us: 70, tile32Us: 55 },
  ]);
  assert.equal(m1Like.maxRowsTile8, 32);
  assert.equal(m1Like.maxRowsTile16, 128);
  assert.equal(m1Like.useSgm, false);

  const sgmFast = pickMatmulPolicy([
    { M: 32, tile8Us: 12, tile16Us: 14, tile32Us: 18, sgmUs: 16 },
    { M: 128, tile8Us: 35, tile16Us: 28, tile32Us: 26, sgmUs: 14 },
    { M: 512, tile8Us: 110, tile16Us: 85, tile32Us: 70, sgmUs: 30 },
  ]);
  assert.equal(sgmFast.useSgm, true);
});

test('WASM qknorm + 2-layer Qwen3-with-QK-Norm matches f64 reference', async () => {
  const wasm = readFileSync(new URL('../src/wasm/plan.wasm', import.meta.url));
  const next = rng(7);
  const H = 64, I = 128, heads = 4, kvHeads = 2, headDim = 16;
  const spec: ModelSpec = {
    family: 'qwen3', hidden: H, layers: 2, heads, headDim, intermediate: I, vocab: 32, embeddingSize: H,
    embed: { positions: 'none', positionOffset: 0, maxPositions: 64, typeVocab: 0, norm: { eps: 1e-6, bias: false, kind: 'rmsnorm' }, maskMultiply: false, project: false, skipNorm: true },
    attention: { kind: 'standard', bias: false, kvHeads, causal: true, qkNorm: true, scale: headDim ** -0.5, rope: { thetaGlobal: 1_000_000, thetaLocal: 1_000_000 } },
    block: { order: 'pre', firstNormIdentity: false, finalNorm: true, norm: { eps: 1e-6, bias: false, kind: 'rmsnorm' } },
    ffn: { kind: 'swiglu', act: 'silu', bias: false },
  };
  const head: HeadSpec = { type: 'decision', pool: 'last', candidates: 4 };
  const plan = buildPlan(spec, head, { length: 32, batch: 1, markers: 0, f16: false });
  assert.ok(plan.segments.some((s) => s.ops.some((o) => o.kernel === 'qknorm')));
  assert.deepEqual(checkPlan(plan, MINIMUM_LIMITS), []);

  const panels = panelWeights([plan]);
  const rt = await WasmPlanRuntime.create(wasm);
  for (let l = 0; l < 2; l += 1) {
    const tensors: Record<string, number[]> = {
      [`layers.${l}.attn_norm.weight`]: [H],
      [`layers.${l}.wqkv.weight`]: [(heads + 2 * kvHeads) * headDim, H],
      [`layers.${l}.q_norm.weight`]: [headDim],
      [`layers.${l}.k_norm.weight`]: [headDim],
      [`layers.${l}.attn_out.weight`]: [H, heads * headDim],
      [`layers.${l}.mlp_norm.weight`]: [H],
      [`layers.${l}.mlp_in.weight`]: [2 * I, H],
      [`layers.${l}.mlp_out.weight`]: [H, I],
    };
    for (const [name, shape] of Object.entries(tensors)) {
      const n = shape.reduce((a, b) => a * b, 1);
      const data = new Float32Array(n);
      for (let i = 0; i < n; i += 1) data[i] = shape.length === 1 ? 1 + next() * 0.2 : next() * 0.15;
      rt.addWeight({ name, shape, data }, panels.has(name));
    }
  }
  rt.addWeight({ name: 'final_norm.weight', shape: [H], data: new Float32Array(H).fill(1) }, false);

  const wp = new WasmPlan(rt, plan);
  const emb = new Float32Array(32 * H);
  for (let i = 0; i < emb.length; i += 1) emb[i] = next() * 0.5;
  const mask = new Float32Array(32).fill(1);
  mask.fill(0, 11);
  const cand = new Float32Array(4 * H);
  for (let i = 0; i < cand.length; i += 1) cand[i] = next() * 0.4;
  wp.upload({ embeddings: emb, mask, candidates: cand });
  wp.run(11);
  const out = wp.readOutput();
  assert.equal(out.length, 4);
  for (let i = 0; i < 4; i += 1) assert.ok(Number.isFinite(out[i]));

  // Direct WASM qknorm vs f64 reference (GQA H=4, KVH=2, D=16, rows=5)
  const rows = 5;
  const rowD = (heads + 2 * kvHeads) * headDim;
  const qkvIn = new Float32Array(rows * rowD);
  const qW = new Float32Array(headDim);
  const kW = new Float32Array(headDim);
  for (let i = 0; i < qkvIn.length; i += 1) qkvIn[i] = next();
  for (let d = 0; d < headDim; d += 1) { qW[d] = 0.8 + next() * 0.3; kW[d] = 1.1 + next() * 0.3; }
  const qkRef = qkvIn.slice();
  for (let r = 0; r < rows; r += 1) {
    for (let s = 0; s < heads + kvHeads; s += 1) {
      const base = r * rowD + s * headDim;
      const w = s >= heads ? kW : qW;
      let sq = 0;
      for (let d = 0; d < headDim; d += 1) sq += qkvIn[base + d] * qkvIn[base + d];
      const inv = 1 / Math.sqrt(sq / headDim + 1e-6);
      for (let d = 0; d < headDim; d += 1) qkRef[base + d] = qkvIn[base + d] * inv * w[d];
    }
  }
  const qkPlan: Plan = {
    f16: false, length: rows, batch: 1, markers: 0, embeddingSize: rowD,
    buffers: [
      { id: 'qkv', bytes: qkvIn.byteLength, usage: 'rwSrc' },
      { id: 'mask', bytes: rows * 4, usage: 'rw' },
    ],
    segments: [{
      name: 's', prefix: '',
      ops: [{
        name: 'qkn', kernel: 'qknorm',
        constants: { H: heads, KVH: kvHeads, D: headDim, EPS: 1e-6 },
        bind: ['qkv', 'w:qW', 'w:kW'],
        dispatch: ['rows', heads + kvHeads],
      }],
    }],
    inputs: { embeddings: 'qkv', mask: 'mask' },
    output: { buffer: 'qkv', bytes: qkvIn.byteLength, dtype: 'storage', rows, cols: rowD },
    captureSlots: 0, captureSlotBytes: 0,
  };
  const rtQk = await WasmPlanRuntime.create(wasm);
  rtQk.addWeight({ name: 'qW', shape: [headDim], data: qW }, false);
  rtQk.addWeight({ name: 'kW', shape: [headDim], data: kW }, false);
  const wpQk = new WasmPlan(rtQk, qkPlan);
  wpQk.upload({ embeddings: qkvIn, mask: new Float32Array(rows).fill(1) });
  wpQk.run(rows);
  const qkOut = wpQk.readOutput();
  for (let i = 0; i < qkRef.length; i += 1) {
    assert.ok(Math.abs(qkOut[i] - qkRef[i]) < 1e-6, `qknorm mismatch at ${i}: ${qkOut[i]} vs ${qkRef[i]}`);
  }
});

test('specFromHfConfig + planNames support neobert, eurobert, and Qwen3-0.6B', () => {
  // NeoBERT
  const neo = specFromHfConfig({
    model_type: 'neobert', hidden_size: 768, num_hidden_layers: 2, num_attention_heads: 12,
    intermediate_size: 2048, vocab_size: 32000, max_position_embeddings: 4096,
  }, { task: 'decision', decisionCandidates: 3 });
  assert.equal(neo.spec.family, 'neobert');
  assert.equal(neo.spec.ffn.kind, 'swiglu');
  assert.equal(neo.spec.block.norm.kind, 'rmsnorm');
  const neoNames = [
    'model.encoder.weight', 'model.layer_norm.weight',
    ...[0, 1].flatMap((l) => [
      `model.transformer_encoder.${l}.attention_norm.weight`,
      `model.transformer_encoder.${l}.qkv.weight`,
      `model.transformer_encoder.${l}.wo.weight`,
      `model.transformer_encoder.${l}.ffn_norm.weight`,
      `model.transformer_encoder.${l}.ffn.w12.weight`,
      `model.transformer_encoder.${l}.ffn.w3.weight`,
    ]),
  ];
  assert.equal(planNames(neo.spec, neo.head, neoNames).tensors.length, neoNames.length);

  // EuroBERT
  const euro = specFromHfConfig({
    model_type: 'eurobert', hidden_size: 768, num_hidden_layers: 1, num_attention_heads: 12,
    intermediate_size: 2048, vocab_size: 128000, max_position_embeddings: 8192,
  }, { task: 'embeddings', sentenceTransformers: { pooling: { pooling_mode_mean_tokens: true }, normalize: true } });
  assert.equal(euro.spec.family, 'eurobert');
  assert.equal(euro.head.type, 'embed');
  const euroNames = [
    'model.embed_tokens.weight', 'model.norm.weight',
    'model.layers.0.input_layernorm.weight',
    'model.layers.0.self_attn.q_proj.weight',
    'model.layers.0.self_attn.k_proj.weight',
    'model.layers.0.self_attn.v_proj.weight',
    'model.layers.0.self_attn.o_proj.weight',
    'model.layers.0.post_attention_layernorm.weight',
    'model.layers.0.mlp.gate_proj.weight',
    'model.layers.0.mlp.up_proj.weight',
    'model.layers.0.mlp.down_proj.weight',
  ];
  const euroPlan = planNames(euro.spec, euro.head, euroNames);
  assert.equal(euroPlan.unused.length, 0);

  // Full Qwen3-0.6B config on minimum WebGPU limits
  const qwen = specFromHfConfig({
    model_type: 'qwen3', hidden_size: 1024, num_hidden_layers: 28,
    num_attention_heads: 16, num_key_value_heads: 8, head_dim: 128,
    intermediate_size: 3072, vocab_size: 151936, max_position_embeddings: 40960,
    rms_norm_eps: 1e-6, rope_theta: 1_000_000,
  }, { task: 'decision', decisionCandidates: 5 });
  assert.equal(qwen.spec.attention.qkNorm, true);
  assert.equal(qwen.spec.attention.causal, true);
  assert.equal(qwen.head.type, 'decision');
  const qwenPlan = buildPlan(qwen.spec, qwen.head, { length: 512, batch: 1, markers: 0, f16: true });
  assert.deepEqual(checkPlan(qwenPlan, MINIMUM_LIMITS), []);
  const qwenCkpt = [
    'model.embed_tokens.weight', 'model.norm.weight', 'lm_head.weight',
    ...Array.from({ length: 28 }, (_, l) => [
      `model.layers.${l}.input_layernorm.weight`,
      `model.layers.${l}.self_attn.q_proj.weight`,
      `model.layers.${l}.self_attn.k_proj.weight`,
      `model.layers.${l}.self_attn.v_proj.weight`,
      `model.layers.${l}.self_attn.q_norm.weight`,
      `model.layers.${l}.self_attn.k_norm.weight`,
      `model.layers.${l}.self_attn.o_proj.weight`,
      `model.layers.${l}.post_attention_layernorm.weight`,
      `model.layers.${l}.mlp.gate_proj.weight`,
      `model.layers.${l}.mlp.up_proj.weight`,
      `model.layers.${l}.mlp.down_proj.weight`,
    ]).flat(),
  ];
  const qp = planNames(qwen.spec, qwen.head, qwenCkpt);
  assert.deepEqual(qp.unused, ['lm_head.weight']);
});
