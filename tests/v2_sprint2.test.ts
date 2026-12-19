import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolveManifest, type Manifest } from '../src/weights.ts';
import { sgmMatmulKernel, sgmWorkgroupBytes } from '../src/kernels/mm_sgm.ts';
import { WasmPlanRuntime, panelWeights } from '../src/plan/wasm.ts';
import { buildPlan } from '../src/plan/build.ts';
import { quantizeQ4 } from '../src/convert/q4.ts';
import { tensorF32 } from '../src/wasm-plan-host.ts';
import type { HeadSpec, ModelSpec } from '../src/plan/spec.ts';

test('resolveManifest maps f16 and f32 URLs to q4 sibling', async () => {
  const dummy = { format: 'kleinhirn-weights-2', quant: { scheme: 'q4-g32', group: 32, scaleDtype: 'f16', source: 'f16' } } as Manifest;
  let seen = '';
  const fetcher = async (u: string) => { seen = u; return dummy; };
  const r1 = await resolveManifest('https://x.test/m/f16/manifest.json', 'q4', {} as Manifest, fetcher);
  assert.equal(r1.url, 'https://x.test/m/q4/manifest.json');
  assert.equal(seen, 'https://x.test/m/q4/manifest.json');
  const r2 = await resolveManifest('https://x.test/m/f32/manifest.json?v=1', 'q4', {} as Manifest, fetcher);
  assert.equal(r2.url, 'https://x.test/m/q4/manifest.json?v=1');
});

test('mm_sgm v2 direct-load edge tiles use larger BK while staying <= 16 KiB', () => {
  const cfg8 = { componentType: 'f32', resultComponentType: 'f32', M: 8, N: 8, K: 8 };
  assert.equal(sgmWorkgroupBytes(cfg8, false, '32x32'), 13312);
  assert.ok(sgmWorkgroupBytes(cfg8, false, '32x64') <= 16384);
  const code = sgmMatmulKernel(cfg8, false, 'chromium-experimental-subgroup-matrix', '32x32');
  assert.ok(code.includes('for (var k0 = 0u; k0 < K; k0 += 32u)'));
  assert.ok(code.includes('true, K)'));
});

test('tensorF32 decodes q4 entries cleanly and WASM runtime executes q4 decision plan', async () => {
  const wasm = readFileSync(new URL('../src/wasm/plan.wasm', import.meta.url));
  const H = 64, I = 128;
  const w = new Float32Array(H * H);
  for (let i = 0; i < w.length; i += 1) w[i] = ((i % 13) - 6) * 0.03;
  const { packed, meta } = quantizeQ4(w, H, H);
  const f32 = tensorF32(
    { name: 'w', dtype: 'q4', shape: [H, H], shard: 0, offset: 0, byteLength: packed.byteLength },
    packed.slice().buffer,
    meta.slice().buffer,
  );
  assert.equal(f32.length, H * H);
  assert.ok(f32.every((v) => Number.isFinite(v)));

  const spec: ModelSpec = {
    family: 'qwen3', hidden: H, layers: 1, heads: 4, headDim: 16, intermediate: I, vocab: 16, embeddingSize: H,
    embed: { positions: 'none', positionOffset: 0, maxPositions: 64, typeVocab: 0, norm: { eps: 1e-6, bias: false, kind: 'rmsnorm' }, maskMultiply: false, project: false, skipNorm: true },
    attention: { kind: 'standard', bias: false, kvHeads: 2, causal: true, qkNorm: true, scale: 16 ** -0.5, rope: { thetaGlobal: 1e6, thetaLocal: 1e6 } },
    block: { order: 'pre', firstNormIdentity: false, finalNorm: true, norm: { eps: 1e-6, bias: false, kind: 'rmsnorm' } },
    ffn: { kind: 'swiglu', act: 'silu', bias: false },
  };
  const head: HeadSpec = { type: 'decision', pool: 'last', candidates: 3 };
  const q4 = new Set(['layers.0.wqkv.weight', 'layers.0.attn_out.weight', 'layers.0.mlp_in.weight', 'layers.0.mlp_out.weight']);
  const plan = buildPlan(spec, head, { length: 16, batch: 1, markers: 0, f16: false, q4 });
  const panels = panelWeights([plan]);
  const rt = await WasmPlanRuntime.create(wasm);
  const shapes: Record<string, number[]> = {
    'layers.0.attn_norm.weight': [H],
    'layers.0.wqkv.weight': [128, H],
    'layers.0.q_norm.weight': [16],
    'layers.0.k_norm.weight': [16],
    'layers.0.attn_out.weight': [H, H],
    'layers.0.mlp_norm.weight': [H],
    'layers.0.mlp_in.weight': [2 * I, H],
    'layers.0.mlp_out.weight': [H, I],
    'final_norm.weight': [H],
  };
  for (const [name, shape] of Object.entries(shapes)) {
    const n = shape.reduce((a, b) => a * b, 1);
    const data = new Float32Array(n).fill(shape.length === 1 ? 1 : 0.02);
    if (q4.has(name)) {
      const q = quantizeQ4(data, shape[0], shape[1]);
      rt.addQ4(name, shape, q.packed, q.meta);
    } else {
      rt.addWeight({ name, shape, data }, panels.has(name));
    }
  }
  const wp = rt.plan(plan);
  wp.upload({
    embeddings: new Float32Array(16 * H).fill(0.1),
    mask: new Float32Array(16).fill(1),
    candidates: new Float32Array(3 * H).fill(0.2),
  });
  wp.run(8);
  const out = wp.readOutput();
  assert.equal(out.length, 3);
  assert.ok(out.every((v) => Number.isFinite(v)));
});
