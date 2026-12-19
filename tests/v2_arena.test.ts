// Engine v2 Sprint 1a: static memory-arena compiler verification.
// Checks WebGPU usage-scope safety, measures logical vs physical activation
// bytes across encoder and prefill architectures, and verifies bit-identical
// WASM execution with arena=true vs arena=false.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { assertArenaValid, compileArena, planPinned } from '../src/plan/arena.ts';
import { buildPlan } from '../src/plan/build.ts';
import { PlanExecutor } from '../src/plan/executor.ts';
import {
  specFromGlinerManifest, specFromJuliaManifest, type HeadSpec, type ModelSpec,
} from '../src/plan/spec.ts';
import { WasmPlanRuntime } from '../src/plan/wasm.ts';
import { createMockGpu, installGpuGlobals } from './helpers/mock-gpu.ts';
import { GLINER_HEAD_HIDDEN, GLINER_SPECS, GLINER_TEMPERATURE, JULIA_SPEC } from './helpers/plan-trace.ts';

const WASM = readFileSync(new URL('../src/wasm/plan.wasm', import.meta.url));

const bertSpec = (hidden: number, layers: number, heads: number, intermediate: number): ModelSpec => ({
  family: 'bert', hidden, layers, heads, headDim: hidden / heads, intermediate,
  vocab: 30522, embeddingSize: hidden,
  embed: { positions: 'absolute', positionOffset: 0, maxPositions: 512, typeVocab: 2, norm: { eps: 1e-12, bias: true }, maskMultiply: false, project: false },
  attention: { kind: 'standard', bias: true, scale: (hidden / heads) ** -0.5 },
  block: { order: 'post', firstNormIdentity: false, finalNorm: false, norm: { eps: 1e-12, bias: true } },
  ffn: { kind: 'mlp', act: 'gelu', bias: true },
});

const modernbertSpec = (hidden: number, layers: number, heads: number, intermediate: number): ModelSpec => ({
  family: 'modernbert', hidden, layers, heads, headDim: hidden / heads, intermediate,
  vocab: 50368, embeddingSize: hidden,
  embed: { positions: 'none', positionOffset: 0, maxPositions: 8192, typeVocab: 0, norm: { eps: 1e-5, bias: false }, maskMultiply: false, project: false },
  attention: { kind: 'standard', bias: false, scale: (hidden / heads) ** -0.5, rope: { thetaGlobal: 160000, thetaLocal: 10000 }, window: { half: 64, globalEvery: 3 } },
  block: { order: 'pre', firstNormIdentity: true, finalNorm: true, norm: { eps: 1e-5, bias: false } },
  ffn: { kind: 'geglu', act: 'gelu', bias: false },
});

const qwen3Spec: ModelSpec = {
  family: 'qwen3', hidden: 1024, layers: 28, heads: 16, headDim: 128, intermediate: 3072,
  vocab: 151936, embeddingSize: 1024,
  embed: { positions: 'none', positionOffset: 0, maxPositions: 32768, typeVocab: 0, norm: { eps: 1e-6, bias: false, kind: 'rmsnorm' }, maskMultiply: false, project: false, skipNorm: true },
  attention: { kind: 'standard', bias: false, kvHeads: 8, causal: true, scale: 128 ** -0.5, rope: { thetaGlobal: 1000000, thetaLocal: 1000000 } },
  block: { order: 'pre', firstNormIdentity: false, finalNorm: true, norm: { eps: 1e-6, bias: false, kind: 'rmsnorm' } },
  ffn: { kind: 'swiglu', act: 'silu', bias: false },
};

const embedHead: HeadSpec = { type: 'embed', pool: 'mean', steps: [], normalize: true };
const clsHead: HeadSpec = {
  type: 'classify', pool: 'first', classes: 2,
  steps: [{ op: 'dense', name: 'head.classifier', in: 768, out: 2, act: 'none', bias: true }],
};

test('arena compiler shrinks activation memory and passes usage-scope invariants', () => {
  const cases: { name: string; spec: ModelSpec; head: HeadSpec; length: number; markers: number; f16: boolean }[] = [
    { name: 'MiniLM L512 f16', spec: bertSpec(384, 6, 12, 1536), head: embedHead, length: 512, markers: 0, f16: true },
    { name: 'RoBERTa-base L512 f16', spec: bertSpec(768, 12, 12, 3072), head: clsHead, length: 512, markers: 0, f16: true },
    { name: 'DeBERTa-v3-base L512 f16', ...specFromGlinerManifest(GLINER_SPECS.base, { temperature: GLINER_TEMPERATURE, hiddenSize: GLINER_HEAD_HIDDEN.base }, 16), length: 512, markers: 16, f16: true },
    { name: 'granite/ModernBERT L512 f16', spec: modernbertSpec(384, 6, 12, 1152), head: embedHead, length: 512, markers: 0, f16: true },
    { name: 'GLiNER-small L512 f16', ...specFromGlinerManifest(GLINER_SPECS.small, { temperature: GLINER_TEMPERATURE, hiddenSize: GLINER_HEAD_HIDDEN.small }, 16), length: 512, markers: 16, f16: true },
    { name: 'Julia-1 L512 f16', ...specFromJuliaManifest(JULIA_SPEC), length: 512, markers: 20, f16: true },
    { name: 'Qwen3-0.6B L512 f16', spec: qwen3Spec, head: { type: 'embed', pool: 'mean', steps: [], normalize: false }, length: 512, markers: 0, f16: true },
  ];

  const rows: string[] = [];
  for (const c of cases) {
    const plan = buildPlan(c.spec, c.head, { length: c.length, batch: 1, markers: c.markers, f16: c.f16 });
    const allOps = plan.segments.flatMap((s) => s.ops);
    const arena = compileArena(allOps, plan.buffers, planPinned(plan));
    assertArenaValid(allOps, arena);
    assert.ok(arena.physicalBytes < arena.logicalBytes, `${c.name}: expected savings, got ${arena.physicalBytes} vs ${arena.logicalBytes}`);
    assert.ok(arena.slots.length < plan.buffers.length, `${c.name}: expected fewer slots`);
    const pct = ((1 - arena.physicalBytes / arena.logicalBytes) * 100).toFixed(1);
    rows.push(`${c.name}: ${(arena.logicalBytes / 1048576).toFixed(2)} -> ${(arena.physicalBytes / 1048576).toFixed(2)} MiB (-${pct}%, ${plan.buffers.length} -> ${arena.slots.length} bufs)`);
  }
  console.log('\n[Arena L512 f16 savings]\n' + rows.map((r) => '  ' + r).join('\n'));
});

test('PlanExecutor with arena uses strictly fewer bytes than without arena', () => {
  installGpuGlobals();
  const { spec, head } = specFromGlinerManifest(GLINER_SPECS.base, { temperature: 1, hiddenSize: 1536 }, 16);
  const plan = buildPlan(spec, head, { length: 512, batch: 1, markers: 16, f16: true });
  const tensors = new Map<string, GPUBuffer>();
  const { device } = createMockGpu();
  for (const op of plan.segments.flatMap((s) => s.ops)) {
    for (const id of op.bind) {
      if (id.startsWith('w:') && !tensors.has(id.slice(2))) {
        tensors.set(id.slice(2), device.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE }));
      }
    }
  }
  const exOn = new PlanExecutor(device, plan, tensors, undefined, { arena: true });
  const exOff = new PlanExecutor(device, plan, tensors, undefined, { arena: false });
  assert.ok(exOn.gpuBytes < exOff.gpuBytes, `${exOn.gpuBytes} vs ${exOff.gpuBytes}`);
  assert.ok(exOn.arenaStats.physicalBuffers < exOff.arenaStats.physicalBuffers);
  assert.equal(exOn.arenaStats.logicalBytes, exOff.arenaStats.logicalBytes);
});

test('WasmPlanRuntime arena=true produces bit-identical outputs to arena=false', async () => {
  let seed = 42;
  const rand = (): number => {
    seed = (seed * 1103515245 + 12345) >>> 0;
    return (seed / 4294967296) * 2 - 1;
  };
  const arr = (n: number, s = 0.2): Float32Array<ArrayBuffer> =>
    Float32Array.from({ length: n }, () => rand() * s) as Float32Array<ArrayBuffer>;
  const ones = (n: number): Float32Array<ArrayBuffer> =>
    new Float32Array(n).fill(1) as Float32Array<ArrayBuffer>;

  const spec = modernbertSpec(32, 2, 4, 64);
  const head: HeadSpec = { type: 'embed', pool: 'mean', steps: [], normalize: false };
  const plan = buildPlan(spec, head, { length: 32, batch: 1, markers: 0, f16: false });

  const rtOn = await WasmPlanRuntime.create(WASM);
  const rtOff = await WasmPlanRuntime.create(WASM);

  const weights: { name: string; shape: number[]; data: Float32Array }[] = [
    { name: 'embeddings.norm.weight', shape: [32], data: ones(32) },
    { name: 'final_norm.weight', shape: [32], data: ones(32) },
  ];
  for (let l = 0; l < 2; l += 1) {
    if (l > 0) weights.push({ name: `layers.${l}.attn_norm.weight`, shape: [32], data: ones(32) });
    weights.push(
      { name: `layers.${l}.wqkv.weight`, shape: [96, 32], data: arr(96 * 32) },
      { name: `layers.${l}.attn_out.weight`, shape: [32, 32], data: arr(32 * 32) },
      { name: `layers.${l}.mlp_norm.weight`, shape: [32], data: ones(32) },
      { name: `layers.${l}.mlp_in.weight`, shape: [128, 32], data: arr(128 * 32) },
      { name: `layers.${l}.mlp_out.weight`, shape: [32, 64], data: arr(32 * 64) },
    );
  }
  const panelOn = new Set(weights.filter((w) => w.shape.length === 2 && w.shape[0] >= 16).map((w) => w.name));
  for (const w of weights) {
    rtOn.addWeight(w, panelOn.has(w.name));
    rtOff.addWeight(w, panelOn.has(w.name));
  }

  const pOn = rtOn.plan(plan, true);
  const pOff = rtOff.plan(plan, false);
  assert.ok(pOn.arenaStats.physicalBytes < pOff.arenaStats.physicalBytes);

  const emb = arr(32 * 32, 0.5);
  const mask = new Float32Array(32) as Float32Array<ArrayBuffer>;
  mask.fill(1, 0, 19);

  pOn.upload({ embeddings: emb, mask });
  pOff.upload({ embeddings: emb, mask });
  pOn.run(19);
  pOff.run(19);

  const oOn = pOn.readOutput();
  const oOff = pOff.readOutput();
  assert.deepEqual(
    new Uint32Array(oOn.buffer, oOn.byteOffset, oOn.length),
    new Uint32Array(oOff.buffer, oOff.byteOffset, oOff.length),
    'arena=true must be bit-identical to arena=false',
  );
});
