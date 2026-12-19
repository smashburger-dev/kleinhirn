import { test } from 'node:test';
import assert from 'node:assert/strict';
import { KERNELS, wgsl } from '../src/kernels/index.ts';
import { q8Kernel } from '../src/kernels/q8.ts';
import { q4Kernel } from '../src/kernels/q4.ts';
import { withSubgroups } from '../src/kernels/subgroups.ts';
import { sgmMatmulKernel, sgmTileDims, sgmWorkgroupBytes } from '../src/kernels/mm_sgm.ts';
import { compactWgsl } from '../tools/wgsl_compact.ts';
import { MINIMUM_LIMITS } from '../src/device.ts';
import { checkPlan } from '../src/plan/check.ts';
import { buildPlan } from '../src/plan/build.ts';
import type { HeadSpec, ModelSpec } from '../src/plan/spec.ts';

test('mmvec: generates valid WGSL for f16, f32, q8, q4, and subgroups (raw & compacted)', () => {
  const noF16Bitcast = (s: string) => !/bitcast<(vec[234]<)?f16>?>/.test(s.replace(/\/\/.*$/gm, ''));
  for (const f16 of [true, false]) {
    for (const [label, code] of [
      ['plain', wgsl(KERNELS.mmvec, f16)],
      ['q8', q8Kernel(KERNELS.mmvec, f16)],
      ['q4', q4Kernel(KERNELS.mmvec, f16)],
      ['plain-compact', wgsl(compactWgsl(KERNELS.mmvec), f16)],
      ['q4-compact', q4Kernel(compactWgsl(KERNELS.mmvec), f16)],
      ['q8-compact', q8Kernel(compactWgsl(KERNELS.mmvec), f16)],
    ] as const) {
      assert.ok(!code.includes('{{'), `${label} f16=${f16} placeholder left`);
      assert.ok(noF16Bitcast(code), `${label} f16=${f16} contains f16 bitcast`);
      assert.ok(code.includes('fn redRow32'), `${label} missing redRow32`);
      const sg = withSubgroups('mmvec', code);
      assert.ok(sg.includes('enable subgroups;'), `${label} sg missing enable subgroups`);
      assert.ok(sg.includes('return subgroupAdd(val);'), `${label} sg missing subgroupAdd`);
      assert.ok(noF16Bitcast(sg), `${label} sg contains f16 bitcast`);
    }
  }
});

test('mm_sgm v2: direct-load zero-barrier path, edge fallback, and 16 KiB limit', () => {
  const cases = [
    { cfg: { componentType: 'f32', resultComponentType: 'f32', M: 8, N: 8, K: 8 }, storageF16: false, tile: '32x32' as const, direct: true },
    { cfg: { componentType: 'f32', resultComponentType: 'f32', M: 8, N: 8, K: 8 }, storageF16: false, tile: '32x64' as const, direct: true },
    { cfg: { componentType: 'f32', resultComponentType: 'f32', M: 8, N: 8, K: 8 }, storageF16: true, tile: '32x32' as const, direct: false },
    { cfg: { componentType: 'f16', resultComponentType: 'f16', M: 8, N: 8, K: 8 }, storageF16: true, tile: '32x32' as const, direct: true },
    { cfg: { componentType: 'f16', resultComponentType: 'f32', M: 16, N: 16, K: 16 }, storageF16: true, tile: '32x32' as const, direct: true },
  ];
  for (const { cfg, storageF16, tile, direct } of cases) {
    const bytes = sgmWorkgroupBytes(cfg, storageF16, tile);
    assert.ok(bytes <= 16384, `${cfg.componentType}->${cfg.resultComponentType} ${tile} bytes=${bytes}`);
    const dims = sgmTileDims(cfg, tile);
    assert.ok(dims.bm > 0 && dims.bn > 0);
    const code = sgmMatmulKernel(cfg, storageF16, 'chromium-experimental-subgroup-matrix', tile);
    assert.ok(!/bitcast<(vec[234]<)?f16>?>/.test(code));
    assert.equal(code.includes('true, K)'), direct, `direct mismatch for ${cfg.componentType}->${cfg.resultComponentType} stF16=${storageF16}`);
    if (direct) assert.ok(code.includes('} else {'), 'missing edge tile fallback');
  }
});

test('plan with mmvec alt fits WebGPU minimum limits and wires maxRows=4', () => {
  const spec: ModelSpec = {
    family: 'neobert', hidden: 768, layers: 2, heads: 12, headDim: 64, intermediate: 2048, vocab: 32000, embeddingSize: 768,
    embed: { positions: 'none', positionOffset: 0, maxPositions: 4096, typeVocab: 0, norm: { eps: 1e-6, bias: false, kind: 'rmsnorm' }, maskMultiply: false, project: false, skipNorm: true },
    attention: { kind: 'standard', bias: false, causal: false, scale: 64 ** -0.5, rope: { thetaGlobal: 10000, thetaLocal: 10000 } },
    block: { order: 'pre', firstNormIdentity: false, finalNorm: true, norm: { eps: 1e-6, bias: false, kind: 'rmsnorm' } },
    ffn: { kind: 'swiglu', act: 'silu', bias: false },
  };
  const head: HeadSpec = { type: 'decision', pool: 'first', candidates: 4 };
  const plan = buildPlan(spec, head, { length: 32, batch: 1, markers: 0, f16: true });
  assert.deepEqual(checkPlan(plan, MINIMUM_LIMITS), []);
  const qkvOp = plan.segments[0].ops.find((o) => o.name === 'qkv');
  assert.ok(qkvOp?.alts?.some((a) => a.kernel === 'mmvec' && a.maxRows === 4));
});
