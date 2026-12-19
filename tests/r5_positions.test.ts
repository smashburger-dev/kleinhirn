// R5 stage 3b: the positions plan of a q8 DeBERTa manifest (src/plan/positions.ts). Shape, bindings
// and limits of the plan, and the column split that feeds pos_query and pos_key.
// Run with the Node hooks:
//   node --import ./tests/helpers/node-hooks.mjs --test tests/r5_positions.test.ts

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { checkPlan } from '../src/plan/check.ts';
import type { Op } from '../src/plan/ir.ts';
import { positionColumns, positionPlans, positionsPlan } from '../src/plan/positions.ts';
import { validateSegments } from '../src/plan/build.ts';
import type { ModelSpec } from '../src/plan/spec.ts';

// DeBERTa-v3-base shape (hidden 768, 12 heads, 256 buckets), two layers are enough here.
const spec = {
  hidden: 768, heads: 12, headDim: 64, intermediate: 3072, layers: 2,
  attention: { kind: 'deberta-relative', rel: { buckets: 256, maxPositions: 512, types: ['c2p', 'p2c'] } },
  block: { norm: { eps: 1e-7 } },
} as unknown as ModelSpec;

const q8 = new Set(['layers.0.qkv.weight', 'layers.1.qkv.weight']);

test('the positions plan is one q8 matmul over rel.ln with 2 * buckets rows', () => {
  const plan = positionsPlan(spec, 1, true, q8);
  assert.equal(plan.length, 512);
  assert.equal(plan.output.rows, 512);
  assert.equal(plan.output.cols, 3 * 768);
  assert.equal(plan.output.dtype, 'storage');
  assert.equal(plan.output.bytes, 512 * 3 * 768 * 2);
  assert.equal(plan.f16, true);
  const ops: Op[] = plan.segments.flatMap((s) => s.ops);
  assert.equal(ops.length, 1);
  const op = ops[0];
  assert.equal(op.kernel, 'mmtile');
  assert.equal(op.q8, true);
  assert.deepEqual(op.bind, ['w:rel.ln', 'w:layers.1.qkv.weight', 'w:layers.1.qkv.bias', 'posOut', 'w:layers.1.qkv.weight.scales']);
  assert.deepEqual(
    { M: op.constants.M, N: op.constants.N, K: op.constants.K, ACT: op.constants.ACT },
    { M: 512, N: 2304, K: 768, ACT: 0 });
});

test('a weight outside the q8 set keeps the f32 matmul binding', () => {
  const plan = positionsPlan(spec, 0, false, new Set());
  const op = plan.segments[0].ops[0];
  assert.equal(op.q8, undefined);
  assert.equal(op.bind.length, 4);
  assert.equal(plan.output.bytes, 512 * 3 * 768 * 4);
});

test('the positions plans pass the buffer checks and the segment validation', () => {
  const plans = positionPlans(spec, true, q8);
  assert.equal(plans.length, 2);
  for (const plan of plans) {
    assert.deepEqual(checkPlan(plan, {}), []);
    validateSegments(plan.segments, new Set(plan.buffers.map((b) => b.id)));
  }
});

test('positionColumns takes the q and k blocks of each row', () => {
  // two rows of 3 * 2 columns: q = [1 2], k = [3 4], v = [5 6] per row
  const out = Float32Array.of(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
  assert.deepEqual([...positionColumns(out, 2, 6, 0, 2)], [1, 2, 7, 8]);
  assert.deepEqual([...positionColumns(out, 2, 6, 2, 2)], [3, 4, 9, 10]);
  const half = Uint16Array.of(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
  assert.deepEqual([...positionColumns(half, 2, 6, 4, 2)], [5, 6, 11, 12]);
});
