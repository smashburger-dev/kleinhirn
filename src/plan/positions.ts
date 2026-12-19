// R5 stage 3b (docs/R5_WORKORDER.md Festlegung 6): the DeBERTa position projections of a q8
// manifest, computed at load instead of stored. One plan per layer with one q8 matmul:
//   out[M, 3H] = F(rel.ln[M, H] @ F(decode(qkv.weight))^T + qkv.bias),  M = 2 * buckets
// pos_query = out[:, 0:H], pos_key = out[:, H:2H] (the fused qkv rows are q, k, v). The plan is
// pure IR, shared by the WebGPU executor (src/webgpu-backend.ts) and the WASM host
// (src/wasm-plan-host.ts); only the backend runs it and registers the columns as weights.
// Positions do not depend on the sequence length, so the plans are built once per model.

import type { BufferDecl, Plan } from './ir.ts';
import { matmul, type LayerDims } from './layers.ts';
import type { ModelSpec } from './spec.ts';

export function positionsPlan(spec: ModelSpec, layer: number, f16: boolean, q8?: ReadonlySet<string>): Plan {
  const rel = spec.attention.rel;
  if (spec.attention.kind !== 'deberta-relative' || !rel) throw new Error('positions: needs DeBERTa relative attention');
  const H = spec.hidden;
  const M = 2 * rel.buckets;
  const d: LayerDims = {
    hidden: H, heads: spec.heads, headDim: spec.headDim, intermediate: spec.intermediate,
    rows: M, length: M, eps: spec.block.norm.eps, q8,
  };
  const op = matmul(`pos${layer}`, d, 3 * H, H, 0,
    ['w:rel.ln', `w:layers.${layer}.qkv.weight`, `w:layers.${layer}.qkv.bias`, 'posOut']);
  const bytes = Math.ceil((M * 3 * H * (f16 ? 2 : 4)) / 4) * 4;
  // emb and mask are the plan's inputs; no op reads them, they only satisfy the plan contract
  const buffers: BufferDecl[] = [
    { id: 'emb', bytes: 4, usage: 'rw' },
    { id: 'mask', bytes: 4, usage: 'rw' },
    { id: 'posOut', bytes, usage: 'rwSrc' },
  ];
  return {
    f16, length: M, batch: 1, markers: 0, embeddingSize: 1, buffers,
    segments: [{ name: 'positions', prefix: `P${layer}.`, ops: [op] }],
    inputs: { embeddings: 'emb', mask: 'mask' },
    output: { buffer: 'posOut', bytes, dtype: 'storage', rows: M, cols: 3 * H },
    captureSlots: 0, captureSlotBytes: 0,
  };
}

// The plans of all layers, in layer order.
export function positionPlans(spec: ModelSpec, f16: boolean, q8?: ReadonlySet<string>): Plan[] {
  return Array.from({ length: spec.layers }, (_, l) => positionsPlan(spec, l, f16, q8));
}

// The q or k block of a position output: columns [at, at + H) of every row, as rows [M, H].
export function positionColumns<T extends Uint16Array | Float32Array>(out: T, rows: number, cols: number, at: number, H: number): T {
  const dst = new (out.constructor as new (n: number) => T)(rows * H);
  for (let r = 0; r < rows; r += 1) {
    dst.set(out.subarray(r * cols + at, r * cols + at + H) as T, r * H);
  }
  return dst;
}
