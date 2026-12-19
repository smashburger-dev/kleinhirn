// R5 stage 3b, WebGPU side: loaded by loadGpu (src/webgpu-backend.ts) only for a q8 manifest with
// positions computed at load, so the f16, f32 and other q8 paths do not carry it. The executor and
// the plan check come in as arguments: imported here, they would split the WebGPU chunk.

import { scopedCall, type KhDevice } from './device.ts';
import type { assertPlan } from './plan/check.ts';
import type { PlanExecutor, Q8Kernel } from './plan/executor.ts';
import { positionColumns, positionsPlan } from './plan/positions.ts';
import type { ModelSpec } from './plan/spec.ts';
import type { LoadedWeights } from './weights.ts';

// R5 stage 3b: pos_query and pos_key of every layer from rel.ln and the qkv weight, q8 with webgpuQ8
// 'int8', else decoded at load (one plan
// per layer, src/plan/positions.ts), stored as GPU weights in the storage type of the plan under
// the names the bucket plans bind. Runs once per load, before the bucket plans are built.
export async function addPositionsGpu(
  kh: KhDevice, weights: LoadedWeights, spec: ModelSpec, q8: ReadonlySet<string>, f16: boolean,
  q8Kernel: Q8Kernel | undefined, Executor: typeof PlanExecutor, check: typeof assertPlan,
): Promise<void> {
  const H = spec.hidden;
  const M = 2 * (spec.attention.rel?.buckets ?? 0);
  const device = kh.device;
  for (let l = 0; l < spec.layers; l += 1) {
    const plan = positionsPlan(spec, l, f16, q8);
    check(plan, kh.device.limits, (name) => weights.tensors.get(name)?.size);
    const exec = new Executor(device, plan, weights.tensors, q8Kernel);
    let raw: ArrayBuffer;
    try {
      raw = await scopedCall(kh, () => { exec.run(M); return exec.readOutputRaw(); }, (p) => p);
    } finally {
      exec.destroy();
    }
    const out = f16 ? new Uint16Array(raw) : new Float32Array(raw);
    const named: [string, Uint16Array<ArrayBuffer> | Float32Array<ArrayBuffer>][] = [
      [`layers.${l}.pos_query`, positionColumns(out, M, 3 * H, 0, H)],
      [`layers.${l}.pos_key`, positionColumns(out, M, 3 * H, H, H)],
    ];
    for (const [name, data] of named) {
      const padded = Math.ceil(data.byteLength / 4) * 4;
      const buf = device.createBuffer({
        size: padded, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      device.queue.writeBuffer(buf, 0, data);
      weights.tensors.set(name, buf);
      weights.gpuBytes += padded;
    }
  }
}

