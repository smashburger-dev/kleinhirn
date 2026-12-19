// R6 WebGPU chunk: the plan executor, the GPU backend and the weight upload to GPUBuffers.
// Loaded on demand through webgpuChunk() in backend.ts, so devices on the WASM path never
// download the executor, the WGSL kernels or loadWeights.

import { scopedCall, scopedSync, MINIMUM_LIMITS, type KhDevice } from './device.ts';
import { assertPlan, fitBatchPlan } from './plan/check.ts';
import { PlanExecutor } from './plan/executor.ts';
import type { Plan } from './plan/ir.ts';
import type { ModelSpec } from './plan/spec.ts';
import type { Backend, LoadedBackend, PlanRunner } from './backend.ts';
import { fetchShardBytes, loadWords, type LoadedWeights, type Manifest } from './weights.ts';
import type { WordsFetch } from './words.ts';
import { halfBitsToFloat32 } from './half.ts';
import type { Q8Kernel } from './plan/executor.ts';

export { PlanExecutor } from './plan/executor.ts';

export class GpuBackend implements Backend {
  readonly kind = 'webgpu';
  readonly weightBytes: number;

  constructor(
    private kh: KhDevice, private weights: LoadedWeights,
    private q8Kernel?: Q8Kernel, // R5: set for q8 manifests only
    private q4Kernel?: Q8Kernel, // v2: set for q4 manifests only
  ) {
    this.weightBytes = weights.gpuBytes;
  }

  check(plan: Plan): void {
    assertPlan(plan, this.kh.device.limits, (name) => this.weights.tensors.get(name)?.size);
  }

  runner(plan: Plan): PlanRunner {
    return new PlanExecutor(this.kh.device, plan, this.weights.tensors, this.q8Kernel, {
      subgroups: this.kh.hasSubgroups,
      q4Kernel: this.q4Kernel,
    });
  }

  fitBatch(build: (batch: number) => Plan, batch: number): Plan | undefined {
    return fitBatchPlan(build, this.kh.device.limits, batch);
  }

  prepare<S>(work: () => S): Promise<S> {
    return scopedSync(this.kh, work);
  }

  call<S, R>(start: () => S, read: (started: S) => Promise<R>): Promise<R> {
    return scopedCall(this.kh, start, read);
  }

  info(): Record<string, unknown> {
    return {
      adapter: this.kh.adapterInfo,
      limitsMode: this.kh.limitsMode,
      subgroups: this.kh.hasSubgroups,
      timestamps: this.kh.hasTimestamps,
    };
  }

  dispose(): void {
    this.kh.device.destroy();
  }
}


// f32Storage (R5): the plan runs f32 on a q8 manifest, so every other f16 tensor is converted to f32
// here (exact). q8 tensors and their scales stay raw: the kernels decode them.
export async function loadWeights(
  device: GPUDevice,
  manifestUrl: string,
  manifest?: Manifest,
  started?: Promise<WordsFetch>,
  f32Storage?: boolean,
): Promise<LoadedWeights> {
  const { manifest: mf, shardBytes, downloadBytes, fetchMs, bodyMs, sha256Ms } =
    await fetchShardBytes(manifestUrl, manifest);
  const toF32 = (t: { dtype: string; scalesOf?: string }) => f32Storage && t.dtype === 'f16' && !t.scalesOf;
  // Every GPU tensor against maxBufferSize before the first allocation.
  const maxBuffer = device.limits?.maxBufferSize ?? MINIMUM_LIMITS.maxBufferSize;
  for (const t of mf.tensors) {
    const padded = Math.ceil((toF32(t) ? 2 * t.byteLength : t.byteLength) / 4) * 4;
    if (!t.keepOnCpu && padded > maxBuffer) {
      throw new Error(`tensor ${t.name} needs ${padded} B, maxBufferSize is ${maxBuffer}`);
    }
  }

  const tensors = new Map<string, GPUBuffer>();
  let gpuBytes = 0;
  const tUp = performance.now();
  for (const t of mf.tensors) {
    if (t.keepOnCpu) continue; // the word table: loadWords
    let bytes: Uint8Array<ArrayBuffer>;
    if (toF32(t)) {
      const f32 = halfBitsToFloat32(new Uint16Array(shardBytes[t.shard], t.offset, t.byteLength / 2));
      bytes = new Uint8Array(f32.buffer);
    } else {
      bytes = new Uint8Array(shardBytes[t.shard], t.offset, t.byteLength);
    }
    const size = bytes.byteLength;
    const padded = Math.ceil(size / 4) * 4; // writeBuffer needs %4
    const buf = device.createBuffer({
      size: padded,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
        | GPUBufferUsage.COPY_SRC,
    });
    if (size % 4 === 0) {
      device.queue.writeBuffer(buf, 0, bytes);
    } else {
      const pad = new Uint8Array(padded);
      pad.set(bytes);
      device.queue.writeBuffer(buf, 0, pad);
    }
    gpuBytes += padded;
    tensors.set(t.name, buf);
  }
  const uploadMs = performance.now() - tUp;

  const base = manifestUrl.slice(0, manifestUrl.lastIndexOf('/') + 1);
  const words = await loadWords(base, mf, shardBytes, started);
  return {
    manifest: mf, tensors, words: words.table, downloadBytes: downloadBytes + words.bytes, gpuBytes,
    timing: { fetchMs, bodyMs, sha256Ms, uploadMs, ...words.timing },
  };
}

// q8 manifests: 'decode' (default) decodes the int8 matrices at load and runs the f16 or f32 plan;
// 'int8' loads the int8 kernels. q4 manifests always stay packed at 5.0 bits/w in VRAM and lazily
// load the q4 kernel chunk.
export async function loadGpu(
  kh: KhDevice, manifestUrl: string, manifest: Manifest, started?: Promise<WordsFetch>,
  f32Storage?: boolean, q8Decode?: boolean,
): Promise<LoadedBackend> {
  const isQ4 = manifest.quant?.scheme === 'q4-g32';
  const decode = !isQ4 && !!manifest.quant && q8Decode !== false;
  const q4Kernel = isQ4 ? (await import('./kernels/q4.ts')).q4Kernel : undefined;
  const q8Kernel = !isQ4 && manifest.quant && !decode ? (await import('./kernels/q8.ts')).q8Kernel : undefined;
  const weights = await loadWeights(kh.device, manifestUrl, manifest, started, f32Storage);
  if (decode) await (await import('./kernels/q8decode.ts')).q8Decode(kh.device, weights, !f32Storage);
  if (manifest.quant?.positions === 'load') {
    // after the decode the positions run with the f16 or f32 kernels (the same values as the q8 kernels)
    const q8Names = new Set(manifest.tensors.filter((t) => t.dtype === 'q8').map((t) => t.name));
    const { addPositionsGpu } = await import('./positions-gpu.ts');
    await addPositionsGpu(kh, weights, manifest.spec as ModelSpec, q8Names, !f32Storage, q8Kernel, PlanExecutor, assertPlan);
  }
  return { backend: new GpuBackend(kh, weights, q8Kernel, q4Kernel), ...weights };
}
