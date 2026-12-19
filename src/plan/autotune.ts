// Engine v2 Sprint 1c-2: portable load-time matmul micro-autotuner.
// Works on every GPU (Apple M1-M6, NVIDIA, AMD, Intel, Adreno, Mali): uses timestamp-query
// when exposed, otherwise falls back to batched queue.onSubmittedWorkDone() timing so it
// works in Safari, Firefox, and Android Chrome without unsafe flags.

import type { KhDevice, SubgroupMatrixConfig } from '../device.ts';
import { KERNELS, wgsl } from '../kernels/index.ts';
import { sgmMatmulKernel, sgmTileDims } from '../kernels/mm_sgm.ts';

export interface MatmulSample {
  M: number;
  tile8Us: number;
  tile16Us: number;
  tile32Us: number;
  sgmUs?: number;
}

export interface MatmulPolicy {
  maxRowsTile8: number;
  maxRowsTile16: number;
  useSgm: boolean;
  probeMs: number;
}

const DEFAULT_MAX_TILE8 = 32;
const DEFAULT_MAX_TILE16 = 128;
const SGM_HYSTERESIS = 1.03;

/**
 * Pure policy selector from timed matmul samples sorted or unsorted by M.
 * Uses a 1.03x hysteresis margin before preferring subgroup_matrix over mmtile.
 */
export function pickMatmulPolicy(samples: readonly MatmulSample[], probeMs = 0): MatmulPolicy {
  if (samples.length === 0) {
    return { maxRowsTile8: DEFAULT_MAX_TILE8, maxRowsTile16: DEFAULT_MAX_TILE16, useSgm: false, probeMs };
  }
  const sorted = [...samples].sort((a, b) => a.M - b.M);
  let maxRowsTile8 = 0;
  let maxRowsTile16 = 0;
  let sgmWins = 0;
  let sgmSeen = 0;
  let sgmRatioSum = 0;

  for (const s of sorted) {
    const best32 = s.sgmUs !== undefined && s.sgmUs * SGM_HYSTERESIS < s.tile32Us ? s.sgmUs : s.tile32Us;
    if (s.sgmUs !== undefined && s.sgmUs > 0 && s.tile32Us > 0) {
      sgmSeen += 1;
      sgmRatioSum += s.tile32Us / s.sgmUs;
      if (s.sgmUs * SGM_HYSTERESIS < s.tile32Us) sgmWins += 1;
    }
    if (s.tile8Us < s.tile16Us && s.tile8Us < best32) {
      maxRowsTile8 = s.M;
    } else if (s.tile16Us < best32) {
      maxRowsTile16 = s.M;
    }
  }

  // Ensure monotonic ranges (tile16 covers up to its win, tile8 must not exceed tile16 if tile16 won).
  if (maxRowsTile16 > 0 && maxRowsTile16 < maxRowsTile8) {
    maxRowsTile16 = maxRowsTile8;
  }
  const useSgm = sgmSeen > 0 && sgmWins >= Math.ceil(sgmSeen / 2) && sgmRatioSum / sgmSeen >= SGM_HYSTERESIS;
  return { maxRowsTile8, maxRowsTile16, useSgm, probeMs };
}

const policyCache = new Map<string, MatmulPolicy>();

function cacheKey(kh: KhDevice, f16: boolean, sgm: SubgroupMatrixConfig | null): string {
  const info = kh.adapterInfo;
  const sgmKey = sgm ? `${sgm.componentType}-${sgm.resultComponentType}-${sgm.M}x${sgm.N}x${sgm.K}` : 'none';
  return `${info.vendor}|${info.architecture}|${info.device}|f16=${f16}|sgm=${sgmKey}`;
}

function median(values: number[]): number {
  const s = [...values].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

/**
 * Probes matmul tile variants across [M=32, 128, 512] with N=768, K=768 and caches the policy
 * per adapter descriptor. Safe on minimum limits.
 */
export async function autotuneMatmul(
  kh: KhDevice,
  f16: boolean,
  opts?: { sgm?: SubgroupMatrixConfig | null; useCache?: boolean },
): Promise<MatmulPolicy> {
  const sgm = opts?.sgm !== undefined ? opts.sgm : kh.subgroupMatrix;
  const key = cacheKey(kh, f16, sgm);
  if (opts?.useCache !== false) {
    const cached = policyCache.get(key);
    if (cached) return cached;
  }

  const t0 = performance.now();
  const { device } = kh;
  const N = 768;
  const K = 768;
  const maxM = 512;
  const eltB = f16 ? 2 : 4;
  const aBuf = device.createBuffer({ size: maxM * K * eltB, usage: GPUBufferUsage.STORAGE });
  const wBuf = device.createBuffer({ size: N * K * eltB, usage: GPUBufferUsage.STORAGE });
  const bBuf = device.createBuffer({ size: N * eltB, usage: GPUBufferUsage.STORAGE });
  const cBuf = device.createBuffer({ size: maxM * N * eltB, usage: GPUBufferUsage.STORAGE });

  const tsSupported = kh.hasTimestamps;
  const querySet = tsSupported ? device.createQuerySet({ type: 'timestamp', count: 2 }) : null;
  const resolveBuf = tsSupported ? device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }) : null;
  const readBuf = tsSupported ? device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }) : null;

  const mods = {
    tile8: device.createShaderModule({ code: wgsl(KERNELS.mmtile8, f16) }),
    tile16: device.createShaderModule({ code: wgsl(KERNELS.mmtile16, f16) }),
    tile32: device.createShaderModule({ code: wgsl(KERNELS.mmtile, f16) }),
    sgm: sgm
      ? device.createShaderModule({ code: sgmMatmulKernel(sgm, f16, kh.subgroupMatrixFeature ?? undefined) })
      : null,
  };

  const makePipe = (module: GPUShaderModule, M: number): { pipeline: GPUComputePipeline; bindGroup: GPUBindGroup } => {
    const pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module, entryPoint: 'main', constants: { M, N, K, ACT: 0 } },
    });
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: aBuf } },
        { binding: 1, resource: { buffer: wBuf } },
        { binding: 2, resource: { buffer: bBuf } },
        { binding: 3, resource: { buffer: cBuf } },
      ],
    });
    return { pipeline, bindGroup };
  };

  const timeOne = async (
    module: GPUShaderModule, M: number, gx: number, gy: number,
  ): Promise<number> => {
    const { pipeline, bindGroup } = makePipe(module, M);
    // Warmup
    {
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(gx, gy);
      pass.end();
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
    }
    const trials: number[] = [];
    const reps = 3;
    const batch = 4;
    for (let r = 0; r < reps; r += 1) {
      if (tsSupported && querySet && resolveBuf && readBuf) {
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass({
          timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
        });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        for (let b = 0; b < batch; b += 1) pass.dispatchWorkgroups(gx, gy);
        pass.end();
        enc.resolveQuerySet(querySet, 0, 2, resolveBuf, 0);
        enc.copyBufferToBuffer(resolveBuf, 0, readBuf, 0, 16);
        device.queue.submit([enc.finish()]);
        await readBuf.mapAsync(GPUMapMode.READ);
        const ts = new BigUint64Array(readBuf.getMappedRange());
        const us = Number(ts[1] - ts[0]) / 1000 / batch;
        readBuf.unmap();
        trials.push(us);
      } else {
        const start = performance.now();
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        for (let b = 0; b < batch; b += 1) pass.dispatchWorkgroups(gx, gy);
        pass.end();
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        trials.push(((performance.now() - start) * 1000) / batch);
      }
    }
    return median(trials);
  };

  try {
    const samples: MatmulSample[] = [];
    for (const M of [32, 128, 512]) {
      const tile8Us = await timeOne(mods.tile8, M, Math.ceil(N / 32), Math.ceil(M / 8));
      const tile16Us = await timeOne(mods.tile16, M, Math.ceil(N / 32), Math.ceil(M / 16));
      const tile32Us = await timeOne(mods.tile32, M, Math.ceil(N / 64), Math.ceil(M / 32));
      const sgmDims = sgm ? sgmTileDims(sgm) : null;
      const sgmUs = mods.sgm && sgmDims
        ? await timeOne(mods.sgm, M, Math.ceil(N / sgmDims.bn), Math.ceil(M / sgmDims.bm))
        : undefined;
      samples.push({ M, tile8Us, tile16Us, tile32Us, sgmUs });
    }
    const policy = pickMatmulPolicy(samples, performance.now() - t0);
    policyCache.set(key, policy);
    return policy;
  } finally {
    aBuf.destroy();
    wBuf.destroy();
    bBuf.destroy();
    cBuf.destroy();
    querySet?.destroy();
    resolveBuf?.destroy();
    readBuf?.destroy();
  }
}
