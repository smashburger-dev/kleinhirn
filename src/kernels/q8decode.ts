// R5 webgpuQ8 'decode' (default, src/encoder.ts): the q8 matrices decoded once at load on the GPU into
// the storage type. Loaded by loadGpu (src/webgpu-backend.ts) for every q8 manifest unless webgpuQ8
// is 'int8'; with 'int8' this chunk is not downloaded. Imports its WGSL fragments itself, so it does
// not pull in q8.ts; q8.ts takes them from here, so they do not become a shared chunk.

import { wgsl } from './index.ts';
import q8DecodeSrc from './q8/q8-decode.wgsl?raw';
import q8W from './q8/q8-w.wgsl?raw';
import q8Scales from './q8/q8-scales.wgsl?raw';
import q8DecF16 from './q8/q8-dec-f16.wgsl?raw';
import q8DecF32 from './q8/q8-dec-f32.wgsl?raw';
import type { LoadedWeights } from '../weights.ts';

export { q8DecF16, q8DecF32, q8Scales, q8W };

/** The decode kernel of q8Decode for f16 or f32 storage. */
export function q8DecodeKernel(f16: boolean): string {
  if (!q8DecodeSrc.includes('{{DECLS}}')) throw new Error('q8DecodeKernel: placeholder missing');
  const decls = q8W.trimEnd() + q8Scales + (f16 ? q8DecF16 : q8DecF32);
  return wgsl(q8DecodeSrc.replace('{{DECLS}}', decls), f16);
}

// R5 webgpuQ8 'decode': each q8 matrix is decoded once into an f16 (or f32) buffer with the decode of
// the tile kernels, its scales are freed, and the manifest entry takes the storage dtype. EncoderModel
// builds its q8 name set from the manifest after the load, so the plan then has no q8 ops.
export async function q8Decode(device: GPUDevice, weights: LoadedWeights, f16: boolean): Promise<void> {
  const t0 = performance.now();
  const { manifest, tensors } = weights;
  const module = device.createShaderModule({ code: q8DecodeKernel(f16) });
  const pipelines = new Map<number, GPUComputePipeline>();
  for (const t of manifest.tensors) {
    if (t.dtype !== 'q8') continue;
    const scales = manifest.tensors.find((s) => s.scalesOf === t.name);
    const [n, k] = t.shape;
    if (!scales) throw new Error(`q8Decode: ${t.name} has no scales`);
    if (k % 4 !== 0) throw new Error(`q8Decode: ${t.name} has K = ${k}, K must be a multiple of 4`);
    const q8Buf = tensors.get(t.name);
    const scaleBuf = tensors.get(scales.name);
    if (!q8Buf || !scaleBuf) throw new Error(`q8Decode: ${t.name} is not on the GPU`);
    if (!pipelines.has(k)) {
      pipelines.set(k, device.createComputePipeline({
        layout: 'auto', compute: { module, entryPoint: 'main', constants: { K: k } },
      }));
    }
    const pipeline = pipelines.get(k)!;
    const size = n * k * (f16 ? 2 : 4);
    const out = device.createBuffer({
      size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    const bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: out } },
      { binding: 1, resource: { buffer: q8Buf } },
      { binding: 4, resource: { buffer: scaleBuf } },
    ] });
    const groups = Math.ceil(n * k / 4 / 64);
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(Math.min(groups, 65535), Math.ceil(groups / 65535));
    pass.end();
    device.queue.submit([enc.finish()]);
    q8Buf.destroy();
    scaleBuf.destroy();
    tensors.set(t.name, out);
    tensors.delete(scales.name);
    weights.gpuBytes += size - q8Buf.size - scaleBuf.size;
    t.dtype = f16 ? 'f16' : 'f32';
  }
  await device.queue.onSubmittedWorkDone();
  weights.timing.decodeMs = performance.now() - t0;
}
