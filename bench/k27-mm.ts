/// <reference types="vite/client" />
// K27 matmul micro-benchmark: kernel variants on the encoder matmul shapes, f16 storage.
// Every variant computes C[M,N] = A[M,K] * W[N,K]^T + B[N] with the binding layout of
// src/kernels/matmul.wgsl (a, w, bias, c); its dispatch comes from the `// dispatch:`
// header line (tile rows and cols). GPU time per dispatch by timestamp queries
// (median of 30 passes after 10 warmup, each pass `reps` dispatches back to back over copies of W), output compared with the 16x16 kernel (bit-equal
// count and largest deviation). Minimum limits on the device.
// Query: ?variants=matmul,mmtile,...&shapes=128x2304x768,...  (M x N x K)
// Variant syntax: <name>[@S] for split-K (S partial sums, not for q8). Names:
//   <kernel>      a KERNELS entry, or bench/k27/variants/<kernel>.wgsl (f16)
//   <kernel>:q8   the int8 variant of a KERNELS entry, q8Kernel(KERNELS[kernel], true)
//   q8*           a complete int8 variant file bench/k27/variants/q8*.wgsl
// A q8 variant binds the int8 weights at 1 and the scales at 4 (no split-K). W holds the decoded
// int8 weights, f16(q * s) with q in [-127, 127] and s per 32 k, so an f16 kernel and its q8
// variant compute bit-identical outputs; the q8 variants read the int8 weights and the scales.

import { KERNELS, wgsl } from '../src/kernels/index.ts';
import { q8Kernel } from '../src/kernels/q8.ts';
import { median } from './metrics.ts';

const variantSrc = import.meta.glob('./k27/variants/*.wgsl', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;

interface Row { variant: string; shape: string; medianUs: number; bitEqual: number; maxAbsDiff: number; error?: string }
interface Result { stage: string; rows?: Row[]; error?: string; done?: boolean; limits?: Record<string, number> }
declare global {
  interface Window { khK27Mm?: Result }
}

// Float16Array is not in the ES2022 lib typings; minimal local type.
type F16Array = { [i: number]: number; readonly length: number; readonly buffer: ArrayBuffer };
type F16Ctor = new (x: ArrayLike<number> | number) => F16Array;
const F16 = (globalThis as unknown as { Float16Array: F16Ctor }).Float16Array;
const f16round = (globalThis as unknown as { Math: { f16round?: (x: number) => number } }).Math.f16round
  ?? ((x: number) => new F16([x])[0]);

interface Kernel { src: string; code: string; q8: boolean }

/** The raw source (for the tile header and the K check) and the final WGSL of a variant name. */
function kernel(name: string): Kernel {
  if (name.endsWith(':q8')) {
    const base = name.slice(0, -3);
    if (!(base in KERNELS)) throw new Error(`kernel ${base} missing`);
    const src = KERNELS[base as keyof typeof KERNELS];
    return { src, code: q8Kernel(src, true), q8: true };
  }
  const src = name in KERNELS ? KERNELS[name as keyof typeof KERNELS] : variantSrc[`./k27/variants/${name}.wgsl`];
  if (!src) throw new Error(`variant ${name} missing`);
  return { src, code: wgsl(src, true), q8: name.startsWith('q8') };
}

// Tile (rows x cols) per dispatch. Since R6 the dev server strips comments from the kernels
// (tools/wgsl_compact.ts), so the `// dispatch:` header is gone: the engine kernels take their
// tile from this table, variant files from a `_<rows>x<cols>` suffix of their name.
const TILES: Record<string, [number, number]> = { matmul: [16, 16], mmtile8: [8, 32], mmtile16: [16, 32], mmtile: [32, 64] };

function tileOf(name: string, src: string): [number, number] {
  const base = name.replace(/:q8$/, '');
  if (TILES[base]) return TILES[base];
  const n = base.match(/_(\d+)x(\d+)$/) ?? src.match(/\/\/ dispatch: (\d+)x(\d+)/);
  if (!n) throw new Error(`tile of ${name} unknown`);
  return [Number(n[1]), Number(n[2])];
}

function f16bits(x: number): number {
  const f = new Float32Array([x]); const u = new Uint32Array(f.buffer)[0];
  const s = (u >>> 16) & 0x8000; let e = ((u >>> 23) & 0xff) - 112; let m = u & 0x7fffff;
  if (e <= 0) return s; if (e >= 31) return s | 0x7c00;
  m += 0x1000; if (m & 0x800000) { m = 0; e += 1; }
  return s | (e << 10) | (m >>> 13);
}

async function main(): Promise<void> {
  const result: Result = { stage: 'boot', rows: [] };
  window.khK27Mm = result;
  try {
    const p = new URLSearchParams(location.search);
    const variants = (p.get('variants') ?? 'matmul,mmtile').split(',');
    const reps = Number(p.get('reps') ?? '16'); // dispatches per timed pass, back to back
    const shapes = (p.get('shapes') ?? '128x2304x768,128x768x768,128x3072x768,128x768x3072').split(',')
      .map((s) => s.split('x').map(Number));
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('no adapter');
    const device = await adapter.requestDevice({ requiredFeatures: ['shader-f16', 'timestamp-query'] });
    const lim: Record<string, number> = {};
    for (const k in device.limits) lim[k] = (device.limits as unknown as Record<string, number>)[k];
    result.limits = lim;
    let seed = 1;
    const rnd = () => { seed = (seed * 1103515245 + 12345) >>> 0; return (seed / 4294967296) * 2 - 1; };
    for (const [M, N, K] of shapes) {
      const shape = `${M}x${N}x${K}`;
      const mk = (n: number, scale: number) => {
        const h = new Uint16Array(n + (n % 2));
        for (let i = 0; i < n; i += 1) h[i] = f16bits(rnd() * scale);
        const b = device.createBuffer({ size: Math.ceil(h.byteLength / 16) * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(b, 0, h);
        return b;
      };
      // Quantized weights: q in [-127, 127] per (n, k), scale s per (n, 32-group). The rnd order is
      // A, q, B, scales, so A and B match the earlier runs.
      const G = Math.ceil(K / 32);
      const A = mk(M * K, 1);
      const q = new Int8Array(Math.ceil((N * K) / 16) * 16);
      for (let i = 0; i < N * K; i += 1) q[i] = Math.round(rnd() * 127);
      const B = mk(N, 0.1);
      const scales = new F16(Array.from({ length: N * G }, () => f16round(0.0002 + 0.0004 * Math.abs(rnd()))));
      const sBits = new Uint16Array(Math.ceil((N * G) / 8) * 8);
      sBits.set(new Uint16Array(scales.buffer));
      // f16 weights: fround(q * s), then Float16Array (round to nearest even), not f16bits (round half up).
      const wF = new F16(Math.ceil((N * K) / 8) * 8);
      for (let n = 0; n < N; n += 1) for (let k = 0; k < K; k += 1) {
        wF[n * K + k] = Math.fround(q[n * K + k] * scales[n * G + (k >> 5)]);
      }
      const upload = (data: ArrayBufferView<ArrayBuffer>, usage: number) => {
        const b = device.createBuffer({ size: data.byteLength, usage: usage | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(b, 0, data);
        return b;
      };
      const W = upload(new Uint16Array(wF.buffer), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
      const W8 = upload(q, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
      const S = upload(sBits, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
      // Copies of the weights, used in turn, so that a pass streams about 64 MB of distinct f16
      // weights like a forward does instead of reading one cache-resident matrix again.
      const nCopies = Math.min(16, Math.max(1, Math.ceil(64e6 / (N * K * 2))));
      const copies = [{ W, W8, S }];
      for (let c = 1; c < nCopies; c += 1) {
        const dup = (b: GPUBuffer) => {
          const d = device.createBuffer({ size: b.size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
          const e = device.createCommandEncoder();
          e.copyBufferToBuffer(b, 0, d, 0, b.size);
          device.queue.submit([e.finish()]);
          return d;
        };
        copies.push({ W: dup(W), W8: dup(W8), S: dup(S) });
      }
      const outBytes = Math.ceil((M * N * 2) / 16) * 16;
      const qs = device.createQuerySet({ type: 'timestamp', count: 2 });
      const qbuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      const qread = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      let reference: Uint16Array | null = null;
      for (const v of variants) {
        const row: Row = { variant: v, shape, medianUs: NaN, bitEqual: 0, maxAbsDiff: NaN };
        try {
          const [vname, splitText] = v.split('@');
          const split = Number(splitText ?? '1');
          const k = kernel(vname);
          if (k.q8 && split > 1) throw new Error('split not supported for q8');
          if (/needs K % (\d+)/i.test(k.src) && K % (Number(k.src.match(/needs K % (\d+)/i)?.[1]) * split) !== 0) throw new Error('K does not fit');
          const [tm, tn] = tileOf(vname, k.src);
          device.pushErrorScope('validation');
          const pipe = device.createComputePipeline({ layout: 'auto', compute: {
            module: device.createShaderModule({ code: k.code }), entryPoint: 'main',
            constants: { M, N, K, ACT: split > 1 ? 0 : 2, ...(split > 1 ? { SPLIT: split } : {}) } } });
          const C = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
          // Split-K (variant@S): partial sums into P, then mmreduce adds them with bias and GELU into C.
          const P = split > 1 ? device.createBuffer({ size: split * M * N * 4, usage: GPUBufferUsage.STORAGE }) : null;
          const bgs = copies.map((cp) => device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: A } }, { binding: 1, resource: { buffer: k.q8 ? cp.W8 : cp.W } },
            ...(P ? [] : [{ binding: 2, resource: { buffer: B } }]), { binding: 3, resource: { buffer: P ?? C } },
            ...(k.q8 ? [{ binding: 4, resource: { buffer: cp.S } }] : [])] }));
          const red = P ? device.createComputePipeline({ layout: 'auto', compute: {
            module: device.createShaderModule({ code: kernel('mmreduce').code }), entryPoint: 'main',
            constants: { M, N, ACT: 2, SPLIT: split } } }) : null;
          const redBg = red && P ? device.createBindGroup({ layout: red.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: P } }, { binding: 1, resource: { buffer: B } },
            { binding: 2, resource: { buffer: C } }] }) : null;
          const err = await device.popErrorScope();
          if (err) throw new Error(err.message);
          const times: number[] = [];
          for (let it = 0; it < 40; it += 1) {
            const enc = device.createCommandEncoder();
            const pass = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });
            for (let r = 0; r < reps; r += 1) {
              pass.setPipeline(pipe); pass.setBindGroup(0, bgs[r % bgs.length]);
              pass.dispatchWorkgroups(Math.ceil(N / tn) * split, Math.ceil(M / tm));
              if (red && redBg) {
                pass.setPipeline(red); pass.setBindGroup(0, redBg);
                pass.dispatchWorkgroups(Math.ceil((M * N) / 256));
              }
            }
            pass.end();
            enc.resolveQuerySet(qs, 0, 2, qbuf, 0);
            enc.copyBufferToBuffer(qbuf, 0, qread, 0, 16);
            device.queue.submit([enc.finish()]);
            await qread.mapAsync(GPUMapMode.READ);
            const t = new BigUint64Array(qread.getMappedRange().slice(0));
            qread.unmap();
            if (it >= 10) times.push(Number(t[1] - t[0]) / 1000 / reps);
          }
          row.medianUs = median([...times].sort((x, y) => x - y));
          const read = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
          const enc = device.createCommandEncoder();
          enc.copyBufferToBuffer(C, 0, read, 0, outBytes);
          device.queue.submit([enc.finish()]);
          await read.mapAsync(GPUMapMode.READ);
          const out = new Uint16Array(read.getMappedRange().slice(0, M * N * 2));
          read.unmap();
          if (!reference) reference = out;
          const half = (h: number) => { const s = h & 0x8000 ? -1 : 1; const e = (h >> 10) & 31; const m = h & 1023;
            return e === 0 ? s * m * 2 ** -24 : e === 31 ? NaN : s * (1 + m / 1024) * 2 ** (e - 15); };
          let eq = 0; let md = 0;
          for (let i = 0; i < out.length; i += 1) {
            if (out[i] === reference[i]) eq += 1;
            md = Math.max(md, Math.abs(half(out[i]) - half(reference[i])));
          }
          row.bitEqual = eq / out.length;
          row.maxAbsDiff = md;
          C.destroy(); read.destroy();
        } catch (e) {
          row.error = String(e).slice(0, 300);
        }
        result.rows?.push(row);
        result.stage = `${shape} ${v}`;
      }
      A.destroy(); B.destroy();
      for (const cp of copies) { cp.W.destroy(); cp.W8.destroy(); cp.S.destroy(); }
    }
    device.destroy();
    result.stage = 'done';
    result.done = true;
  } catch (e) {
    result.stage = 'error';
    result.error = String(e);
    result.done = true;
  }
}

void main();
