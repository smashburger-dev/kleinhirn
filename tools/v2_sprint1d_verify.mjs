// Real WebGPU hardware verification & timestamp-query benchmark for Engine v2 Sprint 1d.
// Benchmarks:
//   A) mmvec (plain barriers & +subgroups subgroupAdd) vs mmtile8 across M=1,2,4,8 (f16, q8, q4-g32)
//   B) Direct-load zero-barrier mm_sgm v2 (32x32 & 32x64) vs mmtile across M=45(ACT=2),128,512
// Reusable locally (Mac M1-M6) and headless on Vulkan Linux (Modal / RunPod) via env vars:
//   KH_HEADLESS=1   launch headless Chromium (e.g. Linux Vulkan)
//   KH_VULKAN=1     add ANGLE/Vulkan flags for NVIDIA/AMD/Intel Linux GPUs
//   KH_OUT=path     write raw JSON output to file
//
// Usage: node tools/v2_sprint1d_verify.mjs

import { chromium } from '@playwright/test';
import { createServer } from 'vite';
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');

const HTML = `<!doctype html><html><body><pre id="out">running</pre><script type="module">
import { getDevice, scopedCall } from '/src/device.ts';
import { KERNELS, wgsl } from '/src/kernels/index.ts';
import { withSubgroups } from '/src/kernels/subgroups.ts';
import { q8Kernel } from '/src/kernels/q8.ts';
import { q4Kernel } from '/src/kernels/q4.ts';
import { sgmMatmulKernel, sgmTileDims } from '/src/kernels/mm_sgm.ts';
import { quantizeQ8 } from '/src/convert/q8.ts';
import { quantizeQ4, dequantizeQ4 } from '/src/convert/q4.ts';
import { halfBitsToFloat32 } from '/src/half.ts';

const f32ToF16Bits = (a) => { const h = new Float16Array(a.length); h.set(a); return new Uint16Array(h.buffer); };
const f16Round = (a) => { const h = new Float16Array(a.length); h.set(a); return new Float32Array(h); };
function median(xs) { const s = [...xs].sort((a, b) => a - b); return s[s.length >> 1]; }
function makeRng(seed) { let s = seed >>> 0; return () => { s = (Math.imul(s, 1103515245) + 12345) >>> 0; return (s / 4294967296) * 2 - 1; }; }
function maxDiff(a, b) { let m = 0; for (let i = 0; i < a.length; i++) { const d = Math.abs(a[i] - b[i]); if (!Number.isFinite(d)) return Infinity; if (d > m) m = d; } return m; }
function gelu(v) {
  const u = v * 0.7071067811865476;
  const t = 1.0 / (1.0 + 0.3275911 * Math.abs(u));
  const p = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  const e = 1.0 - p * Math.exp(-u * u);
  return 0.5 * v * (1.0 + (v >= 0 ? e : -e));
}
function matmulRef(a, w, b, M, N, K, act = 0) {
  const out = new Float32Array(M * N);
  for (let m = 0; m < M; m++) {
    for (let n = 0; n < N; n++) {
      let s = 0;
      const ao = m * K, wo = n * K;
      for (let k = 0; k < K; k++) s += a[ao + k] * w[wo + k];
      const v = s + b[n];
      out[m * N + n] = act === 2 ? gelu(v) : v;
    }
  }
  return out;
}
function dequantQ8(q, scales, N, K, f16Out) {
  const G = Math.ceil(K / 32);
  const sF = halfBitsToFloat32(scales);
  const out = new Float32Array(N * K);
  for (let n = 0; n < N; n++) {
    for (let k = 0; k < K; k++) {
      const v = q[n * K + k] * sF[n * G + (k >> 5)];
      out[n * K + k] = f16Out ? new Float16Array([v])[0] : v;
    }
  }
  return out;
}
function makeBuf(device, data) {
  const bytes = data.byteLength;
  const padded = Math.ceil(bytes / 4) * 4;
  const b = device.createBuffer({ size: padded, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
  if (bytes % 4 === 0) device.queue.writeBuffer(b, 0, data);
  else { const tmp = new Uint8Array(padded); tmp.set(new Uint8Array(data.buffer, data.byteOffset, bytes)); device.queue.writeBuffer(b, 0, tmp); }
  return b;
}
function makeEmpty(device, bytes) {
  return device.createBuffer({ size: Math.ceil(bytes / 4) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
}
async function readBuf(device, buf, bytes, f16) {
  const stage = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buf, 0, stage, 0, bytes);
  device.queue.submit([enc.finish()]);
  await stage.mapAsync(GPUMapMode.READ);
  const raw = stage.getMappedRange().slice(0);
  stage.unmap(); stage.destroy();
  return f16 ? halfBitsToFloat32(new Uint16Array(raw)) : new Float32Array(raw);
}
async function timeBatched(kh, pipeline, bindGroup, gx, gy, batch = 12, warmup = 6, reps = 15) {
  const { device } = kh;
  const qs = kh.hasTimestamps ? device.createQuerySet({ type: 'timestamp', count: 2 }) : null;
  const resolve = qs ? device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }) : null;
  const stage = qs ? device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }) : null;
  const runOnce = (timed) => {
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass(timed && qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : undefined);
    pass.setPipeline(pipeline); pass.setBindGroup(0, bindGroup);
    for (let i = 0; i < batch; i++) pass.dispatchWorkgroups(gx, gy);
    pass.end();
    if (timed && qs) { enc.resolveQuerySet(qs, 0, 2, resolve, 0); enc.copyBufferToBuffer(resolve, 0, stage, 0, 16); }
    device.queue.submit([enc.finish()]);
  };
  for (let i = 0; i < warmup; i++) runOnce(false);
  await device.queue.onSubmittedWorkDone();
  const times = [];
  for (let i = 0; i < reps; i++) {
    if (qs) {
      runOnce(true);
      await stage.mapAsync(GPUMapMode.READ);
      const v = new BigUint64Array(stage.getMappedRange());
      times.push(Number(v[1] - v[0]) / 1000 / batch);
      stage.unmap();
    } else {
      const t0 = performance.now();
      runOnce(false);
      await device.queue.onSubmittedWorkDone();
      times.push(((performance.now() - t0) * 1000) / batch);
    }
  }
  qs?.destroy(); resolve?.destroy(); stage?.destroy();
  return median(times);
}

try {
  const kh = await getDevice(true, false);
  const { device } = kh;
  const rawConfigs = [...(kh.adapter.info?.subgroupMatrixConfigs ?? [])].map((c) => ({
    componentType: c.componentType, resultComponentType: c.resultComponentType, M: c.M, N: c.N, K: c.K,
  }));
  const out = {
    adapter: kh.adapterInfo,
    hasF16: kh.hasF16,
    hasSubgroups: kh.hasSubgroups,
    hasTimestamps: kh.hasTimestamps,
    subgroupMatrixFeature: kh.subgroupMatrixFeature,
    subgroupMatrixConfigs: rawConfigs,
    benchA_mmvec: [],
    benchB_sgmV2: [],
  };

  const next = makeRng(20261219);
  const makePipe = (code, M, N, K, act, bufs) => scopedCall(kh, () => {
    const p = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code }), entryPoint: 'main', constants: { M, N, K, ACT: act } },
    });
    const bg = device.createBindGroup({
      layout: p.getBindGroupLayout(0),
      entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })),
    });
    return { p, bg };
  }, async (x) => x);

  // ---- Benchmark A: mmvec (plain & +sg) vs mmtile8 across M=1,2,4,8 (f16, q8, q4-g32) ----
  const vecShapes = [
    [1, 1024, 3072],
    [2, 1024, 3072],
    [4, 1024, 3072],
    [8, 1024, 3072],
    [1, 3072, 1024],
    [4, 3072, 1024],
    [8, 3072, 1024],
  ];
  for (const [M, N, K] of vecShapes) {
    const aF32 = new Float32Array(M * K);
    const wF32 = new Float32Array(N * K);
    const bF32 = new Float32Array(N);
    for (let i = 0; i < aF32.length; i++) aF32[i] = next() * 0.5;
    for (let i = 0; i < wF32.length; i++) wF32[i] = next() * 0.12;
    for (let i = 0; i < bF32.length; i++) bF32[i] = next() * 0.05;

    const aBuf = makeBuf(device, f32ToF16Bits(aF32));
    const wF16Buf = makeBuf(device, f32ToF16Bits(wF32));
    const bBuf = makeBuf(device, f32ToF16Bits(bF32));
    const cBuf = makeEmpty(device, M * N * 2);
    const { q, scales } = quantizeQ8(wF32, N, K);
    const wQ8Buf = makeBuf(device, new Uint32Array(q.buffer, q.byteOffset, q.byteLength / 4));
    const sQ8Buf = makeBuf(device, new Uint32Array(scales.buffer, scales.byteOffset, scales.byteLength / 4));
    const { packed, meta } = quantizeQ4(wF32, N, K);
    const wQ4Buf = makeBuf(device, packed);
    const sQ4Buf = makeBuf(device, meta);

    const wBytes = {
      f16: N * K * 2,
      q8: N * K + (N * K / 32) * 2,
      q4: (N * K) / 2 + (N * K / 32) * 4,
    };
    const row = { shape: M + 'x' + N + 'x' + K };
    for (const fmt of ['f16', 'q8', 'q4']) {
      const bufs = fmt === 'f16' ? [aBuf, wF16Buf, bBuf, cBuf]
        : fmt === 'q8' ? [aBuf, wQ8Buf, bBuf, cBuf, sQ8Buf]
        : [aBuf, wQ4Buf, bBuf, cBuf, sQ4Buf];
      const baseCode = (k) => fmt === 'f16' ? wgsl(KERNELS[k], true) : fmt === 'q8' ? q8Kernel(KERNELS[k], true) : q4Kernel(KERNELS[k], true);
      const t8 = await makePipe(baseCode('mmtile8'), M, N, K, 0, bufs);
      const vp = await makePipe(baseCode('mmvec'), M, N, K, 0, bufs);
      const vs = kh.hasSubgroups ? await makePipe(withSubgroups('mmvec', baseCode('mmvec')), M, N, K, 0, bufs) : null;

      const t8Us = await timeBatched(kh, t8.p, t8.bg, Math.ceil(N / 32), Math.ceil(M / 8), 16);
      const vpUs = await timeBatched(kh, vp.p, vp.bg, Math.ceil(N / 4), 1, 16);
      const vsUs = vs ? await timeBatched(kh, vs.p, vs.bg, Math.ceil(N / 4), 1, 16) : null;

      let err = null;
      if (M === 1 && N === 1024) {
        const wRef = fmt === 'f16' ? f16Round(wF32) : fmt === 'q8' ? dequantQ8(q, scales, N, K, true) : dequantizeQ4(packed, meta, N, K, true);
        const ref = matmulRef(f16Round(aF32), wRef, f16Round(bF32), M, N, K, 0);
        const run = vs ?? vp;
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(run.p); pass.setBindGroup(0, run.bg); pass.dispatchWorkgroups(Math.ceil(N / 4), 1);
        pass.end();
        device.queue.submit([enc.finish()]);
        const got = await readBuf(device, cBuf, M * N * 2, true);
        err = +maxDiff(got, ref).toExponential(2);
      }

      const bestVec = vsUs ?? vpUs;
      row[fmt] = {
        mmtile8Us: +t8Us.toFixed(1),
        mmvecUs: +vpUs.toFixed(1),
        ...(vsUs !== null ? { mmvecSgUs: +vsUs.toFixed(1) } : {}),
        speedup: +(t8Us / bestVec).toFixed(2) + 'x',
        GBs: +((wBytes[fmt] / (bestVec * 1e-6)) / 1e9).toFixed(1),
        ...(err !== null ? { maxErr: err } : {}),
      };
    }
    out.benchA_mmvec.push(row);
    aBuf.destroy(); wF16Buf.destroy(); bBuf.destroy(); cBuf.destroy();
    wQ8Buf.destroy(); sQ8Buf.destroy(); wQ4Buf.destroy(); sQ4Buf.destroy();
  }

  // ---- Benchmark B: Direct-Load Zero-Barrier mm_sgm v2 vs mmtile ----
  const sgmShapes = [
    [45, 768, 768, 2],
    [128, 3072, 768, 0],
    [512, 3072, 1024, 0],
  ];
  const cfgF32 = rawConfigs.find((c) => c.componentType === 'f32' && c.resultComponentType === 'f32' && c.M === 8 && c.N === 8 && c.K === 8);
  const cfgF16 = rawConfigs.find((c) => c.componentType === 'f16' && c.resultComponentType === 'f16' && c.M === 8 && c.N === 8 && c.K === 8);
  const cfgMix = rawConfigs.find((c) => c.componentType === 'f16' && c.resultComponentType === 'f32' && c.M === 16 && c.N === 16 && c.K === 16);

  for (const [M, N, K, act] of sgmShapes) {
    const aF32 = new Float32Array(M * K);
    const wF32 = new Float32Array(N * K);
    const bF32 = new Float32Array(N);
    for (let i = 0; i < aF32.length; i++) aF32[i] = next() * 0.4;
    for (let i = 0; i < wF32.length; i++) wF32[i] = next() * 0.1;
    for (let i = 0; i < bF32.length; i++) bF32[i] = next() * 0.05;
    const flops = 2 * M * N * K;
    const row = { shape: M + 'x' + N + 'x' + K, act };

    const runSgm = async (storageF16, cfg, tile, label) => {
      const aB = makeBuf(device, storageF16 ? f32ToF16Bits(aF32) : aF32);
      const wB = makeBuf(device, storageF16 ? f32ToF16Bits(wF32) : wF32);
      const bB = makeBuf(device, storageF16 ? f32ToF16Bits(bF32) : bF32);
      const cB = makeEmpty(device, M * N * (storageF16 ? 2 : 4));
      const code = cfg
        ? sgmMatmulKernel(cfg, storageF16, kh.subgroupMatrixFeature ?? 'chromium-experimental-subgroup-matrix', tile)
        : wgsl(KERNELS.mmtile, storageF16);
      const dims = cfg ? sgmTileDims(cfg, tile) : { bm: 32, bn: 64 };
      const vx = Math.ceil(N / dims.bn), vy = Math.ceil(M / dims.bm);
      const { p, bg } = await makePipe(code, M, N, K, act, [aB, wB, bB, cB]);
      const us = await timeBatched(kh, p, bg, vx, vy, M <= 45 ? 10 : 6);
      let err = null;
      if (M === 45) {
        const ref = matmulRef(storageF16 ? f16Round(aF32) : aF32, storageF16 ? f16Round(wF32) : wF32, storageF16 ? f16Round(bF32) : bF32, M, N, K, act);
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(p); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(vx, vy);
        pass.end();
        device.queue.submit([enc.finish()]);
        const got = await readBuf(device, cB, M * N * (storageF16 ? 2 : 4), storageF16);
        err = +maxDiff(got, ref).toExponential(2);
      }
      aB.destroy(); wB.destroy(); bB.destroy(); cB.destroy();
      row[label] = { us: +us.toFixed(1), tflops: +((flops / (us * 1e-6)) / 1e12).toFixed(2), ...(err !== null ? { maxErr: err } : {}) };
    };

    await runSgm(true, null, '32x64', 'mmtile_f16');
    await runSgm(false, null, '32x64', 'mmtile_f32');
    if (cfgMix) {
      await runSgm(true, cfgMix, '32x32', 'sgm_f16to32_32x32');
      await runSgm(true, cfgMix, '32x64', 'sgm_f16to32_32x64');
    }
    if (cfgF32) {
      await runSgm(false, cfgF32, '32x32', 'sgm_f32_direct_32x32');
      await runSgm(false, cfgF32, '32x64', 'sgm_f32_direct_32x64');
      await runSgm(true, cfgF32, '32x32', 'sgm_f32_stF16_32x32');
    }
    if (cfgF16) {
      await runSgm(true, cfgF16, '32x32', 'sgm_f16_direct_32x32');
      await runSgm(true, cfgF16, '32x64', 'sgm_f16_direct_32x64');
    }
    out.benchB_sgmV2.push(row);
  }

  document.getElementById('out').textContent = JSON.stringify(out, null, 2);
} catch (e) {
  document.getElementById('out').textContent = 'ERROR: ' + (e?.stack || String(e));
}
</script></body></html>`;

const server = await createServer({
  root: ROOT,
  plugins: [{
    name: 'v2-sprint1d-verify-html',
    configureServer(srv) {
      srv.middlewares.use(async (req, res, next) => {
        if (req.url === '/__v2_sprint1d_verify.html') {
          res.setHeader('Content-Type', 'text/html');
          res.end(await srv.transformIndexHtml(req.url, HTML));
          return;
        }
        next();
      });
    },
  }],
  server: { host: '127.0.0.1', port: 0, strictPort: false },
  logLevel: 'error',
});
await server.listen();
const addr = server.httpServer.address();
const url = `http://127.0.0.1:${addr.port}/__v2_sprint1d_verify.html`;

const args = ['--enable-unsafe-webgpu', '--enable-dawn-features=allow_unsafe_apis'];
if (process.env.KH_VULKAN === '1') {
  args.push('--use-gl=angle', '--use-angle=vulkan', '--enable-features=Vulkan', '--disable-vulkan-surface');
}
const browser = await chromium.launch({ headless: process.env.KH_HEADLESS === '1', args });
const page = await browser.newPage();
page.on('console', (m) => { if (m.type() === 'error') console.error('[browser]', m.text()); });
page.on('pageerror', (e) => console.error('[pageerror]', e.message));
await page.goto(url);
await page.waitForFunction(() => document.getElementById('out')?.textContent !== 'running', null, { timeout: 180000 });
const text = await page.textContent('#out');
if (process.env.KH_OUT) writeFileSync(process.env.KH_OUT, text + '\n');
console.log(text);
await browser.close();
await server.close();
if (text.startsWith('ERROR:')) process.exit(1);
