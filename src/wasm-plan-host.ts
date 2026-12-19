// Message handler of the WASM executor (R2): what the worker (src/wasm-plan-worker.ts) does with
// each request, as a plain function so the Node parity run can call it without a worker.
// Requests run strictly in arrival order. The weights wait in their shards until the first plan
// arrives: its matmuls decide which tensors are stored in panels.

import { dequantizeQ4 } from './convert/q4.ts';
import { halfBitsToFloat32 } from './half.ts';
import type { RunInput } from './plan/executor.ts';
import type { Plan } from './plan/ir.ts';
import { positionColumns } from './plan/positions.ts';
import {
  DEFAULT_SPLIT, panelWeights, resolveBuild, WasmPlanRuntime, type OpProfile, type SpawnHelper, type ThreadSplit,
  type WasmBuild, type WasmPlan,
} from './plan/wasm.ts';
import type { TensorDesc } from './weights.ts';

// The f32 values of one manifest tensor (R5 W1). f32 is the bytes, f16 converts exactly, q8 decodes
// with its scales entry as w = f32(q) * f32(s): the product of an int8 and an f16 value is exact in
// double, so Math.fround rounds it once, as the simulation does (convert/k28_int8_sim.py).
export function tensorF32(t: TensorDesc, bytes: ArrayBuffer, scales?: ArrayBuffer): Float32Array {
  if (t.dtype === 'f32') return new Float32Array(bytes);
  if (t.dtype === 'f16') return halfBitsToFloat32(new Uint16Array(bytes));
  if (t.dtype === 'q4' && scales !== undefined) {
    return dequantizeQ4(new Uint32Array(bytes), new Uint32Array(scales), t.shape[0], t.shape[1], false);
  }
  if (t.dtype !== 'q8' || scales === undefined) throw new Error(`weight ${t.name}: dtype ${t.dtype} without scales`);
  const [N, K] = t.shape;
  const G = Math.ceil(K / 32);
  const q = new Int8Array(bytes);
  const s = halfBitsToFloat32(new Uint16Array(scales));
  if (q.length !== N * K || s.length !== N * G) throw new Error(`weight ${t.name}: q8 sizes do not match [${N}, ${K}]`);
  const out = new Float32Array(N * K);
  for (let n = 0; n < N; n += 1) {
    for (let k = 0; k < K; k += 1) out[n * K + k] = Math.fround(q[n * K + k] * s[n * G + (k >> 5)]);
  }
  return out;
}

// How a q8 manifest's matmul weights sit in the arena (R5): 'int8' keeps them as int8 panels with
// f32 scales (W2, default), 'decode' stores f32 panels decoded at load (W1, the equality reference).
export type Q8Storage = 'int8' | 'decode';

export type HostRequest =
  | { type: 'init'; shards: ArrayBuffer[]; tensors: TensorDesc[]; build?: WasmBuild | 'auto';
    threads?: number | 'auto'; split?: Partial<ThreadSplit>; q8?: Q8Storage;
    // R5 stage 3b: one positions plan per layer (src/plan/positions.ts), run before the first plan
    positions?: Plan[] }
  | { type: 'close' }
  | { type: 'plan'; pid: number; plan: Plan }
  | { type: 'sync' }
  | { type: 'run'; pid: number; input: RunInput; rows: number; profile?: number }
  | { type: 'destroy'; pid: number };

export interface HostReply {
  out?: Float32Array;
  memoryBytes?: number;
  weightBytes?: number;
  error?: string;
  profile?: OpProfile;
  build?: WasmBuild;
  threads?: number;
  // why the executor runs fewer threads than asked (no isolation, no SharedArrayBuffer, ...)
  threadNote?: string;
}

// 'auto' (R8 hc8): the core count, at most 8. On the M1 Pro (8 P-cores, 2 E-cores; Chromium and
// Firefox report 10) 8 threads beat 10 in every searched cell (FINDINGS §57); other devices are
// not measured.
const AUTO_MAX = 8;

// Thread count from the option; more than one needs SharedArrayBuffer,
// cross-origin isolation (where the environment reports it) and a way to start helpers.
function threadsFor(asked: number | 'auto' | undefined, cores: number, canSpawn: boolean): { n: number; note?: string } {
  const want = asked === 'auto' ? Math.min(cores, AUTO_MAX) : Math.max(1, Math.floor(asked ?? 1));
  if (want <= 1) return { n: 1 };
  if (typeof SharedArrayBuffer === 'undefined') return { n: 1, note: 'no SharedArrayBuffer' };
  if ((globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated === false) return { n: 1, note: 'not cross-origin isolated' };
  if (!canSpawn) return { n: 1, note: 'no helper workers' };
  return { n: want };
}

// R5 stage 3b: pos_query and pos_key of each layer as f32 weights in the arena (plain row-major
// [M, H], the attention kernels pack them per call). Each positions plan runs in the arena above a
// mark that is released after its output is copied out, so the arena keeps only the columns.
function addPositions(rt: WasmPlanRuntime, plans: Plan[]): void {
  const done = plans.map((plan, l) => {
    const M = plan.output.rows;
    const width = plan.output.cols;
    const H = width / 3;
    const mark = rt.mark();
    const p = rt.plan(plan);
    p.run(M);
    const out = p.readOutput();
    rt.release(mark);
    return { l, M, H, query: positionColumns(out, M, width, 0, H), key: positionColumns(out, M, width, H, H) };
  });
  for (const { l, M, H, query, key } of done) {
    rt.addWeight({ name: `layers.${l}.pos_query`, shape: [M, H], data: query }, false);
    rt.addWeight({ name: `layers.${l}.pos_key`, shape: [M, H], data: key }, false);
  }
}

// wasm(build, threaded): the bytes or module of plan.wasm, plan-relaxed.wasm, or their -mt builds.
// spawn starts a helper worker (absent: one thread); cores is the thread count of 'auto'.
export function createHost(
  wasm: (build: WasmBuild, threaded: boolean) => Promise<BufferSource | WebAssembly.Module>,
  spawn?: SpawnHelper, cores: () => number = () => 1,
): (m: HostRequest) => Promise<HostReply> {
  let rt: WasmPlanRuntime | undefined;
  let pending: { shards: ArrayBuffer[]; tensors: TensorDesc[] } | undefined;
  let int8 = true;
  let positions: Plan[] | undefined;
  const plans = new Map<number, WasmPlan>();
  // A failed plan message has no reply of its own: the next sync reports it.
  let failure: string | undefined;
  let chain: Promise<unknown> = Promise.resolve();

  const sizes = (): HostReply => ({ memoryBytes: rt?.memoryBytes, weightBytes: rt?.weightBytes });

  const handle = async (m: HostRequest): Promise<HostReply> => {
    switch (m.type) {
      case 'init': {
        const build = resolveBuild(m.build);
        int8 = (m.q8 ?? 'int8') === 'int8';
        const t = threadsFor(m.threads, cores(), spawn !== undefined);
        let note = t.note;
        if (t.n > 1) {
          try {
            rt = await WasmPlanRuntime.createThreaded(await wasm(build, true), t.n, spawn!, { ...DEFAULT_SPLIT, ...m.split });
          } catch (e) {
            note = `threaded build failed: ${e instanceof Error ? e.message : String(e)}`.slice(0, 200);
          }
        }
        rt ??= await WasmPlanRuntime.create(await wasm(build, false));
        pending = { shards: m.shards, tensors: m.tensors };
        positions = m.positions;
        return { ...sizes(), build, threads: rt.threads, ...(note ? { threadNote: note } : {}) };
      }
      case 'close':
        rt?.stopThreads();
        return {};
      case 'plan': {
        try {
          if (!rt) throw new Error('wasm executor: plan before init');
          if (pending) {
            // the positions plans share the panel roles of the bucket plans (same qkv matmuls)
            const panel = panelWeights([m.plan, ...(positions ?? [])]);
            // a q8 tensor's scales entry is read with it, never added as a weight of its own
            const scalesOf = new Map(pending.tensors.flatMap((t) => (t.scalesOf !== undefined ? [[t.scalesOf, t] as const] : [])));
            const slice = (t: TensorDesc): ArrayBuffer => pending!.shards[t.shard].slice(t.offset, t.offset + t.byteLength);
            for (const t of pending.tensors) {
              if (t.scalesOf !== undefined) continue;
              const sc = scalesOf.get(t.name);
              // Engine v2: a q4-g32 matmul weight stays packed (panels), its metadata as f32 beside it
              if (t.dtype === 'q4' && sc !== undefined && panel.has(t.name)) {
                rt.addQ4(t.name, t.shape, new Uint32Array(slice(t)), new Uint32Array(slice(sc)));
                continue;
              }
              // R5 W2: an int8 matmul weight stays int8 (panels), its scales as f32 beside it
              if (int8 && t.dtype === 'q8' && sc !== undefined && panel.has(t.name)) {
                rt.addQ8(t.name, t.shape, new Int8Array(slice(t)), halfBitsToFloat32(new Uint16Array(slice(sc))));
                continue;
              }
              rt.addWeight({ name: t.name, shape: t.shape, data: tensorF32(t, slice(t), sc && slice(sc)) }, panel.has(t.name));
            }
            if (positions) addPositions(rt, positions);
            pending = undefined;
            positions = undefined;
          }
          plans.set(m.pid, rt.plan(m.plan));
        } catch (e) {
          failure ??= `plan L${m.plan.length} B${m.plan.batch}: ${e instanceof Error ? e.message : String(e)}`;
        }
        return {};
      }
      case 'sync':
        return failure ? { error: failure } : sizes();
      case 'run': {
        const p = plans.get(m.pid);
        if (!p) throw new Error(failure ?? `wasm executor: plan ${m.pid} missing`);
        p.upload(m.input);
        if (m.profile) {
          const profile = p.profile(m.rows, m.profile, () => performance.now());
          return { out: p.readOutput(), profile, ...sizes() };
        }
        p.run(m.rows);
        return { out: p.readOutput(), ...sizes() };
      }
      case 'destroy':
        plans.delete(m.pid);
        return {};
      default:
        throw new Error(`wasm executor: request ${(m as { type: string }).type}`);
    }
  };

  return (m) => {
    const next = chain.then(() => handle(m));
    chain = next.catch(() => {});
    return next;
  };
}
