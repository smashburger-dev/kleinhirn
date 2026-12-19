// K27 diagnosis: kleinhirn per-dispatch GPU profile of one K28.8 model at bucket length L.
// EncoderModel (src) with buckets [L]; the PlanExecutor of the bucket times every
// dispatch in its own pass (profileForward 'dispatch'). 20 warmup calls, 20 profiles,
// median per dispatch name; wall time of 50 runIds calls next to it.
// S (default L) is the real sequence length of the calls: 1 <= S <= L, runs at S inside bucket L.
// Each op carries the kernel it ran at S (alt kernel by maxRows) and whether it is q8.
// Query: ?model=<slug>&L=128&limits=minimum|default&precision=f16|q8&S=128

import { EncoderModel } from '../src/index.ts';
import { median } from './metrics.ts';
import { loadInputs } from './k28/k28-8-common.ts';

interface Result {
  stage: string; info?: Record<string, unknown>; deviceLimits?: Record<string, number>;
  wallMedianMs?: number; gpuSumMedianMs?: number; precision?: string; S?: number;
  ops?: { name: string; medianUs: number; kernel?: string; q8?: boolean }[]; error?: string; done?: boolean;
}
declare global {
  interface Window { khK28KhProfile?: Result }
}

async function main(): Promise<void> {
  const result: Result = { stage: 'boot' };
  window.khK28KhProfile = result;
  try {
    const p = new URLSearchParams(location.search);
    const slug = p.get('model') ?? '';
    const L = Number(p.get('L') ?? '128');
    const limits = (p.get('limits') ?? 'minimum') as 'minimum' | 'default';
    const precision = p.get('precision') ?? 'f16';
    if (precision !== 'f16' && precision !== 'q8') throw new Error(`precision ${precision}: want f16 or q8`);
    const S = Number(p.get('S') ?? L);
    if (!Number.isInteger(S) || S < 1 || S > L) throw new Error(`S ${S}: want an integer with 1 <= S <= ${L}`);
    result.precision = precision;
    result.S = S;
    const inputs = await loadInputs(slug, L);
    const enc = await EncoderModel.load({
      manifestUrl: `/models/k28/${slug}/${precision}/manifest.json`, precision, buckets: [L], limits,
    });
    result.info = enc.info();
    // Internals reached on purpose (diagnosis page): the bucket's executor and the input packing of runIds.
    const anyEnc = enc as unknown as {
      plans: Map<number, {
        plan: { segments: { prefix: string; ops: { name: string; kernel: string; q8?: boolean; alts?: { kernel: string; maxRows: number }[] }[] }[] };
        profileForward: (i: unknown, g: 'dispatch', s: number) => Promise<{ times: Record<string, number> } | null>;
        device: GPUDevice;
      }>;
      maskAndTypes: (i: unknown[], len: number) => { mask: Float32Array; typeIds?: Uint32Array };
      wordRows: (i: unknown[], len: number) => Float32Array | Uint16Array;
    };
    const plan = anyEnc.plans.get(L);
    if (!plan) throw new Error('bucket missing');
    // the device of the bucket's executor (EncoderModel no longer keeps a `kh` field)
    const lim: Record<string, number> = {};
    for (const k in plan.device.limits) lim[k] = (plan.device.limits as unknown as Record<string, number>)[k];
    result.deviceLimits = lim;
    for (let i = 0; i < 20; i += 1) await enc.runIds({ inputIds: inputs.row(i).subarray(0, S) });
    const wall: number[] = [];
    for (let i = 0; i < 50; i += 1) {
      const t = performance.now();
      await enc.runIds({ inputIds: inputs.row(20 + i).subarray(0, S) });
      wall.push(performance.now() - t);
    }
    result.wallMedianMs = median([...wall].sort((a, b) => a - b));
    const per = new Map<string, number[]>();
    const sums: number[] = [];
    for (let i = 0; i < 20; i += 1) {
      const input = { inputIds: inputs.row(100 + i) };
      const { mask, typeIds } = anyEnc.maskAndTypes([input], L);
      const r = await plan.profileForward({ embeddings: anyEnc.wordRows([input], L), mask, typeIds }, 'dispatch', S);
      if (!r) throw new Error('no timestamp-query');
      let sum = 0;
      for (const [k, v] of Object.entries(r.times)) {
        if (!per.has(k)) per.set(k, []);
        (per.get(k) as number[]).push(v);
        sum += v;
      }
      sums.push(sum);
    }
    result.gpuSumMedianMs = median([...sums].sort((a, b) => a - b));
    // Same pick as PlanExecutor.dispatchOp: the first alt whose maxRows covers S, else the op's own kernel.
    const kernelOf = new Map<string, { kernel: string; q8: boolean }>();
    for (const seg of plan.plan.segments) {
      for (const op of seg.ops) {
        const alt = (op.alts ?? []).find((a) => S <= a.maxRows);
        kernelOf.set(`${seg.prefix}${op.name}`, { kernel: alt?.kernel ?? op.kernel, q8: !!op.q8 });
      }
    }
    result.ops = [...per.entries()].map(([name, v]) => ({
      name, medianUs: median([...v].sort((a, b) => a - b)) * 1000, ...kernelOf.get(name) }));
    enc.dispose();
    result.stage = 'done';
    result.done = true;
  } catch (e) {
    result.stage = 'error';
    result.error = String(e);
    result.done = true;
  }
}

void main();
