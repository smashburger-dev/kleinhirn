// Static memory-arena compiler (Engine v2 Sprint 1a): exact live-interval
// analysis and greedy best-fit graph coloring over a Plan's logical buffers.
// Buffers that overlap inclusively in any live interval (including sharing the
// same dispatch) never share a physical slot, keeping WebGPU usage-scope rules
// intact with zero runtime overhead.

import { writableBindings, type BufferDecl, type KernelName, type Op, type Plan } from './ir.ts';

export interface ArenaSlot {
  id: string;
  bytes: number;
  usage: BufferDecl['usage'];
  members: string[];
}

export interface ArenaPlan {
  slots: ArenaSlot[];
  slotOf: Record<string, string>;
  logicalBytes: number;
  physicalBytes: number;
}

interface Interval {
  start: number;
  end: number;
}

const USAGE_RANK: Record<BufferDecl['usage'], number> = {
  storage: 0,
  rw: 1,
  rwSrc: 2,
  logits: 3,
};

function mergeUsage(a: BufferDecl['usage'], b: BufferDecl['usage']): BufferDecl['usage'] {
  return USAGE_RANK[b] > USAGE_RANK[a] ? b : a;
}

function isReadWriteOp(kernel: KernelName): boolean {
  return kernel === 'add' || kernel === 'rope' || kernel === 'attsoftmax' || kernel === 'attsoftrel';
}

function overlaps(a: Interval, b: Interval): boolean {
  return Math.max(a.start, b.start) <= Math.min(a.end, b.end);
}

// Every buffer that must stay 1:1 (never aliased with scratch activations).
export function planPinned(plan: Plan): Set<string> {
  const pinned = new Set<string>();
  const add = (id: string | undefined): void => {
    if (id && !id.startsWith('w:')) pinned.add(id);
  };
  for (const id of Object.values(plan.inputs)) add(id);
  add('kinfo');
  add('dummy');
  add(plan.output.buffer);
  add(plan.rowSelect?.dst);
  add(plan.rowSelect?.table);
  for (const d of plan.buffers) {
    if (d.init !== undefined) add(d.id);
  }
  for (const seg of plan.segments) {
    for (const c of seg.capture ?? []) add(c.buffer);
    for (const op of seg.captureOps ?? []) {
      for (const id of op.bind) add(id);
    }
  }
  return pinned;
}

export function compileArena(
  ops: Op[],
  buffers: BufferDecl[],
  pinned: ReadonlySet<string>,
): ArenaPlan {
  const declById = new Map<string, BufferDecl>();
  for (const d of buffers) declById.set(d.id, d);

  const effectivePinned = new Set<string>(pinned);
  const intervals = new Map<string, Interval[]>();
  const open = new Map<string, Interval>();
  const touched = new Set<string>();

  for (let i = 0; i < ops.length; i += 1) {
    const op = ops[i];
    const wb = new Set(writableBindings(op.kernel, op.bind.length, !!(op.q8 || op.q4)));
    const rw = isReadWriteOp(op.kernel);
    const reads: string[] = [];
    const writes: string[] = [];

    for (let bi = 0; bi < op.bind.length; bi += 1) {
      const id = op.bind[bi];
      if (id.startsWith('w:') || !declById.has(id)) continue;
      touched.add(id);
      if (wb.has(bi)) {
        if (rw) reads.push(id);
        else writes.push(id);
      } else {
        reads.push(id);
      }
    }

    for (const id of reads) {
      const cur = open.get(id);
      if (cur) {
        cur.end = i;
      } else {
        // Read before any pure write in this op stream: treat as implicit input.
        effectivePinned.add(id);
      }
    }

    for (const id of writes) {
      const iv: Interval = { start: i, end: i };
      let list = intervals.get(id);
      if (!list) {
        list = [];
        intervals.set(id, list);
      }
      list.push(iv);
      open.set(id, iv);
    }
  }

  for (const d of buffers) {
    if (!touched.has(d.id) || !intervals.has(d.id)) effectivePinned.add(d.id);
  }

  const slotOf: Record<string, string> = {};
  const pinnedSlots: ArenaSlot[] = [];
  const aliasable: BufferDecl[] = [];

  for (const d of buffers) {
    if (effectivePinned.has(d.id)) {
      pinnedSlots.push({ id: d.id, bytes: d.bytes, usage: d.usage, members: [d.id] });
      slotOf[d.id] = d.id;
    } else {
      aliasable.push(d);
    }
  }

  const interferes = (a: string, b: string): boolean => {
    const la = intervals.get(a);
    const lb = intervals.get(b);
    if (!la || !lb) return true;
    for (const ia of la) {
      for (const ib of lb) {
        if (overlaps(ia, ib)) return true;
      }
    }
    return false;
  };

  // Largest first, then earliest birth, then deterministic name tie-break.
  aliasable.sort((a, b) => {
    if (b.bytes !== a.bytes) return b.bytes - a.bytes;
    const sa = intervals.get(a.id)![0].start;
    const sb = intervals.get(b.id)![0].start;
    if (sa !== sb) return sa - sb;
    return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
  });

  const scratchSlots: ArenaSlot[] = [];
  for (const d of aliasable) {
    let bestFit = -1;
    let bestFitBytes = Infinity;
    let largest = -1;
    let largestBytes = -1;

    for (let si = 0; si < scratchSlots.length; si += 1) {
      const slot = scratchSlots[si];
      if (slot.members.some((m) => interferes(d.id, m))) continue;
      if (slot.bytes >= d.bytes) {
        if (slot.bytes < bestFitBytes) {
          bestFitBytes = slot.bytes;
          bestFit = si;
        }
      } else if (slot.bytes > largestBytes) {
        largestBytes = slot.bytes;
        largest = si;
      }
    }

    const pick = bestFit >= 0 ? bestFit : largest;
    if (pick >= 0) {
      const slot = scratchSlots[pick];
      slot.members.push(d.id);
      if (d.bytes > slot.bytes) slot.bytes = d.bytes;
      slot.usage = mergeUsage(slot.usage, d.usage);
      slotOf[d.id] = slot.id;
    } else {
      const id = `arena#${scratchSlots.length}`;
      scratchSlots.push({ id, bytes: d.bytes, usage: d.usage, members: [d.id] });
      slotOf[d.id] = id;
    }
  }

  const slots = [...pinnedSlots, ...scratchSlots];
  const logicalBytes = buffers.reduce((sum, d) => sum + d.bytes, 0);
  const physicalBytes = slots.reduce((sum, s) => sum + s.bytes, 0);
  return { slots, slotOf, logicalBytes, physicalBytes };
}

export function assertArenaValid(ops: Op[], arena: ArenaPlan): void {
  for (const op of ops) {
    const usedSlots = new Map<string, string>();
    for (const id of op.bind) {
      if (id.startsWith('w:')) continue;
      const slot = arena.slotOf[id];
      if (slot === undefined) {
        throw new Error(`arena invalid: op ${op.name} binds unmapped buffer ${id}`);
      }
      const prev = usedSlots.get(slot);
      if (prev !== undefined && prev !== id) {
        throw new Error(`arena invalid: op ${op.name} aliases ${prev} and ${id} to ${slot}`);
      }
      usedSlots.set(slot, id);
    }
  }
}
