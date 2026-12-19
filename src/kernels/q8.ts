// R5 stage 2 (workorder Festlegung 6): int8 weight variant of the matmul kernels.
// The weights arrive as array<u32>, four int8 per word (byte j = k offset j, little endian),
// and binding 4 holds two f16 scales per word. Each weight is decoded to the storage type
// on load, F(f32(q) * f32(s)); the rest of the kernel stays as it is. The fragments are .wgsl
// files, so the build compacts them like the kernels (vite.config.ts).
// Hill climb H2 (docs/R5_HILLCLIMB.md): in the tile kernels one thread per column loads the scale
// of the next K step into workgroup memory between the two barriers of a step (one load per column
// instead of one per weight word), and f16 storage decodes without an int to float conversion
// (q8-dec-f16.wgsl); the same values, so the same bits (tools/r5_q8_gen.py has the bench variants).
// Kept out of index.ts so that the main bundle does not carry it (see vite.config.ts chunks).

import { wgsl } from './index.ts';
// the fragments shared with the load-time decode come from its chunk (the default q8 path loads
// only that one; the int8 path loads both)
import { q8DecF16, q8DecF32, q8Scales, q8W } from './q8decode.ts';
import q8Tile from './q8/q8-tile.wgsl?raw';
import q8Matmul from './q8/q8-matmul.wgsl?raw';
import q8Vec from './q8/q8-vec.wgsl?raw';

/** The int8 variant of mmvec, mmtile, mmtile8, mmtile16 or matmul; throws for any other kernel. */
export function q8Kernel(source: string, f16: boolean): string {
  if (!source.includes('{{WSDECL}}')) throw new Error('q8Kernel: not a q8 kernel');
  if (source.includes('{{VECBODY}}')) {
    return wgsl(source.replace('{{WDECL}}', q8W.trimEnd())
      .replace('{{WSDECL}}', `${q8Scales}${f16 ? q8DecF16 : q8DecF32}`)
      .replace('{{VECBODY}}', q8Vec.trimEnd()), f16);
  }
  if (source.includes('{{WDECLS}}')) {
    return wgsl(source.replace('{{WDECLS}}', q8W.trimEnd()).replace('{{WSDECL}}', q8Scales)
      .replace('{{WLOADS}}', q8Matmul), f16);
  }
  // tile kernels: tile width from `col0 = wid.x * <n>u`, K step 32 (t4 += 8u)
  const tn = source.match(/wid\.x\s*\*\s*(\d+)u/)?.[1];
  if (!tn) throw new Error('q8Kernel: tile width missing');
  const load = (g: string) => `ss[tid]=q8s((col0+tid)*(K/32u)${g});`;
  return wgsl(source
    .replace('{{WDECL}}', q8W.trimEnd())
    .replace('{{WSDECL}}', `${q8Scales}var<workgroup> ss: array<f32, ${tn}>;${f16 ? q8DecF16 : q8DecF32}`)
    .replace('{{WLOAD}}', q8Tile.trimEnd())
    .replace(/workgroupBarrier\(\);/, `$&if(t4+8u<K4&&tid<${tn}u){${load('+t4/8u+1u')}}`)
    .replace(/for\s*\(\s*var t4/, `if(tid<${tn}u){${load('')}}workgroupBarrier();$&`), f16);
}
