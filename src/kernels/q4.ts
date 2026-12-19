// Engine v2 Sprint 1c-2: portable asymmetric 4-bit (q4-g32) weight variant of the matmul kernels.
// Eight unsigned nibbles per u32 word (little-endian), metadata [scale_f16, min_f16] packed in
// binding 4 as one u32 per 32-element group (decoded via unpack2x16float). Zero bitcast<...f16>.
// Kept out of index.ts so the core bundle never downloads it unless a q4 model is loaded.

import { wgsl } from './index.ts';
import q4W from './q4/q4-w.wgsl?raw';
import q4Meta from './q4/q4-meta.wgsl?raw';
import q4Dec from './q4/q4-dec.wgsl?raw';
import q4Tile from './q4/q4-tile.wgsl?raw';
import q4Matmul from './q4/q4-matmul.wgsl?raw';
import q4Vec from './q4/q4-vec.wgsl?raw';

/** The q4-g32 variant of mmvec, mmtile, mmtile8, mmtile16 or matmul; throws for any other kernel. */
export function q4Kernel(source: string, f16: boolean): string {
  if (!source.includes('{{WSDECL}}')) throw new Error('q4Kernel: not a quantizable matmul kernel');
  if (source.includes('{{VECBODY}}')) {
    return wgsl(source.replace('{{WDECL}}', q4W.trimEnd()).replace('{{WSDECL}}', `${q4Meta}${q4Dec}`)
      .replace('{{VECBODY}}', q4Vec.trimEnd()), f16);
  }
  if (source.includes('{{WDECLS}}')) {
    return wgsl(source.replace('{{WDECLS}}', q4W.trimEnd()).replace('{{WSDECL}}', q4Meta)
      .replace('{{WLOADS}}', q4Matmul), f16);
  }
  const tn = source.match(/wid\.x\s*\*\s*(\d+)u/)?.[1];
  if (!tn) throw new Error('q4Kernel: tile width missing');
  const load = (g: string) => `ss[tid]=q4sm((col0+tid)*(K/32u)${g});`;
  return wgsl(source
    .replace('{{WDECL}}', q4W.trimEnd())
    .replace('{{WSDECL}}', `${q4Meta}var<workgroup> ss: array<vec2<f32>, ${tn}>;${q4Dec}`)
    .replace('{{WLOAD}}', q4Tile.trimEnd())
    .replace(/workgroupBarrier\(\);/, `$&if(t4+8u<K4&&tid<${tn}u){${load('+t4/8u+1u')}}`)
    .replace(/for\s*\(\s*var t4/, `if(tid<${tn}u){${load('')}}workgroupBarrier();$&`), f16);
}
