// WGSL kernel sources. Storage dtype is templated: {{F}} becomes f16 or f32,
// {{ENABLE}} becomes the `enable f16;` directive when needed. All compute
// accumulates in f32 either way.

import addSrc from './add.wgsl?raw';
import attentionSrc from './attention.wgsl?raw';
import attpvSrc from './attpv.wgsl?raw';
import attrelSrc from './attrel.wgsl?raw';
import attscoreSrc from './attscore.wgsl?raw';
import attsoftmaxSrc from './attsoftmax.wgsl?raw';
import attsoftrelSrc from './attsoftrel.wgsl?raw';
import emblnSrc from './embln.wgsl?raw';
import flash2Src from './flash2.wgsl?raw';
import gatherSrc from './gather.wgsl?raw';
import gegluSrc from './geglu.wgsl?raw';
import im2colSrc from './im2col.wgsl?raw';
import layernormSrc from './layernorm.wgsl?raw';
import masklogitsSrc from './masklogits.wgsl?raw';
import matmulSrc from './matmul.wgsl?raw';
import mbattentionSrc from './mbattention.wgsl?raw';
import mbflashSrc from './mbflash.wgsl?raw';
import mmtileSrc from './mmtile.wgsl?raw';
import mmtile16Src from './mmtile16.wgsl?raw';
import mmtile8Src from './mmtile8.wgsl?raw';
import mmvecSrc from './mmvec.wgsl?raw';
import poolSrc from './pool.wgsl?raw';
import qknormSrc from './qknorm.wgsl?raw';
import rmsnormSrc from './rmsnorm.wgsl?raw';
import ropeSrc from './rope.wgsl?raw';

// Plain text of the R5 placeholders (q8.ts swaps each one for its int8 text). Replacing them
// here gives the sources of R4 byte for byte. WSDECL is empty in the plain variant.
const PLAIN: Record<string, string> = {
  WDECL: '@group(0) @binding(1) var<storage, read> w: array<vec4<{{F}}>>;',
  WDECLS: '@group(0) @binding(1) var<storage, read> w: array<{{F}}>;',
  WLOAD: 'w[wr * K4 + t4 + kv]',
  WLOADS: 'f32(w[col * K + wi])',
  WSDECL: '',
  VECBODY: 'for(var wi=lane;wi<K8;wi+=32u){let k0=wi*2u;let w0=vec4<f32>(w[n*K4+k0]);let w1=vec4<f32>(w[n*K4+k0+1u]);for(var r=0u;r<M;r+=1u){acc[r]+=dot(vec4<f32>(a[r*K4+k0]),w0)+dot(vec4<f32>(a[r*K4+k0+1u]),w1);}}',
};

export function wgsl(source: string, f16: boolean): string {
  return source
    .replace(/\{\{([A-Z]+)\}\}/g, (token, name: string) => PLAIN[name] ?? token)
    .replace('{{ENABLE}}', f16 ? 'enable f16;\n' : '')
    .replaceAll('{{F}}', f16 ? 'f16' : 'f32');
}

export const KERNELS = {
  add: addSrc,
  attention: attentionSrc,
  attpv: attpvSrc,
  attrel: attrelSrc,
  attscore: attscoreSrc,
  attsoftmax: attsoftmaxSrc,
  attsoftrel: attsoftrelSrc,
  embln: emblnSrc,
  flash2: flash2Src,
  gather: gatherSrc,
  geglu: gegluSrc,
  im2col: im2colSrc,
  layernorm: layernormSrc,
  masklogits: masklogitsSrc,
  matmul: matmulSrc,
  mbattention: mbattentionSrc,
  mbflash: mbflashSrc,
  mmtile: mmtileSrc,
  mmtile16: mmtile16Src,
  mmtile8: mmtile8Src,
  mmvec: mmvecSrc,
  pool: poolSrc,
  qknorm: qknormSrc,
  rmsnorm: rmsnormSrc,
  rope: ropeSrc,
};
