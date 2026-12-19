// Progressive WebGPU `subgroups` fast-path (Engine v2 Sprint 1c-1).
// Activates ONLY when adapter reports `subgroups` with fixed size 32
// (Chrome 144+ Desktop & Android, Apple Metal). Safari/Firefox stay on the
// minimum-limit barrier kernels untouched.

import type { KernelName } from '../plan/ir.ts';

const RE_RED64 = /red\[lid\.x\]\s*=\s*(\w+);\s*workgroupBarrier\(\);\s*for\s*\(\s*var o\s*=\s*32u;\s*o\s*>\s*0u;\s*o\s*>>=\s*1u\s*\)\s*\{\s*if\s*\(\s*lid\.x\s*<\s*o\s*\)\s*\{\s*red\[lid\.x\]\s*\+=\s*red\[lid\.x\s*\+\s*o\];\s*\}\s*workgroupBarrier\(\);\s*\}/g;

const RE_ROW_MAX8 = /fn rowMax8\([^)]*\)\s*->\s*f32\s*\{[\s\S]*?return r;\s*\}/;
const RE_ROW_SUM8 = /fn rowSum8\([^)]*\)\s*->\s*f32\s*\{[\s\S]*?return r;\s*\}/;
const RE_RED_ROW32 = /fn redRow32\([^)]*\)\s*->\s*f32\s*\{[\s\S]*?return red\[base\];\s*\}/;

const SG_RED_ROW32 = `fn redRow32(lane:u32,row:u32,val:f32)->f32{return subgroupAdd(val);}`;

const RED_SUM64_FN = `fn redSum64(v:f32,tid:u32,lane:u32)->f32{let sg=subgroupAdd(v);if(lane==0u){red[tid>>5u]=sg;}workgroupBarrier();let t=red[0]+red[1];workgroupBarrier();return t;}`;

const SG_ROW_MAX8 = `fn rowMax8(v:f32,ry:u32,rx:u32)->f32{var x=v;x=max(x,subgroupShuffleXor(x,4u));x=max(x,subgroupShuffleXor(x,2u));x=max(x,subgroupShuffleXor(x,1u));return x;}`;

const SG_ROW_SUM8 = `fn rowSum8(v:f32,ry:u32,rx:u32)->f32{var x=v;x+=subgroupShuffleXor(x,4u);x+=subgroupShuffleXor(x,2u);x+=subgroupShuffleXor(x,1u);return x;}`;

function enableSubgroups(code: string): string {
  if (code.includes('enable subgroups;')) return code;
  if (code.startsWith('enable f16;\n')) return `enable f16;\nenable subgroups;\n${code.slice(12)}`;
  if (code.startsWith('enable f16;')) return `enable f16;enable subgroups;${code.slice(11)}`;
  return `enable subgroups;\n${code}`;
}

export function withSubgroups(kernel: KernelName, code: string): string {
  if (kernel === 'mmvec') {
    if (!RE_RED_ROW32.test(code)) return code;
    return enableSubgroups(code.replace(RE_RED_ROW32, SG_RED_ROW32));
  }
  if (kernel === 'flash2') {
    if (!RE_ROW_MAX8.test(code) || !RE_ROW_SUM8.test(code)) return code;
    return enableSubgroups(
      code.replace(RE_ROW_MAX8, SG_ROW_MAX8).replace(RE_ROW_SUM8, SG_ROW_SUM8),
    );
  }
  if (kernel === 'layernorm' || kernel === 'rmsnorm') {
    if (!RE_RED64.test(code)) return code;
    RE_RED64.lastIndex = 0;
    let out = enableSubgroups(code);
    // Inject helper before @compute, add subgroup_invocation_id parameter, swap reductions.
    out = out.replace(/@compute/, `${RED_SUM64_FN}\n@compute`);
    out = out.replace(
      /@builtin\(local_invocation_id\)\s*lid:\s*vec3<u32>/,
      '@builtin(local_invocation_id) lid:vec3<u32>,@builtin(subgroup_invocation_id) sg_lane:u32',
    );
    let idx = 0;
    out = out.replace(RE_RED64, (_m, varName: string) => {
      idx += 1;
      return `let _rt${idx}=redSum64(${varName},lid.x,sg_lane);`;
    });
    // Replace each `red[0]` in the body (never inside RED_SUM64_FN itself).
    const markerIdx = out.indexOf('@compute');
    const head = out.slice(0, markerIdx);
    let rIdx = 0;
    const body = out.slice(markerIdx).replace(/red\[0\]/g, () => {
      rIdx += 1;
      return `_rt${rIdx}`;
    });
    return head + body;
  }
  return code;
}
