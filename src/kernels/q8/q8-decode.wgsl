{{ENABLE}}// R5: a q8 matrix decoded once at load into the storage type (EncoderLoadOptions.webgpuQ8 'decode').
// q8dec is the decode of the tile kernels, so the f16 and f32 plans then read the values the q8
// kernels compute: the same bits. Word i holds k = 4i..4i+3 of one row (K % 4 == 0), one group.
override K: u32 = 4u;
@group(0) @binding(0) var<storage, read_write> o: array<vec4<{{F}}>>;
{{DECLS}}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wid.y * 65535u + wid.x) * 64u + li;
  if (i >= arrayLength(&o)) { return; }
  let e = i * 4u;
  o[i] = q8dec(w[i], q8s(e / K * ((K + 31u) / 32u) + e % K / 32u));
}
