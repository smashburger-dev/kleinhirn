{{ENABLE}}// Per-head RMSNorm applied in place to the q and k sections of the qkv buffer (Qwen3 QK-Norm).
// One workgroup of 64 threads per (row, head): wid.x = row i, wid.y in [0, H + kvh).
// Sums in f32 and writes back in storage dtype.

override H: u32 = 16u;
override KVH: u32 = 0u; // 0 = MHA (H)
override D: u32 = 128u;
override EPS: f32 = 1e-6;

@group(0) @binding(0) var<storage, read_write> qkv: array<{{F}}>;
@group(0) @binding(1) var<storage, read> qW: array<{{F}}>;
@group(0) @binding(2) var<storage, read> kW: array<{{F}}>;

var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.x;
  let kvh = select(KVH, H, KVH == 0u);
  let isK = wid.y >= H;
  let h = select(wid.y, wid.y - H, isK);
  let rowD = (H + 2u * kvh) * D;
  let base = wid.x * rowD + select(h, H + h, isK) * D;

  var sq = 0.0;
  for (var d = tid; d < D; d += 64u) {
    let v = f32(qkv[base + d]);
    sq += v * v;
  }
  red[tid] = sq;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (tid < s) { red[tid] += red[tid + s]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(red[0] / f32(D) + EPS);
  for (var d = tid; d < D; d += 64u) {
    let w = select(f32(qW[d]), f32(kW[d]), isK);
    qkv[base + d] = {{F}}(f32(qkv[base + d]) * inv * w);
  }
}
