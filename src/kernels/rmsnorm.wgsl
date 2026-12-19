{{ENABLE}}// RMSNorm per row, one workgroup per row, f32 accumulation.
// MODE 0: out = RMSNorm(a)
// MODE 1: out = RMSNorm(a) * mask[row]   (embedding masking)
// MODE 2: out = RMSNorm(a + b)           (residual add fused)
// rms = sqrt(mean(v^2) + EPS), out = v * inv * weight.

override N: u32 = 384u;
override MODE: u32 = 0u;
override EPS: f32 = 1e-6;

@group(0) @binding(0) var<storage, read> a: array<{{F}}>;
@group(0) @binding(1) var<storage, read> b: array<{{F}}>;
@group(0) @binding(2) var<storage, read> weight: array<{{F}}>;
@group(0) @binding(3) var<storage, read> mask: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<{{F}}>;

var<workgroup> xs: array<f32, N>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let row = wid.x;
  let base = row * N;
  var sq = 0.0;
  for (var i = lid.x; i < N; i += 64u) {
    var v = f32(a[base + i]);
    if (MODE == 2u) { v += f32(b[base + i]); }
    xs[i] = v;
    sq += v * v;
  }
  red[lid.x] = sq;
  workgroupBarrier();
  for (var o = 32u; o > 0u; o >>= 1u) {
    if (lid.x < o) { red[lid.x] += red[lid.x + o]; }
    workgroupBarrier();
  }
  let inv = 1.0 / sqrt(red[0] / f32(N) + EPS);
  for (var i = lid.x; i < N; i += 64u) {
    var y = xs[i] * inv * f32(weight[i]);
    if (MODE == 1u) { y *= mask[row]; }
    out[base + i] = {{F}}(y);
  }
}
