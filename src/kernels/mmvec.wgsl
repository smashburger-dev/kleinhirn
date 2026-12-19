{{ENABLE}}// Bandwidth-saturating GEMV / small-M matmul (Engine v2 Sprint 1d).
// C[M,N] = A[M,K] * W[N,K]^T + B[N] for M <= 8 and K % 32 == 0.
// Workgroup (32, 4): 4 output rows per workgroup, 32 lanes cooperatively stream each weight row
// in contiguous 8-element chunks while reusing every loaded weight across all M rows in registers.
// Dispatch: [ceil(N / 4), 1].

override M: u32 = 1u;
override N: u32 = 1u;
override K: u32 = 32u;
override ACT: u32 = 0u;

@group(0) @binding(0) var<storage, read> a: array<vec4<{{F}}>>;
{{WDECL}}
@group(0) @binding(2) var<storage, read> bias: array<{{F}}>;
@group(0) @binding(3) var<storage, read_write> c: array<{{F}}>;{{WSDECL}}

var<workgroup> red: array<f32, 128>;

fn activate(v: f32) -> f32 {
  if (ACT == 1u) { return max(v, 0.0); }
  if (ACT == 2u) {
    let u = v * 0.7071067811865476;
    let t = 1.0 / (1.0 + 0.3275911 * abs(u));
    let p = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
      - 0.284496736) * t + 0.254829592) * t;
    let e = 1.0 - p * exp(-u * u);
    return 0.5 * v * (1.0 + select(-e, e, v >= 0.0));
  }
  if (ACT == 3u) { return tanh(v); }
  if (ACT == 4u) { return v / (1.0 + exp(-v)); }
  return v;
}

fn redRow32(lane: u32, row: u32, val: f32) -> f32 {
  let base = row * 32u;
  red[base + lane] = val;
  workgroupBarrier();
  for (var s = 16u; s > 0u; s >>= 1u) {
    if (lane < s) { red[base + lane] += red[base + lane + s]; }
    workgroupBarrier();
  }
  return red[base];
}

@compute @workgroup_size(32, 4)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let lane = lid.x;
  let n = wid.x * 4u + lid.y;
  let valid = n < N;
  let K4 = K / 4u;
  let K8 = K / 8u;
  let G = K / 32u;
  var acc: array<f32, 8>;
  if (valid) {
    {{VECBODY}}
  }
  for (var r = 0u; r < M; r += 1u) {
    let s = redRow32(lane, lid.y, acc[r]);
    if (valid && lane == 0u) {
      c[r * N + n] = {{F}}(activate(s + f32(bias[n])));
    }
  }
}
