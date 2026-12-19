{{ENABLE}}// R5 int8 tile kernel (tools/r5_q8_gen.py q8t8k128 8 8 1 shift 0 magic shared F 128).
// Workgroup 8x8 threads, 1x4 outputs per thread, tile 8x32, K step 128; int8 weights with
// an f16 scale per 32 k, decoded to the storage type on load; compute loop of the f16 kernel.
// dispatch: 8x32 (tile rows x cols)

override M: u32 = 1u;
override N: u32 = 1u;
override K: u32 = 128u;
override ACT: u32 = 0u;

@group(0) @binding(0) var<storage, read> a: array<vec4<{{F}}>>;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> bias: array<{{F}}>;
@group(0) @binding(3) var<storage, read_write> c: array<{{F}}>;
@group(0) @binding(4) var<storage, read> ws: array<u32>;

var<workgroup> sa: array<vec4<{{F}}>, 256>;
var<workgroup> sw: array<vec4<{{F}}>, 1024>;
var<workgroup> ss: array<f32, 128>;

fn q8i(x: u32) -> vec4<i32> {
  return vec4<i32>(bitcast<i32>(x << 24u), bitcast<i32>(x << 16u), bitcast<i32>(x << 8u), bitcast<i32>(x)) >> vec4<u32>(24u);
}
fn q8s(i: u32) -> f32 {
  return f32(unpack2x16float(ws[i >> 1u])[i & 1u]);
}
fn q8d(x: u32, s: {{F}}) -> vec4<{{F}}> {
  return vec4<{{F}}>(q8i(x)) * s;
}
fn q8m(x: u32, s: f16) -> vec4<f16> {
  let u = x ^ 0x80808080u;
  let lo = bitcast<vec2<f16>>((u & 0x00ff00ffu) | 0x64006400u) - vec2<f16>(1152.0);
  let hi = bitcast<vec2<f16>>(((u >> 8u) & 0x00ff00ffu) | 0x64006400u) - vec2<f16>(1152.0);
  return vec4<f16>(lo.x, hi.x, lo.y, hi.y) * s;
}

fn activate(v: f32) -> f32 {
  if (ACT == 1u) { return max(v, 0.0); }
  if (ACT == 2u) {
    // GELU = 0.5 v (1 + erf(v / sqrt(2))); erf via Abramowitz-Stegun 7.1.26
    // on u = v / sqrt(2): erf(|u|) = 1 - p(t(u)) exp(-u*u), sign follows v.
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

@compute @workgroup_size(8, 8)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.y * 8u + lid.x;
  let row0 = wid.y * 8u;
  let col0 = wid.x * 32u;
  let tileRow = lid.y * 1u;
  let K4 = K / 4u;
  var acc: array<vec4<f32>, 1>;
    for (var s = tid; s < 128u; s += 64u) { ss[s] = q8s((col0 + s % 32u) * (K / 32u) + (0u) / 8u + s / 32u); }
  workgroupBarrier();
  for (var t4 = 0u; t4 < K4; t4 += 32u) {
    { let run = tid + 0u; let ar = row0 + run / 32u;
      sa[tid + 0u] = select(vec4<{{F}}>(0.0), a[ar * K4 + t4 + run % 32u], ar < M); }
    { let run = tid + 64u; let ar = row0 + run / 32u;
      sa[tid + 64u] = select(vec4<{{F}}>(0.0), a[ar * K4 + t4 + run % 32u], ar < M); }
    { let run = tid + 128u; let ar = row0 + run / 32u;
      sa[tid + 128u] = select(vec4<{{F}}>(0.0), a[ar * K4 + t4 + run % 32u], ar < M); }
    { let run = tid + 192u; let ar = row0 + run / 32u;
      sa[tid + 192u] = select(vec4<{{F}}>(0.0), a[ar * K4 + t4 + run % 32u], ar < M); }
    { let g = tid + 0u; let ng = g / 32u; let kv = g % 32u;
      var m: array<vec4<{{F}}>, 4>;
      for (var q = 0u; q < 4u; q += 1u) {
        let wr = col0 + ng * 4u + q;
        m[q] = select(vec4<{{F}}>(0.0), q8m(w[wr * K4 + t4 + kv], {{F}}(ss[kv / 8u * 32u + ng * 4u + q])), wr < N);
      }
      for (var e = 0u; e < 4u; e += 1u) {
        sw[(kv * 4u + e) * 8u + ng] = vec4<{{F}}>(m[0][e], m[1][e], m[2][e], m[3][e]);
      } }
    { let g = tid + 64u; let ng = g / 32u; let kv = g % 32u;
      var m: array<vec4<{{F}}>, 4>;
      for (var q = 0u; q < 4u; q += 1u) {
        let wr = col0 + ng * 4u + q;
        m[q] = select(vec4<{{F}}>(0.0), q8m(w[wr * K4 + t4 + kv], {{F}}(ss[kv / 8u * 32u + ng * 4u + q])), wr < N);
      }
      for (var e = 0u; e < 4u; e += 1u) {
        sw[(kv * 4u + e) * 8u + ng] = vec4<{{F}}>(m[0][e], m[1][e], m[2][e], m[3][e]);
      } }
    { let g = tid + 128u; let ng = g / 32u; let kv = g % 32u;
      var m: array<vec4<{{F}}>, 4>;
      for (var q = 0u; q < 4u; q += 1u) {
        let wr = col0 + ng * 4u + q;
        m[q] = select(vec4<{{F}}>(0.0), q8m(w[wr * K4 + t4 + kv], {{F}}(ss[kv / 8u * 32u + ng * 4u + q])), wr < N);
      }
      for (var e = 0u; e < 4u; e += 1u) {
        sw[(kv * 4u + e) * 8u + ng] = vec4<{{F}}>(m[0][e], m[1][e], m[2][e], m[3][e]);
      } }
    { let g = tid + 192u; let ng = g / 32u; let kv = g % 32u;
      var m: array<vec4<{{F}}>, 4>;
      for (var q = 0u; q < 4u; q += 1u) {
        let wr = col0 + ng * 4u + q;
        m[q] = select(vec4<{{F}}>(0.0), q8m(w[wr * K4 + t4 + kv], {{F}}(ss[kv / 8u * 32u + ng * 4u + q])), wr < N);
      }
      for (var e = 0u; e < 4u; e += 1u) {
        sw[(kv * 4u + e) * 8u + ng] = vec4<{{F}}>(m[0][e], m[1][e], m[2][e], m[3][e]);
      } }
    workgroupBarrier();
    if (t4 + 32u < K4) {
    for (var s = tid; s < 128u; s += 64u) { ss[s] = q8s((col0 + s % 32u) * (K / 32u) + (t4 + 32u) / 8u + s / 32u); }
    }
    for (var k4 = 0u; k4 < 32u; k4 += 1u) {
      let b0 = vec4<f32>(sw[(k4 * 4u) * 8u + lid.x]);
      let b1 = vec4<f32>(sw[(k4 * 4u + 1u) * 8u + lid.x]);
      let b2 = vec4<f32>(sw[(k4 * 4u + 2u) * 8u + lid.x]);
      let b3 = vec4<f32>(sw[(k4 * 4u + 3u) * 8u + lid.x]);
      for (var i = 0u; i < 1u; i += 1u) {
        let av = vec4<f32>(sa[(tileRow + i) * 32u + k4]);
        acc[i] = b0 * av.x + acc[i];
        acc[i] = b1 * av.y + acc[i];
        acc[i] = b2 * av.z + acc[i];
        acc[i] = b3 * av.w + acc[i];
      }
    }
    workgroupBarrier();
  }
  let col = col0 + lid.x * 4u;
  for (var i = 0u; i < 1u; i += 1u) {
    let row = row0 + tileRow + i;
    if (row >= M) { continue; }
    for (var j = 0u; j < 4u; j += 1u) {
      if (col + j < N) {
        c[row * N + col + j] = {{F}}(activate(acc[i][j] + f32(bias[col + j])));
      }
    }
  }
}
