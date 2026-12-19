{{ENABLE}}// ModernBERT multi-head attention, one workgroup per (head, query
// row). scores[i,j] = (q_i . k_j) / sqrt(D) over key positions, masked by the
// key mask and (WINDOW > 0) the sliding window |i - j| <= WINDOW; softmax in
// f32 over the kept keys only (review R21), then . v. L and D need not be
// multiples of 4 (review R01).
// RoPE is applied upstream to q and k inside qkv; layout matches the DeBERTa
// kernel: row i holds [q | k | v] of H * D each.
// The q row is hoisted into registers once; masked query rows write zeros
// and skip the loop.
// Batch (K16): B sequences are packed as B*L global rows; row r = b*L + i
// attends to keys b*L + j and the sliding window compares local i to j.

override L: u32 = 128u;
override H: u32 = 6u;
override D: u32 = 64u;
override SCALE: f32 = 0.125; // 64^-0.5
override WINDOW: u32 = 0u;   // 0 = global attention
override KVH: u32 = 0u;      // 0 = MHA (H)
override CAUSAL: u32 = 0u;   // 1 = j <= il

@group(0) @binding(0) var<storage, read> qkv: array<{{F}}>;
@group(0) @binding(1) var<storage, read> mask: array<f32>;
@group(0) @binding(2) var<storage, read_write> ctx: array<{{F}}>;

// One score per bucket position; the array follows the L override, so a
// L1024 pipeline takes 4 KiB (well under the 16 KiB minimum limit).
var<workgroup> scores: array<f32, L>;
var<workgroup> red: array<f32, 64>;

// Start of the softmax max: the lowest finite f32, below every real score.
const LOWEST = -3.40282346638528859812e38f;

fn keep(il: u32, j: u32, kbase: u32) -> bool {
  if (CAUSAL > 0u && j > il) { return false; }
  var k = mask[kbase + j] > 0.5;
  if (WINDOW > 0u) {
    let dist = select(il - j, j - il, j > il);
    k = k && dist <= WINDOW;
  }
  return k;
}

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let h = wid.x;
  let i = wid.y;
  let b = i / L;
  let il = i - b * L;
  let kbase = b * L;
  let hd = H * D;
  let kvh = select(KVH, H, KVH == 0u);
  let kh = h / (H / kvh);
  let rowD = (H + 2u * kvh) * D;
  let qb = i * rowD + h * D;
  var qreg: array<f32, 64>;
  for (var d = 0u; d < D; d += 1u) {
    qreg[d] = f32(qkv[qb + d]);
  }
  // Masked query rows contribute nothing downstream (their ctx feeds only
  // their own row), so they can be zeroed and skipped.
  if (mask[i] <= 0.5) {
    for (var d = lid.x; d < D; d += 64u) {
      ctx[i * hd + h * D + d] = {{F}}(0.0);
    }
    return;
  }
  for (var j = lid.x; j < L; j += 64u) {
    if (!keep(il, j, kbase)) {
      scores[j] = 0.0;
      continue;
    }
    var s = 0.0;
    let kb = (kbase + j) * rowD + (H + kh) * D;
    for (var d = 0u; d + 3u < D; d += 4u) {
      s += qreg[d] * f32(qkv[kb + d])
        + qreg[d + 1u] * f32(qkv[kb + d + 1u])
        + qreg[d + 2u] * f32(qkv[kb + d + 2u])
        + qreg[d + 3u] * f32(qkv[kb + d + 3u]);
    }
    for (var d = D - D % 4u; d < D; d += 1u) {
      s += qreg[d] * f32(qkv[kb + d]);
    }
    scores[j] = s * SCALE;
  }
  workgroupBarrier();
  var m = LOWEST;
  for (var j = lid.x; j < L; j += 64u) {
    if (keep(il, j, kbase)) { m = max(m, scores[j]); }
  }
  red[lid.x] = m;
  workgroupBarrier();
  for (var o = 32u; o > 0u; o >>= 1u) {
    if (lid.x < o) { red[lid.x] = max(red[lid.x], red[lid.x + o]); }
    workgroupBarrier();
  }
  let mx = red[0];
  workgroupBarrier();
  var sum = 0.0;
  for (var j = lid.x; j < L; j += 64u) {
    var e = 0.0;
    if (keep(il, j, kbase)) { e = exp(scores[j] - mx); }
    scores[j] = e;
    sum += e;
  }
  red[lid.x] = sum;
  workgroupBarrier();
  for (var o = 32u; o > 0u; o >>= 1u) {
    if (lid.x < o) { red[lid.x] += red[lid.x + o]; }
    workgroupBarrier();
  }
  // A valid query always keeps its own key, so the sum is positive; the guard keeps any other
  // row at zero instead of NaN.
  let invTotal = select(0.0, 1.0 / red[0], red[0] > 0.0);
  workgroupBarrier();
  for (var d = lid.x; d < D; d += 64u) {
    let vb = (H + kvh + kh) * D + d;
    // Softmax normalization folds into the epilogue (ctx = acc / total):
    // masked keys hold exactly 0, so the sv != 0 branch keeps stale rows out,
    // and four accumulators shorten the serial chain; the last L % 4 keys
    // follow on acc0.
    var acc0 = 0.0;
    var acc1 = 0.0;
    var acc2 = 0.0;
    var acc3 = 0.0;
    for (var j = 0u; j + 3u < L; j += 4u) {
      let s0 = scores[j];
      let s1 = scores[j + 1u];
      let s2 = scores[j + 2u];
      let s3 = scores[j + 3u];
      if (s0 != 0.0) { acc0 += s0 * f32(qkv[(kbase + j + 0u) * rowD + vb]); }
      if (s1 != 0.0) { acc1 += s1 * f32(qkv[(kbase + j + 1u) * rowD + vb]); }
      if (s2 != 0.0) { acc2 += s2 * f32(qkv[(kbase + j + 2u) * rowD + vb]); }
      if (s3 != 0.0) { acc3 += s3 * f32(qkv[(kbase + j + 3u) * rowD + vb]); }
    }
    for (var j = L - L % 4u; j < L; j += 1u) {
      let s0 = scores[j];
      if (s0 != 0.0) { acc0 += s0 * f32(qkv[(kbase + j) * rowD + vb]); }
    }
    var acc = (acc0 + acc1 + acc2 + acc3) * invTotal;
    ctx[i * hd + h * D + d] = {{F}}(acc);
  }
}
