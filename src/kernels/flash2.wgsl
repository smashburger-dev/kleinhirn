{{ENABLE}}// 2D register-blocked FlashAttention-2 (Engine v2 Sprint 1c-1): one workgroup
// per (head, 32 query rows), workgroup (8, 16) = 128 threads (8 consecutive
// lanes per thread-pair so a 32-lane subgroup holds 4 thread-pairs = 8 query
// rows). Each thread owns 2 query rows x 4 keys (8 accumulators in Q.K^T) and
// streams D in chunks of 32 (8 vec4) through sa/sw. Eliminates the O(L^2)
// scores buffer; supports MHA, GQA (KVH), CAUSAL, and sliding WINDOW with
// uniform tile skipping. Needs D % 4 == 0, D <= 128, and L % 32 == 0.
// dispatch: [H, 'rows32']

override L: u32 = 128u;
override H: u32 = 12u;
override D: u32 = 64u;
override SCALE: f32 = 0.125;
override WINDOW: u32 = 0u;
override ROWS: u32 = 128u;
override KVH: u32 = 0u;
override CAUSAL: u32 = 0u;

@group(0) @binding(0) var<storage, read> qkv: array<vec4<{{F}}>>;
@group(0) @binding(1) var<storage, read> mask: array<f32>;
@group(0) @binding(2) var<storage, read> kinfo: array<u32>;
@group(0) @binding(3) var<storage, read_write> ctx: array<vec4<{{F}}>>;

var<workgroup> sa: array<vec4<{{F}}>, 256>;
var<workgroup> sw: array<vec4<{{F}}>, 256>;
var<workgroup> sp: array<f32, 1024>;
var<workgroup> sred: array<f32, 128>;
var<workgroup> keyFirst: u32;
var<workgroup> keyLast: u32;

const LOWEST = -3.40282346638528859812e38f;

fn keepKey(il: u32, j: u32, kbase: u32) -> bool {
  if (j >= L) { return false; }
  if (CAUSAL > 0u && j > il) { return false; }
  if (WINDOW > 0u) {
    let dist = select(il - j, j - il, j > il);
    if (dist > WINDOW) { return false; }
  }
  return mask[kbase + j] > 0.5;
}

fn rowMax8(v: f32, ry: u32, rx: u32) -> f32 {
  let rb = ry * 8u;
  sred[rb + rx] = v;
  workgroupBarrier();
  for (var o = 4u; o > 0u; o >>= 1u) {
    if (rx < o) { sred[rb + rx] = max(sred[rb + rx], sred[rb + rx + o]); }
    workgroupBarrier();
  }
  let r = sred[rb];
  workgroupBarrier();
  return r;
}

fn rowSum8(v: f32, ry: u32, rx: u32) -> f32 {
  let rb = ry * 8u;
  sred[rb + rx] = v;
  workgroupBarrier();
  for (var o = 4u; o > 0u; o >>= 1u) {
    if (rx < o) { sred[rb + rx] += sred[rb + rx + o]; }
    workgroupBarrier();
  }
  let r = sred[rb];
  workgroupBarrier();
  return r;
}

@compute @workgroup_size(8, 16)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let h = wid.x;
  let row0 = wid.y * 32u;
  let tid = lid.y * 8u + lid.x;
  let b = row0 / L;
  let kbase = b * L;
  let D4 = D / 4u;
  let kvh = select(KVH, H, KVH == 0u);
  let kh = h / (H / kvh);
  let row4 = (H + 2u * kvh) * D4;
  let qOff = h * D4;
  let kOff = (H + kh) * D4;
  let vOff = (H + kvh + kh) * D4;

  let rowA = row0 + lid.y * 2u;
  let rowB = rowA + 1u;
  let ilA = rowA - kbase;
  let ilB = rowB - kbase;
  let liveA = rowA < ROWS && mask[min(rowA, ROWS - 1u)] > 0.5;
  let liveB = rowB < ROWS && mask[min(rowB, ROWS - 1u)] > 0.5;

  if (tid == 0u) {
    keyFirst = kinfo[2u * b];
    keyLast = kinfo[2u * b + 1u];
  }
  let first = workgroupUniformLoad(&keyFirst);
  let last = workgroupUniformLoad(&keyLast);

  let minIl = row0 - kbase;
  let maxIl = minIl + 31u;
  var kStart = first;
  var kEnd = last;
  if (CAUSAL > 0u) { kEnd = min(kEnd, maxIl); }
  if (WINDOW > 0u) {
    if (minIl > WINDOW) { kStart = max(kStart, minIl - WINDOW); }
    if (CAUSAL == 0u) { kEnd = min(kEnd, maxIl + WINDOW); }
  }
  let jStart = (kStart / 32u) * 32u;

  var mA = LOWEST;
  var lA = 0.0;
  var mB = LOWEST;
  var lB = 0.0;
  var oA: array<vec4<f32>, 4>;
  var oB: array<vec4<f32>, 4>;

  let pBaseA = (lid.y * 2u) * 32u;
  let pBaseB = pBaseA + 32u;
  let kBaseCol = lid.x * 4u;

  if (first < L && kStart <= kEnd) {
    for (var j0 = jStart; j0 <= kEnd; j0 += 32u) {
      var a0 = 0.0;
      var a1 = 0.0;
      var a2 = 0.0;
      var a3 = 0.0;
      var b0 = 0.0;
      var b1 = 0.0;
      var b2 = 0.0;
      var b3 = 0.0;

      for (var d0 = 0u; d0 < D4; d0 += 8u) {
        for (var e = tid; e < 256u; e += 128u) {
          let r = e / 8u;
          let dc = e % 8u;
          let dd = d0 + dc;
          let qr = row0 + r;
          if (qr < ROWS && dd < D4) {
            sa[e] = qkv[qr * row4 + qOff + dd];
          } else {
            sa[e] = vec4<{{F}}>(0.0);
          }
          let j = j0 + r;
          if (j < L && dd < D4) {
            sw[e] = qkv[(kbase + j) * row4 + kOff + dd];
          } else {
            sw[e] = vec4<{{F}}>(0.0);
          }
        }
        workgroupBarrier();

        let qaBase = (lid.y * 2u) * 8u;
        let qbBase = qaBase + 8u;
        let k0Base = (kBaseCol + 0u) * 8u;
        let k1Base = (kBaseCol + 1u) * 8u;
        let k2Base = (kBaseCol + 2u) * 8u;
        let k3Base = (kBaseCol + 3u) * 8u;
        for (var k = 0u; k < 8u; k += 1u) {
          let qa = vec4<f32>(sa[qaBase + k]);
          let qb = vec4<f32>(sa[qbBase + k]);
          let k0 = vec4<f32>(sw[k0Base + k]);
          let k1 = vec4<f32>(sw[k1Base + k]);
          let k2 = vec4<f32>(sw[k2Base + k]);
          let k3 = vec4<f32>(sw[k3Base + k]);
          a0 += dot(qa, k0);
          a1 += dot(qa, k1);
          a2 += dot(qa, k2);
          a3 += dot(qa, k3);
          b0 += dot(qb, k0);
          b1 += dot(qb, k1);
          b2 += dot(qb, k2);
          b3 += dot(qb, k3);
        }
        workgroupBarrier();
      }

      let jj0 = j0 + kBaseCol;
      let sA0 = select(LOWEST, a0 * SCALE, liveA && keepKey(ilA, jj0 + 0u, kbase));
      let sA1 = select(LOWEST, a1 * SCALE, liveA && keepKey(ilA, jj0 + 1u, kbase));
      let sA2 = select(LOWEST, a2 * SCALE, liveA && keepKey(ilA, jj0 + 2u, kbase));
      let sA3 = select(LOWEST, a3 * SCALE, liveA && keepKey(ilA, jj0 + 3u, kbase));
      let sB0 = select(LOWEST, b0 * SCALE, liveB && keepKey(ilB, jj0 + 0u, kbase));
      let sB1 = select(LOWEST, b1 * SCALE, liveB && keepKey(ilB, jj0 + 1u, kbase));
      let sB2 = select(LOWEST, b2 * SCALE, liveB && keepKey(ilB, jj0 + 2u, kbase));
      let sB3 = select(LOWEST, b3 * SCALE, liveB && keepKey(ilB, jj0 + 3u, kbase));

      let rMaxA = rowMax8(max(max(sA0, sA1), max(sA2, sA3)), lid.y, lid.x);
      let mNewA = max(mA, rMaxA);
      let hasTileA = liveA && rMaxA > LOWEST;
      let pA0 = select(0.0, exp(sA0 - mNewA), hasTileA && sA0 > LOWEST);
      let pA1 = select(0.0, exp(sA1 - mNewA), hasTileA && sA1 > LOWEST);
      let pA2 = select(0.0, exp(sA2 - mNewA), hasTileA && sA2 > LOWEST);
      let pA3 = select(0.0, exp(sA3 - mNewA), hasTileA && sA3 > LOWEST);
      sp[pBaseA + kBaseCol + 0u] = pA0;
      sp[pBaseA + kBaseCol + 1u] = pA1;
      sp[pBaseA + kBaseCol + 2u] = pA2;
      sp[pBaseA + kBaseCol + 3u] = pA3;
      let tSumA = rowSum8(pA0 + pA1 + pA2 + pA3, lid.y, lid.x);
      if (hasTileA) {
        let alphaA = select(0.0, exp(mA - mNewA), mA > LOWEST);
        for (var s = 0u; s < 4u; s += 1u) { oA[s] *= alphaA; }
        lA = lA * alphaA + tSumA;
        mA = mNewA;
      }

      let rMaxB = rowMax8(max(max(sB0, sB1), max(sB2, sB3)), lid.y, lid.x);
      let mNewB = max(mB, rMaxB);
      let hasTileB = liveB && rMaxB > LOWEST;
      let pB0 = select(0.0, exp(sB0 - mNewB), hasTileB && sB0 > LOWEST);
      let pB1 = select(0.0, exp(sB1 - mNewB), hasTileB && sB1 > LOWEST);
      let pB2 = select(0.0, exp(sB2 - mNewB), hasTileB && sB2 > LOWEST);
      let pB3 = select(0.0, exp(sB3 - mNewB), hasTileB && sB3 > LOWEST);
      sp[pBaseB + kBaseCol + 0u] = pB0;
      sp[pBaseB + kBaseCol + 1u] = pB1;
      sp[pBaseB + kBaseCol + 2u] = pB2;
      sp[pBaseB + kBaseCol + 3u] = pB3;
      let tSumB = rowSum8(pB0 + pB1 + pB2 + pB3, lid.y, lid.x);
      if (hasTileB) {
        let alphaB = select(0.0, exp(mB - mNewB), mB > LOWEST);
        for (var s = 0u; s < 4u; s += 1u) { oB[s] *= alphaB; }
        lB = lB * alphaB + tSumB;
        mB = mNewB;
      }
      workgroupBarrier();

      var slice = 0u;
      for (var d0 = 0u; d0 < D4; d0 += 8u) {
        for (var e = tid; e < 256u; e += 128u) {
          let r = e / 8u;
          let dc = e % 8u;
          let dd = d0 + dc;
          let j = j0 + r;
          let kj = kbase + j;
          if (j < L && dd < D4 && mask[kj] > 0.5) {
            sw[e] = qkv[kj * row4 + vOff + dd];
          } else {
            sw[e] = vec4<{{F}}>(0.0);
          }
        }
        workgroupBarrier();

        if (d0 + lid.x < D4) {
          var accA = vec4<f32>(0.0);
          var accB = vec4<f32>(0.0);
          for (var jj = 0u; jj < 32u; jj += 1u) {
            let v = vec4<f32>(sw[jj * 8u + lid.x]);
            accA += sp[pBaseA + jj] * v;
            accB += sp[pBaseB + jj] * v;
          }
          if (hasTileA) { oA[slice] += accA; }
          if (hasTileB) { oB[slice] += accB; }
        }
        workgroupBarrier();
        slice += 1u;
      }
    }
  }

  let invA = select(0.0, 1.0 / lA, liveA && lA > 0.0);
  let invB = select(0.0, 1.0 / lB, liveB && lB > 0.0);
  let outA = rowA * H * D4 + h * D4;
  let outB = rowB * H * D4 + h * D4;
  for (var s = 0u; s < 4u; s += 1u) {
    let dd = s * 8u + lid.x;
    if (dd < D4) {
      if (rowA < ROWS) { ctx[outA + dd] = vec4<{{F}}>(oA[s] * invA); }
      if (rowB < ROWS) { ctx[outB + dd] = vec4<{{F}}>(oB[s] * invB); }
    }
  }
}
