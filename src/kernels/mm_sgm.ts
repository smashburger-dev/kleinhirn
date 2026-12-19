// Engine v2 Sprint 1d: direct-load zero-barrier subgroup_matrix matmul v2.
// - When storageT === compT (f32->f32 on f32, f16->f16 on f16, f16->f32 on NVIDIA/AMD/Intel f16):
//   interior tiles stream left/right matrices straight from storage buffers using
//   col_major=true on W[N,K] (zero shared memory traffic and zero barriers in the K loop).
//   Edge tiles fall back safely to padded bank-conflict-free shared memory.
// - When storageF16 && compT === 'f32' (Apple Silicon f16 storage with exact f32 accumulation):
//   uses padded bank-conflict-free shared memory (stride + 4).
// Uses @workgroup_size(32) so every offset is 100% workgroup-uniform under Dawn/Tint.

import type { SubgroupMatrixConfig } from '../device.ts';

export type SgmTile = '16x32' | '32x32' | '32x64';

export function sgmTileDims(
  cfg: SubgroupMatrixConfig,
  tile: SgmTile = '32x32',
): { bm: number; bn: number } {
  if (tile === '16x32') return { bm: 16, bn: 32 };
  if (tile === '32x64') return { bm: 32, bn: 64 };
  void cfg;
  return { bm: 32, bn: 32 };
}

function sgmEdgeBk(
  cfg: SubgroupMatrixConfig,
  storageF16: boolean,
  bm: number,
  bn: number,
): number {
  const storageT = storageF16 ? 'f16' : 'f32';
  if (storageT === cfg.componentType) {
    // Larger BK on edge tiles cuts shared-memory barriers 2x-4x while staying <= 16 KiB.
    return bn === 64 ? 16 : 32;
  }
  // Mixed-type path (e.g. f16 storage -> f32 subgroup_matrix on Apple Silicon).
  return bn === 64 ? 8 : 16;
}

export function sgmWorkgroupBytes(
  cfg: SubgroupMatrixConfig,
  storageF16 = cfg.componentType === 'f16',
  tile: SgmTile = '32x32',
): number {
  const { bm, bn } = sgmTileDims(cfg, tile);
  const bk = sgmEdgeBk(cfg, storageF16, bm, bn);
  const compB = cfg.componentType === 'f16' ? 2 : 4;
  const resB = cfg.resultComponentType === 'f16' ? 2 : 4;
  const sa = bm * (bk + 4) * compB;
  const sb = bk * (bn + 4) * compB;
  const sc = bm * bn * resB;
  return sa + sb + sc;
}

/**
 * Generates WGSL for a tiled matmul using hardware subgroup_matrix operations.
 * Needs K % 32 == 0 and M, N, K in {8, 16} dividing bm, bn, K respectively.
 */
export function sgmMatmulKernel(
  cfg: SubgroupMatrixConfig,
  storageF16: boolean,
  featureName = 'chromium-experimental-subgroup-matrix',
  tile: SgmTile = '32x32',
): string {
  const { M: TM, N: TN, K: TK } = cfg;
  const { bm: BM, bn: BN } = sgmTileDims(cfg, tile);
  const compT = cfg.componentType;
  const resT = cfg.resultComponentType;
  const storageT = storageF16 ? 'f16' : 'f32';
  const direct = storageT === compT;
  const BK = sgmEdgeBk(cfg, storageF16, BM, BN);
  const SA_STRIDE = BK + 4;
  const SB_STRIDE = BN + 4;
  const F = storageT;
  const needF16 = storageF16 || compT === 'f16' || resT === 'f16';
  const smEnable = featureName === 'subgroup-matrix'
    ? 'enable subgroup_matrix;'
    : 'enable chromium_experimental_subgroup_matrix;';

  if (BM % TM !== 0 || BN % TN !== 0 || BK % TK !== 0) {
    throw new Error(`sgmMatmulKernel: incompatible tile ${tile} for config ${TM}x${TN}x${TK}`);
  }
  const bytes = sgmWorkgroupBytes(cfg, storageF16, tile);
  if (bytes > 16384) {
    throw new Error(`sgmMatmulKernel: workgroup storage ${bytes} B exceeds 16384 B`);
  }

  const mTiles = BM / TM;
  const nTiles = BN / TN;
  const kSteps = BK / TK;

  const accDecls: string[] = [];
  for (let mi = 0; mi < mTiles; mi += 1) {
    for (let ni = 0; ni < nTiles; ni += 1) {
      accDecls.push(`  var acc_${mi}_${ni}: subgroup_matrix_result<${resT}, ${TN}, ${TM}>;`);
    }
  }

  const directMacs: string[] = [];
  for (let mi = 0; mi < mTiles; mi += 1) {
    directMacs.push(
      `      let ma_${mi} = subgroupMatrixLoad<subgroup_matrix_left<${compT}, ${TK}, ${TM}>>(&a, (row0 + ${mi * TM}u) * K + k, false, K);`,
    );
  }
  for (let ni = 0; ni < nTiles; ni += 1) {
    directMacs.push(
      `      let mb_${ni} = subgroupMatrixLoad<subgroup_matrix_right<${compT}, ${TN}, ${TK}>>(&w, (col0 + ${ni * TN}u) * K + k, true, K);`,
    );
  }
  for (let mi = 0; mi < mTiles; mi += 1) {
    for (let ni = 0; ni < nTiles; ni += 1) {
      directMacs.push(
        `      acc_${mi}_${ni} = subgroupMatrixMultiplyAccumulate(ma_${mi}, mb_${ni}, acc_${mi}_${ni});`,
      );
    }
  }

  const sharedMacs: string[] = [];
  for (let ks = 0; ks < kSteps; ks += 1) {
    const kk = ks * TK;
    for (let mi = 0; mi < mTiles; mi += 1) {
      sharedMacs.push(
        `      let ma_${ks}_${mi} = subgroupMatrixLoad<subgroup_matrix_left<${compT}, ${TK}, ${TM}>>(&sa, ${mi * TM * SA_STRIDE + kk}u, false, ${SA_STRIDE}u);`,
      );
    }
    for (let ni = 0; ni < nTiles; ni += 1) {
      sharedMacs.push(
        `      let mb_${ks}_${ni} = subgroupMatrixLoad<subgroup_matrix_right<${compT}, ${TN}, ${TK}>>(&sb, ${kk * SB_STRIDE + ni * TN}u, false, ${SB_STRIDE}u);`,
      );
    }
    for (let mi = 0; mi < mTiles; mi += 1) {
      for (let ni = 0; ni < nTiles; ni += 1) {
        sharedMacs.push(
          `      acc_${mi}_${ni} = subgroupMatrixMultiplyAccumulate(ma_${ks}_${mi}, mb_${ks}_${ni}, acc_${mi}_${ni});`,
        );
      }
    }
  }

  const storeLines: string[] = [];
  for (let mi = 0; mi < mTiles; mi += 1) {
    for (let ni = 0; ni < nTiles; ni += 1) {
      storeLines.push(
        `  subgroupMatrixStore(&sc, ${mi * TM * BN + ni * TN}u, acc_${mi}_${ni}, false, ${BN}u);`,
      );
    }
  }

  const sharedLoop = `    for (var k0 = 0u; k0 < K; k0 += ${BK}u) {
      for (var i = tid; i < ${BM * BK}u; i += 32u) {
        let r = i / ${BK}u;
        let kk = i % ${BK}u;
        let ar = row0 + r;
        let val = select(${compT}(0.0), ${compT}(a[ar * K + k0 + kk]), ar < M);
        sa[r * ${SA_STRIDE}u + kk] = val;
      }
      for (var i = tid; i < ${BN * BK}u; i += 32u) {
        let n = i / ${BK}u;
        let kk = i % ${BK}u;
        let wr = col0 + n;
        let val = select(${compT}(0.0), ${compT}(w[wr * K + k0 + kk]), wr < N);
        sb[kk * ${SB_STRIDE}u + n] = val;
      }
      workgroupBarrier();
${sharedMacs.join('\n')}
      workgroupBarrier();
    }`;

  const body = direct
    ? `  if (row0 + ${BM}u <= M && col0 + ${BN}u <= N) {
    for (var k = 0u; k < K; k += ${TK}u) {
${directMacs.join('\n')}
    }
  } else {
${sharedLoop}
  }`
    : sharedLoop;

  return `${needF16 ? 'enable f16;\n' : ''}enable subgroups;
${smEnable}

override M: u32 = 1u;
override N: u32 = 1u;
override K: u32 = 32u;
override ACT: u32 = 0u;

@group(0) @binding(0) var<storage, read> a: array<${F}>;
@group(0) @binding(1) var<storage, read> w: array<${F}>;
@group(0) @binding(2) var<storage, read> bias: array<${F}>;
@group(0) @binding(3) var<storage, read_write> c: array<${F}>;

var<workgroup> sa: array<${compT}, ${BM * SA_STRIDE}>;
var<workgroup> sb: array<${compT}, ${BK * SB_STRIDE}>;
var<workgroup> sc: array<${resT}, ${BM * BN}>;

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

@compute @workgroup_size(32)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.x;
  let row0 = wid.y * ${BM}u;
  let col0 = wid.x * ${BN}u;
${accDecls.join('\n')}
${body}
${storeLines.join('\n')}
  workgroupBarrier();
  for (var i = tid; i < ${BM * BN}u; i += 32u) {
    let r = i / ${BN}u;
    let n = i % ${BN}u;
    let row = row0 + r;
    let col = col0 + n;
    if (row < M && col < N) {
      c[row * N + col] = ${F}(activate(f32(sc[i]) + f32(bias[col])));
    }
  }
}
`;
}
