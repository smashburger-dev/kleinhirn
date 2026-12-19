# Changelog

All notable changes to kleinhirn. Measured numbers and scripts are documented in `docs/FINDINGS.md`.

## v2.0.0 (2026-12-19)

### Added
- Static memory-arena compiler (`src/plan/arena.ts`) with exact live-interval analysis for WebGPU and WASM (11.1 to 33.8 % less encoder activation VRAM; 68.5 % less on Qwen3-0.6B with `flash2`).
- Modern 2026 architecture primitives: `rmsnorm.wgsl` and WASM `RMSNORM`, `SwiGLU` in `geglu.wgsl`, GQA (`KVH`) and causal masking across attention and RoPE kernels, `qknorm.wgsl` and WASM `QKNORM`, decoupled `qDim = heads * headDim`.
- Register-blocked `flash2.wgsl` (`BQ=32, BK=32`, uniform window tile skipping, 12,808 B workgroup storage): 6.14x faster on ModernBERT L1024 W64 f16.
- Progressive WebGPU `subgroups` fast-path (`src/kernels/subgroups.ts`) for `flash2`, `layernorm`, `rmsnorm`, and `mmvec`. Safari and Firefox remain on the barrier kernels automatically.
- Prefill-only decision mode (`pool MODE=2`, `head.type = 'decision'`, `EncoderModel.decide` and `decideIds`, sparse `lm_head` reading only candidate rows from CPU `words.bin`).
- Portable `q4-g32` quantization (5.0 bits/weight, -68.75 % GPU weights vs f16, `unpack2x16float`, zero `bitcast<...f16>`) across WebGPU (`src/kernels/q4.ts`), WASM SIMD (`GEMM_PQ4`), `EncoderModel`, and `tools/v2_q4.ts`.
- Bandwidth-saturating GEMV kernel `mmvec.wgsl` (f16, q8, q4, and `subgroupAdd`): 1.78x to 11.59x faster than `mmtile8` at M <= 4 (up to 306.2 GB/s on M1 Pro), wired automatically as the `maxRows: 4` matmul alternative.
- Hardware-adaptive `subgroup_matrix` generator (`src/kernels/mm_sgm.ts` v2 direct-load, zero barriers in K, 32x32 default) and `autotuneMatmul` (`src/plan/autotune.ts`).
- Hugging Face config and tensor mappings for `neobert`, `eurobert`, and `qwen3` (`src/plan/hf.ts`, `src/convert/names.ts`).
- End-to-end `Qwen/Qwen3-0.6B` verification on M1 Pro WebGPU under `MINIMUM_LIMITS`: f16 runs in 23.6 to 25.7 ms (cosine 1.000000, 3/3 argmax); q4-g32 shrinks GPU weights to 275.4 MB (3.20x smaller, 2.40 s load, 25.1 to 25.4 ms, 3/3 argmax).

### Changed
- Bumped dev dependency `onnxruntime-web` to `1.31.1` (next quiet-machine benchmark run pending).

## Earlier milestones

- R5 (2026-10-16): `q8-g32` quantization (with `unpack2x16float` fix for Firefox naga), load-time decode default on WebGPU, int8 panels in WASM.
- R8 (2026-10-09): Multi-threaded WASM-SIMD plan executor (up to 8 threads, 4.20x faster than ORT in Chromium).
- R4 (2026-10-06): Streaming `words.bin` over HTTP Range (`words: 'rows'` and `'progressive'`).
- K28 (2026-10-03): General encoder engine covering 89 Hugging Face checkpoints across six families.
