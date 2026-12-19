<h1 align="center">kleinhirn</h1>

<p align="center"><b>17.9 KB WebGPU + WASM encoder engine for the browser. No server, no Emscripten, full PyTorch parity.</b></p>

<p align="center">
  <a href="https://smashburger-dev.github.io/kleinhirn/"><img alt="Live device bench" src="https://img.shields.io/badge/Live_Device_Bench-Run_in_browser-4DFF88?style=for-the-badge&logo=webgpu&logoColor=050608"></a>
  <a href="https://huggingface.co/smashburger-dev/kleinhirn-weights"><img alt="Weights on Hugging Face" src="https://img.shields.io/badge/Weights-Hugging_Face-00F0FF?style=for-the-badge&logo=huggingface&logoColor=050608"></a>
</p>

<p align="center">
  <img alt="Engine v2.0.0" src="https://img.shields.io/badge/engine-v2.0.0-111111?style=flat-square">
  <img alt="Core bundle 17.9 KB gzip" src="https://img.shields.io/badge/core-17.9_KB_gzip-0F291A?style=flat-square">
  <img alt="3.08x faster than ORT Web 1.31.1" src="https://img.shields.io/badge/vs_ORT_1.31.1-3.08x_f16_%7C_4.02x_WASM-2E7D32?style=flat-square">
  <img alt="PyTorch fp32 parity" src="https://img.shields.io/badge/parity-100%25_vs_PyTorch_fp32-1565C0?style=flat-square">
  <a href="LICENSE"><img alt="Apache-2.0 license" src="https://img.shields.io/badge/license-Apache--2.0-555555?style=flat-square"></a>
</p>

<p align="center">
  <img src="assets/kleinhirn2-0.jpg" alt="kleinhirn v2 wordmark over bioluminescent cerebellar wave lines with chromatic green, cyan, and magenta prism fringes on void black" width="100%">
</p>
<p align="center"><sub>Engine v2.0.0. Custom WGSL kernels on WebGPU, AssemblyScript WASM-SIMD fallback on CPU.</sub></p>

> [!IMPORTANT]
> **December 2026 benchmarks vs Transformers.js v4 (`4.3.2`) and ONNX Runtime Web `1.31.1`:**
> End-to-end on WebGPU (including tokenization and pooling/softmax), kleinhirn v2 runs **3.61x faster** than Transformers.js v4 (which bundles `onnxruntime-web 1.31.0-dev`) with a **208x smaller** runtime (32.8 KB vs 6.82 MB gzip). Against tuned ONNX Runtime Web `1.31.1` across six encoder families (`v2ort131`), kleinhirn wins **36 of 36 cells**: **3.08x faster** in WebGPU f16 on real texts (**14% to 32%** peak memory), **4.02x faster** in WASM-SIMD, and **4.0x to 10.4x smaller** f16 error.

kleinhirn runs text encoders and small decision models directly in the browser: classification, zero-shot NLI, sentence embeddings, named entities, and reranking. It loads Hugging Face checkpoints straight from `config.json` and `safetensors` with no ONNX export step, covering BERT (with ELECTRA and MiniLM), RoBERTa, XLM-R, DistilBERT, DeBERTa-v2/v3, ModernBERT, NeoBERT, and EuroBERT, plus GLiNER2.5 and Julia 1.

The text stays on the device, there is no inference server to run, and cached models work offline. Where WebGPU is missing, the same model plan runs on a hand-written AssemblyScript WASM-SIMD executor using up to 8 threads.

By [Noa Katana](https://noakatana.com/work/kleinhirn/), creative technologist in Munich.

## End-to-end vs Transformers.js v4

Transformers.js v4 (`4.3.2`) bundles `onnxruntime-web 1.31.0-dev` under the hood, making it the primary browser rival developers actually install. The chart below measures full end-to-end WebGPU calls (`embed` / `classify`, including tokenization and pooling/softmax) on 100 evenly spaced real texts from `tests/corpus/texts1000.json`, alternating engine order in fresh Playwright-Chromium 151 contexts (`tools/v2_tjs4_bench.mjs`, `bench/results/v2-tjs4-head2head.json`, 15 warmup calls, start load 5.0 to 7.0).

<p align="center">
  <img src="assets/bench-tjs4.svg" alt="End-to-end WebGPU latency comparison between kleinhirn v2 and Transformers.js v4 across four models" width="100%">
</p>

| Model | Precision | kleinhirn / tjs4 (ms) | p95 (ms) | Load (ms) | Speedup | Parity |
|---|---|---:|---:|---:|---:|---|
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (BERT) | fp16 vs fp16 | **2.43** / 8.63 | 4.54 / 12.74 | 156 / 5,454 | **3.56x** | mean cos 0.9975* |
| [granite-embedding-small-english-r2](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2) (ModernBERT) | fp16 vs fp16 | **3.85** / 12.88 | 6.75 / 18.26 | 818 / 10,490 | **3.35x** | min cos 0.99996 |
| [twitter-roberta-base-sentiment](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) (RoBERTa) | fp16 vs fp16 | **6.29** / 22.79 | 16.40 / 37.94 | 1,658 / 22,423 | **3.62x** | 100/100 argmax |
| [deberta-v3-base-prompt-injection-v2](https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2) (DeBERTa-v3) | fp32 vs fp32 | **9.26** / 36.55 | 22.34 / 61.38 | 3,242 / 72,362 | **3.95x** | 100/100 argmax |

Same-precision geometric mean: **3.61x faster**. In half precision on DeBERTa-v3-base (ProtectAI only publishes an fp32 ONNX graph), kleinhirn f16 runs **6.81 ms** (p95 14.57 ms, **5.37x faster** than tjs4 fp32) with **100/100** argmax agreement. Browser runtime before weights (gzip -9): **32.8 KB** (`17.9 KB` core + `14.9 KB` WebGPU backend) vs **6.82 MB** (`transformers.min.js` + `ort-wasm-simd-threaded.jsep.{mjs,wasm}`), **208x smaller**.

*On `all-MiniLM-L6-v2`, kleinhirn obeys `sentence_bert_config.json` (`maxLength: 256`), whereas `Xenova/all-MiniLM-L6-v2` sets `model_max_length: 512`. On the longest sampled text (1,178 chars), truncation differs (`minCosine: 0.786`, `meanCosine: 0.9975`).

## Benchmarks vs ONNX Runtime Web 1.31.1

All December 2026 numbers below were measured interleaved on a 10-core Apple M1 Pro (16 GB) in Playwright-Chromium 151 against `onnxruntime-web 1.31.1` in its fastest setting per model (`bench/run-kbench.mjs`, tag `v2ort131`, commit `cbeceeb`, start load below 4, zero thread warnings). Every kleinhirn cell passed PyTorch fp32 parity.

<p align="center">
  <img src="assets/bench-latency.svg" alt="Latency comparison of kleinhirn v2 vs ONNX Runtime Web 1.31.1 across six encoder models in WebGPU f16 and WASM-SIMD on real text lengths" width="100%">
</p>

### Latency, WebGPU f16 (ms per call, kleinhirn / ORT 1.31.1)

| Model | Family | Real length | 128 tokens | 512 tokens | Max f16 error (kh / ORT) |
|---|---|---:|---:|---:|---:|
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | BERT | **1.97** / 5.09 (**2.58x**) | **3.00** / 5.15 | **9.13** / 11.50 | 0.0019 / 0.0089 |
| [twitter-roberta-base-sentiment](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) | RoBERTa | **7.34** / 21.63 (**2.95x**) | **13.09** / 17.66 | **48.00** / 55.25 | 0.0040 / 0.0412 |
| [mmarco-mMiniLMv2-L12](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) | XLM-R | **4.01** / 9.60 (**2.39x**) | **5.56** / 9.64 | **17.28** / 22.09 | 0.0161 / 0.0817 |
| [distilbert-base-uncased-sst-2](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) | DistilBERT | **4.02** / 11.43 (**2.85x**) | **6.84** / 9.73 | **24.35** / 32.06 | 0.0080 / 0.0484 |
| [deberta-v3-base-prompt-injection-v2](https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2) | DeBERTa-v3 | **7.92** / 23.86 (**3.01x**) | **14.13** / 23.75 | **56.78** / 94.19 | 0.0244 / 0.1528 |
| [granite-embedding-small-english-r2](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2) | ModernBERT | **3.74** / 20.65 (**5.52x**) | **6.15** / 10.98 | **17.91** / 29.19 | 0.0094 / 0.0376 |

Geometric mean of ORT / kleinhirn: **3.08x** on real text length (2.39x to 5.52x), **1.61x** at 128 tokens (1.35x to 1.78x), and **1.37x** at 512 tokens (1.15x to 1.66x). Every kleinhirn kernel accumulates in f32. On DeBERTa-v3-base f16 real, kleinhirn holds 100% argmax agreement with PyTorch while ORT drops to 99.5% with 6.3x larger logit error.

> [!NOTE]
> `granite-embedding-small-english-r2` real on ORT 1.31.1 (`opt-webgpu-c0-dyn`) measured 20.65 ms (20.48 ms in the separate memory run), slower than October's ORT 1.29.0 run (10.80 ms). Raw logs stay untouched in `bench/results/v2ort131-table.json`.

### Latency, WASM-SIMD CPU fallback (ms per call, kleinhirn / ORT 1.31.1)

Cross-origin isolated page, automatic thread pool (up to 8 threads).

| Model | Real length | 128 tokens | 512 tokens | Speedup (real) |
|---|---:|---:|---:|---:|
| all-MiniLM-L6-v2 | **2.59** / 10.12 | **7.84** / 34.93 | **33.57** / 123.76 | **3.91x** |
| twitter-roberta-base-sentiment | **16.21** / 62.99 | **48.34** / 203.44 | **207.80** / 666.03 | **3.89x** |
| mmarco-mMiniLMv2-L12 | **7.44** / 30.31 | **14.86** / 65.23 | **66.04** / 260.61 | **4.07x** |
| distilbert-base-uncased-sst-2 | **8.56** / 32.94 | **24.61** / 103.31 | **103.99** / 340.07 | **3.85x** |
| deberta-v3-base-prompt-injection-v2 | **16.91** / 80.02 | **53.02** / 226.22 | **244.24** / 806.41 | **4.73x** |
| granite-embedding-small-english-r2 | **5.92** / 22.26 | **19.61** / 76.00 | **94.23** / 303.85 | **3.76x** |

Geometric mean: **4.02x** on real length (3.76x to 4.73x), **4.23x** at 128 tokens, and **3.43x** at 512 tokens.

### Peak memory and runtime footprint

<p align="center">
  <img src="assets/bench-memory.svg" alt="Peak process memory above baseline and gzip-9 runtime footprint comparing kleinhirn v2 against ONNX Runtime Web 1.31.1" width="100%">
</p>

| Model | WebGPU f16 peak (MiB) | Share of ORT | WASM peak (MiB) | Share of ORT |
|---|---:|---:|---:|---:|
| all-MiniLM-L6-v2 | **163** / 905 | 18% | **215** / 745 | 29% |
| twitter-roberta-base-sentiment | **461** / 1,521 | 30% | **979** / 2,157 | 45% |
| mmarco-mMiniLMv2-L12 | **514** / 2,178 | 24% | **671** / 1,915 | 35% |
| distilbert-base-uncased-sst-2 | **291** / 905 | 32% | **383** / 1,356 | 28% |
| deberta-v3-base-prompt-injection-v2 | **743** / 5,353 | 14% | **1,449** / 3,367 | 43% |
| granite-embedding-small-english-r2 | **221** / 1,095 | 20% | **364** / 1,387 | 26% |

Values are peak browser process tree footprint minus browser baseline (MiB, `real` length, 12 to 18 samples per WebGPU launch). On DeBERTa-v3-base f16 real, ORT 1.31.1 (`opt-jspi-c0`) spiked to 5,850 MiB raw (5,353 MiB above baseline) against 1,244 MiB raw (743 MiB above baseline) for kleinhirn v2.

## Engine v2 architecture

Engine v2 adds a static memory-arena compiler, register-blocked FlashAttention-2 with progressive WebGPU `subgroups`, small-M GEMV kernels, portable 4-bit weights, and hardware-adaptive `subgroup_matrix` dispatch. Every shader stays free of `bitcast<...f16>` so it compiles identically on Safari, Firefox, and Chromium.

```mermaid
xychart-beta
    title "Engine v2 kernel speedups vs v1 / mmtile8 on Apple M1 Pro (x)"
    x-axis ["mm_sgm v2 vs v1", "mmvec f16 M=1", "flash2 L1024 W64", "mmvec q4 M=1", "mmvec q8 M=1"]
    y-axis "speedup (x)" 0 --> 13
    bar [2.02, 6.80, 6.14, 10.54, 11.59]
```

| Subsystem | What changed in v2 | Measured impact |
|---|---|---|
| Static memory-arena compiler (`src/plan/arena.ts`) | Exact live-interval analysis and greedy best-fit coloring reuse intermediate buffers across layers while obeying WebGPU usage scopes. | Activation VRAM at L512 f16 drops **11.1% to 33.8%** across existing encoders (MiniLM -15.6%, RoBERTa -24.1%, DeBERTa -11.4%, granite -23.2%, Julia 1 -33.8%). |
| `flash2` + progressive `subgroups` (`src/kernels/flash2.wgsl`, `subgroups.ts`) | Register-blocked online softmax with zero materialized scores buffer and optional subgroup reductions. Safari and Firefox stay on barrier kernels automatically. | ModernBERT L1024 W64 f16 drops from 2,818.0 to **458.8 us** (**6.14x**, 0 MiB scores, max err 6.10e-5). |
| Small-M GEMV (`src/kernels/mmvec.wgsl`) | Bandwidth-saturating vector-matrix path using `subgroupAdd` for M = 1 to 4 (wired in `src/plan/layers.ts`). | On `1x1024x3072`: f16 **6.80x** (20.5 us, **306.2 GB/s**), q8 **11.59x** (14.4 us), q4 **10.54x** (15.9 us). Verified on GitHub Actions `macos-15` (1.56x to 4.50x). |
| Portable `q4-g32` (`src/convert/q4.ts`, `src/kernels/q4.ts`) | Asymmetric 4-bit weights per 32-element group (5.0 bits/weight) using `unpack2x16float` in WebGPU and WASM SIMD (`GEMM_PQ4`). | **-68.75%** GPU weights vs f16; granite ModernBERT encoder drops from 56.64 to **17.71 MB** (0.313x). Lazy chunk is 961 B gzip. |
| Adaptive `subgroup_matrix` + autotuner (`mm_sgm.ts`, `autotune.ts`) | Reads `adapter.info.subgroupMatrixConfigs` at runtime (`f16 -> f32` preferred on NVIDIA/AMD/Intel, `f32 -> f32` on Apple Silicon). Direct-load v2 uses `col_major = true` with zero barriers in K. | v2 runs **2.02x faster** than v1 on `512x3072x1024` (1,899.7 us, 1.70 TFLOPS). Autotuner keeps `mmtile` on M1 Pro where it leads by 3%. |
| New architectures & Decision Mode (`hf.ts`, `names.ts`) | Adds NeoBERT, EuroBERT, `RMSNorm`, `SwiGLU`, GQA, `headDim` up to 128, causal masking, per-head QK-Norm, `pool MODE=2`, and sparse `lm_head` (`decide` / `decideIds`). | Checked for generality on `Qwen/Qwen3-0.6B` with `MINIMUM_LIMITS` (3/3 PyTorch fp32 parity in f16 and q4-g32, -68.5% activation VRAM with `flash2`). |

### What v2 unlocks over v1

On short BERT-family WebGPU f16 calls, v1 (October 2026) was already near the M1 Pro ceiling (1.01x geomean on `real`, 1.19x on ModernBERT L512). v2 pulls ahead where workloads get heavier or memory-bound:

| Metric | v1 (Oct 2026) | v2 (Dec 2026) | Change |
|---|---:|---:|---:|
| ModernBERT L1024 W64 attention | 2,818.0 us | **458.8 us** (`flash2`) | **6.14x faster**, 0 MiB scores |
| Activation VRAM (L512 f16, 6 encoders) | baseline | static arena compiler | **-11.1% to -33.8%** |
| GPU encoder weights (granite ModernBERT) | 56.64 MB (f16) | **17.71 MB** (`q4-g32`) | **-68.8%** |
| Small-M GEMV (`1x1024x3072`) | `mmtile8` | `mmvec` + `subgroupAdd` | **6.80x** f16, **11.59x** q8 |
| WASM-SIMD L512 (6 encoders, geomean) | Oct R8 pass | Dec v2 pass | **1.27x faster** (1.14x at L128) |
| Architectures | 6 encoder families | + NeoBERT, EuroBERT, GQA, RMSNorm, SwiGLU | Decision Mode enabled |

## What broke on the way

| Problem | What fixed it |
|---|---|
| `bitcast<vec2<f16>>` broke portability across browser WGSL compilers | All `q4-g32` and `f16` unpacking uses standard `unpack2x16float` with zero `bitcast<...f16>` in WebGPU and WASM SIMD. |
| First `subgroup_matrix` kernel (`16x32` shared) ran at 0.34x to 0.61x of `mmtile` on M1 Pro | Direct-load v2 (`col_major = true`, zero barriers inside K loop, `32x32` tile) hit 2.02x speedup; `autotuneMatmul` still picks `mmtile` where it is faster. |
| M1 Pro `f16 -> f16` subgroup matrix pushed error from 4.74e-4 to 1.18e-2 | `selectSubgroupMatrixConfig` prefers `f16 -> f32` accumulation and falls back to `f32 -> f32` on Apple Silicon. |
| ORT's graph capture refused to start on DeBERTa-v3 and GLiNER | `convert/capture_surgery.py` replaces a CPU-placed `Squeeze`/`Unsqueeze` mask pair with one shape-identical `Reshape`, letting ORT run its best capture path in the comparison. |
| Loading `tokenizer.json` built a `Map` of 250,000 strings | `tokenizer.bin` puts the vocabulary in one typed hash table: XLM-R load dropped from 232 to 40 ms, Julia from 695 to 83 ms, and all list tokenizers from 5,050 to 875 ms. |
| `node-version: 22` lacked `Float16Array` in CI | Bumped `.github/workflows/ci.yml` and `v2-apple-bench.yml` to Node 24; both run green (`ci.yml` in 1m 51s, `macos-15` Apple GPU bench in 40s). |
| Modal L4 containers expose `libcuda.so` without Vulkan graphics ICD | Verified via two smoke runs; NVIDIA RTX Vulkan WebGPU benchmarks need a host with a full graphics driver (e.g. RunPod). |

## Cross-browser status and earlier runs

The table below keeps our October 2026 cross-browser pass (R8, before Engine v2 kernels and ORT 1.31.1), so every platform claim stays tied to its actual run date.

| Browser / path | Date | Scope | Result (ORT / kleinhirn) |
|---|---|---|---|
| Safari 27, WebGPU f16 | Oct 2026 | 6 base models, real length | **2.16x** faster (6/6 won, exact parity) |
| Safari 27, WebGPU f32 | Oct 2026 | 6 base models, real length | **1.98x** faster (6/6 won, exact parity) |
| Firefox 157, WASM-SIMD | Oct 2026 | 6 base models, 18 cells | **4.37x** faster (**4.43x** on real length) |
| WebKit, WASM-SIMD | Oct 2026 | 6 base models, 18 cells | **1.53x** faster (**2.01x** on real length) |
| Safari 27, WASM-SIMD | Oct 2026 | 6 base models, 18 cells | **1.34x** faster (**1.91x** on real length) |
| GitHub Actions `macos-15` | Dec 2026 | v2 WGSL parity + `mmvec` microbench | `hasF16: true`, `hasSubgroups: true`, `mmvec+sg` 1.56x to 4.50x, `mmtile` 2.84 TFLOPS f16 |
| iPhone 16 Pro (iOS 27) | Sep 2026 | pre-rewrite matrix | full parity; L256 p95 166 ms f16, 775 ms WASM (needs re-run with v2) |
| NVIDIA L4 (Linux Vulkan) | Sep 2026 | pre-rewrite f32 fallback | 100% parity (small-upstream + Julia 1); 4.5 ms L128 (provisional) |

<details>
<summary>GLiNER2.5, Julia 1, K9 accuracy re-measurement, and ORT setup</summary>

### GLiNER2.5 and Julia 1 (October 2026 R8 pass, WebGPU f16)

- **GLiNER2.5-small** (1,000-text corpus, median 45 of 128 tokens): **4.4 ms** vs 12.2 ms for ORT with graph capture (2.8x) in f16, **5.4 ms** vs 14.8 ms in f32 (2.7x). Peak memory: 941 vs 1,442 MiB (f16).
- **Julia 1** (decision model): **10.4 ms** vs 25.5 ms for its upstream ORT pipeline in f16 (2.4x), **14.0 ms** vs 29.2 ms in f32 (2.1x). Largest logit error in f16: 0.109 (kleinhirn) vs 1.02 (ORT). Peak memory: 1,138 vs 1,599 MiB (f16).

### Julia 1 re-measurement (PyTorch CPU fp32, K9 suite)

| Task | Published | Measured here | Status |
|---|---|---|---|
| [Typed Decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions) | 1,463/2,000 (GPU BF16); 1,451/2,000 (CPU) | 1,451/2,000 | matches CPU run exactly (kleinhirn f16: 1,451/2,000, 1,997/2,000 argmax) |
| [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) | 94/100 | 94/100 | exact |
| [DAIR Emotion](https://huggingface.co/datasets/dair-ai/emotion) | 86/100 | 86/100 | exact |
| [Banking77](https://huggingface.co/datasets/PolyAI/banking77) | 64/100 | 57 to 69 by router params | ambiguous top-16 setting |
| [MASSIVE](https://github.com/alexa/massive) | 71.50% | en-US 51.71% | published request format missing |

### How ORT 1.31.1 was configured

For each of the six base models: fixed-shape `[1, L]` ONNX exports with the head inside the graph, `onnxruntime.transformers.optimizer` (default plus two fusion variants), fp16 conversion, three builds (`webgpu`, `jspi`, `jsep`), graph capture on and off, and dynamic-length graphs for real texts. The fastest setting per browser, model, and length that passed CPU parity is locked in `data/kbench/ort-best.json`. For GLiNER2.5, `convert/capture_surgery.py` enables graph capture.

### Measurement protocol

- Reference is PyTorch fp32 on CPU. All 89 checkpoints in `data/k28/models.json` pass parity (100% f32, at least 99.5% of non-tie decisions in f16).
- `bench/run-kbench.mjs` runs interleaved engine pairs on a quiet M1 Pro (1-minute load below 4 at the start of each run), with cross-origin isolation enabled.
- Memory is measured as peak process tree footprint minus baseline across 1-second samples (calibrated against a 512 MB GPU buffer).
- Reproducible artifacts live under `bench/results/` (December 2026: `v2ort131-table.json` and `.md`).

</details>

## Bundle size and word rows on demand

Engine v2 keeps the core at **17.9 KB** gzip -9 (`dist/kleinhirn.js`), loading every backend and extra model head lazily:

| Chunk | Raw | gzip -9 |
|---|---:|---:|
| Core (`dist/kleinhirn.js`) | 60,720 B | **17,881 B** |
| WebGPU backend (`dist/webgpu-backend-*.js`) | 63,580 B | **14,915 B** |
| Portable `q4-g32` (`dist/q4-*.js`) | 1,934 B | **961 B** |
| WASM backend (`dist/wasm-backend-*.js`) | 4,225 B | **1,782 B** |
| Word rows on demand (`dist/words-rows-*.js`) | 9,170 B | **3,260 B** |
| ORT Web 1.31.1 `jspi` build | | **4,467,935 B** (4.47 MB) |
| ORT Web 1.31.1 `jsep` build | | **7,015,971 B** (7.02 MB) |
| ORT Web 1.31.1 `webgpu` build | | **7,165,493 B** (7.17 MB) |

`kleinhirn` core plus WebGPU backend is **32.8 KB gzip** total: **219x smaller** than ORT Web 1.31.1's `webgpu` runtime before downloading a single weight byte.

The word-embedding table is 31% to 81% of a model's download (mMiniLM is 192 of 237 MB), while a single text touches only its own tokens. `words.bin` adds a per-row checksum so the `words` load option can fetch rows by HTTP Range:

- `'full'` (default): downloads the whole table up front. Nothing about the input leaves the device.
- `'rows'`: fetches missing token rows on demand and caches them in memory and Cache Storage.
- `'progressive'`: fetches needed rows first, then downloads the rest in the background.

| Model | Download, full / rows | First result at 50 Mbit/s, full / rows | WASM peak, full / rows |
|---|---:|---:|---:|
| all-MiniLM-L6-v2 | 45.4 / 22.1 MB | 7.5 / 4.3 s | 212 / 176 MiB |
| twitter-roberta-base-sentiment | 249.9 / 172.9 MB | 40.3 / 28.5 s | 1,044 / 920 MiB |
| mmarco-mMiniLMv2 (XLM-R) | 238.3 / 45.5 MB | 38.5 / 8.3 s | 907 / 286 MiB |
| distilbert-base-uncased-sst-2 | 134.2 / 87.6 MB | 21.8 / 14.8 s | 597 / 510 MiB |
| deberta-v3-base-prompt-injection | 388.4 / 191.5 MB | 62.5 / 31.4 s | 1,365 / 1,013 MiB |
| granite-embedding-small-english-r2 | 95.9 / 57.3 MB | 15.6 / 10.1 s | 397 / 307 MiB |

Measured in Chromium on M1 Pro (`bench/results/r4-r4-load-summary.md`). Logits are bit-identical in every mode. Use `'full'` for private text, because Range requests reveal which tokens appear in a query.

## Quickstart

> [!TIP]
> Pre-converted weights (f16 and f32) for the six bench models, GLiNER2.5 small/base/multi, and Julia 1 are hosted at [smashburger-dev/kleinhirn-weights](https://huggingface.co/smashburger-dev/kleinhirn-weights).

```bash
npm ci
npm run build                       # dist/kleinhirn.js + wasm worker

# Python env for conversion + goldens (Python 3.12, uv or venv)
uv venv .venv-k28 && uv pip install --python .venv-k28/bin/python -r convert/requirements-k28.txt

# Fetch and convert any supported Hugging Face encoder
.venv-k28/bin/python convert/k28_fetch.py sentence-transformers/all-MiniLM-L6-v2
node tools/k28_convert.ts sentence-transformers/all-MiniLM-L6-v2

# Optional: quantize encoder weights to portable q4-g32 (-68.8% vs f16)
node tools/v2_q4.ts models/k28/sentence-transformers__all-MiniLM-L6-v2/f16 models/k28/sentence-transformers__all-MiniLM-L6-v2/q4

# Run tests (Node 24 recommended for Float16Array)
node --test tests/*.test.ts
```

In the browser (serve `dist/` or import directly):

```ts
import { EncoderModel } from './dist/kleinhirn.js';

const model = await EncoderModel.load({
  manifestUrl: '/models/k28/sentence-transformers__all-MiniLM-L6-v2/f16/manifest.json',
  words: 'progressive', // 'full' | 'rows' | 'progressive'
});

const [vector] = await model.embed(['The rocket launched successfully.']);
// also: classify(text), zeroShot(text, labels), rerank(query, passages), tokenClassify(text)
```

GLiNER2.5 classification:

```ts
import { loadEngine } from './dist/kleinhirn.js';

const kh = await loadEngine({
  manifestUrl: '/models/small-upstream/f16/manifest.json',
  buckets: [128, 256, 512, 1024],
});
const out = await kh.classify(text, [
  { task: 'topic', labels: ['science', 'sports', 'politics'] },
]);
```

Runtime fallback chain (`backend: 'auto'`): WebGPU f16 (`shader-f16`) -> WebGPU f32 -> AssemblyScript WASM-SIMD worker (relaxed SIMD and up to 8 threads when cross-origin isolated via COOP/COEP). Devices are requested with `MINIMUM_LIMITS` (256 workgroup invocations, 16 KiB shared memory, 128 MiB storage binding) so desktop GPUs never silently exceed mobile guarantees.

## Measure your device

Open [smashburger-dev.github.io/kleinhirn/](https://smashburger-dev.github.io/kleinhirn/) on any phone, tablet, or laptop. The static page loads weights directly from Hugging Face, verifies parity against the goldens, times two sequence buckets across every supported backend (f16, f32, WASM), and outputs a downloadable JSON report.

- Nothing is uploaded automatically. Open a "Device result" issue with the file attached to add your device to [`docs/COMMUNITY.md`](docs/COMMUNITY.md).
- A maintainer runs `tools/check_device_result.mjs` to verify parity directly from the logits in the file.
- Format details: [`docs/device-results.md`](docs/device-results.md).

## Supported models

- **89 pinned encoder checkpoints** in `data/k28/models.json` (BERT, ELECTRA, MiniLM, RoBERTa, XLM-R, DistilBERT, DeBERTa-v2/v3, ModernBERT across sequence classification, NLI, embeddings, token classification, and reranking).
- **GLiNER2.5** classification models: [small-v1](https://huggingface.co/fastino/gliner2.5-small-v1), [base-v1](https://huggingface.co/fastino/gliner2.5-base-v1), [multi-v1](https://huggingface.co/fastino/gliner2.5-multi-v1) (entity extraction not implemented yet).
- **Julia 1** ([SupersonicLabs/Julia-1](https://huggingface.co/SupersonicLabs/Julia-1)): ModernBERT decision model choosing among 2 to 20 options.
- **Engine v2 architectures:** NeoBERT, EuroBERT, and Qwen3-style prefill-only Decision Mode (`RMSNorm`, `SwiGLU`, GQA, causal mask, QK-Norm, sparse `lm_head`).

## Use cases

- Learning platforms that classify student answers locally. First user: [argmin](https://github.com/smashburger-dev/argmin).
- Local-first notes, mail, and task apps that tag or route private text on the device.
- Browser-side semantic search and deduplication with embeddings.
- Extensions that classify or moderate text before anything hits a server.
- Fast local routing for agents: picking tools, steps, or intents among fixed options.

## Repository layout

```text
src/       engine: arena compiler, WGSL kernels, q4-g32, autotuner, WASM executor, tokenizer
convert/   checkpoint converters, goldens, capture surgery, numpy reference forward
bench/     measurement pages, Playwright runners, k9 suite, results/
assets/    banner and generated dark-mode benchmark SVGs
tests/     Node test suite (788 tests), corpus, goldens
tools/     v2 converters/verifiers, corpus builder, public exporter
site/      static device measurement page (source)
pages/     prebuilt GitHub Pages bundle (no weights)
docs/      ARCHITECTURE, RESEARCH, BENCHMARKS, FINDINGS, COMMUNITY
models/    checkpoints and weights, never committed
```

## Roadmap

- Re-measure iPhone 16 Pro (iOS 27) and Android WebGPU with Engine v2 kernels and `q4-g32`.
- Full NVIDIA RTX Vulkan WebGPU benchmarks on a VM with a graphics ICD (e.g. RunPod) to verify `f16 -> f32` `subgroup_matrix`.
- GLiNER2.5 entity extraction head.
- Expand the public browser encoder benchmark with parity gates for new engines.

See [CHANGELOG.md](CHANGELOG.md) for the full release history.

## Third-party projects and license

Source code is licensed under [Apache-2.0](LICENSE) (see [NOTICE](NOTICE)). kleinhirn is not affiliated with any model, runtime, or project linked below: [ONNX Runtime Web](https://github.com/microsoft/onnxruntime), [PyTorch](https://github.com/pytorch/pytorch), [Hugging Face](https://huggingface.co/), [safetensors](https://github.com/safetensors/safetensors), [AssemblyScript](https://github.com/AssemblyScript/assemblyscript), [W3C WebGPU](https://www.w3.org/TR/webgpu/) and [WGSL](https://www.w3.org/TR/WGSL/), [GLiNER2](https://github.com/fastino-ai/GLiNER2), [Julia 1](https://huggingface.co/SupersonicLabs/Julia-1), [ModernBERT](https://github.com/AnswerDotAI/ModernBERT), [DeBERTa](https://github.com/microsoft/DeBERTa), [BERT](https://github.com/google-research/bert), [RoBERTa](https://github.com/facebookresearch/fairseq/tree/main/examples/roberta), [XLM-R](https://github.com/facebookresearch/fairseq/tree/main/examples/xlmr), and [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased).
