"""Independent int8 simulation of the R5 engine (docs/R5_WORKORDER.md, Festlegungen 1 to 3).

The forward pass is the one of convert/k28_f16_sim.py (the engine's arithmetic in numpy float32); this
script swaps its storage rounding and its matmul weights:

- The encoder matrices (Q8_NAMES) are quantized from the f32 manifest in groups of `group` consecutive
  k per output channel n (the last group of a row may be shorter): s = f16(max |W| / 127) per group,
  q = clip(rint(W / s), -127, 127) in float64, rint rounds half to even. A group of zeros gets s = 1.
- The engine decodes a q8 weight to its storage type when a kernel loads it: w = F(f32(q) * f32(s)),
  F = f16 or f32. Everything after that is the f16 or f32 kernel: float32 sums, one storage rounding.
- --group 0 is the exploration variant with one scale per output channel, applied after the sum:
  y = act(sum_k x[k] q[n, k] * s[n] + b[n]) (R5_DECISION.md; fails condition 2 on four of six models).
- Every other tensor and the word table are stored in f16 (the q8 manifest keeps them in f16).
- --act f16 rounds every buffer the engine keeps in storage precision to f16 (WebGPU with shader-f16),
  --act f32 keeps float32 buffers (WebGPU without shader-f16, WASM).

Per model and activation mode it reports the fidelity bound delta_sim (largest deviation against the
fp32 golden; a real q8 run must stay within 3 * delta_sim, condition 1) and the quality numbers of
condition 2 against the fp32 golden: equal decisions over all cases (reranking: passage pairs of a
query whose golden scores differ by at least TIE, and the best passage where it leads by more than TIE),
minimum cosine for embeddings. --clip none runs the f16 storage baseline without quantization; it
reproduces convert/k28_f16_sim.py bit for bit.

Output: bench/results/r5-int8-sim/<slug>-<act><variant>.json, one JSON line per run on stdout.

Usage: .venv-k28/bin/python convert/k28_int8_sim.py [--act f16|f32|both] [--group 32] [--scale-dtype f16]
       [--clip absmax|mse|none] [--keep REGEX] <model-id>... | --bench
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k28_f16_sim as S  # noqa: E402
import k28_forward as F  # noqa: E402
from k28_common import ROOT, model_dir, slug  # noqa: E402

OUT_DIR = ROOT / "bench/results/r5-int8-sim"
f32 = np.float32
R16 = S.r  # f16 storage rounding; S.r itself is swapped per activation mode
TIE = 0.1  # logits: golden reranking scores closer than this are no decision

BENCH = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    "protectai/deberta-v3-base-prompt-injection-v2",
    "ibm-granite/granite-embedding-small-english-r2",
]

# Matmul weights of the encoder (bound at index 1 of a matmul op outside the head). Heads, the DeBERTa
# position projections and the word table stay f16.
Q8_NAMES = re.compile(
    r"^(layers\.\d+\.(qkv|attn_out|ffn_in|ffn_out|wqkv|mlp_in|mlp_out)\.weight"
    r"|conv\.weight|embeddings\.project\.weight)$")


class Q8:
    """A quantized matrix: q float32 [N, K] holding integers in [-127, 127] and scales s float32,
    [N, ceil(K / group)] for groups along k or [N] for one scale per output channel (group 0)."""

    def __init__(self, w: np.ndarray, clip: str, group: int, scale_dtype: str):
        w64 = np.asarray(w, dtype=np.float64)
        N, K = w64.shape
        g = group or K
        G = -(-K // g)
        padded = np.zeros((N, G * g))
        padded[:, :K] = w64
        wg = padded.reshape(N * G, g)
        amax = np.abs(wg).max(axis=1)
        if clip == "mse":
            amax = mse_clip(wg, amax, scale_dtype)
        s = (amax / 127.0).astype(np.float16 if scale_dtype == "f16" else f32).astype(f32)
        s[s == 0] = f32(1.0)
        q = np.clip(np.rint(wg / s.astype(np.float64)[:, None]), -127, 127)
        self.q = q.reshape(N, G * g)[:, :K].astype(f32)
        self.s = s.reshape(N, G)
        self.group = group
        self.shape = w.shape

    def deq(self) -> np.ndarray:
        """f32(q) * f32(s) per element: the decoded weight before the storage rounding."""
        N, K = self.shape
        return self.q * np.repeat(self.s, self.group, axis=1)[:, :K]


def mse_clip(wg: np.ndarray, amax: np.ndarray, scale_dtype: str) -> np.ndarray:
    """Per group the clip ratio in 1.00, 0.99, ..., 0.80 of max |w| with the smallest squared error."""
    best, best_err = amax.copy(), np.full(len(amax), np.inf)
    for c in np.arange(100, 79, -1) / 100.0:
        a = amax * c
        s = (a / 127.0).astype(np.float16 if scale_dtype == "f16" else f32).astype(np.float64)
        s[s == 0] = 1.0
        q = np.clip(np.rint(wg / s[:, None]), -127, 127)
        err = ((wg - q * s[:, None]) ** 2).sum(axis=1)
        better = err < best_err
        best[better], best_err[better] = a[better], err[better]
    return best


def make_r(act: str):
    if act == "f16":
        return R16
    return lambda x: np.asarray(x, dtype=f32)


def make_dense(r):
    def dense(x, w, b, a="none"):
        if isinstance(w, Q8) and w.group:
            return r(S.act(a, x @ r(w.deq()).T + b))
        if isinstance(w, Q8):
            return r(S.act(a, (x @ w.q.T) * w.s[:, 0] + b))
        return r(S.act(a, x @ w.T + b))
    return dense


def load_words(path: Path, desc: dict) -> np.ndarray:
    """words.bin (R4): rows of width values in the manifest dtype, each followed by a 32-bit checksum."""
    raw = (path / desc["file"]).read_bytes()
    if len(raw) != desc["bytes"]:
        raise ValueError(f"{path / desc['file']}: size differs from the manifest")
    item = 2 if desc["dtype"] == "f16" else 4
    arr = np.frombuffer(raw, dtype=np.float16 if item == 2 else np.float32)
    return arr.reshape(desc["rows"], desc["rowBytes"] // item)[:, :desc["width"]].astype(f32)


def load_q8(mdir: Path, args) -> tuple[dict, dict, str]:
    """name -> tensor of the simulated q8 manifest, quantized from f32 (or f16 when f32 is missing)."""
    src = "f32" if (mdir / "f32/manifest.json").exists() else "f16"
    manifest, entries = F.load_raw(mdir / src, src)
    T: dict = {}
    for t, arr in entries:
        arr = arr.astype(f32)
        T[t["name"]] = np.concatenate([T[t["name"]], arr]) if t["name"] in T else arr
    if "words" in manifest:
        T["embeddings.word.weight"] = load_words(mdir / src, manifest["words"])
    for name in list(T):
        q8 = args.clip != "none" and Q8_NAMES.match(name) and not (args.keep and re.search(args.keep, name))
        T[name] = Q8(T[name], args.clip, args.group, args.scale_dtype) if q8 else R16(T[name])
    return manifest, T, src


def decisions(task: str, gold, doc, outs) -> dict:
    """Condition 2 numbers against the fp32 golden. outs: model output per golden item."""
    res: dict = {}
    if task in ("sequence-classification", "nli"):
        ref = [np.array(i["logits"]) for i in doc["items"]]
        res["delta_sim"] = max(float(np.abs(o.astype(np.float64) - g).max()) for o, g in zip(outs, ref))
        same = sum(int(np.argmax(o) == np.argmax(g)) for o, g in zip(outs, ref))
        res["decisions"], res["same"] = len(ref), same
    elif task == "token-classification":
        dev, same, total = 0.0, 0, 0
        for o, item in zip(outs, doc["items"]):
            g = gold.array(item["logits"])
            dev = max(dev, float(np.abs(o.astype(np.float64) - g).max()))
            same += int((o.argmax(axis=-1) == g.argmax(axis=-1)).sum())
            total += len(g)
        res["delta_sim"], res["decisions"], res["same"] = dev, total, same
    elif task == "reranking":
        logits = np.array([float(o[0]) for o in outs])
        res["delta_sim"] = float(np.abs(logits - np.array([i["logit"] for i in doc["items"]])).max())
        same = total = pairs = pairs_same = best_ok = best_n = 0
        for q in doc["queries"]:
            idx = [j for j, it in enumerate(doc["items"]) if it["query"] == q["query"]]
            mine, ref = logits[idx], np.array(q["scores"])
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    agree = int((mine[a] > mine[b]) == (ref[a] > ref[b]))
                    pairs += 1
                    pairs_same += agree
                    if abs(ref[a] - ref[b]) >= TIE:
                        total += 1
                        same += agree
            top = np.sort(ref)
            if top[-1] - top[-2] > TIE:
                best_n += 1
                best_ok += int(int(np.argmax(mine)) == int(q["best"]))
        res.update(decisions=total, same=same, all_pairs=pairs, all_pairs_same=pairs_same,
                   best_queries=best_n, best_same=best_ok)
    return res


def rel_ln(mdir: Path, spec: dict) -> np.ndarray:
    """LayerNorm(rel_embeddings) of a DeBERTa checkpoint in float64 like relProjection
    (src/convert/manifest.ts): two-pass variance, the rows of 2 * buckets, stored as f16."""
    from safetensors.numpy import load_file
    ck = load_file(str(mdir / "repo/model.safetensors"))
    pick = lambda end: next(v for k, v in ck.items() if k.endswith(end))  # noqa: E731
    rows = 2 * spec["attention"]["rel"]["buckets"]
    rel = pick("encoder.rel_embeddings.weight")[:rows].astype(np.float64)
    gamma = pick("encoder.LayerNorm.weight").astype(np.float64)
    beta = pick("encoder.LayerNorm.bias").astype(np.float64)
    # the operations of relLayerNorm in src/convert/manifest.ts: sequential sums (np.mean is pairwise),
    # the reciprocal of the root, then the scale and the shift (gate G2 compares the bytes)
    width = rel.shape[1]
    seq = lambda a: np.cumsum(a, axis=1)[:, -1:]  # noqa: E731
    mean = seq(rel) / width
    var = seq((rel - mean) ** 2) / width
    inv = 1 / np.sqrt(var + spec["block"]["norm"]["eps"])
    return R16((rel - mean) * inv * gamma + beta)


def positions_at_load(mdir: Path, spec: dict, T: dict) -> None:
    """Stage 3b (decision 6): pos_key / pos_query of every layer from the f16 LN(rel_embeddings) and
    the q8 key and query blocks of the fused qkv weight, as one matmul at load in the plan's storage
    type: pos = F(LN(rel) @ F(f32(q) * f32(s))^T + bias). Requires share_att_key (the converter's case)."""
    ln = rel_ln(mdir, spec)
    H = spec["hidden"]
    for l in range(spec["layers"]):
        p = f"layers.{l}."
        w, b = T[p + "qkv.weight"], T[p + "qkv.bias"]
        dec = S.r(w.deq()) if isinstance(w, Q8) else w
        T[p + "pos_query"] = S.r(ln @ dec[:H].T + b[:H])
        T[p + "pos_key"] = S.r(ln @ dec[H:2 * H].T + b[H:2 * H])


def simulate(model_id: str, act: str, args) -> dict:
    S.r = make_r(act)
    S.dense = make_dense(S.r)
    mdir = model_dir(model_id)
    manifest, T, src = load_q8(mdir, args)
    spec, head, task = manifest["spec"], manifest["head"], manifest["task"]
    if args.pos == "load" and spec["attention"]["kind"] == "deberta-relative":
        positions_at_load(mdir, spec, T)
    gold = F.Goldens(model_id, task)
    doc = gold.doc
    out = {"model": slug(model_id), "task": task, "family": spec["family"], "act": act, "clip": args.clip,
           "group": args.group, "scale_dtype": args.scale_dtype, "keep": args.keep, "pos": args.pos,
           "source": src, "items": len(doc["items"])}

    def run(item):
        ids, tt = np.array(item["input_ids"]), np.array(item["token_type_ids"])
        return S.head_forward(T, head, S.encoder(T, spec, ids, tt))

    if task == "embeddings":
        pooled_ref, final_ref = gold.array(doc["pooled"]), gold.array(doc["final"])
        cos_f, cos_p, dev = 1.0, 1.0, 0.0
        for i, item in enumerate(doc["items"]):
            pooled, final = run(item)
            final = final.astype(np.float64)
            cos_f = min(cos_f, F.cosine(final, final_ref[i]))
            cos_p = min(cos_p, F.cosine(pooled.astype(np.float64), pooled_ref[i]))
            dev = max(dev, float(np.abs(final - final_ref[i]).max()))
        out.update(delta_sim=dev, min_cosine_final=cos_f)
        if not head["steps"]:
            out["min_cosine_pooled"] = cos_p
        out["pass"] = cos_f >= args.min_cos
    else:
        out.update(decisions(task, gold, doc, [run(i) for i in doc["items"]]))
        out["agreement"] = out["same"] / out["decisions"]
        out["pass"] = out["agreement"] >= args.min_agree and out.get("best_same") == out.get("best_queries")
    q8 = [v for v in T.values() if isinstance(v, Q8)]
    out["q8_matrices"] = len(q8)
    out["q8_params"] = int(sum(v.q.size for v in q8))
    return out


def variant(args) -> str:
    v = "" if args.clip == "absmax" else f"-{args.clip}"
    if args.clip != "none":
        v += f"-g{args.group}" + ("-s16" if args.scale_dtype == "f16" else "-s32")
    if args.keep:
        v += "-keep" + re.sub(r"[^a-z0-9]+", "_", args.keep)
    if args.pos == "load":
        v += "-posload"
    return v


def dump_hashes(model_id: str) -> dict:
    """SHA-256 of the int8 bytes and of the f16 scale bytes per q8 matrix, default variant (group 32,
    f16 scales, absmax). No forward pass; gate G2 compares them with tools/r5_q8.ts --check."""
    mdir = model_dir(model_id)
    src = "f32" if (mdir / "f32/manifest.json").exists() else "f16"
    _, entries = F.load_raw(mdir / src, src)
    T: dict = {}
    for t, arr in entries:
        if Q8_NAMES.match(t["name"]):
            arr = arr.astype(f32)
            T[t["name"]] = np.concatenate([T[t["name"]], arr]) if t["name"] in T else arr
    matrices = {}
    for name, w in T.items():
        m = Q8(w, "absmax", 32, "f16")
        matrices[name] = {
            "q": hashlib.sha256(m.q.astype(np.int8).tobytes()).hexdigest(),
            "scales": hashlib.sha256(m.s.astype(np.float16).tobytes()).hexdigest(),
        }
    out = {"model": slug(model_id), "source": src, "matrices": matrices}
    spec = json.loads((mdir / "f16/manifest.json").read_text())["spec"]
    if spec["attention"]["kind"] == "deberta-relative":
        # R5 stage 3b: rel.ln is stored f16 in the q8 folder (tools/r5_q8.ts --check)
        out["relLn"] = hashlib.sha256(rel_ln(mdir, spec).astype(np.float16).tobytes()).hexdigest()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*")
    ap.add_argument("--bench", action="store_true", help="the six kbench models")
    ap.add_argument("--dump-hashes", action="store_true",
                    help="write bench/results/r5-int8-sim/hashes-<slug>.json (default variant), no forward pass")
    ap.add_argument("--act", choices=["f16", "f32", "both"], default="both")
    ap.add_argument("--clip", choices=["absmax", "mse", "none"], default="absmax",
                    help="none: no quantization, the f16 storage baseline")
    ap.add_argument("--group", type=int, default=32, help="k values per scale, 0: one scale per output channel")
    ap.add_argument("--scale-dtype", choices=["f32", "f16"], default="f16")
    ap.add_argument("--keep", help="regex of q8 matrices that stay f16")
    ap.add_argument("--pos", choices=["stored", "load"], default="stored",
                    help="DeBERTa pos_key/pos_query: stored f16 projections or computed at load (stage 3b)")
    ap.add_argument("--min-agree", type=float, default=0.995)
    ap.add_argument("--min-cos", type=float, default=0.999)
    args = ap.parse_args()
    ids = BENCH if args.bench else args.models
    acts = ["f16", "f32"] if args.act == "both" else [args.act]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.dump_hashes:
        for mid in ids:
            res = dump_hashes(mid)
            (OUT_DIR / f"hashes-{slug(mid)}.json").write_text(json.dumps(res, indent=1) + "\n")
            print(json.dumps({"model": res["model"], "source": res["source"], "matrices": len(res["matrices"])}),
                  flush=True)
        return
    for mid in ids:
        for act in acts:
            res = simulate(mid, act, args)
            (OUT_DIR / f"{slug(mid)}-{act}{variant(args)}.json").write_text(json.dumps(res, indent=1) + "\n")
            print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
