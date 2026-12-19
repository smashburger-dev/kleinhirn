"""R5 G13 (docs/R5_WORKORDER.md): how often does q8 give a different decision than fp32?

Two modes, both on the simulation of convert/k28_int8_sim.py (engine and simulation agree at
delta_run / delta_sim 0.99 to 1.03 in every G3 cell, so a decision the simulation flips is one the
engine flips):

--corpus: the six bench models on local text corpora against a numpy fp32 reference (f32 manifest,
  no rounding anywhere). Variants: f16 (today's WebGPU default), q8 with f16 activations, q8 with f32
  activations. Decisions: classifiers argmax per text; embeddings the nearest neighbour of every
  text among all others (cosine); the reranker the best of the next ten texts as passages, the query
  being a text. Texts: MASSIVE en-US plus banking77, emotion and AG News samples (English models),
  plus MASSIVE de-DE, fr-FR, es-ES, ja-JP for the multilingual reranker (at most 1,500 queries);
  at most 128 tokens.
--goldens: every list model with goldens, decisions against the fp32 golden as in k28_int8_sim.py,
  for f16 and q8.

Every flip is stored with the margin of the reference (top-1 minus top-2 logit, similarity or score),
so the summary can say how close the reference itself was. Output: bench/results/r5-flip/<mode>-<slug>.json,
summary with --summary: bench/results/r5-flip/summary.json and .md (rate, 1 in X, Clopper-Pearson 95 %).

--keep REGEX (corpus only): one more variant q8keep, q8 with the matrices matching REGEX in f16
  (convert/r5_mixed.py finds them); output bench/results/r5-flip/corpus-<slug>-keep<regex>.json.

Clear decisions: reference margin >= 0.1 logit (embeddings: cosine gap >= 0.01). Criterion (summary):
clear flips per 1,000 clear decisions <= 1.0; bench/results/r5-flip/criterion.json and .md.

Usage: .venv-k28/bin/python convert/r5_flip_rate.py --corpus [--limit n] [--keep REGEX] [model-id...]
       .venv-k28/bin/python convert/r5_flip_rate.py --goldens [model-id... | --all-available]
       .venv-k28/bin/python convert/r5_flip_rate.py --summary
"""
import argparse
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k28_f16_sim as S  # noqa: E402
import k28_forward as F  # noqa: E402
import k28_int8_sim as Q  # noqa: E402
from k28_common import ROOT, K28_DIR, model_dir, slug  # noqa: E402

OUT = ROOT / "bench/results/r5-flip"
TASKS = ROOT / "models/k9-data/tasks"
f32 = np.float32
RERANK_QUERIES = 1500
CLEAR_MARGIN = 0.1  # logits (classifiers, rerankers)
CLEAR_COSINE = 0.01  # cosine gap between the nearest neighbour and the next (embeddings)
IDENT = lambda x: np.asarray(x, dtype=f32)  # noqa: E731

VARIANTS = {  # name -> (activation rounding, quantization args)
    "f16": ("f16", SimpleNamespace(clip="none", group=32, scale_dtype="f16", keep=None)),
    "q8": ("f16", SimpleNamespace(clip="absmax", group=32, scale_dtype="f16", keep=None)),
    "q8f32": ("f32", SimpleNamespace(clip="absmax", group=32, scale_dtype="f16", keep=None)),
}


def load_ref(mdir: Path) -> tuple[dict, dict]:
    """fp32 reference: the f32 manifest without any rounding."""
    manifest, entries = F.load_raw(mdir / "f32", "f32")
    T: dict = {}
    for t, arr in entries:
        arr = arr.astype(f32)
        T[t["name"]] = np.concatenate([T[t["name"]], arr]) if t["name"] in T else arr
    if "words" in manifest:
        T["embeddings.word.weight"] = Q.load_words(mdir / "f32", manifest["words"])
    return manifest, T


def setup(act: str | None) -> None:
    """Activation rounding: None for the fp32 reference, 'f16' or 'f32' for the variants."""
    S.r = IDENT if act is None else Q.make_r(act)
    S.dense = Q.make_dense(S.r)


def forward(T, manifest, ids, tt):
    out = S.head_forward(T, manifest["head"], S.encoder(T, manifest["spec"], np.array(ids), np.array(tt)))
    if manifest["task"] == "embeddings":
        final = np.asarray(out[1], dtype=np.float64)
        return final / np.linalg.norm(final)
    return np.asarray(out, dtype=np.float64)


def texts_for(task: str, family: str, limit: int) -> list[str]:
    def read(name, key, n=None):
        rows = [json.loads(l) for l in (TASKS / name).read_text().splitlines() if l.strip()]
        return [r[key] for r in rows[:n]]
    texts = read("massive-en-US.jsonl", "utt") + read("banking77.jsonl", "text") + read("emotiondair.jsonl", "text") \
        + read("agnews.jsonl", "text")
    if family == "xlm-roberta":
        for lang in ("de-DE", "fr-FR", "es-ES", "ja-JP"):
            texts += read(f"massive-{lang}.jsonl", "utt")
    texts = list(dict.fromkeys(texts))
    return texts[:limit] if limit else texts


def encode(mdir: Path, texts: list[str], pairs: list[tuple[str, str]] | None = None):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(mdir / "f16/tokenizer.json"))
    tok.enable_truncation(128)
    tok.no_padding()
    encs = tok.encode_batch(pairs) if pairs else tok.encode_batch(texts)
    return [(e.ids, e.type_ids) for e in encs]


def margin(v: np.ndarray) -> float:
    s = np.sort(v)
    return float(s[-1] - s[-2])


def corpus(model_id: str, limit: int, keep: str | None = None) -> dict:
    mdir = model_dir(model_id)
    ref_mf, ref_T = load_ref(mdir)
    task, family = ref_mf["task"], ref_mf["spec"]["family"]
    texts = texts_for(task, family, limit)
    res = {"model": slug(model_id), "mode": "corpus", "task": task, "texts": len(texts), "variants": {}}
    if keep:
        res["keep"] = keep
    if task == "reranking":
        # query i, passages i+1 .. i+10 (wrapping): one decision per query (best passage), at most
        # RERANK_QUERIES queries (ten forwards each)
        pairs = [(texts[i], texts[(i + j) % len(texts)]) for i in range(min(len(texts), RERANK_QUERIES))
                 for j in range(1, 11)]
        inputs = encode(mdir, texts, pairs)
    else:
        inputs = encode(mdir, texts)

    def outputs(T, mf):
        return np.array([forward(T, mf, ids, tt) for ids, tt in inputs])

    setup(None)
    ref = outputs(ref_T, ref_mf)

    def decide(out):
        if task == "embeddings":
            sim = out @ out.T
            np.fill_diagonal(sim, -np.inf)
            return sim.argmax(axis=1), sim
        if task == "reranking":
            scores = out.reshape(-1, 10)
            return scores.argmax(axis=1), scores
        return out.argmax(axis=1), out

    ref_dec, ref_score = decide(ref)
    # reference margins, to put the flip margins in proportion; clear = margin at or above the threshold
    ref_margins = np.array([margin(ref_score[i]) for i in range(len(ref_dec))])
    clear = CLEAR_COSINE if task == "embeddings" else CLEAR_MARGIN
    variants = dict(VARIANTS)
    if keep:
        variants["q8keep"] = ("f16", SimpleNamespace(clip="absmax", group=32, scale_dtype="f16", keep=keep))
    for name, (act, qargs) in variants.items():
        setup(act)
        mf, T, _ = Q.load_q8(mdir, qargs)
        out = outputs(T, mf)
        dec, _ = decide(out)
        flips = [{"index": int(i), "refMargin": margin(ref_score[i])} for i in np.nonzero(dec != ref_dec)[0]]
        entry = {"decisions": int(len(ref_dec)), "flips": len(flips), "flipMargins": sorted(f["refMargin"] for f in flips),
                 "clearDecisions": int((ref_margins >= clear).sum()),
                 "clearFlips": sum(1 for f in flips if f["refMargin"] >= clear)}
        if task == "embeddings":
            cos = (out * ref).sum(axis=1)
            entry["minCosine"] = float(cos.min())
        else:
            entry["maxAbsDiff"] = float(np.abs(out - ref).max())
        res["variants"][name] = entry
        print(json.dumps({"model": res["model"], "variant": name, **{k: v for k, v in entry.items() if k != "flipMargins"}}),
              flush=True)
    res["refMarginQuantiles"] = {q: float(np.quantile(ref_margins, q)) for q in (0.001, 0.01, 0.05, 0.5)}
    return res


def goldens(model_id: str) -> dict:
    res = {"model": slug(model_id), "mode": "goldens", "variants": {}}
    for name, (act, qargs) in VARIANTS.items():
        if name == "q8f32":
            continue
        args = SimpleNamespace(**vars(qargs), pos="stored", min_agree=0.995, min_cos=0.999)
        r = Q.simulate(model_id, act, args)
        res["task"] = r["task"]
        res["variants"][name] = {k: r[k] for k in ("decisions", "same", "best_queries", "best_same", "all_pairs",
                                                   "all_pairs_same", "min_cosine_final", "delta_sim") if k in r}
        print(json.dumps({"model": res["model"], "variant": name, **res["variants"][name]}), flush=True)
    return res


def available() -> list[str]:
    ids = []
    for e in json.loads((ROOT / "data/k28/models.json").read_text())["models"]:
        d = K28_DIR / slug(e["id"])
        if ((d / "f32/manifest.json").exists() or (d / "f16/manifest.json").exists()) \
                and (ROOT / f"tests/golden/k28/{slug(e['id'])}").exists():
            ids.append(e["id"])
    return ids


def clopper_pearson(k: int, n: int) -> tuple[float, float]:
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def criterion_rows() -> list[dict]:
    """Corpus criterion per corpus file (keep files included) and variant. Files written before
    clearDecisions existed count clear flips from flipMargins and use all decisions as denominator."""
    rows = []
    for f in sorted(OUT.glob("corpus-*.json")):
        doc = json.loads(f.read_text())
        thr = CLEAR_COSINE if doc["task"] == "embeddings" else CLEAR_MARGIN
        for variant, v in doc["variants"].items():
            if "decisions" not in v:
                continue
            row = {"model": doc["model"], "variant": variant, "keep": doc.get("keep")}
            if "clearDecisions" in v:
                row.update(decisions=v["decisions"], clearDecisions=v["clearDecisions"], clearFlips=v["clearFlips"])
            else:
                cf = sum(1 for m in v["flipMargins"] if m >= thr)
                row.update(decisions=v["decisions"], clearDecisions=v["decisions"], clearFlips=cf,
                           denominator="decisions (old file)")
            cd = row["clearDecisions"]
            row["perThousand"] = 1000 * row["clearFlips"] / cd if cd else None
            row["pass"] = row["perThousand"] is not None and row["perThousand"] <= 1.0
            rows.append(row)
    return rows


def criterion_md(rows: list[dict]) -> list[str]:
    md = ["| Modell | Variante | keep | Entscheidungen | klar | klar gekippt | je 1.000 | Kriterium |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        pt = "-" if r["perThousand"] is None else f"{r['perThousand']:.2f}"
        verdict = "-" if r["perThousand"] is None else ("bestanden" if r["pass"] else "nicht bestanden")
        md.append(f"| {r['model']} | {r['variant']} | {r['keep'] or '-'} | {r['decisions']} | {r['clearDecisions']} | "
                  f"{r['clearFlips']} | {pt} | {verdict} |")
    if any("denominator" in r for r in rows):
        md.append("")
        md.append("Dateien ohne Spalte klar (vor R5-Mixed) nehmen alle Entscheidungen als Nenner.")
    return md


def summary() -> None:
    rows = []
    for mode in ("corpus", "goldens"):
        docs = [json.loads(f.read_text()) for f in sorted(OUT.glob(f"{mode}-*.json"))]
        # keep files (corpus --keep) stay out of the aggregate; they appear in the criterion table only
        docs = [d for d in docs if not d.get("keep")]
        for variant in VARIANTS:
            n = k = 0
            close = 0
            for doc in docs:
                v = doc["variants"].get(variant)
                if not v or "decisions" not in v:
                    continue
                n += v["decisions"]
                if mode == "corpus":
                    k += v["flips"]
                    close += sum(1 for m in v["flipMargins"] if m < 0.1)
                else:
                    k += v["decisions"] - v["same"]
            if not n:
                continue
            lo, hi = clopper_pearson(k, n)
            rows.append({"mode": mode, "variant": variant, "models": len(docs), "decisions": n, "flips": k,
                         "rate": k / n, "oneIn": (n / k) if k else None, "ci95": [lo, hi],
                         "oneInWorstCase": 1 / hi, **({"flipsWithRefMarginBelow0_1": close} if mode == "corpus" else {})})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")
    md = ["| Modus | Variante | Modelle | Entscheidungen | gekippt | 1 von | 95 %: mindestens 1 von | davon Referenz-Abstand < 0,1 |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['mode']} | {r['variant']} | {r['models']} | {r['decisions']} | {r['flips']} | "
                  f"{'-' if r['oneIn'] is None else round(r['oneIn'])} | {round(r['oneInWorstCase'])} | "
                  f"{r.get('flipsWithRefMarginBelow0_1', '')} |")
    crit = criterion_rows()
    (OUT / "criterion.json").write_text(json.dumps(crit, indent=1) + "\n")
    md += ["", *criterion_md(crit)]
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*")
    ap.add_argument("--corpus", action="store_true")
    ap.add_argument("--goldens", action="store_true")
    ap.add_argument("--all-available", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--keep", help="corpus only: regex of q8 matrices that stay f16 (variant q8keep)")
    args = ap.parse_args()
    if args.summary:
        summary()
        return
    if args.keep and not args.corpus:
        ap.error("--keep needs --corpus")
    OUT.mkdir(parents=True, exist_ok=True)
    ids = args.models or (available() if args.all_available else Q.BENCH)
    for mid in ids:
        if args.corpus:
            doc = corpus(mid, args.limit, args.keep)
        else:
            doc = goldens(mid)
        suffix = f"-keep{re.sub(r'[^a-z0-9]+', '_', args.keep)}" if args.keep else ""
        (OUT / f"{doc['mode']}-{slug(mid)}{suffix}.json").write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main()
