"""R5 mixed precision for the multilingual reranker (docs/R5_HILLCLIMB.md, steps M1 to M3).

mMiniLM fails the corpus criterion as plain q8 (convert/r5_flip_rate.py --summary). This script finds the
q8 matrices whose int8 rounding moves the scores most and keeps the smallest set of them in f16 that
passes the criterion on a calibration corpus outside the G13 corpus.

--sensitivity (M1): baseline (q8 everywhere), all-f16, and one variant per q8 matrix with that matrix in
  f16, on the first --queries queries (default 300). Output <out>/<slug>-sensitivity.json: rows by rmsDiff,
  rank = matrix names by rmsDiff gain against the baseline, largest first. --jobs N spreads the variants
  over N spawned processes, each loading the model itself.
--greedy (M2): adds the names in rank order, evaluates each cumulative set on --queries queries (default
  1500), stops at the first set with clear flips per 1,000 clear decisions <= 1.0, then tries to drop each
  kept name once in reverse rank order. Output <out>/<slug>-greedy.json with every evaluated set.
--validate REGEX (M3): prints the G13 and G1/G3 commands for the chosen set. Runs nothing.

Calibration corpus: the utt field of models/k9-data/tasks/massive-{it-IT,pt-PT,nl-NL,pl-PL}.jsonl,
deduplicated in that order. Pairs as in r5_flip_rate.corpus(): query i, passages i+1 .. i+10 (wrapping).
Reference: fp32 (f32 manifest). Variants: q8 from Q.load_q8 (absmax, group 32, f16 scales), every
matrix of the set taken from the f16 rounding of the same tensor, f16 activations.
OMP and BLAS threads are set to 1 before numpy loads, so a score does not depend on --jobs.

Usage: .venv-k28/bin/python convert/r5_mixed.py --sensitivity [--queries n] [--jobs n] [--out dir]
       .venv-k28/bin/python convert/r5_mixed.py --greedy [--queries n] [--out dir]
       .venv-k28/bin/python convert/r5_mixed.py --validate REGEX
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import re  # noqa: E402
import shlex  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k28_int8_sim as Q  # noqa: E402
import r5_flip_rate as R  # noqa: E402
from k28_common import ROOT, model_dir, slug  # noqa: E402

MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
CALIB = ROOT / "models/k9-data/tasks"
CALIB_FILES = ["massive-it-IT.jsonl", "massive-pt-PT.jsonl", "massive-nl-NL.jsonl", "massive-pl-PL.jsonl"]
OUT = ROOT / "bench/results/r5-mixed"
CLEAR = R.CLEAR_MARGIN  # logits; reranking decisions with a reference margin below this are no decision
PASS = 1.0  # clear flips per 1,000 clear decisions
GROUP = 32
STATE: dict = {}


def calib_texts() -> list[str]:
    texts = []
    for name in CALIB_FILES:
        texts += [json.loads(line)["utt"] for line in (CALIB / name).read_text().splitlines() if line.strip()]
    return list(dict.fromkeys(texts))


def reference(mdir: Path, queries: int):
    """fp32 scores of the first `queries` queries: inputs, scores (pairs, 1), best passage, reference margin."""
    ref_mf, ref_T = R.load_ref(mdir)
    assert ref_mf["task"] == "reranking", f"{mdir.name}: task {ref_mf['task']}"
    texts = calib_texts()
    n = min(len(texts), queries)
    pairs = [(texts[i], texts[(i + j) % len(texts)]) for i in range(n) for j in range(1, 11)]
    inputs = R.encode(mdir, texts, pairs)
    R.setup(None)
    ref = np.array([R.forward(ref_T, ref_mf, ids, tt) for ids, tt in inputs])
    scores = ref.reshape(-1, 10)
    top = np.sort(scores, axis=1)
    return inputs, ref, scores.argmax(axis=1), top[:, -1] - top[:, -2]


def set_state(model_id: str, inputs, ref, ref_dec, ref_margin) -> None:
    """Loads the q8 tensors once (Tq) and the f16 rounding of the same tensors (Tf); keep sets swap names."""
    mdir = model_dir(model_id)
    mf, Tq, _ = Q.load_q8(mdir, R.VARIANTS["q8"][1])
    _, Tf, _ = Q.load_q8(mdir, R.VARIANTS["f16"][1])
    names = [n for n, v in Tq.items() if isinstance(v, Q.Q8)]
    STATE.update(mf=mf, Tq=Tq, Tf=Tf, names=names, inputs=inputs, ref=ref, ref_dec=ref_dec, ref_margin=ref_margin)


def metrics(out: np.ndarray, ref: np.ndarray, ref_dec: np.ndarray, ref_margin: np.ndarray) -> dict:
    flip = out.reshape(-1, 10).argmax(axis=1) != ref_dec
    clear = ref_margin >= CLEAR
    cd, cf = int(clear.sum()), int((flip & clear).sum())
    diff = out - ref
    return {"decisions": int(len(ref_dec)), "flips": int(flip.sum()), "clearDecisions": cd, "clearFlips": cf,
            "perThousand": 1000 * cf / cd if cd else None,
            "maxAbsDiff": float(np.abs(diff).max()), "rmsDiff": float(np.sqrt((diff ** 2).mean()))}


def evaluate(keep: tuple[str, ...]) -> dict:
    s = STATE
    R.setup("f16")  # f16 activations, the same as the f16 variant
    T = {**s["Tq"], **{n: s["Tf"][n] for n in keep}}
    t0 = time.perf_counter()
    out = np.array([R.forward(T, s["mf"], ids, tt) for ids, tt in s["inputs"]])
    m = metrics(out, s["ref"], s["ref_dec"], s["ref_margin"])
    m["seconds"] = round(time.perf_counter() - t0, 2)
    return m


def passes(m: dict) -> bool:
    return m["perThousand"] is not None and m["perThousand"] <= PASS


def _worker_init(model_id: str, inputs, ref, ref_dec, ref_margin) -> None:
    set_state(model_id, inputs, ref, ref_dec, ref_margin)


def _worker_eval(keep: tuple[str, ...]):
    return keep, evaluate(keep)


def run_keeps(model_id: str, ctx: tuple, keeps: list[tuple[str, ...]], jobs: int):
    """Yields (keep, metrics) in order. The state of the parent is used for jobs 1."""
    if jobs <= 1:
        for keep in keeps:
            yield keep, evaluate(keep)
        return
    with multiprocessing.get_context("spawn").Pool(jobs, initializer=_worker_init, initargs=(model_id, *ctx)) as pool:
        yield from pool.imap(_worker_eval, keeps)


def sensitivity(model_id: str, queries: int, jobs: int, out_dir: Path) -> None:
    ctx = reference(model_dir(model_id), queries)
    set_state(model_id, *ctx)
    names = STATE["names"]
    keeps = [(), tuple(names)] + [(n,) for n in names]  # baseline, all-f16, one matrix each
    rows = []
    for i, (keep, m) in enumerate(run_keeps(model_id, ctx, keeps, jobs)):
        kind = "baseline" if i == 0 else "all-f16" if i == 1 else "matrix"
        row = {"kind": kind, "name": names[i - 2] if kind == "matrix" else None, "keep": list(keep), **m}
        print(json.dumps(row), flush=True)
        rows.append(row)
    base = rows[0]["rmsDiff"]
    for r in rows:
        r["gain"] = base - r["rmsDiff"] if r["kind"] == "matrix" else None
    rank = [r["name"] for r in sorted((r for r in rows if r["kind"] == "matrix"), key=lambda r: -r["gain"])]
    rows.sort(key=lambda r: r["rmsDiff"])
    doc = {"model": slug(model_id), "queries": queries, "clearMargin": CLEAR, "q8Matrices": len(names),
           "rows": rows, "rank": rank}
    (out_dir / f"{slug(model_id)}-sensitivity.json").write_text(json.dumps(doc, indent=1) + "\n")


def f16_bytes_added(name: str, shape: tuple[int, int]) -> int:
    """f16 bytes of the matrix minus the q8 bytes it replaces (int8 values plus f16 scales per group)."""
    N, K = shape
    return N * K * 2 - (N * K + 2 * N * -(-K // GROUP))


def greedy(model_id: str, queries: int, out_dir: Path, jobs: int = 1) -> None:
    """Prefixes of the sensitivity rank (empty first) until one passes; with --jobs n the prefixes run
    n at a time and the first passing one in rank order wins (the same set as one by one). Then the
    pruning: every single removal of the found set is tried (in parallel), and the removals that pass
    alone are confirmed one by one in reverse rank order."""
    sens = json.loads((out_dir / f"{slug(model_id)}-sensitivity.json").read_text())
    ctx = reference(model_dir(model_id), queries)
    set_state(model_id, *ctx)
    names = STATE["names"]
    assert set(sens["rank"]) <= set(names), "rank names differ from the q8 matrices of the model"
    evaluated: list[dict] = []

    def run_all(keeps: list[list[str]]) -> list[bool]:
        res = []
        for keep, m in run_keeps(model_id, ctx, [tuple(k) for k in keeps], jobs):
            row = {"keep": list(keep), **m}
            evaluated.append(row)
            print(json.dumps(row), flush=True)
            res.append(passes(m))
        return res

    rank = sens["rank"]
    prefixes = [rank[:i] for i in range(len(rank) + 1)]
    kept: list[str] = []
    passed = False
    for b in range(0, len(prefixes), max(1, jobs)):
        batch = prefixes[b:b + max(1, jobs)]
        ok = run_all(batch)
        if any(ok):
            kept, passed = list(batch[ok.index(True)]), True
            break
    if passed and kept:
        found = list(kept)
        alone = run_all([[k for k in found if k != n] for n in reversed(found)])
        for n, ok in zip(reversed(found), alone):
            if not ok:
                continue
            trial = [k for k in kept if k != n]
            # the first accepted removal was evaluated above; later ones need a run of their own
            if kept == found or run_all([trial])[0]:
                kept = trial
    final = list(kept)
    regex = "^(" + "|".join(re.escape(n) for n in final) + ")$" if final else None
    doc = {"model": slug(model_id), "queries": queries, "passed": passed, "final": final, "regex": regex,
           "keptMatrices": len(final), "q8Matrices": len(names), "keptShare": len(final) / len(names),
           "f16BytesAdded": sum(f16_bytes_added(n, STATE["Tq"][n].shape) for n in final),
           "metrics": next(r for r in reversed(evaluated) if r["keep"] == final), "evaluated": evaluated}
    (out_dir / f"{slug(model_id)}-greedy.json").write_text(json.dumps(doc, indent=1) + "\n")


def validate(regex: str, model_id: str = MODEL) -> None:
    q = shlex.quote(regex)
    print(f".venv-k28/bin/python convert/r5_flip_rate.py --corpus --keep {q} {model_id}")
    print(f".venv-k28/bin/python convert/k28_int8_sim.py --keep {q} --act both {model_id}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--validate", metavar="REGEX")
    ap.add_argument("--queries", type=int, help="queries of the calibration corpus (default 300, greedy 1500)")
    ap.add_argument("--jobs", type=int, default=1, help="spawned worker processes (sensitivity variants, greedy prefixes)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()
    if args.validate is not None:
        validate(args.validate, args.model)
        return
    if args.sensitivity == args.greedy:
        ap.error("choose one of --sensitivity, --greedy, --validate REGEX")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.sensitivity:
        sensitivity(args.model, args.queries or 300, args.jobs, args.out)
    else:
        greedy(args.model, args.queries or 1500, args.out, args.jobs)


if __name__ == "__main__":
    main()
