"""R3.2: signature coverage counted over TRUE-POSITIVE signatures only (no LLM, about a minute).

The R3.2 table counts coverage over all unique signatures of a run, including signatures that occur only in
Screener false positives (BGL chrono: 162 FP signatures, 1% of them also given to a TP). Here the selection is
unchanged (Uncertainty = top-k of u = 1 - margin over ALL explained sessions, k = int(B * n), so false positives
still use budget, as in deployment), but a selected session contributes its signature only if it is a true anomaly,
and the denominator is the number of unique TP signatures.

Statistics: rq3_gating_independent.evaluate() unchanged (1,000 Random draws with the same random_state values,
one-sided p, Holm over the six budgets, 1,000 bootstrap resamples).

Usage:   python pipelines/r32_tp_coverage.py
Outputs: results/rq3/gating_tp_coverage_<split>_<screener>_<DS>.json (one per run; reused on rerun = resume) and
         results/r32/r32_tp_coverage_<timestamp>.txt
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipelines"))

import rq3_gating_independent as gi  # noqa: E402

RESULTS = {"BGL": ROOT / "results", "HDFS": ROOT / "results_HDFS"}
CONFIGS = [("screener", "alllinlog"), ("screener", "tfidf_lr"), ("chrono", "alllinlog"), ("chrono", "tfidf_lr")]
LABEL = {"screener": "Random", "chrono": "Chrono", "alllinlog": "AllLinLog", "tfidf_lr": "TF-IDF+LR"}
SHOW = [0.1, 0.2, 0.5]


def labels(path):
    with open(path, encoding="utf-8") as f:
        return {r["session_id"]: int(r["label"]) for r in map(json.loads, f) if r}


def compute(ds, rdir, proto, scr, p):
    df = gi.load_run(ds)
    df["label"] = df["session_id"].map(labels(gi.RUNS[ds]))
    assert df["label"].notna().all()
    tp_sets = pd.Series([{s} if l == 1 else set() for s, l in zip(df["signature"], df["label"])], index=df.index)
    all_sets = df["signature"].map(lambda s: {s})
    tp = gi.evaluate(df, tp_sets, gi.BUDGETS, np.random.default_rng(gi.SEED), strategies=("Uncertainty",))
    allc = gi.evaluate(df, all_sets, gi.BUDGETS, np.random.default_rng(gi.SEED), strategies=("Uncertainty",))
    out = {"dataset": ds, "split": proto, "screener": scr, "run_dir": str(rdir.relative_to(ROOT)),
           "n_sessions": len(df), "n_fp": int((df["label"] == 0).sum()),
           "tp_signature_coverage": tp, "all_signature_coverage_recomputed": allc}
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    tmp.replace(p)
    return json.loads(p.read_text(encoding="utf-8"))["tp_signature_coverage"], out["all_signature_coverage_recomputed"]


def main():
    lines = ["R3.2 signature coverage over TRUE-POSITIVE signatures only (selection over all explained sessions;",
             "a selected false positive uses budget but adds no signature). Uncertainty / Random mean of 1,000 draws;",
             "* Holm-corrected p < 0.05 (rq3_gating_independent.evaluate, unchanged).", "",
             f"{'Dataset Split / Screener':28s} {'TP sigs':>7s} {'all sigs':>8s} | "
             + " | ".join(f"B={b} U/Rand (all-sig U/Rand)" for b in SHOW), "-" * 128]
    for ds in ("BGL", "HDFS"):
        for proto, scr in CONFIGS:
            rdir = RESULTS[ds] / "round3_runs" / f"{ds}_{proto}_{scr}_full"
            p = ROOT / "results" / "rq3" / f"gating_tp_coverage_{proto}_{scr}_{ds}.json"
            if p.exists():  # resume: a finished run is never recomputed
                out = json.loads(p.read_text(encoding="utf-8"))
                tp, allc = out["tp_signature_coverage"], out["all_signature_coverage_recomputed"]
                print(f"[RESUME] {p.name}", flush=True)
            else:
                gi.RUNS[ds], gi.BM25[ds] = rdir / "explanations.jsonl", rdir / "bm25_scores.json"
                tp, allc = compute(ds, rdir, proto, scr, p)
            cells = []
            for b in SHOW:
                t = next(r for r in tp if abs(r["budget"] - b) < 1e-9)
                a = next(r for r in allc if abs(r["budget"] - b) < 1e-9)
                star = "*" if t["Uncertainty"]["p_holm"] < 0.05 else " "
                cells.append(f"{t['Uncertainty']['coverage']:.3f}/{t['random_mean']:.3f}{star} "
                             f"({a['Uncertainty']['coverage']:.3f}/{a['random_mean']:.3f})")
            lines.append(f"{ds:5s} {LABEL[proto]:7s}/ {LABEL[scr]:13s} {tp[0]['n_labels']:7d} "
                         f"{allc[0]['n_labels']:8d} | " + " | ".join(cells))
            print(lines[-1], flush=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    txt = ROOT / "results" / "r32" / f"r32_tp_coverage_{ts}.txt"
    txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:5]))
    print(f"[OK] {txt.relative_to(ROOT)}; per-run JSON results/rq3/gating_tp_coverage_<split>_<screener>_<DS>.json")


if __name__ == "__main__":
    main()
