"""R3.2 supplementary offline checks on the eight complete-system runs (no LLM, no index build, seconds).

Part A, retrieval under each split (Table 15 definitions, rq2_retrieval_checks.phase0):
  Context Precision@4 over E1-E4, evidence utilization, VPR; BM25 novelty score bm25_max of the query session
  against its own split's train corpus (median and quartiles; higher = more similar train evidence);
  share of explanations whose signature equals a signature-card name of the run's own split;
  insufficient_evidence rate.
Part B, false positives (Screener-flagged normal sessions) and the gating score u = 1 - margin:
  TP/FP among explained sessions; FP verification pass rate, insufficient_evidence rate and prediction field;
  top FP signatures and the share of FPs whose signature also occurs among the run's TPs;
  u ties (distinct values, largest tie group, u == 0) and whether the top-k boundary falls inside a tie group;
  FP share of the Uncertainty selection (alpha = 1, same nlargest rule as rq3_gating_simulation.py) at B = 0.1/0.2/0.5.

Usage:   python pipelines/r32_supplementary_checks.py
Outputs: results/r32/r32_supplementary_checks_<timestamp>.{txt,json}
"""

import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipelines"))

from rq2_retrieval_checks import phase0  # noqa: E402
from rq3_gating_simulation import load_run  # noqa: E402
from src.normalizer import get_normalizer  # noqa: E402

RESULTS = {"BGL": ROOT / "results", "HDFS": ROOT / "results_HDFS"}
CONFIGS = [("screener", "alllinlog"), ("screener", "tfidf_lr"), ("chrono", "alllinlog"), ("chrono", "tfidf_lr")]
LABEL = {"screener": "Random", "chrono": "Chrono", "alllinlog": "AllLinLog", "tfidf_lr": "TF-IDF+LR"}
BUDGETS = [0.1, 0.2, 0.5]
OUT_DIR = ROOT / "results" / "r32"


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def card_names(ds, proto):
    cards = json.loads((ROOT / "patterns" / f"{proto}_split" / f"{ds.lower()}_patterns.json").read_text(encoding="utf-8"))
    norm = get_normalizer(ds)
    names = {c["name"] for c in cards.values()}
    return names | {norm.normalize_signature(n) for n in names}


def quart(x):
    q = np.percentile(x, [25, 50, 75])
    return {"p25": float(q[0]), "median": float(q[1]), "p75": float(q[2])}


def check_run(ds, proto, scr):
    rdir = RESULTS[ds] / "round3_runs" / f"{ds}_{proto}_{scr}_full"
    rows = read_jsonl(rdir / "explanations.jsonl")
    df = load_run(rdir / "explanations.jsonl", rdir / "bm25_scores.json")
    assert len(df) == len(rows) and (df["bm25_max"] > 0).all(), f"{rdir}: novelty scores incomplete"

    # Part A
    p0 = phase0(rows)
    cards = card_names(ds, proto)
    sigs = [r.get("normalized_signature", "UNKNOWN") for r in rows]
    part_a = {**p0, "bm25_max": quart(df["bm25_max"].to_numpy()),
              "signature_in_card_vocabulary": float(np.mean([s in cards for s in sigs])),
              "insufficient_evidence_rate": float(df["insufficient_evidence"].mean())}

    # Part B
    fp = df[df["label"] == 0]
    tp = df[df["label"] == 1]
    fp_rows = [r for r in rows if r["label"] == 0]
    tp_sigs = set(tp["normalized_signature"])
    fp_info = {"n_explained": len(df), "tp": len(tp), "fp": len(fp), "fp_share": len(fp) / len(df)}
    if len(fp):
        fp_info.update({
            "fp_vpr": float(fp["verification_passed"].mean()),
            "fp_insufficient_evidence_rate": float(fp["insufficient_evidence"].mean()),
            "fp_prediction_field": dict(Counter(r["explanation"].get("prediction") for r in fp_rows)),
            "fp_unique_signatures": int(fp["normalized_signature"].nunique()),
            "fp_signature_also_in_tp": float(fp["normalized_signature"].isin(tp_sigs).mean()),
            "fp_top_signatures": fp["normalized_signature"].value_counts().head(5).to_dict(),
            "fp_u_median": float(fp["u"].median()), "tp_u_median": float(tp["u"].median()),
        })
    u = df["u"]
    vc = u.value_counts()
    ties = {"distinct_u": int(u.nunique()), "largest_tie_group": int(vc.iloc[0]),
            "largest_tie_value": float(vc.index[0]), "u_exactly_0": int((u == 0).sum())}
    sel = []
    for b in BUDGETS:
        k = max(1, int(b * len(df)))
        s = df.nlargest(k, "u")
        kth = s["u"].iloc[-1]
        tied_total = int((u == kth).sum())
        tied_in = int((s["u"] == kth).sum())
        sel.append({"budget": b, "k": k, "fp_in_selection": int((s["label"] == 0).sum()),
                    "fp_share_selection": float((s["label"] == 0).mean()),
                    "boundary_u": float(kth), "boundary_tie_group": tied_total,
                    "boundary_tie_selected": tied_in,
                    "selection_depends_on_order": tied_total > tied_in})
    return {"dataset": ds, "split": proto, "screener": scr, "run_dir": str(rdir.relative_to(ROOT)),
            "retrieval": part_a, "false_positives": fp_info, "u_ties": ties, "uncertainty_selection": sel}


def fmt(res):
    L = ["R3.2 supplementary checks (offline; no LLM). Runs: results*/round3_runs/<DS>_<split>_<screener>_full.",
         "", "Part A. Retrieval under each split (CP@4 and utilization as Table 15; bm25_max = BM25 score of the",
         "best train-corpus match of the query session, the novelty input; card vocab = signature equals a card name)",
         "", f"{'Dataset Split / Screener':28s} {'n':>5s} {'CP@4':>6s} {'util':>6s} {'VPR':>7s} "
         f"{'bm25_max p25/med/p75':>24s} {'card vocab':>10s} {'insuff':>7s}", "-" * 104]
    for r in res:
        a = r["retrieval"]
        q = a["bm25_max"]
        L.append(f"{r['dataset']:5s} {LABEL[r['split']]:7s}/ {LABEL[r['screener']]:13s} {a['n_sessions']:5d} "
                 f"{a['context_precision_at_4_mean']:6.3f} {a['evidence_utilization']:6.3f} "
                 f"{a['verification_pass_rate']:7.1%} {q['p25']:8.1f}/{q['median']:7.1f}/{q['p75']:7.1f} "
                 f"{a['signature_in_card_vocabulary']:10.1%} {a['insufficient_evidence_rate']:7.1%}")
    L += ["", "Part B. False positives among explained sessions, and the gating score u = 1 - margin", ""]
    for r in res:
        f, t = r["false_positives"], r["u_ties"]
        L.append(f"{r['dataset']} {LABEL[r['split']]} / {LABEL[r['screener']]}: explained {f['n_explained']:,}, "
                 f"TP {f['tp']:,}, FP {f['fp']:,} ({f['fp_share']:.1%})")
        if f["fp"]:
            L.append(f"  FP: VPR {f['fp_vpr']:.1%}; insufficient_evidence {f['fp_insufficient_evidence_rate']:.1%}; "
                     f"prediction field {f['fp_prediction_field']}; {f['fp_unique_signatures']} signatures, "
                     f"{f['fp_signature_also_in_tp']:.1%} of FPs carry a signature also given to a TP")
            L.append(f"  FP top signatures: {f['fp_top_signatures']}")
            L.append(f"  median u: FP {f['fp_u_median']:.3g}, TP {f['tp_u_median']:.3g}")
        L.append(f"  u ties: {t['distinct_u']:,} distinct values; largest tie group {t['largest_tie_group']:,} "
                 f"(u = {t['largest_tie_value']:.3g}); u exactly 0: {t['u_exactly_0']:,}")
        for s in r["uncertainty_selection"]:
            dep = "YES" if s["selection_depends_on_order"] else "no"
            L.append(f"  B={s['budget']}: k={s['k']:,}, FP in Uncertainty selection {s['fp_in_selection']:,} "
                     f"({s['fp_share_selection']:.1%}); boundary u {s['boundary_u']:.3g}, tie group "
                     f"{s['boundary_tie_group']:,} ({s['boundary_tie_selected']:,} selected); order-dependent {dep}")
        L.append("")
    return "\n".join(L)


def main():
    res = [check_run(ds, p, s) for ds in ("BGL", "HDFS") for p, s in CONFIGS]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    txt = fmt(res)
    (OUT_DIR / f"r32_supplementary_checks_{ts}.json").write_text(json.dumps(res, indent=2, default=str),
                                                                encoding="utf-8")
    (OUT_DIR / f"r32_supplementary_checks_{ts}.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    print(f"[OK] results/r32/r32_supplementary_checks_{ts}.{{txt,json}}")


if __name__ == "__main__":
    main()
