"""RQ3 gating simulation (paper Table 20, Fig. 14, Sections 4.6.1-4.6.2). No LLM.

Script form of notebooks/12_rq3_cost_quality_gating.ipynb (cells 5, 12-14, 19-20), with the same definitions:
  u = 1 - margin; n = 1 - bm25_max / max(bm25_max); Combined = 0.5 u + 0.5 n (Table 20);
  K = max(1, int(B * N)); score strategies select with pandas nlargest; Random = mean over seeds 0-9
  (df.sample(random_state=seed)); Upper Bound = one session per signature, rarest first (reference only).
  Alpha sweep: alpha in 0.0..1.0 (step 0.1) at B in {0.1, 0.2, 0.5} with K = max(1, round(B * N)).
  Alpha is fixed at 1 in advance for the production gate (Round 3 decision 4); the sweep is a sensitivity analysis.
Also reports the signal diagnostics of Section 4.6.1 (mean and coefficient of variation of u and n).

The output has the format of inputs/rq3/rq3_gating_simulation_results.json, so pipelines/rq3_cost_quality_gating.py
can render Table 20 and Fig. 14 from it (--sim-file). The legacy protocol reproduces that frozen file.

Usage:
  python pipelines/rq3_gating_simulation.py                     # legacy (check against inputs/rq3)
  python pipelines/rq3_gating_simulation.py --split-protocol screener \
      --run-dir-bgl results/round3_runs/BGL_screener_alllinlog_full \
      --run-dir-hdfs results_HDFS/round3_runs/HDFS_screener_alllinlog_full
Outputs: results/rq3/rq3_gating_simulation_results_<protocol or --out-tag>.json
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))
from split_artifacts import add_split_args, artifacts, require, run_dir_for  # noqa: E402

OUT_DIR = ROOT / "results" / "rq3"
FROZEN = ROOT / "inputs" / "rq3" / "rq3_gating_simulation_results.json"
BUDGETS = [0.10, 0.20, 0.30, 0.50, 0.75, 1.00]
ALPHA = 0.5
RANDOM_SEEDS = list(range(10))
STRATEGIES = ["Upper Bound", "Uncertainty", "Novelty", "Combined", "Random"]


def load_run(jsonl_path, bm25_path):
    recs = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            sc, mt, ex = r["screener"], r["metrics"], r["explanation"]
            claims = ex.get("claims", [])
            external = {k for k in r.get("evidence_id_mapping", {}) if k != "E0"}
            n = len(claims)
            gb = sum(1 for c in claims if set(c.get("evidence_ids", [])) & external) / n if n else 0.0
            faith = sum(1 for c in claims if c.get("evidence_ids") and c.get("evidence_spans")) / n if n else 0.0
            recs.append({"session_id": r["session_id"], "label": r["label"],
                         "normalized_signature": r.get("normalized_signature", "UNKNOWN"),
                         "margin": sc["margin"], "total_tokens": mt["total_tokens"],
                         "latency_ms": mt["latency_ms"], "n_claims": n, "grounding_breadth": gb,
                         "faithfulness": faith, "verification_passed": r.get("verification_passed", True),
                         "insufficient_evidence": ex.get("insufficient_evidence", False)})
    df = pd.DataFrame(recs)
    bm = json.load(open(bm25_path, encoding="utf-8"))
    df["bm25_max"] = df["session_id"].map(bm).fillna(0.0)
    df["u"] = 1.0 - df["margin"]
    gmax = df["bm25_max"].max()
    df["n"] = 1.0 - df["bm25_max"] / gmax if gmax > 0 else 1.0
    return df


def upper_bound(df, k):
    selected = []
    for sig in df["normalized_signature"].value_counts(ascending=True).index:
        if len(selected) >= k:
            break
        selected.append(df.index[df["normalized_signature"] == sig][0])
    if len(selected) < k:
        selected.extend(df.drop(index=selected).index[:k - len(selected)].tolist())
    return df.loc[selected[:k]]


def evaluate(sel, df):
    total = df["normalized_signature"].nunique()
    return {"n_selected": len(sel), "n_total": len(df), "unique_sigs": sel["normalized_signature"].nunique(),
            "total_unique_sigs": total, "coverage": sel["normalized_signature"].nunique() / total,
            "missing_sigs": set(df["normalized_signature"].unique()) - set(sel["normalized_signature"].unique()),
            "total_tokens": int(sel["total_tokens"].sum()), "total_tokens_full": int(df["total_tokens"].sum()),
            "token_savings": 1.0 - sel["total_tokens"].sum() / df["total_tokens"].sum(),
            "avg_tokens": sel["total_tokens"].mean(), "total_latency_ms": sel["latency_ms"].sum(),
            "avg_latency_ms": sel["latency_ms"].mean(), "p95_latency_ms": sel["latency_ms"].quantile(0.95),
            "vpr": sel["verification_passed"].mean(), "avg_claims": sel["n_claims"].mean(),
            "faithfulness": sel["faithfulness"].mean(), "grounding_breadth": sel["grounding_breadth"].mean(),
            "insufficient_evidence_rate": sel["insufficient_evidence"].mean()}


def simulate(df, ds):
    df = df.copy()
    df["combined"] = ALPHA * df["u"] + (1 - ALPHA) * df["n"]
    out = []
    for b in BUDGETS:
        k = max(1, int(b * len(df)))
        for name in ["Random", "Uncertainty", "Novelty", "Combined", "Upper Bound"]:
            if name == "Random":
                runs = [evaluate(df.sample(n=k, random_state=s), df) for s in RANDOM_SEEDS]
                res = {}
                for key, v0 in runs[0].items():
                    if key != "missing_sigs" and isinstance(v0, (int, float, np.integer, np.floating)):
                        vals = [r[key] for r in runs]
                        res[key] = np.mean(vals)
                        if key == "coverage":
                            res.update(coverage_std=np.std(vals), coverage_min=np.min(vals),
                                       coverage_max=np.max(vals))
                    else:
                        res[key] = v0
            elif name == "Upper Bound":
                res = evaluate(upper_bound(df, k), df)
            else:
                res = evaluate(df.nlargest(k, {"Uncertainty": "u", "Novelty": "n", "Combined": "combined"}[name]), df)
            out.append({**res, "strategy": name, "budget": b, "dataset": ds})
    return out


def alpha_sweep(dfs):
    out = []
    for b in [0.10, 0.20, 0.50]:
        for ds, df in dfs.items():
            k = max(1, int(round(b * len(df))))
            sigs = df["normalized_signature"].nunique()
            for a in np.arange(0.0, 1.05, 0.1):
                sel = df.loc[(a * df["u"] + (1 - a) * df["n"]).nlargest(k).index]
                out.append({"dataset": ds, "budget": b, "alpha": round(a, 2),
                            "coverage": sel["normalized_signature"].nunique() / sigs,
                            "avg_tokens": sel["total_tokens"].mean(),
                            "grounding_breadth": sel["grounding_breadth"].mean()})
    return out


def diagnostics(df):
    return {"u_mean": df["u"].mean(), "u_cv": df["u"].std() / df["u"].mean() if df["u"].mean() > 0 else None,
            "n_mean": df["n"].mean(), "n_cv": df["n"].std() / df["n"].mean() if df["n"].mean() > 0 else None,
            "u_below_1e-6": float((df["u"] < 1e-6).mean()), "u_below_1e-4": float((df["u"] < 1e-4).mean()),
            "bm25_zero": int((df["bm25_max"] == 0).sum()), "n_sessions": len(df)}


def compare_frozen(out):
    ref = json.load(open(FROZEN, encoding="utf-8"))
    worst = 0.0
    for part in ("simulation_results", "alpha_sensitivity"):
        key = (lambda r: (r["dataset"], r.get("strategy"), round(r["budget"], 2), r.get("alpha")))
        new = {key(r): r for r in out[part]}
        for r in ref[part]:
            n = new[key(r)]
            for f, v in r.items():
                if isinstance(v, float) and np.isnan(v) and f not in n:
                    continue  # DataFrame export fills keys of other strategies with NaN
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    worst = max(worst, abs(float(n[f]) - float(v)))
                elif f == "missing_sigs":
                    if str(n[f]) != v and eval(v) != n[f]:  # frozen file stores the set as its str()
                        worst = float("inf")
    return worst


def main():
    ap = argparse.ArgumentParser(description="RQ3 gating simulation (notebook 12 as a script)")
    add_split_args(ap)
    ap.add_argument("--out-tag", default=None,
                    help="output file suffix (default: the split protocol); T8 runs use e.g. chrono_tfidf_lr")
    args = ap.parse_args()
    dfs, sources = {}, {}
    for ds in ("BGL", "HDFS"):
        art = artifacts(ds, args.split_protocol, run_dir_for(args, ds))
        sources[ds] = str(require(art, "full_run", ds))
        dfs[ds] = load_run(sources[ds], require(art, "bm25_scores", ds))
    out = {"timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
           "research_question": "RQ3: Cost-Quality Trade-off Under Confidence-Based Gating",
           "revision_note": "Generated by pipelines/rq3_gating_simulation.py (script form of notebook 12).",
           "split_protocol": args.split_protocol, "data_sources": sources, "budgets": BUDGETS,
           "strategies": STRATEGIES, "deployable_strategies": ["Random", "Uncertainty", "Novelty", "Combined"],
           "privileged_strategies": ["Upper Bound"],
           "simulation_results": simulate(dfs["BGL"], "BGL") + simulate(dfs["HDFS"], "HDFS"),
           "alpha_sensitivity": alpha_sweep(dfs),
           "diagnostics": {ds: diagnostics(df) for ds, df in dfs.items()}}

    for ds in ("BGL", "HDFS"):
        d = out["diagnostics"][ds]
        print(f"[{ds}] N={d['n_sessions']:,}; u mean {d['u_mean']:.4g} CV {d['u_cv']:.2f}; "
              f"n mean {d['n_mean']:.4g} CV {d['n_cv']:.2f}; u<1e-6 {d['u_below_1e-6']:.1%}, "
              f"u<1e-4 {d['u_below_1e-4']:.1%}; zero BM25 {d['bm25_zero']}")
        for b in (0.10, 0.20, 0.50):
            sub = [r for r in out["alpha_sensitivity"] if r["dataset"] == ds and r["budget"] == b]
            best = max(sub, key=lambda r: (r["coverage"], r["alpha"]))
            print(f"   alpha sweep B={b:.2f}: best alpha {best['alpha']:.1f} (coverage {best['coverage']:.3f}); "
                  f"alpha=1 {next(r['coverage'] for r in sub if r['alpha'] == 1.0):.3f}")
    if args.split_protocol == "legacy":
        worst = compare_frozen(out)
        ok = worst < 1e-9
        print(f"[{'OK' if ok else 'FAIL'}] legacy reproduces {FROZEN.relative_to(ROOT)}: max |diff| = {worst:.3g}")
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"rq3_gating_simulation_results_{args.out_tag or args.split_protocol}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"[OK] {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
