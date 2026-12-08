"""
RQ3 revision (R1.5): gating evaluated against an independent taxonomy, with statistics
--------------------------------------------------------------------------------------
Same gating definitions as notebooks/12_rq3_cost_quality_gating.ipynb:
  u = 1 - margin (Screener), n = 1 - bm25_max / max(bm25_max), Combined = 0.5 u + 0.5 n,
  selection = pandas nlargest (keep='first'), budgets B in {0.1, 0.2, 0.3, 0.5, 0.75, 1.0}.

Adds:
  1. Sanity check: LLM-signature coverage reproduces the paper's Table 14 values.
  2. BGL: coverage of the LogHub alert categories (first column of BGL.log, labelled by
     Oliner & Stearley, DSN 2007) - independent of the LLM pipeline.
  3. Random baseline over 1,000 seeds: mean and 95% interval; empirical one-sided p-values
     (Holm-corrected over budgets) for each deterministic strategy.
  4. Bootstrap 95% CIs for deterministic strategies (resampling the session pool).
  5. BGL: agreement between LLM signatures and alert categories (purity, NMI, ARI).
  6. BGL temporal shift: uncertainty vs random gating on the chronological-split Screener
     (test sessions flagged by the chronological model; category coverage only).

No LLM calls. Usage:  python pipelines/rq3_gating_independent.py
"""

import ast
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from split_artifacts import add_split_args, artifacts, require, run_dir_for

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS = {"BGL": REPO_ROOT / "inputs" / "FullRunExplained" / "explanations_BGL_20260313_002116.jsonl",
        "HDFS": REPO_ROOT / "inputs" / "FullRunExplained" / "explanations_HDFS_20260311_230513.jsonl"}
BM25 = {"BGL": REPO_ROOT / "results" / "bm25_scores_BGL.json",
        "HDFS": REPO_ROOT / "results_HDFS" / "bm25_scores_HDFS.json"}
CHRONO_BGL = REPO_ROOT / "results" / "screener_chrono" / "BGL" / "test_probs_20261028_071453.json"
PAPER_T14 = REPO_ROOT / "inputs" / "rq3" / "rq3_gating_simulation_results.json"
OUT_DIR = REPO_ROOT / "results" / "rq3"

BUDGETS = [0.10, 0.20, 0.30, 0.50, 0.75, 1.00]
ALPHA = 0.5
N_RANDOM = 1000
N_BOOT = 1000
SEED = 42
W = 10


def parse(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def load_run(ds):
    rows = []
    with open(RUNS[ds], encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows.append({"session_id": r["session_id"], "signature": r.get("normalized_signature", "UNKNOWN"),
                         "margin": float(parse(r["screener"])["margin"])})
    df = pd.DataFrame(rows)
    bm = json.load(open(BM25[ds], encoding="utf-8"))
    df["bm25_max"] = df["session_id"].map(bm).fillna(0.0)
    df["u"] = 1.0 - df["margin"]
    df["n"] = 1.0 - df["bm25_max"] / df["bm25_max"].max()
    df["combined"] = ALPHA * df["u"] + (1 - ALPHA) * df["n"]
    return df


def bgl_categories(start_lines):
    """Alert categories (non '-') in each 10-line window starting at the given line indices."""
    need = {}
    for s in start_lines:
        for j in range(s, s + W):
            need[j] = s
    out = {s: set() for s in start_lines}
    with open(REPO_ROOT / "logs" / "BGL.log", encoding="utf8") as f:
        for j, line in enumerate(f):
            if j in need:
                c = line.split(" ", 1)[0]
                if c != "-":
                    out[need[j]].add(c)
    return out


def coverage(selected_sets, universe):
    covered = set().union(*selected_sets) if len(selected_sets) else set()
    return len(covered & universe) / len(universe)


def select(df, k, col):
    return df.nlargest(k, col).index


def evaluate(df, label_sets, budgets, rng, strategies=("Uncertainty", "Novelty", "Combined")):
    """label_sets: Series of sets per session (index aligned with df)."""
    universe = set().union(*label_sets.values)
    out = []
    for b in budgets:
        k = max(1, int(b * len(df)))
        rand = np.array([coverage(label_sets.loc[df.sample(n=k, random_state=s).index].values, universe)
                         for s in range(N_RANDOM)])
        row = {"budget": b, "k": k, "n_labels": len(universe),
               "random_mean": rand.mean(), "random_ci": [np.percentile(rand, 2.5), np.percentile(rand, 97.5)]}
        for name, col in ((s, {"Uncertainty": "u", "Novelty": "n", "Combined": "combined"}[s]) for s in strategies):
            cov = coverage(label_sets.loc[select(df, k, col)].values, universe)
            boots = []
            for _ in range(N_BOOT):
                idx = rng.integers(0, len(df), len(df))
                d = df.iloc[idx].reset_index(drop=True)
                ls = label_sets.iloc[idx].reset_index(drop=True)
                uni = set().union(*ls.values)
                boots.append(coverage(ls.loc[d.nlargest(k, col).index].values, uni))
            row[name] = {"coverage": cov, "boot_ci": [np.percentile(boots, 2.5), np.percentile(boots, 97.5)],
                         "p_vs_random": (1 + int((rand >= cov).sum())) / (1 + N_RANDOM)}
        out.append(row)
    for name in strategies:  # Holm over budgets
        ps = sorted((r[name]["p_vs_random"], i) for i, r in enumerate(out))
        m = len(ps); running = 0.0
        for rank, (p, i) in enumerate(ps):
            running = max(running, min(1.0, (m - rank) * p))
            out[i][name]["p_holm"] = running
    return out


def purity(clusters, classes):
    tab = pd.crosstab(pd.Series(clusters, name="c"), pd.Series(classes, name="k"))
    return float(tab.max(axis=1).sum() / tab.values.sum())


def fmt_table(title, rows, strategies=("Uncertainty", "Novelty", "Combined")):
    lines = [title, f"{'B':>5} {'K':>5} | {'Random mean [95% int.]':>24} | " + " | ".join(f"{s:>22}" for s in strategies)]
    for r in rows:
        def cell(s):
            return f"{r[s]['coverage']*100:5.1f}% p={r[s]['p_holm']:.3f}"
        lines.append(f"{r['budget']:>5.2f} {r['k']:>5} | {r['random_mean']*100:6.1f}% "
                     f"[{r['random_ci'][0]*100:5.1f}, {r['random_ci'][1]*100:5.1f}] | "
                     + " | ".join(f"{cell(s):>22}" for s in strategies))
    return "\n".join(lines)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="RQ3 gating against independent categories, with statistics")
    add_split_args(ap)
    ap.add_argument("--out-tag", default=None,
                    help="output file suffix (default: the split protocol); T8 runs use e.g. chrono_tfidf_lr")
    args = ap.parse_args()
    legacy = args.split_protocol == "legacy"
    for ds in ("BGL", "HDFS"):
        art = artifacts(ds, args.split_protocol, run_dir_for(args, ds))
        RUNS[ds], BM25[ds] = require(art, "full_run", ds), require(art, "bm25_scores", ds)
    rng = np.random.default_rng(SEED)
    paper = json.load(open(PAPER_T14, encoding="utf-8"))["simulation_results"] if legacy else None
    summary, report = {}, []
    if not legacy:
        summary["_sources"] = {"split_protocol": args.split_protocol, "runs": {k: str(v) for k, v in RUNS.items()}}

    for ds in ("BGL", "HDFS"):
        df = load_run(ds)
        sig_sets = df["signature"].map(lambda s: {s})
        # 1. sanity check against the paper (Table 14 = rq3_gating_simulation_results.json); legacy runs only
        check = []
        for b in (BUDGETS if legacy else []):
            k = max(1, int(b * len(df)))
            for name, col in (("Uncertainty", "u"), ("Novelty", "n"), ("Combined", "combined")):
                ours = coverage(sig_sets.loc[select(df, k, col)].values, set(df["signature"]))
                ref = next(r["coverage"] for r in paper if r["dataset"] == ds and r["strategy"] == name
                           and abs(r["budget"] - b) < 1e-9)
                check.append(abs(ours - ref))
        summary[ds] = {"n_sessions": len(df)}
        if legacy:
            summary[ds]["max_abs_diff_vs_paper_table14"] = max(check)
            report.append(f"[{ds}] reproduces paper signature coverage: max |diff| = {max(check):.2e}")

        summary[ds]["signature_coverage"] = evaluate(df, sig_sets, BUDGETS, rng)
        report.append(fmt_table(f"\n{ds} - LLM-signature coverage (Holm-corrected p vs 1,000 random draws)",
                                summary[ds]["signature_coverage"]))

        if ds == "BGL":
            starts = df["session_id"].str[4:].astype(int).tolist()
            cats = bgl_categories(starts)
            cat_sets = pd.Series([cats[s] for s in starts], index=df.index)
            summary[ds]["category_coverage"] = evaluate(df, cat_sets, BUDGETS, rng)
            report.append(fmt_table(f"\nBGL - LogHub alert-category coverage (independent taxonomy; "
                                    f"{len(set().union(*cat_sets.values))} categories in the explained set)",
                                    summary[ds]["category_coverage"]))
            # 5. agreement between LLM signatures and alert categories (primary category per session)
            prim = []
            with_cat = []
            for s, sig in zip(starts, df["signature"]):
                if cats[s]:
                    prim.append(sorted(cats[s])[0] if len(cats[s]) == 1 else "+".join(sorted(cats[s])))
                    with_cat.append(sig)
            agree = {"n_sessions_with_category": len(prim), "n_signatures": len(set(with_cat)),
                     "n_category_sets": len(set(prim)),
                     "signature_purity": purity(with_cat, prim), "category_purity": purity(prim, with_cat),
                     "nmi": float(normalized_mutual_info_score(prim, with_cat)),
                     "ari": float(adjusted_rand_score(prim, with_cat)),
                     "signatures_per_category_top": Counter(prim).most_common(5)}
            summary[ds]["signature_vs_category"] = agree
            report.append(f"\nBGL - LLM signature vs alert category: {agree['n_signatures']} signatures vs "
                          f"{agree['n_category_sets']} category sets over {agree['n_sessions_with_category']} sessions; "
                          f"signature purity {agree['signature_purity']:.3f}, category purity "
                          f"{agree['category_purity']:.3f}, NMI {agree['nmi']:.3f}, ARI {agree['ari']:.3f}")

            # 6. temporal shift: chronological Screener, flagged test sessions, category coverage
            ch = json.load(open(CHRONO_BGL, encoding="utf-8"))
            ck = ch["checkpoints"].get("bestMacroF1") or ch["checkpoints"]["bestF1"]
            p = np.array(ck["prob_anomaly"])
            ids = np.array(ch["ids"])[p > 0.5]
            pf = p[p > 0.5]
            dfc = pd.DataFrame({"start": ids * W, "u": 1.0 - np.abs(2 * pf - 1)})
            ccats = bgl_categories(dfc["start"].tolist())
            cset = pd.Series([ccats[s] for s in dfc["start"]], index=dfc.index)
            keep = cset.map(bool)  # true positives carry categories; false positives have none
            dfc, cset = dfc[keep].reset_index(drop=True), cset[keep].reset_index(drop=True)
            res = evaluate(dfc, cset, BUDGETS, rng, strategies=("Uncertainty",))
            summary[ds]["chronological_shift_category_coverage"] = {
                "n_flagged": int((p > 0.5).sum()), "n_flagged_true_anomalies": len(dfc), "rows": res}
            report.append(fmt_table(f"\nBGL chronological split - category coverage among {len(dfc)} flagged true "
                                    f"anomalies (Novelty/Combined not available: no BM25 index for this split)", res, strategies=("Uncertainty",)))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if legacy else f"_{args.out_tag or args.split_protocol}"
    with open(OUT_DIR / f"gating_independent_summary{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)
    text = "\n".join(report)
    with open(OUT_DIR / f"gating_independent_summary{suffix}.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    print(f"\n[OK] saved {OUT_DIR.relative_to(REPO_ROOT)}/gating_independent_summary{suffix}.{{json,txt}}")


if __name__ == "__main__":
    main()
