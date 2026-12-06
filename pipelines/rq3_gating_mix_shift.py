"""
RQ3 revision (R1.5): gating robustness under a shift in the anomaly-category mix (BGL)
--------------------------------------------------------------------------------------
The pool of explained BGL sessions (full run) is resampled so that the mix of LogHub alert
categories changes, and the gating strategies are re-applied to each shifted pool:

  original      : unchanged pool (reference)
  head_down     : sessions whose categories are all in the 3 most frequent categories keep 20%
                  (rare categories become relatively more frequent)
  tail_down     : all other sessions with a category keep 20% (rare categories become rarer)
  balanced      : at most 50 sessions per primary category (most frequent category in the window)

Each shifted scenario is drawn 200 times. Per draw, Uncertainty / Novelty / Combined are compared
with 100 random selections at budgets B in {0.1, 0.2, 0.5}; coverage is measured on alert
categories (independent) and on LLM signatures. Same score definitions as
pipelines/rq3_gating_independent.py (and notebook 12). No LLM calls.

Usage:  python pipelines/rq3_gating_mix_shift.py
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import rq3_gating_independent as g

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "results" / "rq3"
BUDGETS = [0.10, 0.20, 0.50]
N_DRAWS = 200
N_RANDOM = 100
KEEP = 0.2
CAP = 50
SEED = 42
STRATS = {"Uncertainty": "u", "Novelty": "n", "Combined": "combined"}


def main():
    import argparse
    from split_artifacts import add_split_args, artifacts, require, run_dir_for
    ap = argparse.ArgumentParser(description="BGL gating under a shift in the anomaly-category mix")
    add_split_args(ap)
    args = ap.parse_args()
    art = artifacts("BGL", args.split_protocol, run_dir_for(args, "BGL"))
    g.RUNS["BGL"], g.BM25["BGL"] = require(art, "full_run", "BGL"), require(art, "bm25_scores", "BGL")
    sfx = "" if args.split_protocol == "legacy" else f"_{args.split_protocol}"
    rng = np.random.default_rng(SEED)
    df = g.load_run("BGL")
    starts = df["session_id"].str[4:].astype(int).tolist()
    cats = g.bgl_categories(starts)
    df["cats"] = [cats[s] for s in starts]
    freq = Counter(c for s in df["cats"] for c in s)
    head = {c for c, _ in freq.most_common(3)}
    df["primary"] = [max(s, key=lambda c: freq[c]) if s else None for s in df["cats"]]
    is_head = df["cats"].map(lambda s: bool(s) and s <= head)
    has_cat = df["cats"].map(bool)

    def draw(scenario):
        if scenario == "original":
            return df
        if scenario == "head_down":
            keep = ~is_head | (rng.random(len(df)) < KEEP)
        elif scenario == "tail_down":
            keep = ~(has_cat & ~is_head) | (rng.random(len(df)) < KEEP)
        else:  # balanced
            keep = pd.Series(False, index=df.index)
            for c, grp in df[has_cat].groupby("primary"):
                idx = grp.index.to_numpy()
                keep[rng.choice(idx, size=min(CAP, len(idx)), replace=False)] = True
            keep |= ~has_cat
        return df[keep].reset_index(drop=True)

    results = {"head_categories": sorted(head), "keep_fraction": KEEP, "cap_per_category": CAP,
               "n_draws": N_DRAWS, "n_random_per_draw": N_RANDOM, "scenarios": {}}
    lines = [f"BGL anomaly-mix shift (head = {sorted(head)}); mean over {N_DRAWS} draws; "
             f"'win' = share of draws where the strategy beats the mean of {N_RANDOM} random selections"]
    for scenario in ("original", "head_down", "tail_down", "balanced"):
        n_draws = 1 if scenario == "original" else N_DRAWS
        acc = {(t, b, s): [] for t in ("category", "signature") for b in BUDGETS for s in list(STRATS) + ["Random"]}
        sizes, n_cats = [], []
        for _ in range(n_draws):
            d = draw(scenario)
            sizes.append(len(d))
            label = {"category": d["cats"], "signature": d["signature"].map(lambda x: {x})}
            uni = {t: set().union(*label[t].values) for t in label}
            n_cats.append(len(uni["category"]))
            for b in BUDGETS:
                k = max(1, int(b * len(d)))
                rnd_idx = [d.sample(n=k, random_state=int(rng.integers(1 << 31))).index for _ in range(N_RANDOM)]
                for t in label:
                    acc[(t, b, "Random")].append(np.mean([g.coverage(label[t].loc[i].values, uni[t]) for i in rnd_idx]))
                    for s, col in STRATS.items():
                        acc[(t, b, s)].append(g.coverage(label[t].loc[d.nlargest(k, col).index].values, uni[t]))
        sc = {"pool_size_mean": float(np.mean(sizes)), "n_categories_mean": float(np.mean(n_cats)), "rows": []}
        lines.append(f"\n[{scenario}] pool size {np.mean(sizes):.0f}, categories in pool {np.mean(n_cats):.1f}")
        lines.append(f"{'taxonomy':>9} {'B':>5} | {'Random':>7} | " + " | ".join(f"{s:>20}" for s in STRATS))
        for t in ("category", "signature"):
            for b in BUDGETS:
                r = np.array(acc[(t, b, "Random")])
                row = {"taxonomy": t, "budget": b, "random_mean": float(r.mean())}
                cells = []
                for s in STRATS:
                    v = np.array(acc[(t, b, s)])
                    row[s] = {"coverage_mean": float(v.mean()),
                              "coverage_int95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                              "diff_vs_random_mean": float((v - r).mean()),
                              "share_draws_beating_random": float((v > r).mean())}
                    cells.append(f"{v.mean()*100:5.1f}% ({(v-r).mean()*100:+5.1f}, win {(v > r).mean():.2f})")
                sc["rows"].append(row)
                lines.append(f"{t:>9} {b:>5.2f} | {r.mean()*100:6.1f}% | " + " | ".join(f"{c:>20}" for c in cells))
        results["scenarios"][scenario] = sc

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if sfx:
        results["_sources"] = {"split_protocol": args.split_protocol, "run": str(g.RUNS["BGL"])}
    with open(OUT_DIR / f"gating_mix_shift_summary{sfx}.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    text = "\n".join(lines)
    with open(OUT_DIR / f"gating_mix_shift_summary{sfx}.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    print(f"\n[OK] saved {OUT_DIR.relative_to(REPO_ROOT)}/gating_mix_shift_summary{sfx}.{{json,txt}}")


if __name__ == "__main__":
    main()
