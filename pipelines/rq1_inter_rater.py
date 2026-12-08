"""
RQ1 - Human evaluation with three raters (revision R1.6)
--------------------------------------------------------
Reads the frozen ratings in inputs/rq1/ (author + two independent raters, same
100 sessions, rubric v1) and reports:

  * mean score per rater and pooled over raters, with 95% bootstrap CIs
    (resampling sessions), per dataset and dimension
  * Actionable: share of "Y" per rater and pooled, with 95% bootstrap CIs
  * inter-rater agreement: Krippendorff's alpha (ordinal for 1-5 scores,
    nominal for Actionable), Gwet's AC2 with linear weights (AC1 for Actionable),
    exact and within-1 agreement, pairwise quadratic-weighted Cohen's kappa;
    for all three raters and for the two independent raters only
  * sessions where the raters differ by 2 or more points, with their notes

No LLM calls; runs in seconds.

Usage:
    python pipelines/rq1_inter_rater.py             # Round 2 (frozen inputs/rq1, author + raterB + raterC)
    python pipelines/rq1_inter_rater.py --round3    # Round 3 (results/rq1/human_eval_r3, raterA + raterB + raterC)
    python pipelines/rq1_inter_rater.py --r32       # R3.2 (results/rq1/human_eval_r32, chrono TF-IDF + LR system)

Round 3 (task T9, decision 15): three raters who were not involved in this work, so every rater is independent;
the "independent raters only" rows then equal the all-rater rows. Outputs get the suffix _screener.

R3.2 (decision 16): the same three raters rated 50 + 50 sessions of the chronological-split TF-IDF + LR complete
system, sampled in proportion to the run's Screener false-positive share (BGL 48 TP + 2 FP, HDFS 47 + 3). Same
statistics, plus the true-positive subset and the Table 13 (_screener) pooled means side by side (descriptive only;
split and Screener are confounded). Outputs get the suffix _r32_chrono_tfidf.
"""

import csv
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

REPO_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = REPO_ROOT / "inputs" / "rq1"
OUT_DIR = REPO_ROOT / "results" / "rq1"

RATER_FILES = {
    "author": "human_eval_ratings.json",
    "raterB": "human_eval_ratings_raterB.json",
    "raterC": "human_eval_ratings_raterC.json",
}
INDEPENDENT = ["raterB", "raterC"]
DIMS = ["correctness", "completeness", "evidence_grounding"]
DIM_LABELS = {"correctness": "Correctness", "completeness": "Completeness",
              "evidence_grounding": "Evidence grounding", "actionable": "Actionable (% Y)"}
SCALE = [1, 2, 3, 4, 5]
N_BOOT = 2000
SEED = 42


# ---------------------------------------------------------------------------
# Agreement statistics
# ---------------------------------------------------------------------------
def krippendorff_alpha(data, level="ordinal", values=None):
    """data: (n_units, n_raters) array without missing values."""
    data = np.asarray(data)
    values = sorted(set(data.ravel())) if values is None else values
    idx = {v: i for i, v in enumerate(values)}
    q = len(values)
    o = np.zeros((q, q))
    for row in data:
        m = len(row)
        for a, b in itertools.permutations(range(m), 2):
            o[idx[row[a]], idx[row[b]]] += 1.0 / (m - 1)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    delta = np.zeros((q, q))
    for c in range(q):
        for k in range(q):
            if level == "nominal":
                delta[c, k] = float(c != k)
            else:  # ordinal
                lo, hi = min(c, k), max(c, k)
                delta[c, k] = (n_c[lo:hi + 1].sum() - (n_c[c] + n_c[k]) / 2.0) ** 2
    d_o = (o * delta).sum()
    d_e = (np.outer(n_c, n_c) * delta).sum() / (n - 1)
    return float("nan") if d_e == 0 else float(1.0 - d_o / d_e)


def gwet_ac(data, categories, weights="linear"):
    """Gwet's AC1 (weights='identity') or AC2 (linear weights) for complete data."""
    data = np.asarray(data)
    q = len(categories)
    cat = {c: i for i, c in enumerate(categories)}
    if weights == "identity":
        w = np.eye(q)
    else:
        w = np.array([[1 - abs(k - l) / (q - 1) for l in range(q)] for k in range(q)])
    n, r = data.shape
    counts = np.zeros((n, q))
    for i, row in enumerate(data):
        for v in row:
            counts[i, cat[v]] += 1
    r_star = counts @ w.T
    pa = (counts * (r_star - 1)).sum(axis=1) / (r * (r - 1))
    pa = pa.mean()
    pi = (counts / r).mean(axis=0)
    pe = w.sum() / (q * (q - 1)) * (pi * (1 - pi)).sum()
    return float((pa - pe) / (1 - pe))


def agreement(data, ordinal=True):
    data = np.asarray(data)
    rng_ = data.max(axis=1) - data.min(axis=1)
    out = {"exact_agreement": float((rng_ == 0).mean())}
    if ordinal:
        out["within_1_agreement"] = float((rng_ <= 1).mean())
        out["krippendorff_alpha_ordinal"] = krippendorff_alpha(data, "ordinal", SCALE)
        out["gwet_ac2_linear"] = gwet_ac(data, SCALE, "linear")
    else:
        out["krippendorff_alpha_nominal"] = krippendorff_alpha(data, "nominal", [0, 1])
        out["gwet_ac1"] = gwet_ac(data, [0, 1], "identity")
    return out


def bootstrap_ci(x, rng, n_boot=N_BOOT):
    x = np.asarray(x, dtype=float)
    boots = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(x.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
SUFFIX = ""


def configure_round3():
    global INPUT_DIR, RATER_FILES, INDEPENDENT, SUFFIX
    INPUT_DIR = REPO_ROOT / "results" / "rq1" / "human_eval_r3"
    RATER_FILES = {r: f"human_eval_ratings_{r}.json" for r in ("raterA", "raterB", "raterC")}
    INDEPENDENT = list(RATER_FILES)
    SUFFIX = "_screener"


R32_RUNS = {"BGL": REPO_ROOT / "results/round3_runs/BGL_chrono_tfidf_lr_full",
            "HDFS": REPO_ROOT / "results_HDFS/round3_runs/HDFS_chrono_tfidf_lr_full"}
LABELS = None  # session_id -> ground-truth label (1 = true positive), R3.2 mode only


def configure_r32():
    global INPUT_DIR, RATER_FILES, INDEPENDENT, SUFFIX, LABELS
    configure_round3()
    INPUT_DIR = REPO_ROOT / "results" / "rq1" / "human_eval_r32"
    SUFFIX = "_r32_chrono_tfidf"
    LABELS = {}
    for rd in R32_RUNS.values():
        with open(rd / "explanations.jsonl", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    x = json.loads(line)
                    LABELS[x["session_id"]] = x["label"]


def load():
    ratings = {}
    for name, fname in RATER_FILES.items():
        with open(INPUT_DIR / fname, encoding="utf-8") as f:
            d = json.load(f)
        assert d.get("rubric_version") == "v1", f"{fname}: rubric version"
        ratings[name] = d["ratings"]
    first = next(iter(ratings))
    ids = sorted(ratings[first])
    for name, r in ratings.items():
        assert sorted(r) == ids, f"{name}: session ids differ from {first}'s 100 sessions"
    return ratings, ids


def main():
    import sys
    if "--round3" in sys.argv[1:]:
        configure_round3()
    elif "--r32" in sys.argv[1:]:
        configure_r32()
    ratings, ids = load()
    rng = np.random.default_rng(SEED)
    raters = list(RATER_FILES)
    datasets = {"BGL": [s for s in ids if s.startswith("BGL")],
                "HDFS": [s for s in ids if s.startswith("HDFS")],
                "Overall": ids}
    if LABELS is not None:
        missing = [s for s in ids if s not in LABELS]
        assert not missing, f"no run label for {missing[:3]}"
        for ds in ("BGL", "HDFS", "Overall"):
            datasets[f"{ds} TP"] = [s for s in datasets[ds] if LABELS[s] == 1]
            datasets[f"{ds} FP"] = [s for s in datasets[ds] if LABELS[s] == 0]

    def matrix(sids, dim, who):
        if dim == "actionable":
            return np.array([[1 if ratings[r][s]["actionable"] == "Y" else 0 for r in who] for s in sids])
        return np.array([[ratings[r][s][dim] for r in who] for s in sids])

    summary = {"n_sessions": len(ids), "raters": raters, "independent_raters": INDEPENDENT,
               "bootstrap": {"n": N_BOOT, "seed": SEED}, "scores": {}, "agreement": {}, "pairwise_kappa": {}}

    for ds, sids in datasets.items():
        if len(sids) < 10:  # FP strata (2-3 sessions): per-session listing only, no CIs or agreement
            continue
        summary["scores"][ds] = {}
        summary["agreement"][ds] = {}
        for dim in DIMS + ["actionable"]:
            m = matrix(sids, dim, raters)
            row = {r: bootstrap_ci(m[:, j], rng) for j, r in enumerate(raters)}
            row["pooled_3_raters"] = bootstrap_ci(m.mean(axis=1), rng)
            row["pooled_independent"] = bootstrap_ci(matrix(sids, dim, INDEPENDENT).mean(axis=1), rng)
            summary["scores"][ds][dim] = row
            ordinal = dim != "actionable"
            summary["agreement"][ds][dim] = {
                "all_3_raters": agreement(m, ordinal),
                "independent_only": agreement(matrix(sids, dim, INDEPENDENT), ordinal),
            }
    for dim in DIMS:
        summary["pairwise_kappa"][dim] = {
            f"{a}-{b}": float(cohen_kappa_score(matrix(ids, dim, [a])[:, 0], matrix(ids, dim, [b])[:, 0],
                                                labels=SCALE, weights="quadratic"))
            for a, b in itertools.combinations(raters, 2)}

    # Disagreements (range >= 2 on any 1-5 dimension)
    disagreements = []
    for s in ids:
        for dim in DIMS:
            vals = [ratings[r][s][dim] for r in raters]
            if max(vals) - min(vals) >= 2:
                disagreements.append({"session_id": s, "dimension": dim,
                                      **{r: ratings[r][s][dim] for r in raters},
                                      **{f"notes_{r}": ratings[r][s].get("notes", "") for r in raters}})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / f"inter_rater_summary{SUFFIX}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(OUT_DIR / f"inter_rater_disagreements{SUFFIX}.csv", "w", encoding="utf-8", newline="") as f:
        if disagreements:
            w = csv.DictWriter(f, fieldnames=list(disagreements[0]))
            w.writeheader()
            w.writerows(disagreements)

    # ---------------- Printed report ----------------
    lines = []
    p = lines.append
    p("=" * 100)
    p(f"RQ1 HUMAN EVALUATION - THREE RATERS ({' + '.join(RATER_FILES)}), n = 50 sessions per dataset")
    p("=" * 100)
    p("\nProposed Table 10: pooled mean over the three raters [95% bootstrap CI]; Actionable = share of Y")
    p(f"{'Dimension':<20} | {'BGL':^24} | {'HDFS':^24} | {'alpha (3 raters)':>16} | {'AC2/AC1':>8}")
    p("-" * 100)
    for dim in DIMS + ["actionable"]:
        cells = []
        for ds in ("BGL", "HDFS"):
            mean, lo, hi = summary["scores"][ds][dim]["pooled_3_raters"]
            cells.append(f"{mean*100:.1f}% [{lo*100:.1f}, {hi*100:.1f}]" if dim == "actionable"
                         else f"{mean:.2f} [{lo:.2f}, {hi:.2f}]")
        ag = summary["agreement"]["Overall"][dim]["all_3_raters"]
        alpha = ag.get("krippendorff_alpha_ordinal", ag.get("krippendorff_alpha_nominal"))
        ac = ag.get("gwet_ac2_linear", ag.get("gwet_ac1"))
        p(f"{DIM_LABELS[dim]:<20} | {cells[0]:^24} | {cells[1]:^24} | {alpha:>16.3f} | {ac:>8.3f}")

    if LABELS is not None:
        t13_path = OUT_DIR / "inter_rater_summary_screener.json"
        t13 = json.loads(t13_path.read_text(encoding="utf-8")) if t13_path.exists() else None
        p("\nR3.2: pooled mean, all sampled sessions vs true positives only; Table 13 (random split, AllLinLog) "
          "for reference")
        p(f"{'Dimension':<20} | {'set':<5} | {'BGL':^24} | {'HDFS':^24}")
        for dim in DIMS + ["actionable"]:
            fmt = ((lambda m, lo, hi: f"{m*100:.1f}% [{lo*100:.1f}, {hi*100:.1f}]") if dim == "actionable"
                   else (lambda m, lo, hi: f"{m:.2f} [{lo:.2f}, {hi:.2f}]"))
            rows = [("all", ""), ("TP", " TP")]
            for label, sfx in rows:
                cells = [fmt(*summary["scores"][ds + sfx][dim]["pooled_3_raters"]) for ds in ("BGL", "HDFS")]
                p(f"{DIM_LABELS[dim]:<20} | {label:<5} | {cells[0]:^24} | {cells[1]:^24}")
            if t13 is not None:
                cells = [fmt(*t13["scores"][ds][dim]["pooled_3_raters"]) for ds in ("BGL", "HDFS")]
                p(f"{'':<20} | {'T13':<5} | {cells[0]:^24} | {cells[1]:^24}")
        n_tp = {ds: len(datasets[ds + " TP"]) for ds in ("BGL", "HDFS")}
        p(f"  sessions: BGL {n_tp['BGL']} TP + {len(datasets['BGL FP'])} FP, HDFS {n_tp['HDFS']} TP + "
          f"{len(datasets['HDFS FP'])} FP" + ("" if t13 else "; [WARN] Table 13 summary not found"))
        p("\nScreener false positives in the sample (mean over the three raters; too few to analyse separately)")
        for s in datasets["Overall FP"]:
            vals = {dim: np.mean([ratings[r][s][dim] for r in raters]) for dim in DIMS}
            ys = sum(ratings[r][s]["actionable"] == "Y" for r in raters)
            p(f"  {s:<34} " + "  ".join(f"{dim[:4]} {v:.2f}" for dim, v in vals.items()) + f"  actionable Y {ys}/3")

    p("\nMean per rater (Overall, n = 100) [95% CI]")
    p(f"{'Dimension':<20} | " + " | ".join(f"{r:^22}" for r in raters))
    for dim in DIMS + ["actionable"]:
        cells = []
        for r in raters:
            mean, lo, hi = summary["scores"]["Overall"][dim][r]
            cells.append(f"{mean*100:.0f}% [{lo*100:.0f}, {hi*100:.0f}]" if dim == "actionable"
                         else f"{mean:.2f} [{lo:.2f}, {hi:.2f}]")
        p(f"{DIM_LABELS[dim]:<20} | " + " | ".join(f"{c:^22}" for c in cells))

    p("\nAgreement (Overall, n = 100)")
    p(f"{'Dimension':<20} | {'raters':<12} | {'exact':>6} | {'within1':>7} | {'alpha':>6} | {'AC2/AC1':>7}")
    for dim in DIMS + ["actionable"]:
        for key, label in (("all_3_raters", "all 3"), ("independent_only", " + ".join(r[-1] for r in INDEPENDENT) + " only")):
            ag = summary["agreement"]["Overall"][dim][key]
            alpha = ag.get("krippendorff_alpha_ordinal", ag.get("krippendorff_alpha_nominal"))
            ac = ag.get("gwet_ac2_linear", ag.get("gwet_ac1"))
            w1 = ag.get("within_1_agreement")
            p(f"{DIM_LABELS[dim]:<20} | {label:<12} | {ag['exact_agreement']:>6.2f} | "
              f"{(f'{w1:.2f}' if w1 is not None else '-'):>7} | {alpha:>6.3f} | {ac:>7.3f}")

    p("\nPairwise quadratic-weighted Cohen's kappa (Overall)")
    for dim in DIMS:
        p(f"  {DIM_LABELS[dim]:<20} " + "  ".join(f"{k}: {v:.3f}" for k, v in summary["pairwise_kappa"][dim].items()))

    p(f"\nDisagreements (range >= 2 points): {len(disagreements)} session-dimension pairs "
      f"-> {OUT_DIR.relative_to(REPO_ROOT) / f'inter_rater_disagreements{SUFFIX}.csv'}")
    report = "\n".join(lines)
    print(report)
    with open(OUT_DIR / f"inter_rater_summary{SUFFIX}.txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\n[OK] saved {OUT_DIR.relative_to(REPO_ROOT)}/inter_rater_summary{SUFFIX}.{{json,txt}}")


if __name__ == "__main__":
    main()
