"""Split-mismatch check for explanation quality (revision, C1 / R1.6). No LLM.

The Screener was trained on its own split, while the explained sessions come from the Reasoner split, so most explained
sessions were in the Screener's training data (Supplementary Section S2). Gating was already repeated on the held-out
sessions (rq3_gating_heldout_subset.py). This script does the same for explanation quality:
  - claim-level faithfulness of the RAG-on explanations on the RQ2 sample (paper judge decisions, as in Table 16), and
  - the three-rater human evaluation (100 sessions),
each split into explained sessions that the Screener saw in training ("seen") and those held out from it ("heldout",
the Screener's test split). Differences are reported with bootstrap 95% CIs (10,000 resamples, seed 42) and a
two-sided Mann-Whitney U test. Split membership is reconstructed as in rq3_gating_heldout_subset.py.

Outputs: results/rq1/heldout_explanation_quality_<timestamp>.{json,txt}
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))

from rq2_fair_summary import CLAIM_TYPES, per_session  # noqa: E402
from rq3_gating_heldout_subset import screener_split_bgl, screener_split_hdfs  # noqa: E402

SEED, N_BOOT = 42, 10000
RATINGS = [ROOT / "inputs" / "rq1" / f for f in
           ("human_eval_ratings.json", "human_eval_ratings_raterB.json", "human_eval_ratings_raterC.json")]
CRITERIA = ["correctness", "completeness", "evidence_grounding"]
OUT_DIR = ROOT / "results" / "rq1"


def split_of(ds, splits):
    if ds == "BGL":
        return lambda sid: splits[int(sid[4:])]
    return lambda sid: splits[sid[5:]]


def boot_ci(x, rng):
    x = np.asarray(x, dtype=float)
    m = rng.choice(x, size=(N_BOOT, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def compare(a, b, rng):
    """heldout (a) vs seen (b): means with CIs, difference a - b with a bootstrap CI, Mann-Whitney p."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ia = rng.integers(0, len(a), size=(N_BOOT, len(a)))
    ib = rng.integers(0, len(b), size=(N_BOOT, len(b)))
    d = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    return {"heldout": boot_ci(a, rng), "seen": boot_ci(b, rng), "n_heldout": len(a), "n_seen": len(b),
            "diff": float(a.mean() - b.mean()), "diff_ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p_mannwhitney": float(mannwhitneyu(a, b, alternative="two-sided").pvalue)}


def fmt(name, r):
    h, s = r["heldout"], r["seen"]
    return (f"  {name:<22} heldout {h[0]:.3f} [{h[1]:.3f}, {h[2]:.3f}] (n={r['n_heldout']})   "
            f"seen {s[0]:.3f} [{s[1]:.3f}, {s[2]:.3f}] (n={r['n_seen']})   "
            f"diff {r['diff']:+.3f} [{r['diff_ci'][0]:+.3f}, {r['diff_ci'][1]:+.3f}]  p={r['p_mannwhitney']:.3f}")


def main():
    rng = np.random.default_rng(SEED)
    ratings = [json.load(open(f, encoding="utf-8"))["ratings"] for f in RATINGS]
    out, rep = {}, []
    for ds in ("BGL", "HDFS"):
        where = split_of(ds, screener_split_bgl() if ds == "BGL" else screener_split_hdfs())
        res = {}
        df, missing = per_session(ds, "ref_rag_on")
        assert missing == 0, (ds, missing)
        df["screener_split"] = df["session_id"].map(where)
        counts = df["screener_split"].value_counts().to_dict()
        res["rq2_sample_counts"] = {k: int(v) for k, v in counts.items()}
        rep.append(f"[{ds}] RQ2 sample ({len(df)} sessions, RAG-on faithfulness {df['faithfulness'].mean():.3f}) "
                   f"by Screener split: {counts}")
        held, seen = df[df["screener_split"] == "test"], df[df["screener_split"] == "train"]
        res["faithfulness"] = compare(held["faithfulness"], seen["faithfulness"], rng)
        rep.append(fmt("faithfulness", res["faithfulness"]))
        for t in CLAIM_TYPES:
            col = f"faith_{t}"
            res[col] = compare(held[col].dropna(), seen[col].dropna(), rng)
            rep.append(fmt(t, res[col]))
        # human evaluation: mean over the three raters per session
        rows = []
        for sid in ratings[0]:
            if not sid.startswith(ds):
                continue
            row = {"session_id": sid, "screener_split": where(sid)}
            for c in CRITERIA:
                row[c] = float(np.mean([r[sid][c] for r in ratings]))
            rows.append(row)
        hdf = pd.DataFrame(rows)
        hc = hdf["screener_split"].value_counts().to_dict()
        res["human_counts"] = {k: int(v) for k, v in hc.items()}
        rep.append(f"[{ds}] human-evaluation sample ({len(hdf)} sessions) by Screener split: {hc}")
        hh, hs = hdf[hdf["screener_split"] == "test"], hdf[hdf["screener_split"] == "train"]
        for c in CRITERIA:
            if len(hh) >= 2:
                res[f"human_{c}"] = compare(hh[c], hs[c], rng)
                rep.append(fmt(f"human {c}", res[f"human_{c}"]))
        out[ds] = res
        rep.append("")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    (OUT_DIR / f"heldout_explanation_quality_{ts}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    text = "\n".join(rep)
    (OUT_DIR / f"heldout_explanation_quality_{ts}.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"[OK] results/rq1/heldout_explanation_quality_{ts}.{{json,txt}}")


if __name__ == "__main__":
    main()
