"""RQ3 robustness check: gating on the explained sessions that were held out from Screener training (revision, C1). No LLM.

The Screener was trained on its own split (sklearn.train_test_split, seed 42), while the explained sessions come from the
Reasoner split (src/data_loader.py). Most explained sessions were therefore in the Screener's training data, and their
margins may be overconfident. This script repeats the RQ3 gating comparison of pipelines/rq3_gating_independent.py on
  - "heldout": explained sessions in the Screener's TEST split (margins computed on unseen sessions), and
  - "seen":    explained sessions in the Screener's TRAINING split (for comparison).
Gating scores (u, n, Combined) are the same as in RQ3; budgets, random baseline (1,000 seeds), bootstrap CIs and Holm
correction are reused from rq3_gating_independent.py. Coverage is computed against the labels present in each subset.

Split membership is reconstructed exactly as in thesis/revision_tools/overlap_{bgl,hdfs}.py (REVISION_HANDBOOK C1).

Outputs: results/rq3/gating_heldout_subset_<timestamp>.{json,txt}
"""
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))

from rq3_gating_independent import BUDGETS, SEED, W, bgl_categories, evaluate, fmt_table, load_run  # noqa: E402

OUT_DIR = ROOT / "results" / "rq3"
SUBSET_BUDGETS = [b for b in BUDGETS if b < 1.0]


def screener_split_bgl():
    """Window start line -> 'train' / 'val' / 'test' of the Screener split (as in overlap_bgl.py)."""
    with open(ROOT / "logs" / "BGL.log", encoding="utf8") as f:
        first = [line[0] for line in f]
    starts = list(range(0, len(first) - W, W))
    labels = [int(any(first[j] != "-" for j in range(i, i + W))) for i in starts]
    idx = list(range(len(starts)))
    tr, tmp = train_test_split(idx, test_size=0.3, stratify=labels, random_state=42)
    va, te = train_test_split(tmp, test_size=0.5, stratify=[labels[i] for i in tmp], random_state=42)
    out = {}
    for name, part in (("train", tr), ("val", va), ("test", te)):
        for i in part:
            out[starts[i]] = name
    return out


def screener_split_hdfs():
    """Block ID -> 'train' / 'val' / 'test' of the Screener split (as in overlap_hdfs.py)."""
    lab = {}
    with open(ROOT / "logs" / "anomaly_label_HDFS.csv") as f:
        for r in csv.DictReader(f):
            lab[r["BlockId"]] = 1 if r["Label"] == "Anomaly" else 0
    pat = re.compile(r"(blk_-?\d+)")
    order = {}
    with open(ROOT / "logs" / "HDFS.log", encoding="utf8") as f:
        for line in f:
            t = line.strip().split()
            if len(t) < 2:
                continue
            try:
                datetime.strptime(" ".join(t[:2]), "%y%m%d %H%M%S")
            except ValueError:
                continue
            ids = set(pat.findall(line))
            if len(ids) == 1:
                order.setdefault(ids.pop(), None)
    blocks = list(order)
    y = [lab.get(b, 0) for b in blocks]
    tr, tmp = train_test_split(blocks, test_size=0.3, stratify=y, random_state=42)
    va, te = train_test_split(tmp, test_size=0.5, stratify=[lab.get(b, 0) for b in tmp], random_state=42)
    return {b: name for name, part in (("train", tr), ("val", va), ("test", te)) for b in part}


def main():
    rng = np.random.default_rng(SEED)
    summary, report = {}, []
    for ds in ("BGL", "HDFS"):
        df = load_run(ds)  # all explained sessions; u, n, combined as in RQ3
        if ds == "BGL":
            split = screener_split_bgl()
            df["screener_split"] = df["session_id"].str[4:].astype(int).map(split)
        else:
            split = screener_split_hdfs()
            df["screener_split"] = df["session_id"].str[5:].map(split)
        counts = df["screener_split"].value_counts(dropna=False).to_dict()
        summary[ds] = {"explained": len(df), "screener_split_counts": {str(k): int(v) for k, v in counts.items()}}
        report.append(f"[{ds}] explained sessions by Screener split: {counts}")
        for subset, part in (("heldout", "test"), ("seen", "train")):
            sub = df[df["screener_split"] == part].reset_index(drop=True)
            res = {"n_sessions": len(sub), "mean_u": float(sub["u"].mean()),
                   "share_u_below_1e-6": float((sub["u"] < 1e-6).mean())}
            sig_sets = sub["signature"].map(lambda s: {s})
            res["signature_coverage"] = evaluate(sub, sig_sets, SUBSET_BUDGETS, rng)
            report.append(f"\n{ds} {subset} (Screener {part} split): {len(sub)} sessions, mean u {res['mean_u']:.2e}, "
                          f"u < 1e-6 for {res['share_u_below_1e-6']:.1%}")
            report.append(fmt_table(f"{ds} {subset} - LLM-signature coverage "
                                    f"({len(set(sub['signature']))} signatures in the subset)", res["signature_coverage"]))
            if ds == "BGL":
                starts = sub["session_id"].str[4:].astype(int).tolist()
                cats = bgl_categories(starts)
                cat_sets = pd.Series([cats[s] for s in starts], index=sub.index)
                res["category_coverage"] = evaluate(sub, cat_sets, SUBSET_BUDGETS, rng)
                report.append(fmt_table(f"{ds} {subset} - LogHub alert-category coverage "
                                        f"({len(set().union(*cat_sets.values))} categories in the subset)",
                                        res["category_coverage"]))
            summary[ds][subset] = res
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(OUT_DIR / f"gating_heldout_subset_{ts}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, default=float)
    text = "\n".join(report)
    (OUT_DIR / f"gating_heldout_subset_{ts}.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\n[OK] results/rq3/gating_heldout_subset_{ts}.{{json,txt}}")


if __name__ == "__main__":
    main()
