"""
R1.2 revision: simple rule-based anomaly identification baselines
------------------------------------------------------------------
Part A - detection. Fixed, hand-written rules (no learning) on the same sessions and the same random / chronological
70/15/15 test sets as pipelines/baseline_tfidf_lr.py (BGL: window 10 / step 10, label = any alert line; HDFS: block_id
with the same line filter). The rule is chosen on the validation set by macro F1 (as C is for TF-IDF + LR); all
rules are reported on the test set.
  BGL   level_fatal    any line with level FATAL or FAILURE
        level_error+   any line with level ERROR, SEVERE, FATAL or FAILURE
        keyword        any line matching error|fail|fatal|exception|panic|severed|corrupt
  HDFS  level_warn+    any WARN or ERROR line
        keyword        exception|error|failed anywhere in the block (the regex behind HAS_EXCEPTION)
        tag_<NAME>     one HDFS structural tag of src/normalizer.py (the tags injected into the Reasoner's evidence)
        tags_any       any structural tag except BLOCK_DELETION
Rules read raw log text (lowercased), not the clean() text used by the learned models, so the structural-tag regexes
apply exactly as in the pipeline.

Part B - anomaly type identification (BGL; the full-run explained sessions). Rule type = component, level and
normalized message template of the most severe line in the window (ties: most frequent template). Compared with the
LLM signatures by agreement with the LogHub alert categories (independent labels; same definitions as
pipelines/rq3_gating_independent.py: primary category set, purity, NMI, ARI).

No LLM. Usage:  python pipelines/baseline_rules.py
Outputs: results/baselines/rules_<timestamp>.json and rules_<timestamp>.txt
"""

import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "pipelines"))

from baseline_tfidf_lr import (BGL_STEP, BGL_WINDOW, chrono_split, metrics, random_split)  # noqa: E402
from rq3_gating_independent import bgl_categories, load_run, purity  # noqa: E402
from src.normalizer import get_normalizer  # noqa: E402

LOG_DIR = REPO_ROOT / "logs"
OUT_DIR = REPO_ROOT / "results" / "baselines"
TFIDF = {"BGL": OUT_DIR / "tfidf_lr_BGL_20261028_185508.json", "HDFS": OUT_DIR / "tfidf_lr_HDFS_20261028_190059.json"}

LEVELS = ["INFO", "WARNING", "SEVERE", "ERROR", "FATAL", "FAILURE"]
BGL_KEYWORD = re.compile(r"error|fail|fatal|exception|panic|severed|corrupt")
HDFS_TAGS = ["INCOMPLETE_PIPELINE", "EXCESS_REPLICATION", "HAS_EXCEPTION", "WRITE_FAILURE", "BLOCK_DELETION",
             "MISSING_ACKNOWLEDGMENT", "ORPHAN_BLOCK"]


# ---------------------------------------------------------------------------
# Sessions (same construction and order as baseline_tfidf_lr.py, raw text kept)
# ---------------------------------------------------------------------------
def bgl_level(line):
    t = line.split()
    return t[8] if len(t) > 8 else ""


def load_bgl_rules():
    with open(LOG_DIR / "BGL.log", encoding="utf8") as f:
        logs = [x.strip() for x in tqdm(f, desc="Reading BGL", mininterval=1.0)]
    labels, feats = [], {"level_fatal": [], "level_error+": [], "keyword": []}
    for i in tqdm(range(0, len(logs) - BGL_WINDOW, BGL_STEP), desc="Sessions", mininterval=1.0):
        win = logs[i:i + BGL_WINDOW]
        labels.append(int(any(x[0] != "-" for x in win)))
        lv = {bgl_level(x) for x in win}
        feats["level_fatal"].append(bool(lv & {"FATAL", "FAILURE"}))
        feats["level_error+"].append(bool(lv & {"ERROR", "SEVERE", "FATAL", "FAILURE"}))
        feats["keyword"].append(any(BGL_KEYWORD.search(x[x.find(" ") + 1:].lower()) for x in win))
    labels = np.array(labels)
    return labels, {k: np.array(v, dtype=int) for k, v in feats.items()}, np.arange(len(labels))


def load_hdfs_rules():
    session_dict = {}
    with open(LOG_DIR / "HDFS.log", encoding="utf8") as f:
        for line in tqdm(f, desc="Reading HDFS", mininterval=1.0):
            line = line.strip()
            tokens = line.split()
            if len(tokens) < 2:
                continue
            try:
                ts = datetime.strptime(" ".join(tokens[:2]), "%y%m%d %H%M%S").timestamp()
            except Exception:
                continue
            blk_ids = list(set(re.findall(r"(blk_-?\d+)", line)))
            if len(blk_ids) != 1:
                continue
            session_dict.setdefault(blk_ids[0], []).append((ts, line))
    label_map = pd.read_csv(LOG_DIR / "anomaly_label_HDFS.csv", engine="c", na_filter=False) \
        .set_index("BlockId")["Label"].to_dict()
    norm = get_normalizer("HDFS")
    names = ["level_warn+", "keyword"] + [f"tag_{t}" for t in HDFS_TAGS] + ["tags_any"]
    labels, first_ts, feats = [], [], {k: [] for k in names}
    for blk_id, events in tqdm(session_dict.items(), desc="Sessions", mininterval=1.0):
        events.sort(key=lambda x: x[0])
        lines = [m for _, m in events]
        labels.append(1 if label_map.get(blk_id, "Normal") == "Anomaly" else 0)
        first_ts.append(events[0][0])
        tags = set(norm.structural_summary(SimpleNamespace(lines=lines)).split())
        feats["level_warn+"].append(any(len(x.split()) > 3 and x.split()[3] in ("WARN", "ERROR") for x in lines))
        feats["keyword"].append("HAS_EXCEPTION" in tags)
        for t in HDFS_TAGS:
            feats[f"tag_{t}"].append(t in tags)
        feats["tags_any"].append(bool(tags & (set(HDFS_TAGS) - {"BLOCK_DELETION"})))
    order = np.argsort(np.array(first_ts), kind="stable")
    return np.array(labels), {k: np.array(v, dtype=int) for k, v in feats.items()}, order


# ---------------------------------------------------------------------------
# Part A
# ---------------------------------------------------------------------------
def evaluate(ds, labels, feats, order):
    tfidf = json.load(open(TFIDF[ds], encoding="utf-8"))
    assert tfidf["n_sessions"] == len(labels) and tfidf["n_anomalous"] == int(labels.sum()), \
        f"{ds}: session construction differs from baseline_tfidf_lr.py"
    out = {}
    for split, (tr, va, te) in (("random", random_split(labels)), ("chrono", chrono_split(order))):
        ref = next(r for r in tfidf["results"] if r["split"] == split)
        assert ref["test_anomalies"] == int(labels[te].sum())
        rules = {k: {"val": metrics(labels[va], v[va]), "test": metrics(labels[te], v[te])} for k, v in feats.items()}
        best = max(rules, key=lambda k: rules[k]["val"]["macro_f1"])
        out[split] = {"selected_on_val": best, "rules": rules, "tfidf_lr_test": ref["test"]}
    return out


def table_a(ds, res):
    lines = [f"{ds} - rule-based detection (test set; rule selected on validation by macro F1)",
             f"{'split':<7} {'rule':<28} {'P':>7} {'R':>7} {'F1':>7} {'macroF1':>8} {'FP':>7} {'FN':>6}"]
    for split, r in res.items():
        for k, m in r["rules"].items():
            t = m["test"]
            mark = " *" if k == r["selected_on_val"] else ""
            lines.append(f"{split:<7} {k + mark:<28} {t['anomaly_precision']:>7.4f} {t['anomaly_recall']:>7.4f} "
                         f"{t['anomaly_f1']:>7.4f} {t['macro_f1']:>8.4f} {t['fp']:>7} {t['fn']:>6}")
        t = r["tfidf_lr_test"]
        lines.append(f"{split:<7} {'(TF-IDF + LR, reference)':<28} {t['anomaly_precision']:>7.4f} "
                     f"{t['anomaly_recall']:>7.4f} {t['anomaly_f1']:>7.4f} {t['macro_f1']:>8.4f} {t['fp']:>7} "
                     f"{t['fn']:>6}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Part B
# ---------------------------------------------------------------------------
def bgl_rule_types(start_lines):
    """Rule type per window: component|level|normalized template of the most severe line (ties: most frequent)."""
    norm = get_normalizer("BGL")
    need = {}
    for s in start_lines:
        for j in range(s, s + BGL_WINDOW):
            need[j] = s
    wins = {s: [] for s in start_lines}
    with open(LOG_DIR / "BGL.log", encoding="utf8") as f:
        for j, line in enumerate(f):
            if j in need:
                wins[need[j]].append(line.strip())
    out = {}
    for s, win in wins.items():
        cand = []
        for x in win:
            t = x.split()
            if len(t) < 9:
                continue
            lv = t[8] if t[8] in LEVELS else "INFO"
            tmpl, _ = norm.normalize_line(" ".join(t[9:]))
            cand.append((LEVELS.index(lv), f"{t[7]}|{lv}|{tmpl}"))
        top = max(c[0] for c in cand)
        out[s] = Counter(c[1] for c in cand if c[0] == top).most_common(1)[0][0]
    return out


def part_b():
    df = load_run("BGL")
    starts = df["session_id"].str[4:].astype(int).tolist()
    cats = bgl_categories(starts)
    rule = bgl_rule_types(starts)
    keep = [i for i, s in enumerate(starts) if cats[s]]
    prim = [sorted(cats[starts[i]])[0] if len(cats[starts[i]]) == 1 else "+".join(sorted(cats[starts[i]]))
            for i in keep]
    res = {"n_sessions_with_category": len(keep), "n_category_sets": len(set(prim))}
    for name, typ in (("llm_signature", [df["signature"].iloc[i] for i in keep]),
                      ("rule_template", [rule[starts[i]] for i in keep])):
        res[name] = {"n_types": len(set(typ)), "type_purity": purity(typ, prim), "category_purity": purity(prim, typ),
                     "nmi": normalized_mutual_info_score(prim, typ), "ari": adjusted_rand_score(prim, typ)}
    return res


def table_b(r):
    lines = [f"BGL - anomaly type identification vs LogHub alert categories ({r['n_sessions_with_category']} "
             f"explained sessions, {r['n_category_sets']} category sets)",
             f"{'method':<16} {'types':>6} {'type purity':>12} {'cat. purity':>12} {'NMI':>7} {'ARI':>7}"]
    for k in ("llm_signature", "rule_template"):
        m = r[k]
        lines.append(f"{k:<16} {m['n_types']:>6} {m['type_purity']:>12.3f} {m['category_purity']:>12.3f} "
                     f"{m['nmi']:>7.3f} {m['ari']:>7.3f}")
    return "\n".join(lines)


def main():
    import argparse
    import rq3_gating_independent as g
    from split_artifacts import add_split_args, artifacts, require, run_dir_for
    ap = argparse.ArgumentParser(description="Rule-based detection (Part A) and type identification (Part B)")
    add_split_args(ap)
    ap.add_argument("--part-b-only", action="store_true",
                    help="skip Part A (detection does not depend on the Reasoner split protocol)")
    args = ap.parse_args()
    art = artifacts("BGL", args.split_protocol, run_dir_for(args, "BGL"))
    g.RUNS["BGL"], g.BM25["BGL"] = require(art, "full_run", "BGL"), require(art, "bm25_scores", "BGL")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result, text = {}, []
    for ds, loader in ((("BGL", load_bgl_rules), ("HDFS", load_hdfs_rules)) if not args.part_b_only else ()):
        labels, feats, order = loader()
        print(f"[OK] {ds}: {len(labels)} sessions, {labels.sum()} anomalous")
        result[ds] = evaluate(ds, labels, feats, order)
        text.append(table_a(ds, result[ds]))
    result["BGL_type_identification"] = part_b()
    text.append(table_b(result["BGL_type_identification"]))
    report = "\n\n".join(text)
    print("\n" + report)
    ts = f"{datetime.now():%Y%m%d_%H%M%S}"
    if args.split_protocol != "legacy":
        ts = f"{args.split_protocol}_{ts}"
        result["_sources"] = {"split_protocol": args.split_protocol, "run": str(g.RUNS["BGL"])}
    with open(OUT_DIR / f"rules_{ts}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=float)
    with open(OUT_DIR / f"rules_{ts}.txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\n[OK] saved results/baselines/rules_{ts}.json and .txt")


if __name__ == "__main__":
    main()
