"""
Controlled parser-free baseline: TF-IDF + logistic regression
--------------------------------------------------------------
Builds sessions exactly as the Screener does (BGL: window 10 / step 10;
HDFS: block_id with the same line filter), applies the same clean()
preprocessing as the Screener training notebooks, and evaluates on:

  random : the Screener's stratified 70/15/15 split
           (sklearn.train_test_split, random_state=42) -> same test set as Table 4
  chrono : chronological 70/15/15 split (BGL: log order; HDFS: first
           timestamp of each block)

C is selected on the validation set by macro F1 (the metric reported in the paper).
Per-session test probabilities are saved for error analysis. No LLM is used.

Usage:
    python pipelines/baseline_tfidf_lr.py --dataset BGL
    python pipelines/baseline_tfidf_lr.py --dataset HDFS --split chrono
"""

import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = REPO_ROOT / "logs"
OUT_DIR = REPO_ROOT / "results" / "baselines"

BGL_WINDOW = 10
BGL_STEP = 10
TRAIN_RATIO = 0.7
SEED = 42
C_GRID = [0.1, 1.0, 10.0, 30.0, 100.0]


def clean(text):
    """Same preprocessing as the Screener training notebooks."""
    text = re.sub(r'\]|\[|\)|\(|\=|\,|\;', ' ', text)
    text = " ".join([word.lower() if word.isupper() else word for word in text.strip().split()])
    text = re.sub('([A-Z][a-z]+)', r' \1', re.sub('([A-Z]+)', r' \1', text))
    return " ".join([word.lower().strip() for word in text.strip().split()])


# ---------------------------------------------------------------------------
# Session construction (mirrors pipelines/*_screener.py and the notebooks)
# ---------------------------------------------------------------------------
def load_bgl():
    with open(LOG_DIR / "BGL.log", encoding="utf8") as f:
        logs = [x.strip() for x in tqdm(f, desc="Reading BGL", mininterval=1.0)]
    texts, labels = [], []
    for i in tqdm(range(0, len(logs) - BGL_WINDOW, BGL_STEP), desc="Sessions", mininterval=1.0):
        label = 0
        lines = []
        for j in range(i, i + BGL_WINDOW):
            content = logs[j]
            if content[0] != "-":
                label = 1
            content = content[content.find(' ') + 1:]
            lines.append(clean(content.lower()))
        texts.append(" ".join(lines))
        labels.append(label)
    # BGL sessions are already in chronological order; id = session index (as in the Screener notebooks)
    order = np.arange(len(texts))
    return texts, np.array(labels), order, list(range(len(texts)))


def load_hdfs():
    session_dict = {}
    with open(LOG_DIR / "HDFS.log", encoding="utf8") as f:
        for line in tqdm(f, desc="Reading HDFS", mininterval=1.0):
            line = line.strip()
            tokens = line.split()
            if len(tokens) < 2:
                continue
            try:
                ts = datetime.strptime(" ".join(tokens[:2]), '%y%m%d %H%M%S').timestamp()
            except Exception:
                continue
            blk_ids = list(set(re.findall(r'(blk_-?\d+)', line)))
            if len(blk_ids) != 1:
                continue
            session_dict.setdefault(blk_ids[0], []).append((ts, clean(line)))

    label_df = pd.read_csv(LOG_DIR / "anomaly_label_HDFS.csv", engine="c", na_filter=False)
    label_map = label_df.set_index("BlockId")["Label"].to_dict()

    texts, labels, first_ts, ids = [], [], [], []
    for blk_id, events in tqdm(session_dict.items(), desc="Sessions", mininterval=1.0):
        events.sort(key=lambda x: x[0])
        texts.append(" ".join(msg for _, msg in events))
        labels.append(1 if label_map.get(blk_id, "Normal") == "Anomaly" else 0)
        first_ts.append(events[0][0])
        ids.append(blk_id)
    order = np.argsort(np.array(first_ts), kind="stable")
    return texts, np.array(labels), order, ids


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------
def random_split(labels):
    idx = np.arange(len(labels))
    train_idx, temp_idx = train_test_split(
        idx, test_size=(1 - TRAIN_RATIO), stratify=labels, random_state=SEED)
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5, stratify=labels[temp_idx], random_state=SEED)
    return train_idx, val_idx, test_idx


def chrono_split(order):
    n = len(order)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * 0.15)
    return order[:n_train], order[n_train:n_train + n_val], order[n_train + n_val:]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "anomaly_precision": p, "anomaly_recall": r, "anomaly_f1": f,
        "macro_precision": pm, "macro_recall": rm, "macro_f1": fm,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def run_split(name, texts, labels, ids, train_idx, val_idx, test_idx):
    print(f"\n[{name}] train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} "
          f"| anomalies train/val/test = {labels[train_idx].sum()}/{labels[val_idx].sum()}/{labels[test_idx].sum()}")
    t0 = time.time()
    vec = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), min_df=2,
                          max_features=200_000, sublinear_tf=True, dtype=np.float32)
    X_train = vec.fit_transform([texts[i] for i in train_idx])
    X_val = vec.transform([texts[i] for i in val_idx])
    X_test = vec.transform([texts[i] for i in test_idx])
    y_train, y_val, y_test = labels[train_idx], labels[val_idx], labels[test_idx]
    t_vec = time.time() - t0

    best = None
    for c in C_GRID:
        clf = LogisticRegression(C=c, class_weight="balanced", solver="liblinear", max_iter=2000)
        clf.fit(X_train, y_train)
        f1 = metrics(y_val, clf.predict(X_val))["macro_f1"]
        print(f"  C={c:<5} val macro F1={f1:.5f}")
        if best is None or f1 > best[0]:
            best = (f1, c, clf)

    _, c, clf = best
    t1 = time.time()
    prob = clf.predict_proba(X_test)[:, 1]
    test_m = metrics(y_test, (prob > 0.5).astype(int))
    t_inf = time.time() - t1
    print(f"  [OK] best C={c} | test anomaly P/R/F1 = "
          f"{test_m['anomaly_precision']:.5f} / {test_m['anomaly_recall']:.5f} / {test_m['anomaly_f1']:.5f} "
          f"| macro F1 = {test_m['macro_f1']:.5f} | FP={test_m['fp']} FN={test_m['fn']}")
    return {
        "split": name, "best_C": c, "n_features": len(vec.vocabulary_),
        "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx),
        "test_anomalies": int(y_test.sum()),
        "vectorize_seconds": round(t_vec, 1), "test_inference_seconds": round(t_inf, 2),
        "test": test_m,
        "_preds": {"ids": [ids[i] for i in test_idx], "labels": y_test.tolist(), "prob_anomaly": prob.tolist()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["BGL", "HDFS"], required=True)
    ap.add_argument("--split", choices=["random", "chrono", "both"], default="both")
    args = ap.parse_args()

    texts, labels, order, ids = load_bgl() if args.dataset == "BGL" else load_hdfs()
    print(f"[OK] {args.dataset}: {len(texts)} sessions, {labels.sum()} anomalous ({labels.mean():.2%})")

    results = []
    if args.split in ("random", "both"):
        results.append(run_split("random", texts, labels, ids, *random_split(labels)))
    if args.split in ("chrono", "both"):
        results.append(run_split("chrono", texts, labels, ids, *chrono_split(order)))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = f"{datetime.now():%Y%m%d_%H%M%S}"
    for r in results:
        with open(OUT_DIR / f"tfidf_lr_preds_{args.dataset}_{r['split']}_{ts}.json", "w", encoding="utf-8") as f:
            json.dump(r.pop("_preds"), f)
    out = OUT_DIR / f"tfidf_lr_{args.dataset}_{ts}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"model": "TF-IDF (word 1-2 gram) + LogisticRegression",
                   "dataset": args.dataset, "n_sessions": len(texts),
                   "n_anomalous": int(labels.sum()), "seed": SEED, "results": results},
                  f, indent=2, default=float)
    print(f"\n[OK] saved {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
