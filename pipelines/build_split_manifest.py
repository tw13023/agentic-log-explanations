"""Build and verify the unified (Screener) train/val/test split used by every Round 3 experiment.

For each dataset this script
  1. loads the sessions with src/data_loader.py (split_protocol="screener"),
  2. recomputes the split with an independent copy of the Screener training notebook's code
     (screener_training/allinlog_*_GPT4BPE.ipynb) and asserts that both assign every session identically,
  3. asserts that the per-class split counts equal the counts printed in the notebook's stored output,
  4. asserts that train/val/test are disjoint and that the evidence store holds train sessions only,
  5. checks that split_protocol="legacy" still reproduces the frozen Round 1/2 full runs and measures how the
     legacy test set overlaps the unified split,
  6. writes results/splits/{DATASET}_screener_split_manifest.csv.gz plus a JSON summary.

No model, GPU, or LLM is needed. Usage:
    python pipelines/build_split_manifest.py [--datasets BGL HDFS] [--skip-evidence-store]
    python pipelines/build_split_manifest.py --protocol chrono [--datasets BGL HDFS] [--skip-evidence-store]

--protocol chrono (R3.2, task T7) checks split_protocol="chrono" instead: its test sessions (ids, order, labels) equal
the test sets of the chronological AllLinLog run (results/screener_chrono/<DS>/test_probs_*.json) and of the
chronological TF-IDF + LR run (results/baselines/tfidf_lr_preds_<DS>_chrono_*.json); the splits are disjoint and in
time order; the evidence store is train-only. Writes results/splits/{DATASET}_chrono_split_{manifest.csv.gz,summary.json}.
"""

import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import BGLDataLoader, HDFSDataLoader  # noqa: E402
from src.evidence_store import build_evidence_store  # noqa: E402

LOG_DIR = REPO_ROOT / "logs"
OUT_DIR = REPO_ROOT / "results" / "splits"
NOTEBOOKS = {
    "BGL": REPO_ROOT / "screener_training" / "allinlog_BGL_inMem_GPT4BPE.ipynb",
    "HDFS": REPO_ROOT / "screener_training" / "allinlog_HDFS_inMEM_GPT4BPE.ipynb",
}
FROZEN_RUNS = {
    "BGL": REPO_ROOT / "inputs" / "FullRunExplained" / "explanations_BGL_20260313_002116.jsonl",
    "HDFS": REPO_ROOT / "inputs" / "FullRunExplained" / "explanations_HDFS_20260311_230513.jsonl",
}
SPLITS = ("train", "val", "test")


def notebook_reference_split(dataset):
    """Session id -> split, computed with the notebook's literal session order, labels and train_test_split calls."""
    if dataset == "BGL":
        with open(LOG_DIR / "BGL.log", mode="r", encoding="utf8") as f:
            logs = [x.strip() for x in f]
        windows_size = step_size = 10
        items, labels = [], []
        for i in range(0, len(logs) - windows_size, step_size):
            label = 0
            for j in range(i, i + windows_size):
                if logs[j][0] != "-":
                    label = 1
            items.append(f"BGL_{i:08d}")
            labels.append(label)
        train, temp = train_test_split(items, test_size=(1 - 0.7), stratify=labels, random_state=42)
        label_of = dict(zip(items, labels))
        val, test = train_test_split(temp, test_size=0.5, stratify=[label_of[s] for s in temp], random_state=42)
    else:
        import pandas as pd

        order = {}
        with open(LOG_DIR / "HDFS.log", mode="r", encoding="utf8") as f:
            for line in f:
                line = line.strip()
                tokens = line.split()
                if len(tokens) < 2:
                    continue
                try:
                    datetime.strptime(" ".join(tokens[:2]), "%y%m%d %H%M%S")
                except Exception:
                    continue
                blk_ids = list(set(re.findall(r"(blk_-?\d+)", line)))
                if len(blk_ids) != 1:
                    continue
                order.setdefault(blk_ids[0], None)
        label_df = pd.read_csv(LOG_DIR / "anomaly_label_HDFS.csv", engine="c", na_filter=False).set_index("BlockId")
        label_mapping = label_df["Label"].to_dict()
        items = [f"HDFS_{b}" for b in order]
        labels = [1 if label_mapping.get(b, "Normal") == "Anomaly" else 0 for b in order]
        train, temp, _, temp_labels = train_test_split(
            items, labels, test_size=(1 - 0.7), stratify=labels, random_state=42
        )
        val_relative = 0.15 / (0.15 + 0.15)
        val, test, _, _ = train_test_split(
            temp, temp_labels, test_size=(1 - val_relative), stratify=temp_labels, random_state=42
        )
    return {sid: name for name, part in zip(SPLITS, (train, val, test)) for sid in part}


def notebook_printed_counts(dataset):
    """(normal, anomalous) per split as printed by the training run, before oversampling."""
    nb = json.loads(NOTEBOOKS[dataset].read_text(encoding="utf-8"))
    text = "".join("".join(o.get("text", "")) for o in nb["cells"][2].get("outputs", []))
    found = {}
    for name, key in (("Train", "train"), ("Validation", "val"), ("Test", "test")):
        m = re.search(rf"{name} set => Normal: (\d+) \| Anomalous: (\d+)", text)
        if m is None:
            raise RuntimeError(f"[FAIL] {name} counts not found in {NOTEBOOKS[dataset].name} output")
        found[key] = (int(m.group(1)), int(m.group(2)))
    return found


def make_loader(dataset, protocol):
    if dataset == "BGL":
        return BGLDataLoader(
            log_file=str(LOG_DIR / "BGL.log"), windows_size=10, step_size=10, train_ratio=0.7,
            split_protocol=protocol,
        ).load()
    return HDFSDataLoader(
        log_file=str(LOG_DIR / "HDFS.log"), label_file=str(LOG_DIR / "anomaly_label_HDFS.csv"), train_ratio=0.7,
        split_protocol=protocol,
    ).load()


def ids_sha256(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def check(condition, message, report):
    status = "[OK]" if condition else "[FAIL]"
    print(f"  {status} {message}")
    report["checks"].append({"ok": bool(condition), "check": message})
    return condition


def verify(dataset, skip_evidence_store):
    print(f"\n=== {dataset} ===")
    report = {"dataset": dataset, "split_protocol": "screener", "created": datetime.now().isoformat(timespec="seconds"),
              "checks": []}

    loader = make_loader(dataset, "screener")
    split_of = {s.session_id: s.split for split in SPLITS for s in loader.get_sessions(split)}
    label_of = {s.session_id: s.label for s in loader.get_sessions()}
    ids = {name: {s.session_id for s in loader.get_sessions(name)} for name in SPLITS}

    reference = notebook_reference_split(dataset)
    check(split_of == reference, f"loader split == notebook-code split for all {len(reference):,} sessions", report)

    printed = notebook_printed_counts(dataset)
    counts = {name: (sum(label_of[i] == 0 for i in ids[name]), sum(label_of[i] == 1 for i in ids[name]))
              for name in SPLITS}
    check(counts == printed, f"per-class counts == notebook output {printed}", report)
    check(all(not (ids[a] & ids[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))),
          "train, val and test are pairwise disjoint", report)

    if not skip_evidence_store:
        store = build_evidence_store(loader, dataset)
        doc_sessions = {d.session_id for d in store.documents}
        check(doc_sessions <= ids["train"] and not (doc_sessions & (ids["val"] | ids["test"])),
              f"evidence store: {len(doc_sessions):,} source sessions, all train, none val/test", report)
        del store

    report["splits"] = {
        name: {"total": len(ids[name]), "normal": counts[name][0], "anomalous": counts[name][1],
               "sha256_sorted_ids": ids_sha256(ids[name])}
        for name in SPLITS
    }
    if dataset == "HDFS":
        unified_lines = {s.session_id: s.lines for s in loader.get_sessions()}
    del loader

    legacy = make_loader(dataset, "legacy")
    legacy_ids = {name: {s.session_id for s in legacy.get_sessions(name)} for name in SPLITS}
    frozen = [json.loads(line) for line in FROZEN_RUNS[dataset].open(encoding="utf-8")]
    frozen_queries = {r["session_id"] for r in frozen}
    frozen_evidence = {v[2:] for r in frozen for k, v in r.get("evidence_id_mapping", {}).items() if k != "E0"}
    check(frozen_queries <= legacy_ids["test"] and frozen_evidence <= legacy_ids["train"],
          f"legacy protocol reproduces the frozen run ({len(frozen_queries):,} queries in legacy test, "
          f"{len(frozen_evidence):,} cited evidence sessions in legacy train)", report)

    legacy_test = legacy_ids["test"]
    legacy_test_anom = {i for i in legacy_test if label_of.get(i) == 1}
    report["legacy_test_vs_unified"] = {
        name: {"all": len(legacy_test & ids[name]), "anomalous": len(legacy_test_anom & ids[name])} for name in SPLITS
    }
    report["legacy_test_vs_unified"]["legacy_test_total"] = len(legacy_test)
    report["legacy_test_vs_unified"]["legacy_test_anomalous"] = len(legacy_test_anom)
    report["frozen_queries_in_unified"] = dict(Counter(split_of.get(i, "absent") for i in frozen_queries))
    report["frozen_evidence_in_unified"] = dict(Counter(split_of.get(i, "absent") for i in frozen_evidence))

    if dataset == "HDFS":
        legacy_lines = {s.session_id: s.lines for s in legacy.get_sessions()}
        report["hdfs_session_content"] = {
            "unified_sessions": len(unified_lines),
            "legacy_sessions": len(legacy_lines),
            "sessions_with_different_lines": sum(unified_lines.get(k) != v for k, v in legacy_lines.items()),
            "frozen_queries_with_different_lines": sum(unified_lines.get(k) != legacy_lines[k] for k in frozen_queries),
        }
    del legacy

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = OUT_DIR / f"{dataset}_screener_split_manifest.csv.gz"
    with gzip.open(manifest, "wt", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["session_id", "split", "label"])
        for sid in sorted(split_of):
            writer.writerow([sid, split_of[sid], label_of[sid]])
    report["manifest"] = manifest.relative_to(REPO_ROOT).as_posix()
    report["manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    report["all_checks_ok"] = all(c["ok"] for c in report["checks"])
    summary = OUT_DIR / f"{dataset}_screener_split_summary.json"
    summary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  [OK] wrote {report['manifest']} and {summary.relative_to(REPO_ROOT).as_posix()}")
    return report["all_checks_ok"]


def verify_chrono(dataset, skip_evidence_store):
    import glob
    print(f"\n=== {dataset} (chrono) ===")
    report = {"dataset": dataset, "split_protocol": "chrono", "created": datetime.now().isoformat(timespec="seconds"),
              "checks": []}
    loader = make_loader(dataset, "chrono")
    parts = {name: loader.get_sessions(name) for name in SPLITS}
    ids = {name: {s.session_id for s in parts[name]} for name in SPLITS}
    conv = (lambda i: f"BGL_{int(i) * 10:08d}") if dataset == "BGL" else (lambda b: f"HDFS_{b}")
    refs = {"alllinlog": sorted(glob.glob(str(REPO_ROOT / f"results/screener_chrono/{dataset}/test_probs_*.json")))[-1],
            "tfidf_lr": sorted(glob.glob(str(REPO_ROOT / f"results/baselines/tfidf_lr_preds_{dataset}_chrono_*.json")))[-1]}
    test_ids = [s.session_id for s in parts["test"]]
    test_labels = [s.label for s in parts["test"]]
    for name, path in refs.items():
        d = json.load(open(path, encoding="utf-8"))
        check([conv(i) for i in d["ids"]] == test_ids and list(d["labels"]) == test_labels,
              f"test set == {name} chronological run ({Path(path).name}): ids in order and labels", report)
    check(all(not (ids[a] & ids[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))),
          "train, val and test are pairwise disjoint", report)
    key = (lambda s: s.metadata["start_idx"]) if dataset == "BGL" else (lambda s: s.metadata["first_ts"])
    check(max(map(key, parts["train"])) <= min(map(key, parts["val"])) and
          max(map(key, parts["val"])) <= min(map(key, parts["test"])), "train precedes val precedes test in time", report)
    if not skip_evidence_store:
        store = build_evidence_store(loader, dataset)
        doc_sessions = {d.session_id for d in store.documents}
        check(doc_sessions <= ids["train"], f"evidence store: {len(doc_sessions):,} source sessions, all train", report)
        del store
    report["splits"] = {name: {"total": len(ids[name]), "normal": sum(s.label == 0 for s in parts[name]),
                               "anomalous": sum(s.label == 1 for s in parts[name]), "sha256_sorted_ids": ids_sha256(ids[name])}
                        for name in SPLITS}
    report["references"] = {k: Path(v).relative_to(REPO_ROOT).as_posix() for k, v in refs.items()}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = OUT_DIR / f"{dataset}_chrono_split_manifest.csv.gz"
    with gzip.open(manifest, "wt", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["session_id", "split", "label"])
        for sid, sp, lab in sorted((s.session_id, s.split, s.label) for name in SPLITS for s in parts[name]):
            writer.writerow([sid, sp, lab])
    report["manifest"] = manifest.relative_to(REPO_ROOT).as_posix()
    report["manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    report["all_checks_ok"] = all(c["ok"] for c in report["checks"])
    summary = OUT_DIR / f"{dataset}_chrono_split_summary.json"
    summary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  [OK] wrote {report['manifest']} and {summary.relative_to(REPO_ROOT).as_posix()}")
    return report["all_checks_ok"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--protocol", choices=["screener", "chrono"], default="screener")
    parser.add_argument("--datasets", nargs="+", default=["BGL", "HDFS"], choices=["BGL", "HDFS"])
    parser.add_argument("--skip-evidence-store", action="store_true", help="skip the (slow) evidence-store check")
    args = parser.parse_args()
    fn = verify_chrono if args.protocol == "chrono" else verify
    ok = [fn(ds, args.skip_evidence_store) for ds in args.datasets]
    print("\n[OK] all checks passed" if all(ok) else "\n[FAIL] at least one check failed")
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
