"""Build and cache the train-only evidence store of a split protocol (the cache explain_all.py reuses). No LLM.

Writes results/evidence_store_BGL_<protocol>.json or results_HDFS/evidence_store_HDFS_<protocol>.json (the path of
pipelines/split_artifacts.py) and checks that its session documents are exactly the train split. Refuses to
overwrite an existing cache.

Usage:
  python pipelines/build_evidence_store.py --split-protocol chrono --dataset BGL
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipelines"))
from split_artifacts import artifacts  # noqa: E402
from src.data_loader import BGLDataLoader, HDFSDataLoader  # noqa: E402
from src.evidence_store import build_evidence_store  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Train-only evidence store for a split protocol")
    ap.add_argument("--split-protocol", choices=["screener", "chrono"], required=True)
    ap.add_argument("--dataset", choices=["BGL", "HDFS"], required=True)
    a = ap.parse_args()
    out = artifacts(a.dataset, a.split_protocol)["evidence_store"]
    if out.exists():
        raise SystemExit(f"[FAIL] {out.relative_to(ROOT)} exists; refusing to overwrite")
    loader = (BGLDataLoader(log_file=str(ROOT / "logs/BGL.log"), windows_size=10, step_size=10,
                            split_protocol=a.split_protocol) if a.dataset == "BGL" else
              HDFSDataLoader(log_file=str(ROOT / "logs/HDFS.log"), label_file=str(ROOT / "logs/anomaly_label_HDFS.csv"),
                             split_protocol=a.split_protocol)).load()
    tmp = out.with_suffix(".tmp.json")
    store = build_evidence_store(loader, a.dataset, save_path=str(tmp))
    train = {s.session_id for s in loader.get_train()}
    docs = {d.session_id for d in store.get_documents_by_type("session")}
    if docs != train:
        raise SystemExit(f"[FAIL] store sessions != train split ({len(docs - train)} extra, {len(train - docs)} missing)")
    tmp.replace(out)
    print(f"[OK] {out.relative_to(ROOT)}: {len(docs):,} documents = the {a.split_protocol} train split")


if __name__ == "__main__":
    main()
