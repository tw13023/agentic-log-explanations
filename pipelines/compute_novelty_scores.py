"""BM25 novelty scores for gating (paper Section 4.6, Novelty and Combined strategies). No LLM.

bm25_max(x) = highest BM25 score of session x against the train-only evidence store (session documents only, no
signature cards), with retrieve_for_session(top_k=5, exclude_self=True) and a query WITHOUT the HDFS structural
summary. This is the definition of notebooks/07_gating_analysis.ipynb compute_bm25_scores(), which produced the
legacy caches results/bm25_scores_BGL.json and results_HDFS/bm25_scores_HDFS.json (2026-02-25/26) before
retrieve_for_session() began appending the structural summary (commit 208586c). Round 3 keeps this definition so
that only the split changes, and the HDFS structural tags (a domain prior, paper Section 3) stay out of gating.
BGL has no structural summary, so its scores are the same either way.

Usage:
  # unified split: writes <run dir>/bm25_scores.json for every session of the run
  python pipelines/compute_novelty_scores.py --split-protocol screener --dataset BGL \
      --run-dir results/round3_runs/BGL_screener_alllinlog_full
  # legacy check: recompute N sessions of the frozen run and compare with the legacy cache (writes nothing)
  python pipelines/compute_novelty_scores.py --dataset BGL --check-legacy 200
"""

import argparse
import json
import multiprocessing as mp
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipelines"))

from split_artifacts import add_split_args, artifacts, require  # noqa: E402
from src.data_loader import BGLDataLoader, HDFSDataLoader  # noqa: E402
from src.evidence_store import EvidenceStore  # noqa: E402
from src.retriever import BM25Retriever  # noqa: E402

_RETRIEVER = None
_SESSIONS = None


def loader_for(ds, protocol):
    if ds == "BGL":
        return BGLDataLoader(log_file=str(ROOT / "logs" / "BGL.log"), windows_size=10, step_size=10,
                             train_ratio=0.7, split_protocol=protocol).load()
    return HDFSDataLoader(log_file=str(ROOT / "logs" / "HDFS.log"),
                          label_file=str(ROOT / "logs" / "anomaly_label_HDFS.csv"),
                          train_ratio=0.7, split_protocol=protocol).load()


def _score(sid):
    s = _SESSIONS.get(sid)
    if s is None:
        return sid, 0.0
    hits = _RETRIEVER.retrieve_for_session(s, top_k=5, exclude_self=True)
    return sid, max(h.score for h in hits) if hits else 0.0


def _save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    tmp.replace(path)


def compute(ds, protocol, store_path, session_ids, workers, checkpoint=None):
    """Scores session_ids. With a checkpoint path (sequential mode only), progress is saved every 500 sessions and
    a rerun resumes from it."""
    global _RETRIEVER, _SESSIONS
    _SESSIONS = {s.session_id: s for s in loader_for(ds, protocol).get_sessions()}
    missing = [sid for sid in session_ids if sid not in _SESSIONS]
    if missing:
        raise SystemExit(f"[FAIL] {len(missing)} run sessions are not sessions of the {protocol!r} loader")
    es = EvidenceStore(ds).load(str(store_path))
    _RETRIEVER = BM25Retriever(evidence_store=es)
    # Novelty query = session lines only (see the module docstring)
    _RETRIEVER.normalizer.structural_summary = lambda session: None
    _RETRIEVER.build_index()
    print(f"[{ds}] store {len(es.documents):,} docs; scoring {len(session_ids):,} sessions with {workers} workers",
          flush=True)
    if workers <= 1:
        out = {}
        if checkpoint is not None and checkpoint.exists():
            wanted = set(session_ids)
            out = {k: v for k, v in json.load(open(checkpoint, encoding="utf-8")).items() if k in wanted}
            print(f"  [RESUME] {len(out):,} sessions from {checkpoint}", flush=True)
        for i, sid in enumerate(session_ids, 1):
            if sid not in out:
                out[sid] = _score(sid)[1]
            if i % 500 == 0 or i == len(session_ids):
                print(f"  {i:,}/{len(session_ids):,}", flush=True)
                if checkpoint is not None:
                    _save_json(checkpoint, out)
        return {sid: out[sid] for sid in session_ids}
    # Forked workers start sharing the index, but reference counting gradually copies its pages into each
    # worker, so memory can grow toward workers x index size (this exhausted WSL memory on 2026-12-06).
    with mp.get_context("fork").Pool(workers) as pool:
        out = dict(pool.imap(_score, session_ids, chunksize=8))
    return {sid: out[sid] for sid in session_ids}


def main():
    ap = argparse.ArgumentParser(description="BM25 novelty scores for gating")
    add_split_args(ap, per_dataset_run_dirs=False)
    ap.add_argument("--dataset", choices=["BGL", "HDFS"], required=True)
    ap.add_argument("--workers", type=int, default=1,
                    help="1 = sequential (default); more workers multiply memory use, see compute()")
    ap.add_argument("--check-legacy", type=int, default=0, metavar="N",
                    help="recompute N random sessions of the legacy run and compare with the legacy cache")
    args = ap.parse_args()
    ds = args.dataset

    if args.check_legacy:
        art = artifacts(ds, "legacy")
        cache = json.load(open(art["bm25_scores"], encoding="utf-8"))
        with open(art["full_run"], encoding="utf-8") as f:
            run_ids = [json.loads(line)["session_id"] for line in f if line.strip()]
        # A few run sessions are absent from the legacy cache; the gating simulation scores them as 0.
        ids = [s for s in run_ids if s in cache]
        print(f"[{ds}] {len(run_ids) - len(ids)} run sessions are absent from the legacy cache; not compared")
        ids = random.Random(42).sample(ids, args.check_legacy)
        new = compute(ds, "legacy", art["evidence_store"], ids, args.workers)
        diff = max(abs(new[s] - cache[s]) for s in ids)
        ok = diff < 1e-6
        print(f"[{'OK' if ok else 'FAIL'}] {ds}: {len(ids)} legacy sessions, max |new - cached| = {diff:.3g}")
        sys.exit(0 if ok else 1)

    art = artifacts(ds, args.split_protocol, args.run_dir)
    run_jsonl, out_path = require(art, "full_run", ds), require(art, "bm25_scores", ds)
    with open(run_jsonl, encoding="utf-8") as f:
        ids = [json.loads(line)["session_id"] for line in f if line.strip()]
    checkpoint = out_path.with_suffix(".partial.json")
    scores = compute(ds, args.split_protocol, art["evidence_store"], ids, args.workers, checkpoint=checkpoint)
    _save_json(out_path, scores)
    checkpoint.unlink(missing_ok=True)
    vals = list(scores.values())
    print(f"[OK] {out_path}: {len(vals):,} scores; min {min(vals):.2f}, mean {sum(vals) / len(vals):.2f}, "
          f"max {max(vals):.2f}; zero scores {sum(v == 0 for v in vals)}")


if __name__ == "__main__":
    main()
