"""RQ2 retrieval checks on a full run (paper Table 15 and the train-only vs full-corpus check of Section 4.5.2). No LLM.

Script form of notebooks/11_rq2_rag_ablation.ipynb phases 0 and 1, with the same definitions:
  Phase 0  Context Precision@4 over E1-E4 (relevant = E1-E4 cited by any claim) and evidence utilization
           (fraction of E1-E4 cited), over all explained sessions; VPR from the run.
  Phase 1  100 test anomalies with a full-run record (random.seed(42), random.sample over the loader's test order).
           Their E1-E4/E5 from the run (train-only corpus) are compared with BM25 mixed retrieval
           (top-4 anomaly + top-1 normal, exclude_self) over an evidence store built from ALL sessions of the split
           (no signature cards, as in notebook 11).

The legacy protocol reproduces inputs/rq2/{bgl,hdfs}_rq2_results.json phase0/phase1.

Usage:
  python pipelines/rq2_retrieval_checks.py                       # legacy
  python pipelines/rq2_retrieval_checks.py --split-protocol screener \
      --run-dir-bgl results/round3_runs/BGL_screener_alllinlog_full \
      --run-dir-hdfs results_HDFS/round3_runs/HDFS_screener_alllinlog_full

Outputs: results/rq2/retrieval_checks_[<protocol>_]<timestamp>.{json,txt}
"""

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipelines"))

from split_artifacts import add_split_args, artifacts, require, run_dir_for  # noqa: E402
from src.data_loader import BGLDataLoader, HDFSDataLoader  # noqa: E402
from src.evidence_store import EvidenceStore  # noqa: E402
from src.retriever import Retriever  # noqa: E402

OUT_DIR = ROOT / "results" / "rq2"
SAMPLE_N = 100
ANOM = [f"E{i}" for i in range(1, 5)]


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def loader_for(ds, protocol):
    if ds == "BGL":
        return BGLDataLoader(log_file=str(ROOT / "logs" / "BGL.log"), windows_size=10, step_size=10,
                             train_ratio=0.7, split_protocol=protocol).load()
    return HDFSDataLoader(log_file=str(ROOT / "logs" / "HDFS.log"),
                          label_file=str(ROOT / "logs" / "anomaly_label_HDFS.csv"),
                          train_ratio=0.7, split_protocol=protocol).load()


def phase0(rows):
    cps, utils = [], []
    for r in rows:
        emap = r["evidence_id_mapping"]
        ranked = [e for e in ANOM if e in emap]
        if not ranked:
            continue
        cited = {e for c in r["explanation"].get("claims", []) for e in c.get("evidence_ids", [])
                 if e in ANOM and e in emap}
        hits, psum = 0, 0.0
        for k, e in enumerate(ranked, 1):
            if e in cited:
                hits += 1
                psum += hits / k
        cps.append(psum / hits if hits else 0.0)
        utils.append(len(cited) / len(ranked))
    return {"n_sessions": len(cps), "context_precision_at_4_mean": float(np.mean(cps)),
            "context_precision_at_4_std": float(np.std(cps, ddof=1)), "evidence_utilization": float(np.mean(utils)),
            "verification_pass_rate": sum(1 for r in rows if r["verification_passed"]) / len(rows)}


def phase1(ds, protocol, rows, store_path):
    loader = loader_for(ds, protocol)
    rec = {r["session_id"]: r for r in rows}
    eligible = [s for s in loader.get_test() if s.label == 1 and s.session_id in rec]
    random.seed(42)
    sample = random.sample(eligible, min(SAMPLE_N, len(eligible)))

    train_ids = {d.evidence_id for d in EvidenceStore(ds).load(str(store_path)).documents}
    whole = EvidenceStore(ds)
    whole.build_from_sessions(loader.get_sessions(), show_progress=False)
    retriever = Retriever(whole, method="bm25").build_index()

    per = []
    for s in sample:
        emap = rec[s.session_id]["evidence_id_mapping"]
        tr_anom = [emap[e] for e in ANOM if e in emap]
        tr_norm = emap.get("E5")
        hits = retriever.retrieve_for_session_mixed(s, top_k_anomaly=4, top_k_normal=1, exclude_self=True)
        wh_anom = [h.evidence_id for h in hits if h.metadata.get("label") == 1]
        wh_norm = [h.evidence_id for h in hits if h.metadata.get("label") == 0]
        per.append({"session_id": s.session_id,
                    "anomaly_overlap_4": len(set(tr_anom) & set(wh_anom)),
                    "top1_match": bool(tr_anom and wh_anom and tr_anom[0] == wh_anom[0]),
                    "normal_match": bool(tr_norm is not None and wh_norm and tr_norm == wh_norm[0]),
                    "new_docs_in_top4": sum(1 for e in wh_anom if e not in train_ids)})
    ov = np.array([p["anomaly_overlap_4"] for p in per])
    return {"train_corpus_size": len(train_ids), "whole_corpus_size": len(whole.documents), "n_compared": len(per),
            "anomaly_overlap_rate": float(ov.mean() / 4),
            "top1_anomaly_match_rate": float(np.mean([p["top1_match"] for p in per])),
            "e5_normal_match_rate": float(np.mean([p["normal_match"] for p in per])),
            "new_docs_in_top4_mean": float(np.mean([p["new_docs_in_top4"] for p in per])),
            "overlap_distribution": {str(k): int((ov == k).sum()) for k in range(5)},
            "sample_session_ids": [p["session_id"] for p in per]}


def report(res):
    out = ["RQ2 retrieval checks (Table 15 and train-only vs full-corpus retrieval)", ""]
    for ds in ("BGL", "HDFS"):
        p0, p1 = res[ds]["phase0"], res[ds]["phase1"]
        out += [f"== {ds}",
                f"  sessions {p0['n_sessions']:,}; VPR {p0['verification_pass_rate']:.1%}; "
                f"Context Precision@4 {p0['context_precision_at_4_mean']:.3f} (sd {p0['context_precision_at_4_std']:.3f}); "
                f"evidence utilization {p0['evidence_utilization']:.3f}",
                f"  corpus: train-only {p1['train_corpus_size']:,} docs, "
                f"whole {p1['whole_corpus_size']:,} docs; compared {p1['n_compared']} test anomalies",
                f"  E1-E4 overlap {p1['anomaly_overlap_rate']:.2%} (changed {1 - p1['anomaly_overlap_rate']:.2%}); "
                f"top-1 match {p1['top1_anomaly_match_rate']:.0%}; E5 match {p1['e5_normal_match_rate']:.0%}; "
                f"new docs in top-4 {p1['new_docs_in_top4_mean']:.2f}",
                f"  overlap distribution (k/4: sessions) {p1['overlap_distribution']}", ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description="RQ2 retrieval checks (Table 15, corpus scope)")
    add_split_args(ap)
    args = ap.parse_args()
    res = {}
    for ds in ("BGL", "HDFS"):
        art = artifacts(ds, args.split_protocol, run_dir_for(args, ds))
        rows = load_jsonl(require(art, "full_run", ds))
        print(f"[{ds}] phase 0 on {len(rows):,} sessions; phase 1 (builds the whole-corpus BM25 index)")
        res[ds] = {"phase0": {"dataset": ds, **phase0(rows)},
                   "phase1": phase1(ds, args.split_protocol, rows, art["evidence_store"]),
                   "source": art["tag"]}
    res["_sources"] = {"split_protocol": args.split_protocol}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"retrieval_checks_{'' if args.split_protocol == 'legacy' else args.split_protocol + '_'}{ts}"
    with open(OUT_DIR / f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    txt = report(res)
    (OUT_DIR / f"{stem}.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print(f"[OK] results/rq2/{stem}.{{json,txt}}")


if __name__ == "__main__":
    main()
