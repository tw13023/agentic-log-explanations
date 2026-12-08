"""RQ2 sample: signature-stratified sample of explained anomalies (the notebook 11 procedure). No LLM.

Procedure (notebooks/11_rq2_rag_ablation.ipynb, cells 20 and 37): random.seed(42); group the full-run records by
normalized_signature in record order; for each group draw n = min(len, max(1, int(len / N * 200))) records with
random.sample; then keep only true anomalies (label 1): the notebook matched the draw against the test anomalies,
which drops sampled Screener false positives. Each dataset is drawn after its own random.seed(42).

The legacy full runs were written sequentially, in test-split order. The Round 3 runs were written by 8 parallel
workers, so their record order is arbitrary; for a deterministic draw the records are put in test-split order
(the order of <run dir>/screener_outputs.jsonl) before sampling.

Usage:
  python pipelines/build_rq2_sample.py --check-legacy      # must reproduce the Round 2 sample (388 + 245)
  python pipelines/build_rq2_sample.py --split-protocol screener \
      --run-dir-bgl results/round3_runs/BGL_screener_alllinlog_full \
      --run-dir-hdfs results_HDFS/round3_runs/HDFS_screener_alllinlog_full
Output (screener): results/rq2_fair_screener/rq2_sample.json  {"BGL": [ids], "HDFS": [ids], "_meta": {...}}
R3.2 runs: --out results/r32_judge/<split>_<screener>/rq2_sample.json (an existing different sample is never overwritten)
"""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))
from split_artifacts import add_split_args, artifacts, require, run_dir_for  # noqa: E402

SAMPLE_SIZE = 200
LEGACY_NORAG = {"BGL": ROOT / "results" / "ablation_no_rag_BGL.jsonl",
                "HDFS": ROOT / "results_HDFS" / "ablation_no_rag_HDFS.jsonl"}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def draw(records):
    random.seed(42)
    groups = defaultdict(list)
    for r in records:
        groups[r.get("normalized_signature", "unknown")].append(r)
    sampled = []
    for recs in groups.values():
        n = min(len(recs), max(1, int(len(recs) / len(records) * SAMPLE_SIZE)))
        sampled.extend(random.sample(recs, n))
    return [r["session_id"] for r in sampled if int(r.get("label", 1)) == 1], len(groups)


def main():
    ap = argparse.ArgumentParser(description="RQ2 signature-stratified sample")
    add_split_args(ap)
    ap.add_argument("--check-legacy", action="store_true")
    ap.add_argument("--out", default=None, help="sample file (default results/rq2_fair_<protocol>/rq2_sample.json); "
                    "R3.2 runs use results/r32_judge/<split>_<screener>/rq2_sample.json")
    args = ap.parse_args()

    if args.check_legacy:
        ok = True
        for ds in ("BGL", "HDFS"):
            ids, n_sig = draw(read_jsonl(artifacts(ds, "legacy")["full_run"]))
            want = {r["session_id"] for r in read_jsonl(LEGACY_NORAG[ds])}
            same = set(ids) == want
            ok &= same
            print(f"[{'OK' if same else 'FAIL'}] {ds}: drew {len(ids)} over {n_sig} signatures; "
                  f"Round 2 sample {len(want)}; identical: {same}")
        sys.exit(0 if ok else 1)

    out = {"_meta": {"split_protocol": args.split_protocol, "procedure": "notebook 11 cells 20/37, seed 42, "
                     "SAMPLE_SIZE 200, records in test-split order", "runs": {}}}
    for ds in ("BGL", "HDFS"):
        art = artifacts(ds, args.split_protocol, run_dir_for(args, ds))
        recs = {r["session_id"]: r for r in read_jsonl(require(art, "full_run", ds))}
        order = [json.loads(line)["session_id"] for line in open(require(art, "screener_outputs", ds), encoding="utf-8")
                 if line.strip()]
        records = [recs[s] for s in order if s in recs]
        assert len(records) == len(recs), f"{ds}: run records missing from screener_outputs.jsonl"
        ids, n_sig = draw(records)
        out[ds] = ids
        out["_meta"]["runs"][ds] = str(art["full_run"])
        top = Counter(recs[s]["normalized_signature"] for s in ids).most_common(3)
        print(f"[OK] {ds}: {len(ids)} sessions over {n_sig} signatures (of {len(records)} explained); top {top}")
    path = (Path(args.out).resolve() if args.out
            else ROOT / "results" / f"rq2_fair_{args.split_protocol}" / "rq2_sample.json")
    if path.exists():
        old = json.load(open(path, encoding="utf-8"))
        if any(old.get(ds) != out[ds] for ds in ("BGL", "HDFS")):
            sys.exit(f"[FAIL] {path} exists with a different sample; never redraw a sample in use")
        print(f"[OK] {path} unchanged")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"[OK] wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
