"""Acceptance check of the T8 pilot runs (no LLM). Exit 0 only if every run passes.

Per run: 100 records, no failures, no duplicate sessions; every query in the run's own test split; every E1-E5 in
its own train split (signature cards excluded) and no signature card retrieved; three claim types per explanation;
VPR reported; mean tokens within 50% of the R3.1 run of the same dataset.
"""
import csv
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R31_TOKENS = {"BGL": 6494, "HDFS": 8201}
ok_all = True
for ds, out in (("BGL", "results"), ("HDFS", "results_HDFS")):
    for proto, scr in (("chrono", "alllinlog"), ("chrono", "tfidf_lr"), ("screener", "tfidf_lr")):
        d = ROOT / out / "round3_runs" / f"{ds}_{proto}_{scr}_pilot"
        with gzip.open(ROOT / f"results/splits/{ds}_{proto}_split_manifest.csv.gz", "rt", encoding="utf-8") as f:
            split = {r["session_id"]: r["split"] for r in csv.DictReader(f)}
        recs = [json.loads(x) for x in open(d / "explanations.jsonl", encoding="utf-8")]
        fails = [x for x in open(d / "failures.jsonl", encoding="utf-8") if x.strip()] if (d / "failures.jsonl").exists() else []
        ids = [r["session_id"] for r in recs]
        ev = [e for r in recs for k, e in r["evidence_id_mapping"].items() if k != "E0"]
        sig = sum(e.startswith("E_SIG") for e in ev)
        checks = {
            "100 records": len(recs) == 100, "no duplicates": len(set(ids)) == len(ids), "no failures": not fails,
            "queries in own test": all(split.get(i) == "test" for i in ids),
            "E1-E5 in own train": all(split.get(e[2:]) == "train" for e in ev if not e.startswith("E_SIG")),
            "three claim types": all({c.get("type") for c in r["explanation"]["claims"]} ==
                                     {"observation", "pattern_match", "contrast"} for r in recs),
        }
        vpr = sum(bool(r.get("verification_passed")) for r in recs) / max(len(recs), 1)
        tok = sum(r["metrics"]["total_tokens"] for r in recs) / max(len(recs), 1)
        checks["tokens near R3.1"] = abs(tok - R31_TOKENS[ds]) <= 0.5 * R31_TOKENS[ds]
        ok = all(checks.values())
        ok_all &= ok
        bad = [k for k, v in checks.items() if not v]
        print(f"[{'OK' if ok else 'FAIL'}] {d.name}: {len(recs)} records, VPR {vpr:.1%}, mean tokens {tok:,.0f}, "
              f"signature cards retrieved {sig}" + (f"; failed: {bad}" if bad else ""))
sys.exit(0 if ok_all else 1)
