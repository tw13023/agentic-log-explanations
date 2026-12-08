"""
Offline tests for sample_claims.py, design fixed-blocks-v2 (action plan 7.3, 20.3 F4). Synthetic data only.

Usage:
  ~/miniforge3/envs/llm/bin/python pipelines/r2_judge_validation/test_sampling.py
"""

import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sample_claims as sc  # noqa: E402

failures = 0


def check(name, cond, detail=""):
    global failures
    failures += not cond
    print(f"[{'OK' if cond else 'FAIL'}] {name}" + (f" ({detail})" if detail and not cond else ""))


def frame(n_bgl, n_hdfs):
    inv = []
    for ds, n in (("BGL", n_bgl), ("HDFS", n_hdfs)):
        for k in range(n):
            sid = f"{ds}_{k:04d}"
            for cond in ["rag_on", "c1_norag_e0only"] + (["c6_no_structural"] if ds == "HDFS" else []):
                for i, t in enumerate(("observation", "pattern_match", "contrast")):
                    inv.append({"claim_id": f"{ds}|{cond}|{sid}|{i}", "dataset": ds, "condition": cond,
                                "session_id": sid, "type": t, "summary_mention": k % 3 == 0,
                                "genuine_summary_citation_slots": ["E5"] if k % 5 == 0 else [],
                                "published_decision": "YES" if k % 2 else "NO"})
    return inv


inv = frame(150, 140)
excluded = {("BGL", "BGL_0000"), ("BGL", "BGL_0001"), ("HDFS", "HDFS_0003")}
claims, strata = sc.draw(inv, excluded)
ids = [c["claim_id"] for c in claims]
check("350 unique claims; 90 C6 counterparts", len(ids) == len(set(ids)) == 350 and
      sum(c["condition"] == "c6_no_structural" for c in claims) == 90)
check("no HDFS pattern-match mention quota (design has no mention field in selection)",
      all("mention" not in s["stratum"] for s in strata))
check("excluded sessions never drawn", not any((c["dataset"], c["session_id"]) in excluded for c in claims))
for ds in ("BGL", "HDFS"):
    sess = [c["session_id"] for c in claims if c["dataset"] == ds and c["condition"] != "c6_no_structural"]
    check(f"{ds}: the four blocks use 130 disjoint sessions", len(sess) == len(set(sess)) == 130)
check("every HDFS RAG-on claim has its C6 claim of the same session and type",
      {(c["session_id"], c["type"]) for c in claims if c["dataset"] == "HDFS" and c["condition"] == "rag_on"} ==
      {(c["session_id"], c["type"]) for c in claims if c["condition"] == "c6_no_structural"})
want = {("BGL", "rag_on", "contrast"): (50, 148), ("BGL", "c1_norag_e0only", "contrast"): (40, 148),
        ("HDFS", "rag_on", "pattern_match"): (20, 139), ("HDFS", "c6_no_structural", "observation"): (20, 139)}
got = {(c["dataset"], c["condition"], c["type"]): (c["inclusion_prob"]["num"], c["inclusion_prob"]["den"])
       for c in claims}
check("stored inclusion probabilities are exact n/N_dataset (C6 inherits)", all(got[k] == v for k, v in want.items()),
      {k: got[k] for k in want})
flipped = [dict(r, published_decision="NO" if r["published_decision"] == "YES" else "YES",
                genuine_summary_citation_slots=[]) for r in inv]
check("selection ignores judge decisions and cited-summary flags", sc.draw(flipped, excluded)[0] == claims)

# Marginal inclusion: over many seeds each eligible BGL session enters the RAG-on contrast block with prob 50/N
small = frame(140, 140)
N = 140
hits = Counter()
R = 3000
for seed in range(R):
    cl, _ = sc.draw(small, set(), seed=seed)
    for c in cl:
        if c["dataset"] == "BGL" and c["condition"] == "rag_on" and c["type"] == "contrast":
            hits[c["session_id"]] += 1
freq = [hits[f"BGL_{k:04d}"] / R for k in range(N)]
mean = sum(freq) / N
check("simulated marginal inclusion matches 50/N (mean and spread)", abs(mean - 50 / N) < 1e-9 and
      max(abs(f - 50 / N) for f in freq) < 0.05, f"mean {mean:.4f} max dev {max(abs(f - 50 / N) for f in freq):.3f}")

try:
    sc.draw(frame(120, 140), set())
    check("a frame smaller than 130 sessions stops (no fallback)", False)
except SystemExit:
    check("a frame smaller than 130 sessions stops (no fallback)", True)

# Freeze once; refuse changed exclusions / code / inputs
with tempfile.TemporaryDirectory() as t:
    recon = Path(t) / "recon"
    recon.mkdir()
    (recon / "claims_inventory.jsonl").write_text("".join(json.dumps(r) + "\n" for r in inv), encoding="utf-8")
    (recon / "packets_v4.jsonl").write_text("{}\n", encoding="utf-8")
    keys = []
    for name in ("k1.json", "k2.json", "k3.json"):
        p = Path(t) / name
        p.write_text(json.dumps([{"ds": d, "sid": s} for d, s in sorted(excluded)]), encoding="utf-8")
        keys.append(p)
    out = Path(t) / "sample"
    s1 = sc.freeze(recon, out, keys=keys)
    raw1 = (out / "sample.json").read_bytes()
    s2 = sc.freeze(recon, out, keys=keys)
    check("second call reuses the frozen sample without redrawing", (out / "sample.json").read_bytes() == raw1
          and s2["claims"] == s1["claims"])
    check("frozen identity pins design, seed, code hash, exclusions and key hashes",
          all(k in s1["identity"] for k in ("design", "seed", "code_sha256", "excluded_sessions",
                                            "exposure_key_sha256", "claims_inventory_sha256")))
    keys[0].write_text(json.dumps([{"ds": "BGL", "sid": "BGL_0099"}]), encoding="utf-8")
    try:
        sc.freeze(recon, out, keys=keys)
        check("changed exclusion keys are refused", False)
    except SystemExit:
        check("changed exclusion keys are refused", True)
    keys[0].write_text(json.dumps([{"ds": d, "sid": s} for d, s in sorted(excluded)]), encoding="utf-8")
    d = json.loads(raw1)
    d["identity"]["code_sha256"] = "0" * 64
    (out / "sample.json").write_text(json.dumps(d), encoding="utf-8")
    try:
        sc.freeze(recon, out, keys=keys)
        check("a sample frozen by different sampler code is refused", False)
    except SystemExit:
        check("a sample frozen by different sampler code is refused", True)

print(f"[{'OK' if not failures else 'FAIL'}] {failures} failures")
sys.exit(1 if failures else 0)
