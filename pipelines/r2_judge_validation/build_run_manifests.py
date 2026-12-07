"""
Round-2 judge validation: build immutable run manifests (no network, no database writes).

Runs (action plan 8.2, 18.2 Q13/Q14, 18.7, 19.4):
  Q13-J0-rep1   intentional replicate of J0 on the 323 genuinely cited-summary HDFS RAG-on claims.
                Group Q13: US$1, 323 attempts (no retry headroom), 5 minutes.
  R4-HDFS-full  HDFS RAG-on (J0, JC, JS-cited-v4, JA-gen-v4) and C6 (J0, JS-cited-v4; JA-gen-v4 is an alias)
                for all claims of the 245 matched sessions. Group R4: US$12, 60 minutes.
  R4-sampleJS   JS-cited-v4 for sampled audit claims not covered by R4-HDFS-full (built only with --sample, after the
                formal sample is frozen). Same group R4 and caps.

Observations are unique (payload SHA, replicate ID) within a run; identical payloads within one run are aliases of
one observation (for example JC = J0 when no summary is cited; C6 JA-gen = JS). Dispatch order is a seeded shuffle
fixed before any call, independent of outcomes, so policies are interleaved within the collection window.

Usage:
  python pipelines/r2_judge_validation/build_run_manifests.py --recon results/r2_judge_validation/<v4 run> \
      --runs Q13-J0-rep1 R4-HDFS-full [--sample <sample.json>]
  python pipelines/r2_judge_validation/build_run_manifests.py --round3 --recon results/r3_judge_validation/<run> \
      --runs Q13-J0-rep1 R4-HDFS-full R4-sampleJS --sample results/r3_judge_validation/sample/sample.json
--round3 (task T9): Round 3 claim sources (Round 3 full runs, results/rq2_fair_screener/), manifests under
results/r3_judge_validation/manifests/, Round 3 authorizations; the runs and policies are those of Round 2.
"""

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import templates as tp  # noqa: E402
from judge_runner import PRICE_IN, PRICE_OUT, PRICE_SOURCE  # noqa: E402

OUT_ROOT = REPO_ROOT / "results/r2_judge_validation/manifests"
ORDER_SEED = 20261117
MANIFEST_NAME = "manifest_v2.json"  # v1 (manifest.json, 17.8 caps) is kept unregistered as history
AUTH = {
    "Q13": "Author approval 2026-11-16 (plan 18.7, 19.1) with relaxed limits (21.1): Q13/R3 J0 replicate, hard cap "
           "US$2 additional, 323 attempts, 15 minutes cumulative; warnings at US$1 / 5 minutes; study ceiling US$40 "
           "(19.4). Conditional technical signoff 20.6 after F1-F3.",
    "R4": "Author approval 2026-11-16 (plan 18.7, 19.1) with relaxed limits (21.1): R4 full HDFS plus sampled JS, "
          "shared hard cap US$25 additional, 5,000 attempts, 120 minutes cumulative; warnings at US$12 / 60 minutes; "
          "study ceiling US$40 (19.4). Conditional technical signoff 20.6 after F1-F3.",
}
GROUPS = {"Q13": {"cap_usd": 2.0, "max_attempts": 323, "wall_minutes": 15, "warn_usd": 1.0, "warn_minutes": 5},
          "R4": {"cap_usd": 25.0, "max_attempts": 5000, "wall_minutes": 120, "warn_usd": 12.0, "warn_minutes": 60}}
CLAIM_SOURCES = {
    ("BGL", "rag_on"): "inputs/FullRunExplained/explanations_BGL_20260313_002116.jsonl",
    ("HDFS", "rag_on"): "inputs/FullRunExplained/explanations_HDFS_20260311_230513.jsonl",
}


FAIR_REL = "results/rq2_fair"


def configure_round3():
    global OUT_ROOT, FAIR_REL
    OUT_ROOT = REPO_ROOT / "results/r3_judge_validation/manifests"
    FAIR_REL = "results/rq2_fair_screener"
    CLAIM_SOURCES[("BGL", "rag_on")] = "results/round3_runs/BGL_screener_alllinlog_full/explanations.jsonl"
    CLAIM_SOURCES[("HDFS", "rag_on")] = "results_HDFS/round3_runs/HDFS_screener_alllinlog_full/explanations.jsonl"
    auth = ("Author approval 2026-12-07 (Round 3 task T9; inventory decisions 3 and 15): Round 2 judge-validation "
            "design rerun on the unified split; separate Round 3 study database and US$40 study ceiling.")
    AUTH["Q13"], AUTH["R4"] = auth + " Group Q13 caps as Round 2.", auth + " Group R4 caps as Round 2."


def claim_texts():
    out = {}
    for (ds, cond), rel in list(CLAIM_SOURCES.items()) + [((d, c), f"{FAIR_REL}/{d}/{c}.jsonl")
                                                         for d, c in (("BGL", "c1_norag_e0only"),
                                                                      ("HDFS", "c1_norag_e0only"),
                                                                      ("HDFS", "c6_no_structural"))]:
        for line in open(REPO_ROOT / rel, encoding="utf-8"):
            r = json.loads(line)
            for i, c in enumerate(r["explanation"]["claims"]):
                out[f"{ds}|{cond}|{r['session_id']}|{i}"] = c["claim"]
    return out


def build(run_id, group, items, recon, pk_rows, texts, enc, replicate_id=None, extra=None):
    """items = [(claim_id, policy)]; returns the manifest path."""
    obs, payloads = {}, {}
    for cid, pol in items:
        ev = pk_rows[cid][pol]
        if ev is None:
            raise SystemExit(f"[FAIL] no {pol} evidence for {cid}")
        p = tp.payload(pol, texts[cid], ev)
        ps = tp.payload_sha(p)
        payloads[ps] = p
        key = (ps, replicate_id)
        if key not in obs:
            est = len(enc.encode(tp.SYSTEM)) + len(enc.encode(p["messages"][1]["content"])) + 10
            obs[key] = {"obs_id": hashlib.sha256(f"{ps}|{replicate_id}".encode()).hexdigest()[:20],
                        "payload_sha": ps, "replicate_id": replicate_id, "aliases": [],
                        "est_input_tokens": est,
                        "est_cost_usd": round((est * 1.03 * PRICE_IN + 1 * PRICE_OUT) / 1e6, 7),
                        "worst_usd": round(((est * 1.5 + 100) * PRICE_IN + tp.MAX_COMPLETION_TOKENS * PRICE_OUT)
                                           / 1e6, 7)}
        render = {"J0": "legacy-J0", "JC": "legacy-JC", "JS-cited-v4": "JS-cited-v4",
                  "JA-gen-v4": "JA-gen-v4"}[pol]
        obs[key]["aliases"].append({"claim_id": cid, "policy": pol, "render_version": render})
    order = list(obs.values())
    random.Random(f"{ORDER_SEED}|{run_id}").shuffle(order)
    for i, o in enumerate(order):
        o["order_idx"] = i
    d = OUT_ROOT / run_id
    d.mkdir(parents=True, exist_ok=True)
    pf = d / "payloads.jsonl"
    body = "".join(json.dumps({"payload_sha": k, "payload": v}, ensure_ascii=False, sort_keys=True) + "\n"
                   for k, v in sorted(payloads.items()))
    manifest = {
        "run_id": run_id, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "group": {"group_id": group, **GROUPS[group], "authorization": AUTH[group]},
        "study_cap_usd": 40.0, "max_attempts_per_obs": 1 if group == "Q13" else 2,
        "settings": {"model": tp.MODEL, "temperature": tp.TEMPERATURE,
                     "max_completion_tokens": tp.MAX_COMPLETION_TOKENS},
        "expected_resolved_model": tp.EXPECTED_RESOLVED_MODEL, "template_versions": tp.template_versions(),
        "policy_templates": tp.POLICY_TEMPLATE, "price": {"in": PRICE_IN, "out": PRICE_OUT, "source": PRICE_SOURCE},
        "inputs": {"recon_dir": str(recon.relative_to(REPO_ROOT)),
                   "packets_v4_sha256": hashlib.sha256((recon / "packets_v4.jsonl").read_bytes()).hexdigest(),
                   "manifest_sha256": hashlib.sha256((recon / "manifest.json").read_bytes()).hexdigest(), **(extra or {})},
        "order_seed": f"{ORDER_SEED}|{run_id}", "payloads_file": "payloads.jsonl",
        "payloads_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "observations": order,
    }
    mp = d / MANIFEST_NAME
    text = json.dumps(manifest, ensure_ascii=False, indent=1)
    if mp.exists():
        old = json.loads(mp.read_text(encoding="utf-8"))
        old["created"] = manifest["created"]
        if json.dumps(old, ensure_ascii=False, indent=1) != text:
            raise SystemExit(f"[FAIL] {mp} exists with different content; build a new versioned run ID instead")
        print(f"[OK] {run_id}: existing manifest is identical; left unchanged")
        return mp
    if pf.exists() and pf.read_text(encoding="utf-8") != body:
        raise SystemExit(f"[FAIL] {pf} exists with different payloads; build a new versioned run ID instead")
    pf.write_text(body, encoding="utf-8")
    mp.write_text(text, encoding="utf-8")
    n_alias = sum(len(o["aliases"]) for o in order)
    print(f"[OK] {run_id}: {len(order)} observations ({n_alias} policy slots), "
          f"est ${sum(o['est_cost_usd'] for o in order):.4f}, worst ${sum(o['worst_usd'] for o in order):.4f}")
    return mp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recon", required=True, type=Path)
    ap.add_argument("--runs", nargs="+", required=True, choices=["Q13-J0-rep1", "R4-HDFS-full", "R4-sampleJS"])
    ap.add_argument("--sample", type=Path)
    ap.add_argument("--round3", action="store_true")
    a = ap.parse_args()
    if a.round3:
        configure_round3()
    recon = a.recon if a.recon.is_absolute() else REPO_ROOT / a.recon
    inv = [json.loads(x) for x in open(recon / "claims_inventory.jsonl", encoding="utf-8")]
    pk_rows = {}
    for x in open(recon / "packets_v4.jsonl", encoding="utf-8"):
        r = json.loads(x)
        pk_rows[r["claim_id"]] = r
    texts = claim_texts()
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    if "Q13-J0-rep1" in a.runs:
        items = [(r["claim_id"], "J0") for r in inv if r["dataset"] == "HDFS" and r["condition"] == "rag_on"
                 and r["genuine_summary_citation_slots"]]
        assert a.round3 or len(items) == 323, len(items)
        build("Q13-J0-rep1", "Q13", items, recon, pk_rows, texts, enc, replicate_id="Q13-rep1")
    if "R4-HDFS-full" in a.runs:
        items = []
        for r in inv:
            if r["dataset"] == "HDFS" and r["condition"] == "rag_on":
                items += [(r["claim_id"], p) for p in ("J0", "JC", "JS-cited-v4", "JA-gen-v4")]
            elif r["dataset"] == "HDFS" and r["condition"] == "c6_no_structural":
                items += [(r["claim_id"], p) for p in ("J0", "JS-cited-v4", "JA-gen-v4")]
        build("R4-HDFS-full", "R4", items, recon, pk_rows, texts, enc)
    if "R4-sampleJS" in a.runs:
        if not a.sample:
            raise SystemExit("[FAIL] R4-sampleJS needs --sample (the frozen formal sample); not available yet")
        s = json.loads(a.sample.read_text(encoding="utf-8"))
        covered = {r["claim_id"] for r in inv if r["dataset"] == "HDFS" and r["condition"] in
                   ("rag_on", "c6_no_structural")}
        items = [(c["claim_id"], "JS-cited-v4") for c in s["claims"] if c["claim_id"] not in covered]
        build("R4-sampleJS", "R4", items, recon, pk_rows, texts, enc,
              extra={"sample_sha256": hashlib.sha256(a.sample.read_bytes()).hexdigest()})


if __name__ == "__main__":
    main()
