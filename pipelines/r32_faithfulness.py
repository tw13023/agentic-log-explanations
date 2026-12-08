"""R3.2 explanation faithfulness of each complete system (GPT-4.1 judge, Table 16 definition). No LLM.

Faithfulness of a session = share of its claims the judge answered YES (a claim without a resolvable span,
NO_STRUCTURAL, counts as not supported), as in rq2_fair_summary.per_session; claim-type support = YES / claims of
that type, pooled. Reference: the Random-split AllLinLog system = Round 3 RAG-on of T6
(results/rq2_fair_screener/<DS>/judge_ref_rag_on.json on results/rq2_fair_screener/rq2_sample.json).
R3.2 runs: results/r32_judge/<split>_<screener>/ (pipelines/run_r32_judge.sh).

Comparison with the reference: the samples are different sessions, so the test is UNPAIRED: two-sided permutation
test of the difference in session-mean faithfulness (10,000 permutations, seed 42), Holm-corrected over the three
comparisons of a dataset; 95% CI of the difference from 10,000 bootstrap resamples (each sample resampled
separately). Descriptive comparison only: split and Screener change together between rows.

Usage:   python pipelines/r32_faithfulness.py
Outputs: results/r32/r32_faithfulness_<timestamp>.{txt,json}
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = {"BGL": ROOT / "results", "HDFS": ROOT / "results_HDFS"}
CONFIGS = [("screener", "alllinlog"), ("screener", "tfidf_lr"), ("chrono", "alllinlog"), ("chrono", "tfidf_lr")]
LABEL = {"screener": "Random", "chrono": "Chrono", "alllinlog": "AllLinLog", "tfidf_lr": "TF-IDF+LR"}
CLAIM_TYPES = ["observation", "pattern_match", "contrast"]
N_PERM = N_BOOT = 10_000
SEED = 42


def paths(ds, proto, scr):
    run = RESULTS[ds] / "round3_runs" / f"{ds}_{proto}_{scr}_full" / "explanations.jsonl"
    root = ROOT / "results" / ("rq2_fair_screener" if (proto, scr) == ("screener", "alllinlog")
                               else f"r32_judge/{proto}_{scr}")
    return run, root / "rq2_sample.json", root / ds / "judge_ref_rag_on.json"


def load(ds, proto, scr):
    run, sample_p, judge_p = paths(ds, proto, scr)
    ids = json.loads(sample_p.read_text(encoding="utf-8"))[ds]
    judge = json.loads(judge_p.read_text(encoding="utf-8"))
    want = set(ids)
    recs = {}
    with open(run, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["session_id"] in want:
                recs[r["session_id"]] = r
    assert set(recs) == want, f"{ds} {proto} {scr}: sample sessions missing from the run"
    faith, n_type, y_type, missing, n_claims = [], dict.fromkeys(CLAIM_TYPES, 0), dict.fromkeys(CLAIM_TYPES, 0), 0, 0
    for sid in ids:
        claims = recs[sid]["explanation"].get("claims", []) or []
        yes = 0
        for i, c in enumerate(claims):
            a = judge.get(f"{sid}|{i}")
            missing += a is None
            yes += a == "YES"
            t = c.get("type")
            if t in n_type:
                n_type[t] += 1
                y_type[t] += a == "YES"
        n_claims += len(claims)
        if claims:
            faith.append(yes / len(claims))
    if missing:
        sys.exit(f"[FAIL] {ds} {proto} {scr}: {missing} claims without a judge decision; finish run_r32_judge.sh first")
    return {"n_sessions": len(ids), "n_claims": n_claims, "faith": np.array(faith),
            "support_by_type": {t: (y_type[t] / n_type[t] if n_type[t] else None) for t in CLAIM_TYPES},
            "n_by_type": n_type}


def unpaired(a, b, rng):
    obs = a.mean() - b.mean()
    pool = np.concatenate([a, b])
    hits = 0
    for _ in range(N_PERM):
        rng.shuffle(pool)
        hits += abs(pool[:len(a)].mean() - pool[len(a):].mean()) >= abs(obs) - 1e-12
    boot = (rng.choice(a, (N_BOOT, len(a))).mean(1) - rng.choice(b, (N_BOOT, len(b))).mean(1))
    return {"delta": float(obs), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "p_perm": (hits + 1) / (N_PERM + 1)}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def main():
    rng = np.random.default_rng(SEED)
    out, L = {}, ["R3.2 explanation faithfulness (GPT-4.1 judge, Table 16 definition) of each complete system.",
                  "Reference = Random / AllLinLog (Round 3 RAG-on, T6). Difference vs reference: unpaired, two-sided "
                  f"permutation test ({N_PERM:,}), Holm over 3 comparisons per dataset; 95% bootstrap CI.",
                  "Descriptive: split and Screener change together between rows.", "",
                  f"{'Dataset Split / Screener':28s} {'sess':>5s} {'claims':>6s} {'faith':>6s}  "
                  f"{'obs':>5s} {'pat':>5s} {'con':>5s}   {'diff vs ref [95% CI]':>26s} {'p_holm':>7s}", "-" * 104]
    for ds in ("BGL", "HDFS"):
        res = {f"{p}_{s}": load(ds, p, s) for p, s in CONFIGS}
        ref = res["screener_alllinlog"]["faith"]
        keys = [k for k in res if k != "screener_alllinlog"]
        tests = {k: unpaired(res[k]["faith"], ref, rng) for k in keys}
        for k, adj in zip(keys, holm([tests[k]["p_perm"] for k in keys])):
            tests[k]["p_holm"] = adj
        out[ds] = {}
        for p, s in CONFIGS:
            k = f"{p}_{s}"
            r = res[k]
            sb = r["support_by_type"]
            row = {"n_sessions": r["n_sessions"], "n_claims": r["n_claims"], "faithfulness_mean": float(r["faith"].mean()),
                   "support_by_type": sb, "n_by_type": r["n_by_type"], "vs_reference": tests.get(k)}
            out[ds][k] = row
            t = tests.get(k)
            cmp_ = (f"{t['delta']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] {t['p_holm']:7.3f}"
                    if t else f"{'(reference)':>34s}")
            L.append(f"{ds:5s} {LABEL[p]:7s}/ {LABEL[s]:13s} {r['n_sessions']:5d} {r['n_claims']:6d} "
                     f"{row['faithfulness_mean']:6.3f}  " + " ".join(f"{sb[c]:5.2f}" for c in CLAIM_TYPES)
                     + f"   {cmp_}")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    od = ROOT / "results" / "r32"
    (od / f"r32_faithfulness_{ts}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (od / f"r32_faithfulness_{ts}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"[OK] results/r32/r32_faithfulness_{ts}.{{txt,json}}")


if __name__ == "__main__":
    main()
