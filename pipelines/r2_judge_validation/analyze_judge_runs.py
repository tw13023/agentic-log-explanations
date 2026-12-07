"""
Round-2 judge validation: judge-side analysis of Q13 and R4-HDFS-full (action plan 8.3, 18.1, 18.6).

Reads the study database read-only. Decisions are YES/NO only when the observation status is ok; INVALID, UNKNOWN,
failed or pending observations are reported and excluded (never counted as NO). Session scores average the claims of a
session; a session enters a policy score only if all its claims have valid decisions under that policy, and paired
contrasts use the sessions valid under both policies (counts reported).

Outputs (atomic, versioned): <out>/judge_analysis_<timestamp>.json and .txt, with complete=false if any run is not
fully settled. These are judge-behavior diagnostics, not corrected manuscript scores and not human validation.

Usage:
  python pipelines/r2_judge_validation/analyze_judge_runs.py [--db <study_state.sqlite>]
"""

import argparse
import json
import random
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DB = REPO_ROOT / "results/r2_judge_validation/study_state.sqlite"
OUT = REPO_ROOT / "results/r2_judge_validation/analysis"
PUBLISHED = {"HDFS/rag_on/J0": 0.732, "HDFS/c6_no_structural/J0": 0.815}
B, SEED = 2000, 20261117
RECON = REPO_ROOT / "results/r2_judge_validation/20261116_211315"
TYPES = {}


def load_types():
    for x in open(RECON / "claims_inventory.jsonl", encoding="utf-8"):
        r = json.loads(x)
        TYPES[r["claim_id"]] = r["type"]


def decisions(con, run_id):
    rows = con.execute("SELECT a.claim_id, a.policy, o.status, o.decision, o.replicate_id FROM aliases a JOIN obs o "
                       "ON a.run_id=o.run_id AND a.obs_id=o.obs_id WHERE a.run_id=?", (run_id,)).fetchall()
    out, status = {}, Counter()
    for cid, pol, st, dec, rep in rows:
        status[(pol, st if st != "ok" else dec)] += 1
        out[(cid, pol)] = dec if st == "ok" else None  # None = not a valid decision
    return out, status


def session_scores(dec, cond, policy):
    by = defaultdict(list)
    for (cid, pol), d in dec.items():
        ds, c, sid, i = cid.split("|")
        if c == cond and pol == policy:
            by[sid].append(d)
    valid = {s: sum(v == "YES" for v in vals) / len(vals) for s, vals in by.items() if None not in vals}
    return valid, len(by) - len(valid)


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def paired(a, b):
    """Mean of b - a over sessions valid in both, with a paired session bootstrap 95% interval."""
    common = sorted(a.keys() & b.keys())
    diffs = [b[s] - a[s] for s in common]
    rng = random.Random(SEED)
    boots = sorted(mean([diffs[rng.randrange(len(diffs))] for _ in diffs]) for _ in range(B)) if diffs else []
    ci = [boots[int(0.025 * B)], boots[int(0.975 * B) - 1]] if boots else [None, None]
    return {"n_sessions": len(common), "diff": mean(diffs), "ci95": ci}


def transitions(dec, cond, p_from, p_to):
    t = defaultdict(Counter)
    for (cid, pol), d in dec.items():
        if pol != p_from or cid.split("|")[1] != cond:
            continue
        d2 = dec.get((cid, p_to))
        key = f"{d or 'INVALID/UNSETTLED'}->{d2 or 'INVALID/UNSETTLED'}"
        t[TYPES[cid]][key] += 1
    return {k: dict(v) for k, v in t.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(DB))
    a = ap.parse_args()
    load_types()
    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    r4, st4 = decisions(con, "R4-HDFS-full")
    q13, st13 = decisions(con, "Q13-J0-rep1")
    complete = all(s in ("YES", "NO") for (_, s) in list(st4) + list(st13))
    res = {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "complete": complete,
           "status_counts": {"R4-HDFS-full": {f"{p}:{s}": n for (p, s), n in sorted(st4.items())},
                             "Q13-J0-rep1": {f"{p}:{s}": n for (p, s), n in sorted(st13.items())}},
           "note": "Judge-behavior diagnostics on fixed claims; not corrected manuscript scores; published values "
                   "0.714/0.732/0.815 stay unchanged; higher acceptance does not establish correctness."}
    scores = {}
    for cond, pols in (("rag_on", ("J0", "JC", "JS-cited-v4", "JA-gen-v4")),
                       ("c6_no_structural", ("J0", "JS-cited-v4", "JA-gen-v4"))):
        for p in pols:
            sc, excl = session_scores(r4, cond, p)
            scores[f"{cond}/{p}"] = sc
            res.setdefault("scores", {})[f"HDFS/{cond}/{p}"] = {"mean": mean(list(sc.values())), "n_sessions": len(sc),
                                                                "sessions_excluded_invalid": excl}
    res["published_reference"] = PUBLISHED
    res["contrasts"] = {
        "RAG-on J0->JC (cited-summary restoration)": paired(scores["rag_on/J0"], scores["rag_on/JC"]),
        "RAG-on J0->JS (source-aware format and description, Template L->S)": paired(scores["rag_on/J0"],
                                                                                    scores["rag_on/JS-cited-v4"]),
        "RAG-on JS->JA-gen (added uncited generation context)": paired(scores["rag_on/JS-cited-v4"],
                                                                       scores["rag_on/JA-gen-v4"]),
        "C6 J0->JS": paired(scores["c6_no_structural/J0"], scores["c6_no_structural/JS-cited-v4"]),
        "D0-fresh = S(C6,J0) - S(RAG-on,J0)": paired(scores["rag_on/J0"], scores["c6_no_structural/J0"]),
        "D_gen = S(C6,JS) - S(RAG-on,JA-gen)": paired(scores["rag_on/JA-gen-v4"],
                                                      scores["c6_no_structural/JS-cited-v4"]),
        "D_JS = S(C6,JS) - S(RAG-on,JS) (common cited-evidence policy)": paired(scores["rag_on/JS-cited-v4"],
                                                                                 scores["c6_no_structural/JS-cited-v4"]),
    }
    res["transitions"] = {"RAG-on J0->JC": transitions(r4, "rag_on", "J0", "JC"),
                          "RAG-on JS->JA-gen": transitions(r4, "rag_on", "JS-cited-v4", "JA-gen-v4"),
                          "RAG-on J0->JS": transitions(r4, "rag_on", "J0", "JS-cited-v4"),
                          "C6 J0->JS": transitions(r4, "c6_no_structural", "J0", "JS-cited-v4")}
    # Q13 reproducibility: same payload as R4 J0 (same window) and as 17.6 J0 (earlier window)
    led = json.load(open(REPO_ROOT / "results/r2_judge_validation/judge_ledger.json", encoding="utf-8"))
    run176 = led["runs"][0]["out"]
    d176 = json.load(open(REPO_ROOT / run176 / "decisions.json", encoding="utf-8"))
    rep = Counter()
    for (cid, pol), d in q13.items():
        r4d = r4.get((cid, "J0"))
        e176 = d176.get(f"{cid}|J0", {}).get("decision")
        rep["Q13 vs R4-J0 " + ("agree" if d and r4d and d == r4d else "differ" if d and r4d else "unsettled")] += 1
        rep["Q13 vs 17.6-J0 " + ("agree" if d and e176 and d == e176 else "differ" if d and e176 else "unsettled")] += 1
        rep["R4-J0 vs 17.6-J0 " + ("agree" if r4d and e176 and r4d == e176 else "differ" if r4d and e176
                                   else "unsettled")] += 1
    res["q13_reproducibility_323"] = dict(sorted(rep.items()))
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    jp = OUT / f"judge_analysis_{stamp}.json"
    tmp = Path(str(jp) + ".tmp")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    tmp.replace(jp)
    lines = [f"Judge analysis {stamp} (complete={complete}); diagnostics only, not manuscript scores"]
    for k, v in res["scores"].items():
        lines.append(f"  {k:32s} mean {v['mean']:.4f}  n={v['n_sessions']}  excluded={v['sessions_excluded_invalid']}")
    for k, v in res["contrasts"].items():
        ci = v["ci95"]
        lines.append(f"  {k}: {v['diff']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] n={v['n_sessions']}")
    for k, v in res["transitions"].items():
        lines.append(f"  {k}: {v}")
    lines.append(f"  Q13: {res['q13_reproducibility_323']}")
    tp = OUT / f"judge_analysis_{stamp}.txt"
    tmp = Path(str(tp) + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(tp)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
