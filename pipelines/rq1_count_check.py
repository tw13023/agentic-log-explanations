"""Deterministic COUNT check for the verifier (revision T2, R1.4 / R3.1). No LLM.

Counting errors are frequent in the Reasoner output (judge audit items 17-19; rater notes such as "says 3 serve
exceptions (actual: 2)") and pass every check of the published verifier. Verifier(check_counts=True) extracts
"<count> ... '<quoted message>'" mentions and counts the matching lines (src/verifier.py count_mentions):
ok / under_cited (count true for the whole evidence, not for the cited lines) / mismatch / unresolved.

Analyses
  1. Coverage and outcomes on the canonical full runs (5,850 BGL / 2,527 HDFS).
  2. Agreement with the GPT-4.1 judge on the RQ2 sample (RAG-on claims, paper judge decisions).
  3. Agreement with the human raters: sessions whose rating notes report a count error (author, rater B, rater C).
  4. Detection of the injected numeric-alteration fault (M1 of rq1_verifier_stress_test.py).
  5. Random flagged mentions, printed for a manual precision check.

Outputs: results/rq1/count_check_<timestamp>.{json,txt}
"""
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipelines"))

import rq1_verifier_stress_test as stress  # noqa: E402
from rq1_verifier_stress_test import FULL_RUN, STORE, SEED, Case, inject, load_jsonl, sessions  # noqa: E402
from rq2_fair_summary import records  # noqa: E402
from split_artifacts import add_split_args, artifacts, require, run_dir_for  # noqa: E402
from src.evidence_store import EvidenceStore  # noqa: E402
from src.prompt_builder import TraceExplanation  # noqa: E402
from src.verifier import Verifier  # noqa: E402

OUT_DIR = ROOT / "results" / "rq1"
RATINGS = {"author": ROOT / "inputs" / "rq1" / "human_eval_ratings.json",
           "raterB": ROOT / "inputs" / "rq1" / "human_eval_ratings_raterB.json",
           "raterC": ROOT / "inputs" / "rq1" / "human_eval_ratings_raterC.json"}
# Rating notes that report a wrong count (checked by reading the matching notes; see report)
COUNT_NOTE_RE = re.compile(r"count (?:error|wrong|mismatch)|counts? (?:is|are) wrong|\(actual:? ?\d|actual is \d|"
                           r"but only \d+ (?:exist|are|lines)|says \d+ \w+(?: \w+)? but", re.IGNORECASE)


def mentions(verifier, case, expl_dict):
    expl = TraceExplanation.from_dict(json.loads(json.dumps(expl_dict)))
    return verifier.count_mentions(expl, case.hits, case.e0_text)


def rate(a, b):
    return a / b if b else None


# Round 3 (screener split): raterA/B/C ratings; notes in Chinese are matched with a manual list (see the JSON file)
R3_DIR = ROOT / "results" / "rq1" / "human_eval_r3"
R3_RATINGS = {r: R3_DIR / f"human_eval_ratings_{r}.json" for r in ("raterA", "raterB", "raterC")}
MANUAL_COUNT_NOTES = {}


def judge_and_notes(ds, cases, per_claim, sess_flag, with_notes=True):
    """Count-check status vs the GPT-4.1 judge (RQ2 sample, RAG-on) and vs rater notes reporting count errors."""
    recs, judge = records(ds, "ref_rag_on")
    tab = Counter()
    for sid, expl, mapping, raw in recs:
        for i, _ in enumerate(expl.get("claims", [])):
            ans = judge.get(f"{sid}|{i}")
            outs = per_claim.get((sid, i), [])
            status = ("mismatch" if "mismatch" in outs else "under_cited" if "under_cited" in outs
                      else "ok" if "ok" in outs else "not_checked")
            tab[(status, ans)] += 1
    judge_tab = {s: {"YES": tab[(s, "YES")], "NO": tab[(s, "NO")],
                     "judge_NO_rate": rate(tab[(s, "NO")], tab[(s, "YES")] + tab[(s, "NO")])}
                 for s in ("mismatch", "under_cited", "ok", "not_checked")}

    human = {} if with_notes else None
    for rater, p in (RATINGS.items() if with_notes else ()):
        rs = json.load(open(p, encoding="utf-8"))["ratings"]
        rated = {sid: r for sid, r in rs.items() if r.get("dataset") == ds and sid in cases}
        noted = {sid for sid, r in rated.items() if COUNT_NOTE_RE.search(r.get("notes", "") or "")
                 or sid in MANUAL_COUNT_NOTES.get(rater, ())}
        human[rater] = {"rated": len(rated), "notes_report_count_error": len(noted),
                        "of_which_flagged": len(noted & sess_flag),
                        "flagged_among_rated": len(set(rated) & sess_flag),
                        "flagged_with_count_note": len(set(rated) & sess_flag & noted),
                        "noted_sessions": sorted(noted), "flagged_rated_sessions": sorted(set(rated) & sess_flag)}
    return judge_tab, human


def run_dataset(ds, verifier):
    print(f"[{ds}] loading sessions and evidence store")
    sid_to_lines = sessions(ds)
    docs = {d.evidence_id: d for d in EvidenceStore(ds).load(str(STORE[ds])).documents}
    cases = {r["session_id"]: Case(r, docs, sid_to_lines) for r in load_jsonl(FULL_RUN[ds])}

    # 1. full run
    outcomes, claims_total, claims_checked, sess_flag, flagged = Counter(), 0, 0, set(), []
    per_claim = {}
    for sid, c in cases.items():
        ms = mentions(verifier, c, c.expl)
        claims_total += len(c.expl["claims"])
        claims_checked += len({m["claim"] for m in ms if m["outcome"] != "unresolved"})
        outcomes.update(m["outcome"] for m in ms)
        for m in ms:
            per_claim.setdefault((sid, m["claim"]), []).append(m["outcome"])
            if m["outcome"] == "mismatch":
                sess_flag.add(sid)
                flagged.append((sid, m))
    full = {"sessions": len(cases), "claims": claims_total, "claims_with_checkable_count": claims_checked,
            "mention_outcomes": dict(outcomes), "sessions_flagged": len(sess_flag),
            "sessions_flagged_rate": len(sess_flag) / len(cases)}

    # 2. judge agreement (RQ2 sample, RAG-on; Round 3: task T6) and 3. rater notes (Round 3: new ratings, not yet)
    judge_tab, human = None, None
    legacy = stress.SPLIT_PROTOCOL == "legacy"
    ratings_ready = legacy or all(p.exists() for p in R3_RATINGS.values())
    if stress.RQ2_READY:
        judge_tab, human = judge_and_notes(ds, cases, per_claim, sess_flag, with_notes=ratings_ready)
    else:
        print(f"[WARN] {ds}: judge agreement skipped (no RQ2 judge decisions for split {stress.SPLIT_PROTOCOL!r})")
    if not ratings_ready:
        print(f"[WARN] {ds}: rater notes skipped (no ratings for split {stress.SPLIT_PROTOCOL!r} yet)")

    # 4. injected numeric alteration (M1)
    inj = Counter()
    for sid, c in cases.items():
        bad = inject("M1", c, random.Random(f"{SEED}|{ds}|M1|{sid}"), None)
        if bad is None:
            continue
        before = {m["outcome"] for m in mentions(verifier, c, c.expl)}
        after = mentions(verifier, c, bad)
        inj["applicable"] += 1
        checkable = any(m["claim"] == c.claim_idx("observation") and m["outcome"] != "unresolved"
                        for m in mentions(verifier, c, c.expl))
        inj["checkable"] += checkable
        newly = "mismatch" in {m["outcome"] for m in after} and "mismatch" not in before
        inj["detected"] += newly
        inj["detected_of_checkable"] += newly and checkable
    injected = {**inj, "detection_rate": rate(inj["detected"], inj["applicable"]),
                "detection_rate_checkable": rate(inj["detected_of_checkable"], inj["checkable"])}

    rng = random.Random(SEED)
    sample = [{"session_id": sid, **m, "claim_text": cases[sid].expl["claims"][m["claim"]]["claim"],
               "spans": cases[sid].expl["claims"][m["claim"]].get("evidence_spans", [])}
              for sid, m in rng.sample(flagged, min(25, len(flagged)))]
    return {"full_run": full, "judge_agreement": judge_tab, "human_notes": human, "injected_M1": injected,
            "flagged_sample": sample}


def report(res):
    out = ["COUNT check: Verifier(check_counts=True); mention = '<count> ... <quoted message>'",
           "outcomes: ok | under_cited (true for whole evidence, not cited lines) | mismatch | unresolved", ""]
    for ds, r in res.items():
        f = r["full_run"]
        out += [f"== {ds}: {f['sessions']} sessions, {f['claims']} claims; claims with a checkable count "
                f"{f['claims_with_checkable_count']} ({f['claims_with_checkable_count'] / f['claims']:.1%})",
                "   mention outcomes: " + ", ".join(f"{k} {v}" for k, v in sorted(f["mention_outcomes"].items())),
                f"   sessions flagged (>= 1 mismatch): {f['sessions_flagged']} ({f['sessions_flagged_rate']:.1%})"]
        if r["judge_agreement"] is None:
            out.append("   judge agreement and rater notes: skipped (not available for this split yet)")
        else:
            out.append("   GPT-4.1 judge on RQ2-sample RAG-on claims (claim status -> judge YES/NO, share NO):")
            for s, v in r["judge_agreement"].items():
                nr = f"{v['judge_NO_rate']:.1%}" if v["judge_NO_rate"] is not None else "-"
                out.append(f"     {s:12s} YES {v['YES']:4d}  NO {v['NO']:4d}  NO-rate {nr}")
            if r["human_notes"] is None:
                out.append("   human rating notes: skipped (no ratings for this split yet)")
            else:
                out.append("   human rating notes reporting a count error:")
            for rater, v in (r["human_notes"] or {}).items():
                out.append(f"     {rater:7s} rated {v['rated']:3d}; notes with count error {v['notes_report_count_error']:2d}, "
                           f"of which flagged {v['of_which_flagged']:2d}; flagged rated sessions {v['flagged_among_rated']:2d}, "
                           f"of which noted {v['flagged_with_count_note']:2d}")
        i = r["injected_M1"]
        out.append(f"   injected M1 numeric alteration: detected {i['detected']}/{i['applicable']} "
                   f"({i['detection_rate']:.1%}); among claims with a checkable count "
                   f"{i['detected_of_checkable']}/{i['checkable']} ({i['detection_rate_checkable']:.1%})")
        out.append("   flagged sample (manual precision check):")
        for k, s in enumerate(r["flagged_sample"], 1):
            out.append(f"     {k:2d}. {s['session_id']} claim {s['claim']} {s['evidence_id']}: stated {s['stated']} "
                       f"'{s['message'][:60]}' cited {s['cited_count']} doc {s['doc_count']} | spans {s['spans']}")
            out.append(f"         {s['claim_text'][:300]}")
        out.append("")
    return "\n".join(out)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Deterministic count check on a full run")
    add_split_args(ap)
    args = ap.parse_args()
    stress.SPLIT_PROTOCOL = args.split_protocol
    if args.split_protocol != "legacy" and all(p.exists() for p in R3_RATINGS.values()):
        RATINGS.clear()
        RATINGS.update(R3_RATINGS)
        m = json.load(open(R3_DIR / "count_error_notes_manual.json", encoding="utf-8"))
        MANUAL_COUNT_NOTES.update({r: set(m[r]) for r in R3_RATINGS})
    import rq2_fair_summary
    stress.RQ2_READY = rq2_fair_summary.use_split(args.split_protocol,
                                                  {ds: run_dir_for(args, ds) for ds in ("BGL", "HDFS")})
    tags = []
    for ds in ("BGL", "HDFS"):
        art = artifacts(ds, args.split_protocol, run_dir_for(args, ds))
        FULL_RUN[ds], STORE[ds] = require(art, "full_run", ds), art["evidence_store"]
        tags.append(art["tag"])
    verifier = None
    res = {}
    for ds in ("BGL", "HDFS"):
        verifier = Verifier(min_keyword_match_ratio=0.15, check_counts=True, dataset=ds)
        res[ds] = run_dataset(ds, verifier)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.split_protocol != "legacy":
        ts = f"{args.split_protocol}_{ts}"
    with open(OUT_DIR / f"count_check_{ts}.json", "w", encoding="utf-8") as f:
        json.dump(res if args.split_protocol == "legacy" else
                  {**res, "_sources": {"split_protocol": args.split_protocol, "runs": tags}},
                  f, indent=1, ensure_ascii=False)
    txt = report(res)
    (OUT_DIR / f"count_check_{ts}.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print(f"[OK] results/rq1/count_check_{ts}.{{json,txt}}")


if __name__ == "__main__":
    main()
