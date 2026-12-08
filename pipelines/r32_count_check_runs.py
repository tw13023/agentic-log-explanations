"""R3.2 (inventory decision 16): deterministic count check of the four complete systems. No LLM.

Objective, rater-independent counterpart of the rater-note analysis (r32_rater_note_categories.py). For each full
run (split x Screener) the Verifier count check (rq1_count_check.mentions, Verifier(check_counts=True)) is applied to
every explanation, as in part 1 of rq1_count_check.py; only that part is run here (the judge and rater-note parts of
rq1_count_check.py assume the AllLinLog reference run of the split). Additionally reported on the human-rated
sessions: Table 13 (random / AllLinLog) and R3.2 (chrono / TF-IDF + LR), against the rater-note classification.

Resumable: each (system, dataset) result is written atomically to results/r32/count_check_runs/<system>_<DS>.json and
skipped when present. Status: ls results/r32/count_check_runs/.
Run (one at a time, memory limit as for the other offline steps):
    systemd-run --user --scope -p MemoryMax=22G -p MemorySwapMax=2G \
        ~/miniforge3/envs/llm/bin/python pipelines/r32_count_check_runs.py
Output: results/r32/r32_count_check_runs_<timestamp>.{txt,json}
"""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipelines"))

import rq1_verifier_stress_test as stress  # noqa: E402
from rq1_count_check import mentions  # noqa: E402
from rq1_verifier_stress_test import Case, load_jsonl, sessions  # noqa: E402
from split_artifacts import artifacts  # noqa: E402
from src.evidence_store import EvidenceStore  # noqa: E402
from src.verifier import Verifier  # noqa: E402

OUT = ROOT / "results" / "r32"
PART = OUT / "count_check_runs"
SYSTEMS = [("screener", "alllinlog"), ("screener", "tfidf_lr"), ("chrono", "alllinlog"), ("chrono", "tfidf_lr")]
RATED = {("screener", "alllinlog"): ("T13", ROOT / "results/rq1/human_eval_r3"),
         ("chrono", "tfidf_lr"): ("R32", ROOT / "results/rq1/human_eval_r32")}
NOTES = ROOT / "results/rq1/human_eval_r32/rater_note_categories_manual.json"


def run_dir(split, screener, ds):
    base = "results" if ds == "BGL" else "results_HDFS"
    return ROOT / base / "round3_runs" / f"{ds}_{split}_{screener}_full"


def check(split, screener, ds, sid_to_lines):
    art = artifacts(ds, split, str(run_dir(split, screener, ds)))
    docs = {d.evidence_id: d for d in EvidenceStore(ds).load(str(art["evidence_store"])).documents}
    rows = [r for r in load_jsonl(art["full_run"]) if r.get("explanation") is not None]
    verifier = Verifier(min_keyword_match_ratio=0.15, check_counts=True, dataset=ds)
    flagged, checked, labels = [], 0, {}
    for r in rows:
        c = Case(r, docs, sid_to_lines)
        ms = mentions(verifier, c, c.expl)
        labels[c.sid] = r["label"]
        if any(m["outcome"] != "unresolved" for m in ms):
            checked += 1
        if any(m["outcome"] == "mismatch" for m in ms):
            flagged.append(c.sid)
    return {"system": f"{split}_{screener}", "dataset": ds, "run": str(art["full_run"].relative_to(ROOT)),
            "sessions": len(rows), "sessions_with_checkable_count": checked, "flagged": sorted(flagged),
            "labels": labels}


def main():
    PART.mkdir(parents=True, exist_ok=True)
    for ds in ("BGL", "HDFS"):
        for split in ("screener", "chrono"):
            todo = [s for s in SYSTEMS if s[0] == split and not (PART / f"{s[0]}_{s[1]}_{ds}.json").exists()]
            if not todo:
                print(f"[RESUME] {ds} {split}: done")
                continue
            stress.SPLIT_PROTOCOL = split
            sid_to_lines = sessions(ds)
            for sp, sc in todo:
                res = check(sp, sc, ds, sid_to_lines)
                tmp = PART / f"{sp}_{sc}_{ds}.json.tmp"
                tmp.write_text(json.dumps(res), encoding="utf-8")
                os.replace(tmp, PART / f"{sp}_{sc}_{ds}.json")
                print(f"[OK] {sp}_{sc} {ds}: {len(res['flagged'])}/{res['sessions']} flagged")
            del sid_to_lines

    notes = json.loads(NOTES.read_text(encoding="utf-8"))
    lines, summary = [], {}
    p = lines.append
    p("R3.2 deterministic count check (Verifier check_counts; session flagged = >= 1 count mismatch). No LLM.")
    p("Descriptive: split and Screener change together between rows.\n")
    p(f"{'Dataset':<5} {'Split / Screener':<22} {'sessions':>8} {'checkable':>9} {'flagged':>8} {'rate':>6} "
      f"{'rate TP':>7} {'rate FP':>7}")
    for ds in ("BGL", "HDFS"):
        for sp, sc in SYSTEMS:
            r = json.loads((PART / f"{sp}_{sc}_{ds}.json").read_text(encoding="utf-8"))
            fl = set(r["flagged"])
            tp = [s for s, l in r["labels"].items() if l == 1]
            fp = [s for s, l in r["labels"].items() if l == 0]
            rate = len(fl) / r["sessions"]
            rtp = sum(s in fl for s in tp) / len(tp) if tp else None
            rfp = sum(s in fl for s in fp) / len(fp) if fp else None
            summary[f"{sp}_{sc}_{ds}"] = {"sessions": r["sessions"], "checkable": r["sessions_with_checkable_count"],
                                          "flagged": len(fl), "rate": rate, "rate_tp": rtp, "rate_fp": rfp,
                                          "n_fp": len(fp)}
            name = f"{'Random' if sp == 'screener' else 'Chrono'} / {'AllLinLog' if sc == 'alllinlog' else 'TF-IDF+LR'}"
            p(f"{ds:<5} {name:<22} {r['sessions']:>8} {r['sessions_with_checkable_count']:>9} {len(fl):>8} "
              f"{rate:>6.1%} {rtp:>7.1%} " + (f"{rfp:>7.1%}" if rfp is not None else f"{'-':>7}") + f"  (FP n={len(fp)})")
    p("\nHuman-rated sessions: Verifier flag vs rater notes reporting a count error (>= 2 of 3 raters)")
    for (sp, sc), (rnd, rdir) in RATED.items():
        lists = notes[rnd]["count"]
        for ds in ("BGL", "HDFS"):
            r = json.loads((PART / f"{sp}_{sc}_{ds}.json").read_text(encoding="utf-8"))
            fl = set(r["flagged"])
            rated = [s for s in json.loads((rdir / "human_eval_ratings_raterA.json").read_text(encoding="utf-8"))
                     ["ratings"] if s.startswith(ds)]
            missing = [s for s in rated if s not in r["labels"]]
            if missing:
                raise SystemExit(f"[FAIL] {rnd} {ds}: rated sessions not in run {missing[:3]}")
            noted = {s for s in rated if sum(s in lists[x] for x in lists) >= 2}
            both = noted & fl
            summary[f"rated_{rnd}_{ds}"] = {"rated": len(rated), "flagged": len(fl & set(rated)),
                                            "noted": len(noted), "both": len(both)}
            p(f"  {rnd} {ds}: rated {len(rated)}; Verifier-flagged {len(fl & set(rated)):>2}; noted by raters "
              f"{len(noted):>2}; both {len(both):>2}")
    p("\nThe Verifier checks only '<count> ... <quoted message>' mentions; counts stated without a quoted message, "
      "and counts of nodes or deletions phrased otherwise, are not checked, so rater-noted errors can be missed.")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    (OUT / f"r32_count_check_runs_{ts}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / f"r32_count_check_runs_{ts}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[OK] results/r32/r32_count_check_runs_{ts}.{{txt,json}}")


if __name__ == "__main__":
    main()
