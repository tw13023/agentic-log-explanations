"""R3.2 (inventory decision 16): error types reported in rater notes, Table 13 (Round 3) vs the R3.2 rating. No LLM.

The same three raters rated two samples with the same rubric: Table 13 (random split, AllLinLog; ratings in
results/rq1/human_eval_r3/) and R3.2 (chronological split, TF-IDF + LR; results/rq1/human_eval_r32/). This script
counts the sessions whose notes report
  count       a wrong count of messages, lines or events in the explanation, and
  zero_field  (BGL) a diagnostic field with displayed value 0 treated as an active fault,
from the manual classification results/rq1/human_eval_r32/rater_note_categories_manual.json (rules inside), and
compares the scores of flagged and other sessions. Descriptive only: the two samples differ in sessions, split and
Screener, and the notes of the two ratings differ in language and length.

Usage:
    python pipelines/r32_rater_note_categories.py --candidates   # write candidate sentences for manual reading
    python pipelines/r32_rater_note_categories.py                # summary from the manual classification

Outputs (gitignored, they quote or index rater notes): results/rq1/human_eval_r32/
    note_candidates_<round>_<category>.txt, rater_note_categories_<timestamp>.{txt,json}
"""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RQ1 = ROOT / "results" / "rq1"
OUT = RQ1 / "human_eval_r32"
ROUNDS = {"T13": RQ1 / "human_eval_r3", "R32": RQ1 / "human_eval_r32"}
LABELS = {"T13": "Table 13 (random split, AllLinLog)", "R32": "R3.2 (chronological split, TF-IDF + LR)"}
RATERS = ("raterA", "raterB", "raterC")
DIMS = ("correctness", "completeness", "evidence_grounding")
MANUAL = OUT / "rater_note_categories_manual.json"

NUM = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
CANDIDATE_RE = {
    "count": re.compile(
        r"miscount|count(?:ing)? error|wrong count|incorrect count|count(?:s)? (?:is|are) (?:wrong|incorrect|off)|"
        r"\bnot " + NUM + r"\b|" + NUM + r",? not " + NUM + r"|rather than " + NUM + r"|actual(?:ly)? " + NUM +
        r"|only " + NUM + r"|instead of " + NUM + r"|undercount|overcount|\bcount(?:s|ed|ing)?\b|\b" + NUM +
        r"\b[^.;]*\b(?:where|but|while|whereas|although)\b[^.;]*\b" + NUM + r"\b|"
        r"算錯|數錯|應為|而非\s*\d|不是\s*\d|實際(?:為|是|有)?\s*\d|只有\s*\d|數量(?:有誤|錯誤|不符)|筆數(?:有誤|錯誤|不符)",
        re.IGNORECASE),
    "zero_field": re.compile(r"zero|\bare 0\b|\bis 0\b|=\s?0\b|值(?:為|是)\s*0|為\s*0|皆為\s*0|都是\s*0|為零|0 值|值 0",
                             re.IGNORECASE),
}
SENT = re.compile(r"(?<=[.;。；])\s*")


def load(rnd):
    return {r: json.loads((ROUNDS[rnd] / f"human_eval_ratings_{r}.json").read_text(encoding="utf-8"))["ratings"]
            for r in RATERS}


def candidates():
    for rnd in ROUNDS:
        ratings = load(rnd)
        for cat, rx in CANDIDATE_RE.items():
            lines = []
            for r in RATERS:
                for sid, x in ratings[r].items():
                    if cat == "zero_field" and not sid.startswith("BGL"):
                        continue
                    sn = [s for s in SENT.split(x.get("notes") or "") if rx.search(s)]
                    if sn:
                        lines.append(f"{r} {sid} {[x[d] for d in DIMS]}\n   " + "\n   ".join(sn))
            p = OUT / f"note_candidates_{rnd}_{cat}.txt"
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(f"[OK] {p.relative_to(ROOT)}: {len(lines)} notes")


def summary():
    manual = json.loads(MANUAL.read_text(encoding="utf-8"))
    res, lines = {}, []
    p = lines.append
    p("Rater-note error types, Table 13 (Round 3) vs R3.2 rating; same three raters and rubric; descriptive only")
    p(f"Classification: {MANUAL.relative_to(ROOT)} ({manual['classified_by']})")
    for cat in ("count", "zero_field"):
        p(f"\n== {cat}: {manual['rules'][cat]}")
        res[cat] = {}
        for rnd in ROUNDS:
            ratings = load(rnd)
            lists = manual[rnd][cat]
            for r in RATERS:
                bad = set(lists[r]) - set(ratings[r])
                if bad:
                    raise SystemExit(f"[FAIL] {rnd} {cat} {r}: ids not rated {sorted(bad)[:3]}")
            res[cat][rnd] = {}
            for ds in ("BGL", "HDFS", "Overall"):
                if cat == "zero_field" and ds == "HDFS":
                    continue
                sids = [s for s in ratings[RATERS[0]] if ds == "Overall" or s.startswith(ds)]
                if cat == "zero_field":
                    sids = [s for s in sids if s.startswith("BGL")]
                n_by = {s: sum(s in lists[r] for r in RATERS) for s in sids}
                flagged = [s for s in sids if n_by[s] >= 2]
                other = [s for s in sids if n_by[s] == 0]
                row = {"n_sessions": len(sids),
                       "per_rater": {r: sum(s in lists[r] for s in sids) for r in RATERS},
                       "sessions_ge1": sum(v >= 1 for v in n_by.values()),
                       "sessions_ge2": len(flagged), "sessions_all3": sum(v == 3 for v in n_by.values()),
                       "mean_flagged_ge2": {d: float(np.mean([ratings[r][s][d] for s in flagged for r in RATERS]))
                                            if flagged else None for d in DIMS},
                       "mean_not_flagged": {d: float(np.mean([ratings[r][s][d] for s in other for r in RATERS]))
                                            if other else None for d in DIMS}}
                res[cat][rnd][ds] = row
                pr = ", ".join(f"{r[-1]} {v}" for r, v in row["per_rater"].items())
                fm = "/".join("-" if row["mean_flagged_ge2"][d] is None else f"{row['mean_flagged_ge2'][d]:.2f}"
                              for d in DIMS)
                om = "/".join("-" if row["mean_not_flagged"][d] is None else f"{row['mean_not_flagged'][d]:.2f}"
                              for d in DIMS)
                p(f"  {rnd} {ds:<7} n={row['n_sessions']:>3} | sessions noted by >=1 rater {row['sessions_ge1']:>2}, "
                  f">=2 {row['sessions_ge2']:>2}, all 3 {row['sessions_all3']:>2} | per rater {pr} | "
                  f"mean corr/comp/evid: noted by >=2 {fm}, noted by none {om}")
    p("\nRounds: " + "; ".join(f"{k} = {v}" for k, v in LABELS.items()))
    p("Caveat: different sessions in the two samples; Table 13 raterA notes are in Chinese and classified by full "
      "reading; note length and style differ between the ratings.")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    (OUT / f"rater_note_categories_{ts}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (OUT / f"rater_note_categories_{ts}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[OK] {(OUT / f'rater_note_categories_{ts}').relative_to(ROOT)}.{{txt,json}}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", action="store_true")
    candidates() if ap.parse_args().candidates else summary()
