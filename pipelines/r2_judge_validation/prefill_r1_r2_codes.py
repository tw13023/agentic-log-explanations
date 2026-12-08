"""Proposed (pre-filled) R1/R2 codes for the step-0 rationale coding sheet (read-only inputs; no API call).

Writes `coding_sheet_prefilled.csv` and `prefill_summary.json` next to the step-0 outputs. The original blank
`coding_sheet.csv` is left unchanged. Every pre-filled row has coder = PROPOSED and a `prefill_basis`; the author
confirms or edits it in `author_confirm` / the code columns. Codes other than R1/R2 appear only as the primary
or secondary code of a row that also carries R1 or R2.

R1 rule: condition C1 (E0 only) and the human rejection states that no normal reference or norm supports the
claim's statement about normal behavior. R1 is primary when it is stated by the deciding record (A=B: A or B;
adjudicated: C's final note); an independent defect stated in the same rationale is the secondary code.

R2 rule: the claim names a generated COMPONENT__ERROR_TYPE signature and the human rejection cites the missing
name/definition/mapping. Decisions below were made by reading the A, B and (if any) C rationales of each view:
- flag Y   : naming is the only stated defect (A and B agree that the raw pattern is shown);
- flag N   : an independent defect is stated (primary = that defect, secondary = R2);
- REVIEW   : plan Section 25 category B, or A and B give different additional reasons.
The plan Section 25 audit category (BGL RAG-on pattern-match only) is copied for comparison.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = REPO_ROOT / "results/r2_judge_validation/rationale_comparison/step0_20261121_095830"
NAME_RE = re.compile(r"\b[A-Z]+__[A-Z0-9_]+")

# Plan Section 25.3 audit categories (BGL RAG-on pattern-match, Stage 1).
SEC25 = {s: "N" for s in ("BGL_00326000", "BGL_04706040", "BGL_03329430", "BGL_03332790", "BGL_03376570",
                          "BGL_03315350", "BGL_00243250", "BGL_00351050", "BGL_00312400", "BGL_03105800",
                          "BGL_03056500")}
SEC25.update({s: "D" for s in ("BGL_03062200", "BGL_00502600", "BGL_00505910", "BGL_04117870", "BGL_00514210",
                               "BGL_00526650")})
SEC25.update({s: "B" for s in ("BGL_00507090", "BGL_03694330", "BGL_00383500")})

# R2 decisions keyed by (stage, condition, session suffix): (primary, secondary, flag, basis).
NAMING_ONLY = "A and B accept the raw pattern; the only stated defect is the undefined signature name"
R2 = {
    **{("1", "rag_on", s): ("R2", "", "Y", NAMING_ONLY + " (Sec25 N)") for s in
       ("BGL_00243250", "BGL_00312400", "BGL_00326000", "BGL_00351050", "BGL_03056500", "BGL_03105800",
        "BGL_03315350", "BGL_03329430", "BGL_03332790", "BGL_03376570", "BGL_04706040")},
    ("1", "rag_on", "BGL_00383500"): ("R2", "R4", "REVIEW", "Sec25 B: A notes E2 shows 3 of 4 node IDs; 'such as' wording may not require all"),
    ("1", "rag_on", "BGL_00507090"): ("R2", "R6", "REVIEW", "Sec25 B: A doubts adjacent records from different nodes are one error"),
    ("1", "rag_on", "BGL_03694330"): ("R2", "R6", "REVIEW", "Sec25 B: E4 reason 1004 read as panic is disputed (A and B)"),
    ("1", "rag_on", "BGL_03062200"): ("R3", "R2", "N", "E4 shows mmcs_server but not the ciodb abort (A and B)"),
    ("1", "rag_on", "BGL_00502600"): ("R5", "R2", "N", "E4 consecutive instruction-address records contradict alternation (A and B)"),
    ("1", "rag_on", "BGL_00505910"): ("R5", "R2", "N", "E2-L2/L3 consecutive storage interrupts contradict alternation (A and B)"),
    ("1", "rag_on", "BGL_00514210"): ("R5", "R2", "N", "A: consecutive data-address records contradict alternation; A and B: E2-E4 absent (R7)"),
    ("1", "rag_on", "BGL_00526650"): ("R6", "R2", "N", "A: 'nearby nodes' topology unsupported"),
    ("1", "c6_no_structural", "235355921260"): ("R2", "", "Y", NAMING_ONLY),
    ("1", "c6_no_structural", "978626586443"): ("R2", "", "Y", NAMING_ONLY),
    ("1", "c6_no_structural", "068428656625"): ("R2", "", "Y", NAMING_ONLY),
    ("1", "c6_no_structural", "940539317320"): ("R2", "", "Y", NAMING_ONLY + " (Sec25.4 example)"),
    ("1", "c6_no_structural", "730392483808"): ("R2", "", "Y", NAMING_ONLY),
    ("1", "c6_no_structural", "757243824715"): ("R2", "", "Y", NAMING_ONLY),
    ("1", "c6_no_structural", "132270790870"): ("R2", "", "Y", NAMING_ONLY),
    ("1", "c6_no_structural", "013230713289"): ("R2", "R4", "REVIEW", "A: naming only; B adds E0 shows 1/20 lines, insufficient for plural 'WARN messages'"),
    ("1", "c6_no_structural", "582713356870"): ("R2", "R7", "REVIEW", "A: Served INFO is not the last line of a complete source; B: trailing lines unshown"),
    ("1", "c6_no_structural", "970595355773"): ("R7", "R2", "N", "E3/E4 not supplied; E1 order reversed (A); later E1/E2 lines unshown (B)"),
    ("1", "c6_no_structural", "056038788287"): ("R7", "R2", "N", "Later E1-E4 lines unshown, so the claimed subsequent behavior is not supported (A and B)"),
    ("1", "c6_no_structural", "726562998001"): ("R7", "R2", "N", "E3/E4 omitted and later events missing (A and B); B also cites no normal baseline"),
    ("1", "rag_on", "039196560209"): ("R2", "", "Y", NAMING_ONLY + " (Sec25.4 example)"),
    ("1", "rag_on", "371988189145"): ("R2", "", "Y", NAMING_ONLY + " (Sec25.4 example)"),
    ("1", "rag_on", "056038788287"): ("R7", "R2", "N", "E2-E4 not supplied (A and B); E0 summary not supplied (R8)"),
    ("1", "rag_on", "855233616828"): ("R7", "R2", "N", "E2-E4 not supplied (A and B); E0 summary not supplied (R8)"),
    ("1", "rag_on", "978626586443"): ("R7", "R2", "N", "E2-E4 not supplied (A and B); E0 summary not supplied (R8)"),
    ("1", "rag_on", "013230713289"): ("R8", "R2", "N", "BLOCK_DELETION tag/summary not supplied for E0 or E1 at Stage 1 (A and B)"),
    ("2", "rag_on", "039196560209"): ("R2", "", "Y", NAMING_ONLY + " (Sec25.4 example)"),
    ("2", "rag_on", "371988189145"): ("R2", "", "Y", NAMING_ONLY + " (Sec25.4 example)"),
    ("2", "rag_on", "726562998001"): ("R2", "", "Y", NAMING_ONLY + " (Sec25.4 example)"),
    ("2", "rag_on", "013230713289"): ("R2", "", "Y", NAMING_ONLY + " (Sec25.4 example)"),
    ("2", "rag_on", "609803136882"): ("R7", "R2", "N", "E0 shows 2/30 lines without the claimed invalidSet/deletion lines (A and B)"),
    ("2", "rag_on", "068428656625"): ("R7", "R2", "N", "E2-E4 not supplied (A and B)"),
    ("2", "rag_on", "056038788287"): ("R7", "R2", "N", "E2-E4 not supplied (A and B)"),
    ("2", "rag_on", "855233616828"): ("R7", "R2", "N", "E2-E4 not supplied (A and B)"),
    ("2", "rag_on", "978626586443"): ("R7", "R2", "N", "E2-E4 not supplied (A); B also cites naming"),
    ("2", "rag_on", "832927257146"): ("R7", "R2", "N", "E2-E4 not supplied (A and B)"),
}

# Named-signature rejections where both graders already agree with the human reference (not in the coding sheet).
# Read the same way; all state an independent defect. Exported only in named_signature_views.csv.
R2_AGREED = {
    ("1", "rag_on", "BGL_04117870"): ("R3", "R2", "N", "E1 shows reason 1001, not 1004; E2/E4 not supplied (Sec25 D)"),
    ("1", "c6_no_structural", "-1471172609803136882"): ("R7", "R2", "N", "E1/E2 accompanying replication and deletion not shown"),
    ("1", "c6_no_structural", "-4828483371988189145"): ("R7", "R2", "N", "E0 later invalidSet/deletion not shown (A and B)"),
    ("1", "c6_no_structural", "1208378653650187478"): ("R7", "R2", "N", "E3/E4 and later reference events not supplied"),
    ("1", "c6_no_structural", "4755774832927257146"): ("R7", "R2", "N", "Later E1 events unshown (A and B)"),
    ("1", "c6_no_structural", "8153093380423260913"): ("R7", "R2", "N", "Deletion INFO not shown, so the stated order is unsupported (A)"),
    ("1", "rag_on", "-1471172609803136882"): ("R7", "R2", "N", "E0 shows 2/30 lines without later invalidSet/deletion; no E0 summary"),
    ("1", "rag_on", "-2748179068428656625"): ("R7", "R2", "N", "E2-E4 not supplied; no E0 summary (A and B)"),
    ("1", "rag_on", "4755774832927257146"): ("R7", "R2", "N", "E2-E4 not supplied; claimed STRUCTURAL line not supplied (A and B)"),
    ("1", "rag_on", "5153629726562998001"): ("R8", "R2", "N", "Claimed E0 STRUCTURAL line not supplied at Stage 1 (A and B; Sec25.4)"),
    ("1", "rag_on", "8170425582713356870"): ("R7", "R2", "N", "E0 later invalidSet/deletion not shown; E2 order differs (A and B)"),
    ("2", "rag_on", "8170425582713356870"): ("R5", "R2", "N", "E2 exceptions continue after Served block; E0/E1 later lines not shown"),
}

# R1 secondary codes (independent defect stated in A's rationale), keyed by session suffix within C1.
R1_SECONDARY = {
    "BGL_00462730": ("R6", "node outage not shown"), "BGL_00463230": ("R6", "node adjacency topology"),
    "BGL_00526660": ("R5", "L5-L6 contradict alternation"), "BGL_00811790": ("R6", "retransmission reported as corrected"),
    "BGL_02413960": ("R6", "system-wide failure inferred"), "BGL_03083390": ("R6", "absence of successful login inferred"),
    "BGL_03100420": ("R6", "system-wide impact inferred"), "BGL_03105720": ("R5", "spans two seconds, not simultaneous"),
    "BGL_04209790": ("R6", "midplane-level inference"), "BGL_04219530": ("R6", "maintenance tone/routine DDR; module fault 73 min later"),
    "BGL_00383780": ("R3", "job timestamp not supplied"),
    "484604947528": ("R6", "unrecorded acknowledgment read as missing"), "469209852763": ("R5", "order contradicted"),
    "874154015679": ("R8", "EXCESS_REPLICATION summary not supplied; four Received shown"),
    "520982816166": ("R5", "invalidSet 17 min later; interleaving"), "687234626664": ("R5", "deletion precedes invalidSet"),
    "195048508449": ("R6", "final pipeline state inferred"), "559993667391": ("R6", "final write result inferred"),
    "777257738197": ("R8", "claimed tags/summary not supplied"), "269906065933": ("R5", "invalidSet 1 h later, not immediate"),
    "589803596520": ("R8", "cited summary/tags not supplied"), "882140964377": ("R5", "order contradicted"),
    "905429642532": ("R6", "deletion read as completed"), "715259754328": ("R6", "excess replication and causation"),
    "883625836733": ("R6", "blockMap inconsistency mechanism"), "899463764797": ("R6", "internal contradiction; deletion read as completed"),
    "665268674798": ("R5", "2 h 55 min gap, not immediate"), "733993773630": ("R6", "other deletion outcomes inferred"),
    "595653348398": ("R5", "update after invalidSet; different DataNodes"), "187341658794": ("R6", "earlier deletions read as failed"),
    "950837680808": ("R8", "claimed summary/tags not supplied"), "391852097103": ("R8", "cited NORMAL_FLOW summary not supplied; timing (R5)"),
    "904897734617": ("R6", "uniqueness to E0; deletion read as success"), "948169600619": ("R5", "order contradicted"),
    "631761580197": ("R5", "verification lines occur hours after the WARN lines (A and B)"),
}
# Adjudicated C1 views whose deciding record (C final) rests on partial coverage, not the normal reference.
R1_C_PARTIAL = {"026695906720", "946914804342"}


def suffix_match(table, stage, cond, cid):
    sess = cid.split("|")[2]
    hits = [k for k in table if k[0] == stage and k[1] == cond and sess.endswith(k[2])]
    if len(hits) > 1:
        raise SystemExit(f"[FAIL] ambiguous decision keys for {cid}: {hits}")
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    d = Path(ap.parse_args().dir)
    with open(d / "views_all.csv", encoding="utf-8-sig", newline="") as fh:
        views = {(r["stage"], r["claim_id"]): r for r in csv.DictReader(fh)}
    with open(d / "coding_sheet.csv", encoding="utf-8-sig", newline="") as fh:
        sheet = list(csv.DictReader(fh))

    used, out = set(), []
    for row in sheet:
        v = views[(row["stage"], row["claim_id"])]
        sess = row["claim_id"].split("|")[2]
        names = NAME_RE.findall(v["claim"])
        extra = {"signature_names": " ".join(names), "sec25_audit": SEC25.get(sess, "") if row["type"] == "pattern_match" else "",
                 "prefill_basis": "", "author_confirm": ""}
        key = suffix_match(R2, row["stage"], row["condition"], row["claim_id"]) if names else None
        if key:
            p, s, f, basis = R2[key]
            used.add(key)
            row.update(code_primary=p, code_secondary=s, criterion_issue_flag=f, coder="PROPOSED")
            extra["prefill_basis"] = "R2 rule: " + basis
        elif row["condition"].startswith("c1") and row["human_ref"] == "unsupported":
            sec = next((v2 for k2, v2 in R1_SECONDARY.items() if sess.endswith(k2)), None)
            if any(sess.endswith(k) for k in R1_C_PARTIAL):
                row.update(code_primary="R7", code_secondary="R1", criterion_issue_flag="N", coder="PROPOSED")
                extra["prefill_basis"] = ("R1 rule: adjudicated; C final rests on partial E0 coverage (local contrast "
                                          "supported, broader characterization not); B cites no normal baseline")
            else:
                row.update(code_primary="R1", code_secondary=sec[0] if sec else "", criterion_issue_flag="N",
                           coder="PROPOSED")
                extra["prefill_basis"] = ("R1 rule: C1 has no normal reference; A/B reject the normal-behavior premise"
                                          + (f"; also {sec[1]}" if sec else ""))
        out.append({**row, **extra})

    missing = set(R2) - used
    if missing:
        raise SystemExit(f"[FAIL] R2 decisions not matched to any row: {sorted(missing)}")
    named_unsup = [r for r in out if r["signature_names"] and r["human_ref"] == "unsupported"]
    unfilled_named = [r["claim_id"] for r in named_unsup if r["coder"] != "PROPOSED"]
    if unfilled_named:
        raise SystemExit(f"[FAIL] named-signature rejections without an R2 decision: {unfilled_named}")

    fields = list(out[0].keys())
    with open(d / "coding_sheet_prefilled.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fields)
        w.writeheader()
        w.writerows(out)

    filled = [r for r in out if r["coder"] == "PROPOSED"]
    r2rows = [r for r in filled if "R2" in (r["code_primary"], r["code_secondary"])]
    r1rows = [r for r in filled if "R1" in (r["code_primary"], r["code_secondary"])]
    summary = {
        "rows": len(out), "prefilled": len(filled), "unfilled": len(out) - len(filled),
        "R1": {"rows": len(r1rows), "primary": sum(r["code_primary"] == "R1" for r in r1rows),
               "secondary_codes": dict(Counter(r["code_secondary"] or "(none)" for r in r1rows if r["code_primary"] == "R1")),
               "pattern": dict(Counter(r["pattern"] for r in r1rows))},
        "R2": {"rows": len(r2rows), "flag": dict(Counter(r["criterion_issue_flag"] for r in r2rows)),
               "pattern_by_flag": {f: dict(Counter(r["pattern"] for r in r2rows if r["criterion_issue_flag"] == f))
                                   for f in ("Y", "N", "REVIEW")},
               "cell_by_flag": {f: dict(Counter(f"S{r['stage']} {r['dataset']} {r['condition']}" for r in r2rows
                                                if r["criterion_issue_flag"] == f)) for f in ("Y", "N", "REVIEW")},
               "sec25_agreement": {f"{r['sec25_audit']}->{r['criterion_issue_flag']}": 0 for r in r2rows if r["sec25_audit"]}},
    }
    for r in r2rows:
        if r["sec25_audit"]:
            summary["R2"]["sec25_agreement"][f"{r['sec25_audit']}->{r['criterion_issue_flag']}"] += 1
    # All named-signature views (any outcome): flag x grader outcome, to avoid reading only disagreement views.
    by_key = {(r["stage"], r["claim_id"]): r for r in out}
    named, used_agreed = [], set()
    for (stage, cid), v in views.items():
        if not NAME_RE.search(v["claim"]):
            continue
        if (stage, cid) in by_key:
            r = by_key[(stage, cid)]
            p, s, f, basis = r["code_primary"], r["code_secondary"], r["criterion_issue_flag"], r["prefill_basis"]
        else:
            k = suffix_match(R2_AGREED, stage, v["condition"], cid)
            if k is None:
                raise SystemExit(f"[FAIL] named-signature view without a decision: {stage} {cid}")
            used_agreed.add(k)
            p, s, f, basis = R2_AGREED[k]
            basis = "R2 rule: " + basis
        named.append({k2: v[k2] for k2 in ("stage", "dataset", "condition", "type", "partition", "claim_id",
                                             "human_ref", "gpt41", "sol", "pattern")} |
                     {"signature_names": " ".join(NAME_RE.findall(v["claim"])), "code_primary": p,
                      "code_secondary": s, "criterion_issue_flag": f, "prefill_basis": basis, "coder": "PROPOSED"})
    if set(R2_AGREED) - used_agreed:
        raise SystemExit(f"[FAIL] unused agreed-view decisions: {sorted(set(R2_AGREED) - used_agreed)}")
    with open(d / "named_signature_views.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, list(named[0].keys()))
        w.writeheader()
        w.writerows(sorted(named, key=lambda r: (r["criterion_issue_flag"], r["stage"], r["condition"], r["claim_id"])))
    summary["named_signature_all_views"] = {
        "views": len(named),
        "by_flag": {f: {"n": sum(r["criterion_issue_flag"] == f for r in named),
                        "gpt41": dict(Counter(r["gpt41"] for r in named if r["criterion_issue_flag"] == f)),
                        "sol": dict(Counter(r["sol"] for r in named if r["criterion_issue_flag"] == f)),
                        "partition": dict(Counter(r["partition"] for r in named if r["criterion_issue_flag"] == f))}
                    for f in ("Y", "N", "REVIEW")},
        "note": "human_ref is unsupported for every named-signature view; grader YES = false acceptance",
    }
    (d / "prefill_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
