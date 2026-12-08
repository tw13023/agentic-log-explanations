"""
Local invariant checks for packets.py on small synthetic fixtures (no data files, no model, no network).

Usage:
  ~/miniforge3/envs/llm/bin/python pipelines/r2_judge_validation/check_packets.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import packets as pk  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

RAW = {"E0": ["a1", "a2", "a3"], "E5": ["n1", "n2"]}
MAP = {"E0": "HDFS_blk_1", "E5": "E_HDFS_blk_2"}
SUM5 = "STRUCTURAL: receives=1 received=1 NORMAL_FLOW"
failures = 0


def check(name, cond):
    global failures
    failures += not cond
    print(f"[{'OK' if cond else 'FAIL'}] {name}")


# 1. Legacy J0 equals the published judge function on the same input
from pipelines.rq2_fair_baselines import evidence_text as published_evidence_text  # noqa: E402

claims = [
    {"evidence_ids": ["E0"], "evidence_spans": ["E0-L2 to E0-L3"]},
    {"evidence_ids": ["E0", "E5"], "evidence_spans": ["E0-L1", "E5-L1 to E5-L3"]},  # E5-L3 = summary address
    {"evidence_ids": ["E0"], "evidence_spans": ["E0-L4"]},                         # beyond E0 (summary unnumbered)
    {"evidence_ids": ["E4"], "evidence_spans": ["E4-L1"]},                         # phantom slot
    {"evidence_ids": ["E0"], "evidence_spans": ["lines 1-2"]},                     # unparsable span
    {"evidence_ids": ["E0"], "evidence_spans": []},                                # no span
]
sid_lines = {"HDFS_blk_1": RAW["E0"], "HDFS_blk_2": RAW["E5"]}
check("J0 reproduces rq2_fair_baselines.evidence_text on all fixtures",
      all(pk.legacy_evidence(c, MAP, RAW) == published_evidence_text(c, MAP, sid_lines) for c in claims))

# 2. JC restores only a genuinely addressed retrieved summary line
c = claims[1]
jc = pk.legacy_evidence(c, MAP, RAW, extra_last_line={"E5": SUM5})
check("JC appends the cited E5-L3 summary after the raw E5 lines", jc == "a1\nn1\nn2\n" + SUM5)
check("JC unchanged when the span stops before the summary line",
      pk.legacy_evidence({"evidence_ids": ["E5"], "evidence_spans": ["E5-L1 to E5-L2"]}, MAP, RAW,
                         extra_last_line={"E5": SUM5}) == "n1\nn2")
check("E0-L4 (beyond the last E0 line) yields no evidence and is never restored",
      pk.legacy_evidence(claims[2], MAP, RAW) is None)

# 3. JS carries exactly the J0 raw lines, with addresses and coverage, and no summaries
js = pk.source_aware_evidence(c, MAP, RAW)
check("JS raw lines equal J0 lines", pk.raw_from_js(js) == pk.legacy_evidence(c, MAP, RAW).split("\n"))
check("JS reports the missing cited address E5-L3", "cited addresses not in the source: E5-L3" in js)
check("JS has no STRUCTURAL text", pk.SUMMARY_PREFIX not in js)
check("JS reports complete coverage of E5", "E5: 2 of 2 lines shown (complete source)" in js)
check("JS is None where J0 is None", all((pk.legacy_evidence(x, MAP, RAW) is None) ==
                                         (pk.source_aware_evidence(x, MAP, RAW) is None) for x in claims))

# 4. JA-gen context block keeps E0's summary unnumbered
ctx = pk.derived_context([("E0", "STRUCTURAL: x", None), ("E5", SUM5, "E5-L3")])
check("E0 summary is marked unnumbered", "E0 summary (unnumbered; appended after the E0 log lines)" in ctx)
check("E5 summary keeps its displayed address", "E5 summary (displayed as E5-L3)" in ctx)
check("Empty context adds nothing", pk.derived_context([]) == "")

# 5. v4 complete cited evidence (7.4, 8.1, 18.5 item 6)
DISP = {"E0": {"summary": "STRUCTURAL: e0", "summary_address": None, "summary_visible": True},
        "E5": {"summary": SUM5, "summary_address": "E5-L3", "summary_visible": True}}
c2 = {"evidence_ids": ["E0", "E5"], "evidence_spans": ["E0-L1", "E5-L1 to E5-L3", "E5-L3"]}
recs = pk.cited_records_v4(c2, MAP, RAW, DISP)
check("v4: a cited summary covered by two spans appears exactly once",
      [r["type"] for r in recs].count("derived_cited") == 1)
check("v4: typed raw records equal J0 lines", pk.raw_lines_from_records(recs) ==
      pk.legacy_evidence(c2, MAP, RAW).split("\n"))
js4 = pk.render_v4(recs)
check("v4: cited summary keeps its real address and the CITED label", f"E5-L3 [{pk.CITED_LABEL}]: {SUM5}" in js4)
ctx = pk.context_records_v4(recs, ["E0", "E5"], DISP)
check("v4: context adds the unnumbered E0 summary and never re-adds the cited E5 summary",
      [r["slot"] for r in ctx] == ["E0"] and "unnumbered" in ctx[0]["where"])
ja4 = pk.render_v4(recs, ctx)
check("v4: JA-gen = JS + context block, same legend", ja4.startswith(js4) and js4.startswith(pk.ROLE_LEGEND))
e0x = {"evidence_ids": ["E0"], "evidence_spans": ["E0-L1 to E0-L4"]}  # E0-L4 = would-be summary address
r0 = pk.cited_records_v4(e0x, MAP, RAW, DISP)
check("v4: E0-L(N+1) is a flagged defect, never a cited summary",
      not any(r["type"] == "derived_cited" for r in r0) and any(r.get("flag") == "invalid_address" for r in r0))
DISP_C6 = {"E0": {"summary": None}, "E5": {"summary": None}}
r6 = pk.cited_records_v4(c2, MAP, RAW, DISP_C6)
check("v4: C6-style display (no summaries) adds no summary and JA-gen = JS",
      not any(r["type"] == "derived_cited" for r in r6) and not pk.context_records_v4(r6, ["E0", "E5"], DISP_C6))
cross = {"evidence_ids": ["E0", "E1"], "evidence_spans": ["E0-L2 to E1-L3"]}
MAP1 = {**MAP, "E1": "E_HDFS_blk_3"}
rc = pk.cited_records_v4(cross, MAP1, {**RAW, "E1": ["x1", "x2", "x3"]}, DISP)
check("v4: malformed cross-slot span stays visible with the parser-selected lines",
      any(r.get("flag") == "cross_slot_range" for r in rc) and pk.raw_lines_from_records(rc) == ["a2", "a3"])
check("v4: no 'not in the source' wording", "not in the source" not in pk.render_v4(r0))

# 6. Frozen templates and reply validation (18.4)
import templates as tp  # noqa: E402
from pipelines.rq2_fair_baselines import judge_prompt as published_prompt, JUDGE_SYSTEM  # noqa: E402
check("Template L reproduces the published user prompt byte for byte",
      tp.TEMPLATE_L.format(evidence_text="EV", claim_text="CL") == published_prompt("CL", "EV"))
check("System text equals the published system text", tp.SYSTEM == JUDGE_SYSTEM)
check("Template S differs from L only in the evidence description lines",
      tp.TEMPLATE_S.split("\n")[3:] == tp.TEMPLATE_L.split("\n")[3:] or
      tp.TEMPLATE_S.splitlines()[-3:] == tp.TEMPLATE_L.splitlines()[-3:])
check("Reply parsing: exact YES/NO only; length-truncated is INVALID",
      [tp.parse_reply(x, f) for x, f in (("YES", "stop"), (" NO\n", "stop"), ("Yes", "stop"), ("YES.", "stop"),
                                         ("YES", "length"), (None, "stop"))] ==
      ["YES", "NO", "INVALID", "INVALID", "INVALID", "INVALID"])
p1 = tp.payload("JS-cited-v4", "c", "e")
check("New payloads use gpt-4.1, temperature 0, 16 completion tokens",
      (p1["model"], p1["temperature"], p1["max_completion_tokens"]) == ("gpt-4.1", 0.0, 16))
check("J0 and JC with identical evidence share one payload identity; JS differs",
      tp.payload_sha(tp.payload("J0", "c", "e")) == tp.payload_sha(tp.payload("JC", "c", "e"))
      != tp.payload_sha(tp.payload("JS-cited-v4", "c", "e")))

print(f"[{'OK' if not failures else 'FAIL'}] {failures} failures")
sys.exit(1 if failures else 0)
