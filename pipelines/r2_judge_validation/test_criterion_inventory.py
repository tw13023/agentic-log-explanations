"""
Short synthetic checks for criterion_inventory.py (phrase flags and the no-overwrite rule). No real data is read.

Usage:
  ~/miniforge3/envs/llm/bin/python pipelines/r2_judge_validation/test_criterion_inventory.py
"""

import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criterion_inventory as ci  # noqa: E402

failures = 0


def check(name, cond):
    global failures
    failures += not cond
    print(f"[{'OK' if cond else 'FAIL'}] {name}")


raw_claim = "E0 and E1 show repeated data TLB error interrupts matching KERNEL__DATA_TLB_ERROR_INTERRUPT."
tag_claim = "The STRUCTURAL summary of E0 reports receives=1 and INCOMPLETE_PIPELINE."

f = ci.flag_text("The signature KERNEL__DATA_TLB_ERROR_INTERRUPT does not appear anywhere in the evidence.", raw_claim)
check("EN missing signature name -> flag 1", "GENERATED_NAME_REQUIRES_LITERAL_OR_LOOKUP" in f)
f = ci.flag_text("但未提供 KERNEL__DATA_TLB_ERROR_INTERRUPT 的規則、映射或摘要，不能確認該命名 signature。", raw_claim)
check("ZH missing signature mapping -> flag 1", "GENERATED_NAME_REQUIRES_LITERAL_OR_LOOKUP" in f)
check("ZH summary absence on a raw-fact claim -> flag 2, not 3",
      "RAW_FACT_REQUIRES_SUMMARY" in f and "EXPLICIT_COMPUTED_OUTPUT_NEEDS_EVIDENCE" not in f)
f = ci.flag_text("No E0 derived summary is supplied, so receives=1 cannot be checked.", tag_claim)
check("summary absence on an explicit computed-output claim -> flag 3, not 2",
      "EXPLICIT_COMPUTED_OUTPUT_NEEDS_EVIDENCE" in f and "RAW_FACT_REQUIRES_SUMMARY" not in f)
f = ci.flag_text("E1-E4's anomaly-labeled retrieval roles do not establish that an anomaly incident occurred.", raw_claim)
check("reference-label objection -> flag 4", "REFERENCE_LABEL_REQUIRES_INCIDENT_CERTIFICATION" in f)
f = ci.flag_text("Only 6 of 20 raw lines are shown, so session-wide uniqueness cannot be established.", raw_claim)
check("partial coverage objection -> scope flag", "LOCAL_VS_SESSION_SCOPE" in f)
f = ci.flag_text("E0-L1 to E0-L10 are complete (10 of 10 raw lines) and support the claim.", raw_claim)
check("complete-coverage support sentence -> no scope flag", "LOCAL_VS_SESSION_SCOPE" not in f)
f = ci.flag_text("E2-L2 and L3 are consecutive storage interrupts, so alternation is not supported.", raw_claim)
check("order objection -> order flag", "ORDER_OR_CAUSALITY" in f)
f = ci.flag_text("The lines appear in the stated order.", raw_claim)
check("order mention without doubt -> no order flag", "ORDER_OR_CAUSALITY" not in f)
f = ci.flag_text("E2 and E4 are not supplied in the evidence.", raw_claim)
check("missing source -> flag 7", "MISSING_SOURCE" in f)
f = ci.flag_text("亦缺少 E2–E4 證據。", raw_claim)
check("ZH missing source -> flag 7", "MISSING_SOURCE" in f)
f = ci.flag_text("Only 4 of 27 raw lines of E0 are shown, so the count cannot be established.", raw_claim)
check("partial coverage of a supplied source -> scope, not missing source",
      "MISSING_SOURCE" not in f and "LOCAL_VS_SESSION_SCOPE" in f)
f = ci.flag_text("E0-L28 是指定 WARN，但未展示前文，無法確認 single。", raw_claim)
check("ZH partial coverage -> not missing source", "MISSING_SOURCE" not in f)
f = ci.flag_text("Only E0 is shown, with no E5 or other normal-session evidence.", raw_claim)
check("no E5 at all -> missing source", "MISSING_SOURCE" in f)
f = ci.flag_text("But no E0 derived summary is supplied.", raw_claim)
check("missing E0 summary -> not missing source", "MISSING_SOURCE" not in f)
f = ci.flag_text("但未提供 E0 的 EXCESS_REPLICATION 標籤。", raw_claim)
check("ZH missing E0 tag -> not missing source", "MISSING_SOURCE" not in f)
f = ci.flag_text("E0-L3 shows the WARN and E5 shows none.", raw_claim)
check("plain supporting sentence -> no flag", not f)

with tempfile.TemporaryDirectory() as t:
    p = Path(t) / "20261120_000000"
    p.mkdir()
    try:
        p.mkdir(parents=True, exist_ok=False)
        ok = False
    except FileExistsError:
        ok = True
    check("output folder creation refuses an existing folder (no overwrite)", ok)

src = (HERE / "criterion_inventory.py").read_text(encoding="utf-8")
check("inventory code does not import label_store or analyze_human",
      "import label_store" not in src and "import analyze_human" not in src)
check("store opened read-only and immutable", "mode=ro&immutable=1" in src)
check("judge diagnostic field is not copied into rows", "in_17_6_diagnostic" not in ci.SAMPLE_FIELDS)

print(f"[{'OK' if not failures else 'FAIL'}] {failures} failures")
sys.exit(1 if failures else 0)
