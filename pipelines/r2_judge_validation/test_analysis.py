"""
Offline tests for the human-analysis specification (plan 24.2 C1/C2, 24.4, Q23). Synthetic labels in temporary
stores only; the real study store and judge ledger are never opened.

Usage:
  ~/miniforge3/envs/llm/bin/python pipelines/r2_judge_validation/test_analysis.py
"""

import io
import json
import math
import sys
import tempfile
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_human as ah  # noqa: E402
import label_store as ls  # noqa: E402

failures = 0
TZ = timezone(timedelta(hours=8))


def check(name, cond, detail=""):
    global failures
    failures += not cond
    print(f"[{'OK' if cond else 'FAIL'}] {name}" + (f" ({detail})" if detail and not cond else ""))


def close(a, b, eps=1e-9):
    return a is not None and b is not None and abs(a - b) < eps


def quiet(f, *a, **k):
    with redirect_stdout(io.StringIO()):
        return f(*a, **k)


# ---------------------------------------------------------------------------------------------------------------
# 1. Weighted ratio: known tables, unequal probabilities, FPC, Cauchy bound

u = [{"block": "b1", "N": 10, "n": 2, "num": 1, "den": 1}, {"block": "b1", "N": 10, "n": 2, "num": 0, "den": 1},
     {"block": "b2", "N": 10, "n": 4, "num": 1, "den": 1}, {"block": "b2", "N": 10, "n": 4, "num": 1, "den": 1},
     {"block": "b2", "N": 10, "n": 4, "num": 1, "den": 1}, {"block": "b2", "N": 10, "n": 4, "num": 0, "den": 1}]
r = ah.weighted_ratio(u)
# weights 5 and 2.5; R = (5*1 + 2.5*3) / (5*2 + 2.5*4) = 12.5/20
check("Q23: weighted ratio equals the hand-computed value under unequal inclusion probabilities",
      close(r["estimate"], 12.5 / 20) and not close(r["estimate"], 4 / 6))
R = 12.5 / 20
e1 = [1 - R, -R]
e2 = [1 - R] * 3 + [-R]


def var(e, N, n):
    m = sum(e) / n
    return N * N * (1 - n / N) * sum((x - m) ** 2 for x in e) / (n - 1) / n


v1, v2 = var(e1, 10, 2), var(e2, 10, 4)
check("Q23: linearized block variances with FPC combine by the Cauchy bound",
      close(r["se_conservative"], (math.sqrt(v1) + math.sqrt(v2)) / 20))
check("Q23: the Cauchy bound is at least the independence value",
      r["se_conservative"] >= math.sqrt(v1 + v2) / 20 - 1e-12)
cen = ah.weighted_ratio([{"block": "c", "N": 3, "n": 3, "num": x, "den": 1} for x in (1, 0, 1)])
check("Q23: a census block (n = N) has zero sampling variance", close(cen["se_conservative"], 0.0))
z = ah.weighted_ratio([{"block": "z", "N": 5, "n": 2, "num": 0, "den": 0}] * 2)
check("Q23: a zero weighted denominator is N/A, not zero", z["estimate"] is None)
sp = ah.weighted_ratio([{"block": "s", "N": 9, "n": 3, "num": 1, "den": 1}] +
                       [{"block": "s", "N": 9, "n": 3, "num": 0, "den": 0}] * 2)
check("Q23: a sparse/degenerate block is flagged", sp["flags"] != [])
try:
    ah.weighted_ratio([{"block": "x", "N": 9, "n": 3, "num": 1, "den": 1}])
    check("Q23: a block listed with fewer units than n is refused", False)
except ValueError:
    check("Q23: a block listed with fewer units than n is refused", True)

# ---------------------------------------------------------------------------------------------------------------
# 2. Unweighted cells: Wilson, family-wise intervals, zero denominators, U bounds, precision warning

x = ah.rates(8, 2, 6, 4, ah.Z_PRIMARY)
check("cells: FAR, FRR and error among accepted from the 2x2 table",
      close(x["FAR"], 2 / 8) and close(x["FRR"], 4 / 12) and close(x["error_among_accepted"], 2 / 10))
check("cells: family-wise Wilson interval contains the pointwise one",
      x["FAR_ci_familywise"][0] <= x["FAR_ci95"][0] and x["FAR_ci_familywise"][1] >= x["FAR_ci95"][1])
check("cells: Bonferroni z for 8 endpoints", close(ah.Z_PRIMARY, 2.734369, 1e-5))
x0 = ah.rates(5, 0, 0, 1)
check("cells: zero denominator gives N/A, not zero error", x0["FAR"] is None and x0["FAR_ci95"] is None)
check("cells: fewer than 20 per human class raises a precision warning", x["precision_warning"])
b = ah.u_bounds(8, 2, 6, 4, 1, 1)
check("cells: U identification bounds contain the assessable estimate",
      b["FAR"][0] <= 2 / 8 <= b["FAR"][1] and b["FRR"][0] <= 4 / 12 <= b["FRR"][1])
po, kap = ah.kappa2(8, 2, 6, 4)
check("cells: judge-human agreement and kappa", close(po, 14 / 20) and close(kap, (0.7 - 0.5) / 0.5))

# ---------------------------------------------------------------------------------------------------------------
# 3. Synthetic sample + store: reference, contamination, snapshots, paired family, weighted domains

N = {"BGL": 30, "HDFS": 20}
NB = {("rag_on", "contrast"): 5, ("rag_on", "observation"): 2, ("rag_on", "pattern_match"): 2,
      ("c1_norag_e0only", "contrast"): 4}
claims = []
for ds in ("BGL", "HDFS"):
    k = 0
    for (cond, typ), n in NB.items():
        for i in range(n):
            s = f"{ds}_s{k}"
            k += 1
            conds = [cond] + (["c6_no_structural"] if ds == "HDFS" and cond == "rag_on" else [])
            for c in conds:
                claims.append({"claim_id": f"{ds}|{c}|{s}|{typ}", "dataset": ds, "condition": c, "session_id": s,
                               "type": typ, "inclusion_prob": {"num": n, "den": N[ds]},
                               "panel_stage2": ds == "HDFS" and c == "rag_on",
                               "genuine_cited_summary": i == 0})
sample = {"claims": claims}
panel = [c["claim_id"] for c in claims if c["panel_stage2"]]
LAB = ("supported", "unsupported", "unable_to_assess")


def put_labels(con, rater, stage, labels, t0):
    """Insert synthetic label + exposure rows (as an import would) for {claim_id: label}."""
    for j, (cid, lab) in enumerate(sorted(labels.items())):
        iid = f"S{stage}-{abs(hash(cid)) % 10**12:012d}"
        rev = con.execute("SELECT COALESCE(MAX(revision),0) FROM labels WHERE rater=? AND stage=? AND item_id=?",
                          (rater, stage, iid)).fetchone()[0] + 1
        did = f"{rater}-S{stage}-D{j:05d}-{rev}"
        t = (t0 + timedelta(minutes=j)).isoformat()
        con.execute("INSERT INTO exposures VALUES (?,?,?,?,?,?,?,?)", (rater, stage, did, iid, cid, "h", t, did))
        con.execute("INSERT INTO labels VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (rater, stage, iid, cid, rev, lab, f"why {lab}", "lines", did, t, t, "h", f"{did}-{lab}"))


def pick(cid, salt):
    return LAB[(sum(map(ord, cid)) + salt) % 3] if salt >= 0 else "supported"


with tempfile.TemporaryDirectory() as t:
    con = ls.connect(Path(t) / "s.sqlite")
    t0 = datetime(2026, 11, 18, 9, 0, tzinfo=TZ)
    la = {c["claim_id"]: pick(c["claim_id"], 0) for c in claims}
    lb = {c: (v if i % 4 else ("supported" if v != "supported" else "unsupported")) for i, (c, v) in
          enumerate(sorted(la.items()))}
    put_labels(con, "A", 1, la, t0)
    put_labels(con, "B", 1, lb, t0)
    key = lambda lab_: {"items": {f"S1-{abs(hash(c)) % 10**12:012d}": {"claim_id": c} for c in lab_}}  # noqa: E731
    judges = {"J0": {c["claim_id"]: ("YES" if i % 3 else "NO") for i, c in enumerate(claims)},
              "JS-cited-v4": {c["claim_id"]: "YES" for c in claims},
              "JA-gen-v4": {c: "YES" for c in panel}}

    # Provisional before locks
    res = ah.analyze(con, sample, judges)
    check("C1: without both snapshots the result is provisional, never final",
          res["final"] is False and any("PROVISIONAL" in p for p in res["reference_status"]["stage1_HS"]["problems"]))
    quiet(ls.lock_stage1, con, "A", key(la))
    quiet(ls.lock_stage1, con, "B", key(lb))
    snapA = ls.snapshot(con, "A", 1)["sha"]

    # Post-context revision after lock must not change agreement, disagreements or reference
    ag0 = ls.agreement(con, 1)
    set1, sheet1 = ls.freeze_disagreements(con, 1)
    flip = sorted(la)[1]
    put_labels(con, "A", 1, {flip: "supported" if la[flip] != "supported" else "unsupported"},
               t0 + timedelta(days=2))
    check("C2: a post-lock Stage-1 revision leaves agreement unchanged", ls.agreement(con, 1) == ag0)
    set1b, sheet1b = ls.freeze_disagreements(con, 1)
    check("C2: a post-lock revision cannot create or erase a disagreement (same set, same items)",
          set1b == set1 and [r_["item_id"] for r_ in sheet1b] == [r_["item_id"] for r_ in sheet1])
    check("C2: U disagreements are kept in the frozen set",
          any("unable_to_assess" in (r_["label_A"], r_["label_B"]) for r_ in sheet1))
    check("C2: the sheet carries the exact snapshot revisions' rationales",
          all(r_["rationale_A"] == f"why {r_['label_A']}" for r_ in sheet1))
    try:
        ls.import_adjudication(con, set1, [{"item_id": sheet1[0]["item_id"], "label": "supported",
                                            "decided_at": t0.isoformat(), "note": " "}])
        check("C2: an adjudication without a rationale is rejected", False)
    except SystemExit:
        check("C2: an adjudication without a rationale is rejected", True)

    # Adjudicate every Stage-1 disagreement as 'unsupported'
    ls.import_adjudication(con, set1, [{"item_id": r_["item_id"], "label": "unsupported",
                                        "decided_at": t0.isoformat(), "note": "author"} for r_ in sheet1])
    body = json.loads(con.execute("SELECT basis_json FROM adj_sets_v2 WHERE set_id=?", (set1,)).fetchone()[0])
    dis_claims = set(body["disagreements"])

    # Stage 2: both raters label the panel; a Stage-2 adjudication must not leak into Stage 1
    l2a = {c: "supported" for c in panel}
    l2b = {c: ("unsupported" if i == 0 else "supported") for i, c in enumerate(sorted(panel))}
    put_labels(con, "A", 2, l2a, t0 + timedelta(days=3))
    put_labels(con, "B", 2, l2b, t0 + timedelta(days=3))
    check("C1: Stage 2 locks only when every expected panel claim has an answer",
          quiet(ls.lock_stage2, con, "A", panel + ["extra"]) is None)
    quiet(ls.lock_stage2, con, "A", panel)
    quiet(ls.lock_stage2, con, "B", panel)
    set2, sheet2 = ls.freeze_disagreements(con, 2)
    c2 = sorted(panel)[0]
    ls.import_adjudication(con, set2, [{"item_id": sheet2[0]["item_id"], "label": "unable_to_assess",
                                        "decided_at": t0.isoformat(), "note": "stage-2 decision"}])
    hs, _, st1 = ah.reference(con, 1, [c["claim_id"] for c in claims])
    ha, _, st2 = ah.reference(con, 2, panel)
    exp1 = la[c2] if la[c2] == lb[c2] else "unsupported"
    check("C1: a Stage-2 decision on a repeated claim does not overwrite its Stage-1 reference",
          hs[c2] == exp1 and ha[c2] == "unable_to_assess")
    check("C1: Stage-1 reference = agreement or the frozen set's adjudication",
          all(hs[c] == (la[c] if c not in dis_claims else "unsupported") for c in la))
    check("C1: both stages final when locked, complete and adjudicated", st1["final"] and st2["final"],
          str(st1["problems"] + st2["problems"]))
    check("C1: U is a resolved label but not binary support",
          st1["n_unable_to_assess"] > 0 and st1["n_resolved"] == len(claims))

    # Stale or contaminating sets are ignored / refused
    con.execute("INSERT INTO adj_sets_v2 VALUES ('S1-stale', 1, '{}', 'not-the-basis', 'x')")
    con.execute("INSERT INTO adjudication_v2 VALUES ('S1-stale', 1, 'author', ?, 'i', 1, 'supported', 'n', 'x', 'x')",
                (sorted(dis_claims)[0],))
    hs2, _, _ = ah.reference(con, 1, [c["claim_id"] for c in claims])
    check("C1: decisions from a set with another basis are never used", hs2 == hs)
    try:
        ls.freeze_disagreements(con, 1)
        check("C2: a second set with another basis for the same stage is refused", False)
    except SystemExit:
        check("C2: a second set with another basis for the same stage is refused", True)
    con.execute("DELETE FROM adjudication_v2 WHERE set_id='S1-stale'")
    con.execute("DELETE FROM adj_sets_v2 WHERE set_id='S1-stale'")

    # Immutable snapshots
    check("C1: relocking returns the original snapshot",
          quiet(ls.lock_stage1, con, "A", key(la))["labels_sha256"] == snapA)
    con.execute("UPDATE stage1_snapshots SET labels_json=replace(labels_json, 'unsupported', 'supported') "
                "WHERE rater='A'")
    try:
        ls.snapshot(con, "A", 1)
        check("C1: a tampered snapshot is detected", False)
    except SystemExit:
        check("C1: a tampered snapshot is detected", True)
    con.execute("DELETE FROM stage1_snapshots WHERE rater='A'")
    rows = {}
    for r_ in con.execute("SELECT item_id, claim_id, revision, label, rec_sha256 FROM labels WHERE rater='A' AND "
                          "stage=1 AND revision=1"):
        rows[r_[0]] = {"claim_id": r_[1], "revision": r_[2], "label": r_[3], "rec_sha256": r_[4]}
    bj = json.dumps(rows, sort_keys=True)
    import hashlib
    con.execute("INSERT INTO stage1_snapshots VALUES ('A',?,?,?,?,?)",
                (ls.now(), len(rows), bj, hashlib.sha256(bj.encode()).hexdigest(), ls.RELEASE_POLICY))
    check("fixture: original Stage-1 snapshot restored", ls.snapshot(con, "A", 1)["sha"] == snapA)

    # Full analysis on the synthetic store
    res = ah.analyze(con, sample, judges)
    check("analysis: final with complete synthetic references", res["final"],
          str(res["reference_status"]))
    pc = res["primary_J0_vs_HS"]
    check("analysis: exactly the four primary cells", sorted(pc) == sorted(ah.PRIMARY_CELLS))
    cell = pc["HDFS/rag_on/contrast"]
    rag_c = [c for c in claims if c["dataset"] == "HDFS" and c["condition"] == "rag_on" and c["type"] == "contrast"]
    tp = sum(hs[c["claim_id"]] == "supported" and judges["J0"][c["claim_id"]] == "YES" for c in rag_c)
    fp = sum(hs[c["claim_id"]] == "unsupported" and judges["J0"][c["claim_id"]] == "YES" for c in rag_c)
    check("analysis: primary cell counts match a direct count", cell["TP"] == tp and cell["FP"] == fp)
    check("analysis: primary cells carry family-wise intervals", "FAR_ci_familywise" in cell)
    check("analysis: summary subgroups are reported separately",
          "HDFS/rag_on/contrast/cited-summary" in res["secondary"]["J0_vs_HS_all_strata"])

    # Paired family vs a direct computation on fully assessable pairs
    fam = res["paired_HDFS_family"]["intention_to_release"]["C6_HS_minus_RAG_HS"]
    per = {}
    for typ in ah.TYPES:
        ds_ = []
        for c in claims:
            if c["dataset"] == "HDFS" and c["condition"] == "rag_on" and c["type"] == typ:
                c6 = f"HDFS|c6_no_structural|{c['session_id']}|{typ}"
                ya, yb = ah.y(hs[c6]), ah.y(hs[c["claim_id"]])
                if ya is not None and yb is not None:
                    ds_.append(ya - yb)
        per[typ] = ds_
    nb = {"contrast": 5, "observation": 2, "pattern_match": 2}
    num = sum(N["HDFS"] / nb[k] * sum(v) for k, v in per.items())
    den = sum(N["HDFS"] / nb[k] * len(v) for k, v in per.items())
    check("analysis: paired contrast equals the weighted common-assessable direct value",
          close(fam["pooled_equal_type_weight"]["estimate"], num / den))
    lo_, hi_ = fam["U_bounds_pooled"]
    check("analysis: paired U bounds contain the common-assessable estimate",
          lo_ - 1e-12 <= fam["pooled_equal_type_weight"]["estimate"] <= hi_ + 1e-12)
    check("analysis: paired family-wise interval is wider than pointwise",
          fam["pooled_equal_type_weight"]["ci_familywise"][0] <= fam["pooled_equal_type_weight"]["ci"][0])
    all_same = ah.paired_family(claims, ah.frame(claims), {c["claim_id"]: "supported" for c in claims},
                                {c: "supported" for c in panel})
    check("analysis: identical outcomes give a zero paired difference",
          close(all_same["C6_HS_minus_RAG_HAgen"]["pooled_equal_type_weight"]["estimate"], 0.0))
    eq = ah.paired_family(claims, ah.frame(claims),
                          {c["claim_id"]: ("supported" if c["condition"] == "c6_no_structural" or c["type"] ==
                                           "contrast" else "unsupported") for c in claims},
                          {c: "supported" for c in panel})
    check("analysis: pooled paired difference weights the three types equally (not 5:2:2)",
          close(eq["C6_HS_minus_RAG_HS"]["pooled_equal_type_weight"]["estimate"], 2 / 3))

    # Weighted domains
    w = res["weighted_secondary"]["HDFS/rag_on/all_types_J0"]
    vals = {typ: [ah.y(hs[c["claim_id"]]) for c in claims if c["dataset"] == "HDFS" and c["condition"] == "rag_on"
                  and c["type"] == typ] for typ in ah.TYPES}
    num = sum(N["HDFS"] / nb[k] * sum(x for x in v if x is not None) for k, v in vals.items())
    den = sum(N["HDFS"] / nb[k] * sum(x is not None for x in v) for k, v in vals.items())
    check("analysis: weighted all-type support = ratio of weighted totals", close(w["support"]["estimate"], num / den))
    check("analysis: weighted support U bounds bracket the estimate",
          w["support_U_bounds"][0] <= w["support"]["estimate"] <= w["support_U_bounds"][1])
    if w["FAR"]["estimate"] is not None:
        check("analysis: weighted FAR U bounds bracket the estimate",
              w["FAR_U_bounds"][0] - 1e-12 <= w["FAR"]["estimate"] <= w["FAR_U_bounds"][1] + 1e-12)
    check("analysis: C1 has a contrast-only domain and no all-type estimate",
          "HDFS/c1_norag_e0only/contrast_J0" in res["weighted_secondary"] and
          not any(k.startswith("HDFS/c1_norag_e0only/all") for k in res["weighted_secondary"]))

    # Timing: an early Stage-2 display is dropped from the timing-compliant paired result only
    con.execute("INSERT INTO exposures VALUES ('A',2,'A-S2-early','i',?,'h',?,'x')",
                (c2, (t0 + timedelta(hours=1)).isoformat()))
    res2 = ah.analyze(con, sample, judges)
    check("analysis: early Stage-2 display reported; timing-compliant set drops that pair",
          c2 in res2["stage2_timing"]["claims_with_early_display"] and
          res2["paired_HDFS_family"]["timing_compliant"]["RAG_HAgen_minus_RAG_HS"]["n_pairs"] ==
          res2["paired_HDFS_family"]["intention_to_release"]["RAG_HAgen_minus_RAG_HS"]["n_pairs"] - 1)

print(f"[{'OK' if not failures else 'FAIL'}] {failures} failures")
sys.exit(1 if failures else 0)
