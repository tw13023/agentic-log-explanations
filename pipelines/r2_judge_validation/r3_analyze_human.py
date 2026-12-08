"""
Round 3 (task T9): human-reference analysis of the judge-validation study (Table 19, Suppl. S9).

Runs the frozen Round 2 analysis specification (analyze_human.analyze, SPEC 24.4 v1.1, unchanged) on the Round 3
study with three substitutions only:
  - human reference: the version-2 store of Round 3 (store_v2.reference_v2: A/B agreement from both LOCKED
    snapshots, otherwise adjudicator C's final decision from the current-basis set of that stage);
  - majority-vote sensitivity: store_v2.majority_v2 (A, B and C's BLIND answer);
  - judge decisions: J0 = published (T6) decisions of the Round 3 claim inventory; JS-cited-v4 and JA-gen-v4 from the
    Round 3 judge database (runs R4-HDFS-full and R4-sampleJS).
Nothing is written to the store (read-only connection).

Usage:
  python pipelines/r2_judge_validation/r3_analyze_human.py
Output: results/r3_judge_validation/analysis/human_validation_r3_<timestamp>.{json,txt}
"""

import json
import sqlite3
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import r3_study  # noqa: E402,F401  (applies the Round 3 configuration before the version-2 modules are used)
import config_v2 as cfg  # noqa: E402
import store_v2  # noqa: E402
import label_store as ls  # noqa: E402
import analyze_human as ah  # noqa: E402

R3 = r3_study.R3
STORE = cfg.V2_ROOT / "store" / cfg.V2_STORE_NAME
OUT = R3 / "analysis"


def reference_r3(con, stage, expected, raters=ah.RATERS, keys=None):
    ref, status = store_v2.reference_v2(con, stage, expected)
    b = ls.basis(con, stage, cfg.RATERS)
    lab = {r: {} for r in cfg.RATERS}
    if b is not None:
        for c, v in b["claims"].items():
            for r in cfg.RATERS:
                if r in v:
                    lab[r][c] = v[r]["label"]
    status = {**status, "adjudication_set": status.get("set_id"), "adjudicator": cfg.ADJUDICATOR}
    return ref, lab, status


def majority_r3(con, stage, expected, raters=ah.RATERS):
    mv = store_v2.majority_v2(con, stage, expected)
    b = ls.basis(con, stage, cfg.RATERS)
    sid, _, _ = store_v2.current_set(con, stage)
    final, blind = store_v2._final_and_blind(con, stage, sid)
    a_, b_ = cfg.RATERS
    dis = [c for c in expected if b["claims"][c][a_]["label"] != b["claims"][c][b_]["label"]]
    info = {"available": True, "adjudicator": cfg.ADJUDICATOR, "set_id": sid, "n_disagreements": len(dis),
            "n_blind": sum(c in blind for c in dis),
            "three_way_or_missing": sum(mv[c] is None for c in expected),
            "blind_agrees_with": {r: sum(blind.get(c) == b["claims"][c][r]["label"] for c in dis if c in blind)
                                  for r in cfg.RATERS},
            "final_agrees_with": {r: sum(final.get(c) == b["claims"][c][r]["label"] for c in dis if c in final)
                                  for r in cfg.RATERS},
            "final_differs_from_blind": sum(1 for c in dis if c in blind and c in final and final[c] != blind[c])}
    return mv, info


def fmt_rate(k, n):
    return f"{k}/{n} ({100 * k / n:.1f}%)" if n else "N/A"


def cell_lines(title, d):
    out = [title, f"{'cell':48s}{'n':>4s}{'h.supp':>7s}{'TP':>4s}{'FP':>4s}{'TN':>4s}{'FN':>4s}  {'FAR':>16s}  "
                  f"{'FRR':>16s}  {'kappa':>6s}"]
    for k, v in d.items():
        hs = v["TP"] + v["FN"]
        kap = v["judge_human_kappa"]
        out.append(f"{k:48s}{v['n_claims']:4d}{hs:7d}{v['TP']:4d}{v['FP']:4d}{v['TN']:4d}{v['FN']:4d}  "
                   f"{fmt_rate(v['FP'], v['FP'] + v['TN']):>16s}  {fmt_rate(v['FN'], v['TP'] + v['FN']):>16s}  "
                   f"{'N/A' if kap is None else f'{kap:.3f}':>6s}"
                   + (f"  FAR fw-CI [{v['FAR_ci_familywise'][0]:.3f}, {v['FAR_ci_familywise'][1]:.3f}]"
                      if v.get("FAR_ci_familywise") else ""))
    return out


def main():
    sample = json.loads(r3_study.R3_SAMPLE.read_text(encoding="utf-8"))
    con = sqlite3.connect(f"file:{STORE}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    ah.reference = reference_r3
    ah.majority_reference = majority_r3
    db = R3 / "study_state.sqlite"
    judges = {"J0": ah.judge_published(r3_study.R3_RECON),
              "JS-cited-v4": ah.judge_policy("JS-cited-v4", ("R4-HDFS-full", "R4-sampleJS"), db),
              "JA-gen-v4": ah.judge_policy("JA-gen-v4", ("R4-HDFS-full",), db)}
    res = ah.analyze(con, sample, judges)
    res["round3"] = {"store": str(STORE.relative_to(r3_study.REPO)), "study_version": cfg.STUDY_VERSION,
                     "j0_source": "claims_inventory.jsonl published_decision (T6) of " +
                                  str(r3_study.R3_RECON.relative_to(r3_study.REPO)),
                     "judge_db": str(db.relative_to(r3_study.REPO))}
    res["sensitivity_majority_vote"]["stage2"] = majority_r3(con, 2, [c["claim_id"] for c in sample["claims"]
                                                                       if c["panel_stage2"]])[1]
    OUT.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    p = OUT / f"human_validation_r3_{ts}.json"
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    tmp.replace(p)

    L = [f"Round 3 judge validation, human reference (spec {res['spec']}), final={res['final']}",
         f"reference status: {json.dumps(res['reference_status'], default=str)}",
         f"pre-adjudication agreement: {json.dumps(res['pre_adjudication_agreement'], default=str)}",
         f"majority-vote sensitivity: {json.dumps(res['sensitivity_majority_vote']['stage1'], default=str)}; "
         f"stage 2: {json.dumps(res['sensitivity_majority_vote']['stage2'], default=str)}",
         f"stage-2 timing: {json.dumps(res['stage2_timing'], default=str)}", ""]
    L += cell_lines("PRIMARY: J0 vs HS (family-wise Wilson 1-0.05/8)", res["primary_J0_vs_HS"]) + [""]
    L += cell_lines("SECONDARY: J0 vs HS, all strata", res["secondary"]["J0_vs_HS_all_strata"]) + [""]
    L += cell_lines("SECONDARY: JS-cited-v4 vs HS, all strata", res["secondary"]["JS_vs_HS_all_strata"]) + [""]
    L += cell_lines("SECONDARY: JA-gen-v4 vs HA-gen (Stage 2 panel)", res["secondary"]["JAgen_vs_HAgen_panel"]) + [""]
    L += cell_lines("SENSITIVITY: J0 vs majority (A, B, C blind)",
                    res["sensitivity_majority_vote"]["primary_J0_vs_majority"]) + [""]
    for mode, fam in res["paired_HDFS_family"].items():
        L.append(f"PAIRED HDFS family ({mode}); pooled equal type weight, 95% CI, family-wise CI, U bounds")
        for name, v in fam.items():
            pl = v["pooled_equal_type_weight"]
            pt = "; ".join(f"{t} {x['estimate']:+.3f}" for t, x in v["per_type"].items() if x.get("estimate") is not None)
            L.append(f"  {name:28s} {pl['estimate']:+.3f} CI [{pl['ci'][0]:+.3f}, {pl['ci'][1]:+.3f}] "
                     f"fw [{pl['ci_familywise'][0]:+.3f}, {pl['ci_familywise'][1]:+.3f}] pairs {v['n_pairs']} "
                     f"unresolved {v['n_pairs_unresolved']} | {pt}")
        L.append("")
    L.append("WEIGHTED secondary (support; FAR; FRR)")
    for k, v in res["weighted_secondary"].items():
        f = lambda x: "N/A" if not x or x.get("estimate") is None else f"{x['estimate']:.3f}"
        L.append(f"  {k:70s} support {f(v['support'])}  FAR {f(v.get('FAR'))}  FRR {f(v.get('FRR'))}")
    t = OUT / f"human_validation_r3_{ts}.txt"
    t.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"[{'OK' if res['final'] else 'WARN'}] {p}")


if __name__ == "__main__":
    main()
