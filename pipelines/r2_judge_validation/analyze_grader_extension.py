"""Section 41 analysis frozen before dispatch. Keeps reserve and full-frame results separate."""
import argparse
from collections import Counter
from contextlib import closing
import csv
from datetime import datetime
import json
from pathlib import Path

import analyze_human as ah
import grader_extension as ext


def adjusted_frame(claims, reserve):
    if not reserve:
        return ah.frame(claims)
    frame = {}
    for row in claims:
        block = ah.block_of(row)
        population = {"BGL": 338, "HDFS": 196}[row["dataset"]]
        frame.setdefault(block, {"N": population, "sessions": set()})["sessions"].add(row["session_id"])
    for block, entry in frame.items():
        entry["n"] = len(entry["sessions"])
        count = 32 if "/c1_" in block else {"contrast": 42, "observation": 20, "pattern_match": 12}[block.rsplit("/", 1)[1]]
        ext.require(entry["n"] == count, f"Reserve count mismatch for {block}")
    return frame


def with_baselines(cells):
    for row in cells.values():
        supported = row["TP"] + row["FN"]
        unsupported = row["TN"] + row["FP"]
        total = supported + unsupported
        row.update(human_supported_assessable=supported, human_unsupported_assessable=unsupported,
                   sensitivity=1 - row["FRR"] if supported else None,
                   specificity=1 - row["FAR"] if unsupported else None,
                   balanced_accuracy=1 - (row["FAR"] + row["FRR"]) / 2 if supported and unsupported else None,
                   constant_yes_agreement=supported / total if total else None,
                   constant_no_agreement=unsupported / total if total else None)
    return cells


def comparison(claims, human, candidate, baseline):
    cells = {}
    for row in claims:
        cid = row["claim_id"]
        location = ah.by_type(row)[0]
        cell = cells.setdefault(location, Counter())
        h, c, b = human.get(cid), candidate.get(cid), baseline.get(cid)
        if h not in ("supported", "unsupported") or c not in ("YES", "NO") or b not in ("YES", "NO"):
            cell["excluded_from_pair"] += 1
            continue
        desired = "YES" if h == "supported" else "NO"
        transition = {(True, True): "both_correct", (False, False): "both_wrong",
                      (True, False): "candidate_only_correct", (False, True): "baseline_only_correct"}
        cell[transition[c == desired, b == desired]] += 1
        cell[h] += 1
        cell[f"{h}_candidate_error"] += c != desired
        cell[f"{h}_baseline_error"] += b != desired
    return {k: {**v,
                "candidate_minus_baseline_FAR": ((v["unsupported_candidate_error"] -
                                                   v["unsupported_baseline_error"]) / v["unsupported"]
                                                  if v["unsupported"] else None),
                "candidate_minus_baseline_FRR": ((v["supported_candidate_error"] -
                                                   v["supported_baseline_error"]) / v["supported"]
                                                  if v["supported"] else None)}
            for k, v in cells.items()}


def judge_labels(decisions):
    return {cid: {"YES": "supported", "NO": "unsupported"}.get(value) for cid, value in decisions.items()}


def decision_record(model, body):
    return ext.verify_reply(model, body)[1] if body else None


def results_by_model(manifest, attempts):
    rows = []
    for view in manifest["views"]:
        for model in ext.MODELS:
            jid = ext.job_id(view, model)
            cached = manifest["pilot_replies"].get(jid)
            attempt = attempts.get(jid, {})
            body = cached["response"] if cached else json.loads(attempt["response"]) if attempt.get("response") else None
            status = "ok" if cached else attempt.get("status", "pending")
            decision = decision_record(model, body) if status == "ok" else None
            rows.append({**{key: view[key] for key in ("stage", "dataset", "condition", "claim_id", "session_id",
                                                       "type", "partition", "policy", "packet_sha256", "human", "historical")},
                         "model": model, "status": status, "decision": decision, "provenance": "pilot" if cached else "extension",
                         "pilot_job": cached["pilot_job"] if cached else None,
                         "payload_sha": ext.tp.payload_sha(ext.make_payload(view, model)),
                         "resolved_model": body.get("model") if body else None,
                         "fingerprint": body.get("system_fingerprint") if body else None,
                         "http_status": attempt.get("http_status"), "latency": attempt.get("latency"),
                         "cost_usd": attempt.get("cost"), "raw_reply": body})
    return rows


def evaluate(manifest, rows, reserve):
    included = [view for view in manifest["views"] if not reserve or view["partition"] == "reserve"]
    stage1, stage2 = ([view for view in included if view["stage"] == stage] for stage in (1, 2))
    frame = adjusted_frame(stage1, reserve)
    humans = {stage: {view["claim_id"]: view["human"] for view in claims}
              for stage, claims in ((1, stage1), (2, stage2))}
    late = frozenset(manifest["timing"]["late"])
    out = {"human_HDFS_pairs": {
        "all": ah.paired_family(stage1, frame, humans[1], humans[2]),
        "timing_compliant": ah.paired_family(stage1, frame, humans[1], humans[2], late)},
        "stages": {}, "model_HDFS_pairs": {}, "coverage": {}}
    decisions = {}
    for stage, claims in ((1, stage1), (2, stage2)):
        ids = {view["claim_id"] for view in claims}
        ref = humans[stage]
        result = out["stages"][stage] = {}
        decisions[stage] = {}
        for model in ext.MODELS:
            scored = [row for row in rows if row["stage"] == stage and row["model"] == model and row["claim_id"] in ids]
            judge = decisions[stage][model] = {row["claim_id"]: row["decision"] for row in scored}
            out["coverage"][f"{stage}/{model}"] = dict(Counter(row["status"] for row in scored))
            sub = result[model] = {"cells": with_baselines(ah.cells(claims, ref, judge, ah.by_type))}
            domains = sorted({(row["dataset"], row["condition"]) for row in claims})
            sub["weighted"] = {
                f"{dataset}/{condition}": ah.weighted_domain(
                    claims, frame, sorted({ah.block_of(row) for row in claims
                                           if row["dataset"] == dataset and row["condition"] == condition}),
                    condition, ref, judge)
                for dataset, condition in domains}
            if stage == 1:
                prim = [row for row in claims if ah.by_type(row)[0] in ah.PRIMARY_CELLS]
                sub["primary_contrast"] = with_baselines(ah.cells(prim, ref, judge, ah.by_type, ah.Z_PRIMARY))
            sub["reference_sensitivity"] = {name: with_baselines(ah.cells(
                claims, {view["claim_id"]: view[name] for view in claims}, judge, ah.by_type))
                for name in ("A", "B", "majority")}
        result["paired_candidate_vs_baseline"] = comparison(claims, ref, *(decisions[stage][m] for m in ext.MODELS))
        result["gpt41_fresh_vs_same_input_historical"] = {}
        for row in claims:
            if row["partition"] == "pilot":
                continue
            current = decisions[stage][ext.MODELS[1]].get(row["claim_id"])
            cell = result["gpt41_fresh_vs_same_input_historical"].setdefault(ah.by_type(row)[0], Counter())
            cell["missing" if current is None else "same" if current == row["historical"] else "changed"] += 1
    for model in ext.MODELS:
        first, second = (judge_labels(decisions[stage][model]) for stage in (1, 2))
        out["model_HDFS_pairs"][model] = {
            "all": ah.paired_family(stage1, frame, first, second),
            "timing_compliant": ah.paired_family(stage1, frame, first, second, late)}
    return out


def fmt(n):
    return f"{100 * n:.1f}%" if n is not None else "N/A"


def english_report(report):
    status = "complete" if report["complete"] else "provisional"
    header = ["# Section 41 grader extension", "", f"Collection status is **{status}**.",
              f"New valid judgments {report['valid']}/784. Recorded attempts {report['attempts']}. "
              f"Conservative extension cost US${report['cost']:.6f}.", "",
              "## Reserved Stage 1 contrast results", "",
              "| Cell | GPT-4.1 FAR | GPT-6.1 Sol FAR | GPT-4.1 FRR | GPT-6.1 Sol FRR |",
              "|---|---:|---:|---:|---:|"]
    stage = report["reserve"]["stages"][1]
    for key in ah.PRIMARY_CELLS:
        candidate, baseline = (stage[model]["primary_contrast"][key] for model in ext.MODELS)
        header.append(f"| {key} | {fmt(baseline['FAR'])} | {fmt(candidate['FAR'])} | "
                      f"{fmt(baseline['FRR'])} | {fmt(candidate['FRR'])} |")
    header.extend(["", "Percentages use the adjudicated original-guide reference. Review the denominators, intervals,",
                   "coverage and paired regressions in the JSON report before selecting a grader.", "",
                   "The same-claim HDFS comparisons distinguish cited support from support with generation context.",
                   "The existing published faithfulness scores remain historical.", ""])
    return "\n".join(header)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest, digest = ext.load(args.out)
    with closing(ext.ledger(args.out / "extension.sqlite", digest)) as db:
        db.execute("BEGIN")
        valid, n, cost = ext.totals(db)
        used_seconds = db.execute("SELECT COALESCE(SUM(elapsed),0) FROM sessions").fetchone()[0]
        attempts = {row["job"]: dict(row) for row in db.execute("SELECT * FROM attempts ORDER BY id")}
    rows = results_by_model(manifest, attempts)
    old = ext.read_json(ext.HUMAN_REPORT)
    report = {"complete": valid == 784, "manifest_sha256": digest, "valid": valid, "attempts": n,
              "cost": cost, "active_seconds": used_seconds, "prior_cost": manifest["prior_spend"],
              "reference_status": manifest["reference_status"], "stage2_timing": manifest["timing"],
              "primary_historical_J0": old["primary_J0_vs_HS"],
              "human_pre_adjudication_agreement": old["pre_adjudication_agreement"],
              "reserve": evaluate(manifest, rows, True), "full_descriptive": evaluate(manifest, rows, False)}
    target = args.out / datetime.now().strftime("analysis_%Y%m%d_%H%M%S")
    target.mkdir()
    ext.write_json(target / "summary.json", report)
    ext.write_json(target / "decisions.json", rows)
    with (target / "decisions.csv").open("x", encoding="utf-8", newline="") as stream:
        keys = [key for key in rows[0] if key != "raw_reply"]
        writer = csv.DictWriter(stream, keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (target / "README.md").write_text(english_report(report), encoding="utf-8")
    print(f"[OK] {target}")


if __name__ == "__main__":
    main()
