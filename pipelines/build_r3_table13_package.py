"""Round 3 Table 13 human evaluation: sample and portable rater package. No LLM.

Sampling is notebook 09 (cells 1 and 3) unchanged: SAMPLE_SIZE 50, SEED 42, stratified_sample() (one session per
signature, largest signatures first, then a proportional fill, then a shuffle). Two Round 3 changes, both decided by
the author (inventory decision 15):
  - the records are the Round 3 full runs (unified split), read in test-split order (screener_outputs.jsonl),
    because the parallel run wrote them in arbitrary order;
  - sessions shown to raters in Round 2 (Table 13 sample, 350-claim judge-validation sample, audit keys) are
    removed before sampling.
The package reuses the Round 2 rater notebook (09b) unchanged; only its data files are new. The evidence index holds
the normalized text of every E1-E5 document of the sampled sessions (the notebook shows those lines).

Usage:
  python pipelines/build_r3_table13_package.py            # draws once, then refuses to redraw a different sample
Outputs (private, gitignored): thesis/r3_human_eval_rater_package/

R3.2 human rating (inventory decision 16, author 2026-12-08): the same procedure on the chronological-split
TF-IDF + LR complete system. Sessions already shown to raters in Round 3 (Table 13 sample and the judge-validation
sample) are removed as well:
  python pipelines/build_r3_table13_package.py --split-protocol chrono --screener tfidf_lr \
      --out thesis/r32_human_eval_rater_package --label-stratified
--label-stratified (author decision 2026-12-08): the plain procedure drew 21 Screener false positives among 50 BGL
sessions (81 of 190 signatures occur only in false positives), so true positives and false positives are sampled
in proportion to the run's false-positive share; notebook 09 stratified_sample is used unchanged within each stratum.
"""

import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipelines"))
from split_artifacts import artifacts  # noqa: E402

SAMPLE_SIZE, SEED = 50, 42
RUN_DIRS = {"BGL": ROOT / "results/round3_runs/BGL_screener_alllinlog_full",
            "HDFS": ROOT / "results_HDFS/round3_runs/HDFS_screener_alllinlog_full"}
R2_PACKAGE = ROOT / "thesis/human_eval_rater_package"
OUT = ROOT / "thesis/r3_human_eval_rater_package"
R2_EXPOSURE = {
    "table13": ROOT / "results/human_eval_postfix_prepared.json",
    "judge_validation": ROOT / "results/r2_judge_validation/sample/sample.json",
    "audit_keys": [ROOT / "thesis/revision_notes" / k for k in
                   ("judge_audit_pilot_key.json", "contrast_audit_key.json", "contrast_audit_ragon_key.json")],
}


R3_EXPOSURE = {  # Round 3 rater-exposed sessions (used for every run other than the Table 13 run)
    "table13": ROOT / "thesis/r3_human_eval_rater_package/results/human_eval_postfix_prepared.json",
    "judge_validation": ROOT / "results/r3_judge_validation/sample/sample.json",
}


def r3_exposed():
    out = set()
    for ds, recs in json.load(open(R3_EXPOSURE["table13"], encoding="utf-8")).items():
        out |= {(ds, r["session_id"]) for r in recs}
    out |= {(c["dataset"], c["session_id"])
            for c in json.load(open(R3_EXPOSURE["judge_validation"], encoding="utf-8"))["claims"]}
    return out


def r2_exposed():
    out = set()
    for ds, recs in json.load(open(R2_EXPOSURE["table13"], encoding="utf-8")).items():
        out |= {(ds, r["session_id"]) for r in recs}
    s = json.load(open(R2_EXPOSURE["judge_validation"], encoding="utf-8"))
    out |= {(c["dataset"], c["session_id"]) for c in s.get("claims", s)}
    for p in R2_EXPOSURE["audit_keys"]:
        out |= {(x["ds"], x["sid"]) for x in json.load(open(p, encoding="utf-8"))}
    return out


# --- notebook 09, cell 3 (verbatim) ---
def get_sig(record):
    return record.get('normalized_signature',
                      record['explanation'].get('signature', {}).get('name', 'UNKNOWN'))


def stratified_sample(records, n, seed):
    """Stratified random sample ensuring max signature coverage."""
    rng = random.Random(seed)
    by_sig = {}
    for r in records:
        by_sig.setdefault(get_sig(r), []).append(r)

    sigs_sorted = sorted(by_sig.keys(), key=lambda s: len(by_sig[s]), reverse=True)

    sampled, used_ids = [], set()
    budget = n

    # Phase 1: one per signature
    for sig in sigs_sorted:
        if budget <= 0:
            break
        pick = rng.choice(by_sig[sig])
        sampled.append(pick)
        used_ids.add(pick['session_id'])
        budget -= 1

    # Phase 2: proportional fill
    if budget > 0:
        pool = [r for sig in sigs_sorted for r in by_sig[sig]
                if r['session_id'] not in used_ids]
        rng.shuffle(pool)
        sampled.extend(pool[:budget])

    rng.shuffle(sampled)
    return sampled
# --- end of verbatim copy ---


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def session_lines(ds, ids, protocol="screener"):
    from src.data_loader import BGLDataLoader, HDFSDataLoader
    if ds == "BGL":
        loader = BGLDataLoader(log_file=str(ROOT / "logs/BGL.log"), windows_size=10, step_size=10,
                               split_protocol=protocol).load()
    else:
        loader = HDFSDataLoader(log_file=str(ROOT / "logs/HDFS.log"),
                                label_file=str(ROOT / "logs/anomaly_label_HDFS.csv"), split_protocol=protocol).load()
    return {s.session_id: s.lines for s in loader.get_sessions() if s.session_id in ids}


def evidence_lines(ds, doc_ids, protocol="screener"):
    """Same as notebook 09 _load_ev_store(): non-empty lines of the session document text."""
    store = json.load(open(artifacts(ds, protocol)["evidence_store"], encoding="utf-8"))
    out = {}
    for doc in store.get("documents", []):
        sid = doc.get("session_id", "")
        if doc.get("evidence_type") == "session" and f"E_{sid}" in doc_ids and sid not in out:
            out[sid] = [l for l in doc.get("text", "").split("\n") if l.strip()]
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split-protocol", default="screener", choices=["screener", "chrono"])
    ap.add_argument("--screener", default="alllinlog", choices=["alllinlog", "tfidf_lr"])
    ap.add_argument("--out", default=None, help="package directory (default thesis/r3_human_eval_rater_package)")
    ap.add_argument("--label-stratified", action="store_true",
                    help="R3.2 (author 2026-12-08): true positives and Screener false positives in proportion to the "
                         "run's false-positive share (round(50 * FP share) false positives); stratified_sample within "
                         "each stratum, then one shuffle of the combined sample")
    args = ap.parse_args()
    global OUT
    table13 = (args.split_protocol, args.screener) == ("screener", "alllinlog")
    if args.out:
        OUT = (ROOT / args.out).resolve()
    if not table13 and (not args.out or OUT == (ROOT / "thesis/r3_human_eval_rater_package").resolve()):
        raise SystemExit("[FAIL] a run other than the Table 13 run needs its own --out package directory")
    run_dirs = RUN_DIRS if table13 else {
        "BGL": ROOT / f"results/round3_runs/BGL_{args.split_protocol}_{args.screener}_full",
        "HDFS": ROOT / f"results_HDFS/round3_runs/HDFS_{args.split_protocol}_{args.screener}_full"}
    exposed = r2_exposed() if table13 else r2_exposed() | r3_exposed()
    prepared, evidence, meta = {}, {}, {"seed": SEED, "sample_size": SAMPLE_SIZE, "procedure":
            "notebook 09 stratified_sample, Round 3 full runs in test-split order, Round 2 rater-exposed sessions "
            "removed" + ("" if table13 else "; Round 3 rater-exposed sessions (Table 13, judge validation) removed"),
            "excluded": {}, "runs": {k: str(v.relative_to(ROOT)) for k, v in run_dirs.items()}}
    if not table13:
        meta.update(split_protocol=args.split_protocol, screener=args.screener)
    for ds, rd in run_dirs.items():
        recs = {r["session_id"]: r for r in read_jsonl(rd / "explanations.jsonl") if r.get("explanation") is not None}
        order = [json.loads(x)["session_id"] for x in open(rd / "screener_outputs.jsonl", encoding="utf-8")
                 if x.strip()]
        ordered = [recs[s] for s in order if s in recs]
        assert len(ordered) == len(recs)
        eligible = [r for r in ordered if (ds, r["session_id"]) not in exposed]
        meta["excluded"][ds] = len(ordered) - len(eligible)
        if args.label_stratified:
            n_fp = round(SAMPLE_SIZE * sum(r["label"] == 0 for r in ordered) / len(ordered))
            tp_s = stratified_sample([r for r in eligible if r["label"] == 1], SAMPLE_SIZE - n_fp, SEED)
            fp_s = stratified_sample([r for r in eligible if r["label"] == 0], n_fp, SEED)
            sample = tp_s + fp_s
            random.Random(SEED).shuffle(sample)
            meta.setdefault("label_strata", {})[ds] = {
                "fp_share_of_explained": sum(r["label"] == 0 for r in ordered) / len(ordered),
                "n_true_positive": len(tp_s), "n_false_positive": len(fp_s)}
        else:
            sample = stratified_sample(eligible, SAMPLE_SIZE, SEED)
        ids = {r["session_id"] for r in sample}
        lines = session_lines(ds, ids, args.split_protocol)
        prepared[ds] = [{
            "session_id": r["session_id"], "dataset": ds, "normalized_signature": get_sig(r),
            "log_lines": lines.get(r["session_id"], ["[LOG LINES NOT FOUND]"]),
            "margin": r["screener"]["margin"], "verification_passed": r.get("verification_passed"),
            "verification_checks": r.get("verification_checks"),
            "verification_failed": r.get("verification_failed_checks"),
            "summary": r["explanation"]["summary"], "claims": r["explanation"]["claims"],
            "evidence_id_mapping": r.get("evidence_id_mapping", {})} for r in sample]
        docs = {v for r in sample for k, v in r["evidence_id_mapping"].items() if k != "E0"}
        evidence.update(evidence_lines(ds, docs, args.split_protocol))
        missing = sum(1 for p in prepared[ds] if p["log_lines"] == ["[LOG LINES NOT FOUND]"])
        sigs = Counter(p["normalized_signature"] for p in prepared[ds])
        print(f"[OK] {ds}: {len(sample)} sessions, {len(sigs)} signatures, excluded {meta['excluded'][ds]} "
              f"rater-exposed sessions; missing log lines {missing}")
        if missing:
            raise SystemExit(f"[FAIL] {ds}: {missing} sessions without log lines")

    res = OUT / "results"
    old = res / "human_eval_postfix_prepared.json"
    if old.exists():
        prev = json.load(open(old, encoding="utf-8"))
        if any([p["session_id"] for p in prev[ds]] != [p["session_id"] for p in prepared[ds]] for ds in prepared):
            raise SystemExit(f"[FAIL] {old} holds a different sample; never redraw a sample in use")
        print(f"[OK] {old.relative_to(ROOT)} unchanged")
        return
    (OUT / "notebooks").mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)
    # Same file names as the Round 2 package, so the unchanged 09b notebook reads them.
    json.dump(prepared, open(old, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump(evidence, open(res / "evidence_index_slim.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(meta, open(OUT / "sample_meta.json", "w", encoding="utf-8"), indent=1)
    shutil.copy(R2_PACKAGE / "notebooks/09b_human_evaluation_rater.ipynb", OUT / "notebooks")
    print(f"[OK] wrote {OUT.relative_to(ROOT)}/ ({len(evidence)} evidence documents)")


if __name__ == "__main__":
    main()
