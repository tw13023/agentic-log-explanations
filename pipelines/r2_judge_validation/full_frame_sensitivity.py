"""Full-frame GPT-4.1/GPT-6.1 Sol sensitivity on the original RQ2 evidence packets."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
import csv
from datetime import datetime
import json
from pathlib import Path
import random
from statistics import mean

import analyze_judge_runs as stats
import build_run_manifests as legacy
import grader_extension as ext
import packets as pk

FRAMES = {("BGL", "rag_on"): (388, 0.714), ("HDFS", "rag_on"): (245, 0.732),
          ("HDFS", "c6_no_structural"): (245, 0.815)}
EXPECTED = sum(n for n, _ in FRAMES.values()) * 3
INITIAL_RUN = ext.RESULTS / "grader_extension_20261121"
SEED = 20261121
MODELS = ext.MODELS
BASE, CAND = MODELS[1], MODELS[0]
HIST = "published_gpt41"
CLAIM_TYPES = {"observation", "contrast", "pattern_match"}


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def prior_spend(own=None):
    total = ext.prior_spend()
    ledgers = [INITIAL_RUN / "extension.sqlite", *ext.RESULTS.glob("full_frame_sensitivity_*/collection.sqlite")]
    for path in ledgers:
        if own is not None and path.resolve() == own.resolve():
            continue
        with closing(ext.pilot.ro(path)) as db:
            total += ext.totals(db)[2]
    return total


def source_claims(paths):
    texts = {}
    for (ds, condition), path in paths.items():
        for row in read_jsonl(path):
            for index, claim in enumerate(row["explanation"]["claims"]):
                cid = f'{ds}|{condition}|{row["session_id"]}|{index}'
                ext.require(cid not in texts, "Duplicate frozen claim ID")
                texts[cid] = claim["claim"]
    return texts


def by_session(views):
    grouped = defaultdict(list)
    for row in views:
        grouped[row["dataset"], row["condition"], row["session_id"]].append(row)
    ext.require(all(len(items) == 3 and {v["type"] for v in items} == CLAIM_TYPES for items in grouped.values()),
                "Expected one claim of each type per session and condition")
    return grouped


def score_sessions(grouped, decisions):
    scores = defaultdict(dict)
    for (ds, cond, sid), rows in grouped.items():
        labels = [decisions.get(v["claim_id"]) for v in rows]
        if all(label in ("YES", "NO") for label in labels):
            scores[ds, cond][sid] = labels.count("YES") / 3
    return scores


def make_jobs(row, evidence, text, models, encoders):
    user = ext.tp.TEMPLATE_L.format(evidence_text=evidence, claim_text=text)
    legacy_hash = pk.request_hash("gpt-4.1", 0.0, ext.tp.PUBLISHED_MAX_COMPLETION_TOKENS, ext.tp.SYSTEM, user, "J0")
    ext.require(legacy_hash == row["request_sha"]["J0"], "Historical request reconstruction mismatch")
    messages = [{"role": "system", "content": ext.tp.SYSTEM}, {"role": "user", "content": user}]
    for model in models:
        settings = {"temperature": 0.0, "max_completion_tokens": ext.tp.PUBLISHED_MAX_COMPLETION_TOKENS} if model == BASE else {
            "reasoning_effort": "low", "max_completion_tokens": 4096}
        payload = {"model": model, "messages": messages, **settings}
        tokens = sum(len(encoders[model].encode(msg["content"])) for msg in messages) + 32
        ri, ro = ext.pilot.RATE[model]
        worst = ((2 * tokens + 256) * ri + settings["max_completion_tokens"] * ro) / 1e6
        yield {"id": f'{row["claim_id"]}|{model}', "payload": payload, "payload_sha": ext.tp.payload_sha(payload),
               "input_tokens_estimate": tokens, "reserve": worst}


def prepare(out):
    import tiktoken

    recon = stats.RECON
    inventory, packets = recon / "claims_inventory.jsonl", recon / "packets.jsonl"
    paths = {key: ext.ROOT / path for key, path in legacy.CLAIM_SOURCES.items()}
    paths["HDFS", "c6_no_structural"] = ext.ROOT / legacy.FAIR_REL / "HDFS/c6_no_structural.jsonl"
    reconstructed = ext.read_json(recon / "manifest.json")
    for path in paths.values():
        expected = reconstructed["inputs"].get(str(path.relative_to(ext.ROOT)))
        if expected is not None:
            ext.require(ext.pilot.digest(path) == expected, f"Reconstructed source changed: {path.name}")
    texts = source_claims(paths)
    views = [row for row in read_jsonl(inventory) if (row["dataset"], row["condition"]) in FRAMES]
    ext.require(len(views) == len({row["claim_id"] for row in views}) == EXPECTED, "Claim count mismatch")
    claims = set(row["claim_id"] for row in views)
    packet_map = {row["claim_id"]: row["J0"] for row in read_jsonl(packets) if row["claim_id"] in claims}
    ext.require(set(packet_map) == claims, "Missing packet")
    grouped = by_session(views)
    historical = {row["claim_id"]: row["published_decision"] for row in views}
    actual_scores = score_sessions(grouped, historical)
    for frame, (n, expected) in FRAMES.items():
        scores = actual_scores[frame]
        ext.require(len(scores) == n and round(mean(scores.values()), 3) == expected,
                    f"Published frame score or count not reproduced for {frame}")
    ext.require(set(actual_scores["HDFS", "rag_on"]) == set(actual_scores["HDFS", "c6_no_structural"]),
                "HDFS conditions must have identical sessions")
    random.Random(SEED).shuffle(views)
    encoders = dict(zip(MODELS, map(tiktoken.get_encoding, ("o200k_base", "cl100k_base"))))
    jobs = []
    for index, row in enumerate(views):
        cid = row["claim_id"]
        text, evidence = texts[cid], packet_map[cid]
        ext.require(isinstance(evidence, str) and bool(evidence) and not row["automatic_outcome"] and
                    ext.tp.sha(text) == row["claim_sha"] and ext.tp.sha(evidence) == row["packets"]["J0"]["sha"],
                    "Frozen claim or J0 packet identity mismatch")
        order = MODELS if index % 2 == 0 else MODELS[::-1]
        jobs.extend(make_jobs(row, evidence, text, order, encoders))
    sources = [inventory, packets, recon / "manifest.json", *paths.values(),
               Path(__file__).resolve(), Path(ext.__file__).resolve(), Path(ext.tp.__file__).resolve(),
               Path(pk.__file__).resolve(), Path(stats.__file__).resolve(), Path(ext.pilot.__file__).resolve(),
               Path(legacy.__file__).resolve(), INITIAL_RUN / "manifest.json", INITIAL_RUN / "extension.sqlite",
               ext.pilot.STUDY, ext.PILOT / "pilot.sqlite"]
    prior = prior_spend()
    median_output_proxy = {"gpt-6.1-sol": 60, BASE: 1}
    projected = sum((job["input_tokens_estimate"] * ext.pilot.RATE[job["payload"]["model"]][0]
                     + median_output_proxy[job["payload"]["model"]] * ext.pilot.RATE[job["payload"]["model"]][1])
                    / 1e6 for job in jobs)
    # The whole-study ceiling applies across all prior ledgers. No new allocation is implicitly added.
    ext.require(projected + prior < ext.STUDY_CAP_USD, "Estimated collection exceeds study headroom")
    manifest = {"version": "full-frame-J0-v1", "created": datetime.now().astimezone().isoformat(),
                "seed": SEED, "jobs": jobs, "views": [
                    {key: row[key] for key in ("claim_id", "dataset", "condition", "session_id", "type", "claim_index",
                                               "published_decision", "claim_sha", "request_sha")} for row in views],
                "sources_sha256": {str(path.relative_to(ext.ROOT)): ext.pilot.digest(path) for path in sources},
                "prior_accounted": prior, "estimate_usd": projected, "planning_output_tokens_per_job": median_output_proxy,
                "pricing_ceiling_per_million": ext.pilot.RATE, "max_attempts_per_job": 2,
                "caps": {"new_usd": ext.STUDY_CAP_USD - prior, "study_usd": ext.STUDY_CAP_USD,
                         "active_seconds": ext.CAP_SECONDS}}
    out.mkdir()
    ext.write_json(out / "manifest.json", manifest)
    digest = ext.pilot.digest(out / "manifest.json")
    (out / "manifest.sha256").write_text(digest + "\n", encoding="utf-8")
    print(f"[OK] {EXPECTED} fixed claims; {len(jobs)} paired jobs; approx US${projected:.2f}; prior US${prior:.7f}")
    print(f"[OK] Manifest {digest}")


def safe_paired(first, second):
    if not (first.keys() & second.keys()):
        return {"n_sessions": 0, "diff": None, "ci95": [None, None]}
    return stats.paired(first, second)


def report(out, manifest, db):
    ledger_rows = {r["job"]: (r["status"], json.loads(r["response"]) if r["response"] else None, r["cost"])
                   for r in db.execute("SELECT job,status,response,cost FROM attempts ORDER BY id")}
    grouped = by_session(manifest["views"])
    decisions = {HIST: {v["claim_id"]: v["published_decision"] for v in manifest["views"]}, BASE: {}, CAND: {}}
    rows, transitions = [], defaultdict(Counter)
    for view in manifest["views"]:
        cid = view["claim_id"]
        out_row = dict(view)
        for model in (BASE, CAND):
            status, reply, cost = ledger_rows.get(f"{cid}|{model}", ("pending", None, None))
            value = ext.verify_reply(model, reply)[1] if status == "ok" else None
            decisions[model][cid] = value
            out_row.update({f"{model}_decision": value, f"{model}_status": status, f"{model}_cost": cost})
        key = f'{view["dataset"]}/{view["condition"]}/{view["type"]}'
        transitions[key][f"{decisions[BASE][cid]}->{decisions[CAND][cid]}"] += 1
        rows.append(out_row)
    scores = {source: score_sessions(grouped, labels) for source, labels in decisions.items()}
    n, attempts, cost = ext.totals(db)
    elapsed = db.execute("SELECT COALESCE(SUM(elapsed),0) FROM sessions").fetchone()[0]
    summary = {"complete": n == 2 * EXPECTED, "valid_decisions": n, "attempts": attempts,
               "estimated_spend_usd": cost, "active_seconds": elapsed,
               "manifest_sha256": ext.pilot.digest(out / "manifest.json"), "conditions": {},
               "HDFS_gaps": {}, "claim_type_transitions": dict(transitions)}
    for frame, (frame_n, _) in FRAMES.items():
        scope = summary["conditions"]["/".join(frame)] = {"frame_sessions": frame_n}
        per_source = {source: scores[source].get(frame, {}) for source in scores}
        common = set.intersection(*(set(s) for s in per_source.values()))
        scope["common_sessions"] = len(common)
        scope["scores"] = {source: mean(per_source[source][sid] for sid in sorted(common)) if common else None
                           for source in scores}
        scope["complete_sessions_per_source"] = {source: len(per_source[source]) for source in scores}
        scope["candidate_minus_fresh"] = safe_paired(per_source[BASE], per_source[CAND])
        scope["fresh_minus_published"] = safe_paired(per_source[HIST], per_source[BASE])
    hdfs = [("HDFS", "rag_on"), ("HDFS", "c6_no_structural")]
    shared = set.intersection(*(set(s.get(frame, {})) for s in scores.values() for frame in hdfs))
    gaps = {source: {sid: s[hdfs[1]][sid] - s[hdfs[0]][sid] for sid in shared} for source, s in scores.items()}
    summary["HDFS_gaps"] = {"common_sessions": len(shared),
                            "c6_minus_rag": {source: safe_paired(dict.fromkeys(shared, 0.0), values)
                                             for source, values in gaps.items()},
                            "candidate_minus_fresh_gap": safe_paired(gaps[BASE], gaps[CAND])}
    target = out / datetime.now().strftime("report_%Y%m%d_%H%M%S")
    target.mkdir()
    ext.write_json(target / "summary.json", summary)
    with (target / "decisions.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "latest_report.txt").write_text(target.name + "\n", encoding="utf-8")
    print(f"[OK] {'Complete' if summary['complete'] else 'Provisional'} report: {target}", flush=True)


def run(out):
    path = out / "collection.sqlite"
    with ExitStack() as stack:
        for shared in (ext.RESULTS / "locks/section41-study.lock", ext.RESULTS / "locks/Q13.lock",
                       ext.RESULTS / "locks/R4.lock", ext.PILOT / "run.lock"):
            ext.lock(shared, stack)
        manifest, digest = ext.load(out)
        db = stack.enter_context(closing(ext.ledger(path, digest)))
        prior = prior_spend(path)
        ext.require(prior >= manifest["prior_accounted"] - 1e-9, "Prior ledgers no longer reconcile")
        print(f"[START] {len(manifest['jobs'])} jobs; prior accounted US${prior:.7f}", flush=True)

        def progress(message):
            print(message.replace("/784", f"/{len(manifest['jobs'])}"), flush=True)

        reason = ext.run_jobs(db, manifest, ext.transport(), prior, emit=progress)
        n, attempts, cost = ext.totals(db)
        print(f"[STATUS] {reason}; {n}/{len(manifest['jobs'])} valid; {attempts} attempts; US${cost:.6f}", flush=True)
        report(out, manifest, db)
        if reason == "not_sent":
            return 3
        return 0 if reason == "complete" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "report"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.out)
    elif args.command == "run":
        raise SystemExit(run(args.out))
    else:
        manifest, digest = ext.load(args.out)
        with closing(ext.ledger(args.out / "collection.sqlite", digest)) as db:
            db.execute("BEGIN")
            report(args.out, manifest, db)


if __name__ == "__main__":
    main()
