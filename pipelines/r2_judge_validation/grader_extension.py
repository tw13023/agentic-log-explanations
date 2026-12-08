"""Freeze and run the Section 41 two-grader extension in a separate ledger."""
import argparse
from collections import Counter
from contextlib import ExitStack, closing
from datetime import datetime
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import signal
import sqlite3
import time

import analyze_human as ah
import exploratory_model_pilot as pilot
import templates as tp

ROOT = pilot.ROOT
RESULTS = pilot.STUDY.parent
PILOT = RESULTS / "model_pilot_20261120_48claims"
HUMAN_REPORT = RESULTS / "analysis/human_validation_20261120_163508.json"
GUIDE_HASH = "d650019acc66a3c69e90ffe5682201c5d9b508dae07aa5a7b2dace63a99a5f15"
REPORT_HASH = "07b4457f9b6af3227e98faaf5f54c0203930bac7f2e6d88f475f4ed761f68a45"
ANN = pilot.ANN
MODELS = pilot.MODELS
CAP_USD, STUDY_CAP_USD, CAP_SECONDS = 20, 40, 9000
REQUEST_SECONDS = 65
STAGES = {1: "stage1", 2: "stage2_r1"}
POLICIES = {1: "JS-cited-v4", 2: "JA-gen-v4"}


def require(condition, message):
    if not condition:
        raise SystemExit(f"[STOP] {message}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def identity(row):
    return row["dataset"], row["session_id"]


def partition(sample, selected):
    pilot_ids = {row["claim_id"] for row in selected}
    sessions = {identity(row) for row in selected}
    require(len(pilot_ids) == len(sessions) == 48, "Pilot identity/count mismatch")
    sampled = {row["claim_id"]: row for row in sample}
    require(len(sampled) == len(sample) == 350, "Duplicate or missing sample claims")
    require(all(row["claim_id"] in sampled and
                all(row[k] == sampled[row["claim_id"]][k]
                    for k in ("dataset", "session_id", "condition", "type"))
                for row in selected), "Pilot cases do not match the frozen sample")
    views = []
    for stage in STAGES:
        for row in sample:
            if stage == 2 and not row["panel_stage2"]:
                continue
            group = "reserve"
            if identity(row) in sessions:
                group = "pilot" if stage == 1 and row["claim_id"] in pilot_ids else "completion"
            views.append(dict(row, stage=stage, partition=group))
    require(Counter((r["stage"], r["partition"]) for r in views) ==
            {(1, "reserve"): 286, (2, "reserve"): 74, (1, "pilot"): 48,
             (1, "completion"): 16, (2, "completion"): 16}, "Frozen partition counts differ from Section 41")
    return views


def read_packets(stage, rater, expected):
    bundle = ANN / f"rater_bundles/rater_{rater}" / STAGES[stage]
    keys = ANN / f"keys/key_rater_{rater}_{STAGES[stage]}.json"
    packets = bundle / "data/items.jsonl"
    guide = bundle / "GUIDE.md"
    require(pilot.digest(guide) == GUIDE_HASH, "Guide differs from delivered original")
    key = read_json(keys)["items"]
    out = {}
    with packets.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            cid = key[item["item_id"]]["claim_id"]
            require(cid not in out and tp.sha(item["evidence"]) == item["packet_sha256"],
                    "Packet identity or integrity mismatch")
            out[cid] = {k: item[k] for k in ("claim", "evidence", "packet_sha256")}
    require(set(out) == expected, "Human packet set differs from frozen sample")
    return out, (keys, packets, guide)


def make_payload(view, model):
    baseline = model == MODELS[1]
    settings = {"max_completion_tokens": 16, "temperature": 0} if baseline else {
        "max_completion_tokens": 4096, "reasoning_effort": "low"}
    return {"model": model, "messages": [
        {"role": "system", "content": tp.SYSTEM},
        {"role": "user", "content": tp.TEMPLATE_S.format(
            evidence_text=view["evidence"], claim_text=view["claim"])}], **settings}


def verify_reply(model, body):
    if not isinstance(body, dict) or body.get("model") != model:
        return "model_mismatch", None
    choices = body.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        return "invalid", None
    choice = choices[0]
    message = choice.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    decision = tp.parse_reply(content if isinstance(content, str) else None, choice.get("finish_reason"))
    return ("ok", decision) if decision in ("YES", "NO") else ("invalid", None)


def job_id(view, model):
    return f'{view["stage"]}|{view["claim_id"]}|{model}'


def prior_spend():
    with closing(pilot.ro(pilot.STUDY)) as db:
        formal = db.execute("SELECT COALESCE(SUM(usd),0) FROM historical").fetchone()[0]
        formal += db.execute("SELECT COALESCE(SUM(COALESCE(cost_usd,reserved_usd)),0) FROM attempts").fetchone()[0]
    with closing(pilot.ro(PILOT / "pilot.sqlite")) as db:
        return formal + pilot.counted(db)


def prepare(out):
    import tiktoken

    pm_path = PILOT / "manifest.json"
    require(pilot.digest(pm_path) == (PILOT / "manifest.sha256").read_text().strip(), "Pilot manifest hash mismatch")
    require(pilot.digest(HUMAN_REPORT) == REPORT_HASH, "Preserved human report hash mismatch")
    pm = read_json(pm_path)
    views = partition(read_json(pilot.SAMPLE)["claims"], pm["cases"])
    sources = [pilot.SAMPLE, pilot.STUDY, ANN / "store/labels.sqlite",
               pm_path, PILOT / "pilot.sqlite", HUMAN_REPORT, ah.RECON / "claims_inventory.jsonl"]
    sources.extend(Path(__file__).resolve().with_name(name) for name in
                   ("grader_extension.py", "analyze_grader_extension.py", "test_grader_extension.py",
                    "analyze_human.py", "label_store.py", "templates.py", "exploratory_model_pilot.py"))
    reference_status, timing = {}, None
    with closing(pilot.ro(ANN / "store/labels.sqlite")) as db:
        keys = ah.key_map(ANN / "keys")
        for stage in STAGES:
            stage_views = [row for row in views if row["stage"] == stage]
            ids = {row["claim_id"] for row in stage_views}
            packets, a_sources = read_packets(stage, "A", ids)
            b_packets, b_sources = read_packets(stage, "B", ids)
            require(packets == b_packets, "A/B received different claim or evidence text")
            sources.extend((*a_sources, *b_sources))
            reference, raters, status = ah.reference(db, stage, sorted(ids), keys=keys)
            require(status["final"], "Human reference is not fully locked")
            reference_status[stage] = status
            majority, _ = ah.majority_reference(db, stage, sorted(ids))
            if stage == 2:
                deviations, late = ah.timing_deviations(db, sorted(ids))
                timing = {"deviations": deviations, "late": sorted(late)}
            for row in stage_views:
                cid = row["claim_id"]
                row.update(packets[cid], human=reference[cid], A=raters["A"][cid],
                           B=raters["B"][cid], majority=majority[cid])
    with closing(pilot.ro(pilot.STUDY)) as db:
        historic = {(row["claim_id"], row["policy"], row["payload_sha"]): row["decision"]
                    for row in db.execute(
                        "SELECT a.claim_id,a.policy,o.payload_sha,o.decision FROM aliases a "
                        "JOIN obs o ON a.obs_id=o.obs_id AND a.run_id=o.run_id "
                        "WHERE a.run_id IN ('R4-HDFS-full','R4-sampleJS') AND o.status='ok' "
                        "AND o.resolved_model=?", (MODELS[1],))}
    original = ah.judge_published()
    historical_reference = read_json(HUMAN_REPORT)
    require(ah.cells([x for x in views if x["stage"] == 1 and ah.by_type(x)[0] in ah.PRIMARY_CELLS],
                     {x["claim_id"]: x["human"] for x in views if x["stage"] == 1}, original,
                     ah.by_type, ah.Z_PRIMARY) == historical_reference["primary_J0_vs_HS"],
            "Original J0 cells do not reproduce the preserved human report")
    pilot_jobs = {(j["claim_id"], j["model"]): j for j in pm["jobs"]}
    with closing(pilot.ro(PILOT / "pilot.sqlite")) as db:
        cached = {row["job"]: json.loads(row["response"])
                  for row in db.execute("SELECT job,response FROM attempts WHERE status='ok'")}
    require(len(cached) == 96, "Pilot replies are incomplete")
    encoders = dict(zip(MODELS, map(tiktoken.get_encoding, ("o200k_base", "cl100k_base"))))
    jobs, reused = [], {}
    for index, row in enumerate(sorted(views, key=lambda x: (
        {"reserve": 0, "completion": 1, "pilot": 2}[x["partition"]], x["stage"],
        tp.sha("20261121|" + x["claim_id"])
    ))):
        cid, stage = row["claim_id"], row["stage"]
        # Historical requests used the 4.1 alias and a float zero, then resolved to the same pinned snapshot.
        policy_payload = tp.payload(POLICIES[stage], row["claim"], row["evidence"])
        baseline_sha = tp.payload_sha(policy_payload)
        row["historical"] = historic.get((cid, POLICIES[stage], baseline_sha))
        require(row["historical"] in ("YES", "NO"), "Matching historic JS/JA response missing")
        row["policy"] = POLICIES[stage]
        for model in MODELS if index % 2 == 0 else MODELS[::-1]:
            payload = make_payload(row, model)
            jid = job_id(row, model)
            if row["partition"] == "pilot":
                old = pilot_jobs[cid, model]
                body = cached[old["id"]]
                require(payload == old["payload"] and verify_reply(model, body)[0] == "ok",
                        "Pilot alias payload or reply does not match")
                reused[jid] = {"pilot_job": old["id"], "response": body, "payload_sha": tp.payload_sha(payload)}
                continue
            tokens = sum(len(encoders[model].encode(m["content"])) for m in payload["messages"]) + 32
            ri, ro = pilot.RATE[model]
            reserve = ((2 * tokens + 256) * ri + payload["max_completion_tokens"] * ro) / 1e6
            jobs.append({"id": jid, "partition": row["partition"], "stage": stage,
                         "payload": payload, "payload_sha": tp.payload_sha(payload),
                         "input_tokens_estimate": tokens, "reserve": reserve})
    require(len(jobs) == 784 and len(reused) == 96, "Unexpected number of fresh and cached jobs")
    manifest = {"version": "section41-v1", "created": datetime.now().astimezone().isoformat(),
                "caps": {"new_usd": CAP_USD, "study_usd": STUDY_CAP_USD, "active_seconds": CAP_SECONDS},
                "pricing_ceiling_per_million": pilot.RATE, "max_attempts_per_job": 2,
                "sources_sha256": {str(path.relative_to(ROOT)): pilot.digest(path) for path in sources},
                "prior_spend": prior_spend(), "pilot_replies": reused, "reference_status": reference_status,
                "timing": timing, "views": views, "jobs": jobs}
    out.mkdir(parents=False, exist_ok=False)
    write_json(out / "manifest.json", manifest)
    (out / "manifest.sha256").write_text(pilot.digest(out / "manifest.json") + "\n", encoding="utf-8")
    print(f"[OK] 360 reserve, 32 completion, 48 pilot views; 784 new jobs; prior spend ${manifest['prior_spend']:.7f}")
    print(f"[OK] Manifest {pilot.digest(out / 'manifest.json')}")


def load(out):
    path = out / "manifest.json"
    digest = pilot.digest(path)
    require(digest == (out / "manifest.sha256").read_text().strip(), "Manifest hash mismatch")
    manifest = read_json(path)
    for name, expected in manifest["sources_sha256"].items():
        require(pilot.digest(ROOT / name) == expected, f"Frozen source changed: {name}")
    return manifest, digest


def ledger(path, digest):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.executescript("""
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS meta (manifest TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY, started REAL NOT NULL, elapsed REAL NOT NULL DEFAULT 0,
            closed INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS attempts (
            id INTEGER PRIMARY KEY, job TEXT NOT NULL, session INTEGER NOT NULL, status TEXT NOT NULL,
            reserve REAL NOT NULL, cost REAL, latency REAL, response TEXT, http_status INTEGER,
            started REAL NOT NULL);
        CREATE UNIQUE INDEX IF NOT EXISTS one_success ON attempts(job) WHERE status='ok';
    """)
    row = db.execute("SELECT manifest FROM meta").fetchone()
    if row is None:
        db.execute("INSERT INTO meta VALUES (?)", (digest,))
    else:
        require(row["manifest"] == digest, "Ledger already bound to another manifest")
    db.commit()
    return db


def totals(db):
    return db.execute("SELECT COUNT(CASE WHEN status='ok' THEN 1 END), COUNT(*), "
                      "COALESCE(SUM(COALESCE(cost,reserve)),0) FROM attempts").fetchone()


class RequestDeadline(Exception):
    """The outcome is uncertain once a request has been dispatched."""


def transport():
    import os
    import requests
    from dotenv import dotenv_values

    key = os.environ.get("OPENAI_API_KEY") or dotenv_values(ROOT / ".env").get("OPENAI_API_KEY")
    require(bool(key), "Existing credential unavailable")
    client = requests.Session()

    def deadline(*_):
        raise RequestDeadline()

    def send(payload):
        previous = signal.signal(signal.SIGALRM, deadline)
        signal.setitimer(signal.ITIMER_REAL, REQUEST_SECONDS)
        try:
            response = client.post("https://api.openai.com/v1/chat/completions", json=payload,
                                   headers={"Authorization": "Bearer " + key},
                                   timeout=(10, 52), allow_redirects=False)
            return response.status_code, response.json()
        except requests.exceptions.ConnectTimeout:
            raise ConnectionError("connect_timeout") from None
        except requests.exceptions.ConnectionError as exc:
            if any(fragment in str(exc).lower() for fragment in
                   ("name resolution", "failed to resolve", "network is unreachable", "operation not permitted")):
                raise ConnectionError("local_connect_failure") from None
            raise RequestDeadline() from None
        except (requests.exceptions.RequestException, ValueError):
            raise RequestDeadline() from None
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)

    return send


def recover(db):
    with db:
        db.execute("UPDATE sessions SET elapsed=elapsed+?,closed=1 WHERE closed=0", (REQUEST_SECONDS,))
        db.execute("UPDATE attempts SET status='unknown' WHERE status='inflight'")


def run_jobs(db, manifest, send, prior, limit=None, clock=time.monotonic, emit=print):
    recover(db)
    statuses = {}
    for attempt in db.execute("SELECT job,status FROM attempts ORDER BY id"):
        statuses.setdefault(attempt["job"], []).append(attempt["status"])
    if any(status in ("unknown", "invalid", "model_mismatch", "quota", "auth", "http_error", "usage_exceeded")
           for attempts in statuses.values() for status in attempts):
        return "prior dispatch needs reconciliation"
    elapsed_prior = db.execute("SELECT COALESCE(SUM(elapsed),0) FROM sessions").fetchone()[0]
    started = clock()
    sid = db.execute("INSERT INTO sessions(started) VALUES (?)", (time.time(),)).lastrowid
    db.commit()
    dispatched = 0
    try:
        for job in manifest["jobs"]:
            jid = job["id"]
            attempts = statuses.get(jid, [])
            if "ok" in attempts:
                continue
            if limit is not None and dispatched >= limit:
                return "requested checkpoint"
            if len(attempts) >= manifest["max_attempts_per_job"]:
                return "safe connection retry exhausted"
            spent = totals(db)[2]
            if elapsed_prior + clock() - started + REQUEST_SECONDS >= manifest["caps"]["active_seconds"]:
                return "active time cap"
            if (spent + job["reserve"] > manifest["caps"]["new_usd"] or
                    prior + spent + job["reserve"] > manifest["caps"]["study_usd"]):
                return "spend cap"
            with db:
                db.execute("UPDATE sessions SET elapsed=? WHERE id=?", (clock() - started, sid))
                aid = db.execute("INSERT INTO attempts(job,session,status,reserve,started) VALUES (?,?,?,?,?)",
                                 (jid, sid, "inflight", job["reserve"], time.time())).lastrowid
            model = job["payload"]["model"]
            sent_at = clock()
            body, code, cost = None, None, None
            try:
                code, reply = send(job["payload"])
            except ConnectionError:
                status, cost = "not_sent", 0.0
            except (RequestDeadline, OSError):
                status = "unknown"
            else:
                if not isinstance(reply, dict):
                    status = "unknown"
                elif code == 200:
                    status, _ = verify_reply(model, reply)
                    body = {key: reply[key] for key in
                            ("id", "model", "choices", "usage", "system_fingerprint", "service_tier") if key in reply}
                    usage = body.get("usage")
                    usage = usage if isinstance(usage, dict) else {}
                    counts = [usage.get(k) for k in ("prompt_tokens", "completion_tokens")]
                    if all(type(n) is int and n >= 0 for n in counts):
                        rate = manifest["pricing_ceiling_per_million"][model]
                        cost = sum(n * r for n, r in zip(counts, rate)) / 1e6
                        if cost > job["reserve"]:
                            status = "usage_exceeded"
                else:
                    error = reply.get("error")
                    error = error if isinstance(error, dict) else {}
                    body = {"error": {k: error.get(k) for k in ("code", "type")}}
                    status = "auth" if code in (401, 403) else "quota" if code == 429 else "http_error"
            with db:
                db.execute("UPDATE attempts SET status=?,cost=?,latency=?,response=?,http_status=? WHERE id=?",
                           (status, cost, clock() - sent_at, json.dumps(body), code, aid))
                db.execute("UPDATE sessions SET elapsed=? WHERE id=?", (clock() - started, sid))
            dispatched += 1
            if status != "ok":
                return status
            count, _, spent = totals(db)
            if count in (2, 572, 720, 784) or count % 40 == 0:
                emit(f"[PROGRESS] {count}/784 new grading decisions; accounted US${spent:.6f}")
        return "complete"
    finally:
        # Leave the session recoverable after an interruption between reservation and response.
        if not db.execute("SELECT 1 FROM attempts WHERE session=? AND status='inflight'", (sid,)).fetchone():
            with db:
                db.execute("UPDATE sessions SET elapsed=?,closed=1 WHERE id=?", (clock() - started, sid))


def lock(path, stack):
    stream = stack.enter_context(path.open("a"))
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"[STOP] Another research process holds {path.name}") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "check", "run", "status"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.out)
        return
    manifest, digest = load(args.out)
    if args.command == "check":
        worst = sum(j["reserve"] for j in manifest["jobs"])
        print(f"[OK] {len(manifest['jobs'])} frozen jobs; sum of conservative reservations US${worst:.6f}")
        return
    with ExitStack() as stack:
        if args.command == "run":
            for path in (RESULTS / "locks/section41-study.lock", RESULTS / "locks/Q13.lock",
                         RESULTS / "locks/R4.lock", PILOT / "run.lock"):
                lock(path, stack)
            require(not any(other.parent.resolve() != args.out.resolve() for other in
                            RESULTS.glob("grader_extension_*/extension.sqlite")),
                    "Another extension ledger exists; reconcile it before dispatch")
        db = stack.enter_context(closing(ledger(args.out / "extension.sqlite", digest)))
        reason = run_jobs(db, manifest, transport(), prior_spend(), args.limit,
                          emit=lambda message: print(message, flush=True)) if args.command == "run" else "status"
        count, n, spend = totals(db)
        print(f"[STATUS] {reason}; {count}/784 valid; {n} attempts; extension US${spend:.7f}")
        if reason not in ("complete", "status", "requested checkpoint"):
            raise SystemExit(2)


if __name__ == "__main__":
    main()
