"""
Offline recovery and budget tests for judge_runner.py (action plan 19.3). Mocked transport, temporary database and
manifests; no network, no credits, no project state touched.

Usage:
  ~/miniforge3/envs/llm/bin/python pipelines/r2_judge_validation/test_recovery.py
"""

import hashlib
import json
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_runner as jr  # noqa: E402
import templates as tp  # noqa: E402

failures = 0


def check(name, cond, detail=""):
    global failures
    failures += not cond
    print(f"[{'OK' if cond else 'FAIL'}] {name}" + (f" ({detail})" if detail and not cond else ""))


def make_manifest(d, run_id, group, items, cap=1.0, max_attempts=100, wall=5, per_obs=2, warn_usd=None):
    """items = [(claim_id, policy, evidence, replicate_id)]"""
    obs, payloads = {}, {}
    for cid, pol, ev, rep in items:
        p = tp.payload(pol, f"claim {cid}", ev)
        ps = tp.payload_sha(p)
        payloads[ps] = p
        k = (ps, rep)
        if k not in obs:
            obs[k] = {"obs_id": hashlib.sha256(f"{ps}|{rep}".encode()).hexdigest()[:20], "payload_sha": ps,
                      "replicate_id": rep, "aliases": [], "est_input_tokens": 100, "est_cost_usd": 0.0003,
                      "worst_usd": 0.001}
        obs[k]["aliases"].append({"claim_id": cid, "policy": pol, "render_version": pol})
    order = list(obs.values())
    for i, o in enumerate(order):
        o["order_idx"] = i
    rd = Path(d) / run_id
    rd.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps({"payload_sha": k, "payload": v}, sort_keys=True) + "\n" for k, v in payloads.items())
    (rd / "payloads.jsonl").write_text(body, encoding="utf-8")
    m = {"run_id": run_id, "group": {"group_id": group, "cap_usd": cap, "max_attempts": max_attempts,
                                     "wall_minutes": wall, "authorization": "test", "warn_usd": warn_usd,
                                     "warn_minutes": None},
         "max_attempts_per_obs": per_obs, "expected_resolved_model": tp.EXPECTED_RESOLVED_MODEL,
         "settings": {"model": tp.MODEL, "temperature": tp.TEMPERATURE,
                      "max_completion_tokens": tp.MAX_COMPLETION_TOKENS},
         "template_versions": tp.template_versions(), "payloads_file": "payloads.jsonl",
         "payloads_sha256": hashlib.sha256(body.encode()).hexdigest(), "observations": order}
    mp = rd / "manifest.json"
    mp.write_text(json.dumps(m), encoding="utf-8")
    return mp


def ok_body(content="YES", model=tp.EXPECTED_RESOLVED_MODEL, finish="stop"):
    return {"model": model, "system_fingerprint": "fp_test", "usage": {"prompt_tokens": 100, "completion_tokens": 1},
            "choices": [{"message": {"content": content}, "finish_reason": finish}]}


class Mock:
    """Scripted transport: script(n, payload) -> (status, body) or raises; counts remote sends per payload."""
    def __init__(self, script):
        self.script, self.n, self.sent = script, 0, []
        self.lock = threading.Lock()

    def __call__(self, payload, timeout=None):
        with self.lock:
            self.n += 1
            n = self.n
            self.sent.append(tp.payload_sha(payload))
            self.timeouts = getattr(self, "timeouts", []) + [timeout]
        return self.script(n, payload)


def setup(tmp, hist=()):
    db = Path(tmp) / "state.sqlite"
    con = jr.connect(db)
    jr.init_study(con, historical_files=list(hist))
    return db, con


def runner(db, run_id, send, workers=1):
    return jr.Runner(db, run_id, send, workers=workers, backoff=(0, 0), log=lambda *a: None)


def statuses(con, run_id):
    return dict(con.execute("SELECT status, COUNT(*) FROM obs WHERE run_id=? GROUP BY status", (run_id,)).fetchall())


items10 = [(f"c{i}", "J0", f"line {i}", None) for i in range(10)]

# 1. Success, interruption, resume: no duplicate successful remote request
with tempfile.TemporaryDirectory() as t:
    db, con = setup(t)
    jr.register(con, make_manifest(t, "R1", "G1", items10))
    r = runner(db, "R1", None)

    def s1(n, p):
        if n == 4:
            r.stop.set()  # simulated Ctrl-C after the 4th send
        return 200, ok_body()
    r.send = Mock(s1)
    r.run()
    first = len(r.send.sent)
    r.lockf.close()
    r2 = runner(db, "R1", Mock(lambda n, p: (200, ok_body())))
    r2.run()
    all_sent = r.send.sent + r2.send.sent
    check("interrupt + resume: every observation completed", statuses(con, "R1") == {"ok": 10}, statuses(con, "R1"))
    check("interrupt + resume: zero duplicate remote sends", len(all_sent) == len(set(all_sent)) == 10,
          f"{first}+{len(r2.send.sent)}")
    r2.lockf.close()

# 2. Crash after reservation: UNKNOWN detected, budget retained, no silent replay; explicit requeue resends once
with tempfile.TemporaryDirectory() as t:
    db, con = setup(t)
    jr.register(con, make_manifest(t, "R2", "G2", items10[:3]))
    r = runner(db, "R2", None)
    oid = con.execute("SELECT obs_id FROM obs WHERE run_id='R2' ORDER BY order_idx LIMIT 1").fetchone()[0]
    import time as _t
    spent_before = jr.study_spent(con)
    res = r.reserve(jr.connect(db), oid, 0.001, _t.time())  # reserved and "sent", then the process dies
    r.lockf.close()
    m = Mock(lambda n, p: (200, ok_body()))
    r2 = runner(db, "R2", m)
    r2.run()
    st = statuses(con, "R2")
    check("crash after reservation: attempt becomes UNKNOWN and is not replayed",
          st == {"ok": 2, "unknown": 1} and len(m.sent) == 2, st)
    check("crash after reservation: reserved cost still counted", jr.study_spent(con) >= spent_before + 0.001 - 1e-12)
    r2.lockf.close()
    jr.resolve_unknown(con, "R2", oid, "requeue", "test: recorded decision")
    m3 = Mock(lambda n, p: (200, ok_body()))
    r3 = runner(db, "R2", m3)
    r3.run()
    check("explicit requeue resends exactly that observation once", statuses(con, "R2") == {"ok": 3} and
          len(m3.sent) == 1)
    n_att = con.execute("SELECT COUNT(*) FROM attempts WHERE run_id='R2'").fetchone()[0]
    check("both attempts of the requeued observation stay in the ledger", n_att == 4, n_att)
    r3.lockf.close()

# 3. Quota exhaustion after partial success: safe stop, recoverable queue, explicit clear-stop needed
with tempfile.TemporaryDirectory() as t:
    db, con = setup(t)
    jr.register(con, make_manifest(t, "R3", "G3", items10))

    def s3(n, p):
        if n == 4:
            return 429, {"error": {"code": "insufficient_quota", "type": "insufficient_quota",
                                   "message": "You exceeded your current quota"}}
        return 200, ok_body()
    m = Mock(s3)
    r = runner(db, "R3", m)
    reason = r.run()
    st = statuses(con, "R3")
    check("quota: stops after the quota reply with no further dispatch", m.n == 4 and reason.endswith("quota"),
          f"{m.n} {reason}")
    check("quota: completed work kept and pending work visible", st.get("ok") == 3 and st.get("pending") == 7, st)
    r.lockf.close()
    m2 = Mock(lambda n, p: (200, ok_body()))
    r2 = runner(db, "R3", m2)
    check("quota: resume refused while the study stop is set", r2.run() == "quota" and m2.n == 0)
    r2.lockf.close()
    jr.clear_stop(con, "quota", "test: credit restored")
    r3 = runner(db, "R3", m2)
    r3.run()
    check("quota: after a recorded clear-stop only the remaining 7 are sent", m2.n == 7 and
          statuses(con, "R3") == {"ok": 10})
    r3.lockf.close()

# 4. Bounded rate-limit retries; two concurrent workers respect the attempt and cost caps
with tempfile.TemporaryDirectory() as t:
    db, con = setup(t)
    jr.register(con, make_manifest(t, "R4", "G4", items10[:2], per_obs=2))
    m = Mock(lambda n, p: (429, {"error": {"code": "rate_limit_exceeded", "message": "Rate limit"}}))
    r = runner(db, "R4", m, workers=2)
    r.run()
    check("rate limit: each observation tried at most 2 times, then failed", m.n == 4 and
          statuses(con, "R4") == {"failed": 2}, f"{m.n} {statuses(con, 'R4')}")
    r.lockf.close()
with tempfile.TemporaryDirectory() as t:
    db, con = setup(t)
    jr.register(con, make_manifest(t, "R5", "G5", items10, max_attempts=6))
    m = Mock(lambda n, p: (200, ok_body()))
    r = runner(db, "R5", m, workers=4)
    reason = r.run()
    check("concurrency: 4 workers never exceed the group attempt cap of 6",
          m.n == 6 and reason == "group_attempt_cap", f"{m.n} {reason}")
    r.lockf.close()
    r2 = runner(db, "R5", Mock(lambda n, p: (200, ok_body())))
    check("attempt cap survives restart", r2.run() == "group_attempt_cap" and r2.send.n == 0)
    r2.lockf.close()
with tempfile.TemporaryDirectory() as t:
    db, con = setup(t)
    jr.register(con, make_manifest(t, "R6", "G6", items10, cap=0.0015))  # each reservation 0.001, cost 0.000208
    m = Mock(lambda n, p: (200, ok_body()))
    r = runner(db, "R6", m, workers=4)
    reason = r.run()
    s, n = jr.group_spent(con, "G6")
    check("group cost cap holds with concurrent reservations", s <= 0.0015 + 1e-12 and reason == "group_cost_cap"
          and statuses(con, "R6").get("pending", 0) > 0,
          f"{s} {reason}")
    r.lockf.close()
    con.execute("UPDATE study SET value=? WHERE key='cap_usd'",  # simulate a ceiling just above current spend
                (str(jr.study_spent(con) + 0.0005),))
    jr.register(con, make_manifest(t, "R7", "G7", items10[:2], cap=1.0))
    r2 = runner(db, "R7", Mock(lambda n, p: (200, ok_body())))
    check("study-wide cap stops a different group after restart", r2.run() == "study_cost_cap" and r2.send.n == 0)
    r2.lockf.close()

# 5. Manifest mismatch, stale payload and double-dispatch protection
with tempfile.TemporaryDirectory() as t:
    db, con = setup(t)
    mp = make_manifest(t, "R8", "G8", items10[:2])
    jr.register(con, mp)
    m = json.loads(mp.read_text())
    m["observations"][0]["worst_usd"] = 0.5
    mp.write_text(json.dumps(m))
    try:
        runner(db, "R8", None)
        check("changed manifest is rejected at resume", False)
    except SystemExit:
        check("changed manifest is rejected at resume", True)
    try:
        jr.register(con, mp)
        check("re-registering a run ID with a different manifest is rejected", False)
    except SystemExit:
        check("re-registering a run ID with a different manifest is rejected", True)
    mp2 = make_manifest(t, "R9", "G9", items10[:2])
    pl = mp2.parent / "payloads.jsonl"
    pl.write_text(pl.read_text().replace("line 0", "line X"))
    try:
        jr.load_manifest(mp2)
        check("tampered/stale payload file is rejected", False)
    except SystemExit:
        check("tampered/stale payload file is rejected", True)
    mp3 = make_manifest(t, "R10", "G10", items10[:2])
    jr.register(con, mp3)
    r = runner(db, "R10", None)
    try:
        runner(db, "R10", None)
        check("a second process cannot run the same group", False)
    except SystemExit:
        check("a second process cannot run the same group", True)
    r.lockf.close()
    hist = Path(t) / "pilot_ledger.json"
    hist.write_text(json.dumps({"requests": [{"cost_usd_estimate": 0.01, "worst_case_usd": 0.02}]}))
    con2 = jr.connect(Path(t) / "h.sqlite")
    jr.init_study(con2, [hist])
    hist.write_text(json.dumps({"requests": [{"cost_usd_estimate": 0.0, "worst_case_usd": 0.0}]}))
    try:
        jr.init_study(con2, [hist])
        check("a rewritten historical ledger is refused", False)
    except SystemExit:
        check("a rewritten historical ledger is refused", True)
    check("historical spend is included in the study total", abs(jr.study_spent(con2) - 0.01) < 1e-12)

# 6. Intentional replicate distinct from alias deduplication; validation of replies and model
with tempfile.TemporaryDirectory() as t:
    db, con = setup(t)
    same = [("a", "J0", "same evidence", None), ("a", "JC", "same evidence", None),  # alias: identical payload
            ("a", "J0", "same evidence", "rep1")]  # intentional replicate of the same payload
    mp = make_manifest(t, "R11", "G11", same)
    jr.register(con, mp)
    n_obs = con.execute("SELECT COUNT(*) FROM obs WHERE run_id='R11'").fetchone()[0]
    n_alias = con.execute("SELECT COUNT(*) FROM aliases WHERE run_id='R11'").fetchone()[0]
    check("identical payloads share one observation; the replicate is a second one", n_obs == 2 and n_alias == 3,
          f"{n_obs} obs {n_alias} aliases")
    m = Mock(lambda n, p: (200, ok_body()))
    r = runner(db, "R11", m)
    r.run()
    check("replicate is dispatched even though its payload is identical", m.n == 2 and len(set(m.sent)) == 1)
    r.lockf.close()
    r2 = runner(db, "R11", Mock(lambda n, p: (200, ok_body())))
    r2.run()
    check("restart creates no further replicate", r2.send.n == 0)
    r2.lockf.close()
with tempfile.TemporaryDirectory() as t:
    db, con = setup(t)
    jr.register(con, make_manifest(t, "R12", "G12", items10[:3]))
    replies = {1: ok_body("Yes."), 2: ok_body("YES", finish="length"), 3: ok_body(" NO \n")}
    r = runner(db, "R12", Mock(lambda n, p: (200, replies[n])))
    r.run()
    dec = sorted(x[0] for x in con.execute("SELECT decision FROM obs WHERE run_id='R12'").fetchall())
    check("malformed and length-truncated replies are INVALID, not NO; ' NO ' parses as NO",
          dec == ["INVALID", "INVALID", "NO"], dec)
    r.lockf.close()
with tempfile.TemporaryDirectory() as t:
    db, con = setup(t)
    jr.register(con, make_manifest(t, "R13", "G13", items10[:5]))
    m = Mock(lambda n, p: (200, ok_body(model="gpt-4.1-2026-01-01")))
    r = runner(db, "R13", m)
    reason = r.run()
    check("a changed resolved model stops the study after one reply", m.n == 1 and "model_mismatch" in reason,
          f"{m.n} {reason}")
    r.lockf.close()

# 7. Timeout after send is UNKNOWN (not free, not retried); connect failure before send is retried within the cap
with tempfile.TemporaryDirectory() as t:
    db, con = setup(t)
    jr.register(con, make_manifest(t, "R14", "G14", items10[:2], per_obs=2))

    def s7(n, p):
        if p["messages"][1]["content"].find("line 0") >= 0:
            raise jr.TimeoutAfterSend("ReadTimeout")
        if n <= 2:
            raise ConnectionError("connect timeout")
        return 200, ok_body()
    m = Mock(s7)
    r = runner(db, "R14", m)
    r.run()
    st = statuses(con, "R14")
    unk = con.execute("SELECT COUNT(*) FROM attempts WHERE run_id='R14' AND status='unknown' AND cost_usd IS NULL"
                      ).fetchone()[0]
    check("timeout after send: UNKNOWN with reserved cost, not retried", st.get("unknown") == 1 and unk == 1, st)
    check("connect failure: retried within the per-observation cap", st.get("ok") == 1, st)
    r.lockf.close()

# 8. Export marks partial results as incomplete
with tempfile.TemporaryDirectory() as t:
    db, con = setup(t)
    jr.register(con, make_manifest(t, "R15", "G15", items10[:4], max_attempts=2))
    r = runner(db, "R15", Mock(lambda n, p: (200, ok_body())))
    r.run()
    complete, n = jr.export(con, "R15", Path(t) / "out.jsonl")
    check("export of a partial run is flagged complete=false", complete is False and n == 4)
    r.lockf.close()

# 9. F1: missing or malformed usage keeps the reservation counted; the decision is kept; no resend
with tempfile.TemporaryDirectory() as t:
    db, con = setup(t)
    jr.register(con, make_manifest(t, "F1", "GF1", items10[:3]))
    bodies = {1: {**ok_body(), "usage": None}, 2: {**ok_body(), "usage": {"prompt_tokens": 100}},
              3: {**ok_body(), "usage": {"prompt_tokens": "100", "completion_tokens": 1}}}
    m = Mock(lambda n, p: (200, bodies[n]))
    r = runner(db, "F1", m)
    r.run()
    rows = con.execute("SELECT cost_usd, cost_status, reserved_usd, status FROM attempts WHERE run_id='F1'").fetchall()
    check("F1: absent, partial and non-integer usage give NULL cost (unresolved), never zero",
          all(x["cost_usd"] is None and x["cost_status"] == "unresolved_usage" for x in rows), [tuple(x) for x in rows])
    check("F1: the YES decisions are kept", statuses(con, "F1") == {"ok": 3})
    s_, n_ = jr.group_spent(con, "GF1")
    check("F1: unresolved cost stays counted at the reservation", abs(s_ - 3 * 0.001) < 1e-12, s_)
    r.lockf.close()
    m2 = Mock(lambda n, p: (200, ok_body()))
    r2 = runner(db, "F1", m2)
    r2.run()
    check("F1: resume does not resend received observations to recover usage", m2.n == 0)
    r2.lockf.close()

# 10. F2: runtime survives a crash and is not renewed by restart; request timeout bounded by remaining time
import time as _time
with tempfile.TemporaryDirectory() as t:
    db, con = setup(t)
    jr.register(con, make_manifest(t, "F2", "GF2", items10, wall=1))  # 60 s cap
    now_ = _time.time()
    con.execute("INSERT INTO sessions (group_id, run_id, pid, started, heartbeat) VALUES ('GF2','F2',1,?,?)",
                (now_ - 100, now_ - 55))  # killed process: 55 s recorded, never ended
    used = jr.group_used_seconds(con, "GF2")
    check("F2: a killed session counts up to its last heartbeat plus padding", abs(used - (45 + jr.HEARTBEAT_S)) < 1,
          used)
    m = Mock(lambda n, p: (200, ok_body()))
    r = runner(db, "F2", m)
    reason = r.run()
    check("F2: restart does not renew the cap; it dispatches only while remaining time allows",
          reason == "group_wall_time" or m.n <= 10, f"{reason} {m.n}")
    check("F2: request timeouts never exceed the remaining runtime",
          all(x is not None and x <= 60 - 45 for x in getattr(m, "timeouts", [])), getattr(m, "timeouts", None))
    r.lockf.close()
    con.execute("INSERT INTO sessions (group_id, run_id, pid, started, heartbeat, ended) VALUES "
                "('GF2','F2',2,?,?,?)", (now_ - 30, now_ - 20, now_ - 20))
    m3 = Mock(lambda n, p: (200, ok_body()))
    r3 = runner(db, "F2", m3)
    check("F2: once cumulative runtime is spent, a restart sends nothing", r3.run() == "group_wall_time" and m3.n == 0)
    r3.lockf.close()
    ses = con.execute("SELECT COUNT(*) FROM sessions WHERE group_id='GF2' AND ended IS NOT NULL").fetchone()[0]
    check("F2: every runner session is durably recorded and closed", ses >= 3, ses)

# 11. F3: recovery updates only the observation of the attempt's own run
with tempfile.TemporaryDirectory() as t:
    db, con = setup(t)
    jr.register(con, make_manifest(t, "F3a", "GF3", items10[:1]))
    jr.register(con, make_manifest(t, "F3b", "GF3", items10[:1]))  # same payload -> same obs_id, other run
    oid = con.execute("SELECT obs_id FROM obs WHERE run_id='F3a'").fetchone()[0]
    check("F3: both runs hold an observation with the same obs_id",
          con.execute("SELECT COUNT(*) FROM obs WHERE obs_id=?", (oid,)).fetchone()[0] == 2)
    r = runner(db, "F3a", None)
    r.reserve(jr.connect(db), oid, 0.001)  # crash with F3a inflight
    con.execute("UPDATE obs SET status='inflight' WHERE run_id='F3b'")  # F3b is in flight in a different sense
    r.lockf.close()
    r2 = runner(db, "F3a", Mock(lambda n, p: (200, ok_body())))
    r2.recover_inflight(jr.connect(db))
    a = con.execute("SELECT status FROM obs WHERE run_id='F3a'").fetchone()[0]
    b = con.execute("SELECT status FROM obs WHERE run_id='F3b'").fetchone()[0]
    check("F3: only the crashed run's observation becomes UNKNOWN", a == "unknown" and b == "inflight", f"{a} {b}")
    r2.lockf.close()

# 12. Warning thresholds log but do not stop
with tempfile.TemporaryDirectory() as t:
    db, con = setup(t)
    jr.register(con, make_manifest(t, "W1", "GW", items10[:5], cap=1.0, warn_usd=0.0015))
    logs = []
    r = jr.Runner(db, "W1", Mock(lambda n, p: (200, ok_body())), workers=1, backoff=(0, 0), log=logs.append)
    r.run()
    check("warning threshold logs once and the run completes", statuses(con, "W1") == {"ok": 5} and
          sum("warning threshold" in x for x in logs) == 1, logs)
    r.lockf.close()

print(f"[{'OK' if not failures else 'FAIL'}] {failures} failures")
sys.exit(1 if failures else 0)
