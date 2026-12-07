"""
Round-2 judge validation: resumable, budget-safe judge runner (action plan 18.4, 18.5, 19.2).

All state lives in one SQLite database (WAL, synchronous=FULL), results/r2_judge_validation/study_state.sqlite:
  study       study-level settings: US$40 ceiling, stop reason (quota / auth / model change)
  historical  read-only spend imported once from the pilot and 17.6 ledgers (file hash pinned; never rewritten)
  groups      approval groups with their incremental caps (Q13: US$1 / 323 attempts / 5 min; R4: US$12 / 60 min)
  runs        registered immutable manifests (manifest SHA pinned; a changed manifest is rejected)
  obs         one row per observation = unique (payload SHA, replicate ID) within a run
  aliases     (claim, policy) pairs served by an observation (identical payloads within one comparison block)
  attempts    one row per dispatch, reserved BEFORE sending (status inflight), then ok / invalid / transient /
              quota / auth / http_error / unknown

Accounting: an attempt counts its usage cost when known, otherwise its reserved worst case (inflight, unknown and
every failed attempt; failed attempts may have been charged). Caps checked inside one BEGIN IMMEDIATE transaction
before each dispatch: group spend, group attempts, per-observation attempts, group wall time and the study ceiling
(historical + all attempts). A second process cannot run the same group (file lock). On start, inflight attempts left
by a crash become UNKNOWN; UNKNOWN observations are never resent automatically (see resolve-unknown).

Replies: exact YES/NO after stripping whitespace, with finish_reason=stop; anything else is INVALID and saved.
A resolved model other than the expected snapshot stops the study (status model_mismatch).

Commands (no network unless `run`):
  python pipelines/r2_judge_validation/judge_runner.py dry-run  --manifest <manifest.json>
  python pipelines/r2_judge_validation/judge_runner.py register --manifest <manifest.json>
  python pipelines/r2_judge_validation/judge_runner.py status   [--run-id <id>]
  python pipelines/r2_judge_validation/judge_runner.py run      --run-id <id> [--workers 4]      (paid)
  python pipelines/r2_judge_validation/judge_runner.py resolve-unknown --run-id <id> --obs-id <id>
         --action requeue|abandon --note "<who/why>"
  python pipelines/r2_judge_validation/judge_runner.py clear-stop --reason quota --note "<who/why>"
  python pipelines/r2_judge_validation/judge_runner.py export   --run-id <id>    (decisions per alias)
"""

import argparse
import fcntl
import hashlib
import json
import os
import signal
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import templates as tp  # noqa: E402

OUT_ROOT = REPO_ROOT / "results/r2_judge_validation"
DEFAULT_DB = OUT_ROOT / "study_state.sqlite"
STUDY_CAP_USD = 40.0
PRICE_IN, PRICE_OUT = 2.00, 8.00  # USD / 1M tokens, GPT-4.1 standard tier (checked 2026-11-16)
PRICE_SOURCE = "https://developers.openai.com/api/docs/models/gpt-4.1 (checked 2026-11-16)"
HISTORICAL = [OUT_ROOT / "pilot_ledger.json", OUT_ROOT / "judge_ledger.json"]
URL = "https://api.openai.com/v1/chat/completions"
COUNTED = "COALESCE(cost_usd, reserved_usd)"


class TimeoutAfterSend(Exception):
    """The request may have reached the server; its outcome (and charge) is unknown."""


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def file_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def connect(db):
    con = sqlite3.connect(str(db), timeout=60, isolation_level=None, check_same_thread=False)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=FULL")
    con.row_factory = sqlite3.Row
    return con


SCHEMA = """
CREATE TABLE IF NOT EXISTS study (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS historical (source TEXT PRIMARY KEY, sha256 TEXT, usd REAL, requests INTEGER, imported TEXT);
CREATE TABLE IF NOT EXISTS groups (group_id TEXT PRIMARY KEY, cap_usd REAL, max_attempts INTEGER, wall_seconds REAL,
  active_seconds REAL DEFAULT 0, authorization TEXT, created TEXT, warn_usd REAL, warn_seconds REAL);
CREATE TABLE IF NOT EXISTS sessions (session_id INTEGER PRIMARY KEY AUTOINCREMENT, group_id TEXT, run_id TEXT,
  pid INTEGER, started REAL, heartbeat REAL, ended REAL, reason TEXT);
CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, group_id TEXT, manifest_path TEXT, manifest_sha TEXT,
  max_attempts_per_obs INTEGER, expected_model TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS obs (run_id TEXT, obs_id TEXT, payload_sha TEXT, replicate_id TEXT, order_idx INTEGER,
  worst_usd REAL, status TEXT, n_attempts INTEGER DEFAULT 0, decision TEXT, content TEXT, finish_reason TEXT,
  resolved_model TEXT, system_fingerprint TEXT, prompt_tokens INTEGER, completion_tokens INTEGER, cost_usd REAL,
  note TEXT, updated TEXT, PRIMARY KEY (run_id, obs_id));
CREATE TABLE IF NOT EXISTS aliases (run_id TEXT, obs_id TEXT, claim_id TEXT, policy TEXT, render_version TEXT,
  replicate_id TEXT NOT NULL DEFAULT '', PRIMARY KEY (run_id, claim_id, policy, replicate_id));
CREATE TABLE IF NOT EXISTS attempts (attempt_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, group_id TEXT,
  obs_id TEXT, n INTEGER, status TEXT, reserved_usd REAL, cost_usd REAL, http_status INTEGER, error_kind TEXT,
  error_code TEXT, error_message TEXT, started TEXT, finished TEXT, latency_ms REAL, pid INTEGER, response_json TEXT,
  cost_status TEXT);
CREATE TABLE IF NOT EXISTS events (t TEXT, kind TEXT, detail TEXT);
"""


def init_study(con, historical_files=HISTORICAL):
    con.executescript(SCHEMA)
    con.execute("BEGIN IMMEDIATE")
    if con.execute("SELECT 1 FROM study WHERE key='cap_usd'").fetchone() is None:
        con.execute("INSERT INTO study VALUES ('cap_usd', ?)", (str(STUDY_CAP_USD),))
        con.execute("INSERT INTO study VALUES ('created', ?)", (now(),))
    for p in historical_files:
        if not Path(p).exists():
            continue
        sha = file_sha(p)
        row = con.execute("SELECT sha256 FROM historical WHERE source=?", (str(p.name),)).fetchone()
        if row is None:
            d = json.load(open(p, encoding="utf-8"))
            if "requests" in d:  # pilot ledger
                reqs = d["requests"]
                usd = sum(r["cost_usd_estimate"] if r.get("cost_usd_estimate") is not None else r["worst_case_usd"]
                          for r in reqs)
            else:  # 17.6 judge ledger
                reqs = d["attempts"]
                usd = sum(a["cost"] if a.get("cost") is not None else a["worst"] for a in reqs)
            con.execute("INSERT INTO historical VALUES (?,?,?,?,?)", (p.name, sha, usd, len(reqs), now()))
        elif row["sha256"] != sha:
            con.execute("ROLLBACK")
            raise SystemExit(f"[FAIL] historical ledger {p.name} changed since import; refusing to continue")
    con.execute("COMMIT")


def study_spent(con):
    h = con.execute("SELECT COALESCE(SUM(usd),0) FROM historical").fetchone()[0]
    a = con.execute(f"SELECT COALESCE(SUM({COUNTED}),0) FROM attempts").fetchone()[0]
    return h + a


def group_spent(con, gid):
    return con.execute(f"SELECT COALESCE(SUM({COUNTED}),0), COUNT(*) FROM attempts WHERE group_id=?",
                       (gid,)).fetchone()


HEARTBEAT_S = 2.0       # active-time heartbeat; a crash loses at most this much, and it is added back as padding
MIN_WINDOW_S = 15.0     # no new dispatch when less runtime than this remains
MAX_READ_TIMEOUT_S = 60.0


def group_used_seconds(con, gid, current_session=None, now_t=None):
    """Cumulative active runtime of a group over all sessions, including crashed ones (padded)."""
    now_t = now_t or time.time()
    used = con.execute("SELECT COALESCE(active_seconds,0) FROM groups WHERE group_id=?", (gid,)).fetchone()[0]
    for r in con.execute("SELECT session_id, started, heartbeat, ended FROM sessions WHERE group_id=?",
                         (gid,)).fetchall():
        if r["session_id"] == current_session:
            used += now_t - r["started"]
        elif r["ended"] is not None:
            used += r["ended"] - r["started"]
        else:  # crashed or killed: count up to the last heartbeat plus one heartbeat interval
            used += (r["heartbeat"] - r["started"]) + HEARTBEAT_S
    return used


def stop_reason(con):
    r = con.execute("SELECT value FROM study WHERE key='stop_reason'").fetchone()
    return r[0] if r else None


def event(con, kind, detail):
    con.execute("INSERT INTO events VALUES (?,?,?)", (now(), kind, json.dumps(detail, ensure_ascii=False)))


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
def load_manifest(path):
    path = Path(path)
    raw = path.read_bytes()
    m = json.loads(raw)
    payloads = {}
    pf = path.parent / m["payloads_file"]
    if file_sha(pf) != m["payloads_sha256"]:
        raise SystemExit("[FAIL] payload file hash does not match the manifest")
    for line in open(pf, encoding="utf-8"):
        r = json.loads(line)
        if tp.payload_sha(r["payload"]) != r["payload_sha"]:
            raise SystemExit(f"[FAIL] payload {r['payload_sha'][:12]} does not hash to its identity")
        payloads[r["payload_sha"]] = r["payload"]
    for o in m["observations"]:
        if o["payload_sha"] not in payloads:
            raise SystemExit(f"[FAIL] observation {o['obs_id']} has no payload")
    s = m["settings"]
    if (s["model"], s["temperature"], s["max_completion_tokens"]) != (tp.MODEL, tp.TEMPERATURE,
                                                                      tp.MAX_COMPLETION_TOKENS):
        raise SystemExit("[FAIL] manifest settings differ from the frozen settings in templates.py")
    if m["template_versions"] != tp.template_versions():
        raise SystemExit("[FAIL] manifest templates differ from the frozen templates in templates.py")
    for p in payloads.values():
        if (p["model"], p["temperature"], p["max_completion_tokens"]) != (tp.MODEL, tp.TEMPERATURE,
                                                                          tp.MAX_COMPLETION_TOKENS):
            raise SystemExit("[FAIL] a payload differs from the frozen settings")
    return m, hashlib.sha256(raw).hexdigest(), payloads


def register(con, manifest_path):
    m, msha, _ = load_manifest(manifest_path)
    g = m["group"]
    con.execute("BEGIN IMMEDIATE")
    gr = con.execute("SELECT * FROM groups WHERE group_id=?", (g["group_id"],)).fetchone()
    if gr is None:
        con.execute("INSERT INTO groups (group_id, cap_usd, max_attempts, wall_seconds, authorization, created, "
                    "warn_usd, warn_seconds) VALUES (?,?,?,?,?,?,?,?)",
                    (g["group_id"], g["cap_usd"], g["max_attempts"], g["wall_minutes"] * 60, g["authorization"],
                     now(), g.get("warn_usd"), (g["warn_minutes"] * 60) if g.get("warn_minutes") else None))
    elif (gr["cap_usd"], gr["max_attempts"], gr["wall_seconds"]) != (g["cap_usd"], g["max_attempts"],
                                                                    g["wall_minutes"] * 60):
        con.execute("ROLLBACK")
        raise SystemExit(f"[FAIL] group {g['group_id']} is registered with different caps; refusing")
    r = con.execute("SELECT manifest_sha FROM runs WHERE run_id=?", (m["run_id"],)).fetchone()
    if r is not None:
        con.execute("ROLLBACK")
        if r[0] != msha:
            raise SystemExit(f"[FAIL] run {m['run_id']} is registered with a different manifest; refusing to mix")
        print(f"[OK] run {m['run_id']} already registered with this manifest")
        return m
    con.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?)", (m["run_id"], g["group_id"], str(manifest_path), msha,
                                                           m["max_attempts_per_obs"], m["expected_resolved_model"],
                                                           now()))
    for o in m["observations"]:
        con.execute("INSERT INTO obs (run_id, obs_id, payload_sha, replicate_id, order_idx, worst_usd, status, "
                    "updated) VALUES (?,?,?,?,?,?,'pending',?)",
                    (m["run_id"], o["obs_id"], o["payload_sha"], o.get("replicate_id"), o["order_idx"],
                     o["worst_usd"], now()))
        for a in o["aliases"]:
            con.execute("INSERT INTO aliases VALUES (?,?,?,?,?,?)", (m["run_id"], o["obs_id"], a["claim_id"],
                                                                    a["policy"], a["render_version"],
                                                                    o.get("replicate_id") or ""))
    event(con, "register", {"run_id": m["run_id"], "manifest_sha": msha})
    con.execute("COMMIT")
    print(f"[OK] registered run {m['run_id']}: {len(m['observations'])} observations")
    return m


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------
def openai_transport():
    """Real transport: one HTTP attempt, no automatic retry. The key is read from .env and never printed."""
    import requests
    from dotenv import load_dotenv
    load_dotenv(REPO_ROOT / ".env")
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("[FAIL] OPENAI_API_KEY is not set (value never printed)")
    s = requests.Session()  # requests performs no automatic retries by default

    def send(payload, timeout=MAX_READ_TIMEOUT_S):
        try:
            r = s.post(URL, json=payload, timeout=(min(10, timeout), timeout),
                       headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        except requests.exceptions.ConnectTimeout as e:
            raise ConnectionError(str(e)[:200])  # never reached the server
        except requests.exceptions.RequestException as e:
            raise TimeoutAfterSend(f"{type(e).__name__}: {str(e)[:200]}")
        try:
            body = r.json()
        except ValueError:
            body = {"_text": r.text[:300]}
        return r.status_code, body
    return send


def classify_error(status, body):
    err = body.get("error", {}) if isinstance(body, dict) else {}
    code, etype, msg = err.get("code"), err.get("type"), (err.get("message") or "")[:300]
    low = f"{code} {etype} {msg}".lower()
    if status == 429 and ("insufficient_quota" in low or "billing" in low or "credit" in low):
        return "quota", code, msg
    if status == 402:
        return "quota", code, msg
    if status == 429:
        return "transient", code, msg
    if status >= 500:
        return "transient", code, msg
    if status == 401:
        return "auth", code, msg
    if status in (403, 404) or code == "model_not_found":
        return "model_access", code, msg
    return "http_error", code, msg


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
class Runner:
    def __init__(self, db, run_id, send, workers=4, backoff=(5, 60), log=print):
        self.db, self.run_id, self.send, self.workers, self.log = db, run_id, send, workers, log
        self.backoff = backoff
        self.stop = threading.Event()
        self.reason = None
        self.session_id = None
        self.warned = set()
        con = connect(db)
        run = con.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if run is None:
            raise SystemExit(f"[FAIL] run {run_id} is not registered")
        self.m, msha, self.payloads = load_manifest(run["manifest_path"])
        if msha != run["manifest_sha"]:
            raise SystemExit("[FAIL] manifest on disk differs from the registered manifest; refusing to mix")
        self.group_id, self.per_obs = run["group_id"], run["max_attempts_per_obs"]
        self.expected = run["expected_model"]
        con.close()
        lockdir = Path(db).parent / "locks"
        lockdir.mkdir(exist_ok=True)
        self.lockf = open(lockdir / f"{self.group_id}.lock", "w")
        try:
            fcntl.flock(self.lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"[FAIL] another process is running group {self.group_id}; refusing to double-dispatch")

    def recover_inflight(self, con):
        """Attempts left inflight by a crashed process: outcome and charge unknown."""
        con.execute("BEGIN IMMEDIATE")
        rows = con.execute("SELECT attempt_id, run_id, obs_id FROM attempts WHERE group_id=? AND status='inflight'",
                           (self.group_id,)).fetchall()
        for r in rows:
            con.execute("UPDATE attempts SET status='unknown', error_kind='crash_recovered', finished=? "
                        "WHERE attempt_id=?", (now(), r["attempt_id"]))
            con.execute("UPDATE obs SET status='unknown', note='inflight at restart', updated=? WHERE run_id=? AND "
                        "obs_id=? AND status='inflight'", (now(), r["run_id"], r["obs_id"]))
        if rows:
            event(con, "recover_inflight", {"group": self.group_id, "attempts": [r["attempt_id"] for r in rows]})
        con.execute("COMMIT")
        return len(rows)

    def reserve(self, con, obs_id, worst, t_session=None):
        """Persist the reservation BEFORE dispatch. Returns (attempt_id, n, timeout) or a stop reason string."""
        con.execute("BEGIN IMMEDIATE")
        try:
            sr = stop_reason(con)
            if sr:
                return f"study_stop:{sr}"
            o = con.execute("SELECT status, n_attempts FROM obs WHERE run_id=? AND obs_id=?",
                            (self.run_id, obs_id)).fetchone()
            if o["status"] != "pending":
                return "skip"
            if o["n_attempts"] >= self.per_obs:
                con.execute("UPDATE obs SET status='failed', note='per-observation attempt cap', updated=? "
                            "WHERE run_id=? AND obs_id=?", (now(), self.run_id, obs_id))
                return "skip"
            g = con.execute("SELECT * FROM groups WHERE group_id=?", (self.group_id,)).fetchone()
            spent, n_att = group_spent(con, self.group_id)
            if n_att >= g["max_attempts"]:
                return "group_attempt_cap"
            if spent + worst > g["cap_usd"] + 1e-12:
                return "group_cost_cap"
            if self.session_id is not None:
                con.execute("UPDATE sessions SET heartbeat=? WHERE session_id=?", (time.time(), self.session_id))
            remaining = g["wall_seconds"] - group_used_seconds(con, self.group_id, self.session_id)
            if remaining < MIN_WINDOW_S:
                return "group_wall_time"
            timeout = max(5.0, min(MAX_READ_TIMEOUT_S, remaining - 5.0))
            cap = float(con.execute("SELECT value FROM study WHERE key='cap_usd'").fetchone()[0])
            if study_spent(con) + worst > cap + 1e-12:
                return "study_cost_cap"
            n = o["n_attempts"] + 1
            cur = con.execute("INSERT INTO attempts (run_id, group_id, obs_id, n, status, reserved_usd, started, pid) "
                              "VALUES (?,?,?,?, 'inflight', ?,?,?)",
                              (self.run_id, self.group_id, obs_id, n, worst, now(), os.getpid()))
            con.execute("UPDATE obs SET status='inflight', n_attempts=?, updated=? WHERE run_id=? AND obs_id=?",
                        (n, now(), self.run_id, obs_id))
            self.warn(con, g, spent + worst)
            return cur.lastrowid, n, timeout
        finally:
            con.execute("COMMIT")

    def warn(self, con, g, spent_after):
        """Warning thresholds (21.1): log once, never stop."""
        if g["warn_usd"] is not None and spent_after > g["warn_usd"] and "usd" not in self.warned:
            self.warned.add("usd")
            event(con, "warning", {"group": self.group_id, "kind": "usd", "threshold": g["warn_usd"]})
            self.log(f"[WARN] group {self.group_id} passed the US${g['warn_usd']:.2f} warning threshold "
                     f"(hard cap US${g['cap_usd']:.2f})")
        used = group_used_seconds(con, self.group_id, self.session_id)
        if g["warn_seconds"] is not None and used > g["warn_seconds"] and "time" not in self.warned:
            self.warned.add("time")
            event(con, "warning", {"group": self.group_id, "kind": "time", "threshold": g["warn_seconds"]})
            self.log(f"[WARN] group {self.group_id} passed the {g['warn_seconds'] / 60:.0f}-minute warning threshold "
                     f"(hard cap {g['wall_seconds'] / 60:.0f} minutes)")

    def finish(self, con, aid, obs_id, n, outcome):
        con.execute("BEGIN IMMEDIATE")
        k = outcome["kind"]
        if k == "ok":
            body = outcome["body"]
            ch = body["choices"][0]
            u = body.get("usage")
            pt = u.get("prompt_tokens") if isinstance(u, dict) else None
            ct = u.get("completion_tokens") if isinstance(u, dict) else None
            usage_ok = all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in (pt, ct))
            # Missing or malformed usage: keep the reservation counted (cost NULL), never zero
            cost = (pt * PRICE_IN + ct * PRICE_OUT) / 1e6 if usage_ok else None
            cost_status = "usage" if usage_ok else "unresolved_usage"
            dec = tp.parse_reply(ch["message"].get("content"), ch.get("finish_reason"))
            model = body.get("model")
            st = "ok" if dec != "INVALID" else "invalid"
            if model != self.expected:
                st = "model_mismatch"
                con.execute("INSERT OR REPLACE INTO study VALUES ('stop_reason', ?)", (f"model_mismatch:{model}",))
            con.execute("UPDATE attempts SET status=?, cost_usd=?, cost_status=?, http_status=200, finished=?, "
                        "latency_ms=?, response_json=? WHERE attempt_id=?",
                        (st, cost, cost_status, now(), outcome["latency_ms"], json.dumps(body, ensure_ascii=False),
                         aid))
            con.execute("UPDATE obs SET status=?, decision=?, content=?, finish_reason=?, resolved_model=?, "
                        "system_fingerprint=?, prompt_tokens=?, completion_tokens=?, cost_usd=?, updated=? "
                        "WHERE run_id=? AND obs_id=?",
                        (st, dec, ch["message"].get("content"), ch.get("finish_reason"), model,
                         body.get("system_fingerprint"), pt if usage_ok else None, ct if usage_ok else None, cost,
                         now(), self.run_id, obs_id))
            if not usage_ok:
                con.execute("UPDATE obs SET note='unresolved usage: reservation stays counted' WHERE run_id=? AND "
                            "obs_id=?", (self.run_id, obs_id))
        elif k == "unknown":
            con.execute("UPDATE attempts SET status='unknown', error_kind='timeout_or_network_after_send', "
                        "error_message=?, finished=? WHERE attempt_id=?", (outcome["msg"], now(), aid))
            con.execute("UPDATE obs SET status='unknown', note=?, updated=? WHERE run_id=? AND obs_id=?",
                        (outcome["msg"], now(), self.run_id, obs_id))
        else:  # HTTP error or connect failure; cost unknown -> reservation stays counted
            kind, code, msg = outcome["kind"], outcome.get("code"), outcome.get("msg")
            con.execute("UPDATE attempts SET status=?, http_status=?, error_kind=?, error_code=?, error_message=?, "
                        "finished=? WHERE attempt_id=?", (kind, outcome.get("status"), kind, code, msg, now(), aid))
            if kind in ("quota", "auth", "model_access"):
                con.execute("INSERT OR REPLACE INTO study VALUES ('stop_reason', ?)", (kind,))
                event(con, "study_stop", {"reason": kind, "code": code, "run": self.run_id})
                new = "pending"
            elif kind in ("transient", "connect_failed"):
                new = "pending" if n < self.per_obs else "failed"
            else:
                new = "failed"
            con.execute("UPDATE obs SET status=?, note=?, updated=? WHERE run_id=? AND obs_id=?",
                        (new, f"{kind}: {msg}", now(), self.run_id, obs_id))
        con.execute("COMMIT")

    def work(self, obs_id, worst, t_session):
        con = connect(self.db)
        try:
            while not self.stop.is_set():
                r = self.reserve(con, obs_id, worst)
                if r == "skip":
                    return
                if isinstance(r, str):
                    self.reason = r
                    self.stop.set()
                    return
                aid, n, timeout = r
                pl = self.payloads[con.execute("SELECT payload_sha FROM obs WHERE run_id=? AND obs_id=?",
                                               (self.run_id, obs_id)).fetchone()[0]]
                t0 = time.time()
                try:
                    status, body = self.send(pl, timeout)
                    lat = round((time.time() - t0) * 1000, 1)
                    if status == 200:
                        out = {"kind": "ok", "body": body, "latency_ms": lat}
                    else:
                        kind, code, msg = classify_error(status, body)
                        out = {"kind": kind, "status": status, "code": code, "msg": msg}
                except TimeoutAfterSend as e:
                    out = {"kind": "unknown", "msg": str(e)[:300]}
                except ConnectionError as e:
                    out = {"kind": "connect_failed", "status": None, "msg": str(e)[:300]}
                except Exception as e:  # noqa: BLE001  (unexpected: treat as possibly sent)
                    out = {"kind": "unknown", "msg": f"{type(e).__name__}: {str(e)[:250]}"}
                self.finish(con, aid, obs_id, n, out)
                if out["kind"] in ("quota", "auth", "model_access"):
                    self.reason = f"study_stop:{out['kind']}"
                    self.stop.set()
                    return
                if out["kind"] in ("transient", "connect_failed"):
                    time.sleep(min(self.backoff[1], self.backoff[0] * 2 ** (n - 1)))
                    continue
                if out["kind"] == "ok" and stop_reason(con):
                    self.reason = f"study_stop:{stop_reason(con)}"
                    self.stop.set()
                return
        finally:
            con.close()

    def run(self):
        con = connect(self.db)
        n_rec = self.recover_inflight(con)
        if n_rec:
            self.log(f"[WARN] {n_rec} attempts were inflight at the last stop; marked UNKNOWN (cost reserved)")
        sr = stop_reason(con)
        if sr:
            self.log(f"[FAIL] study is stopped ({sr}); use clear-stop with a recorded decision after resolving it")
            return sr
        todo = con.execute("SELECT obs_id, worst_usd FROM obs WHERE run_id=? AND status='pending' ORDER BY order_idx",
                           (self.run_id,)).fetchall()
        self.log(f"[OK] run {self.run_id}: {len(todo)} pending observations")
        t_session = time.time()
        con.execute("BEGIN IMMEDIATE")
        cur = con.execute("INSERT INTO sessions (group_id, run_id, pid, started, heartbeat) VALUES (?,?,?,?,?)",
                          (self.group_id, self.run_id, os.getpid(), t_session, t_session))
        self.session_id = cur.lastrowid
        event(con, "session_start", {"run": self.run_id, "session": self.session_id})
        con.execute("COMMIT")
        hb_stop = threading.Event()

        def heartbeat():
            hc = connect(self.db)
            while not hb_stop.wait(HEARTBEAT_S):
                hc.execute("UPDATE sessions SET heartbeat=? WHERE session_id=?", (time.time(), self.session_id))
            hc.close()
        hb = threading.Thread(target=heartbeat, daemon=True)
        hb.start()
        old = signal.getsignal(signal.SIGINT)
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, lambda *a: (self.stop.set(), setattr(self, "reason", "interrupted")))
        try:
            with ThreadPoolExecutor(max_workers=self.workers) as ex:
                it = iter(todo)
                running = set()
                while True:
                    while not self.stop.is_set() and len(running) < self.workers:
                        nxt = next(it, None)
                        if nxt is None:
                            break
                        running.add(ex.submit(self.work, nxt["obs_id"], nxt["worst_usd"], None))
                    if not running:
                        break
                    done = {f for f in running if f.done()}
                    for f in done:
                        f.result()
                    running -= done
                    time.sleep(0.01)
        finally:
            if threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGINT, old)
            hb_stop.set()
            hb.join()
            con.execute("BEGIN IMMEDIATE")
            t_end = time.time()
            con.execute("UPDATE sessions SET heartbeat=?, ended=?, reason=? WHERE session_id=?",
                        (t_end, t_end, self.reason or "complete", self.session_id))
            event(con, "run_session_end", {"run": self.run_id, "reason": self.reason})
            con.execute("COMMIT")
        self.log(status_text(con, self.run_id))
        con.close()
        return self.reason or "complete"


def status_text(con, run_id=None):
    out = []
    h = con.execute("SELECT * FROM historical").fetchall()
    out.append("historical (read-only): " + ", ".join(f"{r['source']} ${r['usd']:.4f} ({r['requests']} req)"
                                                      for r in h))
    cap = float(con.execute("SELECT value FROM study WHERE key='cap_usd'").fetchone()[0])
    sp = study_spent(con)
    out.append(f"study: counted ${sp:.4f} of ${cap:.2f} (remaining ${cap - sp:.4f}); stop={stop_reason(con)}")
    for g in con.execute("SELECT * FROM groups").fetchall():
        s, n = group_spent(con, g["group_id"])
        out.append(f"group {g['group_id']}: ${s:.4f} of ${g['cap_usd']:.2f} (warn {g['warn_usd']}); attempts {n} of "
                   f"{g['max_attempts']}; active {group_used_seconds(con, g['group_id']):.0f}s of "
                   f"{g['wall_seconds']:.0f}s")
    q = "SELECT run_id, status, COUNT(*) c FROM obs" + (" WHERE run_id=?" if run_id else "") + \
        " GROUP BY run_id, status"
    for r in con.execute(q, (run_id,) if run_id else ()).fetchall():
        out.append(f"  run {r['run_id']}: {r['status']} {r['c']}")
    unk = con.execute(f"SELECT COUNT(*), COALESCE(SUM({COUNTED}),0) FROM attempts WHERE status IN "
                      "('unknown','inflight') OR (cost_usd IS NULL AND status NOT IN ('unknown','inflight'))").fetchone()
    out.append(f"attempts with unresolved cost (unknown, inflight, failed or missing usage): {unk[0]} "
               f"(reserved ${unk[1]:.4f})")
    return "\n".join(out)


def resolve_unknown(con, run_id, obs_id, action, note):
    con.execute("BEGIN IMMEDIATE")
    o = con.execute("SELECT status FROM obs WHERE run_id=? AND obs_id=?", (run_id, obs_id)).fetchone()
    if o is None or o["status"] != "unknown":
        con.execute("ROLLBACK")
        raise SystemExit("[FAIL] observation is not UNKNOWN")
    new = "pending" if action == "requeue" else "abandoned"
    con.execute("UPDATE obs SET status=?, note=?, updated=? WHERE run_id=? AND obs_id=?",
                (new, f"resolve-unknown {action}: {note}", now(), run_id, obs_id))
    event(con, "resolve_unknown", {"run": run_id, "obs": obs_id, "action": action, "note": note})
    con.execute("COMMIT")


def clear_stop(con, reason, note):
    con.execute("BEGIN IMMEDIATE")
    sr = stop_reason(con)
    if sr is None or not sr.startswith(reason):
        con.execute("ROLLBACK")
        raise SystemExit(f"[FAIL] current stop reason is {sr}")
    con.execute("DELETE FROM study WHERE key='stop_reason'")
    event(con, "clear_stop", {"was": sr, "note": note})
    con.execute("COMMIT")


def export(con, run_id, out_path):
    rows = con.execute("SELECT a.claim_id, a.policy, a.render_version, o.* FROM aliases a JOIN obs o "
                       "ON a.run_id=o.run_id AND a.obs_id=o.obs_id WHERE a.run_id=? ORDER BY a.claim_id, a.policy",
                       (run_id,)).fetchall()
    complete = all(r["status"] in ("ok", "invalid") for r in rows)
    tmp = Path(str(out_path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps({"run_id": run_id, "complete": complete, "exported": now()}) + "\n")
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ("claim_id", "policy", "render_version", "obs_id", "payload_sha",
                                                  "replicate_id", "status", "decision", "resolved_model",
                                                  "system_fingerprint", "prompt_tokens", "completion_tokens",
                                                  "cost_usd", "note", "updated")}) + "\n")
    tmp.replace(out_path)
    return complete, len(rows)


def dry_run(manifest_path, db=DEFAULT_DB):
    m, msha, payloads = load_manifest(manifest_path)
    worst = sum(o["worst_usd"] for o in m["observations"])
    est = sum(o["est_cost_usd"] for o in m["observations"])
    print(f"[OK] manifest {m['run_id']} sha {msha[:12]}: {len(m['observations'])} observations, "
          f"{sum(len(o['aliases']) for o in m['observations'])} aliases, {len(payloads)} unique payloads")
    print(f"     estimated ${est:.4f}; worst case ${worst:.4f}; group {m['group']['group_id']} cap "
          f"${m['group']['cap_usd']:.2f}, {m['group']['max_attempts']} attempts, {m['group']['wall_minutes']} min")
    if Path(db).exists():
        con = connect(db)
        print(status_text(con))
        con.close()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry-run", "register", "status", "run", "resolve-unknown", "clear-stop", "export"])
    ap.add_argument("--manifest")
    ap.add_argument("--run-id")
    ap.add_argument("--obs-id")
    ap.add_argument("--action", choices=["requeue", "abandon"])
    ap.add_argument("--reason")
    ap.add_argument("--note", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--db", default=None)
    ap.add_argument("--round3", action="store_true",
                    help="Round 3 study (task T9): results/r3_judge_validation/study_state.sqlite, no Round 2 ledgers")
    a = ap.parse_args()
    historical = HISTORICAL
    if a.round3:
        historical = []
        a.db = a.db or str(REPO_ROOT / "results/r3_judge_validation/study_state.sqlite")
    a.db = a.db or str(DEFAULT_DB)
    if a.cmd == "dry-run":
        dry_run(a.manifest, a.db)
        return
    con = connect(a.db)
    init_study(con, historical)
    if a.cmd == "register":
        register(con, a.manifest)
    elif a.cmd == "status":
        print(status_text(con, a.run_id))
    elif a.cmd == "run":
        con.close()
        Runner(a.db, a.run_id, openai_transport(), workers=a.workers).run()
    elif a.cmd == "resolve-unknown":
        if not a.note:
            raise SystemExit("[FAIL] --note is required")
        resolve_unknown(con, a.run_id, a.obs_id, a.action, a.note)
    elif a.cmd == "clear-stop":
        if not a.note:
            raise SystemExit("[FAIL] --note is required")
        clear_stop(con, a.reason, a.note)
    elif a.cmd == "export":
        run = con.execute("SELECT manifest_path FROM runs WHERE run_id=?", (a.run_id,)).fetchone()
        out = Path(run[0]).parent / f"decisions_{a.run_id}.jsonl"
        complete, n = export(con, a.run_id, out)
        print(f"[{'OK' if complete else 'WARN'}] exported {n} aliases to {out} (complete={complete})")


if __name__ == "__main__":
    main()
