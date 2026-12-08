"""
Round-2 judge validation: private label store (action plan 7.2, 8.3, 20.3 F5, 21.2).

SQLite (WAL, synchronous=FULL) under the private annotation root, never shipped to raters:
  imports      one row per accepted return (file hashes, time)
  exposures    every Stage-1/2 display record returned by a rater (display_id unique per rater)
  labels       every saved answer revision (rater, stage, item_id, revision) with its record hash
  stage1_snapshots / stage2_snapshots  immutable locked answers per rater and stage (primary labels)
  adj_sets_v2      frozen disagreement set per stage, pinned to both snapshot hashes, item IDs and revisions (24.2 C2)
  adjudication_v2  final adjudication decisions (adjudicator, required rationale, append-only revisions)
  adj_blind        the adjudicator's blind answers given before the raters' answers were revealed
  adj_events       adjudicator display and reveal events (timing audit)
  (adj_sets / adjudication: superseded first-version tables, never written; they were empty when replaced)

An import is validated completely BEFORE one transaction commits it: checksums, rater/stage/bundle, known item IDs and
packet hashes, timezone-aware timestamps, displayed_at <= saved_at, display IDs present, consecutive revisions, and no
conflict with already stored records (identical records are skipped, so re-importing is idempotent).
"""

import hashlib
import json
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "rater_helper"))
from round2_rater import LABELS, _sha, result_files  # noqa: E402

RELEASE_POLICY = "24h-20261118"  # author decision 2026-11-18 (plan 17.9.18); supersedes 12h-20261116 (23.1)
MIN_GAP = timedelta(hours=24)
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS imports (import_id INTEGER PRIMARY KEY AUTOINCREMENT, rater TEXT, stage INTEGER,
  labels_sha256 TEXT, exposures_sha256 TEXT, imported_at TEXT, n_new_labels INTEGER, n_new_exposures INTEGER);
CREATE TABLE IF NOT EXISTS exposures (rater TEXT, stage INTEGER, display_id TEXT, item_id TEXT, claim_id TEXT,
  packet_sha256 TEXT, displayed_at TEXT, rec_sha256 TEXT, PRIMARY KEY (rater, display_id));
CREATE TABLE IF NOT EXISTS labels (rater TEXT, stage INTEGER, item_id TEXT, claim_id TEXT, revision INTEGER,
  label TEXT, rationale TEXT, evidence_notes TEXT, display_id TEXT, displayed_at TEXT, saved_at TEXT,
  packet_sha256 TEXT, rec_sha256 TEXT, PRIMARY KEY (rater, stage, item_id, revision));
CREATE TABLE IF NOT EXISTS stage1_snapshots (rater TEXT PRIMARY KEY, locked_at TEXT, n_items INTEGER,
  labels_json TEXT, labels_sha256 TEXT, release_policy TEXT);
CREATE TABLE IF NOT EXISTS stage2_snapshots (rater TEXT PRIMARY KEY, locked_at TEXT, n_items INTEGER,
  labels_json TEXT, labels_sha256 TEXT, release_policy TEXT);
CREATE TABLE IF NOT EXISTS adj_sets_v2 (set_id TEXT PRIMARY KEY, stage INTEGER, basis_json TEXT, basis_sha256 TEXT,
  created TEXT);
CREATE TABLE IF NOT EXISTS adjudication_v2 (set_id TEXT, stage INTEGER, adjudicator TEXT, claim_id TEXT,
  item_id TEXT, revision INTEGER, label TEXT, note TEXT, decided_at TEXT, imported_at TEXT,
  PRIMARY KEY (set_id, claim_id, revision));
CREATE TABLE IF NOT EXISTS adj_blind (set_id TEXT, stage INTEGER, adjudicator TEXT, claim_id TEXT, item_id TEXT,
  revision INTEGER, label TEXT, rationale TEXT, evidence_notes TEXT, saved_at TEXT, rec_sha256 TEXT,
  PRIMARY KEY (set_id, claim_id, revision));
CREATE TABLE IF NOT EXISTS adj_events (set_id TEXT, adjudicator TEXT, type TEXT, claim_id TEXT, item_id TEXT,
  at TEXT, rec_sha256 TEXT PRIMARY KEY);
"""


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def tz_time(s):
    t = datetime.fromisoformat(s)
    if t.tzinfo is None:
        raise ValueError(f"timestamp without timezone: {s}")
    return t


def connect(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=60, isolation_level=None)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=FULL")
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA_SQL)
    return con


def read_strict(path):
    """Read-only parse of a returned JSONL log; any torn or corrupt record rejects the import (no repair here)."""
    out = []
    raw = Path(path).read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise SystemExit(f"[FAIL] {Path(path).name} ends with an incomplete record; reopen the bundle once to repair it")
    for i, line in enumerate(raw.decode("utf-8").splitlines()):
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("rec_sha256") != _sha({k: v for k, v in rec.items() if k != "rec_sha256"}):
            raise SystemExit(f"[FAIL] {Path(path).name} line {i + 1}: checksum mismatch; nothing imported")
        out.append(rec)
    return out


def import_return(con, key, results_dir):
    """Import one rater's returned results/ folder for the bundle described by `key` (private key file content)."""
    results_dir = Path(results_dir)
    lab_name, exp_name = result_files(key["rater"], key["release"])
    lp, ep = results_dir / lab_name, results_dir / exp_name
    if not ep.exists():
        raise SystemExit(f"[FAIL] {exp_name} not found in the returned folder; wrong rater/release, or nothing "
                         "was displayed yet")
    exps = read_strict(ep)
    labs = read_strict(lp) if lp.exists() else []
    rater, stage, bundle = key["rater"], key["stage"], key["bundle_id"]
    items = key["items"]
    errors = []
    disp = {}
    for e in exps:
        if (e.get("rater"), e.get("stage"), e.get("bundle_id")) != (rater, stage, bundle):
            errors.append(f"exposure {e.get('display_id')}: wrong rater/stage/bundle")
            continue
        if e["item_id"] not in items or items[e["item_id"]]["packet_sha256"] != e["packet_sha256"]:
            errors.append(f"exposure {e['display_id']}: unknown item or packet hash")
            continue
        try:
            tz_time(e["displayed_at"])
        except ValueError as x:
            errors.append(f"exposure {e['display_id']}: {x}")
        prefix = f"{rater}-S1-D" if stage == 1 else f"{rater}-S{stage}-{bundle}-D"
        if not str(e["display_id"]).startswith(prefix):
            errors.append(f"exposure {e['display_id']}: display ID outside this bundle's namespace {prefix}")
        if e["display_id"] in disp:
            errors.append(f"duplicate display ID {e['display_id']}")
        disp[e["display_id"]] = e
        old = con.execute("SELECT rec_sha256 FROM exposures WHERE rater=? AND display_id=?",
                          (rater, e["display_id"])).fetchone()
        if old and old[0] != e["rec_sha256"]:
            errors.append(f"exposure {e['display_id']}: conflicts with an already imported display record")
    revs = Counter()
    for r in labs:
        tag = f"label {r.get('item_id')} rev {r.get('revision')}"
        if (r.get("rater"), r.get("stage"), r.get("bundle_id")) != (rater, stage, bundle):
            errors.append(f"{tag}: wrong rater/stage/bundle")
            continue
        if r["item_id"] not in items or items[r["item_id"]]["packet_sha256"] != r["packet_sha256"]:
            errors.append(f"{tag}: unknown item or packet hash")
            continue
        if r["label"] not in LABELS or not r["rationale"].strip() or not r["evidence_notes"].strip():
            errors.append(f"{tag}: invalid label or empty rationale/evidence")
        d = disp.get(r["display_id"])
        if d is None or any(d[k] != r[k] for k in ("item_id", "packet_sha256", "displayed_at")):
            errors.append(f"{tag}: display {r['display_id']} missing, for another item/packet, or with another "
                          "display time")
        try:
            if tz_time(r["displayed_at"]) > tz_time(r["saved_at"]):
                errors.append(f"{tag}: saved before displayed")
        except ValueError as x:
            errors.append(f"{tag}: {x}")
        revs[r["item_id"]] += 1
        if r["revision"] != revs[r["item_id"]]:
            errors.append(f"{tag}: revisions not consecutive")
    for r in labs:
        old = con.execute("SELECT rec_sha256 FROM labels WHERE rater=? AND stage=? AND item_id=? AND revision=?",
                          (rater, stage, r["item_id"], r["revision"])).fetchone()
        if old and old[0] != r["rec_sha256"]:
            errors.append(f"label {r['item_id']} rev {r['revision']}: conflicts with an already imported record")
    if errors:
        raise SystemExit(f"[FAIL] import rejected, nothing written ({len(errors)} problems): {errors[:5]}")
    con.execute("BEGIN IMMEDIATE")
    n_e = n_l = 0
    for e in exps:
        cur = con.execute("INSERT OR IGNORE INTO exposures VALUES (?,?,?,?,?,?,?,?)",
                          (rater, stage, e["display_id"], e["item_id"], items[e["item_id"]]["claim_id"],
                           e["packet_sha256"], e["displayed_at"], e["rec_sha256"]))
        n_e += cur.rowcount
    for r in labs:
        cur = con.execute("INSERT OR IGNORE INTO labels VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                          (rater, stage, r["item_id"], items[r["item_id"]]["claim_id"], r["revision"], r["label"],
                           r["rationale"], r["evidence_notes"], r["display_id"], r["displayed_at"], r["saved_at"],
                           r["packet_sha256"], r["rec_sha256"]))
        n_l += cur.rowcount
    con.execute("INSERT INTO imports (rater, stage, labels_sha256, exposures_sha256, imported_at, n_new_labels, "
                "n_new_exposures) VALUES (?,?,?,?,?,?,?)",
                (rater, stage, hashlib.sha256(lp.read_bytes()).hexdigest() if lp.exists() else None,
                 hashlib.sha256(ep.read_bytes()).hexdigest(), now(), n_l, n_e))
    con.execute("COMMIT")
    total = con.execute("SELECT COUNT(DISTINCT item_id) FROM labels WHERE rater=? AND stage=?",
                        (rater, stage)).fetchone()[0]
    print(f"[OK] rater {rater} stage {stage}: {n_l} new label revisions, {n_e} new displays; "
          f"{total}/{len(items)} items answered ({'complete' if total == len(items) else 'PARTIAL'})")
    return n_l, n_e


def latest_labels(con, rater, stage):
    rows = con.execute("SELECT * FROM labels WHERE rater=? AND stage=? ORDER BY item_id, revision",
                       (rater, stage)).fetchall()
    out = {}
    for r in rows:
        out[r["claim_id"]] = r
    return out


def stage1_review_times(con, rater, cid):
    """All recorded Stage-1 review times of a claim: displays and answer saves (import time is never used)."""
    t = [tz_time(r[0]) for r in con.execute("SELECT displayed_at FROM exposures WHERE rater=? AND stage=1 AND "
                                            "claim_id=?", (rater, cid))]
    t += [tz_time(r[0]) for r in con.execute("SELECT saved_at FROM labels WHERE rater=? AND stage=1 AND claim_id=?",
                                             (rater, cid))]
    return t


def lock_stage1(con, rater, key):
    """Lock the rater's initial Stage-1 answers once every item has an answer (23.1 step 1). Immutable."""
    old = con.execute("SELECT * FROM stage1_snapshots WHERE rater=?", (rater,)).fetchone()
    if old:
        return old
    latest = {}
    for r in con.execute("SELECT item_id, claim_id, revision, label, rec_sha256 FROM labels WHERE rater=? AND stage=1 "
                         "ORDER BY revision", (rater,)):
        latest[r["item_id"]] = {"claim_id": r["claim_id"], "revision": r["revision"], "label": r["label"],
                                "rec_sha256": r["rec_sha256"]}
    missing = set(key["items"]) - set(latest)
    if missing:
        print(f"[WARN] rater {rater}: Stage 1 incomplete ({len(latest)}/{len(key['items'])}); not locked")
        return None
    body = json.dumps(latest, sort_keys=True)
    con.execute("BEGIN IMMEDIATE")
    con.execute("INSERT INTO stage1_snapshots VALUES (?,?,?,?,?,?)", (rater, now(), len(latest), body,
                                                                       hashlib.sha256(body.encode()).hexdigest(),
                                                                       RELEASE_POLICY))
    con.execute("COMMIT")
    print(f"[OK] rater {rater}: Stage 1 complete; initial answers locked ({len(latest)} items)")
    return con.execute("SELECT * FROM stage1_snapshots WHERE rater=?", (rater,)).fetchone()


def stage2_eligible(con, rater, panel_claim_ids, at):
    """23.1: the rater's Stage 1 must be locked, and each claim's latest Stage-1 review (display or save) must be
    at least MIN_GAP (24 h) elapsed before `at`. Returns {claim_id: not_before}."""
    if con.execute("SELECT 1 FROM stage1_snapshots WHERE rater=?", (rater,)).fetchone() is None:
        return {}
    out = {}
    for cid in panel_claim_ids:
        t = stage1_review_times(con, rater, cid)
        if t and at - max(t) >= MIN_GAP:
            out[cid] = (max(t) + MIN_GAP).isoformat()
    return out


def interval_violations(con, rater):
    """Stage-2 displays less than MIN_GAP (24 h) after the latest earlier Stage-1 review of the same claim, or before the
    Stage-1 lock. Reported, never edited."""
    bad = []
    snap = con.execute("SELECT locked_at FROM stage1_snapshots WHERE rater=?", (rater,)).fetchone()
    for e in con.execute("SELECT * FROM exposures WHERE rater=? AND stage=2", (rater,)).fetchall():
        t2 = tz_time(e["displayed_at"])
        prior = [p for p in stage1_review_times(con, rater, e["claim_id"]) if p <= t2]
        if snap is None or t2 < tz_time(snap[0]) or not prior or t2 - max(prior) < MIN_GAP:
            bad.append(e["display_id"])
    return bad


def post_context_revisions(con, rater):
    """Stage-1 label revisions saved after the rater's first Stage-2 display (kept, flagged, not primary)."""
    first = con.execute("SELECT MIN(displayed_at) FROM exposures WHERE rater=? AND stage=2", (rater,)).fetchone()[0]
    if first is None:
        return []
    t0 = tz_time(first)
    return [(r["item_id"], r["revision"]) for r in con.execute("SELECT * FROM labels WHERE rater=? AND stage=1",
                                                                (rater,)) if tz_time(r["saved_at"]) > t0]


def snapshot_labels(con, rater):
    """Primary Stage-1 labels: the locked initial snapshot (claim_id -> label), or None if not locked."""
    snap = snapshot(con, rater, 1)
    return None if snap is None else {v["claim_id"]: v["label"] for v in snap["items"].values()}


# ---------------------------------------------------------------------------------------------------------------
# Stage-specific immutable snapshots, frozen disagreement sets and adjudication (plan 24.2 C1/C2)

def snapshot(con, rater, stage):
    """Locked snapshot of a rater's answers for a stage: {"items": {item_id: {claim_id, revision, label,
    rec_sha256}}, "sha": ..., "locked_at": ...}, or None if that stage is not locked."""
    table = {1: "stage1_snapshots", 2: "stage2_snapshots"}[stage]
    try:
        r = con.execute(f"SELECT labels_json, labels_sha256, locked_at FROM {table} WHERE rater=?",
                        (rater,)).fetchone()
    except sqlite3.OperationalError:  # read-only store created before the table existed
        return None
    if r is None:
        return None
    if hashlib.sha256(r[0].encode()).hexdigest() != r[1]:
        raise SystemExit(f"[FAIL] stage-{stage} snapshot of rater {rater} does not match its stored hash")
    return {"items": json.loads(r[0]), "sha": r[1], "locked_at": r[2]}


def lock_stage2(con, rater, expected_claim_ids):
    """Lock the rater's Stage-2 answers once every expected panel claim (all releases together) has an answer.
    Immutable; the latest revision at lock time counts."""
    old = con.execute("SELECT * FROM stage2_snapshots WHERE rater=?", (rater,)).fetchone()
    if old:
        return old
    latest = {}
    for r in con.execute("SELECT item_id, claim_id, revision, label, rec_sha256 FROM labels WHERE rater=? AND stage=2 "
                         "ORDER BY revision", (rater,)):
        latest[r["item_id"]] = {"claim_id": r["claim_id"], "revision": r["revision"], "label": r["label"],
                                "rec_sha256": r["rec_sha256"]}
    have = {v["claim_id"] for v in latest.values()}
    missing = set(expected_claim_ids) - have
    extra = have - set(expected_claim_ids)
    if missing or extra:
        print(f"[WARN] rater {rater}: Stage 2 not lockable ({len(missing)} missing, {len(extra)} unexpected)")
        return None
    body = json.dumps(latest, sort_keys=True)
    con.execute("BEGIN IMMEDIATE")
    con.execute("INSERT INTO stage2_snapshots VALUES (?,?,?,?,?,?)", (rater, now(), len(latest), body,
                                                                       hashlib.sha256(body.encode()).hexdigest(),
                                                                       RELEASE_POLICY))
    con.execute("COMMIT")
    print(f"[OK] rater {rater}: Stage 2 complete; answers locked ({len(latest)} items)")
    return con.execute("SELECT * FROM stage2_snapshots WHERE rater=?", (rater,)).fetchone()


def basis(con, stage, raters=("A", "B")):
    """The frozen comparison basis of a stage: both raters' snapshot hashes and, per claim, each rater's item ID,
    label revision and label. None unless both raters' snapshots of this stage are locked."""
    snaps = {r: snapshot(con, r, stage) for r in raters}
    if any(v is None for v in snaps.values()):
        return None
    per = {}
    for r in raters:
        for iid, v in snaps[r]["items"].items():
            per.setdefault(v["claim_id"], {})[r] = {"item_id": iid, "revision": v["revision"], "label": v["label"]}
    return {"stage": stage, "raters": list(raters), "snapshot_sha256": {r: snaps[r]["sha"] for r in raters},
            "claims": per}


def disagreement_basis(b):
    """Disagreeing claims of a basis, including unable_to_assess disagreements, pinned to item IDs and revisions."""
    r0, r1 = b["raters"]
    dis = {c: v for c, v in sorted(b["claims"].items()) if r0 in v and r1 in v and v[r0]["label"] != v[r1]["label"]}
    body = {"stage": b["stage"], "raters": b["raters"], "snapshot_sha256": b["snapshot_sha256"], "disagreements": dis}
    return body, hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def label_record(con, rater, stage, item_id, revision):
    return con.execute("SELECT * FROM labels WHERE rater=? AND stage=? AND item_id=? AND revision=?",
                       (rater, stage, item_id, revision)).fetchone()


def freeze_disagreements(con, stage, raters=("A", "B"), items=None):
    """Freeze the disagreement set of a stage from BOTH locked snapshots (never from live labels), so that a later
    or post-context revision cannot create, erase or resolve a primary disagreement. Returns (set_id, sheet).
    The sheet uses opaque item IDs, never claim IDs, condition names or judge decisions. `items` (optional):
    {item_id: {"claim": ..., "evidence": ..., "packet_sha256": ...}} from the bundles, to include the exact evidence."""
    b = basis(con, stage, raters)
    if b is None:
        raise SystemExit(f"[FAIL] stage {stage}: both raters' answers must be locked before freezing disagreements")
    body, bsha = disagreement_basis(b)
    set_id = f"S{stage}-{bsha[:12]}"
    old = con.execute("SELECT set_id, basis_sha256 FROM adj_sets_v2 WHERE stage=?", (stage,)).fetchall()
    if any(o["basis_sha256"] != bsha for o in old):
        raise SystemExit(f"[FAIL] stage {stage} already has a frozen set with another basis; snapshots changed?")
    if not old:
        con.execute("BEGIN IMMEDIATE")
        con.execute("INSERT INTO adj_sets_v2 VALUES (?,?,?,?,?)", (set_id, stage, json.dumps(body, sort_keys=True),
                                                                   bsha, now()))
        con.execute("COMMIT")
    sheet = []
    r0, r1 = raters
    for cid, v in body["disagreements"].items():
        row = {"item_id": v[r0]["item_id"]}
        for r in raters:
            rec = label_record(con, r, stage, v[r]["item_id"], v[r]["revision"])
            if rec is None or rec["label"] != v[r]["label"]:
                raise SystemExit(f"[FAIL] snapshot revision of rater {r} not found for item {v[r]['item_id']}")
            row.update({f"label_{r}": rec["label"], f"rationale_{r}": rec["rationale"],
                        f"evidence_notes_{r}": rec["evidence_notes"]})
        if items is not None:
            its = [items[v[r]["item_id"]] for r in raters]
            if len({x["packet_sha256"] for x in its}) != 1:
                raise SystemExit(f"[FAIL] the raters saw different packets for item {row['item_id']}")
            row.update({"claim": its[0]["claim"], "evidence": its[0]["evidence"]})
        sheet.append(row)
    return set_id, sheet


def import_adjudication(con, set_id, decisions, adjudicator="author"):
    """decisions = [{item_id, label, note (author rationale, required), decided_at (timezone-aware)}], validated
    against the frozen set of one stage; append-only revisions; independent rater labels are never changed."""
    row = con.execute("SELECT stage, basis_json FROM adj_sets_v2 WHERE set_id=?", (set_id,)).fetchone()
    if row is None:
        raise SystemExit(f"[FAIL] unknown adjudication set {set_id}")
    body = json.loads(row["basis_json"])
    r0 = body["raters"][0]
    by_item = {v[r0]["item_id"]: c for c, v in body["disagreements"].items()}
    errs = []
    for d in decisions:
        if d.get("item_id") not in by_item or d.get("label") not in LABELS or not str(d.get("note", "")).strip():
            errs.append(d.get("item_id"))
            continue
        try:
            tz_time(d["decided_at"])
        except (KeyError, ValueError):
            errs.append(d.get("item_id"))
    if errs:
        raise SystemExit(f"[FAIL] adjudication rejected, nothing written (unknown item, invalid label, missing "
                         f"rationale or time): {errs[:5]}")
    con.execute("BEGIN IMMEDIATE")
    for d in decisions:
        cid = by_item[d["item_id"]]
        rev = con.execute("SELECT COALESCE(MAX(revision),0) FROM adjudication_v2 WHERE set_id=? AND claim_id=?",
                          (set_id, cid)).fetchone()[0] + 1
        con.execute("INSERT INTO adjudication_v2 VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (set_id, row["stage"], adjudicator, cid, d["item_id"], rev, d["label"], str(d["note"]).strip(),
                     d["decided_at"], now()))
    con.execute("COMMIT")


def import_adjudication_return(con, bundle_dir, results_dir=None):
    """Import an adjudicator's returned results (make_adjudication_bundle.py; two-step blind -> reveal -> final).
    Validated completely before one transaction: checksums, set/stage/adjudicator, items of the frozen set, packet
    hashes, labels, required rationales, timezone-aware times, consecutive revisions, and the blind protocol (each
    final decision after a reveal; each reveal after a blind answer; no blind revision after the reveal). Already
    imported records must match exactly (identical ones are skipped, so re-importing is idempotent)."""
    from round2_adjudicator import result_file
    d = Path(bundle_dir)
    meta = json.loads((d / "bundle.json").read_text(encoding="utf-8"))
    set_id, stage, adj = meta["set_id"], meta["stage"], meta["adjudicator"]
    row = con.execute("SELECT stage, basis_json FROM adj_sets_v2 WHERE set_id=?", (set_id,)).fetchone()
    if row is None or row["stage"] != stage:
        raise SystemExit(f"[FAIL] unknown adjudication set {set_id} (stage {stage})")
    body = json.loads(row["basis_json"])
    r0 = body["raters"][0]
    by_item = {v[r0]["item_id"]: c for c, v in body["disagreements"].items()}
    packets = {}
    for line in (d / "data" / "items.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            it = json.loads(line)
            packets[it["item_id"]] = it["packet_sha256"]
    p = Path(results_dir or d / "results") / result_file(adj, set_id)
    if not p.exists():
        raise SystemExit(f"[FAIL] {p.name} not found; wrong adjudicator/set, or nothing saved yet")
    recs = read_strict(p)
    errors = []
    revs = {"blind": Counter(), "final": Counter()}
    blind_at, reveal_at = {}, {}
    for r in recs:
        tag = f"{r.get('type')} {r.get('item_id')}"
        if r.get("set_id") != set_id or r.get("item_id") not in by_item:
            errors.append(f"{tag}: not an item of set {set_id}")
            continue
        if packets.get(r["item_id"]) != r.get("packet_sha256"):
            errors.append(f"{tag}: packet hash differs")
        typ = r.get("type")
        tkey = {"display": "at", "reveal": "at", "blind": "saved_at", "final": "decided_at"}.get(typ)
        if tkey is None:
            errors.append(f"{tag}: unknown record type")
            continue
        try:
            t = tz_time(r[tkey])
        except (KeyError, ValueError) as x:
            errors.append(f"{tag}: {x}")
            continue
        iid = r["item_id"]
        if typ in ("blind", "final"):
            if r.get("stage") != stage or r.get("adjudicator") != adj:
                errors.append(f"{tag}: wrong stage or adjudicator")
            text = r.get("rationale") if typ == "blind" else r.get("note")
            if r.get("label") not in LABELS or not str(text or "").strip() or \
                    (typ == "blind" and not str(r.get("evidence_notes", "")).strip()):
                errors.append(f"{tag}: invalid label or missing rationale/evidence")
            revs[typ][iid] += 1
            if r.get("revision") != revs[typ][iid]:
                errors.append(f"{tag}: revisions not consecutive")
        if typ == "blind":
            if iid in reveal_at:
                errors.append(f"{tag}: blind answer changed after the raters' answers were revealed")
            blind_at[iid] = t
        elif typ == "reveal":
            if iid not in blind_at or t < blind_at[iid]:
                errors.append(f"{tag}: reveal before a saved blind answer")
            reveal_at.setdefault(iid, t)
        elif typ == "final":
            if iid not in reveal_at or t < reveal_at[iid]:
                errors.append(f"{tag}: final decision before the reveal")
    for r in recs:
        if r.get("type") in ("blind", "final") and r.get("item_id") in by_item:
            if r["type"] == "final":
                o = con.execute("SELECT label, note, decided_at FROM adjudication_v2 WHERE set_id=? AND claim_id=? "
                                "AND revision=?", (set_id, by_item[r["item_id"]], r["revision"])).fetchone()
                if o and tuple(o) != (r["label"], str(r["note"]).strip(), r["decided_at"]):
                    errors.append(f"final {r['item_id']} rev {r['revision']}: conflicts with an imported decision")
            else:
                o = con.execute("SELECT rec_sha256 FROM adj_blind WHERE set_id=? AND claim_id=? AND revision=?",
                                (set_id, by_item[r["item_id"]], r["revision"])).fetchone()
                if o and o[0] != r["rec_sha256"]:
                    errors.append(f"blind {r['item_id']} rev {r['revision']}: conflicts with an imported answer")
    if errors:
        raise SystemExit(f"[FAIL] adjudication import rejected, nothing written ({len(errors)} problems): {errors[:5]}")
    con.execute("BEGIN IMMEDIATE")
    n_new = 0
    for r in recs:
        cid = by_item[r["item_id"]]
        if r["type"] == "final":
            cur = con.execute("INSERT OR IGNORE INTO adjudication_v2 VALUES (?,?,?,?,?,?,?,?,?,?)",
                              (set_id, stage, adj, cid, r["item_id"], r["revision"], r["label"],
                               str(r["note"]).strip(), r["decided_at"], now()))
        elif r["type"] == "blind":
            cur = con.execute("INSERT OR IGNORE INTO adj_blind VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                              (set_id, stage, adj, cid, r["item_id"], r["revision"], r["label"], r["rationale"],
                               r["evidence_notes"], r["saved_at"], r["rec_sha256"]))
        else:
            cur = con.execute("INSERT OR IGNORE INTO adj_events VALUES (?,?,?,?,?,?,?)",
                              (set_id, adj, r["type"], cid, r["item_id"], r["at"], r["rec_sha256"]))
        n_new += cur.rowcount
    con.execute("COMMIT")
    n_fin = len({r["item_id"] for r in recs if r["type"] == "final"})
    n_bl = len({r["item_id"] for r in recs if r["type"] == "blind"})
    print(f"[OK] set {set_id}, adjudicator {adj}: {n_new} new records; blind {n_bl}/{len(by_item)}, final "
          f"{n_fin}/{len(by_item)} ({'complete' if n_fin == len(by_item) else 'PARTIAL'})")
    return n_new


def blind_labels(con, stage, raters=("A", "B")):
    """Latest blind (pre-reveal) answer per claim of the current frozen set of this stage: the third independent
    label for majority-vote sensitivity. Returns ({claim_id: label}, adjudicator or None)."""
    _, set_id = adjudicated(con, stage, raters)
    if set_id is None:
        return {}, None
    out, adj = {}, None
    try:
        rows = con.execute("SELECT claim_id, label, adjudicator FROM adj_blind WHERE set_id=? ORDER BY revision",
                           (set_id,)).fetchall()
    except sqlite3.OperationalError:
        return {}, None
    for r in rows:
        out[r[0]] = r[1]
        adj = r[2]
    return out, adj


def adjudicated(con, stage, raters=("A", "B")):
    """Latest author decision per claim from the ONE set whose basis equals the current locked snapshots of this
    stage. Decisions of other stages or of a stale basis are never used. Returns ({claim_id: label}, set_id)."""
    b = basis(con, stage, raters)
    if b is None:
        return {}, None
    _, bsha = disagreement_basis(b)
    try:
        s = con.execute("SELECT set_id FROM adj_sets_v2 WHERE stage=? AND basis_sha256=?", (stage, bsha)).fetchone()
    except sqlite3.OperationalError:
        return {}, None
    if s is None:
        return {}, None
    out = {}
    for r in con.execute("SELECT claim_id, label FROM adjudication_v2 WHERE set_id=? AND stage=? ORDER BY revision",
                         (s[0], stage)):
        out[r[0]] = r[1]
    return out, s[0]


def agreement(con, stage, raters=("A", "B"), provisional=False):
    """Pre-adjudication agreement and Cohen's kappa over the three labels, from both locked snapshots of the stage.
    With provisional=True and a snapshot missing, the latest live labels are used and the result is marked."""
    b = basis(con, stage, raters)
    if b is not None:
        pairs = [(v[raters[0]]["label"], v[raters[1]]["label"]) for v in b["claims"].values()
                 if raters[0] in v and raters[1] in v]
        mode = "locked snapshots"
    elif provisional:
        la, lb = (latest_labels(con, r, stage) for r in raters)
        pairs = [(la[c]["label"], lb[c]["label"]) for c in la.keys() & lb.keys()]
        mode = "PROVISIONAL live labels"
    else:
        return None
    if not pairs:
        return None
    n = len(pairs)
    po = sum(a == b_ for a, b_ in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b_ for _, b_ in pairs)
    pe = sum(ca[k] * cb[k] for k in LABELS) / n / n
    return {"n": n, "agreement": po, "kappa": (po - pe) / (1 - pe) if pe < 1 else None, "basis": mode,
            "confusion": {f"{a}|{b_}": c for (a, b_), c in sorted(Counter(pairs).items())}}
