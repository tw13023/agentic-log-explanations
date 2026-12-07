"""
Version-2 private label store (fresh raters D/E, adjudicator F; plan 28.5, 30, 32). A separate SQLite file with the
same tables as version 1 plus `study_meta`; it refuses the version-1 store path and any store stamped with another
study version, and it rejects version-1 rater codes. Version-1 functions that are already parameterised by rater are
reused unchanged (import validation, Stage-1 review times, eligibility, interval audit, post-context revisions,
snapshot reading, basis and disagreement freezing). Version-2 functions here: locking, verified/current disagreement
sets (32.4 G5), F's cross-stage 24-hour eligibility and historical audit (G2), F return import bound to the immutable
release plan, view map and current basis (G4), and the stage-specific references.
"""

import hashlib
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import label_store as ls  # noqa: E402  (version-1 module; only parameterised functions are used)
import config_v2 as cfg  # noqa: E402

sys.path.insert(0, str(HERE / "helper"))
from round2_adjudicator_v2 import result_file as adj_result_file  # noqa: E402

LABELS = ls.LABELS
if ls.MIN_GAP != cfg.MIN_GAP:
    raise SystemExit("[FAIL] version-1 eligibility gap differs from the version-2 policy")

META_SQL = "CREATE TABLE IF NOT EXISTS study_meta (key TEXT PRIMARY KEY, value TEXT);"


def connect_v2(path, study_version=cfg.STUDY_VERSION):
    p = Path(path).resolve()
    v1 = cfg.V1_ANN.resolve()
    if p == cfg.V1_STORE.resolve() or v1 in p.parents:
        raise SystemExit(f"[FAIL] {p} is inside the version-1 annotation folder; version 2 uses its own store")
    con = ls.connect(p)
    con.executescript(META_SQL)
    row = con.execute("SELECT value FROM study_meta WHERE key='study_version'").fetchone()
    if row is None:
        con.execute("INSERT INTO study_meta VALUES ('study_version', ?)", (study_version,))
    elif row[0] != study_version:
        raise SystemExit(f"[FAIL] store belongs to study {row[0]}, not {study_version}")
    bad = con.execute("SELECT DISTINCT rater FROM labels").fetchall()
    if any(r[0] not in cfg.RATERS for r in bad):
        raise SystemExit("[FAIL] store contains labels of raters outside " + str(cfg.RATERS))
    return con


def _check_rater(rater):
    if rater not in cfg.RATERS:
        raise SystemExit(f"[FAIL] {rater} is not a version-2 rater {cfg.RATERS}")


def import_return_v2(con, key, results_dir):
    if key.get("study_version") != cfg.STUDY_VERSION:
        raise SystemExit("[FAIL] key belongs to another study version; nothing imported")
    _check_rater(key["rater"])
    return ls.import_return(con, key, results_dir)


def _lock(con, table, rater, latest):
    body = json.dumps(latest, sort_keys=True)
    con.execute("BEGIN IMMEDIATE")
    con.execute(f"INSERT INTO {table} VALUES (?,?,?,?,?,?)", (rater, ls.now(), len(latest), body,
                                                              hashlib.sha256(body.encode()).hexdigest(),
                                                              cfg.RELEASE_POLICY))
    con.execute("COMMIT")
    return con.execute(f"SELECT * FROM {table} WHERE rater=?", (rater,)).fetchone()


def _latest_rows(con, rater, stage):
    latest = {}
    for r in con.execute("SELECT item_id, claim_id, revision, label, rec_sha256 FROM labels WHERE rater=? AND stage=?"
                         " ORDER BY revision", (rater, stage)):
        latest[r["item_id"]] = {"claim_id": r["claim_id"], "revision": r["revision"], "label": r["label"],
                                "rec_sha256": r["rec_sha256"]}
    return latest


def lock_stage1_v2(con, rater, key):
    """Immutable NEW Stage-1 snapshot once all items of the rater's Stage-1 key have an answer."""
    _check_rater(rater)
    old = con.execute("SELECT * FROM stage1_snapshots WHERE rater=?", (rater,)).fetchone()
    if old:
        return old
    latest = _latest_rows(con, rater, 1)
    if set(key["items"]) - set(latest):
        print(f"[WARN] rater {rater}: Stage 1 incomplete ({len(latest)}/{len(key['items'])}); not locked")
        return None
    print(f"[OK] rater {rater}: Stage 1 complete; answers locked ({len(latest)} items)")
    return _lock(con, "stage1_snapshots", rater, latest)


def lock_stage2_v2(con, rater, expected_claim_ids):
    """Immutable NEW Stage-2 snapshot once every expected claim (all releases together) has an answer."""
    _check_rater(rater)
    old = con.execute("SELECT * FROM stage2_snapshots WHERE rater=?", (rater,)).fetchone()
    if old:
        return old
    latest = _latest_rows(con, rater, 2)
    have = {v["claim_id"] for v in latest.values()}
    if have != set(expected_claim_ids):
        print(f"[WARN] rater {rater}: Stage 2 not lockable ({len(set(expected_claim_ids) - have)} missing, "
              f"{len(have - set(expected_claim_ids))} unexpected)")
        return None
    print(f"[OK] rater {rater}: Stage 2 complete; answers locked ({len(latest)} items)")
    return _lock(con, "stage2_snapshots", rater, latest)


stage2_eligible = ls.stage2_eligible            # NEW-store displays/saves only; original-study times are absent
interval_violations = ls.interval_violations
post_context_revisions = ls.post_context_revisions


def freeze_v2(con, stage, items):
    """Freeze (or reuse) the stage's disagreement set from both NEW locked snapshots; an empty set is frozen too."""
    return ls.freeze_disagreements(con, stage, cfg.RATERS, items=items)


def set_of_stage(con, stage):
    """The ONE frozen set of a stage as (set_id, body, basis_sha256), verified against its stored hash."""
    rows = con.execute("SELECT set_id, basis_json, basis_sha256 FROM adj_sets_v2 WHERE stage=?", (stage,)).fetchall()
    if len(rows) > 1:
        raise SystemExit(f"[FAIL] more than one frozen set for stage {stage}")
    if not rows:
        return None, None, None
    body = json.loads(rows[0]["basis_json"])
    if hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != rows[0]["basis_sha256"] or \
            body.get("stage") != stage or body.get("raters") != list(cfg.RATERS):
        raise SystemExit(f"[FAIL] frozen set {rows[0]['set_id']} does not match its stored basis hash/identity")
    return rows[0]["set_id"], body, rows[0]["basis_sha256"]


def current_set(con, stage):
    """The stage's frozen set only if its basis equals the CURRENT locked D/E snapshots (32.4 G5). A stale or
    tampered set stops; (None, None, None) when no set is frozen yet."""
    sid, body, bsha = set_of_stage(con, stage)
    if sid is None:
        return None, None, None
    b = ls.basis(con, stage, cfg.RATERS)
    if b is None or ls.disagreement_basis(b)[1] != bsha:
        raise SystemExit(f"[FAIL] frozen set {sid} is stale: it does not match the current locked snapshots of "
                         f"stage {stage}")
    return sid, body, bsha


# ---------------------------------------------------------------------------------------------------------------
# F's cross-stage 24-hour rule (plan 28.5 item 5, 30.2, 32.2 Q3, 32.4 G2)

def _f_records(con, set_id, stage):
    """F's records of one set: [(claim_id, time, kind, identity_ok)]. kind in display/reveal/blind/final."""
    out = []
    for r in con.execute("SELECT claim_id, at, type, adjudicator FROM adj_events WHERE set_id=?", (set_id,)):
        out.append((r[0], ls.tz_time(r[1]), r[2], r[3] == cfg.ADJUDICATOR))
    for r in con.execute("SELECT claim_id, saved_at, adjudicator, stage FROM adj_blind WHERE set_id=?", (set_id,)):
        out.append((r[0], ls.tz_time(r[1]), "blind", r[2] == cfg.ADJUDICATOR and r[3] == stage))
    for r in con.execute("SELECT claim_id, decided_at, adjudicator, stage FROM adjudication_v2 WHERE set_id=?",
                         (set_id,)):
        out.append((r[0], ls.tz_time(r[1]), "final", r[2] == cfg.ADJUDICATOR and r[3] == stage))
    return out


def f_stage1_times(con, claim_id):
    """F's recorded Stage-1 times for a claim (display, reveal, blind save, final), F identity only."""
    s1, _, _ = set_of_stage(con, 1)
    if s1 is None:
        return []
    return [t for c, t, _, ok in _f_records(con, s1, 1) if c == claim_id and ok]


def f_stage2_eligibility(con, stage2_claims, at):
    """{claim_id: not_before or None} for F's Stage-2 items that may be released at `at`. Overlap is decided by the
    frozen Stage-1 set (frozen first, possibly empty). An overlapping claim needs F's Stage-1 final decision and
    >= 24 h since F's latest Stage-1 record of it, all at or before `at`; other claims are eligible at once (None).
    F does NOT need to finish other Stage-1 adjudications first."""
    s1, body, _ = current_set(con, 1)
    if s1 is None:
        raise SystemExit("[FAIL] freeze the Stage-1 disagreement set (even if empty) before any Stage-2 F release")
    recs = [(c, t, k) for c, t, k, ok in _f_records(con, s1, 1) if ok]
    out = {}
    for cid in stage2_claims:
        if cid not in body["disagreements"]:
            out[cid] = None
            continue
        mine = [(t, k) for c, t, k in recs if c == cid and t <= at]
        if any(k == "final" for _, k in mine) and at - max(t for t, _ in mine) >= cfg.MIN_GAP:
            out[cid] = (max(t for t, _ in mine) + cfg.MIN_GAP).isoformat()
    return out


def f_audit(con):
    """Historical audit of F's Stage-2 records (32.4 G2). Overlap = claims in BOTH frozen sets. For each Stage-2
    record at time t of an overlapping claim: F's Stage-1 final decision must exist at or before t, and t must be
    >= 24 h after the latest Stage-1 record at or before t. Stage-1 records after the claim's first Stage-2 record are
    reported separately as revisits; they never turn an earlier compliant record into a short interval. Records of
    another adjudicator/stage inside a v2 set are identity violations. Nothing is edited."""
    s1, b1, _ = set_of_stage(con, 1)
    s2, b2, _ = set_of_stage(con, 2)
    res = {"violations": [], "revisits": []}
    if s2 is None:
        return res
    r2 = _f_records(con, s2, 2)
    r1 = _f_records(con, s1, 1) if s1 else []
    res["violations"] += [(c, k, t.isoformat(), "identity: not F or wrong stage") for c, t, k, ok in r1 + r2 if not ok]
    overlap = set(b1["disagreements"]) & set(b2["disagreements"]) if s1 else set()
    for cid in sorted(overlap):
        s1_rec = [(t, k) for c, t, k, ok in r1 if c == cid and ok]
        s2_rec = sorted((t, k) for c, t, k, ok in r2 if c == cid and ok)
        for t, k in s2_rec:
            prior = [p for p, _ in s1_rec if p <= t]
            if not s1_rec:
                res["violations"].append((cid, k, t.isoformat(), "no F Stage-1 timing record for an overlapping claim"))
                continue
            if not any(p <= t for p, kk in s1_rec if kk == "final"):
                res["violations"].append((cid, k, t.isoformat(), "no F Stage-1 final decision at or before this record"))
            if not prior:
                res["violations"].append((cid, k, t.isoformat(), "no F Stage-1 record at or before this record"))
            elif t - max(prior) < cfg.MIN_GAP:
                res["violations"].append((cid, k, t.isoformat(), "less than 24 h after the latest earlier Stage-1 "
                                                                  "record"))
        if s2_rec:
            first2 = s2_rec[0][0]
            res["revisits"] += [(cid, k, t.isoformat()) for t, k in sorted(s1_rec) if t > first2]
    return res


def f_interval_violations(con):
    return f_audit(con)["violations"]


# ---------------------------------------------------------------------------------------------------------------
def _sha(b):
    return hashlib.sha256(b).hexdigest()


def import_adjudication_return_v2(con, bundle_dir, root, results_dir=None):
    """Import one release of F's returned results (32.4 G4). The WHOLE return is validated before one transaction:
    bundle, private key and immutable release plan agree on study/F/set/stage/release; the delivered files equal the
    plan's hashes (items file, rater answers, bundle.json); item rows are unique, their evidence hashes recomputed and
    equal to the private view map (exact original claim/evidence), and they are exactly the plan's members; the set
    is the CURRENT snapshot basis recorded in the plan; records carry this study/set/release, valid labels and
    rationales, consecutive revisions, a display before each blind answer, blind -> reveal -> final order and
    non-decreasing time in file order; nothing conflicts with imported records (identical ones are skipped)."""
    d, root = Path(bundle_dir), Path(root)
    meta = json.loads((d / "bundle.json").read_text(encoding="utf-8"))
    set_id, stage, adj, rel = meta.get("set_id"), meta.get("stage"), meta.get("adjudicator"), meta.get("release")
    plan_p = root / "keys" / "plans" / f"plan_{cfg.ADJUDICATOR}_{set_id}_{rel}.json"
    key_p = root / "keys" / f"key_adjudicator_{cfg.ADJUDICATOR}_{set_id}_{rel}.json"
    if not plan_p.exists() or not key_p.exists():
        raise SystemExit("[FAIL] no completed release plan/key for this bundle; nothing imported")
    plan = json.loads(plan_p.read_text(encoding="utf-8"))
    key = json.loads(key_p.read_text(encoding="utf-8"))
    ident = (cfg.STUDY_VERSION, cfg.ADJUDICATOR, set_id, stage, rel)
    for name, x in (("bundle", meta), ("key", key), ("plan", plan)):
        if (x.get("study_version"), x.get("adjudicator"), x.get("set_id"), x.get("stage"), x.get("release")) != ident:
            raise SystemExit(f"[FAIL] {name} identity differs (study/adjudicator/set/stage/release); nothing imported")
    if _sha(key_p.read_bytes()) != plan["key_sha256"]:
        raise SystemExit("[FAIL] private key differs from the release plan")
    for rel_path, h in plan["files"].items():
        p = d / rel_path
        if not p.exists() or _sha(p.read_bytes()) != h:
            raise SystemExit(f"[FAIL] delivered file {rel_path} differs from the release plan")
    raw = (d / "data" / "items.jsonl").read_bytes()
    if _sha(raw) != meta["items_sha256"]:
        raise SystemExit("[FAIL] items file hash differs from bundle.json")
    rows = [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
    ids = [r["item_id"] for r in rows]
    if len(ids) != len(set(ids)) or ids != plan["members"] or set(ids) != set(key["items"]):
        raise SystemExit("[FAIL] item rows are duplicated or differ from the plan/key membership")
    vmap = json.loads((root / "keys" / "view_map_v2.json").read_text(encoding="utf-8"))["items"]
    for r in rows:
        v = vmap.get(r["item_id"])
        if v is None or v["stage"] != stage or _sha(r["evidence"].encode()) != r["packet_sha256"] or \
                r["packet_sha256"] != v["packet_sha256"] or _sha(r["claim"].encode()) != v["claim_sha256"]:
            raise SystemExit(f"[FAIL] item {r['item_id']}: claim/evidence differ from the original view")
    sid, body, bsha = current_set(con, stage)
    if sid != set_id or bsha != plan["basis_sha256"]:
        raise SystemExit("[FAIL] the release is not bound to the current snapshot basis of this stage")
    d_ = body["raters"][0]
    in_set = {v[d_]["item_id"]: c for c, v in body["disagreements"].items()}
    if any(i not in in_set or in_set[i] != key["items"][i]["claim_id"] for i in ids):
        raise SystemExit("[FAIL] release items are not the frozen set's items")
    rel_items = {i: in_set[i] for i in ids}
    packets = {r["item_id"]: r["packet_sha256"] for r in rows}
    p = Path(results_dir or d / "results") / adj_result_file(adj, set_id, rel)
    if not p.exists():
        raise SystemExit(f"[FAIL] {p.name} not found; wrong adjudicator/set/release, or nothing saved yet")
    recs = ls.read_strict(p)
    errors = []
    revs = {"blind": Counter(), "final": Counter()}
    shown, blind_at, reveal_at = {}, {}, {}
    last_t = None
    for r in recs:
        tag = f"{r.get('type')} {r.get('item_id')}"
        if (r.get("set_id"), r.get("release"), r.get("study_version")) != (set_id, rel, cfg.STUDY_VERSION) or \
                r.get("item_id") not in rel_items:
            errors.append(f"{tag}: not an item of set {set_id} release {rel}")
            continue
        if packets[r["item_id"]] != r.get("packet_sha256"):
            errors.append(f"{tag}: packet hash differs")
        typ = r.get("type")
        tkey = {"display": "at", "reveal": "at", "blind": "saved_at", "final": "decided_at"}.get(typ)
        if tkey is None:
            errors.append(f"{tag}: unknown record type")
            continue
        try:
            t = ls.tz_time(r[tkey])
        except (KeyError, ValueError) as x:
            errors.append(f"{tag}: {x}")
            continue
        if last_t is not None and t < last_t:
            errors.append(f"{tag}: time earlier than the preceding record (impossible chronology)")
        last_t = t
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
        if typ == "display":
            shown.setdefault(iid, t)
        elif typ == "blind":
            if iid not in shown:
                errors.append(f"{tag}: blind answer without a preceding display")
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
        if r.get("item_id") not in rel_items:
            continue
        if r.get("type") == "final":
            o = con.execute("SELECT label, note, decided_at FROM adjudication_v2 WHERE set_id=? AND claim_id=? AND "
                            "revision=?", (set_id, rel_items[r["item_id"]], r["revision"])).fetchone()
            if o and tuple(o) != (r["label"], str(r["note"]).strip(), r["decided_at"]):
                errors.append(f"final {r['item_id']} rev {r['revision']}: conflicts with an imported decision")
        elif r.get("type") == "blind":
            o = con.execute("SELECT rec_sha256 FROM adj_blind WHERE set_id=? AND claim_id=? AND revision=?",
                            (set_id, rel_items[r["item_id"]], r["revision"])).fetchone()
            if o and o[0] != r["rec_sha256"]:
                errors.append(f"blind {r['item_id']} rev {r['revision']}: conflicts with an imported answer")
    if errors:
        raise SystemExit(f"[FAIL] adjudication import rejected, nothing written ({len(errors)} problems): {errors[:5]}")
    con.execute("BEGIN IMMEDIATE")
    n_new = 0
    for r in recs:
        cid = rel_items[r["item_id"]]
        if r["type"] == "final":
            cur = con.execute("INSERT OR IGNORE INTO adjudication_v2 VALUES (?,?,?,?,?,?,?,?,?,?)",
                              (set_id, stage, adj, cid, r["item_id"], r["revision"], r["label"],
                               str(r["note"]).strip(), r["decided_at"], ls.now()))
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
    aud = f_audit(con) if stage == 2 else {"violations": [], "revisits": []}
    print(f"[OK] set {set_id} {rel}, adjudicator {adj}: {n_new} new records; final {n_fin}/{len(rel_items)}"
          + (f"; [WARN] {len(aud['violations'])} cross-stage deviations" if aud["violations"] else "")
          + (f"; [WARN] {len(aud['revisits'])} Stage-1 revisits" if aud["revisits"] else ""))
    return n_new


# ---------------------------------------------------------------------------------------------------------------
def _final_and_blind(con, stage, sid):
    final, blind = {}, {}
    if sid is None:
        return final, blind
    for r in con.execute("SELECT claim_id, label FROM adjudication_v2 WHERE set_id=? AND stage=? AND adjudicator=? "
                         "ORDER BY revision", (sid, stage, cfg.ADJUDICATOR)):
        final[r[0]] = r[1]
    for r in con.execute("SELECT claim_id, label FROM adj_blind WHERE set_id=? AND stage=? AND adjudicator=? "
                         "ORDER BY revision", (sid, stage, cfg.ADJUDICATOR)):
        blind[r[0]] = r[1]
    return final, blind


def reference_v2(con, stage, expected_claims):
    """Primary version-2 reference of one stage: D/E agreement from both LOCKED snapshots; otherwise F's latest
    final decision from the stage's set, which must equal the current snapshot basis (stale/tampered sets stop).
    Only adjudicator F and this stage count. unable_to_assess stays as is; a missing decision stays None."""
    b = ls.basis(con, stage, cfg.RATERS)
    status = {"stage": stage, "study_version": cfg.STUDY_VERSION, "problems": []}
    if b is None:
        status.update(final=False, problems=["both raters' snapshots of this stage are not locked"])
        return {c: None for c in expected_claims}, status
    sid, _, _ = current_set(con, stage)
    final, _ = _final_and_blind(con, stage, sid)
    d_, e_ = cfg.RATERS
    refs = {}
    for c in expected_claims:
        v = b["claims"].get(c, {})
        if d_ not in v or e_ not in v:
            refs[c] = None
            status["problems"].append(f"{c}: missing rater label")
        elif v[d_]["label"] == v[e_]["label"]:
            refs[c] = v[d_]["label"]
        else:
            refs[c] = final.get(c)
    unresolved = [c for c, x in refs.items() if x is None]
    status.update(final=not unresolved and not status["problems"], set_id=sid,
                  n_expected=len(expected_claims), n_resolved=len(expected_claims) - len(unresolved),
                  n_unable_to_assess=sum(x == "unable_to_assess" for x in refs.values()))
    return refs, status


def majority_v2(con, stage, expected_claims):
    """Secondary sensitivity (32.4 G5): D and E from the locked snapshots plus F's latest BLIND label on their
    disagreements, from the SAME current-basis set as reference_v2 (stale/tampered sets stop), adjudicator F and
    this stage only. Two identical labels decide (including two U); a three-way split or a missing blind label
    on a disagreement stays None."""
    b = ls.basis(con, stage, cfg.RATERS)
    if b is None:
        return {c: None for c in expected_claims}
    sid, _, _ = current_set(con, stage)
    _, blind = _final_and_blind(con, stage, sid)
    out = {}
    for c in expected_claims:
        v = b["claims"].get(c, {})
        labs = [v[r]["label"] for r in cfg.RATERS if r in v] + ([blind[c]] if c in blind else [])
        top = Counter(labs).most_common(1)
        out[c] = top[0][0] if top and top[0][1] >= 2 else None
    return out


def agreement_v2(con, stage):
    return ls.agreement(con, stage, cfg.RATERS)
