"""
Offline tests for the notebook rater bundles, rater helper and private label store (action plan 21.2 checks 1-6,
20.3 F5). Synthetic sample and packets; temporary folders only.

Usage:
  ~/miniforge3/envs/llm/bin/python pipelines/r2_judge_validation/test_notebook.py
"""

import html
import importlib.util
import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import label_store as ls  # noqa: E402
import make_notebook_bundles as mb  # noqa: E402

failures = 0


def check(name, cond, detail=""):
    global failures
    failures += not cond
    print(f"[{'OK' if cond else 'FAIL'}] {name}" + (f" ({detail})" if detail and not cond else ""))


def load_helper(bundle):
    spec = importlib.util.spec_from_file_location(f"rr_{id(bundle)}", bundle / "helper" / "round2_rater.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def quiet(f, *a, **k):
    with redirect_stdout(io.StringIO()) as buf:
        out = f(*a, **k)
    return out, buf.getvalue()


# Synthetic sample: 12 claims, 4 of them Stage-2 panel claims; long evidence with derived records
claims, packets, texts = [], {}, {}
for k in range(12):
    cid = f"HDFS|{'rag_on' if k < 6 else 'c1_norag_e0only'}|HDFS_blk_{k}|2"
    claims.append({"claim_id": cid, "panel_stage2": k < 4})
    raw = "\n".join(f"E0-L{i}: raw log line {i} of item {k}" for i in range(1, 61))
    js = f"LEGEND\n[E0 | query session | 60 raw log lines] cited E0-L1 to E0-L60\n{raw}\n" \
         f"E5-L35 [DERIVED SUMMARY — CITED; computed from this source session; not a raw log line]: STRUCTURAL: x"
    packets[cid] = {"JS-cited-v4": js, "JA-gen-v4": js + "\n\nDERIVED SUMMARY — UNCITED GENERATION CONTEXT (...):\n"
                    "E0 summary (unnumbered; appended after the E0 log lines): STRUCTURAL: y"}
    texts[cid] = f"Claim text {k} <with markup & symbols>"

with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    sp = t / "sample.json"
    sp.write_text(json.dumps({"claims": claims}), encoding="utf-8")
    root = t / "annotation"
    keys, _ = quiet(mb.stage1, sp, None, root, packets, texts)
    bA = root / "rater_bundles" / "rater_A" / "stage1"
    bB = root / "rater_bundles" / "rater_B" / "stage1"

    # Check 1: exact frozen content, complete, distinctions kept
    items = [json.loads(x) for x in (bA / "data" / "items.jsonl").read_text(encoding="utf-8").splitlines()]
    by_claim = {v["claim_id"]: iid for iid, v in keys["A"]["items"].items()}
    check("1: bundle evidence equals the frozen JS-cited-v4 packet for every item",
          all(it["evidence"] == packets[keys["A"]["items"][it["item_id"]]["claim_id"]]["JS-cited-v4"] for it in items))
    rr = load_helper(bA)
    shown = []
    import IPython.display as ipd
    orig = ipd.display
    ipd.display = lambda obj: shown.append(obj.data)
    try:
        r, out = quiet(rr.Rater, bA)
        tok, _ = quiet(r.show)
    finally:
        ipd.display = orig
    it = r.by_id[tok["item_id"]]
    check("1: display contains the complete evidence (all 60 lines) and the derived label, escaped",
          html.escape(it["evidence"]) in shown[0] and "E0-L60" in shown[0] and "DERIVED SUMMARY — CITED" in shown[0])
    check("1: first display of a fresh bundle is not marked RESUME", "[OK]" in out and "[RESUME]" not in out)

    # Check 2: no leaks; cleared outputs; Stage-1 data holds no Stage-2 context
    blob = "".join(p.read_text(encoding="utf-8") for p in bA.rglob("*") if p.is_file() and p.suffix in
                   (".jsonl", ".json", ".ipynb"))
    check("2: no claim IDs, condition names or judge words in the bundle data/notebook",
          not any(w in blob for w in ("rag_on", "c1_norag", "c6_no", "HDFS|", "published", "judge", "YES", "NO\"")))
    check("2: Stage-1 items contain no uncited generation context",
          "UNCITED GENERATION CONTEXT" not in (bA / "data" / "items.jsonl").read_text(encoding="utf-8"))
    nb = json.loads((bA / "notebooks" / "round2_claim_evidence_evaluation.ipynb").read_text(encoding="utf-8"))
    check("2: notebook outputs are cleared", all(c.get("outputs", []) == [] and c.get("execution_count") is None
                                               for c in nb["cells"] if c["cell_type"] == "code"))
    check("2: keys are outside both bundles", not any("key_" in p.name for p in (root / "rater_bundles").rglob("*")))
    check("2: bundle guide omits the unresolved Example B Stage-2 material",
          "Stage 2 reference: assigned" not in (bA / "GUIDE.md").read_text(encoding="utf-8"))
    oa = [keys["A"]["items"][i]["claim_id"] for i in sorted(keys["A"]["items"],
                                                             key=lambda i: keys["A"]["items"][i]["position"])]
    ob = [keys["B"]["items"][i]["claim_id"] for i in sorted(keys["B"]["items"],
                                                             key=lambda i: keys["B"]["items"][i]["position"])]
    check("2: raters get different orders; panel items first", oa != ob and
          all(c["panel_stage2"] for c in claims if c["claim_id"] in oa[:4]) and
          {c for c in oa[:4]} == {c["claim_id"] for c in claims if c["panel_stage2"]})

    # Rater identity: RATER_ID must match the folder; result files carry rater and release in their names
    try:
        quiet(rr.Rater, bA, expected_rater="B")
        check("3: opening rater A's folder with RATER_ID 'B' stops", False)
    except RuntimeError:
        check("3: opening rater A's folder with RATER_ID 'B' stops", True)
    check("3: result file names identify rater and release",
          {p.name for p in (bA / "results").iterdir()} <=
          {"exposures_rater_A_stage1.jsonl", "labels_rater_A_stage1.jsonl"} and
          (bA / "results" / "exposures_rater_A_stage1.jsonl").exists())
    nbsrc = "".join(nb["cells"][1]["source"])
    check("3: notebook cell 1 asks for RATER_ID and asserts it", 'RATER_ID = "CHANGE_ME"' in nbsrc and
          "assert RATER_ID != " in nbsrc and "expected_rater=RATER_ID" in nbsrc)

    # Check 3: binding and rejection
    tok1, _ = quiet(r.show)
    tok2, _ = quiet(r.show, items[5]["item_id"])
    quiet(r.save, tok1, "unsupported", "count not shown", "E0-L3 missing count")
    check("3: a stale token saves to the item it displayed, not to the later one",
          r.latest()[tok1["item_id"]]["label"] == "unsupported" and tok2["item_id"] not in r.latest())
    rB = quiet(load_helper(bB).Rater, bB)[0]
    tokB, _ = quiet(rB.show)
    check("3: rater B's results use rater-B file names", (bB / "results" / "exposures_rater_B_stage1.jsonl").exists()
          and not (bB / "results" / "exposures_rater_A_stage1.jsonl").exists())
    for bad, why in ((tokB, "other rater's token"), (dict(tok2, stage=2), "wrong stage"),
                     (dict(tok2, packet_sha256="0" * 64), "changed packet"), ({"item_id": "x"}, "not a token")):
        try:
            r.save(bad, "supported", "x", "y")
            check(f"3: rejects {why}", False)
        except ValueError:
            check(f"3: rejects {why}", True)
    try:
        r.save(tok2, "maybe", "x", "y")
        check("3: rejects an invalid label", False)
    except ValueError:
        check("3: rejects an invalid label", True)
    tmp_bundle = t / "tampered"
    import shutil
    shutil.copytree(bA, tmp_bundle)
    (tmp_bundle / "data" / "items.jsonl").write_text(
        (tmp_bundle / "data" / "items.jsonl").read_text(encoding="utf-8").replace("raw log line 7", "edited"),
        encoding="utf-8")
    try:
        quiet(load_helper(tmp_bundle).Rater, tmp_bundle)
        check("3: a changed packet manifest is rejected at open", False)
    except RuntimeError:
        check("3: a changed packet manifest is rejected at open", True)

    # Check 4: durability, kernel restart, torn tail, resume
    quiet(r.save, tok2, "supported", "shown at E0-L1", "E0-L1")
    quiet(r.save, tok2, "unsupported", "re-read: count wrong", "E0-L2")
    lab = bA / "results" / "labels_rater_A_stage1.jsonl"
    with open(lab, "ab") as f:
        f.write(b'{"schema": "round2-rater-v1", "type": "label", "item_id": "S1-tor')  # torn write
    r2, out = quiet(rr.Rater, bA)
    check("4: reopening shows [RESUME] and repairs only the torn tail",
          "[RESUME]" in out and "[WARN]" in out and len(r2.labels.records) == 3)
    check("4: revisions kept; latest answer counts", r2.latest()[tok2["item_id"]]["label"] == "unsupported" and
          [x["revision"] for x in r2.labels.records if x["item_id"] == tok2["item_id"]] == [1, 2])
    check("4: next unfinished item skips answered ones", r2.next_id() not in r2.latest())
    raw_lines = lab.read_bytes().splitlines()
    lab.write_bytes(b"\n".join(raw_lines[:1] + [b'{"corrupt": 1}'] + raw_lines[1:]) + b"\n")
    try:
        quiet(rr.Rater, bA)
        check("4: a corrupt middle record stops instead of losing data", False)
    except RuntimeError:
        check("4: a corrupt middle record stops instead of losing data", True)
    lab.write_bytes(b"\n".join(raw_lines) + b"\n")

    # Check 5: timestamps; Stage-2 release policy 24h-20261118 (plan 23.1, 17.9.18)
    r3, _ = quiet(rr.Rater, bA)
    check("5: all saved and displayed timestamps are timezone-aware",
          all(datetime.fromisoformat(x["saved_at"]).tzinfo for x in r3.labels.records) and
          all(datetime.fromisoformat(x["displayed_at"]).tzinfo for x in r3.exposures.records))
    con = ls.connect(root / "store" / "labels.sqlite")
    quiet(ls.import_return, con, keys["A"], bA / "results")
    now_ = datetime.now().astimezone()
    far = now_ + timedelta(days=30)
    locked, _ = quiet(ls.lock_stage1, con, "A", keys["A"])
    none_yet, _ = quiet(mb.stage2, sp, None, root, "A", con, far, packets, texts)
    check("5: incomplete Stage 1 is not locked and nothing is released, however much time passes",
          locked is None and none_yet is None)
    for it in items:  # rater A finishes all Stage-1 items
        if it["item_id"] not in r3.latest():
            tk, _ = quiet(r3.show, it["item_id"])
            quiet(r3.save, tk, "supported", "ok", "E0-L1")
    quiet(ls.import_return, con, keys["A"], bA / "results")
    # Pin the panel items' Stage-1 review times (displays and saves) to controlled values
    tz = datetime.now().astimezone().tzinfo
    base = datetime(2026, 11, 18, 8, 0, tzinfo=tz)
    panel_ids = [i for i, v in keys["A"]["items"].items() if v["panel"]]
    cids = [keys["A"]["items"][i]["claim_id"] for i in panel_ids]
    review = {cids[0]: base.replace(hour=20, minute=5),            # evening review -> crosses midnight
              cids[1]: base, cids[2]: base.replace(hour=19), cids[3]: base}
    for cid, tt in review.items():
        con.execute("UPDATE exposures SET displayed_at=? WHERE rater='A' AND stage=1 AND claim_id=?",
                    ((tt - timedelta(minutes=3)).isoformat(), cid))
        con.execute("UPDATE labels SET displayed_at=?, saved_at=? WHERE rater='A' AND stage=1 AND claim_id=?",
                    ((tt - timedelta(minutes=3)).isoformat(), tt.isoformat(), cid))
    locked, _ = quiet(ls.lock_stage1, con, "A", keys["A"])
    check("5: completed Stage 1 is locked as an immutable snapshot", locked is not None and locked["n_items"] == 12)
    e = lambda at: ls.stage2_eligible(con, "A", [cids[0]], at)  # noqa: E731
    t0 = review[cids[0]]
    check("5: 23h59m after the latest review is blocked; 24h is eligible",
          e(t0 + timedelta(hours=23, minutes=59)) == {} and cids[0] in e(t0 + timedelta(hours=24)))
    check("5: crossing midnight but under 24 hours is blocked", e(datetime(2026, 11, 19, 0, 30, tzinfo=tz)) == {})
    check("5: the 24 hours count from the later of display and save time",
          ls.stage2_eligible(con, "A", [cids[0]], t0 - timedelta(minutes=3) + timedelta(hours=24)) == {})
    k_r1, _ = quiet(mb.stage2, sp, None, root, "A", con, base + timedelta(hours=24, minutes=30), packets, texts)
    s2 = (root / "rater_bundles" / "rater_A" / "stage2_r1" / "data" / "items.jsonl").read_text(encoding="utf-8")
    rel1 = {v["claim_id"] for v in k_r1["items"].values()}
    check("5: a partial release contains only eligible items; ineligible context is not shipped",
          rel1 == {cids[1], cids[3]} and all(packets[c]["JA-gen-v4"] not in s2 for c in (cids[0], cids[2])))
    check("5: Stage-2 bundle shows the JA-gen view, a not_before per item, and no earlier answer",
          "UNCITED GENERATION CONTEXT (" in s2 and '"not_before"' in s2 and "rationale" not in s2 and
          json.loads((root / "rater_bundles" / "rater_A" / "stage2_r1" / "bundle.json").read_text())["release_policy"]
          == "24h-20261118" and json.loads((root / "rater_bundles" / "rater_A" / "stage2_r1" / "bundle.json").read_text())["min_gap_hours"] == 24)
    b2 = root / "rater_bundles" / "rater_A" / "stage2_r1"
    r2s, out2 = quiet(load_helper(b2).Rater, b2)
    tok_w, outw = quiet(r2s.show)
    check("5: the notebook refuses to open an item before its not_before time", tok_w is None and "[WAIT]" in out2)
    k_r2, _ = quiet(mb.stage2, sp, None, root, "A", con, datetime(2026, 11, 19, 20, 6, tzinfo=tz), packets, texts)
    check("5: later release r2 adds the remaining eligible items; none released twice",
          {v["claim_id"] for v in k_r2["items"].values()} == {cids[0], cids[2]})
    again, _ = quiet(mb.stage2, sp, None, root, "A", con, far, packets, texts)
    check("5: nothing left to release", again is None)
    snap1 = con.execute("SELECT labels_sha256 FROM stage1_snapshots WHERE rater='A'").fetchone()[0]
    con.execute("INSERT INTO exposures VALUES ('A',2,'A-S2-test',?,?,?,?, 'x')",
                ("S2-x", cids[0], "h", datetime(2026, 11, 18, 21, 0, tzinfo=tz).isoformat()))  # 55 min after review
    con.execute("INSERT INTO labels (rater, stage, item_id, claim_id, revision, label, rationale, evidence_notes, "
                "display_id, displayed_at, saved_at, packet_sha256, rec_sha256) VALUES "
                "('A',1,?,?,99,'unsupported','post','post','d',?,?,'h','x')",
                (panel_ids[1], cids[1], datetime(2026, 11, 18, 22, 0, tzinfo=tz).isoformat(),
                 datetime(2026, 11, 18, 22, 1, tzinfo=tz).isoformat()))
    quiet(ls.lock_stage1, con, "A", keys["A"])
    check("5: a Stage-1 revision after Stage-2 exposure is flagged post-context; the snapshot is unchanged",
          (panel_ids[1], 99) in ls.post_context_revisions(con, "A") and
          con.execute("SELECT labels_sha256 FROM stage1_snapshots WHERE rater='A'").fetchone()[0] == snap1 and
          ls.snapshot_labels(con, "A")[cids[1]] == "supported")
    check("5: an early Stage-2 display is reported as an interval violation", "A-S2-test" in
          ls.interval_violations(con, "A"))
    con.execute("DELETE FROM labels WHERE revision=99")
    con.execute("DELETE FROM exposures WHERE display_id='A-S2-test'")
    r4_, out4 = quiet(rr.Rater, bA)
    check("5: reopening the Stage-1 bundle keeps all saved progress", "[RESUME]" in out4 and
          len(r4_.latest()) == 12)

    # Check 6: idempotent, partial-then-revised imports; conflicts rejected atomically
    n_l, n_e = quiet(ls.import_return, con, keys["A"], bA / "results")[0]
    check("6: re-importing the same return adds nothing", (n_l, n_e) == (0, 0))
    before = con.execute("SELECT COUNT(*) FROM labels").fetchone()[0]
    tk, _ = quiet(r3.show, items[6]["item_id"])
    quiet(r3.save, tk, "unable_to_assess", "ambiguous span", "E0-L9 unclear")
    n_l, _ = quiet(ls.import_return, con, keys["A"], bA / "results")[0]
    check("6: a later return adds only the new answer", n_l == 1 and
          con.execute("SELECT COUNT(*) FROM labels").fetchone()[0] == before + 1)
    forged = t / "forged"
    shutil.copytree(bA / "results", forged)
    recs = [json.loads(x) for x in (forged / "labels_rater_A_stage1.jsonl").read_text(encoding="utf-8").splitlines()]
    body = {k: v for k, v in recs[0].items() if k != "rec_sha256"}
    body["label"] = "supported" if body["label"] != "supported" else "unsupported"
    recs[0] = dict(body, rec_sha256=load_helper(bA)._sha(body))
    (forged / "labels_rater_A_stage1.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in recs),
                                         encoding="utf-8")
    n_before = con.execute("SELECT COUNT(*) FROM labels").fetchone()[0]
    try:
        quiet(ls.import_return, con, keys["A"], forged)
        check("6: a conflicting revision is rejected and nothing is written", False)
    except SystemExit:
        check("6: a conflicting revision is rejected and nothing is written",
              con.execute("SELECT COUNT(*) FROM labels").fetchone()[0] == n_before)
    torn = t / "torn"
    shutil.copytree(bA / "results", torn)
    with open(torn / "labels_rater_A_stage1.jsonl", "ab") as f:
        f.write(b'{"partial')
    try:
        quiet(ls.import_return, con, keys["A"], torn)
        check("6: a torn returned file is rejected without modifying it", False)
    except SystemExit:
        check("6: a torn returned file is rejected without modifying it",
              (torn / "labels_rater_A_stage1.jsonl").read_bytes().endswith(b'{"partial'))
    try:
        quiet(ls.import_return, con, keys["B"], bA / "results")
        check("6: rater A's results cannot be imported as rater B", False)
    except SystemExit:
        check("6: rater A's results cannot be imported as rater B", True)

    # C3 (plan 24.2): unique Stage-2 display IDs across partial releases; exposure/label identity checks
    check("C3: Stage-1 display IDs keep the delivered format",
          all(x["display_id"].startswith("A-S1-D") for x in r3.exposures.records))

    class Later(datetime):  # the notebook's clock, moved past every not_before
        @classmethod
        def now(cls, tz_=None):
            return datetime(2026, 11, 25, 12, 0, tzinfo=tz).astimezone(tz_) if tz_ else \
                datetime(2026, 11, 25, 12, 0, tzinfo=tz)

    s2dirs = [root / "rater_bundles" / "rater_A" / rel for rel in ("stage2_r1", "stage2_r2")]
    s2keys = {"stage2_r1": k_r1, "stage2_r2": k_r2}
    s2r = {}
    for d in s2dirs:
        h = load_helper(d)
        h.datetime = Later
        rx, _ = quiet(h.Rater, d)
        s2r[d.name] = rx
        tk, _ = quiet(rx.show)
        quiet(rx.save, tk, "supported", "ok", "E0-L1")
        tk, _ = quiet(rx.show)
        quiet(rx.save, tk, "unsupported", "count missing", "E0-L2")
    ids = {d.name: [x["display_id"] for x in s2r[d.name].exposures.records] for d in s2dirs}
    check("C3: both partial releases start a fresh counter but their display IDs differ",
          ids["stage2_r1"][0].endswith("-D00001") and ids["stage2_r2"][0].endswith("-D00001") and
          not set(ids["stage2_r1"]) & set(ids["stage2_r2"]) and
          all(f"-{s2keys[n]['bundle_id']}-" in i for n in ids for i in ids[n]))
    con2 = ls.connect(t / "c3_order_a.sqlite")
    con3 = ls.connect(t / "c3_order_b.sqlite")
    for c_, order in ((con2, s2dirs), (con3, s2dirs[::-1])):
        for d in order:
            quiet(ls.import_return, c_, s2keys[d.name], d / "results")
    count = lambda c_: (c_.execute("SELECT COUNT(*) FROM exposures WHERE stage=2").fetchone()[0],  # noqa: E731
                        c_.execute("SELECT COUNT(*) FROM labels WHERE stage=2").fetchone()[0])
    check("C3: two partial releases import completely in either order", count(con2) == count(con3) == (4, 4))
    again2 = [quiet(ls.import_return, con2, s2keys[d.name], d / "results")[0] for d in s2dirs]
    check("C3: re-importing both releases adds nothing", again2 == [(0, 0), (0, 0)] and count(con2) == (4, 4))
    rx = s2r["stage2_r1"]
    h1 = load_helper(s2dirs[0])
    h1.datetime = Later
    rx, _ = quiet(h1.Rater, s2dirs[0])
    check("C3: reopening a Stage-2 release resumes with its own counter",
          rx.exposures.records[-1]["display_id"].endswith("-D00002"))

    def forge(src, name, fn, file="exposures"):
        dst = t / name
        shutil.copytree(src, dst)
        p = dst / f"{file}_rater_A_stage2_r1.jsonl"
        recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        body = {k: v for k, v in recs[0].items() if k != "rec_sha256"}
        fn(body)
        recs[0] = dict(body, rec_sha256=h1._sha(body))
        p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in recs), encoding="utf-8")
        return dst

    def rejected(name, folder, reason):
        before_ = count(con2)
        try:
            quiet(ls.import_return, con2, k_r1, folder)
            check(name, False)
        except SystemExit as x:
            check(name, count(con2) == before_ and reason in str(x), str(x)[:200])

    rejected("C3: an exposure conflicting with an imported display is rejected; nothing written",
             forge(s2dirs[0] / "results", "c3_conflict", lambda b: b.update(displayed_at=(
                 datetime.fromisoformat(b["displayed_at"]) - timedelta(minutes=1)).isoformat())), "conflicts with an already imported display")
    rejected("C3: a Stage-2 display ID outside the bundle namespace is rejected",
             forge(s2dirs[0] / "results", "c3_namespace", lambda b: b.update(display_id="A-S2-D00001")), "outside this bundle's namespace")
    rejected("C3: a label whose display time differs from its exposure is rejected",
             forge(s2dirs[0] / "results", "c3_labeltime", lambda b: b.update(displayed_at=(
                 datetime.fromisoformat(b["displayed_at"]) - timedelta(seconds=1)).isoformat()), file="labels"), "with another display time")
    tk, _ = quiet(rx.show, rx.items[0]["item_id"])
    try:
        rx.save(dict(tk, displayed_at="2026-11-25T11:00:00+08:00"), "supported", "x", "y")
        check("C3: the notebook rejects a token whose display time was changed", False)
    except ValueError:
        check("C3: the notebook rejects a token whose display time was changed", True)

    # Adjudication against the frozen disagreement set; originals preserved; agreement before adjudication
    for it in items:
        if it["item_id"] not in rB.latest():
            tk, _ = quiet(rB.show, it["item_id"])
            quiet(rB.save, tk, "supported", "ok", "E0-L1")
    quiet(ls.import_return, con, keys["B"], bB / "results")
    try:
        ls.freeze_disagreements(con, 1)
        check("adjudication: freezing needs both locked snapshots", False)
    except SystemExit:
        check("adjudication: freezing needs both locked snapshots", True)
    quiet(ls.lock_stage1, con, "B", keys["B"])
    ag = ls.agreement(con, 1)
    set_id, sheet = ls.freeze_disagreements(con, 1)
    check("adjudication: disagreement set frozen with both rationales, opaque IDs, no judge/claim field",
          len(sheet) > 0 and not any("judge" in k or "claim_id" in k for k in sheet[0]) and ag["n"] > 0 and
          sheet[0]["item_id"].startswith("S1-") and ag["basis"] == "locked snapshots")
    try:
        ls.import_adjudication(con, set_id, [{"item_id": "not-in-set", "label": "supported",
                                              "decided_at": now_.isoformat(), "note": "x"}])
        check("adjudication: IDs outside the frozen set are rejected", False)
    except SystemExit:
        check("adjudication: IDs outside the frozen set are rejected", True)
    ls.import_adjudication(con, set_id, [{"item_id": sheet[0]["item_id"], "label": "unsupported",
                                          "decided_at": now_.isoformat(), "note": "author"}])
    ls.import_adjudication(con, set_id, [{"item_id": sheet[0]["item_id"], "label": "supported",
                                          "decided_at": now_.isoformat(), "note": "author revised"}])
    revs = con.execute("SELECT revision FROM adjudication_v2 WHERE set_id=?", (set_id,)).fetchall()
    check("adjudication: revisions appended; independent labels untouched", len(revs) == 2 and
          ls.agreement(con, 1) == ag)

print(f"[{'OK' if not failures else 'FAIL'}] {failures} failures")
sys.exit(1 if failures else 0)
