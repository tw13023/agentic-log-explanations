"""
Synthetic tests for the Architect's readiness corrections (plan 32.3-32.4: G1-G5 and the guide). Separate from
test_v2.py so that the original 58 checks and the added checks are counted separately. Scratch folders only.

Usage:
  ~/miniforge3/envs/llm/bin/python pipelines/r2_judge_validation/v2/test_v2_corrections.py
"""

import base64
import hashlib
import io
import json
import re
import shutil
import sqlite3
import sys
import tempfile
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundles_v2 as bd  # noqa: E402
import config_v2 as cfg  # noqa: E402
import guide_v2 as gd  # noqa: E402
import sources_v2 as src  # noqa: E402
import store_v2 as st  # noqa: E402
import round2_rater as rr  # noqa: E402
import round2_adjudicator_v2 as av  # noqa: E402

failures, n_checks = 0, 0
TZ = datetime.now().astimezone().tzinfo


def check(name, cond, detail=""):
    global failures, n_checks
    n_checks += 1
    failures += not cond
    print(f"[{'OK' if cond else 'FAIL'}] {name}" + (f" ({detail})" if detail and not cond else ""))


def quiet(f, *a, **k):
    with redirect_stdout(io.StringIO()) as buf:
        out = f(*a, **k)
    return out, buf.getvalue()


def raises(exc, f, *a, reason=None, **k):
    try:
        quiet(f, *a, **k)
        return False
    except exc as e:
        return reason is None or reason in str(e)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


PROTECTED = [cfg.V1_STORE, cfg.V1_SAMPLE, cfg.GUIDE_DRAFT, cfg.V1_RATER_HELPER, cfg.PKG / "label_store.py",
             cfg.PKG / "make_notebook_bundles.py", cfg.PKG / "make_adjudication_bundle.py",
             cfg.PKG / "rater_helper" / "round2_adjudicator.py", cfg.PKG / "analyze_human.py",
             cfg.REPO / "thesis/revision_notes/round2_annotation_guide_v2_rater_PROPOSED_20261120.md",
             cfg.REPO / "thesis/revision_notes/round2_annotation_guide_v2_rater_PROPOSED_20261120_CHANGES.md"]
PROTECTED += sorted((cfg.V1_ANN / "keys").glob("*.json"))
before = {str(p): sha(p) for p in PROTECTED}
v2_existed = cfg.V2_ROOT.exists()


class Clock:
    t = datetime.now().astimezone().replace(microsecond=0) - timedelta(days=20)


def _tick():
    Clock.t += timedelta(minutes=1)
    return Clock.t.isoformat(timespec="seconds")


rr._now = _tick
st.ls.now = lambda: Clock.t.isoformat(timespec="seconds")


# ---------------------------------------------------------------------------------------------------------------
def make_v1(t, mutate=None):
    claims = []
    for s, typ in (("h1", "observation"), ("h2", "pattern_match"), ("h3", "contrast"), ("h4", "contrast")):
        claims.append({"claim_id": f"HDFS|rag_on|{s}|1", "dataset": "HDFS", "condition": "rag_on", "session_id": s,
                       "type": typ, "stratum": f"HDFS/rag_on/{typ}", "panel_stage2": True})
        claims.append({"claim_id": f"HDFS|c6_no_structural|{s}|1", "dataset": "HDFS",
                       "condition": "c6_no_structural", "session_id": s, "type": typ,
                       "stratum": f"HDFS/rag_on/{typ} -> C6", "panel_stage2": False})
    for cid in ("BGL|rag_on|b1|2", "BGL|rag_on|b2|0", "BGL|c1_norag_e0only|b3|2", "HDFS|c1_norag_e0only|h5|2"):
        ds, cond, s, _ = cid.split("|")
        claims.append({"claim_id": cid, "dataset": ds, "condition": cond, "session_id": s, "type": "contrast",
                       "stratum": f"{ds}/{cond}/contrast", "panel_stage2": False})
    text = {c["claim_id"]: f"Claim {c['claim_id'].split('|')[2]} {c['type']} <t> &" for c in claims}
    ev = {1: {c["claim_id"]: f"E0-L1: {c['claim_id']} raw line s1" for c in claims},
          2: {c["claim_id"]: f"E0-L1: {c['claim_id']} raw line s2\n[DERIVED SUMMARY] STRUCTURAL: receives=1"
              for c in claims if c["panel_stage2"]}}
    files = {"sample": {"claims": claims}, "keys": {}, "items": {}}
    for stage, rel in ((1, "stage1"), (2, "stage2_r1")):
        for r in ("A", "B"):
            items, keyitems = [], {}
            for n, cid in enumerate(sorted(ev[stage])):
                iid = f"S{stage}-" + hashlib.sha256(f"{cid}|{stage}".encode()).hexdigest()[:12]
                e = ev[stage][cid]
                items.append({"item_id": iid, "claim": text[cid], "evidence": e,
                              "packet_sha256": hashlib.sha256(e.encode()).hexdigest()})
                keyitems[iid] = {"claim_id": cid, "packet_sha256": items[-1]["packet_sha256"], "position": n,
                                 "panel": stage == 2}
            files["keys"][(r, rel)] = {"rater": r, "stage": stage, "release": rel, "items": keyitems}
            files["items"][(r, rel)] = items
    if mutate:
        mutate(files)
    ann = t / "v1ann"
    if ann.exists():
        shutil.rmtree(ann)
    t.mkdir(parents=True, exist_ok=True)
    (t / "sample.json").write_text(json.dumps(files["sample"]), encoding="utf-8")
    for (r, rel), key in files["keys"].items():
        (ann / "keys").mkdir(parents=True, exist_ok=True)
        (ann / "keys" / f"key_rater_{r}_{rel}.json").write_text(
            key if isinstance(key, str) else json.dumps(key), encoding="utf-8")
    for (r, rel), items in files["items"].items():
        d = ann / "rater_bundles" / f"rater_{r}" / rel / "data"
        d.mkdir(parents=True, exist_ok=True)
        (d / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
    return ann, t / "sample.json"


def answer_all(bundle, code, label_of):
    r, _ = quiet(rr.Rater, bundle, expected_rater=code)
    for it in r.items:
        tok, _ = quiet(r.show, it["item_id"])
        quiet(r.save, tok, label_of(it), f"{code} reason", f"{code} notes")
    return r


GUIDE, _ = gd.render(cfg.GUIDE_DRAFT.read_text(encoding="utf-8"), cfg.GUIDE_DRAFT_SHA256)


def setup_stage1(t, disagree=("HDFS|rag_on|h2|1", "BGL|rag_on|b1|2"), both_u=()):
    """v1 fixture, v2 root/store, D/E Stage 1 answered, imported and locked. Returns a context dict."""
    ann, sp = make_v1(t)
    views, prov = src.load_original_views(ann, sp)
    root = t / "v2"
    con = quiet(st.connect_v2, root / "store" / cfg.V2_STORE_NAME)[0]
    quiet(bd.register, root, views, prov["sample_sha256"])
    keys, _ = quiet(bd.stage1_v2, root, views, prov["sample_sha256"], GUIDE)
    vmap = json.loads((root / "keys/view_map_v2.json").read_text())["items"]
    raters = {}
    for r in cfg.RATERS:
        b = root / f"rater_bundles/rater_{r}/v2_stage1"
        raters[r] = answer_all(b, r, lambda it, r=r: (
            "unable_to_assess" if vmap[it["item_id"]]["claim_id"] in both_u else
            "unsupported" if r == "E" and vmap[it["item_id"]]["claim_id"] in disagree else "supported"))
        quiet(st.import_return_v2, con, keys[r], b / "results")
        quiet(st.lock_stage1_v2, con, r, keys[r])
    return {"root": root, "con": con, "views": views, "ss": prov["sample_sha256"], "keys": keys, "vmap": vmap,
            "raters": raters}


class Crash(Exception):
    pass


def crashing_write_once(at_call):
    orig = bd.write_once
    count = {"n": 0}

    def w(path, data):
        count["n"] += 1
        if count["n"] == at_call:
            raise Crash(f"simulated crash at write {at_call}")
        return orig(path, data)
    return orig, w


with tempfile.TemporaryDirectory() as tmp:
    T = Path(tmp)

    # ================= G1: complete source identity =================
    ann, sp = make_v1(T / "g1ok")
    v, prov = src.load_original_views(ann, sp, expected=(12, 4, 16))
    check("G1: complete synthetic source accepted with its own expected counts 12/4/16", prov["n_views"] == 16)
    check("G1: the real 350/90/440 requirement rejects a universe of another size",
          raises(SystemExit, src.load_original_views, ann, sp, expected=cfg.EXPECTED_VIEWS, reason="differ from"))

    def drop_panel_both(f):
        for r in ("A", "B"):
            iid = f["items"][(r, "stage2_r1")].pop(0)["item_id"]
            del f["keys"][(r, "stage2_r1")]["items"][iid]

    def all_s2_absent(f):
        for r in ("A", "B"):
            del f["keys"][(r, "stage2_r1")]
            del f["items"][(r, "stage2_r1")]

    def dup_row(f):
        f["items"][("A", "stage1")].append(dict(f["items"][("A", "stage1")][0]))

    def dup_sample(f):
        f["sample"]["claims"].append(dict(f["sample"]["claims"][0]))

    def nonpanel_extra(f):
        for r in ("A", "B"):
            e = "E0-L1: extra non-panel view"
            it = {"item_id": "S2-extra000000", "claim": "Claim b2 contrast <t> &", "evidence": e,
                  "packet_sha256": hashlib.sha256(e.encode()).hexdigest()}
            f["items"][(r, "stage2_r1")].append(it)
            f["keys"][(r, "stage2_r1")]["items"]["S2-extra000000"] = {"claim_id": "BGL|rag_on|b2|0",
                                                                      "packet_sha256": it["packet_sha256"],
                                                                      "position": 9, "panel": False}

    def key_identity(f):
        f["keys"][("A", "stage1")]["rater"] = "C"

    def dup_json_key(f):
        k = f["keys"][("B", "stage1")]
        first = next(iter(k["items"]))
        txt = json.dumps(k)
        frag = json.dumps({first: k["items"][first]})[1:-1]
        f["keys"][("B", "stage1")] = txt.replace('"items": {', '"items": {' + frag + ", ", 1)
    for name, mut, why in (("a panel view missing in both raters", drop_panel_both, "expected views missing"),
                           ("all Stage-2 releases absent", all_s2_absent, "no stage-2 key"),
                           ("a duplicated JSONL item row", dup_row, "duplicate item rows"),
                           ("duplicated sample claim IDs", dup_sample, "duplicate claim IDs"),
                           ("an extra non-panel Stage-2 view", nonpanel_extra, "unexpected views"),
                           ("a key whose rater identity differs from its file", key_identity, "identity"),
                           ("a key file with a duplicated JSON key", dup_json_key, "duplicate JSON keys")):
        a2, s2 = make_v1(T / f"g1_{name[:12].replace(' ', '_')}", mut)
        check(f"G1: rejects {name}", raises(SystemExit, src.load_original_views, a2, s2, reason=why))

    # ================= G2: F historical audit and eligibility =================
    ctx = setup_stage1(T / "g2", disagree=("HDFS|rag_on|h2|1", "HDFS|rag_on|h1|1", "HDFS|rag_on|h3|1",
                                           "HDFS|rag_on|h4|1"))
    con, root = ctx["con"], ctx["root"]
    check("G2: Stage-2 F eligibility refused before the Stage-1 set is frozen",
          raises(SystemExit, st.f_stage2_eligibility, con, ["HDFS|rag_on|h2|1"], Clock.t, reason="freeze"))
    quiet(bd.adjudication_release, root, con, 1, GUIDE)
    s1, b1, _ = st.current_set(con, 1)
    # Stage 2: D/E disagree on h1..h4 again; plus non-overlap claim? all panel claims are overlap here except none.
    for r in cfg.RATERS:
        at = max(max(st.ls.stage1_review_times(con, r, c)) for c in b1["disagreements"]) + timedelta(hours=24)
        k2, _ = quiet(bd.stage2_v2, root, ctx["views"], ctx["ss"], GUIDE, r, con, at=at)
        Clock.t = max(Clock.t, at)
        b2 = root / f"rater_bundles/rater_{r}/v2_stage2_r1"
        answer_all(b2, r, lambda it, r=r: "unsupported" if r == "E" else "supported")
        quiet(st.import_return_v2, con, k2, b2 / "results")
        quiet(st.lock_stage2_v2, con, r, [v["claim_id"] for v in ctx["views"] if v["stage"] == 2])
    quiet(st.freeze_v2, con, 2, bd.bundle_items_v2(root, "D", 2))
    s2, b2_, _ = st.current_set(con, 2)
    T0 = Clock.t + timedelta(days=1)
    c_nofinal, c_future, c_ok, c_revisit = ("HDFS|rag_on|h1|1", "HDFS|rag_on|h2|1", "HDFS|rag_on|h3|1",
                                            "HDFS|rag_on|h4|1")

    def ins(kind, set_id, cid, t, stage, adj="F"):
        iid = f"x-{cid}"
        if kind in ("display", "reveal"):
            con.execute("INSERT INTO adj_events VALUES (?,?,?,?,?,?,?)",
                        (set_id, adj, kind, cid, iid, t.isoformat(), f"{set_id}{kind}{cid}{t.isoformat()}"))
        elif kind == "blind":
            con.execute("INSERT INTO adj_blind VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (set_id, stage, adj, cid, iid, 1 + con.execute("SELECT COUNT(*) FROM adj_blind WHERE set_id=? "
                                                                       "AND claim_id=?", (set_id, cid)).fetchone()[0],
                         "supported", "r", "n", t.isoformat(), f"b{set_id}{cid}{t}"))
        else:
            con.execute("INSERT INTO adjudication_v2 VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (set_id, stage, adj, cid, iid, 1 + con.execute("SELECT COUNT(*) FROM adjudication_v2 WHERE "
                                                                       "set_id=? AND claim_id=?",
                                                                       (set_id, cid)).fetchone()[0],
                         "supported", "n", t.isoformat(), t.isoformat()))
    # overlap claims are those in both sets: h1..h4 (b1 disagreements are h1..h4 and b1)
    ins("display", s1, c_nofinal, T0, 1)
    ins("blind", s1, c_nofinal, T0 + timedelta(minutes=1), 1)
    ins("display", s1, c_future, T0, 1)
    ins("final", s1, c_future, T0 + timedelta(hours=40), 1)
    ins("display", s1, c_ok, T0, 1)
    ins("final", s1, c_ok, T0 + timedelta(minutes=5), 1)
    ins("display", s1, c_revisit, T0, 1)
    ins("final", s1, c_revisit, T0 + timedelta(minutes=5), 1)
    e = st.f_stage2_eligibility(con, [c_ok, c_future, c_nofinal, "HDFS|rag_on|zz|1"],
                                T0 + timedelta(minutes=5, hours=24))
    e_short = st.f_stage2_eligibility(con, [c_ok], T0 + timedelta(minutes=5, hours=23, seconds=3599))
    check("G2: eligibility at exactly 24 h after the latest Stage-1 record (final included) is eligible; "
          "23h59m59s is not", c_ok in e and c_ok not in e_short)
    check("G2: eligibility needs a Stage-1 final at or before the release time (absent or future final -> withheld)",
          c_nofinal not in e and c_future not in e)
    check("G2: a non-overlapping Stage-2 claim is eligible at once without any F Stage-1 final",
          e.get("HDFS|rag_on|zz|1", "missing") is None)
    t_ok = T0 + timedelta(minutes=5, hours=24)
    ins("display", s2, c_ok, t_ok, 2)
    ins("display", s2, c_nofinal, T0 + timedelta(hours=30), 2)
    ins("display", s2, c_future, T0 + timedelta(hours=30), 2)
    ins("display", s2, c_revisit, T0 + timedelta(hours=25), 2)
    ins("display", s1, c_revisit, T0 + timedelta(hours=30), 1)      # later Stage-1 revisit
    con.execute("INSERT INTO adj_events VALUES (?,?,?,?,?,?,?)", (s2, "F", "display", "BGL|rag_on|b1|2", "x",
                                                                  (T0 + timedelta(hours=1)).isoformat(), "nonov"))
    aud = st.f_audit(con)
    why = {(c, r) for c, _, _, r in aud["violations"]}
    check("G2: absent Stage-1 final is a violation",
          (c_nofinal, "no F Stage-1 final decision at or before this record") in why)
    check("G2: a final decision recorded after the Stage-2 record is a violation (no future records used)",
          (c_future, "no F Stage-1 final decision at or before this record") in why)
    check("G2: exactly 24 h after the latest Stage-1 record is compliant", not any(c == c_ok for c, _ in why))
    check("G2: a later Stage-1 revisit does not turn an earlier compliant Stage-2 display into a violation; it is "
          "reported as a revisit", not any(c == c_revisit for c, _ in why) and
          any(c == c_revisit for c, _, _ in aud["revisits"]))
    check("G2: a claim F has only in Stage 2 (non-overlap) is never flagged",
          not any(c == "BGL|rag_on|b1|2" for c, _ in why))
    con.execute("DELETE FROM adj_events WHERE set_id=? AND claim_id=?", (s1, c_nofinal))
    con.execute("DELETE FROM adj_blind WHERE set_id=? AND claim_id=?", (s1, c_nofinal))
    aud = st.f_audit(con)
    check("G2: an overlapping claim without any Stage-1 timing record is reported",
          any(c == c_nofinal and "timing" in r for c, _, _, r in aud["violations"]))
    ins("blind", s2, c_ok, t_ok + timedelta(minutes=1), 2, adj="C")
    check("G2: a record of another adjudicator inside the v2 set is an identity violation",
          any("identity" in r for *_, r in st.f_audit(con)["violations"]))
    rows_before = sum(con.execute(f"SELECT COUNT(*) FROM {x}").fetchone()[0]
                      for x in ("adj_events", "adj_blind", "adjudication_v2"))
    st.f_audit(con)
    check("G2: the audit preserves every record (read-only)", rows_before == sum(
        con.execute(f"SELECT COUNT(*) FROM {x}").fetchone()[0] for x in ("adj_events", "adj_blind", "adjudication_v2")))

    # empty Stage-1 set
    ctxe = setup_stage1(T / "g2empty", disagree=())
    quiet(bd.adjudication_release, ctxe["root"], ctxe["con"], 1, GUIDE)
    s1e, b1e, _ = st.current_set(ctxe["con"], 1)
    check("G2: an EMPTY Stage-1 set is frozen; then every Stage-2 claim is non-overlapping and eligible at once",
          s1e is not None and b1e["disagreements"] == {} and
          st.f_stage2_eligibility(ctxe["con"], ["HDFS|rag_on|h2|1"], Clock.t) == {"HDFS|rag_on|h2|1": None})

    # ================= G3: resumable partial releases =================
    for at_call, label in ((2, "after the plan only"), (6, "after items.jsonl, before the key"),
                           (8, "at the key (all bundle files written)")):
        c3 = setup_stage1(T / f"g3_{at_call}")
        con3, root3 = c3["con"], c3["root"]
        s2c = sorted(v["claim_id"] for v in c3["views"] if v["stage"] == 2)
        late_pair = s2c[:2]
        Clock.t += timedelta(hours=10)
        rD = c3["raters"]["D"]
        for cid in late_pair:
            quiet(rD.show, next(i for i, x in c3["keys"]["D"]["items"].items() if x["claim_id"] == cid))
        quiet(st.import_return_v2, con3, c3["keys"]["D"], root3 / "rater_bundles/rater_D/v2_stage1/results")
        tm = {c: max(st.ls.stage1_review_times(con3, "D", c)) for c in s2c}
        atA = max(tm[c] for c in s2c if c not in late_pair) + timedelta(hours=24)
        orig, w = crashing_write_once(at_call)
        bd.write_once = w
        try:
            bd.stage2_v2(root3, c3["views"], c3["ss"], GUIDE, "D", con3, at=atA)
            crashed = False
        except Crash:
            crashed = True
        finally:
            bd.write_once = orig
        pp = bd.plan_path(root3, "D", "v2_stage2_r1")
        plan_sha = sha(pp) if pp.exists() else None
        atB = max(tm[c] for c in late_pair) + timedelta(hours=24)       # now ALL four are eligible
        k1, out = quiet(bd.stage2_v2, root3, c3["views"], c3["ss"], GUIDE, "D", con3, at=atB)
        plan = json.loads(pp.read_text())
        bdir = root3 / plan["bundle_dir"]
        same = all(sha(bdir / rp) == h for rp, h in plan["files"].items())
        k2, _ = quiet(bd.stage2_v2, root3, c3["views"], c3["ss"], GUIDE, "D", con3, at=atB)
        k3, _ = quiet(bd.stage2_v2, root3, c3["views"], c3["ss"], GUIDE, "D", con3, at=atB + timedelta(days=1))
        c_r1 = [v["claim_id"] for v in k1["items"].values()]
        c_r2 = [v["claim_id"] for v in k2["items"].values()]
        check(f"G3 D/E crash {label}: resume completes the SAME pending release (plan unchanged, identical files, "
              "no newly eligible item added)",
              crashed and "[RESUME]" in out and sha(pp) == plan_sha and same and sorted(c_r1) ==
              sorted(c for c in s2c if c not in late_pair) and plan["claims"] == [v["claim_id"] for v in
                                                                                   sorted(k1["items"].values(),
                                                                                          key=lambda x: x["position"])])
        check(f"G3 D/E crash {label}: newly eligible items go to the next release; no omission or duplicate",
              sorted(c_r2) == sorted(late_pair) and not set(c_r1) & set(c_r2) and k3 is None and
              not bd.check_release(root3, con3, pp, atB) and
              not bd.check_release(root3, con3, bd.plan_path(root3, "D", "v2_stage2_r2"), atB))

    # revisit after the plan invalidates a pending item: stop, ship nothing
    c4 = setup_stage1(T / "g3_revisit")
    con4, root4 = c4["con"], c4["root"]
    s2c = sorted(v["claim_id"] for v in c4["views"] if v["stage"] == 2)
    at4 = max(max(st.ls.stage1_review_times(con4, "D", c)) for c in s2c) + timedelta(hours=24)
    orig, w = crashing_write_once(8)
    bd.write_once = w
    try:
        bd.stage2_v2(root4, c4["views"], c4["ss"], GUIDE, "D", con4, at=at4)
    except Crash:
        pass
    finally:
        bd.write_once = orig
    Clock.t = at4 + timedelta(minutes=1)
    quiet(c4["raters"]["D"].show, next(i for i, x in c4["keys"]["D"]["items"].items() if x["claim_id"] == s2c[0]))
    quiet(st.import_return_v2, con4, c4["keys"]["D"], root4 / "rater_bundles/rater_D/v2_stage1/results")
    pp4 = bd.plan_path(root4, "D", "v2_stage2_r1")
    check("G3: a Stage-1 revisit after planning makes the pending release stop; plan kept, key never written",
          raises(SystemExit, bd.stage2_v2, root4, c4["views"], c4["ss"], GUIDE, "D", con4,
                 at=Clock.t + timedelta(hours=1), reason="cannot be completed") and pp4.exists() and
          not (root4 / json.loads(pp4.read_text())["key_path"]).exists())
    check("G3: pre-delivery check reports the incomplete release and the ineligible item",
          len(bd.check_release(root4, con4, pp4, Clock.t + timedelta(hours=1))) >= 2)

    # F release crash and resume (Stage 1)
    c5 = setup_stage1(T / "g3_f", disagree=("HDFS|rag_on|h2|1", "BGL|rag_on|b1|2", "HDFS|rag_on|h3|1"))
    orig, w = crashing_write_once(6)
    bd.write_once = w
    try:
        bd.adjudication_release(c5["root"], c5["con"], 1, GUIDE)
    except Crash:
        pass
    finally:
        bd.write_once = orig
    s1f, _, _ = st.current_set(c5["con"], 1)
    ppf = bd.plan_path(c5["root"], "F", f"{s1f}_adj_r1")
    shaf = sha(ppf)
    (d5, _), out5 = quiet(bd.adjudication_release, c5["root"], c5["con"], 1, GUIDE)
    again, _ = quiet(bd.adjudication_release, c5["root"], c5["con"], 1, GUIDE)
    check("G3 F: an interrupted F release resumes with identical membership/files; no second release",
          "[RESUME]" in out5 and sha(ppf) == shaf and again[0] is None and
          len(json.loads(ppf.read_text())["members"]) == 3 and not bd.check_release(c5["root"], c5["con"], ppf))

    # ================= G4: F return provenance and sequence =================
    con5, root5 = c5["con"], c5["root"]
    a, _ = quiet(av.Adjudicator, d5, expected_adjudicator="F")
    for it in a.items:
        tk = quiet(a.show, it["item_id"])[0]
        quiet(a.save_blind, tk, "unable_to_assess", "F blind", "F lines")
        quiet(a.reveal, tk)
        quiet(a.decide, tk, "unsupported", "F final")
    resf = av.result_file("F", s1f, "adj_r1")

    def counts(c):
        return [c.execute(f"SELECT COUNT(*) FROM {x}").fetchone()[0] for x in ("adj_events", "adj_blind",
                                                                              "adjudication_v2")]
    n0 = counts(con5)

    def forged_return(name, mutate_recs=None, mutate_bundle=None):
        dd = T / f"g4_{name}"
        shutil.copytree(d5, dd)
        if mutate_bundle:
            mutate_bundle(dd)
        if mutate_recs:
            p = dd / "results" / resf
            recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
            recs = mutate_recs(recs)
            for r in recs:
                r["rec_sha256"] = rr._sha({k: v for k, v in r.items() if k != "rec_sha256"})
            p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
        return dd

    def tamper_items(dd):
        rows = [json.loads(x) for x in (dd / "data/items.jsonl").read_text(encoding="utf-8").splitlines()]
        rows[0]["evidence"] += " (edited)"
        rows[0]["packet_sha256"] = hashlib.sha256(rows[0]["evidence"].encode()).hexdigest()
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
        (dd / "data/items.jsonl").write_bytes(data)
        meta = json.loads((dd / "bundle.json").read_text())
        meta["items_sha256"] = hashlib.sha256(data).hexdigest()
        (dd / "bundle.json").write_text(json.dumps(meta, indent=1))

    def resign_packets(rs):
        rows = {json.loads(x)["item_id"]: json.loads(x) for x in
                (T / "g4_tampered_items/data/items.jsonl").read_text(encoding="utf-8").splitlines()}
        return [dict(r, packet_sha256=rows[r["item_id"]]["packet_sha256"]) for r in rs]
    dd = forged_return("tampered_items", mutate_bundle=tamper_items, mutate_recs=resign_packets)
    check("G4: re-signed tampered item/packet declarations are rejected (plan/view-map provenance)",
          raises(SystemExit, st.import_adjudication_return_v2, con5, dd, root5, reason="differs from the release plan")
          and counts(con5) == n0)
    dd = forged_return("packet_decl", mutate_recs=lambda rs: [dict(r, packet_sha256="0" * 64) if r["type"] == "blind"
                                                              else r for r in rs])
    check("G4: a return declaring another packet hash is rejected",
          raises(SystemExit, st.import_adjudication_return_v2, con5, dd, root5, reason="packet hash differs"))
    first_item = a.items[0]["item_id"]
    dd = forged_return("no_display", mutate_recs=lambda rs: [r for r in rs if not (r["type"] == "display" and
                                                                                   r["item_id"] == first_item)])
    check("G4: a blind answer without a preceding display is rejected",
          raises(SystemExit, st.import_adjudication_return_v2, con5, dd, root5, reason="without a preceding display"))

    def swap_times(rs):
        i = next(k for k, r in enumerate(rs) if r["type"] == "final")
        rs[i]["decided_at"] = "2000-01-01T00:00:00+08:00"
        return rs
    dd = forged_return("chrono", mutate_recs=swap_times)
    check("G4: impossible chronology (a record earlier than its predecessor) is rejected",
          raises(SystemExit, st.import_adjudication_return_v2, con5, dd, root5, reason="chronology"))

    def wrong_key(dd):
        meta = json.loads((dd / "bundle.json").read_text())
        meta["stage"] = 2
        (dd / "bundle.json").write_text(json.dumps(meta, indent=1))
    dd = forged_return("wrong_key", mutate_bundle=wrong_key)
    check("G4: a bundle whose identity differs from its key/plan is rejected",
          raises(SystemExit, st.import_adjudication_return_v2, con5, dd, root5, reason="identity differs"))
    cp = T / "g4_copy.sqlite"
    ccp = sqlite3.connect(cp)
    con5.backup(ccp)
    body = json.loads(ccp.execute("SELECT basis_json FROM adj_sets_v2 WHERE stage=1").fetchone()[0])
    k0 = next(iter(body["disagreements"]))
    body["disagreements"][k0]["D"]["label"] = "unable_to_assess"
    js = json.dumps(body, sort_keys=True)
    ccp.execute("UPDATE adj_sets_v2 SET basis_json=?, basis_sha256=? WHERE stage=1",
                (js, hashlib.sha256(js.encode()).hexdigest()))
    ccp.commit()
    ccp.row_factory = sqlite3.Row
    check("G4: a set whose basis differs from the current locked snapshots (wrong basis) is rejected",
          raises(SystemExit, st.import_adjudication_return_v2, ccp, d5, root5, reason="stale"))
    ccp.execute("UPDATE adj_sets_v2 SET basis_sha256='0' WHERE stage=1")
    ccp.commit()
    check("G4/G5: a tampered stored basis hash is rejected",
          raises(SystemExit, st.current_set, ccp, 1, reason="stored basis hash"))
    ccp.close()
    n_new, _ = quiet(st.import_adjudication_return_v2, con5, d5, root5)
    n_again, _ = quiet(st.import_adjudication_return_v2, con5, d5, root5)
    dd = forged_return("conflict", mutate_recs=lambda rs: [dict(r, label="supported") if r["type"] == "final" else r
                                                           for r in rs])
    check("G4: valid return imported; re-import is idempotent; a conflicting return is rejected with no write",
          n_new > 0 and n_again == 0 and
          raises(SystemExit, st.import_adjudication_return_v2, con5, dd, root5, reason="conflicts") and
          counts(con5) == [x + y for x, y in zip(n0, [len([r for r in a.log.records if r["type"] in ("display",
                                                                                                       "reveal")]),
                                                      3, 3])])

    # ================= G5: basis-bound majority and reference =================
    s1c = [v["claim_id"] for v in c5["views"] if v["stage"] == 1]
    mv = st.majority_v2(con5, 1, s1c)
    ref, rs = st.reference_v2(con5, 1, s1c)
    check("G5: D/E agreement decides; disagreement with F blind U -> three-way split stays None (majority); "
          "F final used in the primary reference",
          mv["HDFS|rag_on|h1|1"] == "supported" and mv["HDFS|rag_on|h2|1"] is None and
          ref["HDFS|rag_on|h2|1"] == "unsupported" and rs["final"])
    cpy = T / "g5.sqlite"
    c6 = sqlite3.connect(cpy)
    con5.backup(c6)
    c6.execute("INSERT INTO adj_blind VALUES (?,?,?,?,?,?,?,?,?,?,?)",
               (s1f, 1, "C", "BGL|rag_on|b1|2", "x", 9, "supported", "r", "n", "2026-01-01T00:00:00+08:00", "zz1"))
    c6.execute("INSERT INTO adj_blind VALUES (?,?,?,?,?,?,?,?,?,?,?)",
               (s1f, 2, "F", "BGL|rag_on|b1|2", "x", 10, "supported", "r", "n", "2026-01-01T00:00:00+08:00", "zz2"))
    c6.execute("DELETE FROM adj_blind WHERE claim_id='HDFS|rag_on|h3|1' AND adjudicator='F' AND stage=1")
    c6.commit()
    c6.row_factory = sqlite3.Row
    mv6 = st.majority_v2(c6, 1, s1c)
    check("G5: blind labels of another adjudicator or stage are ignored; a missing blind label leaves a "
          "disagreement unresolved", mv6["BGL|rag_on|b1|2"] is None and mv6["HDFS|rag_on|h3|1"] is None)
    c6.execute("UPDATE labels SET label='unable_to_assess' WHERE claim_id='BGL|rag_on|b2|0'")
    c6.commit()
    check("G5: later live label edits cannot change the locked-snapshot-based majority",
          st.majority_v2(c6, 1, s1c)["BGL|rag_on|b2|0"] == "supported")
    body = json.loads(c6.execute("SELECT basis_json FROM adj_sets_v2 WHERE stage=1").fetchone()[0])
    body["snapshot_sha256"]["D"] = "0" * 64
    js = json.dumps(body, sort_keys=True)
    c6.execute("UPDATE adj_sets_v2 SET basis_json=?, basis_sha256=? WHERE stage=1",
               (js, hashlib.sha256(js.encode()).hexdigest()))
    c6.commit()
    check("G5: a stale basis stops both majority and reference instead of mixing current D/E with old F labels",
          raises(SystemExit, st.majority_v2, c6, 1, s1c, reason="stale") and
          raises(SystemExit, st.reference_v2, c6, 1, s1c, reason="stale"))
    c6.close()
    cU = setup_stage1(T / "g5u", disagree=(), both_u=("BGL|rag_on|b2|0",))
    conU = cU["con"]
    refU, stU = st.reference_v2(conU, 1, s1c)
    check("G5: D and E both unable_to_assess -> reference and majority stay U (not forced to a binary label)",
          refU["BGL|rag_on|b2|0"] == "unable_to_assess" and st.majority_v2(conU, 1, s1c)["BGL|rag_on|b2|0"] ==
          "unable_to_assess" and stU["n_unable_to_assess"] == 1)
    check("G5: with no disagreements and no set, references are D/E agreements and majority equals them",
          st.majority_v2(conU, 1, s1c) == refU)

    # ================= guide =================
    plan_txt = (cfg.REPO / "thesis/revision_notes/round2_R3_judge_validation_action_plan_20261116.md").read_text(
        encoding="utf-8")
    s32 = plan_txt[plan_txt.index("### 32.3 Guide decisions"):plan_txt.index("### 32.4 Required code changes")]
    r3, r5 = re.findall(r"```text\n(.*?)```", s32, flags=re.S)
    draft = cfg.GUIDE_DRAFT.read_text(encoding="utf-8")
    check("guide: R3 and R5 are the EXACT Section 32.3 texts and appear verbatim in the rendering",
          gd.SECTION4_INTRO == r3 and gd.SECTION5 == r5 and r3 + "\n### Example 1" in GUIDE and GUIDE.endswith(r5))
    s2d = gd._between(draft, "## 2. Evidence views", "## 3. Operational rules")
    s2r = gd._between(GUIDE, "## 2. Evidence views", "## 3. Operational rules")
    check("guide: Section 2 differs from the draft only by the R2 operation",
          s2d.replace("Stage1 uses complete cited evidence (HS / JS-cited-v4). Stage2, where assigned, adds separately "
                      "marked summaries\nthat were available during generation but not cited (HA-gen / JA-gen-v4).",
                      "Stage 1 uses complete cited evidence. Stage 2, where assigned, adds separately marked "
                      "summaries\nthat were available during generation but not cited.") == s2r)
    blocks = re.findall(r"```text\n.*?```", draft, flags=re.S) + [ln for ln in draft.splitlines() if ln.startswith("> ")]
    check("guide: Sections 1 and 3, all excerpt blocks and teaching-claim lines byte-identical",
          gd._between(draft, "## 1. Task", "## 2. Evidence") in GUIDE and
          gd._between(draft, "## 3. Operational rules", "## 4. Matched") in GUIDE and all(b in GUIDE for b in blocks))
    check("guide: render version 2; new hash differs from the earlier proposal; confirmed hash = render-2 (34.3)",
          gd.RENDER_VERSION.endswith("render-2") and
          cfg.GUIDE_RENDER_CONFIRMED_SHA256 == hashlib.sha256(GUIDE.encode()).hexdigest() and
          hashlib.sha256(GUIDE.encode()).hexdigest() != sha(cfg.REPO / "thesis/revision_notes/"
                                                              "round2_annotation_guide_v2_rater_PROPOSED_20261120.md"))
    raters_par = GUIDE[GUIDE.index("For the two independent raters"):GUIDE.index("If you are the adjudicator")]
    adj_par = GUIDE[GUIDE.index("If you are the adjudicator"):]
    check("guide: the completion-and-lock rule is stated for the two raters only; F's non-overlapping items need "
          "no repeat interval", "locked" in raters_par and "locked" not in adj_par and
          "did not adjudicate in Stage 1 does not require this repeat-item interval" in adj_par)

after = {str(p): sha(p) for p in PROTECTED}
check("protected: version-1 files, real keys/store/sample, guide draft and recorded proposal unchanged", before == after)
check("protected: no real version-2 folder created", cfg.V2_ROOT.exists() == v2_existed)
print(f"[{'OK' if not failures else 'FAIL'}] {n_checks - failures}/{n_checks} checks passed")
sys.exit(1 if failures else 0)
