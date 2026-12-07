"""
Synthetic tests for plan 34.5 (L1: failed CLI checks exit nonzero; confirmed-guide configuration states) and the
targeted later-stage extensions of 34.2 (F Stage-2 pending resume with newly eligible claims; F pending release
invalidated by a revisit; F pending release stopped by a changed basis; D/E pending resume stopped by a snapshot
mismatch; duplicated F item-row import). Scratch folders and mocks only; no real v2 store or root is opened.

Usage:
  ~/miniforge3/envs/llm/bin/python pipelines/r2_judge_validation/v2/test_v2_l1_later.py
"""

import hashlib
import io
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import types
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundles_v2 as bd  # noqa: E402
import config_v2 as cfg  # noqa: E402
import guide_v2 as gd  # noqa: E402
import prepare_v2 as pv  # noqa: E402
import sources_v2 as src  # noqa: E402
import store_v2 as st  # noqa: E402
import round2_rater as rr  # noqa: E402
import round2_adjudicator_v2 as av  # noqa: E402

failures, n_checks = 0, 0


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


def run_main(argv):
    """Run prepare_v2.main in-process; return (exit_code, output)."""
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            pv.main(argv)
        return 0, buf.getvalue()
    except SystemExit as e:
        return (e.code if isinstance(e.code, int) else 1), buf.getvalue() + str(e.code if e.code != 1 else "")


PROTECTED = [cfg.V1_STORE, cfg.V1_SAMPLE, cfg.GUIDE_DRAFT, cfg.ANALYSIS_SPEC,
             cfg.REPO / "thesis/revision_notes/round2_v2_analysis_spec_PROPOSED_20261120.md",
             cfg.REPO / "thesis/revision_notes/round2_annotation_guide_v2_rater_PROPOSED_20261120_r2.md",
             cfg.PKG / "label_store.py", cfg.PKG / "analyze_human.py", cfg.V1_RATER_HELPER]
PROTECTED += sorted((cfg.V1_ANN / "keys").glob("*.json"))
before = {str(p): sha(p) for p in PROTECTED}
v2_existed = cfg.V2_ROOT.exists()


class Clock:
    t = datetime.now().astimezone().replace(microsecond=0) - timedelta(days=30)


def _tick():
    Clock.t += timedelta(minutes=1)
    return Clock.t.isoformat(timespec="seconds")


rr._now = _tick
st.ls.now = lambda: Clock.t.isoformat(timespec="seconds")
GUIDE = pv.confirmed_guide()


# ---------------------------------------------------------------------------------------------------------------
def make_v1(t):
    claims = []
    for s, typ in (("h1", "observation"), ("h2", "pattern_match"), ("h3", "contrast"), ("h4", "contrast")):
        claims.append({"claim_id": f"HDFS|rag_on|{s}|1", "dataset": "HDFS", "condition": "rag_on", "session_id": s,
                       "type": typ, "stratum": f"HDFS/rag_on/{typ}", "panel_stage2": True})
        claims.append({"claim_id": f"HDFS|c6_no_structural|{s}|1", "dataset": "HDFS",
                       "condition": "c6_no_structural", "session_id": s, "type": typ,
                       "stratum": f"HDFS/rag_on/{typ} -> C6", "panel_stage2": False})
    for cid in ("BGL|rag_on|b1|2", "BGL|rag_on|b2|0"):
        ds, cond, s, _ = cid.split("|")
        claims.append({"claim_id": cid, "dataset": ds, "condition": cond, "session_id": s, "type": "contrast",
                       "stratum": f"{ds}/{cond}/contrast", "panel_stage2": False})
    ann = t / "v1ann"
    t.mkdir(parents=True, exist_ok=True)
    (t / "sample.json").write_text(json.dumps({"claims": claims}), encoding="utf-8")
    for stage, rel in ((1, "stage1"), (2, "stage2_r1")):
        sel = [c for c in claims if stage == 1 or c["panel_stage2"]]
        for r in ("A", "B"):
            items, keyitems = [], {}
            for n, c in enumerate(sel):
                cid = c["claim_id"]
                e = f"E0-L1: {cid} stage {stage} <x> &"
                iid = f"S{stage}-" + hashlib.sha256(f"{cid}|{stage}".encode()).hexdigest()[:12]
                items.append({"item_id": iid, "claim": f"Claim {cid.split('|')[2]} {c['type']}", "evidence": e,
                              "packet_sha256": hashlib.sha256(e.encode()).hexdigest()})
                keyitems[iid] = {"claim_id": cid, "packet_sha256": items[-1]["packet_sha256"], "position": n,
                                 "panel": stage == 2}
            d = ann / "rater_bundles" / f"rater_{r}" / rel / "data"
            d.mkdir(parents=True, exist_ok=True)
            (d / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
            (ann / "keys").mkdir(exist_ok=True)
            (ann / "keys" / f"key_rater_{r}_{rel}.json").write_text(
                json.dumps({"rater": r, "stage": stage, "release": rel, "items": keyitems}), encoding="utf-8")
    return ann, t / "sample.json"


def answer_all(bundle, code, label_of):
    r, _ = quiet(rr.Rater, bundle, expected_rater=code)
    for it in r.items:
        tok, _ = quiet(r.show, it["item_id"])
        quiet(r.save, tok, label_of(it), f"{code} reason", f"{code} notes")
    return r


def setup(t, s1_dis, s2_dis=None, f_stage1=True):
    """D/E Stage 1 (and optionally Stage 2) locked; F Stage-1 adjudication done and imported if f_stage1."""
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
        raters[r] = answer_all(b, r, lambda it, r=r: "unsupported" if r == "E" and vmap[it["item_id"]]["claim_id"]
                               in s1_dis else "supported")
        quiet(st.import_return_v2, con, keys[r], b / "results")
        quiet(st.lock_stage1_v2, con, r, keys[r])
    ctx = {"root": root, "con": con, "views": views, "ss": prov["sample_sha256"], "keys": keys, "vmap": vmap,
           "raters": raters}
    if f_stage1:
        (d1, s1), _ = quiet(bd.adjudication_release, root, con, 1, GUIDE)
        a, _ = quiet(av.Adjudicator, d1, expected_adjudicator="F")
        for it in a.items:
            tk = quiet(a.show, it["item_id"])[0]
            quiet(a.save_blind, tk, "supported", "F blind", "F lines")
            quiet(a.reveal, tk)
            quiet(a.decide, tk, "supported", "F final")
        quiet(st.import_adjudication_return_v2, con, d1, root)
        ctx.update(adj1=d1, set1=s1, adj1_helper=a)
    if s2_dis is not None:
        s2c = [v["claim_id"] for v in views if v["stage"] == 2]
        for r in cfg.RATERS:
            at = max(max(st.ls.stage1_review_times(con, r, c)) for c in s2c) + timedelta(hours=24)
            k2, _ = quiet(bd.stage2_v2, root, views, prov["sample_sha256"], GUIDE, r, con, at=at)
            Clock.t = max(Clock.t, at)
            b2 = root / f"rater_bundles/rater_{r}/v2_stage2_r1"
            answer_all(b2, r, lambda it, r=r: "unsupported" if r == "E" and vmap[it["item_id"]]["claim_id"]
                       in s2_dis else "supported")
            quiet(st.import_return_v2, con, k2, b2 / "results")
            quiet(st.lock_stage2_v2, con, r, s2c)
    return ctx


class Crash(Exception):
    pass


def crash_at(n, f, *a, **k):
    orig = bd.write_once
    c = {"n": 0}

    def w(path, data):
        c["n"] += 1
        if c["n"] == n:
            raise Crash()
        return orig(path, data)
    bd.write_once = w
    try:
        f(*a, **k)
        return False
    except Crash:
        return True
    finally:
        bd.write_once = orig


with tempfile.TemporaryDirectory() as tmp:
    T = Path(tmp)

    # ================= L1: CLI exit status =================
    stub = types.ModuleType("build_run_manifests")
    stub.claim_texts = lambda: {}
    sys.modules["build_run_manifests"] = stub
    fake_prov = {"n_views": 440, "n_stage1": 350, "n_stage2": 90, "sample_sha256": "0" * 64, "files": {}}
    orig = (pv.src.load_original_views, pv.src.cross_check_recon, pv.views, pv.st.connect_v2, pv.bd.check_release,
            cfg.V2_ROOT)
    try:
        pv.src.load_original_views = lambda *a, **k: ([{"claim_id": f"c{i}"} for i in range(350)], fake_prov)
        pv.src.cross_check_recon = lambda *a, **k: []
        code_ok, out_ok = run_main(["verify-sources", "--recon"])
        pv.src.cross_check_recon = lambda *a, **k: ["S1|x: evidence differs from packets_v4"]
        code_bad, out_bad = run_main(["verify-sources", "--recon"])
        check("L1: verify-sources --recon exits 0 when there are no reconstruction differences",
              code_ok == 0 and "[OK] cross-check" in out_ok)
        check("L1: verify-sources --recon exits nonzero on a reconstruction difference and keeps the diagnostic",
              code_bad == 1 and "[FAIL] cross-check" in out_bad and "evidence differs" in out_bad)
        cfg.V2_ROOT = T / "cli_root"
        pv.views = lambda: ([], "0" * 64)
        pv.st.connect_v2 = lambda *a, **k: None
        pv.bd.check_release = lambda *a, **k: []
        code_ok, out_ok = run_main(["check-release", "--plan", str(T / "p.json")])
        pv.bd.check_release = lambda *a, **k: ["private key missing or different: release incomplete"]
        code_bad, out_bad = run_main(["check-release", "--plan", str(T / "p.json")])
        check("L1: check-release exits 0 and reports deliverable when there is no problem",
              code_ok == 0 and "[OK] deliverable" in out_ok)
        check("L1: check-release exits nonzero on a release problem and keeps the diagnostic",
              code_bad == 1 and "[FAIL] not deliverable" in out_bad and "release incomplete" in out_bad)
        check("L1: the mocked CLI created no real or scratch store", not cfg.V2_ROOT.exists())
    finally:
        (pv.src.load_original_views, pv.src.cross_check_recon, pv.views, pv.st.connect_v2, pv.bd.check_release,
         cfg.V2_ROOT) = orig
        del sys.modules["build_run_manifests"]
    wrapper = T / "wrap.py"
    wrapper.write_text(
        "import sys\nsys.path.insert(0, %r)\nimport prepare_v2 as pv, config_v2 as cfg\n"
        "pv.views = lambda: ([], '0'*64)\npv.st.connect_v2 = lambda *a, **k: None\n"
        "pv.bd.check_release = lambda *a, **k: [sys.argv[1]] if sys.argv[1] != 'none' else []\n"
        "cfg.V2_ROOT = __import__('pathlib').Path(%r)\npv.main(['check-release', '--plan', 'x'])\n"
        % (str(HERE), str(T / "wrap_root")), encoding="utf-8")
    p_bad = subprocess.run([sys.executable, str(wrapper), "problem"], capture_output=True, text=True, timeout=60)
    p_ok = subprocess.run([sys.executable, str(wrapper), "none"], capture_output=True, text=True, timeout=60)
    check("L1: as a real process, a failed check-release has exit status 1 and a passed one 0",
          p_bad.returncode == 1 and "[FAIL]" in p_bad.stdout and p_ok.returncode == 0 and "[OK]" in p_ok.stdout)

    # ================= confirmed-guide configuration states =================
    old = cfg.GUIDE_RENDER_CONFIRMED_SHA256
    try:
        check("config: the production constant equals the confirmed render-2 hash and confirmed_guide() succeeds",
              old == "fcc01bacf122f5cdb3537998ce175c8b5f5bc6e2dc9590fdfb2cab01dfcbbb74" and
              hashlib.sha256(pv.confirmed_guide().encode()).hexdigest() == old)
        cfg.GUIDE_RENDER_CONFIRMED_SHA256 = None
        unset = raises(SystemExit, pv.confirmed_guide, reason="not confirmed")
        cfg.GUIDE_RENDER_CONFIRMED_SHA256 = "f" * 64
        mismatch = raises(SystemExit, pv.confirmed_guide, reason="not confirmed")
        check("config: unset or mismatched confirmed hash stops real commands (local patching)", unset and mismatch)
    finally:
        cfg.GUIDE_RENDER_CONFIRMED_SHA256 = old
    check("config: frozen analysis spec path, ID and hash pinned and verified",
          sha(cfg.ANALYSIS_SPEC) == cfg.ANALYSIS_SPEC_SHA256 and cfg.ANALYSIS_SPEC_ID in cfg.ANALYSIS_SPEC.read_text())

    # ================= 34.2 (1): F Stage-2 pending resume, clock advance, no new-item leak =================
    c1 = setup(T / "f2", s1_dis=("HDFS|rag_on|h2|1",), s2_dis=("HDFS|rag_on|h2|1", "HDFS|rag_on|h1|1"))
    con, root = c1["con"], c1["root"]
    f1_last = max(st.f_stage1_times(con, "HDFS|rag_on|h2|1"))
    early = f1_last + timedelta(hours=23)
    crashed = crash_at(8, bd.adjudication_release, root, con, 2, GUIDE, at=early)
    s2id = st.current_set(con, 2)[0]
    pp = bd.plan_path(root, "F", f"{s2id}_adj_r1")
    plan_sha = sha(pp)
    late = f1_last + timedelta(hours=25)
    (d_r1, _), out = quiet(bd.adjudication_release, root, con, 2, GUIDE, at=late)
    plan = json.loads(pp.read_text())
    k_r1 = json.loads((root / plan["key_path"]).read_text())
    check("34.2(1) F Stage-2: a crash leaves a pending release; after the clock advances the SAME release is "
          "completed (plan and files unchanged)",
          crashed and "[RESUME]" in out and sha(pp) == plan_sha and
          all(sha(d_r1 / rp) == h for rp, h in plan["files"].items()))
    check("34.2(1) F Stage-2: the newly eligible overlapping claim does not leak into the resumed release",
          [v["claim_id"] for v in k_r1["items"].values()] == ["HDFS|rag_on|h1|1"] and
          "HDFS|rag_on|h2|1 stage 2" not in (d_r1 / "data/items.jsonl").read_text())
    (d_r2, _), _ = quiet(bd.adjudication_release, root, con, 2, GUIDE, at=late)
    k_r2 = json.loads((root / f"keys/key_adjudicator_F_{s2id}_adj_r2.json").read_text())
    check("34.2(1) F Stage-2: the newly eligible claim forms the next release; no duplicate, no third release",
          [v["claim_id"] for v in k_r2["items"].values()] == ["HDFS|rag_on|h2|1"] and
          quiet(bd.adjudication_release, root, con, 2, GUIDE, at=late + timedelta(days=1))[0][0] is None)

    # ================= 34.2 (1b): F pending release invalidated by a revisit =================
    c2 = setup(T / "f2rev", s1_dis=("HDFS|rag_on|h2|1",), s2_dis=("HDFS|rag_on|h2|1",))
    con2, root2 = c2["con"], c2["root"]
    t_el = max(st.f_stage1_times(con2, "HDFS|rag_on|h2|1")) + timedelta(hours=24)
    crash_at(8, bd.adjudication_release, root2, con2, 2, GUIDE, at=t_el)
    s2b = st.current_set(con2, 2)[0]
    pp2 = bd.plan_path(root2, "F", f"{s2b}_adj_r1")
    Clock.t = max(Clock.t, t_el) + timedelta(minutes=1)
    a1 = c2["adj1_helper"]
    quiet(a1.show, a1.items[0]["item_id"])                 # F revisits the Stage-1 item after planning
    quiet(st.import_adjudication_return_v2, con2, c2["adj1"], root2)
    sha_before = sha(pp2)
    check("34.2(1b) F: a Stage-1 revisit after planning stops the pending Stage-2 release; plan kept, key not written",
          raises(SystemExit, bd.adjudication_release, root2, con2, 2, GUIDE, at=Clock.t + timedelta(hours=1),
                 reason="cannot be completed") and sha(pp2) == sha_before and
          not (root2 / json.loads(pp2.read_text())["key_path"]).exists())
    check("34.2(1b) F: the revisit is reported by the audit-independent pre-delivery check",
          any("no longer eligible" in p for p in bd.check_release(root2, con2, pp2, Clock.t + timedelta(hours=1))))

    # ================= 34.2 (1c): F PENDING release stopped by a changed basis =================
    c5 = setup(T / "f2basis", s1_dis=("HDFS|rag_on|h2|1",), s2_dis=("HDFS|rag_on|h1|1",))
    con5, root5 = c5["con"], c5["root"]
    crashed5 = crash_at(8, bd.adjudication_release, root5, con5, 2, GUIDE, at=Clock.t)
    s25 = st.current_set(con5, 2)[0]
    pp5 = bd.plan_path(root5, "F", f"{s25}_adj_r1")
    cp = T / "f2basis.sqlite"
    cc = sqlite3.connect(cp)
    con5.backup(cc)
    body = json.loads(cc.execute("SELECT basis_json FROM adj_sets_v2 WHERE stage=2").fetchone()[0])
    body["snapshot_sha256"]["E"] = "0" * 64
    js = json.dumps(body, sort_keys=True)
    cc.execute("UPDATE adj_sets_v2 SET basis_json=?, basis_sha256=? WHERE stage=2",
               (js, hashlib.sha256(js.encode()).hexdigest()))
    cc.commit()
    cc.row_factory = sqlite3.Row
    s5 = sha(pp5)
    check("34.2(1c) F: a PENDING Stage-2 release is not completed after a basis change; plan kept, key not written, "
          "pre-delivery check fails",
          crashed5 and raises(SystemExit, bd.adjudication_release, root5, cc, 2, GUIDE, at=Clock.t) and
          sha(pp5) == s5 and not (root5 / json.loads(pp5.read_text())["key_path"]).exists() and
          raises(SystemExit, bd.check_release, root5, cc, pp5, Clock.t))
    cc.close()
    _, out5 = quiet(bd.adjudication_release, root5, con5, 2, GUIDE, at=Clock.t)
    check("34.2(1c) F: with the unchanged basis the same pending release resumes normally",
          "[RESUME]" in out5 and not bd.check_release(root5, con5, pp5, Clock.t))

    # ================= 34.2 (2): D/E pending resume stopped by a snapshot mismatch =================
    c3 = setup(T / "de_snap", s1_dis=(), f_stage1=False)
    con3, root3 = c3["con"], c3["root"]
    s2c = [v["claim_id"] for v in c3["views"] if v["stage"] == 2]
    at3 = max(max(st.ls.stage1_review_times(con3, "D", c)) for c in s2c) + timedelta(hours=24)
    crash_at(8, bd.stage2_v2, root3, c3["views"], c3["ss"], GUIDE, "D", con3, at=at3)
    pp3 = bd.plan_path(root3, "D", "v2_stage2_r1")
    cs = T / "de_snap.sqlite"
    ccs = sqlite3.connect(cs)
    con3.backup(ccs)
    snap = json.loads(ccs.execute("SELECT labels_json FROM stage1_snapshots WHERE rater='D'").fetchone()[0])
    k0 = next(iter(snap))
    snap[k0]["label"] = "unsupported"
    js = json.dumps(snap, sort_keys=True)
    ccs.execute("UPDATE stage1_snapshots SET labels_json=?, labels_sha256=? WHERE rater='D'",
                (js, hashlib.sha256(js.encode()).hexdigest()))
    ccs.commit()
    ccs.row_factory = sqlite3.Row
    s_before = sha(pp3)
    check("34.2(2) D/E: a pending Stage-2 resume stops on a Stage-1 snapshot mismatch; plan kept, key not written",
          raises(SystemExit, bd.stage2_v2, root3, c3["views"], c3["ss"], GUIDE, "D", ccs, at=at3,
                 reason="snapshot differs") and sha(pp3) == s_before and
          not (root3 / json.loads(pp3.read_text())["key_path"]).exists())
    ccs.close()
    _, out3 = quiet(bd.stage2_v2, root3, c3["views"], c3["ss"], GUIDE, "D", con3, at=at3)
    check("34.2(2) D/E: with the unchanged snapshot the same pending release resumes normally",
          "[RESUME]" in out3 and not bd.check_release(root3, con3, pp3, at3))

    # ================= 34.2 (3): duplicated F item-row import =================
    c4 = setup(T / "dup", s1_dis=("HDFS|rag_on|h2|1", "BGL|rag_on|b1|2"), f_stage1=False)
    con4, root4 = c4["con"], c4["root"]
    (d4, s4), _ = quiet(bd.adjudication_release, root4, con4, 1, GUIDE)
    a4, _ = quiet(av.Adjudicator, d4, expected_adjudicator="F")
    for it in a4.items:
        tk = quiet(a4.show, it["item_id"])[0]
        quiet(a4.save_blind, tk, "supported", "b", "n")
        quiet(a4.reveal, tk)
        quiet(a4.decide, tk, "supported", "f")
    n0 = con4.execute("SELECT COUNT(*) FROM adj_events").fetchone()[0]
    dup = T / "dup_bundle"
    shutil.copytree(d4, dup)
    lines = (dup / "data/items.jsonl").read_text(encoding="utf-8").splitlines(True)
    (dup / "data/items.jsonl").write_text("".join(lines + lines[:1]), encoding="utf-8")
    check("34.2(3) F import: a bundle with a duplicated item row is rejected (file differs from the plan); "
          "nothing written",
          raises(SystemExit, st.import_adjudication_return_v2, con4, dup, root4, reason="differs from the release plan")
          and con4.execute("SELECT COUNT(*) FROM adj_events").fetchone()[0] == n0)
    root_c = T / "dup_root"
    shutil.copytree(root4, root_c)
    meta = json.loads((dup / "bundle.json").read_text())
    meta["items_sha256"] = sha(dup / "data/items.jsonl")
    (dup / "bundle.json").write_text(json.dumps(meta, indent=1))
    pc = bd.plan_path(root_c, "F", f"{s4}_adj_r1")
    pl = json.loads(pc.read_text())
    pl["files"]["data/items.jsonl"] = sha(dup / "data/items.jsonl")
    pl["files"]["bundle.json"] = sha(dup / "bundle.json")
    pc.write_text(json.dumps(pl, indent=1, sort_keys=True))
    check("34.2(3) F import: even with consistent file hashes, duplicated item rows are rejected by the row guard",
          raises(SystemExit, st.import_adjudication_return_v2, con4, dup, root_c, reason="duplicated") and
          con4.execute("SELECT COUNT(*) FROM adj_events").fetchone()[0] == n0)

after = {str(p): sha(p) for p in PROTECTED}
check("protected: v1 store/sample/keys, guide draft and render-2, both specs and v1 code unchanged", before == after)
check("protected: no real version-2 folder created", cfg.V2_ROOT.exists() == v2_existed)
print(f"[{'OK' if not failures else 'FAIL'}] {n_checks - failures}/{n_checks} checks passed")
sys.exit(1 if failures else 0)
