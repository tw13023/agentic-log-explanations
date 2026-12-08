"""
Offline synthetic tests for the version-2 (D/E/F) package code. Everything happens in a temporary folder with a
synthetic "original study"; the real original files are only hashed (before/after) and the real guide draft is only
read. No network, model, real bundle, real ID registration or real label.

Usage:
  ~/miniforge3/envs/llm/bin/python pipelines/r2_judge_validation/v2/test_v2.py [--no-notebook]
"""

import base64
import hashlib
import html
import io
import json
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
import prepare_v2 as pv  # noqa: E402
import sources_v2 as src  # noqa: E402
import store_v2 as st  # noqa: E402
import round2_rater as rr  # noqa: E402  (version-1 helper, the exact file shipped in version-2 bundles)
import round2_adjudicator_v2 as av  # noqa: E402

failures = 0
results = []


def check(name, cond, detail=""):
    global failures
    failures += not cond
    results.append((name, bool(cond)))
    print(f"[{'OK' if cond else 'FAIL'}] {name}" + (f" ({detail})" if detail and not cond else ""))


def quiet(f, *a, **k):
    with redirect_stdout(io.StringIO()) as buf:
        out = f(*a, **k)
    return out, buf.getvalue()


def raises(exc, f, *a, **k):
    try:
        quiet(f, *a, **k)
        return False
    except exc:
        return True


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


PROTECTED = [cfg.V1_STORE, cfg.V1_SAMPLE, cfg.GUIDE_DRAFT, cfg.V1_RATER_HELPER,
             cfg.PKG / "rater_helper" / "round2_adjudicator.py", cfg.PKG / "label_store.py",
             cfg.PKG / "make_notebook_bundles.py", cfg.PKG / "make_adjudication_bundle.py", cfg.PKG / "analyze_human.py"]
PROTECTED += sorted((cfg.V1_ANN / "keys").glob("*.json"))
before = {str(p): sha(p) for p in PROTECTED}
v2_root_existed = cfg.V2_ROOT.exists()


class Clock:
    def __init__(self, t):
        self.t = t

    def tick(self, minutes=1):
        self.t += timedelta(minutes=minutes)
        return self.t

    def iso(self):
        return self.t.isoformat(timespec="seconds")


clock = Clock(datetime.now().astimezone().replace(microsecond=0) - timedelta(days=9))
rr._now = lambda: (clock.tick(), clock.iso())[1]   # every helper record advances the synthetic clock by 1 minute
st.ls.now = lambda: clock.iso()   # lock/import times follow the same synthetic clock

OLD = "OLD-RATIONALE-MARKER"
FLAG_WORDS = ("GENERATED_NAME_REQUIRES", "RAW_FACT_REQUIRES", "LOCAL_VS_SESSION", "OTHER_OR_UNCLEAR")
LEAK_WORDS = ("HDFS|", "BGL|", "rag_on", "c6_no", "c1_norag", "view_id", "JS-cited", "JA-gen", "judge_",
              "published", OLD) + FLAG_WORDS


# ---------------------------------------------------------------------------------------------------------------
def make_v1(t):
    """Synthetic original study: sample, A/B keys and bundle items (stage1, stage2_r1), and a store with OLD text."""
    claims = []
    for s, typ, panel in (("h1", "observation", True), ("h2", "pattern_match", True), ("h3", "contrast", True),
                          ("h4", "contrast", True)):
        claims.append({"claim_id": f"HDFS|rag_on|{s}|1", "dataset": "HDFS", "condition": "rag_on", "session_id": s,
                       "type": typ, "stratum": f"HDFS/rag_on/{typ}", "panel_stage2": panel})
        claims.append({"claim_id": f"HDFS|c6_no_structural|{s}|1", "dataset": "HDFS", "condition": "c6_no_structural",
                       "session_id": s, "type": typ, "stratum": f"HDFS/rag_on/{typ} -> C6", "panel_stage2": False})
    for cid, ds, cond, s, typ in (("BGL|rag_on|b1|2", "BGL", "rag_on", "b1", "contrast"),
                                  ("BGL|rag_on|b2|0", "BGL", "rag_on", "b2", "observation"),
                                  ("BGL|c1_norag_e0only|b3|2", "BGL", "c1_norag_e0only", "b3", "contrast"),
                                  ("HDFS|c1_norag_e0only|h5|2", "HDFS", "c1_norag_e0only", "h5", "contrast")):
        claims.append({"claim_id": cid, "dataset": ds, "condition": cond, "session_id": s, "type": typ,
                       "stratum": f"{ds}/{cond}/{typ}", "panel_stage2": False})
    sample = {"claims": claims}
    ann = t / "v1ann"
    (t / "sample.json").write_text(json.dumps(sample), encoding="utf-8")
    text = {c["claim_id"]: f"Claim about {c['session_id']} {c['type']} <tag> & more" for c in claims}
    ev = {1: {c["claim_id"]: f"[E0 | query | COVERAGE 3/3] cited E0-L1\nE0-L1: {c['session_id']} line <x> & y"
              for c in claims},
          2: {c["claim_id"]: f"[E0 | query] E0-L1: {c['session_id']} line <x> & y\n[DERIVED SUMMARY - UNCITED "
                             f"GENERATION CONTEXT] STRUCTURAL: receives=1" for c in claims if c["panel_stage2"]}}
    for stage, rel in ((1, "stage1"), (2, "stage2_r1")):
        for r in ("A", "B"):
            items, keyitems = [], {}
            for n, cid in enumerate(sorted(ev[stage])):
                iid = f"S{stage}-" + hashlib.sha256(f"{cid}|{stage}".encode()).hexdigest()[:12]
                e = ev[stage][cid]
                it = {"item_id": iid, "claim": text[cid], "evidence": e,
                      "packet_sha256": hashlib.sha256(e.encode()).hexdigest()}
                if stage == 2:
                    it["not_before"] = f"2026-11-18T0{9 if r == 'A' else 8}:00:00+08:00"
                items.append(it)
                keyitems[iid] = {"claim_id": cid, "packet_sha256": it["packet_sha256"], "position": n,
                                 "panel": stage == 2}
            d = ann / "rater_bundles" / f"rater_{r}" / rel / "data"
            d.mkdir(parents=True)
            (d / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
            (ann / "keys").mkdir(exist_ok=True)
            (ann / "keys" / f"key_rater_{r}_{rel}.json").write_text(json.dumps(
                {"rater": r, "stage": stage, "release": rel, "items": keyitems}), encoding="utf-8")
    con = sqlite3.connect(ann / "old_store.sqlite")
    con.execute("CREATE TABLE labels (rater TEXT, claim_id TEXT, label TEXT, rationale TEXT)")
    con.executemany("INSERT INTO labels VALUES (?,?,?,?)", [("A", c["claim_id"], "unsupported", OLD) for c in claims])
    con.commit()
    con.close()
    return ann, t / "sample.json", text, ev


def answer(bundle, rater_code, plan, revisit=None):
    """Answer items of a bundle with the real helper. plan: {claim_key: (label, rationale)} where claim_key is the
    session/condition prefix of the claim text; returns the Rater."""
    r, _ = quiet(rr.Rater, bundle, expected_rater=rater_code)
    for it in r.items:
        tok, _ = quiet(r.show, it["item_id"])
        lab, why = plan(it)
        quiet(r.save, tok, lab, why, f"{rater_code} notes {it['item_id']}")
    return r


def bundle_text(d):
    out = ""
    for p in sorted(Path(d).rglob("*")):
        if p.is_file() and p.suffix in (".json", ".jsonl", ".md", ".ipynb", ".b64"):
            b = p.read_bytes()
            out += b.decode("utf-8")
            if p.suffix == ".b64":
                out += base64.b64decode(b).decode("utf-8")
    return out


def run_notebook(nb_path, edits, kernel="python3"):
    import nbformat
    from nbclient import NotebookClient
    nb = nbformat.read(nb_path, as_version=4)
    for idx, src_text in edits.items():
        nb.cells[idx].source = src_text
    NotebookClient(nb, timeout=60, kernel_name=kernel,
                   resources={"metadata": {"path": str(Path(nb_path).parent)}}).execute()
    outs = []
    for c in nb.cells:
        for o in c.get("outputs", []):
            outs.append(o.get("text", "") + json.dumps(o.get("data", {})))
    return "\n".join(outs)


# ---------------------------------------------------------------------------------------------------------------
with tempfile.TemporaryDirectory() as tmp:
    T = Path(tmp)
    v1ann, sample_path, TEXT, EV = make_v1(T)
    root = T / "v2ann"

    # --- sources and identities
    views, prov = src.load_original_views(v1ann, sample_path)
    check("sources: all synthetic views loaded (12 Stage 1 + 4 Stage 2) with exact claim/evidence",
          prov["n_stage1"] == 12 and prov["n_stage2"] == 4 and
          all(v["evidence"] == EV[v["stage"]][v["claim_id"]] and v["claim"] == TEXT[v["claim_id"]] for v in views))
    bad = T / "v1bad"
    shutil.copytree(v1ann, bad)
    p = bad / "rater_bundles/rater_B/stage1/data/items.jsonl"
    p.write_text(p.read_text(encoding="utf-8").replace("line <x>", "line <X>", 1), encoding="utf-8")
    check("sources: a changed evidence byte in any original bundle stops loading",
          raises(SystemExit, src.load_original_views, bad, sample_path))
    sample_sha = prov["sample_sha256"]
    vm, _ = quiet(bd.register, root, views, sample_sha)
    check("register: private one-to-one map of all views, opaque V2 IDs, no original item ID reused",
          vm["n_views"] == 16 and all(i.startswith("V2S") for i in vm["items"]) and
          len({x["view_id"] for x in vm["items"].values()}) == 16 and
          not set(vm["items"]) & {v["original_item_id"] for v in views})
    check("register: rerun identical; a changed sample cannot overwrite the map",
          quiet(bd.register, root, views, sample_sha)[0] == vm and
          raises(SystemExit, bd.register, root, views, "0" * 64))
    check("roots: the version-1 annotation folder and store are refused",
          raises(SystemExit, bd.register, cfg.V1_ANN / "x", views, sample_sha) and
          raises(SystemExit, st.connect_v2, cfg.V1_STORE) and raises(SystemExit, st.connect_v2, cfg.V1_ANN / "y.sqlite"))

    # --- guide
    draft = cfg.GUIDE_DRAFT.read_text(encoding="utf-8")
    guide, glog = gd.render(draft, cfg.GUIDE_DRAFT_SHA256)
    check("guide: rendering keeps Sections 1 and 3 and all training excerpts/claims; admin notes removed",
          len(glog) == 8 and "## 3. Operational rules" in guide and "pending" not in guide.lower())
    check("guide: a draft with a changed rule sentence is refused (hash) and unconfirmed real builds stop",
          raises(SystemExit, gd.render, draft.replace("Simple counts", "Simple totals"), cfg.GUIDE_DRAFT_SHA256) and
          (lambda old: (setattr(cfg, "GUIDE_RENDER_CONFIRMED_SHA256", None), raises(SystemExit, pv.confirmed_guide),
                        setattr(cfg, "GUIDE_RENDER_CONFIRMED_SHA256", old))[1])(cfg.GUIDE_RENDER_CONFIRMED_SHA256))
    s1d = gd._between(draft, "## 1. Task and labels", "## 2. Evidence views")
    s3d = gd._between(draft, "## 3. Operational rules", "## 4. Matched training")
    blocks = [b for b in __import__("re").findall(r"```text\n.*?```", draft, flags=16)] + \
        [ln for ln in draft.splitlines() if ln.startswith("> ")]
    check("guide: rendered Sections 1 and 3, all 4 excerpt blocks and all teaching-claim lines are byte-identical",
          s1d in guide and s3d in guide and len(blocks) >= 4 + 8 and all(b in guide for b in blocks))

    # --- Stage 1 bundles
    con = quiet(st.connect_v2, root / "store" / cfg.V2_STORE_NAME)[0]
    keys1, _ = quiet(bd.stage1_v2, root, views, sample_sha, guide)
    bD, bE = root / "rater_bundles/rater_D/v2_stage1", root / "rater_bundles/rater_E/v2_stage1"
    itD = [json.loads(x) for x in (bD / "data/items.jsonl").read_text(encoding="utf-8").splitlines()]
    metaD = json.loads((bD / "bundle.json").read_text(encoding="utf-8"))
    byv = {(v["stage"], v["claim_id"]): v for v in views}
    k1D = keys1["D"]["items"]
    check("stage1: each rater gets all 12 Stage-1 views with byte-identical claim and evidence",
          len(itD) == 12 and all(it["claim"] == byv[(1, k1D[it["item_id"]]["claim_id"])]["claim"] and
                                 it["evidence"] == byv[(1, k1D[it["item_id"]]["claim_id"])]["evidence"] and
                                 hashlib.sha256(it["evidence"].encode()).hexdigest() == it["packet_sha256"]
                                 for it in itD))
    check("stage1: panel claims first; D and E orders differ; no adjacent C6/RAG-on counterparts",
          all(k1D[it["item_id"]]["panel"] for it in itD[:4]) and
          [it["item_id"] for it in itD] != list(keys1["E"]["items"]) and
          keys1["D"]["order_spec"]["adjacent_pairs_remaining"] == 0 and
          keys1["E"]["order_spec"]["adjacent_pairs_remaining"] == 0)
    nb = json.loads((bD / "notebooks/claim_evidence_evaluation.ipynb").read_text(encoding="utf-8"))
    check("stage1: unchanged helper shipped, notebook outputs cleared with cell ids, RATER_ID assert, no judge "
          "policy in bundle.json",
          (bD / "helper/round2_rater.py").read_bytes() == cfg.V1_RATER_HELPER.read_bytes() and
          all(c.get("outputs", []) == [] for c in nb["cells"] if c["cell_type"] == "code") and
          all("id" in c for c in nb["cells"]) and "assert RATER_ID != \"CHANGE_ME\"" in "".join(
              "".join(c["source"]) for c in nb["cells"]) and "evidence_policy" not in metaD and
          metaD["study_version"] == cfg.STUDY_VERSION and (bD / "GUIDE.md").read_text(encoding="utf-8") == guide)
    check("stage1: rebuilding is idempotent; a different guide cannot overwrite an existing bundle",
          quiet(bd.stage1_v2, root, views, sample_sha, guide)[0]["D"]["bundle_id"] == keys1["D"]["bundle_id"] and
          raises(SystemExit, bd.stage1_v2, root, views, sample_sha, guide + "\nextra"))
    check("identity: wrong RATER_ID stops; version-1 codes cannot get a version-2 bundle",
          raises(RuntimeError, rr.Rater, bD, expected_rater="E") and
          raises(SystemExit, bd.build_rater_bundle, root, "A", 1, "x", [], sample_sha, guide, {}))

    def plan_s1(rater):
        def f(it):
            cid = k1D[it["item_id"]]["claim_id"]
            lab = "supported"
            if cid == "HDFS|rag_on|h2|1":
                lab = "supported" if rater == "D" else "unsupported"
            if cid == "HDFS|rag_on|h3|1":
                lab = "unable_to_assess" if rater == "D" else "supported"
            if cid == "BGL|rag_on|b1|2":
                lab = "unsupported" if rater == "D" else "supported"
            if cid == "HDFS|c1_norag_e0only|h5|2":
                lab = "unable_to_assess"
            return lab, f"{rater} reason {cid.split('|')[2]}"
        return f

    # --- D: partial work, restart, revisions, imports
    rD, _ = quiet(rr.Rater, bD, expected_rater="D")
    for it in itD[:5]:
        tok, _ = quiet(rD.show)
        quiet(rD.save, tok, *plan_s1("D")(it), f"D notes {it['item_id']}")
    tok, _ = quiet(rD.show, itD[2]["item_id"])
    quiet(rD.save, tok, plan_s1("D")(itD[2])[0], "D revised reason rev2", "D notes rev2")
    check("helper: an answer cannot be saved with a token from another bundle",
          raises(ValueError, rD.save, dict(tok, bundle_id="x"), "supported", "a", "b"))
    n, _ = quiet(st.import_return_v2, con, keys1["D"], bD / "results")
    n2, _ = quiet(st.import_return_v2, con, keys1["D"], bD / "results")
    check("import: partial return imported; re-import adds nothing; incomplete Stage 1 is not locked",
          n[0] == 6 and n2 == (0, 0) and quiet(st.lock_stage1_v2, con, "D", keys1["D"])[0] is None)
    check("stage2: no release before NEW Stage 1 is complete and locked",
          quiet(bd.stage2_v2, root, views, sample_sha, guide, "D", con, at=clock.t + timedelta(days=5))[0] is None)
    labp = bD / "results" / "labels_rater_D_v2_stage1.jsonl"
    with open(labp, "ab") as f:
        f.write(b'{"schema": "round2-rater-v1", "type": "label", "item_')
    check("import: a torn last record (interrupted write) is rejected before repair",
          raises(SystemExit, st.import_return_v2, con, keys1["D"], bD / "results"))
    rD, out = quiet(rr.Rater, bD, expected_rater="D")
    check("helper: reopening repairs the torn tail and resumes at the next unfinished item",
          "[WARN]" in out and "[RESUME]" in out and labp.read_bytes().endswith(b"\n") and
          rD.next_id() == itD[5]["item_id"])
    for it in itD[5:]:
        tok, _ = quiet(rD.show)
        quiet(rD.save, tok, *plan_s1("D")(it), f"D notes {it['item_id']}")
    quiet(st.import_return_v2, con, keys1["D"], bD / "results")

    def forged(name, mutate, reason):
        dd = T / name
        shutil.copytree(bD / "results", dd)
        p = dd / "labels_rater_D_v2_stage1.jsonl"
        recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
        recs = mutate(recs)
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
        n_before = con.execute("SELECT COUNT(*) FROM labels").fetchone()[0]
        try:
            quiet(st.import_return_v2, con, keys1["D"], dd)
            ok = False
        except SystemExit as x:
            ok = reason in str(x)
        return ok and con.execute("SELECT COUNT(*) FROM labels").fetchone()[0] == n_before

    def corrupt_middle(recs):
        recs[1]["label"] = "unsupported"   # checksum no longer matches
        return recs

    def conflict(recs):
        recs[0]["label"] = "unsupported" if recs[0]["label"] != "unsupported" else "supported"
        recs[0]["rec_sha256"] = rr._sha({k: v for k, v in recs[0].items() if k != "rec_sha256"})
        return recs
    check("import: a corrupt middle record is rejected and nothing is written",
          forged("corrupt", corrupt_middle, "checksum mismatch"))
    check("import: a re-signed record that conflicts with an imported revision is rejected",
          forged("conflict", conflict, "conflicts"))
    rowD, _ = quiet(st.lock_stage1_v2, con, "D", keys1["D"])
    snapD = json.loads(rowD["labels_json"])
    check("lock: complete Stage 1 locked; the snapshot holds the latest pre-lock revision",
          rowD is not None and snapD[itD[2]["item_id"]]["revision"] == 2)
    quiet(answer, bE, "E", plan_s1("E"))
    quiet(st.import_return_v2, con, keys1["E"], bE / "results")
    quiet(st.lock_stage1_v2, con, "E", keys1["E"])

    # --- 24-hour gate
    s2_claims = [v["claim_id"] for v in views if v["stage"] == 2]
    tmax = {c: max(st.ls.stage1_review_times(con, "D", c)) for c in s2_claims}
    y = s2_claims[0]
    e1 = st.stage2_eligible(con, "D", [y], tmax[y] + timedelta(hours=23, minutes=59, seconds=59))
    e2 = st.stage2_eligible(con, "D", [y], tmax[y] + timedelta(hours=24))
    check("gate: 23h59m59s after the latest NEW Stage-1 review is blocked; 24h is eligible",
          y not in e1 and y in e2)
    x = s2_claims[1]
    x_item = next(i for i, v in k1D.items() if v["claim_id"] == x)
    clock.t = clock.t + timedelta(hours=10)
    tok, _ = quiet(rD.show, x_item)                       # later Stage-1 display (no new save)
    quiet(st.import_return_v2, con, keys1["D"], bD / "results")
    at1 = max(tmax[c] for c in s2_claims if c != x) + timedelta(hours=24)
    check("gate: a later Stage-1 display moves that claim's eligibility; other claims unaffected",
          x not in st.stage2_eligible(con, "D", s2_claims, at1) and
          all(c in st.stage2_eligible(con, "D", s2_claims, at1) for c in s2_claims if c != x))
    check("gate: original-study records cannot satisfy the new gate (store holds only D/E records)",
          {r[0] for r in con.execute("SELECT DISTINCT rater FROM exposures")} == {"D", "E"})
    k2r1, _ = quiet(bd.stage2_v2, root, views, sample_sha, guide, "D", con, at=at1)
    d_r1 = root / "rater_bundles/rater_D/v2_stage2_r1"
    r1_text = (d_r1 / "data/items.jsonl").read_text(encoding="utf-8")
    check("partial release: only eligible items shipped; the ineligible item's Stage-2 evidence is absent",
          len(k2r1["items"]) == 3 and x not in {v["claim_id"] for v in k2r1["items"].values()} and
          EV[2][x] not in r1_text and json.dumps(EV[2][x])[1:-1] not in r1_text)
    clock.t = max(clock.t, at1) + timedelta(minutes=5)
    quiet(answer, d_r1, "D", lambda it: ("supported", "D s2 reason"))
    quiet(st.import_return_v2, con, k2r1, d_r1 / "results")
    check("partial release: nothing new is released before the waiting item is eligible",
          quiet(bd.stage2_v2, root, views, sample_sha, guide, "D", con, at=at1 + timedelta(minutes=1))[0] is None)
    at2 = max(st.ls.stage1_review_times(con, "D", x)) + timedelta(hours=24)
    k2r2, _ = quiet(bd.stage2_v2, root, views, sample_sha, guide, "D", con, at=at2)
    d_r2 = root / "rater_bundles/rater_D/v2_stage2_r2"
    check("partial release: the second release holds only the remaining item; no item is released twice",
          [v["claim_id"] for v in k2r2["items"].values()] == [x] and
          not set(k2r1["items"]) & set(k2r2["items"]) and
          quiet(bd.stage2_v2, root, views, sample_sha, guide, "D", con, at=at2 + timedelta(days=1))[0] is None)
    clock.t = max(clock.t, at2) + timedelta(minutes=5)

    def plan_s2(rater):
        def f(it):
            cid = json.loads((root / "keys/view_map_v2.json").read_text())["items"][it["item_id"]]["claim_id"]
            lab = "supported"
            if cid in ("HDFS|rag_on|h2|1", "HDFS|rag_on|h1|1"):
                lab = "supported" if rater == "D" else "unsupported"
            return lab, f"{rater} s2 reason {cid.split('|')[2]}"
        return f
    quiet(answer, d_r2, "D", plan_s2("D"))
    quiet(st.import_return_v2, con, k2r2, d_r2 / "results")
    ids = [r[0] for r in con.execute("SELECT display_id FROM exposures WHERE rater='D' AND stage=2")]
    check("display IDs: unique across Stage-2 releases (bundle ID in every Stage-2 display ID)",
          len(ids) == len(set(ids)) == 4 and any(k2r1["bundle_id"] in i for i in ids) and
          any(k2r2["bundle_id"] in i for i in ids))
    tok, _ = quiet(rD.show, itD[0]["item_id"])           # Stage-1 revision after Stage-2 context
    quiet(rD.save, tok, "unsupported", "D post-context reason", "D notes post")
    quiet(st.import_return_v2, con, keys1["D"], bD / "results")
    check("post-context: a Stage-1 revision after Stage-2 display is flagged; the locked snapshot is unchanged",
          len(st.post_context_revisions(con, "D")) == 1 and
          quiet(st.lock_stage1_v2, con, "D", keys1["D"])[0]["labels_sha256"] == rowD["labels_sha256"] and
          st.interval_violations(con, "D") == [])
    atE = max(max(st.ls.stage1_review_times(con, "E", c)) for c in s2_claims) + timedelta(hours=24)
    kE2, _ = quiet(bd.stage2_v2, root, views, sample_sha, guide, "E", con, at=atE)
    clock.t = max(clock.t, atE) + timedelta(minutes=5)
    dE2 = root / "rater_bundles/rater_E/v2_stage2_r1"
    quiet(answer, dE2, "E", plan_s2("E"))
    quiet(st.import_return_v2, con, kE2, dE2 / "results")
    check("lock: Stage 2 locks only when every Stage-2 claim (all releases) has an answer",
          quiet(st.lock_stage2_v2, con, "D", s2_claims)[0] is not None and
          quiet(st.lock_stage2_v2, con, "E", s2_claims)[0] is not None)

    # --- references before adjudication
    s1_claims = [v["claim_id"] for v in views if v["stage"] == 1]
    ref0, s0 = st.reference_v2(con, 1, s1_claims)
    check("reference: before F's decisions disagreements stay unresolved (None), never filled; final=False",
          ref0["BGL|rag_on|b1|2"] is None and not s0["final"] and
          ref0["HDFS|c1_norag_e0only|h5|2"] == "unable_to_assess")

    # --- F, Stage 1
    adj1, set1 = quiet(bd.adjudication_release, root, con, 1, guide)[0]
    a_items = [json.loads(x) for x in (adj1 / "data/items.jsonl").read_text(encoding="utf-8").splitlines()]
    answers_txt = base64.b64decode((adj1 / "data/rater_answers.b64").read_bytes()).decode("utf-8")
    check("F stage1: exactly the 3 NEW disagreements (U included), claim + exact Stage-1 evidence only",
          len(a_items) == 3 and set(a_items[0]) == {"item_id", "claim", "evidence", "packet_sha256"} and
          all(it["evidence"] in EV[1].values() for it in a_items))
    check("F stage1: revealed answers are D/E snapshot revisions (pre-lock rev 2 kept; post-context text absent)",
          "D reason b1" in answers_txt and "post-context" not in answers_txt and OLD not in answers_txt)
    am = av
    check("F: wrong ADJUDICATOR_ID stops (old code C refused)", raises(RuntimeError, am.Adjudicator, adj1, "C"))
    a, _ = quiet(am.Adjudicator, adj1, expected_adjudicator="F")
    t0 = quiet(a.show)[0]
    check("F: reveal before blind and decide before reveal are refused",
          raises(ValueError, a.reveal, t0) and raises(ValueError, a.decide, t0, "supported", "x"))
    f_plan_blind = {"h2": "unsupported", "h3": "unsupported", "b1": "unsupported"}
    f_plan_final = {"h2": "supported", "h3": "unable_to_assess", "b1": "unsupported"}
    vmap = json.loads((root / "keys/view_map_v2.json").read_text())["items"]
    for it in a_items:
        sess = vmap[it["item_id"]]["claim_id"].split("|")[2]
        tk = quiet(a.show, it["item_id"])[0]
        quiet(a.save_blind, tk, f_plan_blind[sess], f"F blind {sess}", "F lines")
        quiet(a.reveal, tk)
        if it is a_items[0]:
            blocked = raises(ValueError, a.save_blind, tk, "supported", "late", "late")
        quiet(a.decide, tk, f_plan_final[sess], f"F final {sess}")
    check("F: blind answer is fixed after reveal", blocked)
    key_a1 = json.loads(next((root / "keys").glob(f"key_adjudicator_F_{set1}_adj_r1.json")).read_text())
    n, _ = quiet(st.import_adjudication_return_v2, con, adj1, root)
    n2, _ = quiet(st.import_adjudication_return_v2, con, adj1, root)
    check("F import: all records imported; re-import adds nothing", n > 0 and n2 == 0)

    def adj_forged(name, mutate, reason):
        dd = T / name
        shutil.copytree(adj1, dd)
        p = dd / "results" / av.result_file("F", set1, "adj_r1")
        recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
        recs = mutate(recs)
        for r in recs:
            r["rec_sha256"] = rr._sha({k: v for k, v in r.items() if k != "rec_sha256"})
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
        try:
            quiet(st.import_adjudication_return_v2, con, dd, root)
            return False
        except SystemExit as e:
            return reason in str(e)

    def final_first(rs):
        i = next(k for k, r in enumerate(rs) if r["type"] == "reveal")
        j = next(k for k, r in enumerate(rs) if r["type"] == "final")
        rs.insert(i, rs.pop(j))
        return rs
    check("F import: a final decision before the reveal is rejected", adj_forged("ff", final_first, "before the reveal"))
    check("F import: records of another release/set are rejected",
          adj_forged("rel", lambda rs: [dict(r, release="adj_r2") for r in rs], "not an item"))
    ref1, s1s = st.reference_v2(con, 1, s1_claims)
    check("reference stage1: agreements from snapshots, disagreements from F final; U stays U; final=True",
          s1s["final"] and ref1["HDFS|rag_on|h2|1"] == "supported" and ref1["HDFS|rag_on|h3|1"] == "unable_to_assess"
          and ref1["HDFS|c1_norag_e0only|h5|2"] == "unable_to_assess" and ref1["BGL|rag_on|b1|2"] == "unsupported")
    mv = st.majority_v2(con, 1, s1_claims)
    check("majority sensitivity: uses F's BLIND label; a three-way split stays unresolved",
          mv["HDFS|rag_on|h2|1"] == "unsupported" and mv["HDFS|rag_on|h3|1"] is None)
    cp = T / "copy.sqlite"
    c2 = sqlite3.connect(cp)
    con.backup(c2)
    c2.execute("INSERT INTO adjudication_v2 VALUES (?,?,?,?,?,?,?,?,?,?)",
               (set1, 1, "C", "BGL|rag_on|b1|2", "x", 9, "supported", "old adjudicator", "2026-11-20T10:00:00+08:00",
                "x"))
    c2.execute("INSERT INTO adjudication_v2 VALUES (?,?,?,?,?,?,?,?,?,?)",
               (set1, 2, "F", "BGL|rag_on|b1|2", "x", 10, "supported", "wrong stage", "2026-11-20T10:00:00+08:00", "x"))
    c2.commit()
    c2.close()
    con_cp = sqlite3.connect(cp)
    con_cp.row_factory = sqlite3.Row
    check("reference: another adjudicator's or another stage's decisions never enter the reference",
          st.reference_v2(con_cp, 1, s1_claims)[0]["BGL|rag_on|b1|2"] == "unsupported")
    con_cp.close()

    # --- F, Stage 2 with the cross-stage 24-hour rule
    f1_last = max(st.f_stage1_times(con, "HDFS|rag_on|h2|1"))
    early = f1_last + timedelta(hours=23, minutes=59)
    adj2a, set2 = quiet(bd.adjudication_release, root, con, 2, guide, at=early)[0]
    k_a2 = json.loads(next((root / "keys").glob(f"key_adjudicator_F_{set2}_adj_r1.json")).read_text())
    check("F stage2: a claim F already adjudicated in Stage 1 is withheld before 24 h; the other is released",
          [v["claim_id"] for v in k_a2["items"].values()] == ["HDFS|rag_on|h1|1"] and
          EV[2]["HDFS|rag_on|h2|1"] not in (adj2a / "data/items.jsonl").read_text(encoding="utf-8"))
    st2_items = [json.loads(x) for x in (adj2a / "data/items.jsonl").read_text(encoding="utf-8").splitlines()]
    check("F stage2: Stage-2 evidence shown (not the Stage-1 view of the same claim)",
          st2_items[0]["evidence"] == EV[2]["HDFS|rag_on|h1|1"])
    clock.t = max(clock.t, early) + timedelta(minutes=1)
    a2, _ = quiet(am.Adjudicator, adj2a, expected_adjudicator="F")
    tk = quiet(a2.show)[0]
    quiet(a2.save_blind, tk, "unsupported", "F blind h1", "F lines")
    quiet(a2.reveal, tk)
    quiet(a2.decide, tk, "unsupported", "F final h1")
    quiet(st.import_adjudication_return_v2, con, adj2a, root)
    check("F stage2: Stage-1 results cannot be imported as a Stage-2 release",
          raises(SystemExit, st.import_adjudication_return_v2, con, adj1, root, adj2a / "results"))
    late = f1_last + timedelta(hours=24)
    adj2b, _ = quiet(bd.adjudication_release, root, con, 2, guide, at=late)[0]
    k_b2 = json.loads(next((root / "keys").glob(f"key_adjudicator_F_{set2}_adj_r2.json")).read_text())
    check("F stage2: after 24 h the withheld claim comes in a second release; no item repeats",
          [v["claim_id"] for v in k_b2["items"].values()] == ["HDFS|rag_on|h2|1"] and
          not set(k_a2["items"]) & set(k_b2["items"]) and
          quiet(bd.adjudication_release, root, con, 2, guide, at=late + timedelta(days=1))[0][0] is None)
    clock.t = max(clock.t, late) + timedelta(minutes=1)
    a3, _ = quiet(am.Adjudicator, adj2b, expected_adjudicator="F")
    tk = quiet(a3.show)[0]
    quiet(a3.save_blind, tk, "supported", "F blind h2 s2", "F lines")
    quiet(a3.reveal, tk)
    quiet(a3.decide, tk, "supported", "F final h2 s2")
    quiet(st.import_adjudication_return_v2, con, adj2b, root)
    check("F stage2: result files are release-specific", av.result_file("F", set2, "adj_r1") !=
          av.result_file("F", set2, "adj_r2") and (adj2b / "results" / av.result_file("F", set2, "adj_r2")).exists())
    ref2, s2s = st.reference_v2(con, 2, s2_claims)
    check("reference stage2: final, stage-specific (Stage-2 decision for h2 used, not Stage 1's)",
          s2s["final"] and ref2["HDFS|rag_on|h2|1"] == "supported" and ref2["HDFS|rag_on|h1|1"] == "unsupported")
    check("F interval audit: no deviation in the compliant flow", st.f_interval_violations(con) == [])
    cp.unlink()
    c3 = sqlite3.connect(cp)
    con.backup(c3)
    c3.execute("INSERT INTO adj_events VALUES (?,?,?,?,?,?,?)", (set2, "F", "display", "HDFS|rag_on|h2|1", "x",
                                                                (f1_last + timedelta(hours=2)).isoformat(), "zz"))
    c3.commit()
    c3.row_factory = sqlite3.Row
    check("F interval audit: a Stage-2 display 2 h after F's Stage-1 record of the same claim is reported",
          len(st.f_interval_violations(c3)) == 1)
    c3.close()

    # --- stores, versions and leakage
    con.close()
    check("store: a store of another study version is refused",
          raises(SystemExit, st.connect_v2, root / "store" / cfg.V2_STORE_NAME, "other-version"))
    c4 = sqlite3.connect(cp)
    c4.execute("INSERT INTO labels (rater, stage, item_id) VALUES ('A', 1, 'x')")
    c4.commit()
    c4.close()
    check("store: a store containing version-1 rater labels is refused", raises(SystemExit, st.connect_v2, cp))
    leaks = {}
    for d in sorted((root / "rater_bundles").glob("*/*")) + sorted((root / "adjudication").glob("*/*")):
        txt = bundle_text(d)
        hit = [w for w in LEAK_WORDS if w in txt] + [i for i in (v["original_item_id"] for v in views) if i in txt]
        if hit:
            leaks[d.name] = hit
    ctl = T / "leak_control"
    shutil.copytree(bD, ctl)
    (ctl / "README.md").write_text("x HDFS|rag_on|h1|1 " + OLD, encoding="utf-8")
    hit = [w for w in LEAK_WORDS if w in bundle_text(ctl)]
    check("leakage scan negative control: an injected claim ID and old answer are detected",
          "HDFS|" in hit and OLD in hit)
    check("leakage: no claim/view ID, condition, judge-policy name, old answer, inventory flag or original item ID "
          "in any bundle (data, notebook, README, bundle.json, GUIDE, decoded rater answers)", not leaks, str(leaks))

    # --- notebook smoke tests in a real kernel (copies of synthetic bundles)
    if "--no-notebook" not in sys.argv:
        nbE = T / "nbE"
        shutil.copytree(bE, nbE)
        shutil.rmtree(nbE / "results")
        it0 = json.loads((nbE / "data/items.jsonl").read_text(encoding="utf-8").splitlines()[0])
        out = run_notebook(nbE / "notebooks/claim_evidence_evaluation.ipynb",
                           {1: "RATER_ID = \"E\"\nimport sys\nfrom pathlib import Path\n"
                            "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
                            "sys.path.insert(0, str(ROOT / 'helper'))\nfrom round2_rater import Rater\n"
                            "r = Rater(ROOT, expected_rater=RATER_ID)",
                            3: "r.save(item, label='supported', rationale='smoke', evidence_notes='E0-L1')"})
        check("notebook (rater): real kernel shows the full escaped evidence and saves an item-bound answer",
              json.dumps(html.escape(it0["evidence"]))[1:-1] in out and "[OK] saved" in out and
              (nbE / "results/labels_rater_E_v2_stage1.jsonl").exists())
        nbF = T / "nbF"
        shutil.copytree(adj1, nbF)
        shutil.rmtree(nbF / "results")
        out = run_notebook(nbF / "notebooks/adjudication.ipynb",
                           {1: "ADJUDICATOR_ID = \"F\"\nimport sys\nfrom pathlib import Path\n"
                               "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
                               "sys.path.insert(0, str(ROOT / 'helper'))\n"
                               "from round2_adjudicator_v2 import Adjudicator\n"
                               "a = Adjudicator(ROOT, expected_adjudicator=ADJUDICATOR_ID)",
                            3: "a.save_blind(item, label='unable_to_assess', rationale='smoke', evidence_notes='E0')",
                            5: "a.decide(item, label='unable_to_assess', note='smoke final')"})
        check("notebook (F): real kernel runs blind -> reveal -> final, keeping unable_to_assess",
              "blind answer saved" in out and "RATER D" in out and "final decision saved" in out and
              "unable_to_assess" in out)

after = {str(p): sha(p) for p in PROTECTED}
check("protected: real version-1 store, sample, keys, guide draft and version-1 code unchanged", before == after)
check("protected: no real version-2 folder was created", cfg.V2_ROOT.exists() == v2_root_existed)
print(f"[{'OK' if not failures else 'FAIL'}] {len(results) - failures}/{len(results)} checks passed")
sys.exit(1 if failures else 0)
