"""
Offline tests for the portable third-person adjudication bundle (make_adjudication_bundle.py, round2_adjudicator.py,
label_store.import_adjudication_return, analyze_human.majority_reference). Synthetic data in temporary folders only.

Usage:
  ~/miniforge3/envs/llm/bin/python pipelines/r2_judge_validation/test_adjudication.py
"""

import hashlib
import importlib.util
import io
import json
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_human as ah  # noqa: E402
import label_store as ls  # noqa: E402
import make_adjudication_bundle as mab  # noqa: E402

failures = 0
TZ = timezone(timedelta(hours=8))


def check(name, cond, detail=""):
    global failures
    failures += not cond
    print(f"[{'OK' if cond else 'FAIL'}] {name}" + (f" ({detail})" if detail and not cond else ""))


def quiet(f, *a, **k):
    with redirect_stdout(io.StringIO()) as buf:
        out = f(*a, **k)
    return out, buf.getvalue()


def load(bundle, name):
    sys.path.insert(0, str(bundle / "helper"))
    spec = importlib.util.spec_from_file_location(f"{name}_{id(bundle)}", bundle / "helper" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sys.path.pop(0)
    return m


def raises(exc, f, *a, **k):
    try:
        quiet(f, *a, **k)
        return False
    except exc:
        return True


with tempfile.TemporaryDirectory() as t:
    root = Path(t) / "annotation"
    cids = [f"HDFS|{'rag_on' if k < 5 else 'c1_norag_e0only'}|HDFS_blk_{k}|2" for k in range(10)]
    items = []
    for k, c in enumerate(cids):
        ev = f"[E0 | query session | 3 raw log lines] cited E0-L1\nE0-L1: line of item {k} <tag> & more"
        items.append({"item_id": f"S1-{k:012d}", "claim": f"Claim {k}", "evidence": ev,
                      "packet_sha256": hashlib.sha256(ev.encode()).hexdigest()})
    for r in ("A", "B"):
        d = root / "rater_bundles" / f"rater_{r}" / "stage1" / "data"
        d.mkdir(parents=True)
        (d / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
    con = ls.connect(root / "store" / "labels.sqlite")
    la = {c: "supported" for c in cids}
    lb = {c: ("unsupported" if k in (0, 3, 6) else "unable_to_assess" if k == 8 else "supported")
          for k, c in enumerate(cids)}
    t0 = datetime(2026, 11, 18, 9, 0, tzinfo=TZ)
    for r, lab in (("A", la), ("B", lb)):
        for k, c in enumerate(cids):
            ts = (t0 + timedelta(minutes=k)).isoformat()
            con.execute("INSERT INTO labels VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (r, 1, items[k]["item_id"], c, 1, lab[c], f"{r} reason {k}", f"{r} lines {k}",
                         f"{r}-S1-D{k:05d}", ts, ts, items[k]["packet_sha256"], f"{r}{k}"))
        quiet(ls.lock_stage1, con, r, {"items": {i["item_id"]: {"claim_id": c} for i, c in zip(items, cids)}})

    (d_, set_id), _ = quiet(mab.build, root, 1, con)
    data = (d_ / "data" / "items.jsonl").read_text(encoding="utf-8")
    nb = json.loads((d_ / "notebooks" / "round2_adjudication.ipynb").read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in data.splitlines()]
    check("bundle: in adjudicator_C, exactly the 4 disagreements (U included)",
          d_.parent.name == "adjudicator_C" and len(rows) == 4)
    check("bundle: items hold only claim and exact evidence; no rater answer in readable data",
          set(rows[0]) == {"item_id", "claim", "evidence", "packet_sha256"} and "reason" not in data and
          "reason" not in (d_ / "data" / "rater_answers.b64").read_text())
    blob = data + json.dumps(nb) + (d_ / "bundle.json").read_text(encoding="utf-8") + \
        (d_ / "README.md").read_text(encoding="utf-8")
    check("bundle: no claim IDs, condition names or judge words",
          not any(w in blob for w in ("HDFS|", "rag_on", "c1_norag", "c6_no", "judge_", "YES", "published")))
    check("bundle: training guide without the unresolved Example B Stage-2 material",
          "Stage 2 reference: assigned" not in (d_ / "GUIDE.md").read_text(encoding="utf-8"))
    check("bundle: notebook cleared, cell ids, ADJUDICATOR_ID assert",
          all(c.get("outputs", []) == [] for c in nb["cells"] if c["cell_type"] == "code") and
          all("id" in c for c in nb["cells"]) and 'assert ADJUDICATOR_ID != "CHANGE_ME"' in json.dumps(nb).replace(
              '\\"', '"'))
    check("bundle: rebuilding gives the same set and identical files", quiet(mab.build, root, 1, con)[0] == (d_, set_id))

    am = load(d_, "round2_adjudicator")
    check("helper: wrong ADJUDICATOR_ID stops", raises(RuntimeError, am.Adjudicator, d_, expected_adjudicator="D"))
    shown = []
    import IPython.display as ipd
    orig = ipd.display
    ipd.display = lambda obj: shown.append(obj.data)
    try:
        a, out = quiet(am.Adjudicator, d_, expected_adjudicator="C")
        tok, _ = quiet(a.show)
        it = a.by_id[tok["item_id"]]
        k = int(tok["item_id"][3:])
        check("helper: step 1 shows claim and escaped evidence, no rater answer",
              "&lt;tag&gt; &amp; more" in shown[0] and "RATER" not in shown[0] and "reason" not in shown[0])
        check("helper: reveal before a blind answer is refused", raises(ValueError, a.reveal, tok))
        check("helper: decide before reveal is refused", raises(ValueError, a.decide, tok, "supported", "x"))
        check("helper: blind answer needs rationale and evidence notes",
              raises(ValueError, a.save_blind, tok, "supported", "x", " "))
        quiet(a.save_blind, tok, "unsupported", "count missing", "E0-L1 lacks it")
        quiet(a.save_blind, tok, "supported", "re-read", "E0-L1")
        check("helper: decide is still refused before reveal", raises(ValueError, a.decide, tok, "supported", "x"))
        quiet(a.reveal, tok)
        check("helper: reveal shows blind answer and both raters' answers",
              "YOUR BLIND ANSWER" in shown[-1] and f"A reason {k}" in shown[-1] and f"B reason {k}" in shown[-1])
        check("helper: blind answer cannot change after reveal",
              raises(ValueError, a.save_blind, tok, "unsupported", "x", "y"))
        quiet(a.decide, tok, "unsupported", "rater B is right: count absent")
        _, ov = quiet(a.overview)
        others = [x["item_id"] for x in rows if x["item_id"] != tok["item_id"]]
        check("helper: overview shows rater labels only for revealed items",
              "supported / unsupported" in ov or "supported / unable_to_assess" in ov)
        check("helper: overview hides rater labels of unrevealed items",
              all(line.split()[2] == "-" for line in ov.splitlines() if line.split()[0] in others))
    finally:
        ipd.display = orig

    # Import, idempotency, completion, protocol checks
    n, _ = quiet(ls.import_adjudication_return, con, d_)
    n2, _ = quiet(ls.import_adjudication_return, con, d_)
    check("import: partial return imported; re-import adds nothing", n > 0 and n2 == 0)
    a2, out2 = quiet(am.Adjudicator, d_)
    check("helper: reopening resumes", "[RESUME]" in out2)
    tw = next(j for j in (0, 3, 6) if j != k)  # an A/B split item that gets a third, different blind answer
    for x in others:
        tk, _ = quiet(a2.show, x)
        kk = int(x[3:])
        blind = "unable_to_assess" if kk == tw else "unsupported"
        quiet(a2.save_blind, tk, blind, "own view", "E0-L1")
        quiet(a2.reveal, tk)
        quiet(a2.decide, tk, "unsupported" if kk != 8 else "unable_to_assess", "final")
    quiet(ls.import_adjudication_return, con, d_)
    hs, _, st = ah.reference(con, 1, cids)
    check("analysis: final reference uses the adjudicator's final decisions",
          st["final"] and hs[cids[k]] == "unsupported" and hs[cids[8]] == "unable_to_assess" and
          hs[cids[1]] == "supported")
    mv, info = ah.majority_reference(con, 1, cids)
    check("analysis: majority vote uses the BLIND answers (not the final ones)",
          mv[cids[k]] == "supported" and mv[cids[next(j for j in (0, 3, 6) if j not in (k, tw))]] == "unsupported")
    check("analysis: a three-way split stays unresolved in the majority vote",
          mv[cids[tw]] is None and mv[cids[8]] is None and info["three_way_splits"] == 2)
    check("analysis: blind-vs-final changes and blind agreement with each rater are reported",
          info["final_differs_from_blind"] >= 1 and info["n_blind"] == 4 and info["adjudicator"] == "C" and
          set(info["blind_agrees_with"]) == {"A", "B"})
    check("import: rater labels unchanged", con.execute("SELECT COUNT(*) FROM labels").fetchone()[0] == 20)

    def rejected(name, mutate, reason):
        dd = Path(t) / name.replace(" ", "_")
        shutil.copytree(d_, dd)
        p = dd / "results" / f"adjudication_C_{set_id}.jsonl"
        recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
        recs = mutate(recs)
        sha = load(d_, "round2_rater")._sha
        for r in recs:
            r["rec_sha256"] = sha({kk: v for kk, v in r.items() if kk != "rec_sha256"})
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
        before = [con.execute(f"SELECT COUNT(*) FROM {tb}").fetchone()[0] for tb in ("adjudication_v2", "adj_blind")]
        try:
            quiet(ls.import_adjudication_return, con, dd)
            check(f"import: rejects {name}", False)
        except SystemExit as x:
            after = [con.execute(f"SELECT COUNT(*) FROM {tb}").fetchone()[0] for tb in ("adjudication_v2", "adj_blind")]
            check(f"import: rejects {name}", before == after and reason in str(x), str(x)[:200])

    def first(recs, typ):
        return next(i for i, r in enumerate(recs) if r["type"] == typ)

    def move_final_before_reveal(rs):
        i, j = first(rs, "reveal"), first(rs, "final")
        rs.insert(i, rs.pop(j))
        return rs

    def blind_after_reveal(rs):
        i = first(rs, "reveal")
        b = dict(rs[first(rs, "blind")])
        b.update(revision=99)
        rs.insert(i + 1, b)
        return rs

    rejected("a final decision before the reveal", move_final_before_reveal, "before the reveal")
    rejected("a blind answer after the reveal", blind_after_reveal, "after the raters' answers were revealed")
    rejected("a changed imported final decision",
             lambda rs: [dict(r, label="supported") if r["type"] == "final" else r for r in rs], "conflicts")
    rejected("a missing final rationale",
             lambda rs: [dict(r, note="") if r["type"] == "final" else r for r in rs], "missing rationale")
    tampered = Path(t) / "tampered"
    shutil.copytree(d_, tampered)
    (tampered / "data" / "rater_answers.b64").write_bytes(b"e30=")
    check("helper: a changed rater-answer file is rejected at open", raises(RuntimeError, am.Adjudicator, tampered))

print(f"[{'OK' if not failures else 'FAIL'}] {failures} failures")
sys.exit(1 if failures else 0)
