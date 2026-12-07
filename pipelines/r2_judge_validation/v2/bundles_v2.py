"""
Version-2 package builders (plan 28.5, 30): opaque item IDs with a PRIVATE one-to-one map to the 440 original views,
fresh per-rater/stage orders, portable rater notebook bundles for D and E (Stage 1; eligible-only Stage-2 releases),
and portable adjudication releases for F (blind answer first; Stage-2 cross-stage 24-hour rule).

Folder layout under the version-2 annotation root (never inside the version-1 folder):
  keys/view_map_v2.json                         private map v2 item ID -> original view (stage, claim, packets)
  keys/key_rater_<R>_<release>.json             private per-release keys (claim IDs, positions, order spec)
  keys/key_adjudicator_F_<set>_<release>.json   private adjudication release keys (written last = complete)
  keys/plans/plan_<who>_<release>.json          immutable release plans written BEFORE any bundle file (32.4 G3)
  rater_bundles/rater_<R>/<release>/            bundle.json, data/items.jsonl, helper/round2_rater.py (unchanged
                                                version-1 helper), notebooks/*.ipynb (outputs cleared), README.md,
                                                GUIDE.md (rater rendering), results/ (empty)
  adjudication/adjudicator_F/stage<k>_<set>_<release>/   same idea plus data/rater_answers.b64 and the v2 helper
  store/labels_v2.sqlite                        version-2 label store (store_v2.connect_v2)
Every file is written once (an existing file with other content stops the build). Bundles carry no claim ID, view
ID, condition, judge-policy name, judge result, earlier-study answer, inventory flag or audit category.
"""

import base64
import hashlib
import json
import random
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config_v2 as cfg  # noqa: E402
import store_v2 as st  # noqa: E402

HELPER_SCHEMA = "round2-rater-v1"  # schema of the shipped (unchanged) rater helper


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def write_once(path, data):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != data:
            raise SystemExit(f"[FAIL] {path} exists with different content; refusing to overwrite")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return True


def _guard_root(root):
    r = Path(root).resolve()
    v1 = cfg.V1_ANN.resolve()
    if r == v1 or v1 in r.parents or r in v1.parents:
        raise SystemExit(f"[FAIL] version-2 root {r} overlaps the version-1 annotation folder")
    return r


# ---------------------------------------------------------------------------------------------------------------
# identities and order

def item_id_v2(sample_sha, claim_id, stage):
    h = hashlib.sha256(f"{cfg.STUDY_VERSION}|{sample_sha}|{claim_id}|{stage}".encode()).hexdigest()[:12]
    return f"{cfg.ITEM_PREFIX}{stage}-{h}"


def register(root, views, sample_sha):
    """Private one-to-one map of version-2 item IDs to all original views (written once)."""
    root = _guard_root(root)
    m = {}
    for v in views:
        iid = item_id_v2(sample_sha, v["claim_id"], v["stage"])
        if iid in m:
            raise SystemExit("[FAIL] item-ID collision")
        m[iid] = {"view_id": v["view_id"], "stage": v["stage"], "claim_id": v["claim_id"],
                  "original_item_id": v["original_item_id"], "packet_sha256": v["packet_sha256"],
                  "claim_sha256": v["claim_sha256"]}
    if len({x["view_id"] for x in m.values()}) != len(views) or any(i == v["original_item_id"] for i, v in m.items()):
        raise SystemExit("[FAIL] view map is not one-to-one or reuses an original item ID")
    body = {"study_version": cfg.STUDY_VERSION, "sample_sha256": sample_sha, "n_views": len(m), "items": m}
    write_once(root / "keys" / "view_map_v2.json", json.dumps(body, indent=1, sort_keys=True).encode("utf-8"))
    return body


def _pair_key(v):
    return (v["session_id"], v["type"]) if v["condition"] in ("rag_on", "c6_no_structural") else None


def order_views(views, rater, stage, release, sample_sha):
    """Deterministic fresh order. Stage 1: the repeat-panel claims first (as in version 1), each part shuffled.
    Then a stable pass moves an item away when it would sit next to its paired C6/RAG-on counterpart."""
    seed = f"{cfg.SEED}|{cfg.STUDY_VERSION}|{sample_sha}|{rater}|stage{stage}|{release}"
    rng = random.Random(seed)
    parts = ([[v for v in views if v["panel_stage2"]], [v for v in views if not v["panel_stage2"]]]
             if stage == 1 else [list(views)])
    for p in parts:
        p.sort(key=lambda v: v["view_id"])
        rng.shuffle(p)
    order = [v for p in parts for v in p]
    moved = 0
    for i in range(1, len(order)):
        k = _pair_key(order[i])
        if k is None or k != _pair_key(order[i - 1]):
            continue
        for j in range(i + 1, len(order)):
            same_part = stage != 1 or order[j]["panel_stage2"] == order[i]["panel_stage2"]
            if same_part and _pair_key(order[j]) != k:
                order[i], order[j] = order[j], order[i]
                moved += 1
                break
    remaining = sum(1 for i in range(1, len(order)) if _pair_key(order[i]) is not None and
                    _pair_key(order[i]) == _pair_key(order[i - 1]))
    spec = {"seed": seed, "rule": "stage 1: panel claims first; parts shuffled with random.Random(seed) after sorting "
            "by view ID; then adjacent C6/RAG-on counterparts (same session and type) separated by a forward swap "
            "within the same part", "swaps": moved, "adjacent_pairs_remaining": remaining}
    return order, spec


# ---------------------------------------------------------------------------------------------------------------
# rater bundles

def notebook(rater, stage):
    def md(src):
        return {"cell_type": "markdown", "metadata": {}, "source": src}

    def code(src):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}
    cells = [
        md(f"# Claim-evidence evaluation - rater {rater}, stage {stage}\n\n"
           "Read `GUIDE.md` first. For each item decide whether the supplied evidence supports every material "
           "proposition of the claim: `supported`, `unsupported` or `unable_to_assess`.\n\n"
           "Workflow: set `RATER_ID` in cell 1 to your rater code and run it once; run cell 2 to show the next "
           "unfinished item; fill in and run cell 3 to save; repeat cells 2 and 3. Every save is written to "
           "`results/` immediately. Reopening the notebook continues where you stopped (`[RESUME]`)."),
        code("# 1. Setup (run once per session): set RATER_ID to the rater code you were given\n"
             "RATER_ID = \"CHANGE_ME\"\n"
             "assert RATER_ID != \"CHANGE_ME\", \"Please set RATER_ID to your rater code first.\"\n"
             "import sys\n"
             "from pathlib import Path\n"
             "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
             "sys.path.insert(0, str(ROOT / 'helper'))\n"
             "from round2_rater import Rater\n"
             "r = Rater(ROOT, expected_rater=RATER_ID)   # stops if this folder belongs to another rater\n"
             "assert r.meta['rater'] == RATER_ID"),
        code("# 2. Show the next unfinished item (or r.show('<item ID>') to revisit one)\n"
             "item = r.show()"),
        code("# 3. Save your answer for the item shown above\n"
             "r.save(item,\n"
             "       label='',            # 'supported', 'unsupported' or 'unable_to_assess'\n"
             "       rationale='',        # why\n"
             "       evidence_notes='',   # supporting line addresses, or the missing/contradicted facts\n"
             ")"),
        code("# 4. Progress\n"
             "r.progress()"),
        md("When finished (or at the end of each day), send the whole `results/` folder to the study coordinator. "
           "Do not edit files in `results/` or `data/` by hand."),
    ]
    for i, c in enumerate(cells):
        c["id"] = f"v2-rater-cell-{i}"
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


README = """# Claim-evidence evaluation: operating instructions (rater {rater}, stage {stage})

1. Copy this whole folder to your computer. You need Python 3.8+ with Jupyter (JupyterLab, Notebook or VS Code with
   the Jupyter extension). No other package, API key, GPU or repository is needed.
2. Read `GUIDE.md` (rules and worked examples) before the first item.
3. Open `notebooks/claim_evidence_evaluation.ipynb` from this folder and choose a Python 3 kernel.
4. In cell 1 set `RATER_ID = "{rater}"` (your rater code) and run it once; it stops if this folder belongs to another
   rater. Then repeat: cell 2 shows the next unfinished item with its full evidence; fill in cell 3 and run it to save.
   Each answer is saved at once to `results/labels_rater_{rater}_{release}.jsonl`; each display is logged in
   `results/exposures_rater_{rater}_{release}.jsonl`.
5. To change an answer, show the item again with `r.show('<item ID>')` and save again. The new answer counts; the
   earlier one is kept in the record.
6. You can stop at any time. Reopening the notebook and running cell 1 shows `[RESUME]` and the next unfinished item.
7. Work alone. Do not discuss items with the other rater or look up model outputs.
8. Return: send the whole `results/` folder to the study coordinator (daily, and when finished). Do not edit it.

This folder contains {n} items of stage {stage}.{stage_note}
"""
STAGE1_NOTE = (" Stage 2 arrives later as a separate folder, only after all your Stage 1 answers have been returned, "
               "checked and locked. Each repeated item is released only after at least {gap} elapsed hours since the "
               "later of your last recorded Stage 1 display or answer save for that claim. Do not reopen this folder "
               "after you have returned it; if you accidentally revisit it, tell the study coordinator before "
               "continuing.")
STAGE2_NOTE = " All items in this folder are open now. Do not reopen your Stage 1 folder."


def bundle_items_v2(root, rater, stage):
    out = {}
    pat = cfg.RELEASE_STAGE1 if stage == 1 else cfg.RELEASE_STAGE2.format(n="*")
    for d in sorted((Path(root) / "rater_bundles" / f"rater_{rater}").glob(pat)):
        for line in (d / "data" / "items.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                it = json.loads(line)
                out[it["item_id"]] = it
    return out


# ---------------------------------------------------------------------------------------------------------------
# release plans (32.4 G3): an immutable plan is written BEFORE any bundle file; the private key is written LAST and
# marks completion. An unfinished plan is resumed with identical content before another release is allocated.

def plan_path(root, who, tag):
    return Path(root) / "keys" / "plans" / f"plan_{who}_{tag}.json"


def _plans(root, who, prefix):
    return sorted((Path(root) / "keys" / "plans").glob(f"plan_{who}_{prefix}*.json"))


def _complete(root, plan):
    return (Path(root) / plan["key_path"]).exists()


def _emit(root, plan, files, key_bytes):
    """Write a planned release: every file must hash to the plan (no overwrite of other bytes); key last."""
    root = Path(root)
    for rp, b in files.items():
        if sha_b(b) != plan["files"].get(rp):
            raise SystemExit(f"[FAIL] re-rendered {rp} differs from the immutable release plan; stop")
    if set(files) != set(plan["files"]) or sha_b(key_bytes) != plan["key_sha256"]:
        raise SystemExit("[FAIL] re-rendered release differs from the immutable plan; stop")
    d = root / plan["bundle_dir"]
    for rp in sorted(files):
        write_once(d / rp, files[rp])
    (d / "results").mkdir(exist_ok=True)
    write_once(root / plan["key_path"], key_bytes)


def _new_plan(root, plan, files, key_bytes):
    plan = dict(plan, files={rp: sha_b(b) for rp, b in files.items()}, key_sha256=sha_b(key_bytes))
    write_once(plan_path(root, plan["who"], plan["tag"]), json.dumps(plan, indent=1, sort_keys=True).encode("utf-8"))
    return plan


def _render_rater(rater, stage, release, ordered, sample_sha, guide_text, order_spec, not_before=None):
    recs = []
    for v in ordered:
        if v["stage"] != stage or hashlib.sha256(v["evidence"].encode("utf-8")).hexdigest() != v["packet_sha256"]:
            raise SystemExit(f"[FAIL] view {v['view_id']} is not an exact stage-{stage} view")
        rec = {"item_id": item_id_v2(sample_sha, v["claim_id"], stage), "claim": v["claim"], "evidence": v["evidence"],
               "packet_sha256": v["packet_sha256"]}
        if not_before:
            rec["not_before"] = not_before[v["claim_id"]]
        recs.append(rec)
    items_bytes = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs).encode("utf-8")
    guide_bytes = guide_text.encode("utf-8")
    bundle_id = sha_b(f"{cfg.STUDY_VERSION}|{sample_sha}|{rater}|{release}|{sha_b(items_bytes)}".encode())[:12]
    meta = {"schema": HELPER_SCHEMA, "study_version": cfg.STUDY_VERSION, "rater": rater, "stage": stage,
            "release": release, "bundle_id": bundle_id, "items_sha256": sha_b(items_bytes), "n_items": len(recs),
            "guide_sha256": sha_b(guide_bytes), "release_policy": cfg.RELEASE_POLICY, "min_gap_hours": cfg.GAP_H}
    note = STAGE1_NOTE.format(gap=cfg.GAP_H) if stage == 1 else STAGE2_NOTE
    files = {"data/items.jsonl": items_bytes,
             "bundle.json": json.dumps(meta, indent=1).encode("utf-8"),
             "helper/round2_rater.py": cfg.V1_RATER_HELPER.read_bytes(),
             "notebooks/claim_evidence_evaluation.ipynb": json.dumps(notebook(rater, stage), indent=1).encode("utf-8"),
             "README.md": README.format(rater=rater, stage=stage, n=len(recs), release=release,
                                        stage_note=note).encode("utf-8"),
             "GUIDE.md": guide_bytes}
    key = {"study_version": cfg.STUDY_VERSION, "rater": rater, "stage": stage, "release": release,
           "bundle_id": bundle_id, "sample_sha256": sample_sha, "evidence_policy": cfg.EVIDENCE_POLICY[stage],
           "guide_sha256": meta["guide_sha256"], "order_spec": order_spec,
           "items": {r["item_id"]: {"claim_id": v["claim_id"], "view_id": v["view_id"],
                                    "original_item_id": v["original_item_id"], "packet_sha256": r["packet_sha256"],
                                    "position": n, "panel": v["panel_stage2"],
                                    **({"not_before": r["not_before"]} if "not_before" in r else {})}
                     for n, (r, v) in enumerate(zip(recs, ordered))}}
    return files, json.dumps(key, indent=1, sort_keys=True).encode("utf-8"), key, bundle_id, [r["item_id"] for r in recs]


def _snapshot_sha(con, rater, stage):
    r = con.execute(f"SELECT labels_sha256 FROM stage{stage}_snapshots WHERE rater=?", (rater,)).fetchone()
    return r[0] if r else None


def build_rater_bundle(root, rater, stage, release, ordered, sample_sha, guide_text, order_spec, not_before=None,
                       basis=None, at=None):
    """Plan -> files -> key. If the plan of this release exists, it must be identical (resume)."""
    if rater not in cfg.RATERS:
        raise SystemExit(f"[FAIL] {rater} is not a version-2 rater {cfg.RATERS}")
    root = _guard_root(root)
    files, key_bytes, key, bundle_id, members = _render_rater(rater, stage, release, ordered, sample_sha, guide_text,
                                                               order_spec, not_before)
    plan = {"study_version": cfg.STUDY_VERSION, "kind": "rater", "who": rater, "tag": release, "stage": stage,
            "release": release, "bundle_id": bundle_id, "members": members,
            "claims": [v["claim_id"] for v in ordered], "not_before": not_before or {}, "order_spec": order_spec,
            "basis": basis or {}, "bundle_dir": f"rater_bundles/rater_{rater}/{release}",
            "key_path": f"keys/key_rater_{rater}_{release}.json", "sample_sha256": sample_sha,
            "guide_sha256": key["guide_sha256"], "planned_at": (at or datetime.now().astimezone()).isoformat()}
    pp = plan_path(root, rater, release)
    if pp.exists():
        plan = json.loads(pp.read_text(encoding="utf-8"))
    else:
        plan = _new_plan(root, plan, files, key_bytes)
    _emit(root, plan, files, key_bytes)
    print(f"[OK] rater {rater} {release}: {len(members)} items -> {root / plan['bundle_dir']} (bundle {bundle_id})")
    return key


def stage1_v2(root, views, sample_sha, guide_text):
    keys = {}
    s1 = [v for v in views if v["stage"] == 1]
    for r in cfg.RATERS:
        order, spec = order_views(s1, r, 1, cfg.RELEASE_STAGE1, sample_sha)
        keys[r] = build_rater_bundle(root, r, 1, cfg.RELEASE_STAGE1, order, sample_sha, guide_text, spec)
    return keys


def released_claims(root, rater):
    """Claims in ANY Stage-2 plan of the rater (completed or pending); a claim may appear only once."""
    out = {}
    for p in _plans(root, rater, "v2_stage2_r"):
        for c in json.loads(p.read_text(encoding="utf-8"))["claims"]:
            if c in out:
                raise SystemExit(f"[FAIL] claim planned twice for rater {rater}")
            out[c] = p.name
    return out


def _rater_plan_still_valid(con, plan, at):
    """Before (re)delivery: Stage-1 snapshot unchanged and every planned claim still eligible at `at`."""
    probs = []
    if _snapshot_sha(con, plan["who"], 1) != plan["basis"].get("stage1_snapshot_sha256"):
        probs.append("the rater's Stage-1 snapshot differs from the plan")
    elig = st.stage2_eligible(con, plan["who"], plan["claims"], at)
    probs += [f"{c}: no longer eligible at {at.isoformat()} (later Stage-1 display/save?)"
              for c in plan["claims"] if c not in elig]
    return probs


def stage2_v2(root, views, sample_sha, guide_text, rater, con, at=None):
    """Release ONLY the Stage-2 views that are eligible now: NEW Stage 1 complete and locked, and >= 24 h since the
    later of the latest NEW Stage-1 display or save of that claim. Ineligible items are not shipped. An unfinished
    release is resumed first (identical content; eligibility rechecked; stops instead of changing it)."""
    root = _guard_root(root)
    at = at or datetime.now().astimezone()
    by_claim = {v["claim_id"]: v for v in views if v["stage"] == 2}
    pend = [p for p in _plans(root, rater, "v2_stage2_r") if not _complete(root, json.loads(p.read_text()))]
    if pend:
        plan = json.loads(pend[0].read_text(encoding="utf-8"))
        probs = _rater_plan_still_valid(con, plan, at)
        if probs:
            raise SystemExit(f"[FAIL] pending release {plan['release']} of rater {rater} cannot be completed: "
                             f"{probs[:3]}; plan kept, nothing new shipped")
        print(f"[RESUME] rater {rater}: completing pending release {plan['release']}")
        return build_rater_bundle(root, rater, 2, plan["release"], [by_claim[c] for c in plan["claims"]], sample_sha,
                                  guide_text, plan["order_spec"], plan["not_before"], plan["basis"])
    if con.execute("SELECT 1 FROM stage1_snapshots WHERE rater=?", (rater,)).fetchone() is None:
        print(f"[WARN] rater {rater}: NEW Stage 1 is not complete and locked; no Stage-2 release")
        return None
    elig = st.stage2_eligible(con, rater, list(by_claim), at)
    done = released_claims(root, rater)
    todo = [v for v in sorted(by_claim.values(), key=lambda v: v["view_id"])
            if v["claim_id"] in elig and v["claim_id"] not in done]
    if not todo:
        print(f"[OK] rater {rater}: no unreleased Stage-2 item has cleared {cfg.GAP_H} hours")
        return None
    release = cfg.RELEASE_STAGE2.format(n=len(_plans(root, rater, "v2_stage2_r")) + 1)
    order, spec = order_views(todo, rater, 2, release, sample_sha)
    return build_rater_bundle(root, rater, 2, release, order, sample_sha, guide_text, spec,
                              not_before={v["claim_id"]: elig[v["claim_id"]] for v in todo},
                              basis={"stage1_snapshot_sha256": _snapshot_sha(con, rater, 1)}, at=at)


def check_release(root, con, plan_file, at=None):
    """Pre-delivery check of one release: complete (key present), every file equal to the plan, and (Stage 2 / F)
    every item still eligible and the basis unchanged at `at`. Returns a list of problems (empty = deliverable)."""
    root = Path(root)
    at = at or datetime.now().astimezone()
    plan = json.loads(Path(plan_file).read_text(encoding="utf-8"))
    probs = []
    if not _complete(root, plan) or sha_b((root / plan["key_path"]).read_bytes()) != plan["key_sha256"]:
        probs.append("private key missing or different: release incomplete")
    for rp, h in plan["files"].items():
        p = root / plan["bundle_dir"] / rp
        if not p.exists() or sha_b(p.read_bytes()) != h:
            probs.append(f"{rp} missing or different")
    if plan["kind"] == "rater" and plan["stage"] == 2:
        probs += _rater_plan_still_valid(con, plan, at)
    if plan["kind"] == "adjudicator":
        probs += _adj_plan_still_valid(con, plan, at)
    return probs


# ---------------------------------------------------------------------------------------------------------------
# adjudication releases for F

def adj_notebook(set_id, stage, release):
    def md(src):
        return {"cell_type": "markdown", "metadata": {}, "source": src}

    def code(src):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}
    cells = [
        md(f"# Adjudication - stage {stage}, set {set_id}, {release}\n\n"
           "Each item is a claim on which two independent raters gave different answers. Apply the rules in "
           "`GUIDE.md`: does the supplied evidence support every material proposition of the claim?\n\n"
           "Two steps per item:\n\n"
           "1. **Blind answer.** Cell 2 shows only the claim and the evidence. Decide on your own and save with "
           "cell 3. You cannot see the raters' answers yet.\n"
           "2. **Final decision.** Cell 4 then shows both raters' answers and reasons next to yours. Decide finally "
           "and save with cell 5. After cell 4, your blind answer for that item can no longer be changed.\n\n"
           "Every save is written to `results/` immediately; reopening continues where you stopped (`[RESUME]`)."),
        code("# 1. Setup (run once per session): set ADJUDICATOR_ID to the code you were given\n"
             "ADJUDICATOR_ID = \"CHANGE_ME\"\n"
             "assert ADJUDICATOR_ID != \"CHANGE_ME\", \"Please set ADJUDICATOR_ID to your code first.\"\n"
             "import sys\n"
             "from pathlib import Path\n"
             "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
             "sys.path.insert(0, str(ROOT / 'helper'))\n"
             "from round2_adjudicator_v2 import Adjudicator\n"
             "a = Adjudicator(ROOT, expected_adjudicator=ADJUDICATOR_ID)\n"
             "assert a.meta['adjudicator'] == ADJUDICATOR_ID"),
        code("# 2. Step 1: show the next unfinished item (claim and evidence only)\n"
             "item = a.show()          # or a.show('<item ID>') to revisit one"),
        code("# 3. Step 1: save YOUR OWN answer before seeing the raters' answers\n"
             "a.save_blind(item,\n"
             "             label='',            # 'supported', 'unsupported' or 'unable_to_assess'\n"
             "             rationale='',        # why\n"
             "             evidence_notes='',   # supporting line addresses, or the missing/contradicted facts\n"
             ")"),
        code("# 4. Step 2: show both raters' answers next to yours\n"
             "a.reveal(item)"),
        code("# 5. Step 2: save your FINAL decision\n"
             "a.decide(item,\n"
             "         label='',   # 'supported', 'unsupported' or 'unable_to_assess'\n"
             "         note='',    # your reason (required); say if and why you changed your blind answer\n"
             ")"),
        code("# 6. Progress and overview\n"
             "a.progress()\n"
             "a.overview()"),
        md("When finished (or at the end of each day), send the whole `results/` folder back. "
           "Do not edit files in `results/` or `data/` by hand, and do not open `data/rater_answers.b64`."),
    ]
    for i, c in enumerate(cells):
        c["id"] = f"v2-adj-cell-{i}"
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


ADJ_README = """# Adjudication: operating instructions (adjudicator {adj}, stage {stage}, {release})

You decide {n} claims on which two independent raters gave different answers.

1. Copy this whole folder to your computer. You need Python 3.8+ with Jupyter. No other package, API key, GPU or
   repository is needed.
2. Read `GUIDE.md` (the rules and worked examples the raters used) before the first item.
3. Open `notebooks/adjudication.ipynb` from this folder with a Python 3 kernel. In cell 1 set
   `ADJUDICATOR_ID = "{adj}"` and run it once; it stops if this folder belongs to someone else.
4. For each item:
   a. Cell 2 shows the claim and the complete evidence. Decide on your own and save with cell 3 (label, reason,
      supporting or missing evidence).
   b. Cell 4 then shows both raters' answers and reasons next to yours. Make your final decision and save it with
      cell 5 (label and reason). If you change your answer, say why.
   After cell 4 your blind answer for that item is fixed. Final decisions can be revised: show the item again with
   `a.show('<item ID>')`, run cells 4 and 5; the latest decision counts and earlier ones are kept.
5. Every save is written at once to `results/{result}`. You can stop at any time; reopening the notebook and running
   cell 1 shows `[RESUME]`.
6. Work alone. Do not discuss items with the raters or anyone else, do not look up model outputs, and do not open the
   files in `data/` directly. A translation tool may be used only to translate the supplied text; tell the study
   coordinator which one. Do not reopen completed Stage 1 adjudication material; report an accidental revisit.
7. Return: send the whole `results/` folder to the study coordinator (when finished, or daily). Do not edit it.
"""


def _adj_plan_still_valid(con, plan, at):
    probs = []
    sid, _, bsha = st.current_set(con, plan["stage"])
    if sid != plan["set_id"] or bsha != plan["basis_sha256"]:
        probs.append("the frozen set/basis differs from the plan")
    if plan["stage"] == 2:
        e = st.f_stage2_eligibility(con, plan["claims"], at)
        probs += [f"{c}: no longer eligible for F at {at.isoformat()}" for c in plan["claims"] if c not in e]
    return probs


def _render_adj(root, con, stage, set_id, release, todo, rows, items_e, guide_text):
    pub, answers = [], {}
    for iid in todo:
        row = rows[iid]
        other = items_e.get(iid)
        if other is None or other["evidence"] != row["evidence"] or other["claim"] != row["claim"]:
            raise SystemExit(f"[FAIL] item {iid}: the raters' bundles differ")
        pub.append({"item_id": iid, "claim": row["claim"], "evidence": row["evidence"],
                    "packet_sha256": hashlib.sha256(row["evidence"].encode("utf-8")).hexdigest()})
        answers[iid] = {r: {"label": row[f"label_{r}"], "rationale": row[f"rationale_{r}"],
                            "evidence_notes": row[f"evidence_notes_{r}"]} for r in cfg.RATERS}
    random.Random(f"{cfg.SEED}|{cfg.STUDY_VERSION}|{set_id}|{release}|adjudication").shuffle(pub)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pub).encode("utf-8")
    enc = base64.b64encode(json.dumps(answers, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    from round2_adjudicator_v2 import result_file
    meta = {"schema": "round2-adjudication-v2c", "study_version": cfg.STUDY_VERSION, "adjudicator": cfg.ADJUDICATOR,
            "set_id": set_id, "stage": stage, "release": release, "raters": list(cfg.RATERS), "n_items": len(pub),
            "items_sha256": sha_b(data), "rater_answers_sha256": sha_b(enc), "guide_sha256": sha_b(guide_text.encode())}
    files = {"data/items.jsonl": data, "data/rater_answers.b64": enc,
             "bundle.json": json.dumps(meta, indent=1).encode("utf-8"),
             "helper/round2_rater.py": cfg.V1_RATER_HELPER.read_bytes(),
             "helper/round2_adjudicator_v2.py": cfg.V2_ADJ_HELPER.read_bytes(),
             "notebooks/adjudication.ipynb": json.dumps(adj_notebook(set_id, stage, release), indent=1).encode("utf-8"),
             "README.md": ADJ_README.format(adj=cfg.ADJUDICATOR, stage=stage, release=release, n=len(pub),
                                            result=result_file(cfg.ADJUDICATOR, set_id, release)).encode("utf-8"),
             "GUIDE.md": guide_text.encode("utf-8")}
    return files, [r["item_id"] for r in pub]


def adjudication_release(root, con, stage, guide_text, at=None):
    """Freeze (or reuse) the stage's disagreement set from both NEW locked snapshots (an empty set is frozen too) and
    write the next release for F with the items eligible now and not yet planned. Stage 1: all items at once.
    Stage 2: a claim that F also has in Stage 1 needs F's Stage-1 final decision and >= 24 h (store_v2); other
    claims at once. Plan first, files, key last; an unfinished plan is resumed (identical content) first."""
    root = _guard_root(root)
    at = at or datetime.now().astimezone()
    d_, e_ = cfg.RATERS
    items = {r: bundle_items_v2(root, r, stage) for r in cfg.RATERS}
    set_id, sheet = st.freeze_v2(con, stage, items[d_])
    sid, body, bsha = st.current_set(con, stage)
    rows = {row["item_id"]: row for row in sheet}
    cid_of = {v[d_]["item_id"]: c for c, v in body["disagreements"].items()}
    who = cfg.ADJUDICATOR
    plans = _plans(root, who, f"{set_id}_adj_r")
    pend = [p for p in plans if not _complete(root, json.loads(p.read_text()))]
    if pend:
        plan = json.loads(pend[0].read_text(encoding="utf-8"))
        probs = _adj_plan_still_valid(con, plan, at)
        if probs:
            raise SystemExit(f"[FAIL] pending F release {plan['release']} cannot be completed: {probs[:3]}; plan kept, "
                             "nothing new shipped")
        print(f"[RESUME] F: completing pending release {plan['release']}")
        todo, release = sorted(plan["members"]), plan["release"]
        not_before = plan["not_before"]
    else:
        planned = {i for p in plans for i in json.loads(p.read_text())["members"]}
        if stage == 1:
            elig = {iid: None for iid in rows}
        else:
            e = st.f_stage2_eligibility(con, [cid_of[i] for i in rows], at)
            elig = {iid: e[cid_of[iid]] for iid in rows if cid_of[iid] in e}
        todo = [iid for iid in sorted(rows) if iid in elig and iid not in planned]
        if not todo:
            print(f"[OK] stage {stage}: no unreleased eligible disagreement ({len(rows)} in set, {len(planned)} planned)")
            return None, set_id
        release = f"adj_r{len(plans) + 1}"
        not_before = {cid_of[i]: elig[i] for i in todo}
        plan = None
    files, members = _render_adj(root, con, stage, set_id, release, todo, rows, items[e_], guide_text)
    key = {"study_version": cfg.STUDY_VERSION, "adjudicator": who, "set_id": set_id, "stage": stage,
           "release": release, "items": {iid: {"claim_id": cid_of[iid], "not_before": not_before[cid_of[iid]]}
                                         for iid in sorted(todo)}}
    key_bytes = json.dumps(key, indent=1, sort_keys=True).encode("utf-8")
    if plan is None:
        plan = _new_plan(root, {"study_version": cfg.STUDY_VERSION, "kind": "adjudicator", "who": who,
                                "adjudicator": who, "tag": f"{set_id}_{release}", "set_id": set_id, "stage": stage,
                                "release": release, "members": members, "claims": [cid_of[i] for i in members],
                                "not_before": not_before, "basis_sha256": bsha,
                                "bundle_dir": f"adjudication/adjudicator_{who}/stage{stage}_{set_id}_{release}",
                                "key_path": f"keys/key_adjudicator_{who}_{set_id}_{release}.json",
                                "guide_sha256": sha_b(guide_text.encode()), "planned_at": at.isoformat()},
                         files, key_bytes)
    _emit(root, plan, files, key_bytes)
    d = root / plan["bundle_dir"]
    print(f"[OK] stage {stage} {release}: {len(members)} items -> {d}")
    return d, set_id
