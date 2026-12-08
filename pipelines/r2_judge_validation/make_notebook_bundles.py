"""
Round-2 judge validation: portable notebook bundles for the two independent raters (action plan 21.2, 20.3 F5).

stage1  One bundle per rater with ONLY the JS-cited-v4 view of the 350 sampled claims (no Stage-2 context anywhere
        in the bundle). Seeded per-rater order with the 90 Stage-2 panel claims first (8.3).
stage2  A gated release per rater (policy label_store.RELEASE_POLICY: 24h-20261118, plan 23.1 and 17.9.18): the rater's 350 Stage-1 answers must be
        complete and locked, and each panel claim's latest Stage-1 review (display or save) must be at least 24
        elapsed hours old at release time. Only eligible items are included, each with its not_before time, which the
        notebook also enforces. Releases are separate bundles (stage2_r1, r2, ...); items are never released twice.
        Own seeded order; no earlier answer is shown.

Bundle layout (portable; relative paths; Python standard library only):
  rater_<R>/<stage>/bundle.json, data/items.jsonl, helper/round2_rater.py,
  notebooks/round2_claim_evidence_evaluation.ipynb (outputs cleared), README.md, GUIDE.md, results/ (empty)
Private keys (item -> claim, packet hash) go to <annotation root>/keys/, never into a bundle.

Usage:
  python make_notebook_bundles.py stage1 --sample <sample.json> --recon <v4 run> --root <annotation root>
  python make_notebook_bundles.py stage2 --sample <sample.json> --recon <v4 run> --root <annotation root> --rater A
"""

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
GUIDE = REPO_ROOT / "thesis/revision_notes/round2_annotation_guide_draft_20261116.md"
SEED = 20261117
POLICY = {1: "JS-cited-v4", 2: "JA-gen-v4"}
RATERS = ("A", "B")
GAP_H = 24  # must equal label_store.MIN_GAP; checked in stage2()


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def item_id(sample_sha, claim_id, stage):
    return f"S{stage}-" + hashlib.sha256(f"{sample_sha}|{claim_id}|{stage}".encode()).hexdigest()[:12]


def training_guide(text):
    """Bundle guide: the reviewed guide without the unresolved Example B Stage-2 material (20.4)."""
    b_start = text.index("### Example B")
    c_start = text.index("### Example C")
    b = text[b_start:c_start]
    b = re.sub(r"\nStage 2 view adds:\n```text\n.*?```\n", "\n", b, flags=re.S)
    b = re.sub(r"\n\*\*Stage 2 reference: assigned to the author.*?(?=\n### |\Z)", "\n", b, flags=re.S)
    out = text[:b_start] + b + text[c_start:]
    if "Stage 2 reference: assigned" in out or out.count("### Example") != 4:
        raise SystemExit("[FAIL] guide structure changed; review the training-guide filter")
    return out


def notebook(rater, stage):
    def md(src):
        return {"cell_type": "markdown", "metadata": {}, "source": src}

    def code(src):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}
    cells = [
        md(f"# Round-2 claim-evidence evaluation - rater {rater}, stage {stage}\n\n"
           "Read `GUIDE.md` first. For each item decide whether the supplied evidence supports every material "
           "proposition of the claim: `supported`, `unsupported` or `unable_to_assess`.\n\n"
           "Workflow: set `RATER_ID` in cell 1 to your rater code and run it once; run cell 2 to show the next unfinished item; fill in and run cell 3 to save; "
           "repeat cells 2 and 3. Every save is written to `results/` immediately. Reopening the notebook continues "
           "where you stopped (`[RESUME]`)."),
        code("# 1. Setup (run once per session): set RATER_ID to the rater code you were given\n"
             "RATER_ID = \"CHANGE_ME\"   # e.g. \"A\" or \"B\"\n"
             "assert RATER_ID != \"CHANGE_ME\", \"Please set RATER_ID first (for example \\\"A\\\").\"\n"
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
        md("When finished (or at the end of each day), send the whole `results/` folder to the study author. "
           "Do not edit files in `results/` or `data/` by hand."),
    ]
    for i, c in enumerate(cells):
        c["id"] = f"round2-cell-{i}"
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


README = """# Round-2 claim-evidence evaluation: operating instructions (rater {rater}, stage {stage})

1. Copy this whole folder to your computer. You need Python 3.8+ with Jupyter (JupyterLab, Notebook or VS Code with
   the Jupyter extension). No other package, API key, GPU or repository is needed.
2. Open `notebooks/round2_claim_evidence_evaluation.ipynb` from this folder and choose a Python 3 kernel.
3. Read `GUIDE.md` (rules and training examples) before the first item.
4. In cell 1 set `RATER_ID = "{rater}"` (your rater code) and run it once; it stops if this folder belongs to another
   rater. Then repeat: cell 2 shows the next unfinished item with its full evidence; fill in cell 3 and run it to save.
   Each answer is saved at once to `results/labels_rater_{rater}_{release}.jsonl`; each display is logged in
   `results/exposures_rater_{rater}_{release}.jsonl`.
5. To change an answer, show the item again with `r.show('<item ID>')` and save again. The new answer counts; the
   earlier one is kept in the record.
6. You can stop at any time. Reopening the notebook and running cell 1 shows `[RESUME]` and the next unfinished item.
7. Work alone. Do not discuss items with the other rater or look up model outputs.
8. Return: send the whole `results/` folder to the study author (daily, and when finished). Do not edit it.

This folder contains {n} items. Stage {stage} only. Stage 2 (90 items) arrives later as a separate folder: only after
all your Stage 1 answers are complete, and an item opens only after at least {gap} hours have passed since you last
reviewed it in Stage 1. Your Stage 1 answers are locked first; changes you make to Stage 1 later are kept separately.
"""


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


def build_bundle(root, rater, stage, label, sample_sha, items, claim_text, packets, not_before=None,
                 policy=None):
    """items = [claim dicts] in display order. Returns the private key."""
    pol = POLICY[stage]
    recs = []
    for c in items:
        ev = packets[c["claim_id"]][pol]
        if ev is None:
            raise SystemExit(f"[FAIL] no {pol} packet for a sampled claim")
        rec = {"item_id": item_id(sample_sha, c["claim_id"], stage), "claim": claim_text[c["claim_id"]],
               "evidence": ev, "packet_sha256": hashlib.sha256(ev.encode("utf-8")).hexdigest()}
        if not_before:
            rec["not_before"] = not_before[c["claim_id"]]
        recs.append(rec)
    items_bytes = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs).encode("utf-8")
    bundle_id = hashlib.sha256(f"{sample_sha}|{rater}|{label}|{sha_b(items_bytes)}".encode()).hexdigest()[:12]
    meta = {"schema": "round2-rater-v1", "rater": rater, "stage": stage, "release": label, "bundle_id": bundle_id,
            "items_sha256": sha_b(items_bytes), "n_items": len(recs), "evidence_policy": pol}
    if policy:
        meta["release_policy"] = policy
        meta["min_gap_hours"] = GAP_H
    d = Path(root) / "rater_bundles" / f"rater_{rater}" / label
    write_once(d / "data" / "items.jsonl", items_bytes)
    write_once(d / "bundle.json", json.dumps(meta, indent=1).encode("utf-8"))
    write_once(d / "helper" / "round2_rater.py", (HERE / "rater_helper" / "round2_rater.py").read_bytes())
    write_once(d / "notebooks" / "round2_claim_evidence_evaluation.ipynb",
               json.dumps(notebook(rater, stage), indent=1).encode("utf-8"))
    write_once(d / "README.md", README.format(rater=rater, stage=stage, n=len(recs), release=label, gap=GAP_H).encode("utf-8"))
    write_once(d / "GUIDE.md", training_guide(GUIDE.read_text(encoding="utf-8")).encode("utf-8"))
    (d / "results").mkdir(exist_ok=True)
    key = {"rater": rater, "stage": stage, "release": label, "bundle_id": bundle_id, "sample_sha256": sample_sha,
           "policy": pol,
           "items": {r["item_id"]: {"claim_id": c["claim_id"], "packet_sha256": r["packet_sha256"], "position": n,
                                    "panel": c["panel_stage2"]} for n, (r, c) in enumerate(zip(recs, items))}}
    write_once(Path(root) / "keys" / f"key_rater_{rater}_{label}.json", json.dumps(key, indent=1).encode("utf-8"))
    print(f"[OK] rater {rater} {label}: {len(recs)} items -> {d} (bundle {bundle_id})")
    return key


def load_inputs(sample_path, recon, packets=None, claim_text=None):
    raw = Path(sample_path).read_bytes()
    sample = json.loads(raw)
    if packets is None:
        packets = {}
        for x in open(Path(recon) / "packets_v4.jsonl", encoding="utf-8"):
            r = json.loads(x)
            packets[r["claim_id"]] = r
    if claim_text is None:
        from build_run_manifests import claim_texts
        claim_text = claim_texts()
    return sha_b(raw), sample, packets, claim_text


def stage1(sample_path, recon, root, packets=None, claim_text=None):
    sample_sha, sample, packets, claim_text = load_inputs(sample_path, recon, packets, claim_text)
    keys = {}
    for rater in RATERS:
        cl = sample["claims"][:]
        rng = random.Random(f"{SEED}|{sample_sha}|{rater}|stage1")
        first = [c for c in cl if c["panel_stage2"]]
        rest = [c for c in cl if not c["panel_stage2"]]
        rng.shuffle(first)
        rng.shuffle(rest)
        keys[rater] = build_bundle(root, rater, 1, "stage1", sample_sha, first + rest, claim_text, packets)
    return keys


def stage2(sample_path, recon, root, rater, store_con, at=None, packets=None, claim_text=None):
    import label_store as ls
    if ls.MIN_GAP.total_seconds() != GAP_H * 3600:
        raise SystemExit("[FAIL] GAP_H differs from label_store.MIN_GAP")
    at = at or datetime.now().astimezone()
    sample_sha, sample, packets, claim_text = load_inputs(sample_path, recon, packets, claim_text)
    panel = [c for c in sample["claims"] if c["panel_stage2"]]
    released = set()
    kdir = Path(root) / "keys"
    for k in sorted(kdir.glob(f"key_rater_{rater}_stage2_r*.json")):
        released |= {v["claim_id"] for v in json.loads(k.read_text(encoding="utf-8"))["items"].values()}
    if store_con.execute("SELECT 1 FROM stage1_snapshots WHERE rater=?", (rater,)).fetchone() is None:
        print(f"[WARN] rater {rater}: Stage 1 is not complete and locked; no Stage-2 release")
        return None
    elig = ls.stage2_eligible(store_con, rater, [c["claim_id"] for c in panel], at)
    todo = [c for c in panel if c["claim_id"] in elig and c["claim_id"] not in released]
    if not todo:
        print(f"[OK] rater {rater}: no unreleased Stage-2 item has cleared {GAP_H} hours since its latest Stage-1 review")
        return None
    rel = len(list(kdir.glob(f"key_rater_{rater}_stage2_r*.json"))) + 1
    random.Random(f"{SEED}|{sample_sha}|{rater}|stage2|r{rel}").shuffle(todo)
    waiting = len(panel) - len(released) - len(todo)
    print(f"[OK] rater {rater}: releasing {len(todo)} eligible items" + (f"; {waiting} still inside {GAP_H} hours"
                                                                            if waiting else " (all remaining)"))
    return build_bundle(root, rater, 2, f"stage2_r{rel}", sample_sha, todo, claim_text, packets,
                        not_before={c["claim_id"]: elig[c["claim_id"]] for c in todo}, policy=ls.RELEASE_POLICY)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stage1", "stage2"])
    ap.add_argument("--sample", required=True)
    ap.add_argument("--recon", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--rater", choices=RATERS)
    a = ap.parse_args()
    if a.cmd == "stage1":
        stage1(a.sample, a.recon, a.root)
    else:
        import label_store as ls
        con = ls.connect(Path(a.root) / "store" / "labels.sqlite")
        key1 = json.loads((Path(a.root) / "keys" / f"key_rater_{a.rater}_stage1.json").read_text(encoding="utf-8"))
        ls.lock_stage1(con, a.rater, key1)
        stage2(a.sample, a.recon, a.root, a.rater, con)


if __name__ == "__main__":
    main()
