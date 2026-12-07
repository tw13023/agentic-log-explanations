"""
Round-2 judge validation: portable adjudication notebook bundle for an independent third person
(plan 24.2 C2, 24.6 step 5; author decision 2026-11-17: third-person adjudication, blind answer first).

Freezes the disagreement set of one stage from BOTH raters' locked snapshots (label_store.freeze_disagreements) and
writes a portable bundle that can be sent to the adjudicator:
  <annotation root>/adjudication/adjudicator_<ADJ>/stage<k>_<set_id>/
    bundle.json, data/items.jsonl (claim + exact evidence only), data/rater_answers.b64 (both raters' locked labels,
    rationales and notes; base64 so that they are not read by accident; shown by the notebook only after the blind
    answer of that item is saved), helper/{round2_rater.py, round2_adjudicator.py},
    notebooks/round2_adjudication.ipynb (outputs cleared), README.md, GUIDE.md (training version), results/ (empty)
No claim ID, condition name or judge decision. Seeded order (not grouped by condition). Python standard library only.

Import the returned results/ with label_store.import_adjudication_return (idempotent).

Usage:
  python make_adjudication_bundle.py --root <annotation root> --stage 1 [--adjudicator C]
"""

import argparse
import base64
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import label_store as ls  # noqa: E402
from make_notebook_bundles import GUIDE, training_guide, write_once  # noqa: E402

SEED = 20261117


def bundle_items(root, rater, stage):
    """{item_id: item} from all of a rater's bundles of a stage (stage1, or stage2_r1, stage2_r2, ...)."""
    out = {}
    pat = "stage1" if stage == 1 else "stage2_r*"
    for d in sorted((Path(root) / "rater_bundles" / f"rater_{rater}").glob(pat)):
        for line in (d / "data" / "items.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                it = json.loads(line)
                out[it["item_id"]] = it
    return out


def notebook(adj, set_id, stage):
    def md(src):
        return {"cell_type": "markdown", "metadata": {}, "source": src}

    def code(src):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}
    cells = [
        md(f"# Round-2 adjudication - stage {stage}, set {set_id}\n\n"
           "Each item is a claim on which two independent raters gave different answers. Apply the rules in "
           "`GUIDE.md`: does the supplied evidence support every material proposition of the claim?\n\n"
           "Two steps per item:\n\n"
           "1. **Blind answer.** Cell 2 shows only the claim and the evidence. Decide on your own and save with "
           "cell 3. You cannot see the raters' answers yet.\n"
           "2. **Final decision.** Cell 4 then shows both raters' answers and reasons next to yours. Decide finally "
           "and save with cell 5. After cell 4, your blind answer for that item can no longer be changed.\n\n"
           "Every save is written to `results/` immediately; reopening continues where you stopped (`[RESUME]`)."),
        code("# 1. Setup (run once per session): set ADJUDICATOR_ID to the code you were given\n"
             "ADJUDICATOR_ID = \"CHANGE_ME\"   # e.g. \"C\"\n"
             "assert ADJUDICATOR_ID != \"CHANGE_ME\", \"Please set ADJUDICATOR_ID first (for example \\\"C\\\").\"\n"
             "import sys\n"
             "from pathlib import Path\n"
             "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
             "sys.path.insert(0, str(ROOT / 'helper'))\n"
             "from round2_adjudicator import Adjudicator\n"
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
        c["id"] = f"round2-adj-cell-{i}"
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


README = """# Round-2 adjudication: operating instructions (adjudicator {adj}, stage {stage})

You decide {n} claims on which two independent raters gave different answers.

1. Copy this whole folder to your computer. You need Python 3.8+ with Jupyter (JupyterLab, Notebook or VS Code with
   the Jupyter extension). No other package, API key, GPU or repository is needed.
2. Read `GUIDE.md` (the rules and training examples the raters used) before the first item.
3. Open `notebooks/round2_adjudication.ipynb` from this folder with a Python 3 kernel. In cell 1 set
   `ADJUDICATOR_ID = "{adj}"` and run it once; it stops if this folder belongs to someone else.
4. For each item:
   a. Cell 2 shows the claim and the complete evidence. Decide on your own whether the evidence supports every
      material proposition of the claim, and save with cell 3 (label, reason, supporting or missing evidence).
   b. Cell 4 then shows both raters' answers and reasons next to yours. Make your final decision and save it with
      cell 5 (label and reason). You may keep or change your answer; if you change it, say why.
   After cell 4 your blind answer for that item is fixed. Final decisions can be revised: show the item again with
   `a.show('<item ID>')`, run cells 4 and 5; the latest decision counts and earlier ones are kept.
5. Every save is written at once to `results/adjudication_{adj}_{set_id}.jsonl`. You can stop at any time; reopening
   the notebook and running cell 1 shows `[RESUME]`.
6. Work alone. Do not discuss items with the raters or anyone else, do not look up model outputs, and do not open the
   files in `data/` directly. If you use a translation tool, tell the study author which one.
7. Return: send the whole `results/` folder to the study author (when finished, or daily). Do not edit it.
"""


def build(root, stage, con, adjudicator="C", raters=("A", "B")):
    items = {r: bundle_items(root, r, stage) for r in raters}
    set_id, sheet = ls.freeze_disagreements(con, stage, raters, items=items[raters[0]])
    pub, answers = [], {}
    for row in sheet:
        other = items[raters[1]].get(row["item_id"])
        if other is None or other["evidence"] != row["evidence"] or other["claim"] != row["claim"]:
            raise SystemExit(f"[FAIL] item {row['item_id']}: the raters' bundles differ")
        pub.append({"item_id": row["item_id"], "claim": row["claim"], "evidence": row["evidence"],
                    "packet_sha256": hashlib.sha256(row["evidence"].encode("utf-8")).hexdigest()})
        answers[row["item_id"]] = {r: {"label": row[f"label_{r}"], "rationale": row[f"rationale_{r}"],
                                       "evidence_notes": row[f"evidence_notes_{r}"]} for r in raters}
    random.Random(f"{SEED}|{set_id}|adjudication").shuffle(pub)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pub).encode("utf-8")
    enc = base64.b64encode(json.dumps(answers, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    meta = {"schema": "round2-adjudication-v2", "adjudicator": adjudicator, "set_id": set_id, "stage": stage,
            "raters": list(raters), "n_items": len(pub), "items_sha256": hashlib.sha256(data).hexdigest(),
            "rater_answers_sha256": hashlib.sha256(enc).hexdigest()}
    d = Path(root) / "adjudication" / f"adjudicator_{adjudicator}" / f"stage{stage}_{set_id}"
    write_once(d / "data" / "items.jsonl", data)
    write_once(d / "data" / "rater_answers.b64", enc)
    write_once(d / "bundle.json", json.dumps(meta, indent=1).encode("utf-8"))
    for f in ("round2_rater.py", "round2_adjudicator.py"):
        write_once(d / "helper" / f, (HERE / "rater_helper" / f).read_bytes())
    write_once(d / "notebooks" / "round2_adjudication.ipynb",
               json.dumps(notebook(adjudicator, set_id, stage), indent=1).encode("utf-8"))
    write_once(d / "README.md", README.format(adj=adjudicator, stage=stage, set_id=set_id, n=len(pub)).encode("utf-8"))
    write_once(d / "GUIDE.md", training_guide(GUIDE.read_text(encoding="utf-8")).encode("utf-8"))
    (d / "results").mkdir(exist_ok=True)
    print(f"[OK] stage {stage}: {len(pub)} disagreements -> {d}")
    return d, set_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
    ap.add_argument("--adjudicator", default="C")
    a = ap.parse_args()
    con = ls.connect(Path(a.root) / "store" / "labels.sqlite")
    build(a.root, a.stage, con, a.adjudicator)


if __name__ == "__main__":
    main()
