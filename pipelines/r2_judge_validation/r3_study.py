"""
Round 3 (task T9, inventory decisions 3 and 15): judge-validation human study with the CLARIFIED guide.

Runs the version-2 study code (v2/prepare_v2.py and its modules, unchanged) with Round 3 settings:
  - raters A and B (all 350 Stage-1 + 90 Stage-2 views each) and adjudicator C (disagreements only, blind first),
    the same people as in Round 2;
  - the rater guide is the confirmed version-2 rendering (GUIDE_RENDER_CONFIRMED_SHA256, unchanged);
  - the 440 views are built from the Round 3 frozen sample (results/r3_judge_validation/sample/sample.json) and the
    Round 3 packets (results/r3_judge_validation/<recon>/packets_v4.jsonl): Stage 1 = JS-cited-v4, Stage 2 =
    JA-gen-v4 for the 90 HDFS RAG-on panel claims, exactly the evidence policies of Round 2;
  - own study version, seed, item-ID prefix, release names, root and store, so nothing of Round 2 is read for writing.

Every command of prepare_v2.py is available with the same arguments, for example:
  python pipelines/r2_judge_validation/r3_study.py verify-sources
  python pipelines/r2_judge_validation/r3_study.py register
  python pipelines/r2_judge_validation/r3_study.py stage1
  python pipelines/r2_judge_validation/r3_study.py check-release --plan <keys/plans/plan_*.json>
"""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE / "v2"))
sys.path.insert(0, str(HERE))

import config_v2 as cfg  # noqa: E402

R3 = REPO / "results/r3_judge_validation"
R3_RECON = R3 / "20261207_094731"
R3_SAMPLE = R3 / "sample/sample.json"

# Overrides BEFORE the other version-2 modules are imported (some bind config values as defaults at import time)
cfg.STUDY_VERSION = "r3-clarified-20261207"
cfg.RATERS = ("A", "B")
cfg.ADJUDICATOR = "C"
cfg.OLD_CODES = ()
cfg.SEED = 20261207
cfg.ITEM_PREFIX = "R3S"
cfg.RELEASE_STAGE1 = "r3_stage1"
cfg.RELEASE_STAGE2 = "r3_stage2_r{n}"
cfg.V2_ROOT = R3 / "annotation"
cfg.V2_STORE_NAME = "labels_r3.sqlite"
cfg.V1_RECON = R3_RECON
cfg.V1_SAMPLE = R3_SAMPLE

import sources_v2 as src  # noqa: E402
from build_run_manifests import configure_round3, claim_texts  # noqa: E402

SAMPLE_FIELDS = src.SAMPLE_FIELDS


def round3_views(_v1_ann, sample_path, raters=None, expected=None):
    """The 440 Round 3 views, in the structure of sources_v2.load_original_views (no original item IDs)."""
    raw = Path(sample_path).read_bytes()
    sample = json.loads(raw)
    packets = {}
    for x in open(R3_RECON / "packets_v4.jsonl", encoding="utf-8"):
        r = json.loads(x)
        packets[r["claim_id"]] = r
    configure_round3()
    texts = claim_texts()
    views = []
    for c in sample["claims"]:
        claim = texts[c["claim_id"]]
        for stage, pol in ((1, "JS-cited-v4"), (2, "JA-gen-v4")):
            if stage == 2 and not c["panel_stage2"]:
                continue
            ev = packets[c["claim_id"]][pol]
            if ev is None:
                raise SystemExit(f"[FAIL] {c['claim_id']}: no {pol} packet")
            views.append({"view_id": f"S{stage}|{c['claim_id']}", "stage": stage, "claim_id": c["claim_id"],
                          "original_item_id": None, "claim": claim, "evidence": ev,
                          "packet_sha256": hashlib.sha256(ev.encode("utf-8")).hexdigest(),
                          "claim_sha256": hashlib.sha256(claim.encode("utf-8")).hexdigest(),
                          **{f: c[f] for f in SAMPLE_FIELDS}})
    s1 = {v["claim_id"]: v for v in views if v["stage"] == 1}
    if any(v["stage"] == 2 and s1[v["claim_id"]]["packet_sha256"] == v["packet_sha256"] for v in views):
        raise SystemExit("[FAIL] a Stage-2 view equals its Stage-1 evidence")
    views.sort(key=lambda v: (v["stage"], v["view_id"]))
    prov = {"sample_sha256": hashlib.sha256(raw).hexdigest(), "n_views": len(views),
            "n_stage1": sum(v["stage"] == 1 for v in views), "n_stage2": sum(v["stage"] == 2 for v in views),
            "files": {str(R3_SAMPLE.relative_to(REPO)): hashlib.sha256(raw).hexdigest(),
                      str((R3_RECON / "packets_v4.jsonl").relative_to(REPO)):
                          hashlib.sha256((R3_RECON / "packets_v4.jsonl").read_bytes()).hexdigest()}}
    if expected is not None and (prov["n_stage1"], prov["n_stage2"], prov["n_views"]) != tuple(expected):
        raise SystemExit(f"[FAIL] view counts {prov['n_stage1']}/{prov['n_stage2']}/{prov['n_views']} differ from "
                         f"{expected}")
    return views, prov


src.load_original_views = round3_views

import prepare_v2  # noqa: E402

if __name__ == "__main__":
    prepare_v2.main()
