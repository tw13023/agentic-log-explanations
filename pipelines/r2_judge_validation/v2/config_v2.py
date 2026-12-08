"""
Round-2 version-2 (clarified-guide, fresh-cohort) human evaluation: fixed identifiers and paths (action plan 28.5,
29, 30). Everything here is separate from the original (version-1) study: other rater codes, store file, folders,
item-ID prefix, release names, seed and release-policy name. Nothing in version 1 is read for writing.
"""

from datetime import timedelta
from pathlib import Path

STUDY_VERSION = "r2-clarified-v2-20261120"
RATERS = ("D", "E")                 # two NEW independent raters, all 440 views each (plan 30.1)
ADJUDICATOR = "F"                    # NEW independent adjudicator, disagreements only, blind answer first
OLD_CODES = ("A", "B", "C")          # version-1 people; refused as version-2 codes
SEED = 20261121                      # proposed in plan 28.5 ("seed 20261121 plus version/rater/stage")
RELEASE_POLICY = "v2-24h-20261120"   # complete+locked NEW Stage 1, then >= 24 h per item since NEW Stage-1 review
MIN_GAP = timedelta(hours=24)
GAP_H = 24
ITEM_PREFIX = "V2S"                  # opaque item IDs V2S1-xxxxxxxxxxxx / V2S2-xxxxxxxxxxxx (v1 used S1-/S2-)
EXPECTED_VIEWS = (350, 90, 440)        # real source universe: Stage 1, Stage 2, total (plan 32.4 G1)
RELEASE_STAGE1 = "v2_stage1"
RELEASE_STAGE2 = "v2_stage2_r{n}"
EVIDENCE_POLICY = {1: "JS-cited-v4", 2: "JA-gen-v4"}  # private key metadata only; never written into a bundle

HERE = Path(__file__).resolve().parent
PKG = HERE.parent                    # pipelines/r2_judge_validation
REPO = PKG.parents[1]
V1_ANN = REPO / "results/r2_judge_validation/annotation"            # original study, read-only source
V1_STORE = V1_ANN / "store/labels.sqlite"
V1_SAMPLE = REPO / "results/r2_judge_validation/sample/sample.json"
V1_RECON = REPO / "results/r2_judge_validation/20261116_211315"
V2_ROOT = REPO / "results/r2_judge_validation/v2_clarified/annotation"  # proposed; not created by tests
V2_STORE_NAME = "labels_v2.sqlite"
GUIDE_DRAFT = REPO / "thesis/revision_notes/round2_annotation_guide_clarified_draft_20261120.md"
GUIDE_DRAFT_SHA256 = "8b4192c78465bf40b05bbf00027d67ac7595f11077c85c9d8d9e4497815adc86"  # plan 26.16
# Render-2 CONFIRMED by the Architect in plan 34.3 (file round2_annotation_guide_v2_rater_PROPOSED_20261120_r2.md).
GUIDE_RENDER_CONFIRMED_SHA256 = "fcc01bacf122f5cdb3537998ce175c8b5f5bc6e2dc9590fdfb2cab01dfcbbb74"
# Frozen v2 analysis specification (plan 34.4); no analysis is authorised by this pin.
ANALYSIS_SPEC = REPO / "thesis/revision_notes/round2_v2_analysis_spec_FROZEN_20261120.md"
ANALYSIS_SPEC_ID = "r2-v2-human-analysis-spec-1.0-FROZEN-20261120"
ANALYSIS_SPEC_SHA256 = "81c904b1f1527f64107966c93691c90a422eee37f8dd6b831477c512768b2a1b"
V1_RATER_HELPER = PKG / "rater_helper" / "round2_rater.py"           # shipped unchanged (generic, RATER_ID-checked)
V2_ADJ_HELPER = HERE / "helper" / "round2_adjudicator_v2.py"
