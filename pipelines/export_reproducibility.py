"""Reproducibility supplement (revision T6, R1.6). No LLM.

Writes a Markdown supplement whose prompts, schema, normalisation rules and checks are exported from the code that
produced the paper's results, so the text cannot drift from the implementation. Values that are not stored in code
(training settings, split overlap) are taken from the sources named next to them.

Output: results/reproducibility/supplement_reproducibility_<timestamp>.md
"""
import importlib.metadata as md
import inspect
import json
import platform
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipelines"))

from rq2_fair_baselines import JUDGE, JUDGE_SYSTEM, REASONER, judge_prompt  # noqa: E402
from split_artifacts import add_split_args, artifacts  # noqa: E402
from src.normalizer import BGLNormalizer, HDFSNormalizer, LogNormalizer  # noqa: E402
from src.prompt_builder import TRACE_SCHEMA, get_explanation_prompt_template, get_system_prompt  # noqa: E402
from src.retriever import BM25Retriever  # noqa: E402
from src.verifier import Verifier  # noqa: E402

OUT_DIR = ROOT / "results" / "reproducibility"
STORE = {"BGL": ROOT / "results" / "evidence_store_BGL.json", "HDFS": ROOT / "results_HDFS" / "evidence_store_HDFS.json"}
PATTERNS = {"BGL": ROOT / "patterns" / "bgl_patterns.json", "HDFS": ROOT / "patterns" / "hdfs_patterns.json"}
PACKAGES = ["torch", "numpy", "scikit-learn", "scipy", "pandas", "tiktoken", "linformer", "rank-bm25", "openai",
            "matplotlib"]
# Measured 2026-09-30 with thesis/revision_tools/overlap_{bgl,hdfs}.py (labels only); see REVISION_HANDBOOK C1.
SPLIT_OVERLAP = [("BGL, all", 71221, 49802, 10768, 10651), ("BGL, anomalous", 5854, 4121, 893, 840),
                 ("HDFS, all", 86260, 60453, 12853, 12954), ("HDFS, anomalous", 2526, 1738, 384, 404)]


def fence(text, lang=""):
    return [f"```{lang}", text.rstrip("\n"), "```", ""]


def patterns_table(pats):
    rows = ["| # | Regular expression | Replacement |", "|---|---|---|"]
    for i, (p, r) in enumerate(pats, 1):
        rows.append(f"| {i} | `{p.replace('|', '&#124;')}` | `{r}` |")
    return rows + [""]


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Export the reproducibility supplement")
    add_split_args(ap, per_dataset_run_dirs=False)
    args = ap.parse_args()
    for ds in ("BGL", "HDFS"):
        art = artifacts(ds, args.split_protocol)
        STORE[ds], PATTERNS[ds] = art["evidence_store"], art["patterns"]
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    out = ["# Supplementary material: reproducibility details", "",
           f"Generated {datetime.now():%Y-%m-%d} from repository commit `{sha}` by `pipelines/export_reproducibility.py`. "
           "Prompts, schema, normalisation rules and checks below are exported from the code that produced the results.",
           ""]

    # S1 software and hardware
    out += ["## S1. Software and hardware", "", f"- Python {platform.python_version()}"]
    for p in PACKAGES:
        try:
            out.append(f"- {p} {md.version(p)}")
        except md.PackageNotFoundError:
            out.append(f"- {p}: not installed")
    out += ["- GPU: NVIDIA GeForce RTX 4080 Laptop GPU (12 GB) for Screener training and inference",
            f"- Reasoner LLM: OpenAI `{REASONER['model']}` (API; listed as deprecated by the provider in October 2026)",
            f"- Faithfulness judge: OpenAI `{JUDGE['model']}` (API)", ""]

    # S2 data and splits
    out += ["## S2. Data, sessions and splits", "",
            "- Datasets: BGL and HDFS from LogHub (`BGL.log`, `HDFS.log`, `anomaly_label_HDFS.csv`).",
            "- Sessions: BGL fixed windows of 10 lines with step 10 (a window is anomalous if any line carries an alert "
            "label); HDFS one session per `block_id` with the LogHub block label.",
            "- Two stratified 70/15/15 splits of the same sessions are used:",
            "  1. **Screener split** (training, validation and the detection results of Section 4.2): "
            "`sklearn.model_selection.train_test_split(..., stratify=labels, random_state=42)` "
            "(`screener_training/allinlog_*_inMem_GPT4BPE.ipynb`, reproduced by `pipelines/*_screener.py`).",
            "  2. **Reasoner split** (evidence store, explained sessions, RQ1-RQ3): `src/data_loader.py`, stratified "
            "with `random.seed(42); random.shuffle(...)` per class.",
            "- The Screener was trained before the Reasoner pipeline and is used as a frozen detector. The two splits "
            "are independent partitions, so most Reasoner test sessions belong to the Screener's training split:", ""]
    out += ["| Reasoner test sessions | n | in Screener train | in Screener val | in Screener test |", "|---|---|---|---|---|"]
    for name, n, tr, va, te in SPLIT_OVERLAP:
        out.append(f"| {name} | {n:,} | {tr:,} ({tr / n:.1%}) | {va:,} ({va / n:.1%}) | {te:,} ({te / n:.1%}) |")
    out += ["",
            "- Consequences: the evidence store (Reasoner train) and the explained sessions (Reasoner test) are disjoint, "
            "so retrieval and explanation are evaluated without leakage. The Screener's predictions and margins on the "
            "Reasoner test sessions are mostly computed on sessions it was trained on; this affects only which sessions "
            "are explained (near-ceiling detection) and the margin-based gating of RQ3. The chronological-split "
            "analysis (Section 4.2 / 4.6) uses a Screener trained and evaluated on one consistent chronological split.",
            ""]

    # S3 Screener
    out += ["## S3. Screener (AllLinLog) configuration", "",
            "Source: training notebooks `screener_training/allinlog_BGL_inMem_GPT4BPE.ipynb` and "
            "`allinlog_HDFS_inMEM_GPT4BPE.ipynb`; checkpoints `best_model/best_model_20250724_072857.pth` (BGL) and "
            "`best_model_HDFS/best_model_HDFS20250804_201746.pth` (HDFS).", "",
            "| Setting | BGL | HDFS |", "|---|---|---|",
            "| Tokeniser | GPT-4 BPE (`tiktoken` cl100k_base) on raw lines, no log parsing, no text cleaning (`clean_log = False`) | same |",
            "| Maximum sequence length (position embeddings of the checkpoint; no BGL / HDFS session is longer, so "
            "no input is truncated; checked 2026-10-29 over all 474,796 / 575,061 sessions) | 2,549 tokens | 15,166 tokens |",
            "| Encoder | 1 Linformer layer, 4 heads, embedding 128, feed-forward 128, k = 32 | same |",
            "| Dropout | 0.5 | 0.4 |",
            "| Minority oversampling ratio (beta) | 0.4 | 0.4 |",
            "| Loss | weighted cross-entropy, class weights [1.0, 4.0] | same |",
            "| Optimiser | AdamW, lr 5e-4, weight decay 1e-2, eps 1e-8; ReduceLROnPlateau (factor 0.1) | same |",
            "| Batch size / max epochs / early-stopping patience | 8 / 50 / 30 | 8 / 50 / 30 |",
            "| Split seed | 42 | 42 |", ""]

    # S4 evidence store and retrieval
    out += ["## S4. Evidence store, normalisation and retrieval", ""]
    for ds in ("BGL", "HDFS"):
        docs = json.load(open(STORE[ds], encoding="utf-8"))["documents"]
        c = Counter(d["metadata"].get("label") for d in docs)
        cards = len(json.load(open(PATTERNS[ds], encoding="utf-8")))
        out.append(f"- {ds}: {len(docs):,} training sessions in the evidence store ({c.get(1, 0):,} anomalous, "
                   f"{c.get(0, 0):,} normal); {cards} signature pattern cards from `{PATTERNS[ds].relative_to(ROOT)}` are "
                   "added to the BM25 index but are never returned as E1-E5.")
    sig = inspect.signature(BM25Retriever.__init__)
    out += [f"- Retrieval: BM25 (`rank_bm25.BM25Okapi`, k1 = {sig.parameters['k1'].default}, "
            f"b = {sig.parameters['b'].default}) over normalised session text; mixed retrieval returns the top 4 "
            "anomalous sessions (E1-E4) and the top normal session (E5) for each query (notebook 06: "
            "`TOP_K_ANOMALY = 4`, `TOP_K_NORMAL = 1`); no sampling of normal documents.", "",
            "### S4.1 Normalisation rules applied to every line (all datasets)", ""]
    out += patterns_table(LogNormalizer.PATTERNS)
    out += ["### S4.2 Additional BGL rules", ""] + patterns_table(BGLNormalizer.BGL_PATTERNS)
    out += ["### S4.3 Additional HDFS rules", ""] + patterns_table(HDFSNormalizer.HDFS_PATTERNS)
    out += ["### S4.4 HDFS structural summary (appended as the last line of each HDFS session)", ""]
    out += fence(inspect.getsource(HDFSNormalizer.structural_summary), "python")
    out += ["### S4.5 Signature normalisation", "", "BGL:", ""] + fence(inspect.getsource(BGLNormalizer.normalize_signature), "python")
    out += ["HDFS:", ""] + fence(inspect.getsource(HDFSNormalizer.normalize_signature), "python")

    # S5 prompts
    out += ["## S5. Reasoner prompts and output schema", "",
            f"LLM settings: `{REASONER['model']}`, temperature {REASONER['temperature']}, JSON mode, at most 2,048 "
            "completion tokens, 120 s timeout, one request per explained session, no prompt caching.", "",
            "Prompt assembly (`src/prompt_builder.py`, `PromptBuilder.build_prompt`): the system prompt is fixed per "
            "dataset. The user prompt contains the Screener's anomaly probability and margin, the query session E0 with "
            "line numbers (BGL: raw lines; HDFS: normalised lines followed by the structural summary line), and the "
            "retrieved sessions E1-E5 as normalised text with line numbers. Length limits (100,000 characters for E0 "
            "with head-and-tail truncation, 50,000 characters per retrieved session) were never reached in the full runs "
            "(longest E0 3,612 / 6,768 characters and longest retrieved session 3,969 / 7,724 characters for BGL / "
            "HDFS; checked 2026-10-29), so no prompt input was truncated.", ""]
    for ds in ("BGL", "HDFS"):
        out += [f"### S5.{1 if ds == 'BGL' else 2} System prompt ({ds})", ""] + fence(get_system_prompt(ds))
    for ds in ("BGL", "HDFS"):
        out += [f"### S5.{3 if ds == 'BGL' else 4} User prompt template ({ds})", ""] + fence(get_explanation_prompt_template(ds))
    out += ["### S5.5 Trace schema (JSON)", ""] + fence(json.dumps(TRACE_SCHEMA, indent=2), "json")

    # S6 verifier
    out += ["## S6. Verifier", "",
            "The canonical full runs used `Verifier(min_keyword_match_ratio=0.0)` (notebook 06); "
            "`pipelines/explain_all.py` uses 0.15. Only FAIL outcomes decide VPR; the threshold affects a WARNING only.", "",
            "| Check | Outcome on violation |", "|---|---|",
            "| Required fields present (prediction, summary, claims) | FAIL |",
            "| Every referenced evidence identifier is in the prompt | FAIL |",
            "| At least 80% of claims cite evidence | FAIL |",
            "| Every span is well formed and within the line range of its evidence | FAIL |",
            "| Signature present, not UNKNOWN, in COMPONENT__ERROR_TYPE format | FAIL |",
            "| Cited query lines contain a severity cue when the session has non-INFO severity lines | FAIL |",
            "| Claim keywords occur in the cited evidence document / cited lines | WARNING |",
            "| Claims shorter than 10 characters; claims without spans | WARNING |",
            "| Count consistency of quoted messages (`check_counts=True`, added in the revision; off in the full run) | WARNING |",
            "", "Severity keywords:", ""] + fence(", ".join(Verifier.SEVERITY_KEYWORDS))

    # S7 judge
    jt = judge_prompt("{claim}", "{cited lines}")
    out += ["## S7. Faithfulness judge", "",
            f"`{JUDGE['model']}`, temperature {JUDGE['temperature']}; one request per claim. The judge receives only the "
            "raw log lines cited by the claim, joined without source labels; structural summary lines are not part of the "
            "raw logs and are therefore never shown. A claim that cites an identifier absent from the prompt is scored "
            "NO without a request. The answer is YES if it starts with YES.", "",
            "System message:", ""] + fence(JUDGE_SYSTEM) + ["User message:", ""] + fence(jt)

    # S8 gating, statistics, human evaluation
    out += ["## S8. Gating, statistics and human evaluation", "",
            "- Uncertainty u = 1 - margin of the Screener; Novelty n = 1 - bm25_max / max(bm25_max); Combined = "
            "average of the two (alpha = 0.5); budgets B in {0.1, 0.2, 0.5}.",
            "- Random baseline: 1,000 seeds; empirical one-sided p-values, Holm correction over budgets; bootstrap 95% CIs "
            "for the deterministic strategies (`pipelines/rq3_gating_independent.py`).",
            "- Paired comparisons of conditions: per-session faithfulness, bootstrap 95% CI (10,000 resamples, seed 42), "
            "Wilcoxon signed-rank test, Holm correction within dataset (`pipelines/rq2_fair_summary.py`).",
            "- Human evaluation: 50 sessions per dataset (stratified random sample, seed 42), rubric v1: correctness, "
            "completeness and evidence grounding on 1-5, actionable Y/N; three raters (the author and two independent "
            "raters), same instrument, no access to other ratings; Krippendorff's alpha (ordinal) and Gwet's AC1/AC2 "
            "(`pipelines/rq1_inter_rater.py`).", ""]

    # S9 artefacts
    out += ["## S9. Frozen inputs and scripts", "",
            "| Result | Script (no LLM) | Frozen input |", "|---|---|---|",
            "| RQ1 tables | `pipelines/rq1_explanation_quality.py`, `rq1_inter_rater.py` | `inputs/rq1/` |",
            "| Verifier stress test, count check | `pipelines/rq1_verifier_stress_test.py`, `rq1_count_check.py` | `inputs/FullRunExplained/` |",
            "| RQ2 and fair baselines | `pipelines/rq2_rag_ablation.py`, `rq2_fair_summary.py` | `inputs/rq2/`, `results/rq2_fair/` |",
            "| RQ3 gating | `pipelines/rq3_cost_quality_gating.py`, `rq3_gating_independent.py`, `rq3_gating_mix_shift.py` | `inputs/rq3/` |",
            "| Overhead, case studies | `pipelines/cost_overhead.py`, `fig_case_studies.py` | `inputs/FullRunExplained/` |",
            "| Reasoner runs (calls the LLM) | `notebooks/06_full_run.ipynb`, `pipelines/rq2_fair_baselines.py` | - |", ""]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = "" if args.split_protocol == "legacy" else f"{args.split_protocol}_"
    path = OUT_DIR / f"supplement_reproducibility_{tag}{datetime.now():%Y%m%d_%H%M%S}.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"[OK] {path.relative_to(ROOT)}  ({len(out)} lines)")


if __name__ == "__main__":
    main()
