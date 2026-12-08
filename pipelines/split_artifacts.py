"""Artifact paths per split protocol, shared by the RQ scripts.

"legacy" points at the frozen Round 1/2 artifacts (canonical full runs, legacy evidence stores, cards, BM25 caches).
"screener" and "chrono" (R3.2) point at a Round 3 run directory written by `pipelines/explain_all.py` and at the unified-split evidence
store and signature cards. Scripts default to "legacy" so that the published numbers stay reproducible.
"""

from pathlib import Path
from typing import Dict, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
PROTOCOLS = ("legacy", "screener", "chrono")
RESULTS_DIR = {"BGL": REPO_ROOT / "results", "HDFS": REPO_ROOT / "results_HDFS"}

_LEGACY_FULL_RUN = {
    "BGL": REPO_ROOT / "inputs" / "FullRunExplained" / "explanations_BGL_20260313_002116.jsonl",
    "HDFS": REPO_ROOT / "inputs" / "FullRunExplained" / "explanations_HDFS_20260311_230513.jsonl",
}


def artifacts(dataset: str, protocol: str = "legacy", run_dir: Optional[str] = None) -> Dict[str, Path]:
    """Paths of the full-run JSONL, evidence store, signature cards, BM25 novelty scores and Screener outputs."""
    ds = dataset.upper()
    if protocol == "legacy":
        return {
            "full_run": _LEGACY_FULL_RUN[ds],
            "evidence_store": RESULTS_DIR[ds] / f"evidence_store_{ds}.json",
            "patterns": REPO_ROOT / "patterns" / f"{ds.lower()}_patterns.json",
            "bm25_scores": RESULTS_DIR[ds] / f"bm25_scores_{ds}.json",
            "screener_outputs": None,
            "tag": "legacy",
        }
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown split protocol {protocol!r}; expected one of {PROTOCOLS}")
    # Run-specific entries are None without a run directory; scripts that need them must check.
    run = Path(run_dir) if run_dir else None
    return {
        "full_run": run / "explanations.jsonl" if run else None,
        "evidence_store": RESULTS_DIR[ds] / f"evidence_store_{ds}_{protocol}.json",
        "patterns": REPO_ROOT / "patterns" / f"{protocol}_split" / f"{ds.lower()}_patterns.json",
        "bm25_scores": run / "bm25_scores.json" if run else None,
        "screener_outputs": run / "screener_outputs.jsonl" if run else None,
        "tag": f"{protocol}_{run.name}" if run else protocol,
    }


def require(art: Dict, key: str, dataset: str) -> Path:
    if art[key] is None:
        raise SystemExit(f"[FAIL] {dataset}: '{key}' needs a run directory (--run-dir-{dataset.lower()} / --run-dir)")
    return art[key]


def add_split_args(parser, per_dataset_run_dirs: bool = True) -> None:
    """Add --split-protocol and run-directory options to an argparse parser."""
    parser.add_argument("--split-protocol", choices=PROTOCOLS, default="legacy",
                        help="legacy = frozen Round 1/2 artifacts (default); screener = Round 3 unified split")
    if per_dataset_run_dirs:
        parser.add_argument("--run-dir-bgl", default=None, help="explain_all.py run directory (BGL, screener)")
        parser.add_argument("--run-dir-hdfs", default=None, help="explain_all.py run directory (HDFS, screener)")
    else:
        parser.add_argument("--run-dir", default=None, help="explain_all.py run directory (screener protocol)")


def run_dir_for(args, dataset: str) -> Optional[str]:
    if hasattr(args, "run_dir"):
        return args.run_dir
    return getattr(args, f"run_dir_{dataset.lower()}")
