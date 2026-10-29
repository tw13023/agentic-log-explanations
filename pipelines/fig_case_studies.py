"""Case-study figure (revision T8a, R6.4): two successful explanations and one failure. No LLM.

Cases (chosen by the author, 2026-10-29; all rated by the three human raters, inputs/rq1):
  (a) BGL_00529430                   BGL success: 15/15 by all raters, judge YES for all three claims
  (b) HDFS_blk_-4444594436287739842  HDFS success: most frequent HDFS signature, 4-line session (not in the judge sample)
  (c) HDFS_blk_-2926565270740618491  failure: passes the verifier, judge rejects two claims, count-consistency warning

Each panel shows the query session E0 (abbreviated lines, cited lines shaded), one representative line of the
retrieved evidence, the three claims (verbatim, truncated with "..."), and the checks: verifier (production config),
count-consistency check, GPT-4.1 judge (paper decisions, RQ2 sample) and human scores (correctness / completeness /
evidence grounding per rater). Grayscale, 600 dpi.

Two figures (font >= 6 pt at 7.2 in width): (a)+(b) successes, (c) failure. Formats follow the Elsevier artwork
instructions (see AGENTS.md): vector PDF with embedded TrueType fonts (Arial, Courier New) for submission, grayscale
TIFF at 1000 dpi (line art) as the bitmap alternative, and a 600-dpi PNG only for embedding in the review Word file.
Output: results/figures/fig_case_{success,failure}_<timestamp>.{pdf,tif,png}
"""
import io
import json
import re
import sys
import textwrap
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipelines"))

from rq1_verifier_stress_test import FULL_RUN, STORE, Case, load_jsonl, outcome, sessions  # noqa: E402
from src.evidence_store import EvidenceStore  # noqa: E402
from src.prompt_builder import TraceExplanation  # noqa: E402
from src.verifier import Verifier  # noqa: E402

CASES = [("BGL", "BGL_00529430", "(a) BGL - successful explanation", None),
         ("HDFS", "HDFS_blk_-4444594436287739842", "(b) HDFS - successful explanation", None),
         ("HDFS", "HDFS_blk_-2926565270740618491", "(c) HDFS - failure that passes the verifier", (19, 28))]
JUDGE = {"BGL": ROOT / "results" / "semantic_faith_judge_BGL.json",
         "HDFS": ROOT / "results_HDFS" / "semantic_faith_judge_HDFS.json"}
RATINGS = [ROOT / "inputs" / "rq1" / f"human_eval_ratings{s}.json" for s in ("", "_raterB", "_raterC")]
OUT_DIR = ROOT / "results" / "figures"
SEV = ("FATAL", "WARN", "ERROR", "exception", "Exception", "SEVERE", "FAILURE")
# Elsevier-recommended fonts; on WSL they are taken from the Windows font folder, elsewhere matplotlib falls back
for _f in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "cour.ttf", "courbd.ttf"):
    if Path("/mnt/c/Windows/Fonts", _f).exists():
        font_manager.fontManager.addfont(str(Path("/mnt/c/Windows/Fonts", _f)))
matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42,
                            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                            "font.monospace": ["Courier New", "Courier", "DejaVu Sans Mono"]})
MONO = {"family": "monospace", "size": 6.0}
SANS = {"family": "sans-serif", "size": 7.0}


def short(line, ds):
    """Abbreviate a raw or normalized log line for display."""
    if ds == "BGL":
        m = re.match(r"^\S+ \S+ (\S+) \S+ \S+ RAS (.*)$", line)
        s = f"{m.group(1)}  {m.group(2)}" if m else line
        s = re.sub(r"^<IPV6> <NUM>\.<NUM>\.<NUM> ", "", s)
    else:
        s = re.sub(r"^(\d{6} \d{6} \d+|<NUM> <NUM> <NUM>) ", "", line)
        s = re.sub(r"blk_-?\d+", "<BLOCK>", s)
        s = re.sub(r"/?\d+\.\d+\.\d+\.\d+(:\d+)?", "<IP>", s)
        s = re.sub(r"/mnt/\S+|/user/\S+", "<PATH>", s)
        s = s.replace("dfs.", "")
    return s if len(s) <= 112 else s[:111] + "..."


def rep_line(text):
    lines = text.split("\n")
    for i, l in enumerate(lines, 1):
        if any(k in l for k in SEV) and not l.startswith("STRUCTURAL"):
            return i, l
    return 1, lines[0]


def cited(expl, eid):
    out = set()
    for c in expl["claims"]:
        for sp in c.get("evidence_spans", []):
            nums = [(e, int(n)) for e, n in re.findall(r"(E\d+)-L(\d+)", str(sp))]
            if " to " in str(sp) and len(nums) == 2 and nums[0][0] == nums[1][0] == eid:
                out.update(range(nums[0][1], nums[1][1] + 1))
            else:
                out.update(n for e, n in nums if e == eid)
    return out


def scores(sid):
    out = []
    for p in RATINGS:
        r = json.load(open(p, encoding="utf-8"))["ratings"][sid]
        out.append(f"{r['correctness']}/{r['completeness']}/{r['evidence_grounding']}")
    return out


# vertical steps in points (1 data unit = 1 pt; the figure height is set from the total)
H_TITLE, H_HEAD, H_MONO, H_WRAP, H_GAP = 13.0, 10.5, 8.4, 7.6, 3.5


def draw(ax, ds, sid, title, window, case, verifier, judge, y):
    expl = case.expl
    ax.text(0.0, y, title, fontweight="bold", va="top", **SANS)
    y -= H_TITLE
    ax.text(0.01, y, f"session {sid}   signature {expl['signature']['name']}", va="top", **MONO)
    y -= H_HEAD
    # E0 lines
    lo, hi = window or (1, len(case.e0_lines))
    e0c = cited(expl, "E0")
    ax.text(0.0, y, "Query session E0 (cited lines shaded)", fontstyle="italic", va="top", **SANS)
    y -= H_HEAD
    if lo > 1:
        ax.text(0.01, y, f"L1-L{lo - 1}  ... (write and replication of the block, not cited)", va="top", color="0.35", **MONO)
        y -= H_MONO
    for n in range(lo, hi + 1):
        if n in e0c:
            ax.add_patch(Rectangle((0.0, y - H_MONO + 0.6), 1.0, H_MONO, color="0.85", lw=0, zorder=0))
        ax.text(0.01, y, f"L{n:<3d} {short(case.e0_lines[n - 1], ds)}", va="top", **MONO)
        y -= H_MONO
    # retrieved evidence
    y -= H_GAP
    ax.text(0.0, y, "Retrieved evidence (one representative line; E2-E4 are further anomalous precedents)",
            fontstyle="italic", va="top", **SANS)
    y -= H_HEAD
    for k, h in enumerate(case.hits, 1):
        if k not in (1, 5):
            continue
        i, l = rep_line(h.text)
        lab = "E1 (anomalous precedent)" if k == 1 else "E5 (nearest non-alert)  "
        s = f"{lab}  L{i}: {short(l, ds)}"
        ax.text(0.01, y, s if len(s) <= 126 else s[:125] + "...", va="top", **MONO)
        y -= H_MONO
    # claims
    y -= H_GAP
    ax.text(0.0, y, "Explanation (claims verbatim, truncated)", fontstyle="italic", va="top", **SANS)
    y -= H_HEAD
    for i, c in enumerate(expl["claims"]):
        text = c["claim"] if len(c["claim"]) <= 260 else c["claim"][:257] + "..."
        spans = ", ".join(str(s) for s in c.get("evidence_spans", []))
        verdict = judge.get(f"{ds}_rag_on|{sid}|{i}")
        tag = f"[{c['type']}]  judge: {verdict}" if verdict else f"[{c['type']}]"
        ax.text(0.01, y, tag, fontweight="bold", va="top", **MONO)
        y -= H_MONO
        for w in textwrap.wrap(text, 128):
            ax.text(0.03, y, w, va="top", **MONO)
            y -= H_WRAP
        ax.text(0.03, y, f"spans: {spans}", va="top", color="0.35", **MONO)
        y -= H_MONO + 1.0
    # checks
    res = verifier.verify(TraceExplanation.from_dict(json.loads(json.dumps(expl))), case.hits, case.mapping, case.e0_text)
    fails, _ = outcome(res)
    mentions = verifier.count_mentions(TraceExplanation.from_dict(json.loads(json.dumps(expl))), case.hits, case.e0_text)
    bad = [m for m in mentions if m["outcome"] == "mismatch"]
    count_txt = ("no warning (" + str(len(mentions)) + " counts checked)") if not bad else "WARNING: " + "; ".join(
        f"claim {m['claim'] + 1} states {m['stated']} x '{m['message'][:30]}', cited lines contain {m['cited_count']}"
        f" ({m['doc_count']} in E0)" for m in bad)
    in_judge = any(k.startswith(f"{ds}_rag_on|{sid}|") for k in judge)
    y -= H_GAP
    ax.add_patch(Rectangle((0.0, y - 3 * H_MONO - 2.5), 1.0, 3 * H_MONO + 3.0, fill=False, ec="0.2", lw=0.5))
    ax.text(0.01, y - 1.0, f"Verifier: {'PASS' if not fails else 'FAIL ' + ', '.join(fails)}    "
            f"Count-consistency check: {count_txt}", va="top", **MONO)
    ax.text(0.01, y - 1.0 - H_MONO, "Judge (GPT-4.1, cited lines only): " +
            ("per claim above" if in_judge else "session not in the RQ2 judge sample"), va="top", **MONO)
    ax.text(0.01, y - 1.0 - 2 * H_MONO, "Human raters (correctness/completeness/evidence grounding): " + "   ".join(scores(sid)),
            va="top", **MONO)
    return y - 3 * H_MONO - 2.5


def main():
    judge = {}
    for p in JUDGE.values():
        judge.update(json.load(open(p, encoding="utf-8")))
    cases = {}
    for ds in ("BGL", "HDFS"):
        sids = [c[1] for c in CASES if c[0] == ds]
        lines = sessions(ds)
        docs = {d.evidence_id: d for d in EvidenceStore(ds).load(str(STORE[ds])).documents}
        rows = {r["session_id"]: r for r in load_jsonl(FULL_RUN[ds]) if r["session_id"] in sids}
        for sid in sids:
            cases[sid] = Case(rows[sid], docs, lines)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    for name, group in (("success", CASES[:2]), ("failure", CASES[2:])):
        fig = plt.figure(figsize=(7.2, 10))
        ax = fig.add_axes([0.02, 0.0, 0.96, 1.0])
        ax.set_axis_off()
        y = -4.0
        for ds, sid, title, window in group:
            y = draw(ax, ds, sid, title, window, cases[sid],
                     Verifier(min_keyword_match_ratio=0.15, check_counts=True, dataset=ds), judge, y) - 12.0
        y += 8.0
        ax.set_xlim(0, 1)
        ax.set_ylim(y, 0)
        fig.set_size_inches(7.2, -y / 72.0)
        stem = OUT_DIR / f"fig_case_{name}_{ts}"
        fig.savefig(stem.with_suffix(".pdf"))                      # vector, fonts embedded
        fig.savefig(stem.with_suffix(".png"), dpi=600)             # for the review Word file only
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=1000)
        Image.open(buf).convert("L").save(stem.with_suffix(".tif"), compression="tiff_lzw", dpi=(1000, 1000))
        plt.close(fig)
        print(f"[OK] {stem.relative_to(ROOT)}.{{pdf,tif,png}}  {7.2:.1f} x {-y / 72.0:.1f} in")


if __name__ == "__main__":
    main()
