"""R3.2 complete-system comparison (Round 3 task T8): AllLinLog vs TF-IDF + LR as the Screener, random vs
chronological split, BGL and HDFS. No LLM, no GPU; reads finished runs only.

Inputs (all must exist):
  <results dir>/round3_runs/{DS}_{protocol}_{screener}_full/   explain_all.py run (metrics.json, explanations.jsonl,
                                                               screener_outputs.jsonl); random AllLinLog = R3.1 run
  results/rq3/rq3_gating_simulation_results_{tag}.json         pipelines/rq3_gating_simulation.py
  results/rq3/gating_independent_summary_{tag}.json            pipelines/rq3_gating_independent.py
  (tag: "screener" for R3.1, "<protocol>_<screener>_t8" for the T8 runs; see pipelines/run_t8_gating.sh)

Outputs (results/r32/, timestamped):
  r32_full_system_comparison_<ts>.json / .txt   Table: detection, explanations, VPR, signatures, tokens, cost,
                                                gating coverage (alpha = 1, i.e. Uncertainty, vs Random), BGL
                                                alert-category coverage; flagged-set overlap of the two Screeners
  fig_r32_gating_coverage_<ts>.pdf / .png       True-positive signature coverage vs budget, Uncertainty vs Random
                                                (mean of 1,000 draws; pipelines/r32_tp_coverage.py); grayscale;
                                                PDF for submission, 600-dpi PNG for the review Word file only

Usage:  python pipelines/r32_full_system_comparison.py
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = {"BGL": ROOT / "results", "HDFS": ROOT / "results_HDFS"}
RQ3 = ROOT / "results" / "rq3"
OUT_DIR = ROOT / "results" / "r32"
CONFIGS = [  # (split protocol, screener, label, gating output tag)
    ("screener", "alllinlog", "Random / AllLinLog", "screener"),
    ("screener", "tfidf_lr", "Random / TF-IDF+LR", "screener_tfidf_lr_t8"),
    ("chrono", "alllinlog", "Chrono / AllLinLog", "chrono_alllinlog_t8"),
    ("chrono", "tfidf_lr", "Chrono / TF-IDF+LR", "chrono_tfidf_lr_t8"),
]
TABLE_BUDGETS = (0.10, 0.20, 0.50)

for _f in ("arial.ttf", "arialbd.ttf"):
    if Path("/mnt/c/Windows/Fonts", _f).exists():
        font_manager.fontManager.addfont(str(Path("/mnt/c/Windows/Fonts", _f)))
matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif",
                            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8})


def run_dir(ds, proto, scr):
    return RESULTS[ds] / "round3_runs" / f"{ds}_{proto}_{scr}_full"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_config(ds, proto, scr, tag):
    d = run_dir(ds, proto, scr)
    m = json.load(open(d / "metrics.json", encoding="utf-8"))
    if not m.get("complete") or m["config"]["split_protocol"] != proto or m["config"].get("screener", "alllinlog") != scr:
        # R3.1 ran before explain_all.py recorded the Screener; it was AllLinLog
        raise SystemExit(f"[FAIL] {d}: incomplete run or unexpected settings")
    recs = read_jsonl(d / "explanations.jsonl")
    sim = json.load(open(RQ3 / f"rq3_gating_simulation_results_{tag}.json", encoding="utf-8"))
    ind = json.load(open(RQ3 / f"gating_independent_summary_{tag}.json", encoding="utf-8"))
    if Path(sim["data_sources"][ds]).resolve() != (d / "explanations.jsonl").resolve():
        raise SystemExit(f"[FAIL] {tag}: gating output was computed from {sim['data_sources'][ds]}, not {d}")
    rows = [r for r in sim["simulation_results"] if r["dataset"] == ds]

    def cov(strategy):
        return {round(r["budget"], 2): r["coverage"] for r in rows if r["strategy"] == strategy}

    sc = {round(r["budget"], 2): r for r in ind[ds]["signature_coverage"]}
    cc = {round(r["budget"], 2): r for r in ind[ds].get("category_coverage", [])}
    return {
        "run_dir": str(d.relative_to(ROOT)),
        "screener_test": m["screener_test"],
        "explained": m["explanations"]["done"], "vpr": m["explanations"]["vpr"],
        "unique_signatures": m["signatures"]["unique"],
        "mean_prompt_tokens": m["tokens"]["prompt_mean"], "mean_completion_tokens": m["tokens"]["completion_mean"],
        "cost_usd": m["cost_usd_table22_price"],
        "coverage_uncertainty": cov("Uncertainty"), "coverage_random": cov("Random"),
        "coverage_novelty": cov("Novelty"), "coverage_combined": cov("Combined"),
        "uncertainty_p_holm": {b: sc[b]["Uncertainty"]["p_holm"] for b in sc},
        "category": None if not cc else {
            "n_categories": cc[0.1]["n_labels"],
            "uncertainty": {b: cc[b]["Uncertainty"]["coverage"] for b in cc},
            "random": {b: cc[b]["random_mean"] for b in cc},
            "uncertainty_p_holm": {b: cc[b]["Uncertainty"]["p_holm"] for b in cc}},
        "u_below_1e-6": sim["diagnostics"][ds]["u_below_1e-6"],
        "_signatures": {r["session_id"]: r.get("normalized_signature") for r in recs},
        "_labels": {r["session_id"]: r["label"] for r in recs},
    }


def overlap(a, t, ds, proto):
    """Flagged-set overlap of AllLinLog (a) and TF-IDF + LR (t) on the same split; anomalies from the test labels."""
    fa, ft = set(a["_signatures"]), set(t["_signatures"])
    labels = {}
    for r in read_jsonl(run_dir(ds, proto, "tfidf_lr") / "screener_outputs.jsonl"):
        labels[r["session_id"]] = r["label"]
    anomalies = {s for s, y in labels.items() if y == 1}
    both = fa & ft
    same_sig = sum(a["_signatures"][s] == t["_signatures"][s] for s in both)
    return {
        "flagged_alllinlog": len(fa), "flagged_tfidf_lr": len(ft), "flagged_both": len(both),
        "only_alllinlog": len(fa - ft), "only_tfidf_lr": len(ft - fa), "jaccard": len(both) / len(fa | ft),
        "test_anomalies": len(anomalies), "anomalies_both": len(anomalies & both),
        "anomalies_only_alllinlog": len((anomalies & fa) - ft), "anomalies_only_tfidf_lr": len((anomalies & ft) - fa),
        "anomalies_missed_by_both": len(anomalies - fa - ft),
        "false_positives_both": len(both - anomalies),
        "same_signature_on_shared": same_sig / len(both) if both else None,
        "signatures_alllinlog_only": len(set(a["_signatures"].values()) - set(t["_signatures"].values())),
        "signatures_tfidf_lr_only": len(set(t["_signatures"].values()) - set(a["_signatures"].values())),
        "signatures_shared": len(set(a["_signatures"].values()) & set(t["_signatures"].values())),
    }


def table_text(res):
    L = ["R3.2 complete-system comparison (GPT-5.1 Reasoner, BM25 evidence and signature cards of each split's train",
         "set, rule-based Verifier). Gating: alpha = 1 (Uncertainty, u = 1 - margin) vs Random (mean of 10 seeds);",
         "coverage = share of the run's unique signatures in the selected budget. Cost at the Table 22 GPT-5.1 price.", ""]
    hdr = (f"{'Dataset':5} {'Split / Screener':20} {'F1':>6} {'TP':>5} {'FP':>4} {'FN':>4} {'Expl.':>5} {'VPR':>6} "
           f"{'Sigs':>4} {'Tok in':>6} {'out':>4} {'US$':>6} | "
           + " | ".join(f"B={b:.1f} U/Rand" for b in TABLE_BUDGETS))
    L.append(hdr)
    L.append("-" * len(hdr))
    for ds in ("BGL", "HDFS"):
        for _, _, label, _ in CONFIGS:
            c = res["configs"][ds][label]
            st = c["screener_test"]
            L.append(f"{ds:5} {label:20} {st['macro_f1']:6.4f} {st['tp']:5d} {st['fp']:4d} {st['fn']:4d} "
                     f"{c['explained']:5d} {c['vpr']:6.1%} {c['unique_signatures']:4d} "
                     f"{c['mean_prompt_tokens']:6.0f} {c['mean_completion_tokens']:4.0f} {c['cost_usd']:6.2f} | "
                     + " | ".join(f"{c['coverage_uncertainty'][b]:.3f}/{c['coverage_random'][b]:.3f}"
                                  + ("*" if c["uncertainty_p_holm"][b] < 0.05 else " ")
                                  for b in TABLE_BUDGETS))
    L.append("* Uncertainty above 1,000 Random draws, Holm-corrected p < 0.05 (rq3_gating_independent.py).")
    L += ["", "BGL alert-category coverage (LogHub first column; independent of the LLM), Uncertainty / Random:"]
    for _, _, label, _ in CONFIGS:
        c = res["configs"]["BGL"][label]["category"]
        L.append(f"  {label:20} {c['n_categories']:3d} categories | "
                 + " | ".join(f"B={b:.1f} {c['uncertainty'][b]:.3f}/{c['random'][b]:.3f}"
                              + ("*" if c["uncertainty_p_holm"][b] < 0.05 else " ") for b in TABLE_BUDGETS))
    L += ["", "Signature coverage over TRUE-POSITIVE signatures only (a selected false positive uses budget but adds",
          "no signature; Random = mean of 1,000 draws; pipelines/r32_tp_coverage.py), Uncertainty / Random:"]
    for ds in ("BGL", "HDFS"):
        for _, _, label, _ in CONFIGS:
            c = res["configs"][ds][label]["tp_coverage"]
            g = lambda d, b: next(v for k, v in d.items() if abs(float(k) - b) < 1e-9)  # noqa: E731
            L.append(f"  {ds:4} {label:20} {c['n_tp_signatures']:3d} TP signatures | "
                     + " | ".join(f"B={b:.1f} {g(c['uncertainty'], b):.3f}/{g(c['random_mean_1000'], b):.3f}"
                                  + ("*" if g(c["uncertainty_p_holm"], b) < 0.05 else " ") for b in TABLE_BUDGETS))
    L += ["", "Flagged-set overlap of the two Screeners on the same test split:"]
    for ds in ("BGL", "HDFS"):
        for proto, name in (("screener", "Random"), ("chrono", "Chrono")):
            o = res["overlap"][ds][proto]
            L.append(f"  {ds:4} {name:6}: AllLinLog {o['flagged_alllinlog']:,}, TF-IDF+LR {o['flagged_tfidf_lr']:,}, "
                     f"both {o['flagged_both']:,} (Jaccard {o['jaccard']:.3f}); only AllLinLog {o['only_alllinlog']:,}, "
                     f"only TF-IDF+LR {o['only_tfidf_lr']:,}")
            L.append(f"               test anomalies {o['test_anomalies']:,}: caught by both {o['anomalies_both']:,}, "
                     f"only AllLinLog {o['anomalies_only_alllinlog']:,}, only TF-IDF+LR "
                     f"{o['anomalies_only_tfidf_lr']:,}, missed by both {o['anomalies_missed_by_both']:,}; "
                     f"false positives flagged by both {o['false_positives_both']:,}")
            L.append(f"               same signature on shared sessions {o['same_signature_on_shared']:.1%}; "
                     f"signatures shared {o['signatures_shared']}, only AllLinLog {o['signatures_alllinlog_only']}, "
                     f"only TF-IDF+LR {o['signatures_tfidf_lr_only']}")
    return "\n".join(L)


def figure(res, stem):
    styles = {"alllinlog": dict(color="0.0", marker="o"), "tfidf_lr": dict(color="0.5", marker="s")}
    names = {"alllinlog": "AllLinLog", "tfidf_lr": "TF-IDF+LR"}
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex=True, sharey=True)
    for i, ds in enumerate(("BGL", "HDFS")):
        for j, (proto, title) in enumerate((("screener", "random split"), ("chrono", "chronological split"))):
            ax = axes[i, j]
            for p, scr, label, _ in CONFIGS:
                if p != proto:
                    continue
                c = res["configs"][ds][label]["tp_coverage"]  # TP-only signature coverage (author, 2026-12-08)
                bs = sorted(c["uncertainty"])
                st = styles[scr]
                ax.plot(bs, [c["uncertainty"][b] for b in bs], linestyle="-", color=st["color"],
                        marker=st["marker"], markersize=4, linewidth=1.2, label=f"{names[scr]}, uncertainty")
                ax.plot(bs, [c["random_mean_1000"][b] for b in bs], linestyle="--", color=st["color"],
                        marker=st["marker"], markersize=4, markerfacecolor="white", linewidth=1.0,
                        label=f"{names[scr]}, random")
            ax.set_title(f"({'abcd'[2 * i + j]}) {ds}, {title}", fontsize=8)
            ax.set_ylim(0, 1.03)
            ax.set_xlim(0.05, 1.03)
            ax.grid(True, color="0.85", linewidth=0.5)
            if i == 1:
                ax.set_xlabel("Explanation budget B (share of flagged sessions)")
            if j == 0:
                ax.set_ylabel("Signature coverage (true positives)")
    axes[0, 0].legend(loc="lower right", fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    plt.close(fig)


def main():
    res = {"configs": {}, "overlap": {}}
    for ds in ("BGL", "HDFS"):
        res["configs"][ds] = {label: load_config(ds, p, s, tag) for p, s, label, tag in CONFIGS}
        for p, s, label, _ in CONFIGS:  # TP-only signature coverage (pipelines/r32_tp_coverage.py)
            tpf = ROOT / "results" / "rq3" / f"gating_tp_coverage_{p}_{s}_{ds}.json"
            if not tpf.exists():
                sys.exit(f"[FAIL] {tpf.name} missing: run python pipelines/r32_tp_coverage.py first")
            tpc = json.load(open(tpf, encoding="utf-8"))["tp_signature_coverage"]
            res["configs"][ds][label]["tp_coverage"] = {
                "n_tp_signatures": tpc[0]["n_labels"],
                "uncertainty": {r["budget"]: r["Uncertainty"]["coverage"] for r in tpc},
                "random_mean_1000": {r["budget"]: r["random_mean"] for r in tpc},
                "uncertainty_p_holm": {r["budget"]: r["Uncertainty"]["p_holm"] for r in tpc}}
        res["overlap"][ds] = {}
        for proto, name in (("screener", "Random"), ("chrono", "Chrono")):
            res["overlap"][ds][proto] = overlap(res["configs"][ds][f"{name} / AllLinLog"],
                                                res["configs"][ds][f"{name} / TF-IDF+LR"], ds, proto)
    text = table_text(res)
    for ds in res["configs"]:
        for c in res["configs"][ds].values():
            c.pop("_signatures"), c.pop("_labels")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / f"r32_full_system_comparison_{ts}"
    res["generated_by"] = "pipelines/r32_full_system_comparison.py"
    with open(stem.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    with open(stem.with_suffix(".txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    figure(res, OUT_DIR / f"fig_r32_gating_coverage_{ts}")
    print(text)
    print(f"\n[OK] {stem.relative_to(ROOT)}.{{json,txt}}; figure fig_r32_gating_coverage_{ts}.{{pdf,png}}")


if __name__ == "__main__":
    main()
