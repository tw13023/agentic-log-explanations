"""Computational overhead of the Screener-Reasoner framework (revision T8, R6.5). No LLM.

Sources (all frozen or already computed):
  - Reasoner: token counts and latencies of every explained session in the canonical full runs (inputs/FullRunExplained).
  - Reasoner price: OpenAI list price of gpt-5.1 (checked 2026-10-29 on developers.openai.com/api/docs/models/gpt-5.1:
    $1.25 input, $0.125 cached input, $10 output per 1M tokens; the model is listed as deprecated). Caching was not
    used in the runs, so the uncached input price applies.
  - Gating: signature and category coverage per budget from results/rq3/gating_independent_summary.json
    (pipelines/rq3_gating_independent.py; reproduces paper Table 14).
  - Screener inference: paper Table 5 (BGL benchmark, linear self-attention encoder) - constants below.
  - Screener training: epoch count and mean epoch time parsed from the chronological-split training logs
    (results/screener_chrono/{BGL,HDFS}/train.log; same hardware and model configuration as the paper runs).

Outputs: results/cost/cost_overhead_<timestamp>.{json,txt}
"""
import ast
import json
import re
import statistics as st
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FULL_RUN = {"BGL": ROOT / "inputs" / "FullRunExplained" / "explanations_BGL_20260313_002116.jsonl",
            "HDFS": ROOT / "inputs" / "FullRunExplained" / "explanations_HDFS_20260311_230513.jsonl"}
GATING = ROOT / "results" / "rq3" / "gating_independent_summary.json"
TRAIN_LOG = {"BGL": ROOT / "results" / "screener_chrono" / "BGL" / "train.log",
             "HDFS": ROOT / "results" / "screener_chrono" / "HDFS" / "train.log"}
OUT_DIR = ROOT / "results" / "cost"
PRICE_IN, PRICE_OUT = 1.25, 10.00  # USD per 1M tokens, gpt-5.1 list price (uncached input)
# Paper Table 5 (BGL, linear self-attention encoder, RTX 4080 Laptop GPU)
SCREENER_INFER = {"batch1_ms": 0.8143, "batch1_per_s": 1228.07, "batch16_ms": 3.9677, "batch16_per_s": 4032.52,
                  "peak_mem_mb_batch1": 709.09, "peak_mem_mb_batch16": 911.70}
BUDGETS = (0.1, 0.2, 0.5, 1.0)


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pct(v, q):
    s = sorted(v)
    return s[int(q * (len(s) - 1))]


def reasoner(ds):
    m = [ast.literal_eval(r["metrics"]) if isinstance(r["metrics"], str) else r["metrics"] for r in load_jsonl(FULL_RUN[ds])]
    pt = [x["prompt_tokens"] for x in m]
    ct = [x["completion_tokens"] for x in m]
    lat = [x["latency_ms"] / 1000 for x in m]
    cost = [(a * PRICE_IN + b * PRICE_OUT) / 1e6 for a, b in zip(pt, ct)]
    return {"sessions": len(m), "prompt_tokens_mean": st.mean(pt), "completion_tokens_mean": st.mean(ct),
            "total_tokens_mean": st.mean(pt) + st.mean(ct), "latency_s_mean": st.mean(lat),
            "latency_s_median": st.median(lat), "latency_s_p95": pct(lat, 0.95), "usd_per_session": st.mean(cost),
            "usd_per_1000_sessions": 1000 * st.mean(cost), "usd_full_run": sum(cost),
            "sequential_hours_full_run": sum(lat) / 3600}


def training(ds):
    text = TRAIN_LOG[ds].read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    epochs = len(re.findall(r"Training time for one epoch", text))
    avg = re.findall(r"Average Training Time per Epoch: ([\d.]+) min", text)
    avg_min = float(avg[-1]) if avg else None
    peak = re.findall(r"Peak GPU Memor\w* Allocated: ([\d.]+) MB", text)
    return {"epochs": epochs, "minutes_per_epoch": avg_min,
            "hours_total": epochs * avg_min / 60 if avg_min else None,
            "peak_gpu_mb": float(peak[-1]) if peak else None}


def gating(ds, rs):
    g = json.load(open(GATING, encoding="utf-8"))[ds]
    rows = []
    for b in BUDGETS:
        ks = [e["k"] for e in g["signature_coverage"] if abs(e["budget"] - b) < 1e-9]
        k = ks[0] if ks else round(b * rs["sessions"])  # same k as RQ3
        row = {"budget": b, "sessions": k, "usd": k * rs["usd_per_session"],
               "hours_sequential": k * rs["latency_s_mean"] / 3600}
        for name in ("signature_coverage", "category_coverage"):
            for e in g.get(name, []):
                if abs(e["budget"] - b) < 1e-9:
                    row[f"{name}_random"] = e["random_mean"]
                    row[f"{name}_uncertainty"] = e["Uncertainty"]["coverage"]
        if b == 1.0:
            row["signature_coverage_random"] = row["signature_coverage_uncertainty"] = 1.0
            if ds == "BGL":
                row["category_coverage_random"] = row["category_coverage_uncertainty"] = 1.0
        rows.append(row)
    return rows


def report(res):
    out = [f"Computational overhead (R6.5). Reasoner price: gpt-5.1 list price ${PRICE_IN}/1M input, ${PRICE_OUT}/1M "
           "output (uncached; checked 2026-10-29; model listed as deprecated).", ""]
    s = SCREENER_INFER
    out.append(f"Screener inference (paper Table 5, BGL): {s['batch1_ms']} ms/session at batch 1 "
               f"({s['batch1_per_s']:.0f} sessions/s), {s['batch16_per_s']:.0f} sessions/s at batch 16; "
               f"peak memory {s['peak_mem_mb_batch1']:.0f}-{s['peak_mem_mb_batch16']:.0f} MB")
    for ds, r in res.items():
        t, q = r["training"], r["reasoner"]
        out += ["", f"== {ds}",
                f"Screener training (chronological-split run): {t['epochs']} epochs x {t['minutes_per_epoch']:.1f} min "
                f"= {t['hours_total']:.1f} h; peak GPU memory {t['peak_gpu_mb']:.0f} MB",
                f"Reasoner per session: {q['prompt_tokens_mean']:.0f} prompt + {q['completion_tokens_mean']:.0f} "
                f"completion tokens; latency mean {q['latency_s_mean']:.1f} s, median {q['latency_s_median']:.1f} s, "
                f"p95 {q['latency_s_p95']:.1f} s; ${q['usd_per_session']:.4f} per session "
                f"(${q['usd_per_1000_sessions']:.2f} per 1,000)",
                f"Reasoner full run: {q['sessions']} sessions, ${q['usd_full_run']:.2f}, "
                f"{q['sequential_hours_full_run']:.1f} h if run sequentially",
                f"Reasoner / Screener latency ratio (batch 1): {q['latency_s_mean'] * 1000 / s['batch1_ms']:,.0f}x",
                "Budget | sessions | USD | seq. h | signature cov. random / uncertainty | category cov. random / uncertainty"]
        for g in r["gating"]:
            cat = (f"{g['category_coverage_random']:.1%} / {g['category_coverage_uncertainty']:.1%}"
                   if "category_coverage_random" in g else "-")
            out.append(f"{g['budget']:.1f} | {g['sessions']:5d} | {g['usd']:6.2f} | {g['hours_sequential']:5.1f} | "
                       f"{g['signature_coverage_random']:.1%} / {g['signature_coverage_uncertainty']:.1%} | {cat}")
    return "\n".join(out)


def main():
    import argparse
    import sys
    sys.path.insert(0, str(ROOT / "pipelines"))
    from split_artifacts import add_split_args, artifacts, require, run_dir_for
    global GATING
    ap = argparse.ArgumentParser(description="Computational overhead")
    add_split_args(ap)
    args = ap.parse_args()
    legacy = args.split_protocol == "legacy"
    for ds in ("BGL", "HDFS"):
        FULL_RUN[ds] = require(artifacts(ds, args.split_protocol, run_dir_for(args, ds)), "full_run", ds)
    if not legacy:
        GATING = ROOT / "results" / "rq3" / f"gating_independent_summary_{args.split_protocol}.json"
    res = {}
    for ds in ("BGL", "HDFS"):
        rs = reasoner(ds)
        res[ds] = {"reasoner": rs, "training": training(ds), "gating": gating(ds, rs)}
    res["screener_inference_table5"] = SCREENER_INFER
    res["price_usd_per_1m"] = {"input": PRICE_IN, "output": PRICE_OUT, "checked": "2026-10-29"}
    if not legacy:
        res["_sources"] = {"split_protocol": args.split_protocol, "runs": {k: str(v) for k, v in FULL_RUN.items()},
                           "gating": str(GATING)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if not legacy:
        ts = f"{args.split_protocol}_{ts}"
    with open(OUT_DIR / f"cost_overhead_{ts}.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    txt = report({k: v for k, v in res.items() if k in ("BGL", "HDFS")})
    (OUT_DIR / f"cost_overhead_{ts}.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print(f"[OK] results/cost/cost_overhead_{ts}.{{json,txt}}")


if __name__ == "__main__":
    main()
