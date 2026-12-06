"""
RQ2 revision (R1.2, R1.3, R3.2): summary tables for the fairer no-RAG and retrieval baselines
---------------------------------------------------------------------------------------------
Aggregates the outputs of pipelines/rq2_fair_baselines.py (results/rq2_fair/<DATASET>/<condition>.jsonl and
judge_<condition>.json) and compares them with the paper's reference conditions on the same sample sessions:

  ref_rag_on      full-run explanations (inputs/FullRunExplained), paper judge decisions (Table 14 RAG-on)
  ref_norag_orig  original no-RAG ablation (results*/ablation_no_rag_*.jsonl), paper judge decisions (Table 14 no-RAG)

The reference judge decisions are read from the paper's notebook-11 caches (results/semantic_faith_judge_BGL.json,
results_HDFS/semantic_faith_judge_HDFS.json); the new conditions were judged with the same GPT-4.1 prompt and the same
evidence format. Metric definitions follow notebook 11:
  Faithfulness       per session: supported claims / claims (a claim citing an absent ID or with no span = NO);
                     mean over sessions with >= 1 claim
  Support rate       claim level: supported claims / all claims
  Grounding breadth  per session: fraction of claims whose evidence_ids include an ID other than E0 that is present
                     in the prompt (mean over sessions). This is the notebook-11 code; note that it counts E5, although
                     the notebook comments and the paper text say "E1-E4". E1-4 / E5 cite = claim-level rates.
  Phantom citations  claims citing an evidence ID that is not in the prompt (absent from evidence_id_mapping)

Also: claim-type breakdown (paired per-session support of observation / pattern_match / contrast claims vs RAG-on;
Holm-corrected within dataset over the new conditions x claim types), claim-type presence (share of sessions with
each claim type: omission behaviour), contrast wording (contrast claims that describe normal behaviour -
normal/expected/typical/healthy/usual/would - without citing E5), HDFS STRUCTURAL reliance (support of claims that
mention the STRUCTURAL summary or a tag vs those that do not), BGL E5 composition (share of RAG-on E5 windows with
FATAL/FAILURE lines and with alert lines), and signature agreement (unique signatures; share equal to the RAG-on signature of the same session; share found in the
full-run signature vocabulary of the other sessions).

Statistics: paired per-session differences vs each reference (bootstrap 95% CI, 10,000 resamples, seed 42;
Wilcoxon signed-rank test, Holm-corrected over the conditions of a dataset). For retrieval-based conditions
(c3/c4/c5/c7) the comparison with ref_rag_on is repeated on the sessions whose reproduced BM25 hits equal the
full-run E1-E5 (sensitivity check; HDFS 208/245, BGL 387/388).

No LLM calls. Usage:
  python pipelines/rq2_fair_summary.py                              # legacy (Round 2), checks the paper values
  python pipelines/rq2_fair_summary.py --split-protocol screener \
      --run-dir-bgl results/round3_runs/BGL_screener_alllinlog_full \
      --run-dir-hdfs results_HDFS/round3_runs/HDFS_screener_alllinlog_full
With the screener protocol everything is read from results/rq2_fair_screener/: the sample (rq2_sample.json), the
Round 3 no-RAG reference (<DATASET>/ref_norag.jsonl) and the GPT-4.1 decisions of both references
(judge_ref_rag_on.json, judge_ref_norag_orig.json), all produced by rq2_fair_baselines.py; outputs go there too.
Outputs (results/rq2_fair/): summary_fair_baselines.txt, summary_fair_baselines.json, per_session_faithfulness.csv
"""

import ast
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parent.parent
FULL_RUN = {"BGL": REPO_ROOT / "inputs" / "FullRunExplained" / "explanations_BGL_20260313_002116.jsonl",
            "HDFS": REPO_ROOT / "inputs" / "FullRunExplained" / "explanations_HDFS_20260311_230513.jsonl"}
NORAG = {"BGL": REPO_ROOT / "results" / "ablation_no_rag_BGL.jsonl",
         "HDFS": REPO_ROOT / "results_HDFS" / "ablation_no_rag_HDFS.jsonl"}
PAPER_JUDGE = {"BGL": REPO_ROOT / "results" / "semantic_faith_judge_BGL.json",
               "HDFS": REPO_ROOT / "results_HDFS" / "semantic_faith_judge_HDFS.json"}
PAPER_T14 = REPO_ROOT / "inputs" / "rq2" / "semantic_faithfulness_results.json"
PAPER_PHASE2 = {"BGL": REPO_ROOT / "inputs" / "rq2" / "bgl_rq2_results.json",
                "HDFS": REPO_ROOT / "inputs" / "rq2" / "hdfs_rq2_results.json"}
FAIR_DIR = REPO_ROOT / "results" / "rq2_fair"
OUT_DIR = FAIR_DIR

REFS = ["ref_rag_on", "ref_norag_orig"]
CONDITIONS = ["c1_norag_e0only", "c2_norag_omit", "c3_random", "c4_anomaly_only", "c5_normal_only",
              "c6_no_structural", "c7_rule_retrieval", "c8_rag_omit"]
RETRIEVAL_CONDS = {"c3_random", "c4_anomaly_only", "c5_normal_only", "c7_rule_retrieval", "c8_rag_omit"}
LABEL = {"ref_rag_on": "RAG-on (paper)", "ref_norag_orig": "no-RAG (paper)",
         "c1_norag_e0only": "C1 no-RAG, E0-only", "c2_norag_omit": "C2 no-RAG, omit",
         "c3_random": "C3 random evidence", "c4_anomaly_only": "C4 E1-E4 only",
         "c5_normal_only": "C5 E5 only", "c6_no_structural": "C6 no STRUCTURAL",
         "c7_rule_retrieval": "C7 rule retrieval", "c8_rag_omit": "C8 RAG, omit"}
CLAIM_TYPES = ["observation", "pattern_match", "contrast"]
N_BOOT = 10000
SEED = 42


def parse(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def load_jsonl(p):
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    print(f"[WARN] skipped a truncated line in {Path(p).name}")
    return out


SPLIT = {"protocol": "legacy", "sample": None}


def records(ds, cond):
    """[(session_id, explanation, evidence_id_mapping, row)] for a condition, plus its judge decisions keyed sid|i."""
    if cond in REFS and SPLIT["protocol"] != "legacy":
        ids = set(SPLIT["sample"][ds])
        rows = load_jsonl(NORAG[ds]) if cond == "ref_norag_orig" else \
            [r for r in load_jsonl(FULL_RUN[ds]) if r["session_id"] in ids]
        judge = json.load(open(FAIR_DIR / ds / f"judge_{cond}.json", encoding="utf-8"))
    elif cond in REFS:
        sample = load_jsonl(NORAG[ds])
        if cond == "ref_norag_orig":
            rows, prefix = sample, f"{ds}_no_rag"
        else:
            ids = {r["session_id"] for r in sample}
            rows, prefix = [r for r in load_jsonl(FULL_RUN[ds]) if r["session_id"] in ids], f"{ds}_rag_on"
        paper = json.load(open(PAPER_JUDGE[ds], encoding="utf-8"))
        judge = {k[len(prefix) + 1:]: v for k, v in paper.items() if k.startswith(prefix + "|")}
    else:
        rows = load_jsonl(FAIR_DIR / ds / f"{cond}.jsonl")
        judge = json.load(open(FAIR_DIR / ds / f"judge_{cond}.json", encoding="utf-8"))
    return [(r["session_id"], parse(r["explanation"]), parse(r["evidence_id_mapping"]), r) for r in rows], judge


def cited_ids(claim):
    ids = set(claim.get("evidence_ids", []))
    for sp in claim.get("evidence_spans", []):
        ids.update(t.split("-L")[0] for t in str(sp).replace(" to ", " ").split() if "-L" in t)
    return ids


def per_session(ds, cond):
    recs, judge = records(ds, cond)
    rows, missing = [], 0
    for sid, expl, mapping, raw in recs:
        claims = expl.get("claims", []) or []
        row = {"dataset": ds, "condition": cond, "session_id": sid, "signature": raw.get("normalized_signature"),
               "n_claims": len(claims),
               "parse_error": "parse_error" in raw, "supported": 0, "external": 0, "external_e1_e4": 0, "cites_e5": 0,
               "phantom": 0, "no_span": 0,
               "cost_usd": float(raw["cost_usd"]) if "cost_usd" in raw else np.nan,
               "total_tokens": parse(raw.get("metrics", "{}")).get("total_tokens", np.nan)}
        for t in CLAIM_TYPES:
            row[f"n_{t}"] = row[f"yes_{t}"] = 0
        for i, c in enumerate(claims):
            ans = judge.get(f"{sid}|{i}")
            if ans is None:
                missing += 1
            yes = ans == "YES"
            ids = cited_ids(c)
            row["supported"] += yes
            row["external"] += bool(set(c.get("evidence_ids", [])) & (set(mapping) - {"E0"}))
            row["external_e1_e4"] += bool(ids & {"E1", "E2", "E3", "E4"})
            row["cites_e5"] += "E5" in ids
            row["phantom"] += bool(ids - set(mapping))
            row["no_span"] += ans == "NO_STRUCTURAL"
            t = c.get("type")
            if t in CLAIM_TYPES:
                row[f"n_{t}"] += 1
                row[f"yes_{t}"] += yes
        rows.append(row)
    df = pd.DataFrame(rows)
    has = df["n_claims"] > 0
    df["faithfulness"] = np.where(has, df["supported"] / df["n_claims"].clip(lower=1), np.nan)
    for t in CLAIM_TYPES:
        df[f"faith_{t}"] = np.where(df[f"n_{t}"] > 0, df[f"yes_{t}"] / df[f"n_{t}"].clip(lower=1), np.nan)
    n_op = df["n_observation"] + df["n_pattern_match"]
    df["faith_obs_pat"] = np.where(n_op > 0, (df["yes_observation"] + df["yes_pattern_match"]) / n_op.clip(lower=1),
                                   np.nan)
    df["grounding_breadth"] = np.where(has, df["external"] / df["n_claims"].clip(lower=1), np.nan)
    return df, missing


def summarize(df):
    d = df[df["n_claims"] > 0]
    n_claims = int(df["n_claims"].sum())
    out = {"n_sessions": len(df), "n_sessions_with_claims": len(d), "parse_errors": int(df["parse_error"].sum()),
           "n_claims": n_claims, "claims_per_session": float(d["n_claims"].mean()),
           "faithfulness_mean": float(d["faithfulness"].mean()), "faithfulness_std": float(d["faithfulness"].std(ddof=0)),
           "support_rate": float(df["supported"].sum() / n_claims) if n_claims else np.nan,
           "grounding_breadth": float(d["grounding_breadth"].mean()),
           "e1_e4_citation_rate": float(df["external_e1_e4"].sum() / n_claims) if n_claims else np.nan,
           "e5_citation_rate": float(df["cites_e5"].sum() / n_claims) if n_claims else np.nan,
           "phantom_citations": int(df["phantom"].sum()), "no_span_claims": int(df["no_span"].sum()),
           "cost_usd_per_session": float(df["cost_usd"].mean()) if df["cost_usd"].notna().any() else None,
           "tokens_per_session": float(df["total_tokens"].mean()) if df["total_tokens"].notna().any() else None}
    for t in CLAIM_TYPES:
        n = int(df[f"n_{t}"].sum())
        out[f"n_{t}"] = n
        out[f"support_{t}"] = float(df[f"yes_{t}"].sum() / n) if n else None
    return out


def paired(df_c, df_r, rng, sessions=None, col="faithfulness"):
    a = df_c.dropna(subset=[col]).set_index("session_id")[col]
    b = df_r.dropna(subset=[col]).set_index("session_id")[col]
    common = a.index.intersection(b.index)
    if sessions is not None:
        common = common.intersection(pd.Index(sorted(sessions)))
    diff = (a[common] - b[common]).to_numpy()
    if len(diff) == 0:
        return None
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    boot = diff[idx].mean(axis=1)
    p = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
    return {"n_paired": len(diff), "delta": float(diff.mean()),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "p_wilcoxon": p}


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def matched_sessions(ds):
    """Sessions whose reproduced production BM25 hits equal the full-run E1-E5 mapping."""
    rep = json.load(open(FAIR_DIR / ds / "reproduced_hits.json", encoding="utf-8"))
    full = {r["session_id"]: parse(r["evidence_id_mapping"]) for r in load_jsonl(FULL_RUN[ds])}
    out = set()
    for sid, hits in rep.items():
        got = {"E0": sid, **{f"E{i + 1}": e for i, (e, _) in enumerate(hits)}}
        if sid in full and got == full[sid]:
            out.add(sid)
    return out, len(rep)


def signature_agreement(dfs, ds):
    ref = dfs["ref_rag_on"].set_index("session_id")["signature"]
    vocab = {r.get("normalized_signature") for r in load_jsonl(FULL_RUN[ds]) if r["session_id"] not in set(ref.index)}
    out = {}
    for c, df in dfs.items():
        s = df.set_index("session_id")["signature"]
        s = s[s.index.isin(ref.index)]
        out[c] = {"n_unique": int(s.nunique()), "same_as_rag_on": float((s == ref[s.index]).mean()),
                  "in_full_run_vocab": float(s.isin(vocab).mean())}
    return out


NORMAL_WORDING = re.compile(r"\b(normal|expected|typical(ly)?|healthy|usual(ly)?|would)\b", re.I)
STRUCTURAL_WORDING = re.compile(r"STRUCTURAL|INCOMPLETE_PIPELINE|EXCESS_REPLICATION|MISSING_ACKNOWLEDGMENT|"
                                r"HAS_EXCEPTION|WRITE_FAILURE|NORMAL_FLOW|receives=|addstoredblock=", re.I)


def claim_text_stats(ds, cond):
    """Contrast wording and (HDFS) STRUCTURAL reliance, claim level."""
    recs, judge = records(ds, cond)
    con = [(f"{sid}|{i}", c) for sid, e, m, raw in recs for i, c in enumerate(e.get("claims", []))
           if c.get("type") == "contrast"]
    generic = [k for k, c in con if NORMAL_WORDING.search(c.get("claim", "")) and "E5" not in cited_ids(c)]
    out = {"n_contrast": len(con), "contrast_normal_wording_no_e5": len(generic),
           "support_of_those": (sum(judge.get(k) == "YES" for k in generic) / len(generic)) if generic else None}
    if ds == "HDFS":
        for t in ("pattern_match", "contrast"):
            cl = [(f"{sid}|{i}", c) for sid, e, m, raw in recs for i, c in enumerate(e.get("claims", []))
                  if c.get("type") == t]
            for name, sel in (("mentions_structural", True), ("no_structural", False)):
                ks = [k for k, c in cl if bool(STRUCTURAL_WORDING.search(c.get("claim", ""))) == sel]
                out[f"{t}_{name}"] = {"n": len(ks),
                                      "support": (sum(judge.get(k) == "YES" for k in ks) / len(ks)) if ks else None}
    return out


def bgl_e5_composition():
    """Share of RAG-on E5 windows (sample sessions) with FATAL/FAILURE lines and with alert lines (BGL.log)."""
    recs, _ = records("BGL", "ref_rag_on")
    starts = [int(m["E5"][6:]) for _, _, m, _ in recs if str(m.get("E5", "")).startswith("E_BGL_")]
    need = {j: s for s in set(starts) for j in range(s, s + 10)}
    fatal, alert = defaultdict(bool), defaultdict(bool)
    with open(REPO_ROOT / "logs" / "BGL.log", encoding="utf8") as f:
        for j, line in enumerate(f):
            if j in need:
                t = line.split()
                fatal[need[j]] |= len(t) > 8 and t[8] in ("FATAL", "FAILURE")
                alert[need[j]] |= t[0] != "-"
    return {"n_sessions": len(starts), "e5_with_fatal": sum(fatal[s] for s in starts),
            "e5_with_alert_line": sum(alert[s] for s in starts)}


def fmt(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def configure_split():
    import argparse
    import sys
    sys.path.insert(0, str(REPO_ROOT / "pipelines"))
    from split_artifacts import add_split_args, run_dir_for
    ap = argparse.ArgumentParser(description="RQ2 fair-baseline summary tables")
    add_split_args(ap)
    args = ap.parse_args()
    use_split(args.split_protocol, {ds: run_dir_for(args, ds) for ds in ("BGL", "HDFS")})


def use_split(protocol, run_dirs):
    """Point records() at the RQ2 outputs of a split protocol. Returns True if the reference judge decisions exist
    (also used by rq1_count_check.py and rq1_verifier_stress_test.py)."""
    import sys
    global FAIR_DIR, OUT_DIR
    sys.path.insert(0, str(REPO_ROOT / "pipelines"))
    from split_artifacts import artifacts, require
    SPLIT["protocol"] = protocol
    if protocol == "legacy":
        return True
    FAIR_DIR = OUT_DIR = REPO_ROOT / "results" / f"rq2_fair_{protocol}"
    if not (FAIR_DIR / "rq2_sample.json").exists():
        return False
    SPLIT["sample"] = json.load(open(FAIR_DIR / "rq2_sample.json", encoding="utf-8"))
    for ds in ("BGL", "HDFS"):
        if run_dirs.get(ds):
            FULL_RUN[ds] = require(artifacts(ds, protocol, run_dirs[ds]), "full_run", ds)
        NORAG[ds] = FAIR_DIR / ds / "ref_norag.jsonl"
    LABEL["ref_rag_on"], LABEL["ref_norag_orig"] = f"RAG-on (Round 3)", f"no-RAG (Round 3)"
    return all((FAIR_DIR / ds / "judge_ref_rag_on.json").exists() for ds in ("BGL", "HDFS"))


def main():
    configure_split()
    legacy = SPLIT["protocol"] == "legacy"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    paper_t14 = json.load(open(PAPER_T14, encoding="utf-8"))
    result, all_rows, lines = {}, [], []

    for ds in ("BGL", "HDFS"):
        conds = REFS + [c for c in CONDITIONS if (FAIR_DIR / ds / f"{c}.jsonl").exists()]
        dfs, summ = {}, {}
        for c in conds:
            dfs[c], missing = per_session(ds, c)
            if missing:
                print(f"[WARN] {ds}/{c}: {missing} claims without a judge decision (counted as unsupported)")
            summ[c] = summarize(dfs[c])
            all_rows.append(dfs[c])

        # Sanity check: the reference conditions reproduce the paper's Table 14 faithfulness
        checks = {}
        for c, key in ((("ref_rag_on", "rag_on"), ("ref_norag_orig", "no_rag")) if legacy else ()):
            want, got = paper_t14[ds][key]["mean"], summ[c]["faithfulness_mean"]
            checks[c] = {"paper": want, "recomputed": got, "ok": abs(want - got) < 5e-4}
            print(f"[{'OK' if checks[c]['ok'] else 'WARN'}] {ds} {c}: faithfulness {got:.4f} (paper {want:.4f})")
        if legacy:
            ph2 = json.load(open(PAPER_PHASE2[ds], encoding="utf-8"))["phase2"]
            gb_want, gb_got = ph2["rag_on_grounding_breadth"], summ["ref_rag_on"]["grounding_breadth"]
            checks["grounding_breadth_rag_on"] = {"paper": gb_want, "recomputed": gb_got,
                                                  "ok": abs(gb_want - gb_got) < 5e-4}
            print(f"[{'OK' if checks['grounding_breadth_rag_on']['ok'] else 'WARN'}] {ds} ref_rag_on: grounding "
                  f"breadth {gb_got:.4f} (paper {gb_want:.4f})")

        matched, n_rep = matched_sessions(ds)
        new = [c for c in conds if c not in REFS]
        comps = {}
        for ref in REFS:
            res = {c: paired(dfs[c], dfs[ref], rng) for c in new}
            for c, adj in zip(new, holm([res[c]["p_wilcoxon"] for c in new])):
                res[c]["p_holm"] = adj
            comps[ref] = res
        sens = {}
        for c in new:
            if c in RETRIEVAL_CONDS:
                sens[c] = paired(dfs[c], dfs["ref_rag_on"], rng, sessions=matched)
        by_type = {c: {t: paired(dfs[c], dfs["ref_rag_on"], rng, col=col)
                       for t, col in [(t, f"faith_{t}") for t in CLAIM_TYPES] + [("obs_pat", "faith_obs_pat")]}
                   for c in conds if c != "ref_rag_on"}
        fam = [(c, t) for c in by_type if c in new for t in by_type[c] if by_type[c][t] is not None]
        for (c, t), adj in zip(fam, holm([by_type[c][t]["p_wilcoxon"] for c, t in fam])):
            by_type[c][t]["p_holm"] = adj
        presence = {c: {t: float((dfs[c][f"n_{t}"] > 0).mean()) for t in CLAIM_TYPES} for c in conds}
        text_stats = {c: claim_text_stats(ds, c) for c in conds}
        sig = signature_agreement(dfs, ds)
        result[ds] = {"summary": summ, "vs_reference": comps, "vs_rag_on_matched_hits": sens,
                      "claim_type_vs_rag_on": by_type, "claim_type_holm_family_size": len(fam),
                      "claim_type_presence": presence, "claim_text_stats": text_stats, "signature_agreement": sig,
                      "matched_hits_sessions": [len(matched), n_rep], "sanity_check": checks}

        # ---- text table ----
        n = summ["ref_rag_on"]["n_sessions"]
        lines += [f"RQ2 fair baselines - {ds} (n = {n} sample sessions; judge GPT-4.1, paper prompt)", "=" * 118,
                  f"{'Condition':<22} {'Faith.':>13} {'Support':>8} {'Claims/s':>8} {'Obs':>6} {'Pat':>6} {'Con':>6} "
                  f"{'GB':>6} {'E1-4 cite':>9} {'E5 cite':>8} {'Phantom':>7} {'$/sess':>7}",
                  "-" * 118]
        for c in conds:
            s = summ[c]
            lines.append(f"{LABEL[c]:<22} {fmt(s['faithfulness_mean']):>6} +/-{fmt(s['faithfulness_std'], 2):>4} "
                         f"{fmt(s['support_rate']):>8} {fmt(s['claims_per_session'], 2):>8} "
                         f"{fmt(s['support_observation'], 2):>6} {fmt(s['support_pattern_match'], 2):>6} "
                         f"{fmt(s['support_contrast'], 2):>6} {fmt(s['grounding_breadth']):>6} "
                         f"{fmt(s['e1_e4_citation_rate']):>9} {fmt(s['e5_citation_rate']):>8} {s['phantom_citations']:>7} "
                         f"{fmt(s['cost_usd_per_session'], 4):>7}")
        lines += ["-" * 118, "Paired per-session faithfulness difference (condition - reference), bootstrap 95% CI, "
                  "Wilcoxon signed-rank, Holm-corrected", f"{'Condition':<22} {'vs ' + LABEL['ref_rag_on']:>36} "
                  f"{'vs ' + LABEL['ref_norag_orig']:>36}"]
        for c in new:
            cells = []
            for ref in REFS:
                r = comps[ref][c]
                cells.append(f"{r['delta']:+.3f} [{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}] p={fmt_p(r['p_holm'])}")
            lines.append(f"{LABEL[c]:<22} {cells[0]:>36} {cells[1]:>36}")
        if sens:
            lines.append(f"Sensitivity, vs RAG-on on sessions with reproduced full-run E1-E5 "
                         f"({len(matched)}/{n_rep}; uncorrected p):")
            for c, r in sens.items():
                lines.append(f"  {LABEL[c]:<20} n={r['n_paired']:<4} {r['delta']:+.3f} "
                             f"[{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}] p={fmt_p(r['p_wilcoxon'])}")
        lines += [f"Claim-type support, paired difference vs RAG-on (condition - RAG-on), bootstrap 95% CI, "
                  f"Wilcoxon p Holm-corrected over {len(fam)} tests ({LABEL['ref_norag_orig']} row: uncorrected)", f"{'Condition':<22} " + " ".join(f"{t:>34}" for t in CLAIM_TYPES + ["obs+pat (no contrast)"])]
        for c, res in by_type.items():
            cells = [("-" if r is None else f"{r['delta']:+.3f} [{r['ci95'][0]:+.2f},{r['ci95'][1]:+.2f}] "
                      f"p={fmt_p(r.get('p_holm', r['p_wilcoxon']))}") for r in res.values()]
            lines.append(f"{LABEL[c]:<22} " + " ".join(f"{x:>34}" for x in cells))
        lines += ["Claim-type presence (share of sessions with >= 1 claim of the type) and contrast wording",
                  f"{'Condition':<22} {'obs':>6} {'pat':>6} {'con':>6} {'con normal-wording w/o E5':>27} {'judge YES':>10}"]
        for c in conds:
            pr, ts = presence[c], text_stats[c]
            lines.append(f"{LABEL[c]:<22} {pr['observation']:>6.2f} {pr['pattern_match']:>6.2f} {pr['contrast']:>6.2f} "
                         f"{ts['contrast_normal_wording_no_e5']:>14}/{ts['n_contrast']:<12} "
                         f"{fmt(ts['support_of_those']):>10}")
        if ds == "HDFS":
            lines.append("HDFS claims mentioning the STRUCTURAL summary or a tag: judge support (n)")
            for c in conds:
                ts = text_stats[c]
                cells = [f"{t[:3]} mention {fmt(ts[f'{t}_mentions_structural']['support'], 2)} "
                         f"(n={ts[f'{t}_mentions_structural']['n']}) / none {fmt(ts[f'{t}_no_structural']['support'], 2)} "
                         f"(n={ts[f'{t}_no_structural']['n']})" for t in ("pattern_match", "contrast")]
                lines.append(f"  {LABEL[c]:<20} " + " | ".join(cells))
        if ds == "BGL":
            e5 = bgl_e5_composition()
            result[ds]["e5_composition"] = e5
            lines.append(f"BGL RAG-on E5 windows: {e5['e5_with_fatal']}/{e5['n_sessions']} contain FATAL/FAILURE lines "
                         f"({e5['e5_with_fatal'] / e5['n_sessions']:.1%}); {e5['e5_with_alert_line']} contain an alert line")
        lines += ["Signature agreement", f"{'Condition':<22} {'unique':>7} {'= RAG-on':>9} {'in vocab':>9}"]
        for c, r in sig.items():
            lines.append(f"{LABEL[c]:<22} {r['n_unique']:>7} {r['same_as_rag_on']:>9.3f} {r['in_full_run_vocab']:>9.3f}")
        pe = {c: summ[c]["parse_errors"] for c in new if summ[c]["parse_errors"]}
        lines += [f"Parse errors (sessions without claims, excluded from Faith.): {pe if pe else 'none'}", "=" * 118, ""]

    lines += ["Notes:",
              "  Faith. = semantic faithfulness: per session supported/claims, mean +/- std over sessions (notebook 11).",
              "  Support = claim-level supported/claims. Obs/Pat/Con = claim-level support by claim type.",
              "  GB = grounding breadth as computed in notebook 11 (paper Table 14): per-session fraction of claims whose",
              "  evidence_ids cite any prompt ID other than E0 (E5 included). E1-4 / E5 cite = claim-level citation rates.",
              "  'in vocab' = signature occurs among the full-run signatures of the non-sample sessions.",
              "  Phantom = claims citing an evidence ID that was not in the prompt (judged NO).",
              ("  Reference rows use the paper's judge decisions (notebook 11 caches); $/sess = Reasoner cost at the"
               if legacy else "  Reference rows: Round 3 RAG-on run and no-RAG rerun, judged like all conditions; $/sess = cost at the"),
              "  ledger's conservative prices (GPT-5.1 $2/$10 per 1M tokens), not shown for references."]
    text = "\n".join(lines)
    print("\n" + text)
    with open(OUT_DIR / "summary_fair_baselines.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(OUT_DIR / "summary_fair_baselines.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    pd.concat(all_rows).to_csv(OUT_DIR / "per_session_faithfulness.csv", index=False, encoding="utf-8")
    if not legacy:
        result["_sources"] = {"split_protocol": SPLIT["protocol"], "runs": {k: str(v) for k, v in FULL_RUN.items()},
                              "sample": {k: len(v) for k, v in SPLIT["sample"].items() if k != "_meta"}}
        with open(OUT_DIR / "summary_fair_baselines.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    print("[OK] Saved summary_fair_baselines.txt, summary_fair_baselines.json, per_session_faithfulness.csv "
          f"to {OUT_DIR.relative_to(REPO_ROOT)}/")


if __name__ == "__main__":
    main()
