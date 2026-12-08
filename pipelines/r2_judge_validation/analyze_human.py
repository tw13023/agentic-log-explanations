"""
Round-2 judge validation: human-reference analysis, specification frozen before real labels are examined
(action plan 7.4, 18.6, 24.2 C1/C2, 24.4; SPEC below). Synthetic tests: test_analysis.py.

Human reference (C1). Stage-specific and snapshot-bound: Stage 1 (HS, JS-cited-v4 view) and Stage 2 (HA-gen,
JA-gen-v4 view) are separate references. Per claim: the two raters' LOCKED snapshot labels when they agree; otherwise
the author's latest decision from the one frozen disagreement set of that stage whose basis equals both current
snapshots; otherwise unresolved. unable_to_assess (U) is a resolved label but not binary evidence of support. Without
both snapshots the result is PROVISIONAL (latest live labels, no adjudication) and never final.

Primary reliability cells (24.4). Published J0 versus HS for C1 contrast and RAG-on contrast, BGL and HDFS: four
cells, FAR and FRR = eight primary endpoints. Raw confusion counts, U and unresolved counts, assessable coverage,
pointwise 95% Wilson intervals and Bonferroni family-wise Wilson intervals at 1 - 0.05/8. Zero denominators: N/A.
Fewer than 20 human-supported or 20 human-unsupported assessable claims: precision warning (not a validity rule).
Error among accepted, prevalence and judge-human agreement/kappa are descriptive.

Paired human family (HDFS, the 90 session/type pairs). C6 HS - RAG-on HS; RAG-on HA-gen - RAG-on HS;
C6 HS - RAG-on HA-gen. Per type and pooled with equal one-third population weight per type; common-assessable pair
denominators with coverage and U bounds; pointwise 95% and family-wise 1 - 0.05/3 intervals. HA-gen is a broader
evidence endpoint (support with generation context), not strict cited support. Also reported timing-compliant
(pairs whose Stage-2 displays break the 24-hour rule (policy 24h-20261118) are dropped) next to the intention-to-release result.

Weighted secondary estimates (Q23). Within a dataset/condition domain, inverse inclusion weights w = N_dataset/n_block
from the frozen sample metadata (C6 inherits its paired RAG-on block). Ratios of weighted totals (FAR = weighted FP /
weighted human-unsupported), never averages of stratum rates. Uncertainty: ratio linearization within each fixed
block with the finite-population factor (1 - n/N); blocks are combined with the Cauchy bound
V <= (sum_h sqrt(V_h))^2 because cross-block covariances are not identified. The normal interval is a conservative
linearization approximation, not exact coverage. Sparse/degenerate blocks are flagged. U bounds use the weighted
extreme completions. C1 covers contrast only (no all-type estimate). The eligible frame excludes exposed sessions.

Secondary cells: JS/HS, JA-gen/HA-gen, raw-only vs cited-summary subgroups, per-rater sensitivity (J0 versus each
rater's locked labels), and a majority-vote sensitivity on the primary cells that uses the third-person adjudicator's
BLIND answer as an independent third label (author decision 2026-11-17). Pointwise descriptive intervals only.

Usage:
  python pipelines/r2_judge_validation/analyze_human.py --store <labels.sqlite> --sample <sample.json> [--keys <dir>]
"""

import argparse
import json
import math
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import label_store as ls  # noqa: E402

SPEC = "24.4-human-analysis-v1.1-20261117"  # v1.1: third-person blind adjudication sensitivity
RECON = REPO_ROOT / "results/r2_judge_validation/20261116_211315"
DB = REPO_ROOT / "results/r2_judge_validation/study_state.sqlite"
RATERS = ("A", "B")
Z95 = NormalDist().inv_cdf(1 - 0.05 / 2)
Z_PRIMARY = NormalDist().inv_cdf(1 - 0.05 / 8 / 2)  # 8 primary endpoints
Z_PAIRED = NormalDist().inv_cdf(1 - 0.05 / 3 / 2)  # 3 paired contrasts
MIN_CLASS = 20
PRIMARY_CELLS = ("BGL/c1_norag_e0only/contrast", "BGL/rag_on/contrast",
                 "HDFS/c1_norag_e0only/contrast", "HDFS/rag_on/contrast")
TYPES = ("observation", "pattern_match", "contrast")


# ---------------------------------------------------------------------------------------------------------------
# Intervals and 2x2 rates

def wilson(k, n, z=Z95):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def kappa2(tp, fp, tn, fn):
    n = tp + fp + tn + fn
    if n == 0:
        return None, None
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n / n
    return po, ((po - pe) / (1 - pe) if pe < 1 else None)


def rates(tp, fp, tn, fn, z_fw=None):
    po, kap = kappa2(tp, fp, tn, fn)
    out = {"TP": tp, "FP": fp, "TN": tn, "FN": fn,
           "FAR": fp / (fp + tn) if fp + tn else None, "FAR_ci95": wilson(fp, fp + tn),
           "FRR": fn / (tp + fn) if tp + fn else None, "FRR_ci95": wilson(fn, tp + fn),
           "error_among_accepted": fp / (tp + fp) if tp + fp else None,
           "human_support_prevalence": (tp + fn) / (tp + fp + tn + fn) if tp + fp + tn + fn else None,
           "judge_acceptance": (tp + fp) / (tp + fp + tn + fn) if tp + fp + tn + fn else None,
           "judge_human_agreement": po, "judge_human_kappa": kap,
           "precision_warning": (tp + fn) < MIN_CLASS or (fp + tn) < MIN_CLASS}
    if z_fw is not None:
        out["FAR_ci_familywise"] = wilson(fp, fp + tn, z_fw)
        out["FRR_ci_familywise"] = wilson(fn, tp + fn, z_fw)
    return out


def u_bounds(tp, fp, tn, fn, uy, un):
    """Min/max FAR and FRR over all feasible completions of U items (7.4); identification bounds, not CIs."""
    fars, frrs = [], []
    for a in range(uy + 1):
        for b in range(un + 1):
            TP, FP, TN, FN = tp + a, fp + uy - a, tn + un - b, fn + b
            if FP + TN:
                fars.append(FP / (FP + TN))
            if TP + FN:
                frrs.append(FN / (TP + FN))
    return {"FAR": [min(fars), max(fars)] if fars else None, "FRR": [min(frrs), max(frrs)] if frrs else None}


# ---------------------------------------------------------------------------------------------------------------
# Human reference (C1)

def reference(con, stage, expected, raters=RATERS, keys=None):
    """Stage-specific reference. Returns ({claim_id: label|None}, {rater: {claim_id: label}}, status)."""
    snaps = {r: ls.snapshot(con, r, stage) for r in raters}
    problems = []
    lab = {}
    if all(snaps.values()):
        for r in raters:
            lab[r] = {v["claim_id"]: v["label"] for v in snaps[r]["items"].values()}
        adj, set_id = ls.adjudicated(con, stage, raters)
    else:
        problems.append("not all rater snapshots of this stage are locked: PROVISIONAL, live labels, no adjudication")
        for r in raters:
            lab[r] = {c: row["label"] for c, row in ls.latest_labels(con, r, stage).items()}
        adj, set_id = {}, None
    if keys is not None:  # expected item identities: snapshot item IDs must be the keyed items of these claims
        for r in raters:
            if snaps[r]:
                for iid, v in snaps[r]["items"].items():
                    k = keys.get((r, stage, iid))
                    if k is None or k != v["claim_id"]:
                        problems.append(f"rater {r} stage {stage}: item {iid} not in its key or mapped to another claim")
    ref = {}
    for cid in expected:
        a, b = (lab[r].get(cid) for r in raters)
        if a is not None and a == b:
            ref[cid] = a
        elif a is not None and b is not None and cid in adj:
            ref[cid] = adj[cid]
        else:
            ref[cid] = None
    for r in raters:
        miss = [c for c in expected if c not in lab[r]]
        extra = [c for c in lab[r] if c not in set(expected)]
        if miss:
            problems.append(f"rater {r} stage {stage}: {len(miss)} expected claims without a label")
        if extra:
            problems.append(f"rater {r} stage {stage}: {len(extra)} labels for unexpected claims")
    unresolved = sum(v is None for v in ref.values())
    if unresolved:
        problems.append(f"stage {stage}: {unresolved} claims without a resolved reference")
    status = {"stage": stage, "final": not problems, "problems": problems, "adjudication_set": set_id,
              "snapshot_sha256": {r: (snaps[r] or {}).get("sha") for r in raters},
              "n_expected": len(expected), "n_resolved": len(expected) - unresolved,
              "n_unable_to_assess": sum(v == "unable_to_assess" for v in ref.values())}
    return ref, lab, status


def majority_reference(con, stage, expected, raters=RATERS):
    """Sensitivity reference (author decision 2026-11-17): the two raters' locked labels plus the adjudicator's BLIND
    answer (given before the raters' answers were shown) as an independent third label. Agreement of A and B, else the
    label shared by the blind answer and one rater; a three-way split or a missing blind answer stays unresolved."""
    snaps = {r: ls.snapshot(con, r, stage) for r in raters}
    if not all(snaps.values()):
        return {c: None for c in expected}, {"available": False}
    lab = {r: {v["claim_id"]: v["label"] for v in snaps[r]["items"].values()} for r in raters}
    blind, adj = ls.blind_labels(con, stage, raters)
    final, _ = ls.adjudicated(con, stage, raters)
    ref, three_way, no_blind = {}, 0, 0
    for c in expected:
        a, b = (lab[r].get(c) for r in raters)
        if a is not None and a == b:
            ref[c] = a
        elif c in blind and blind[c] in (a, b):
            ref[c] = blind[c]
        else:
            ref[c] = None
            three_way += c in blind
            no_blind += c not in blind
    dis = [c for c in expected if lab[raters[0]].get(c) != lab[raters[1]].get(c)]
    info = {"available": True, "adjudicator": adj, "n_disagreements": len(dis),
            "n_blind": sum(c in blind for c in dis), "three_way_splits": three_way, "missing_blind": no_blind,
            "blind_agrees_with": {r: sum(blind.get(c) == lab[r].get(c) for c in dis if c in blind) for r in raters},
            "final_differs_from_blind": sum(1 for c in dis if c in blind and c in final and final[c] != blind[c])}
    return ref, info


def key_map(keys_dir):
    out = {}
    for p in Path(keys_dir).glob("key_rater_*.json"):
        k = json.loads(p.read_text(encoding="utf-8"))
        for iid, v in k["items"].items():
            out[(k["rater"], k["stage"], iid)] = v["claim_id"]
    return out


# ---------------------------------------------------------------------------------------------------------------
# Judge decisions

def judge_published(recon=RECON):
    out = {}
    for x in open(Path(recon) / "claims_inventory.jsonl", encoding="utf-8"):
        r = json.loads(x)
        out[r["claim_id"]] = r["published_decision"]
    return out


def judge_policy(policy, runs, db=DB):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    out = {}
    q = ("SELECT a.claim_id, o.status, o.decision FROM aliases a JOIN obs o ON a.run_id=o.run_id AND "
         "a.obs_id=o.obs_id WHERE a.policy=? AND a.run_id IN (%s)" % ",".join("?" * len(runs)))
    for cid, st, dec in con.execute(q, (policy, *runs)):
        out[cid] = dec if st == "ok" else None
    return out


# ---------------------------------------------------------------------------------------------------------------
# Unweighted cells

def classify(h, j):
    if j not in ("YES", "NO"):
        return "judge_missing"
    if h is None:
        return "human_unresolved"
    if h == "unable_to_assess":
        return "U_yes" if j == "YES" else "U_no"
    if h == "supported":
        return "TP" if j == "YES" else "FN"
    return "FP" if j == "YES" else "TN"


def cells(claims, human, judge, keyfn, z_fw=None):
    acc = defaultdict(lambda: defaultdict(int))
    for c in claims:
        for k in keyfn(c):
            acc[k][classify(human.get(c["claim_id"]), judge.get(c["claim_id"]))] += 1
            acc[k]["n"] += 1
    out = {}
    for k, x in sorted(acc.items()):
        tp, fp, tn, fn = x["TP"], x["FP"], x["TN"], x["FN"]
        out[k] = {**rates(tp, fp, tn, fn, z_fw), "n_claims": x["n"],
                  "unable_to_assess": {"judge_YES": x["U_yes"], "judge_NO": x["U_no"]},
                  "U_identification_bounds": u_bounds(tp, fp, tn, fn, x["U_yes"], x["U_no"]),
                  "human_unresolved": x["human_unresolved"], "judge_missing_or_invalid": x["judge_missing"],
                  "assessable_coverage": (tp + fp + tn + fn) / x["n"] if x["n"] else None}
    return out


def by_type(c):
    return [f"{c['dataset']}/{c['condition']}/{c['type']}"]


def by_type_and_summary(c):
    return by_type(c) + [by_type(c)[0] + "/" + ("cited-summary" if c["genuine_cited_summary"] else "raw-only")]


# ---------------------------------------------------------------------------------------------------------------
# Design-based weighted ratios (Q23)

def block_of(c):
    """Fixed sampling block of a claim; C6 counterparts inherit their paired RAG-on block."""
    return f"{c['dataset']}/rag_on/{c['type']}" if c["condition"] == "c6_no_structural" else \
        f"{c['dataset']}/{c['condition']}/{c['type']}"


def weighted_ratio(units, lo=0.0, hi=1.0, z=Z95):
    """units: [{"block", "N", "n", "num", "den"}]; every sampled unit of each block involved must be listed (units
    outside the domain carry num = den = 0). R = sum(w num) / sum(w den), w = N/n. Variance: linearized block totals
    with finite-population factor, combined with the Cauchy bound (conservative; cross-block covariance unknown)."""
    blocks = defaultdict(list)
    for u in units:
        blocks[u["block"]].append(u)
    X = sum(u["N"] / u["n"] * u["den"] for u in units)
    if X == 0:
        return {"estimate": None, "note": "zero weighted denominator (N/A)"}
    R = sum(u["N"] / u["n"] * u["num"] for u in units) / X
    sds, flags = [], []
    for b, us in sorted(blocks.items()):
        N, n = us[0]["N"], us[0]["n"]
        if len(us) != n or any(u["N"] != N or u["n"] != n for u in us):
            raise ValueError(f"block {b}: {len(us)} units listed for n = {n}, or inconsistent N/n")
        e = [u["num"] - R * u["den"] for u in us]
        m = sum(e) / n
        s2 = sum((x - m) ** 2 for x in e) / (n - 1) if n > 1 else 0.0
        v = N * N * (1 - n / N) * s2 / n
        sds.append(math.sqrt(v))
        ndom = sum(1 for u in us if u["den"])
        if ndom < 2 or s2 == 0:
            flags.append(f"{b}: sparse or degenerate variance (domain units {ndom}, s2 {s2:.3g})")
    se = sum(sds) / X
    return {"estimate": R, "se_conservative": se,
            "ci": [max(lo, R - z * se), min(hi, R + z * se)],
            "interval_method": "ratio linearization within fixed blocks, FPC, Cauchy bound across blocks; "
                               "conservative normal approximation",
            "weighted_denominator": X, "n_domain_units": sum(1 for u in units if u["den"]), "flags": flags}


def frame(claims):
    """Per block: N and n from the frozen sample metadata; sampled sessions of that block."""
    out = {}
    for c in claims:
        b = block_of(c)
        N, n = c["inclusion_prob"]["den"], c["inclusion_prob"]["num"]
        if b in out and (out[b]["N"], out[b]["n"]) != (N, n):
            raise ValueError(f"inconsistent inclusion metadata in block {b}")
        out.setdefault(b, {"N": N, "n": n, "sessions": set()})["sessions"].add(c["session_id"])
    return out


def domain_units(claims, fr, blocks, value):
    """Units for all sampled sessions of the given blocks; value(claim or None) -> (num, den)."""
    idx = {(block_of(c), c["session_id"], c["condition"]): c for c in claims}
    units = []
    for b in blocks:
        for s in sorted(fr[b]["sessions"]):
            num, den = value(b, s, idx)
            units.append({"block": b, "N": fr[b]["N"], "n": fr[b]["n"], "num": num, "den": den})
    return units


def support_value(human, cond, fill_u=None):
    def f(b, s, idx):
        c = idx.get((b, s, cond))
        h = human.get(c["claim_id"]) if c else None
        if h == "unable_to_assess" and fill_u is not None:
            return fill_u, 1
        if h in ("supported", "unsupported"):
            return int(h == "supported"), 1
        return 0, 0
    return f


def error_value(human, judge, cond, kind, fill=None):
    """kind FAR: num = judge YES & unsupported, den = unsupported. kind FRR: num = judge NO & supported,
    den = supported. fill: {'YES': label, 'NO': label} completion for U items (weighted U bounds)."""
    def f(b, s, idx):
        c = idx.get((b, s, cond))
        if c is None:
            return 0, 0
        h, j = human.get(c["claim_id"]), judge.get(c["claim_id"])
        if j not in ("YES", "NO"):
            return 0, 0
        if h == "unable_to_assess" and fill is not None:
            h = fill[j]
        if kind == "FAR":
            return (int(j == "YES"), 1) if h == "unsupported" else (0, 0)
        return (int(j == "NO"), 1) if h == "supported" else (0, 0)
    return f


def weighted_domain(claims, fr, blocks, cond, human, judge=None):
    """Weighted support (and FAR/FRR when a judge is given) for one dataset/condition domain, with U bounds."""
    out = {"blocks": list(blocks), "condition": cond,
           "support": weighted_ratio(domain_units(claims, fr, blocks, support_value(human, cond))),
           "support_U_bounds": [weighted_ratio(domain_units(claims, fr, blocks, support_value(human, cond, v)))
                                ["estimate"] for v in (0, 1)]}
    if judge is not None:
        for kind, lo_fill, hi_fill in (("FAR", {"YES": "supported", "NO": "unsupported"},
                                        {"YES": "unsupported", "NO": "supported"}),
                                       ("FRR", {"YES": "supported", "NO": "unsupported"},
                                        {"YES": "unsupported", "NO": "supported"})):
            out[kind] = weighted_ratio(domain_units(claims, fr, blocks, error_value(human, judge, cond, kind)))
            out[kind + "_U_bounds"] = [weighted_ratio(domain_units(claims, fr, blocks,
                                                                   error_value(human, judge, cond, kind, f)))
                                       ["estimate"] for f in (lo_fill, hi_fill)]
    return out


# ---------------------------------------------------------------------------------------------------------------
# Paired human family (HDFS)

def y(label, fill=None):
    if label in ("supported", "unsupported"):
        return int(label == "supported")
    if label == "unable_to_assess":
        return fill
    return None


def paired_family(claims, fr, hs, ha, drop_claims=frozenset()):
    """Three paired contrasts on the HDFS RAG-on/C6 session-type pairs; equal weight per type through w = N/n."""
    pairs = {}
    for c in claims:
        if c["dataset"] == "HDFS" and c["condition"] in ("rag_on", "c6_no_structural"):
            pairs.setdefault((block_of(c), c["session_id"]), {})[c["condition"]] = c["claim_id"]
    outcome = {"C6_HS": lambda p: hs.get(p["c6_no_structural"]), "RAG_HS": lambda p: hs.get(p["rag_on"]),
               "RAG_HAgen": lambda p: ha.get(p["rag_on"])}
    contrasts = {"C6_HS_minus_RAG_HS": ("C6_HS", "RAG_HS"), "RAG_HAgen_minus_RAG_HS": ("RAG_HAgen", "RAG_HS"),
                 "C6_HS_minus_RAG_HAgen": ("C6_HS", "RAG_HAgen")}
    blocks = sorted({b for b, _ in pairs})
    res = {}
    for name, (a, b_) in contrasts.items():
        def unit_fn(mode):
            def f(blk, s, idx):
                p = pairs.get((blk, s))
                if p is None or any(p.get(k) in drop_claims for k in ("rag_on", "c6_no_structural")):
                    return 0, 0
                la, lb = outcome[a](p), outcome[b_](p)
                if la is None or lb is None:
                    return 0, 0  # unresolved: excluded and counted below
                if mode == "assessable":
                    ya, yb = y(la), y(lb)
                    return (ya - yb, 1) if ya is not None and yb is not None else (0, 0)
                lo = mode == "min"
                ya = [y(la)] if y(la) is not None else [0, 1]
                yb = [y(lb)] if y(lb) is not None else [0, 1]
                d = (min(ya) - max(yb)) if lo else (max(ya) - min(yb))
                return d, 1
            return f
        per_type = {}
        for t in TYPES:
            bl = [x for x in blocks if x.endswith("/" + t)]
            if bl:
                per_type[t] = weighted_ratio(domain_units(claims, fr, bl, unit_fn("assessable")), -1.0, 1.0)
        pooled = weighted_ratio(domain_units(claims, fr, blocks, unit_fn("assessable")), -1.0, 1.0)
        fw = weighted_ratio(domain_units(claims, fr, blocks, unit_fn("assessable")), -1.0, 1.0, Z_PAIRED)
        pooled["ci_familywise"] = fw.get("ci")
        n_pairs = sum(1 for p in pairs.values() if not any(v in drop_claims for v in p.values()))
        n_unres = sum(1 for p in pairs.values() if outcome[a](p) is None or outcome[b_](p) is None)
        res[name] = {"pooled_equal_type_weight": pooled, "per_type": per_type,
                     "U_bounds_pooled": [weighted_ratio(domain_units(claims, fr, blocks, unit_fn(m)), -1.0, 1.0)
                                         ["estimate"] for m in ("min", "max")],
                     "n_pairs": n_pairs, "n_pairs_unresolved": n_unres,
                     "common_assessable_coverage": (pooled.get("n_domain_units") or 0) / n_pairs if n_pairs else None}
    return res


# ---------------------------------------------------------------------------------------------------------------

def timing_deviations(con, stage2_claims, raters=RATERS):
    bad = set()
    out = {}
    for r in raters:
        ids = set(ls.interval_violations(con, r))
        rows = [e for e in con.execute("SELECT display_id, claim_id FROM exposures WHERE rater=? AND stage=2", (r,))]
        cl = {e[1] for e in rows if e[0] in ids}
        out[r] = {"violating_displays": sorted(ids), "claims": sorted(cl)}
        bad |= cl
    return out, bad & set(stage2_claims)


def analyze(con, sample, judges, keys=None):
    claims = sample["claims"]
    fr = frame(claims)
    s1_ids = [c["claim_id"] for c in claims]
    panel = [c for c in claims if c["panel_stage2"]]
    hs, lab1, st1 = reference(con, 1, s1_ids, keys=keys)
    ha, lab2, st2 = reference(con, 2, [c["claim_id"] for c in panel], keys=keys)
    timing, late = timing_deviations(con, [c["claim_id"] for c in panel])
    j0, js, jag = judges["J0"], judges["JS-cited-v4"], judges["JA-gen-v4"]
    prim = [c for c in claims if by_type(c)[0] in PRIMARY_CELLS]
    res = {"spec": SPEC, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "final": st1["final"] and st2["final"], "reference_status": {"stage1_HS": st1, "stage2_HAgen": st2},
           "pre_adjudication_agreement": {"stage1": ls.agreement(con, 1, provisional=True),
                                          "stage2": ls.agreement(con, 2, provisional=True)},
           "post_context_stage1_revisions": {r: len(ls.post_context_revisions(con, r)) for r in RATERS},
           "stage2_timing": {"deviations": timing, "claims_with_early_display": sorted(late)},
           "primary_J0_vs_HS": cells(prim, hs, j0, by_type, Z_PRIMARY),
           "secondary": {
               "J0_vs_HS_all_strata": cells(claims, hs, j0, by_type_and_summary),
               "JS_vs_HS_all_strata": cells(claims, hs, js, by_type_and_summary),
               "JAgen_vs_HAgen_panel": cells(panel, ha, jag, by_type_and_summary),
               **{f"J0_vs_rater_{r}_locked": cells(claims, lab1[r], j0, by_type) for r in RATERS}},
           "sensitivity_majority_vote": {},
           "paired_HDFS_family": {"intention_to_release": paired_family(claims, fr, hs, ha),
                                  "timing_compliant": paired_family(claims, fr, hs, ha, frozenset(late))},
           "weighted_secondary": {}}
    mv, mv_info = majority_reference(con, 1, s1_ids)
    res["sensitivity_majority_vote"] = {"stage1": mv_info,
                                        "primary_J0_vs_majority": cells(prim, mv, j0, by_type, Z_PRIMARY)}
    w = res["weighted_secondary"]
    for ds in ("BGL", "HDFS"):
        rag = [f"{ds}/rag_on/{t}" for t in TYPES]
        w[f"{ds}/rag_on/all_types_J0"] = weighted_domain(claims, fr, rag, "rag_on", hs, j0)
        w[f"{ds}/c1_norag_e0only/contrast_J0"] = weighted_domain(claims, fr, [f"{ds}/c1_norag_e0only/contrast"],
                                                                 "c1_norag_e0only", hs, j0)
    w["HDFS/c6_no_structural/all_types_J0"] = weighted_domain(claims, fr, [f"HDFS/rag_on/{t}" for t in TYPES],
                                                              "c6_no_structural", hs, j0)
    w["BGL+HDFS/rag_on/contrast_J0 (secondary; each dataset shown above)"] = weighted_domain(
        claims, fr, ["BGL/rag_on/contrast", "HDFS/rag_on/contrast"], "rag_on", hs, j0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--keys", help="keys directory, to verify expected item identities")
    ap.add_argument("--out", default=str(REPO_ROOT / "results/r2_judge_validation/analysis"))
    a = ap.parse_args()
    sample = json.loads(Path(a.sample).read_text(encoding="utf-8"))
    con = sqlite3.connect(f"file:{a.store}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    judges = {"J0": judge_published(), "JS-cited-v4": judge_policy("JS-cited-v4", ("R4-HDFS-full", "R4-sampleJS")),
              "JA-gen-v4": judge_policy("JA-gen-v4", ("R4-HDFS-full",))}
    res = analyze(con, sample, judges, key_map(a.keys) if a.keys else None)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    p = Path(a.out) / f"human_validation_{time.strftime('%Y%m%d_%H%M%S')}.json"
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    tmp.replace(p)
    print(f"[{'OK' if res['final'] else 'WARN'}] {p} (final={res['final']}; "
          + "; ".join(res["reference_status"]["stage1_HS"]["problems"] +
                      res["reference_status"]["stage2_HAgen"]["problems"])[:400] + ")")


if __name__ == "__main__":
    main()
