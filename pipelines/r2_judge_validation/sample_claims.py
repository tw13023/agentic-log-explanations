"""
Round-2 judge validation: seeded, frozen-once claim sample (action plan 7.3 as amended by 20.2 Q15/Q16 and 20.3 F4).

Design "fixed-blocks-v2": for each dataset, exclude every session of the three human-audit key files (51 sessions),
take ONE seeded uniform random permutation of the remaining (complete-frame) sessions and assign fixed disjoint
blocks: positions 1-50 RAG-on contrast, 51-70 RAG-on observation, 71-90 RAG-on pattern-match, 91-130 C1 contrast.
HDFS adds the C6 claim of the same session and type for each HDFS RAG-on claim (90). Total 350 unique claims.
No mention quota (Q16 dropped it). Each claim's unconditional inclusion probability is n_block / N_dataset (stored as
integers), and a C6 counterpart inherits its RAG-on probability. A frame too small for 130 sessions stops the draw.

Selection never reads judge decisions, 17.6 transitions or human labels; flags (mention, cited summary, 17.6
membership) are recorded after selection for analysis only. The frozen sample pins the seed, design version, this
file's SHA-256, the exclusion list and key-file hashes, and the inventory hash; a later call verifies all of them and
never redraws.

Usage:
  python pipelines/r2_judge_validation/sample_claims.py --recon <v4 run> --check
  python pipelines/r2_judge_validation/sample_claims.py --recon <v4 run> --draw --out <dir>
  python pipelines/r2_judge_validation/sample_claims.py --round3 --recon <Round 3 run> --draw --out <dir>

Round 3 (task T9, author decision 15): same design and blocks on the Round 3 RQ2 frames; seed SEED_R3, fixed before
any Round 3 label or judge call; the exclusion list is every session shown to raters in Round 2 (Table 13 sample,
the Round 2 350-claim sample, the audit keys), as in the Round 3 Table 13 sample. The concurrent Round 3 Table 13
sample is not excluded (Round 2 did not exclude its Table 13 sample either).
"""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SEED = 20261117  # fixed before any human label or new judge call
DESIGN = "fixed-blocks-v2"
EXPOSED_KEYS = [REPO_ROOT / "thesis/revision_notes/judge_audit_pilot_key.json",
                REPO_ROOT / "thesis/revision_notes/contrast_audit_key.json",
                REPO_ROOT / "thesis/revision_notes/contrast_audit_ragon_key.json"]
BLOCKS = [("rag_on", "contrast", 50), ("rag_on", "observation", 20), ("rag_on", "pattern_match", 20),
          ("c1_norag_e0only", "contrast", 40)]
EXPECTED_EXCLUSIONS = {"BGL": 26, "HDFS": 25}
SEED_R3 = 20261207  # fixed 2026-12-07 before any Round 3 human label or judge-validation call
R2_EXPOSURE_FILES = [REPO_ROOT / "results/human_eval_postfix_prepared.json",
                     REPO_ROOT / "results/r2_judge_validation/sample/sample.json"] + EXPOSED_KEYS
EXPECTED_EXCLUSIONS_R3 = {"BGL": 200, "HDFS": 196}  # all Round 2 rater-exposed sessions (counted 2026-12-07)


def r2_rater_exposed_sessions():
    """Every (dataset, session) shown to raters in Round 2."""
    out = set()
    t13, jv = R2_EXPOSURE_FILES[0], R2_EXPOSURE_FILES[1]
    for ds, recs in json.load(open(t13, encoding="utf-8")).items():
        out |= {(ds, r["session_id"]) for r in recs}
    out |= {(c["dataset"], c["session_id"]) for c in json.load(open(jv, encoding="utf-8"))["claims"]}
    return out | exposed_sessions()


def exposed_sessions(keys=EXPOSED_KEYS):
    out = set()
    for p in keys:
        for x in json.load(open(p, encoding="utf-8")):
            out.add((x["ds"], x["sid"]))
    return out


def file_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def draw(inv, excluded, seed=SEED):
    """Pure function of (inventory, exclusions, seed). Never reads judge decisions."""
    by = {(r["dataset"], r["condition"], r["session_id"], r["type"]): r for r in inv}
    claims, strata = [], []
    for ds in ("BGL", "HDFS"):
        frame = sorted({r["session_id"] for r in inv if r["dataset"] == ds} - {s for d, s in excluded if d == ds})
        need = sum(n for _, _, n in BLOCKS)
        if len(frame) < need:
            raise SystemExit(f"[FAIL] {ds}: eligible frame has {len(frame)} sessions, design needs {need}; no fallback")
        perm = frame[:]
        random.Random(f"{seed}|{DESIGN}|{ds}").shuffle(perm)
        pos = 0
        for cond, typ, n in BLOCKS:
            block = perm[pos:pos + n]
            pos += n
            name = f"{ds}/{cond}/{typ}"
            strata.append({"stratum": name, "n": n, "N_dataset": len(frame), "positions": [pos - n + 1, pos]})
            for s in block:
                for c, label in ([(cond, name)] + ([("c6_no_structural", name + " -> C6")]
                                                   if ds == "HDFS" and cond == "rag_on" else [])):
                    key = (ds, c, s, typ)
                    if key not in by:
                        raise SystemExit(f"[FAIL] missing claim {key}; frame is not complete")
                    r = by[key]
                    claims.append({"claim_id": r["claim_id"], "dataset": ds, "condition": c, "session_id": s,
                                   "type": typ, "stratum": label,
                                   "inclusion_prob": {"num": n, "den": len(frame)},
                                   "panel_stage2": ds == "HDFS" and c == "rag_on"})
    return claims, strata


def annotate_flags(claims, inv):
    """Post-selection descriptive flags (never used for selection)."""
    by = {r["claim_id"]: r for r in inv}
    for c in claims:
        r = by[c["claim_id"]]
        c["summary_mention"] = bool(r["summary_mention"])
        c["genuine_cited_summary"] = bool(r["genuine_summary_citation_slots"])
        c["in_17_6_diagnostic"] = c["genuine_cited_summary"] and c["condition"] == "rag_on" and c["dataset"] == "HDFS"
        c["v4_flags"] = r.get("v4", {}).get("flags", [])
    return claims


def identity(recon, excluded, keys=EXPOSED_KEYS):
    return {"design": DESIGN, "seed": SEED, "code_sha256": file_sha(__file__),
            "claims_inventory_sha256": file_sha(Path(recon) / "claims_inventory.jsonl"),
            "packets_v4_sha256": file_sha(Path(recon) / "packets_v4.jsonl"),
            "exposure_key_sha256": {Path(p).name: file_sha(p) for p in keys},
            "excluded_sessions": sorted(f"{d}|{s}" for d, s in excluded)}


def freeze(recon, out_dir, inv=None, excluded=None, keys=EXPOSED_KEYS, seed=SEED):
    recon = Path(recon)
    if inv is None:
        inv = [json.loads(x) for x in open(recon / "claims_inventory.jsonl", encoding="utf-8")]
    excluded = exposed_sessions(keys) if excluded is None else excluded
    ident = identity(recon, excluded, keys)
    ident["seed"] = seed
    out = Path(out_dir) / "sample.json"
    if out.exists():
        s = json.loads(out.read_text(encoding="utf-8"))
        diff = [k for k in ident if s["identity"].get(k) != ident[k]]
        if diff:
            raise SystemExit(f"[FAIL] frozen sample exists but {diff} changed; refusing to redraw or reuse")
        print(f"[OK] frozen sample exists ({len(s['claims'])} claims, sha {file_sha(out)[:12]}); not redrawn")
        return s
    claims, strata = draw(inv, excluded, seed)
    claims = annotate_flags(claims, inv)
    s = {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "identity": ident, "strata": strata, "claims": claims}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    tmp = Path(str(out) + ".tmp")
    tmp.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(out)
    print(f"[OK] drew and froze {len(claims)} claims -> {out} (sha {file_sha(out)[:12]})")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recon", required=True, type=Path)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--draw", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--round3", action="store_true", help="Round 3 frames, seed and exclusions (see docstring)")
    a = ap.parse_args()
    recon = a.recon if a.recon.is_absolute() else REPO_ROOT / a.recon
    if a.round3:
        excluded = r2_rater_exposed_sessions()
        for ds, n in EXPECTED_EXCLUSIONS_R3.items():
            got = len({s for d, s in excluded if d == ds})
            if got != n:
                raise SystemExit(f"[FAIL] {ds}: {got} Round 2 rater-exposed sessions, expected {n}")
        if not (a.draw and a.out):
            raise SystemExit("[FAIL] use --round3 --draw --out <dir>")
        s = freeze(recon, a.out if a.out.is_absolute() else REPO_ROOT / a.out, excluded=excluded,
                   keys=R2_EXPOSURE_FILES, seed=SEED_R3)
        inv = [json.loads(x) for x in open(recon / "claims_inventory.jsonl", encoding="utf-8")]
        for ds in ("BGL", "HDFS"):
            frame = {r["session_id"] for r in inv if r["dataset"] == ds}
            print(f"[OK] {ds}: frame {len(frame)}, excluded {len(frame & {x for d, x in excluded if d == ds})}, "
                  f"sampled claims {sum(c['dataset'] == ds for c in s['claims'])}")
        return
    excluded = exposed_sessions()
    for ds, n in EXPECTED_EXCLUSIONS.items():
        got = len({s for d, s in excluded if d == ds})
        if got != n:
            raise SystemExit(f"[FAIL] {ds}: {got} excluded sessions, Q15 decision pins {n}")
    if a.check:
        inv = [json.loads(x) for x in open(recon / "claims_inventory.jsonl", encoding="utf-8")]
        for ds in ("BGL", "HDFS"):
            n = len({r["session_id"] for r in inv if r["dataset"] == ds})
            x = EXPECTED_EXCLUSIONS[ds]
            print(f"[OK] {ds}: {n} sessions, {x} excluded, {n - x} eligible; design needs 130")
        print("[OK] no sample drawn")
        return
    if not (a.draw and a.out):
        raise SystemExit("[FAIL] use --check, or --draw --out <dir>")
    freeze(recon, a.out if a.out.is_absolute() else REPO_ROOT / a.out, excluded=excluded)


if __name__ == "__main__":
    main()
