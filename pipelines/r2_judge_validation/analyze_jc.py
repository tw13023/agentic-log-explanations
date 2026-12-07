"""
Round-2 judge validation: J0 vs JC decisions on the same claims (paired, same run), plus agreement of the fresh J0
with the published cache. Describes judge behavior only; no human reference, so no statement about correctness.

Usage:
  python pipelines/r2_judge_validation/analyze_jc.py <recon dir> <judge run dir>
"""

import collections
import json
import sys
from pathlib import Path

from scipy.stats import binomtest

recon, run = Path(sys.argv[1]), Path(sys.argv[2])
D = json.load(open(run / "decisions.json", encoding="utf-8"))
inv = {}
for x in open(recon / "claims_inventory.jsonl", encoding="utf-8"):
    r = json.loads(x)
    inv[r["claim_id"]] = r


def shape(r):
    for s in r["_spans"]:
        n = s.get("n_raw")
        if s["in_mapping"] and s["slot"] != "E0" and n is not None and s["a"] <= n + 1 <= s["b"]:
            return "summary_only" if s["a"] == s["b"] == n + 1 else ("whole" if s["a"] == 1 else "partial")


rows = [dict(t=r["type"], pub=r["published_decision"], j0=D[cid + "|J0"]["decision"], jc=D[cid + "|JC"]["decision"],
             shape=shape(r), mention=r["summary_mention"]) for cid, r in inv.items() if cid + "|J0" in D]
out = [f"J0 vs JC, {run.name}; all replies exact YES/NO: {all(v['format_exact_yes_no'] for v in D.values())}; "
       f"models {dict(collections.Counter(v['resolved_model'] for v in D.values()))}",
       "group | n | J0 YES | JC YES | NO->YES | YES->NO | exact McNemar p | published vs fresh J0 agree"]


def tab(rs, name):
    n = len(rs)
    c = collections.Counter((x["j0"], x["jc"]) for x in rs)
    b, cc = c[("NO", "YES")], c[("YES", "NO")]
    p = f"{binomtest(b, b + cc).pvalue:.2g}" if b + cc else "-"
    agree = sum(x["pub"] == x["j0"] for x in rs)
    out.append(f"{name} | {n} | {sum(x['j0'] == 'YES' for x in rs)} | {sum(x['jc'] == 'YES' for x in rs)} | {b} | "
               f"{cc} | {p} | {agree}/{n}")


tab(rows, "all")
for t in ("contrast", "pattern_match"):
    rs = [x for x in rows if x["t"] == t]
    tab(rs, t)
    for sh in ("whole", "partial", "summary_only"):
        tab([x for x in rs if x["shape"] == sh], f"{t} / span {sh}")
    for m in (True, False):
        tab([x for x in rs if x["mention"] == m], f"{t} / mentions summary or tag = {m}")
text = "\n".join(out)
print(text)
(run / "analysis.txt").write_text(text + "\n", encoding="utf-8")
