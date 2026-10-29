#!/usr/bin/env bash
# Progress of the T3 overnight run. Usage: bash results/rq2_fair/progress.sh
cd "$(dirname "$0")"
PY=/home/dave/miniforge3/envs/llm/bin/python
echo "=== $(date '+%F %T') ==="
if pgrep -f "rq2_fair_overnight.sh" > /dev/null; then echo "runner: [RUNNING]"; else echo "runner: [NOT RUNNING]"; fi
cur=$(ps -eo args | grep -E "^/home/dave/miniforge3/envs/llm/bin/python pipelines/rq2_fair_baselines.py" | sed 's|.*rq2_fair_baselines.py ||' | head -1)
[ -n "$cur" ] && echo "current step: ${cur%% --max-cost*}"
$PY - <<'EOF'
import json, glob, os
N = {"BGL": 388, "HDFS": 245}
C = ["c1_norag_e0only", "c2_norag_omit", "c3_random", "c4_anomaly_only", "c5_normal_only", "c6_no_structural", "c7_rule_retrieval"]
print(f"\n{'condition':18s} | {'BGL explained':>14} {'judged':>13} | {'HDFS explained':>14} {'judged':>13}")
for c in C:
    cells = []
    for ds in ("BGL", "HDFS"):
        if c == "c6_no_structural" and ds == "BGL":
            cells.append(f"{'-':>14} {'-':>13}"); continue
        f = f"{ds}/{c}.jsonl"
        rows = []
        if os.path.exists(f):
            for l in open(f, encoding="utf-8"):
                try: rows.append(json.loads(l))
                except json.JSONDecodeError: pass
        claims = sum(len(r["explanation"].get("claims", [])) for r in rows)
        j = f"{ds}/judge_{c}.json"
        judged = len(json.load(open(j, encoding="utf-8"))) if os.path.exists(j) else 0
        cells.append(f"{len(rows):>6}/{N[ds]:<4} {'':3}{judged:>6}/{claims:<6}")
    print(f"{c:18s} | {cells[0]} | {cells[1]}")
led = json.load(open("cost_ledger.json", encoding="utf-8")) if os.path.exists("cost_ledger.json") else {}
r = sum(v for k, v in led.items() if k.startswith("reasoner")); jd = sum(v for k, v in led.items() if k.startswith("judge"))
print(f"\ncost so far (conservative prices): reasoner ${r:.2f} + judge ${jd:.2f} = ${r + jd:.2f} / $100")
EOF
echo
echo "--- last log lines (overnight.log) ---"
[ -f overnight.log ] && grep -v "^$" overnight.log | tail -6 || echo "(no overnight.log yet)"
