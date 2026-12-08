#!/usr/bin/env bash
# R3.2 explanation-faithfulness check: GPT-4.1 judge (Table 16 prompt) on the RQ2-procedure sample of each new
# complete-system run (plan: revision_round3/experiments/R32_judge_plan_20261208.md).
#
#   bash pipelines/run_r32_judge.sh pilot    # first 20 sample sessions per run (paid: R32_PAID=yes)
#   bash pipelines/run_r32_judge.sh full     # all sample sessions; reuses the pilot decisions (paid: R32_PAID=yes)
#   bash pipelines/run_r32_judge.sh status   # judged claims per run, ledgers
#
# Resumable: a step with "[END] <step> exit 0" in results/r32_judge/runner.log is skipped; inside a step the judge
# cache (judge_ref_rag_on.json, written atomically every 25 claims) is reused, so a rerun never repeats a paid call.
# Each config has its own out-root and cost ledger (--max-cost per config). Samples: build_rq2_sample.py --out.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/miniforge3/envs/llm/bin/python}
ROOT=results/r32_judge
LOG=$ROOT/runner.log
STAGE=${1:-status}
CONFIGS="screener:tfidf_lr chrono:alllinlog chrono:tfidf_lr"
MAX_COST=${R32_MAX_COST_PER_CONFIG:-10}
mkdir -p "$ROOT"

rundir() {  # $1 DS, $2 split, $3 screener
  if [ "$1" = BGL ]; then echo "results/round3_runs/BGL_$2_$3_full"; else echo "results_HDFS/round3_runs/HDFS_$2_$3_full"; fi
}

status() {
  "$PY" - <<'EOF'
import json
from pathlib import Path
root = Path("results/r32_judge")
for cfg in ("screener_tfidf_lr", "chrono_alllinlog", "chrono_tfidf_lr"):
    s = json.loads((root / cfg / "rq2_sample.json").read_text(encoding="utf-8"))
    led = root / cfg / "cost_ledger.json"
    cost = sum(json.loads(led.read_text()).values()) if led.exists() else 0.0
    parts = []
    for ds in ("BGL", "HDFS"):
        c = root / cfg / ds / "judge_ref_rag_on.json"
        d = json.loads(c.read_text(encoding="utf-8")) if c.exists() else {}
        sess = {k.split("|")[0] for k in d}
        parts.append(f"{ds} {len(sess)}/{len(s[ds])} sessions, {len(d)} claims")
    print(f"{cfg:18s} " + "; ".join(parts) + f"; ledger ${cost:.2f}")
EOF
  [ -f "$LOG" ] && grep -E "^\[(START|END)\]" "$LOG" | tail -14
}

case "$STAGE" in
  status) status; exit 0 ;;
  pilot) LIMIT=20 ;;
  full) LIMIT=0 ;;
  *) echo "[FAIL] usage: $0 pilot|full|status"; exit 2 ;;
esac
if [ "${R32_PAID:-}" != yes ]; then
  echo "[FAIL] stage $STAGE calls GPT-4.1 (paid): set R32_PAID=yes after author approval"; exit 2
fi

for cfg in $CONFIGS; do
  sp=${cfg%%:*}; sc=${cfg##*:}
  for ds in BGL HDFS; do
    step="${STAGE}_${sp}_${sc}_${ds}"
    if grep -qx "\[END\] $step exit 0" "$LOG" 2>/dev/null; then
      echo "[RESUME] skip $step (done)"; continue
    fi
    echo "[START] $step $(date '+%F %T')" | tee -a "$LOG"
    "$PY" pipelines/rq2_fair_baselines.py judge --dataset "$ds" --conditions ref_rag_on \
      --split-protocol "$sp" --run-dir "$(rundir "$ds" "$sp" "$sc")" \
      --sample-file "$ROOT/${sp}_${sc}/rq2_sample.json" --out-root "$ROOT/${sp}_${sc}" \
      --limit "$LIMIT" --workers 4 --max-cost "$MAX_COST" 2>&1 | tr '\r' '\n' | grep -vE "it/s\]|^\s*$" \
      >> "$ROOT/${step}.log"
    rc=${PIPESTATUS[0]}
    echo "[END] $step exit $rc" | tee -a "$LOG"
    if [ "$rc" != 0 ]; then echo "[FAIL] $step exit $rc; rerun the same command to resume"; exit "$rc"; fi
  done
done
status
echo "[OK] stage $STAGE complete"
