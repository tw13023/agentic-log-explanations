#!/usr/bin/env bash
# Overnight runner for pipelines/rq2_fair_baselines.py (revision T3).
# Each step is resumable; a failed step is retried up to 3 times (only missing work is redone).
# A step that hits the budget cap (--max-cost, cost ledger) is NOT retried.
# Usage: bash pipelines/rq2_fair_overnight.sh [MAX_COST_USD]   -> log: results/rq2_fair/overnight.log
set -u
cd "$(dirname "$0")/.."
PY=/home/dave/miniforge3/envs/llm/bin/python
MAX_COST=${1:-100}
LOG=results/rq2_fair/overnight.log
mkdir -p results/rq2_fair

STEPS=(
  "run   --dataset BGL"
  "run   --dataset HDFS"
  "run   --dataset HDFS --conditions c6_no_structural"
  "judge --dataset BGL  --conditions c1_norag_e0only c2_norag_omit c3_random c4_anomaly_only c5_normal_only c7_rule_retrieval"
  "judge --dataset HDFS --conditions c1_norag_e0only c2_norag_omit c3_random c4_anomaly_only c5_normal_only c6_no_structural c7_rule_retrieval"
)

echo "===== overnight start $(date '+%F %T') max_cost=$MAX_COST =====" >> "$LOG"
for step in "${STEPS[@]}"; do
  for attempt in 1 2 3; do
    echo "----- [$(date '+%F %T')] step: $step (attempt $attempt)" >> "$LOG"
    $PY pipelines/rq2_fair_baselines.py $step --max-cost "$MAX_COST" --workers 4 2>&1 \
      | grep --line-buffered -E "^[0-9:]{8} |\[WARN|\[FAIL|Traceback|Error" >> "$LOG"
    rc=${PIPESTATUS[0]}
    if tail -n 5 "$LOG" | grep -q "budget .* reached"; then
      echo "[FAIL] budget reached - stopping the runner" >> "$LOG"
      echo "===== overnight END: BUDGET STOP $(date '+%F %T') =====" >> "$LOG"
      exit 2
    fi
    if [ "$rc" -eq 0 ]; then echo "[OK] step finished" >> "$LOG"; break; fi
    echo "[WARN] step exited with code $rc" >> "$LOG"
    if [ "$attempt" -eq 3 ]; then
      echo "===== overnight END: FAILED at step '$step' $(date '+%F %T') =====" >> "$LOG"
      exit 1
    fi
    sleep 60
  done
done
echo "===== overnight END: ALL DONE $(date '+%F %T') =====" >> "$LOG"
