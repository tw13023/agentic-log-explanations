#!/usr/bin/env bash
# Round 3 task T9 part B: GPT-4.1 judge-validation runs (PAID; approved 2026-12-07, decisions 3 and 15).
# Resumable: judge_runner.py keeps every attempt in results/r3_judge_validation/study_state.sqlite (reserved before
# dispatch; a rerun sends only unfinished observations), and a step whose "[END] <name> exit 0" line is in runner.log
# is skipped. Group caps (Q13 US$2, R4 US$25) and the Round 3 study ceiling (US$40) are enforced by the runner.
#
#   bash pipelines/run_t9_judge.sh                                     # run or resume
#   python pipelines/r2_judge_validation/judge_runner.py status --round3   # progress
cd "$(dirname "$0")/.." || exit 1
PY=~/miniforge3/envs/llm/bin/python
R=results/r3_judge_validation
JR=pipelines/r2_judge_validation/judge_runner.py
LOG=$R/logs
mkdir -p "$LOG"

step() {
  local name=$1; shift
  if grep -q "^\[END\] $name exit 0 " "$LOG/runner.log" 2>/dev/null; then
    echo "[SKIP] $name (already done)"; return 0
  fi
  echo "[START] $name $(date '+%F %T')" | tee -a "$LOG/runner.log"
  "$PY" "$@" >> "$LOG/$name.log" 2>&1
  local rc=$?
  echo "[END] $name exit $rc $(date '+%F %T') $(tail -n 1 "$LOG/$name.log")" | tee -a "$LOG/runner.log"
  return $rc
}

for run in Q13-J0-rep1 R4-HDFS-full R4-sampleJS; do
  step "register_$run" $JR register --round3 --manifest "$R/manifests/$run/manifest_v2.json" || exit 1
  step "run_$run"      $JR run      --round3 --run-id "$run" --workers 4 || exit 1
  step "export_$run"   $JR export   --round3 --run-id "$run" || exit 1
  # judge_runner exits 0 even when a cap stopped the run; require a complete export before moving on
  if ! tail -n 1 "$LOG/export_$run.log" | grep -q "complete=True"; then
    echo "[STOP] $run incomplete: check 'judge_runner.py status --round3'; remove its run_/export_ END lines from" \
         "runner.log and rerun to resume" | tee -a "$LOG/runner.log"
    exit 1
  fi
done
echo "[DONE] $(date '+%F %T')" | tee -a "$LOG/runner.log"
