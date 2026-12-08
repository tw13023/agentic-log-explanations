#!/usr/bin/env bash
# Round 3 task T8 (R3.2), offline part (no LLM): BM25 novelty scores and gating coverage of the six T8 runs.
#   1. compute_novelty_scores.py per run (about 30 min each; BM25 index up to about 12 GB) -> <run dir>/bm25_scores.json
#   2. rq3_gating_simulation.py per configuration (signature coverage; Uncertainty = alpha 1; alpha sweep)
#   3. rq3_gating_independent.py per configuration (Holm/bootstrap statistics; BGL alert-category coverage)
# Outputs of 2 and 3: results/rq3/*_<proto>_<screener>_t8.{json,txt}; the R3.1 files (*_screener.*) are not touched.
#
#   bash pipelines/run_t8_gating.sh       # run or resume
#   tail -n 20 results/round3_t8_logs/gating_runner.log    # status
#
# Resumable: a step whose "[END] <name> exit 0" line is in gating_runner.log is skipped, and
# compute_novelty_scores.py checkpoints every 500 sessions (<run dir>/bm25_scores.partial.json).
# Steps run one at a time under a memory cap.
cd "$(dirname "$0")/.." || exit 1
PY=~/miniforge3/envs/llm/bin/python
LOG=results/round3_t8_logs
RUNLOG=$LOG/gating_runner.log
mkdir -p "$LOG"

step() {
  local name=$1; shift
  if grep -q "^\[END\] $name exit 0 " "$RUNLOG" 2>/dev/null; then
    echo "[SKIP] $name (already done)"; return 0
  fi
  echo "[START] $name $(date '+%F %T')" | tee -a "$RUNLOG"
  systemd-run --user --scope -q -p MemoryMax=22G -p MemorySwapMax=2G \
    /usr/bin/time -f "maxrss_kb %M elapsed %E" "$PY" "$@" >> "$LOG/$name.log" 2>&1
  local rc=$?
  echo "[END] $name exit $rc $(date '+%F %T') $(tail -n 1 "$LOG/$name.log")" | tee -a "$RUNLOG"
  return $rc
}

CFGS=("chrono alllinlog" "chrono tfidf_lr" "screener tfidf_lr")
for cfg in "${CFGS[@]}"; do
  set -- $cfg; proto=$1; scr=$2
  for ds in BGL HDFS; do
    out=$([ "$ds" = BGL ] && echo results || echo results_HDFS)/round3_runs
    step "nov_${ds}_${proto}_${scr}" pipelines/compute_novelty_scores.py --split-protocol "$proto" --dataset "$ds" \
      --run-dir "$out/${ds}_${proto}_${scr}_full" || exit 1
  done
done

for cfg in "${CFGS[@]}"; do
  set -- $cfg; proto=$1; scr=$2
  ARGS=(--split-protocol "$proto" --run-dir-bgl "results/round3_runs/BGL_${proto}_${scr}_full"
        --run-dir-hdfs "results_HDFS/round3_runs/HDFS_${proto}_${scr}_full" --out-tag "${proto}_${scr}_t8")
  step "sim_${proto}_${scr}" pipelines/rq3_gating_simulation.py "${ARGS[@]}" || exit 1
  step "indep_${proto}_${scr}" pipelines/rq3_gating_independent.py "${ARGS[@]}" || exit 1
done
echo "[DONE] gating $(date '+%F %T')" | tee -a "$RUNLOG"
