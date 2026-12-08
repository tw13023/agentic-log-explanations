#!/usr/bin/env bash
# Round 3 T5 offline steps (no LLM). Resumable: a step whose "[END] <name> exit 0" line is already in runner.log is
# skipped, so after a crash simply rerun this script. Steps run one at a time, each inside a memory-capped cgroup
# scope, so an overrun kills only that step (exit 137) instead of exhausting WSL memory.
#
#   bash pipelines/run_t5_offline.sh            # run or resume
#   t5status                                    # progress (~/bin/t5status)
#
# Logs: results/round3_t5_logs/<step>.log and runner.log. Do not use /tmp; it is cleared when WSL restarts.
# compute_novelty_scores.py also checkpoints every 500 sessions (<run dir>/bm25_scores.partial.json).
cd "$(dirname "$0")/.." || exit 1
PY=~/miniforge3/envs/llm/bin/python
LOG=results/round3_t5_logs
RUN_BGL=results/round3_runs/BGL_screener_alllinlog_full
RUN_HDFS=results_HDFS/round3_runs/HDFS_screener_alllinlog_full
MEM_MAX=${MEM_MAX:-22G}
mkdir -p "$LOG"

step() {
  local name=$1; shift
  if grep -q "^\[END\] $name exit 0 " "$LOG/runner.log" 2>/dev/null; then
    echo "[SKIP] $name (already done)"
    return 0
  fi
  echo "[START] $name $(date '+%F %T')" | tee -a "$LOG/runner.log"
  systemd-run --user --scope -q -p MemoryMax="$MEM_MAX" -p MemorySwapMax=2G \
    /usr/bin/time -f "maxrss_kb %M elapsed %E" "$PY" "$@" > "$LOG/$name.log" 2>&1
  local rc=$?
  echo "[END] $name exit $rc $(date '+%F %T') $(tail -n 1 "$LOG/$name.log")" | tee -a "$LOG/runner.log"
  return $rc
}

# A regression check: a plain command (no Python, no memory cap) whose exit status is logged like a step.
check() {
  local name=$1; shift
  if grep -q "^\[END\] $name exit 0 " "$LOG/runner.log" 2>/dev/null; then
    echo "[SKIP] $name (already done)"
    return 0
  fi
  "$@" > "$LOG/$name.log" 2>&1
  local rc=$?
  echo "[END] $name exit $rc $(date '+%F %T') $(tail -n 1 "$LOG/$name.log")" | tee -a "$LOG/runner.log"
  return $rc
}

# 1. Novelty BM25 scores (Round 2 definition: no HDFS structural summary in the query)
step nov_chk_bgl  pipelines/compute_novelty_scores.py --dataset BGL  --check-legacy 200 || exit 1
step nov_chk_hdfs pipelines/compute_novelty_scores.py --dataset HDFS --check-legacy 100 || exit 1
step nov_bgl  pipelines/compute_novelty_scores.py --split-protocol screener --dataset BGL  --run-dir "$RUN_BGL"  || exit 1
step nov_hdfs pipelines/compute_novelty_scores.py --split-protocol screener --dataset HDFS --run-dir "$RUN_HDFS" || exit 1

# Legacy regression of the Section 4.5.2 retrieval check (the screener run finished before the crash)
step ret_legacy pipelines/rq2_retrieval_checks.py || exit 1

SPLIT=(--split-protocol screener --run-dir-bgl "$RUN_BGL" --run-dir-hdfs "$RUN_HDFS")
newest() { ls -t $1 2>/dev/null | head -1; }

# 2. Gating simulation: Table 20, Fig. 14, Sections 4.6.1-4.6.2 (alpha fixed at 1; the sweep is sensitivity only).
#    The legacy run checks itself against inputs/rq3; the table script's legacy outputs must equal the git versions.
step sim_legacy   pipelines/rq3_gating_simulation.py || exit 1
step t20_legacy   pipelines/rq3_cost_quality_gating.py || exit 1
check t20_legacy_same git diff --exit-code --stat -- results/rq3/table15_signature_coverage.txt \
  results/rq3/rq3_results.json results/rq3/figure15_pareto_curves.png || exit 1
step sim_screener pipelines/rq3_gating_simulation.py "${SPLIT[@]}" || exit 1
step t20_screener pipelines/rq3_cost_quality_gating.py \
  --sim-file results/rq3/rq3_gating_simulation_results_screener.json || exit 1

# 3. Table 21 and Section 4.6.3 (categories, NMI/ARI, calibration, 1,000 Random draws), then the anomaly-mix shift
step indep_legacy pipelines/rq3_gating_independent.py || exit 1
check indep_legacy_same git diff --exit-code --stat -- results/rq3/gating_independent_summary.json \
  results/rq3/gating_independent_summary.txt || exit 1
step indep_screener pipelines/rq3_gating_independent.py "${SPLIT[@]}" || exit 1
step mix_legacy pipelines/rq3_gating_mix_shift.py || exit 1
check mix_legacy_same git diff --exit-code --stat -- results/rq3/gating_mix_shift_summary.json \
  results/rq3/gating_mix_shift_summary.txt || exit 1
step mix_screener pipelines/rq3_gating_mix_shift.py "${SPLIT[@]}" || exit 1

# 4. Section 4.5.3 Part B (Part A, detection, does not depend on the Reasoner split; legacy reruns it for the check)
step rules_legacy pipelines/baseline_rules.py || exit 1
check rules_legacy_same cmp results/baselines/rules_20261029_072413.txt "$(newest 'results/baselines/rules_2*.txt')" || exit 1
step rules_screener pipelines/baseline_rules.py --part-b-only "${SPLIT[@]}" || exit 1

# 5. Table 22 Reasoner rows (the screener version reads gating_independent_summary_screener.json from step 3)
step cost_legacy pipelines/cost_overhead.py || exit 1
check cost_legacy_same cmp results/cost/cost_overhead_20261029_185740.txt "$(newest 'results/cost/cost_overhead_2*.txt')" || exit 1
step cost_screener pipelines/cost_overhead.py "${SPLIT[@]}" || exit 1

# 6. After T6 (RQ2 judge decisions on the unified split): Section 4.4.1 judge agreement, Table 12 natural errors,
#    and Tables 16-18 / C6 comparison. Legacy outputs must equal the Round 2 files first.
step cc2_legacy pipelines/rq1_count_check.py || exit 1
check cc2_legacy_same cmp results/rq1/count_check_20261029_160657.txt "$(newest 'results/rq1/count_check_2*.txt')" || exit 1
step cc2_screener pipelines/rq1_count_check.py "${SPLIT[@]}" || exit 1
step st2_legacy pipelines/rq1_verifier_stress_test.py || exit 1
check st2_legacy_same cmp results/rq1/verifier_stress_20261029_160745.txt "$(newest 'results/rq1/verifier_stress_2*.txt')" || exit 1
step st2_screener pipelines/rq1_verifier_stress_test.py "${SPLIT[@]}" || exit 1
step rq2sum_legacy pipelines/rq2_fair_summary.py || exit 1
check rq2sum_legacy_same git diff --exit-code --stat -- results/rq2_fair/summary_fair_baselines.txt \
  results/rq2_fair/summary_fair_baselines.json || exit 1
step rq2sum_screener pipelines/rq2_fair_summary.py "${SPLIT[@]}" || exit 1

# 7. After the Round 3 Table 13 ratings (T9 part A): Section 4.4.1 rater-note comparison
step cc3_legacy pipelines/rq1_count_check.py || exit 1
check cc3_legacy_same cmp results/rq1/count_check_20261029_160657.txt "$(newest 'results/rq1/count_check_2*.txt')" || exit 1
step cc3_screener pipelines/rq1_count_check.py "${SPLIT[@]}" || exit 1

echo "[DONE] $(date '+%F %T')" | tee -a "$LOG/runner.log"
