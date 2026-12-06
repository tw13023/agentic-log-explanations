#!/usr/bin/env bash
# Round 3 task T6 (RQ2 on the unified split): Reasoner conditions and GPT-4.1 judge. PAID (approved 2026-12-06).
# Resumable at two levels: a step whose "[END] <name> exit 0" line is in runner.log is skipped, and inside a step
# rq2_fair_baselines.py skips every finished session/claim (append-only JSONL, judge caches). After a crash or a
# budget stop simply rerun this script. Steps run one at a time under a memory cap (BM25 indexes: 9-17 GB).
#
#   bash pipelines/run_t6_rq2.sh          # run or resume
#   t6status                              # progress (~/bin/t6status)
#
# Sample: results/rq2_fair_screener/rq2_sample.json (pipelines/build_rq2_sample.py; never redraw it).
# Outputs: results/rq2_fair_screener/<DATASET>/<condition>.jsonl, judge_<condition>.json, cost_ledger.json.
cd "$(dirname "$0")/.." || exit 1
PY=~/miniforge3/envs/llm/bin/python
OUT=results/rq2_fair_screener
LOG=$OUT/logs
MAX_COST=${MAX_COST:-150}
SAMPLE=$OUT/rq2_sample.json
mkdir -p "$LOG"
[ -f "$SAMPLE" ] || { echo "[FAIL] $SAMPLE missing; run pipelines/build_rq2_sample.py first"; exit 1; }

step() {
  local name=$1; shift
  if grep -q "^\[END\] $name exit 0 " "$LOG/runner.log" 2>/dev/null; then
    echo "[SKIP] $name (already done)"
    return 0
  fi
  local rc
  for attempt in 1 2; do  # exit 3 = some items failed (API errors); one automatic retry fills them in
    echo "[START] $name attempt $attempt $(date '+%F %T')" | tee -a "$LOG/runner.log"
    systemd-run --user --scope -q -p MemoryMax=22G -p MemorySwapMax=2G \
      /usr/bin/time -f "maxrss_kb %M elapsed %E" "$PY" "$@" >> "$LOG/$name.log" 2>&1
    rc=$?
    echo "[END] $name exit $rc $(date '+%F %T') $(tail -n 1 "$LOG/$name.log")" | tee -a "$LOG/runner.log"
    [ $rc -ne 3 ] && break
  done
  return $rc
}

BASE=(--split-protocol screener --sample-file "$SAMPLE" --max-cost "$MAX_COST" --workers 8)
RD_BGL=(--run-dir results/round3_runs/BGL_screener_alllinlog_full)
RD_HDFS=(--run-dir results_HDFS/round3_runs/HDFS_screener_alllinlog_full)
CONDS=(ref_norag c1_norag_e0only c2_norag_omit c3_random c4_anomaly_only c5_normal_only c7_rule_retrieval c8_rag_omit)
JUDGE=(ref_rag_on ref_norag_orig c1_norag_e0only c2_norag_omit c3_random c4_anomaly_only c5_normal_only)
JUDGE_TAIL=(c7_rule_retrieval c8_rag_omit)

step run_bgl     pipelines/rq2_fair_baselines.py run --dataset BGL  "${RD_BGL[@]}"  "${BASE[@]}" --conditions "${CONDS[@]}" || exit 1
step run_hdfs    pipelines/rq2_fair_baselines.py run --dataset HDFS "${RD_HDFS[@]}" "${BASE[@]}" --conditions "${CONDS[@]}" || exit 1
step run_hdfs_c6 pipelines/rq2_fair_baselines.py run --dataset HDFS "${RD_HDFS[@]}" "${BASE[@]}" --conditions c6_no_structural || exit 1
step judge_bgl   pipelines/rq2_fair_baselines.py judge --dataset BGL  "${RD_BGL[@]}"  "${BASE[@]}" \
  --conditions "${JUDGE[@]}" "${JUDGE_TAIL[@]}" || exit 1
step judge_hdfs  pipelines/rq2_fair_baselines.py judge --dataset HDFS "${RD_HDFS[@]}" "${BASE[@]}" \
  --conditions "${JUDGE[@]}" c6_no_structural "${JUDGE_TAIL[@]}" || exit 1

echo "[DONE] $(date '+%F %T')" | tee -a "$LOG/runner.log"
