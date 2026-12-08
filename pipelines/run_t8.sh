#!/usr/bin/env bash
# Round 3 task T8 (R3.2): complete-system runs with the chronological split and with TF-IDF + LR as the Screener.
#   chrono   x alllinlog : BGL, HDFS   (chronological AllLinLog checkpoint)
#   chrono   x tfidf_lr  : BGL, HDFS
#   screener x tfidf_lr  : BGL, HDFS   (random split; the random-split AllLinLog system is the R3.1 run)
# Each run uses the evidence store and signature cards of its own split (explain_all.py picks them by protocol).
#
#   bash pipelines/run_t8.sh mock                 # offline: --mock-llm, 5 anomalies per run (no cost)
#   T8_PAID=yes bash pipelines/run_t8.sh pilot    # PAID: first 100 gated anomalies per run
#   T8_PAID=yes bash pipelines/run_t8.sh full     # PAID: all gated anomalies (reuses the paid pilot records)
#
# Resumable at two levels: a step whose "[END] <name> exit 0" line is in runner.log is skipped, and explain_all.py
# skips every session that already has a record in its run directory. Steps run one at a time under a memory cap
# (BM25 index plus data: up to about 19 GB for HDFS). Progress: `t8status`. Logs: results/round3_t8_logs/.
cd "$(dirname "$0")/.." || exit 1
PY=~/miniforge3/envs/llm/bin/python
LOG=results/round3_t8_logs
STAGE=${1:?usage: run_t8.sh mock|pilot|full}
mkdir -p "$LOG"
case "$STAGE" in
  mock)  EXTRA=(--mock-llm --max-anomalies 5) ;;
  pilot) EXTRA=(--max-anomalies 100) ;;
  full)  EXTRA=() ;;
  *) echo "[FAIL] unknown stage $STAGE"; exit 1 ;;
esac
if [ "$STAGE" != mock ] && [ "${T8_PAID:-}" != yes ]; then
  echo "[FAIL] $STAGE calls the paid LLM API; set T8_PAID=yes after the author's approval"; exit 1
fi

step() {
  local name=$1; shift
  if grep -q "^\[END\] $name exit 0 " "$LOG/runner.log" 2>/dev/null; then
    echo "[SKIP] $name (already done)"; return 0
  fi
  echo "[START] $name $(date '+%F %T')" | tee -a "$LOG/runner.log"
  systemd-run --user --scope -q -p MemoryMax=22G -p MemorySwapMax=2G \
    /usr/bin/time -f "maxrss_kb %M elapsed %E" "$PY" "$@" >> "$LOG/$name.log" 2>&1
  local rc=$?
  echo "[END] $name exit $rc $(date '+%F %T') $(tail -n 1 "$LOG/$name.log")" | tee -a "$LOG/runner.log"
  return $rc
}

for cfg in "chrono alllinlog" "chrono tfidf_lr" "screener tfidf_lr"; do
  set -- $cfg; proto=$1; scr=$2
  for ds in BGL HDFS; do
    out=$([ "$ds" = BGL ] && echo results || echo results_HDFS)/round3_runs
    dir="$out/${ds}_${proto}_${scr}_${STAGE}"
    [ "$STAGE" = full ] && dir="$out/${ds}_${proto}_${scr}_full"
    # full run: start from a copy of the paid pilot directory, so its records are reused, never paid twice
    if [ "$STAGE" = full ] && [ ! -d "$dir" ] && [ -d "$out/${ds}_${proto}_${scr}_pilot" ]; then
      cp -r "$out/${ds}_${proto}_${scr}_pilot" "$dir"
    fi
    step "${STAGE}_${ds}_${proto}_${scr}" pipelines/explain_all.py --dataset "$ds" --split-protocol "$proto" \
      --screener "$scr" --workers 8 --run-dir "$dir" "${EXTRA[@]}" || exit 1
  done
done
echo "[DONE] $STAGE $(date '+%F %T')" | tee -a "$LOG/runner.log"
