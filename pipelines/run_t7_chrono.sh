#!/usr/bin/env bash
# Round 3 T7 offline steps (no LLM). Resumable: a step whose "[END] <name> exit 0" line is in runner.log is
# skipped, so after a crash simply rerun this script. Steps run one at a time, each inside a memory-capped cgroup
# scope, so an overrun kills only that step (exit 137) instead of exhausting WSL memory.
#
#   bash pipelines/run_t7_chrono.sh             # run or resume
#   cat results/round3_t7_logs/runner.log       # progress
#
# Logs: results/round3_t7_logs/<step>.log and runner.log. Do not use /tmp; it is cleared when WSL restarts.
cd "$(dirname "$0")/.." || exit 1
PY=~/miniforge3/envs/llm/bin/python
LOG=results/round3_t7_logs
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

# T7 (R3.2): chronological split protocol and its assets. No LLM.
# 1. Split manifests. The screener run is a regression check: its manifests must equal the committed ones.
step manifest_screener pipelines/build_split_manifest.py --skip-evidence-store || exit 1
# gzip stores a timestamp, so compare the decompressed content; then restore the committed screener files
same_manifests() {
  for ds in BGL HDFS; do
    cmp <(git show HEAD:results/splits/${ds}_screener_split_manifest.csv.gz | gunzip) \
        <(gunzip -c results/splits/${ds}_screener_split_manifest.csv.gz) || return 1
  done
  git checkout -- results/splits/ && echo "[OK] screener manifests unchanged (content); committed files restored"
}
check manifest_screener_same same_manifests || exit 1
step manifest_chrono pipelines/build_split_manifest.py --protocol chrono || exit 1

# 2. Train-only evidence stores of the chronological split (BM25 corpora for T8)
step evstore_chrono_bgl  pipelines/build_evidence_store.py --split-protocol chrono --dataset BGL  || exit 1
step evstore_chrono_hdfs pipelines/build_evidence_store.py --split-protocol chrono --dataset HDFS || exit 1

# 3. Signature cards: the script must reproduce the committed legacy and screener cards before it writes chrono ones
step cards_legacy_check   pipelines/build_signature_cards.py --protocol legacy   --out "$LOG/cards_legacy"   --check patterns || exit 1
step cards_screener_check pipelines/build_signature_cards.py --protocol screener --out "$LOG/cards_screener" --check patterns/screener_split || exit 1
step cards_chrono         pipelines/build_signature_cards.py --protocol chrono || exit 1

echo "[DONE] $(date '+%F %T')" | tee -a "$LOG/runner.log"
