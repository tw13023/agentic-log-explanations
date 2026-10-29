#!/usr/bin/env bash
# Status of the chronological-split Screener training runs.
# Usage: bash results/screener_chrono/status.sh
cd "$(dirname "$0")"
for ds in BGL HDFS; do
  log="$ds/train.log"
  echo "===== $ds ====="
  if pgrep -f "python -u .*train_${ds}_chrono.py" > /dev/null; then echo "[RUNNING]"
  elif [ "$ds" = HDFS ] && pgrep -f queue_hdfs_after_bgl > /dev/null; then echo "[QUEUED] starts when BGL finishes"
  else echo "[STOPPED]"; fi
  [ -f "$log" ] || { echo "[WARN] no log yet"; continue; }
  echo "last update: $(date -r "$log" '+%F %T')"
  grep -E "^Epoch [0-9]+/" "$log" | tail -1
  grep -E "Anomalous F1 Score|Training time for one epoch" "$log" | tail -2
  grep -E "^Traceback|^[A-Za-z]*Error:|CUDA out of memory|Killed|^EXIT" "$log" | tail -3
done
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
