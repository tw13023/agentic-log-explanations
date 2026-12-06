#!/usr/bin/env bash
# Wait for the BGL chrono training to exit, then start the HDFS chrono training.
cd /home/dave/agentic-log-explanations
d=results/screener_chrono/HDFS
echo "[QUEUE] waiting for BGL (pid $1) since $(date '+%F %T')" > $d/queue.log
while kill -0 "$1" 2>/dev/null; do sleep 60; done
echo "[QUEUE] BGL exited at $(date '+%F %T'); starting HDFS" >> $d/queue.log
PROJECT_ROOT=$PWD MPLBACKEND=Agg TQDM_MININTERVAL=120 PYTHONUNBUFFERED=1 \
  /home/dave/miniforge3/envs/llm/bin/python -u $d/train_HDFS_chrono.py > $d/train.log 2>&1
echo "EXIT $? $(date '+%F %T')" >> $d/train.log
