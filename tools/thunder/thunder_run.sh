#!/usr/bin/env bash
# Runs a notebook inside tmux, so it keeps going if you close the browser or lose Wi-Fi.
# Usage:  bash thunder_run.sh [notebook]     (default: week10.ipynb)
# Check on it any time with:  tail -n 30 /kaggle/working/run.log
set -euo pipefail
NB="${1:-week10.ipynb}"; OUTNB="${NB%.ipynb}_executed.ipynb"
cd /kaggle/working
tmux new-session -d -s w10 "source ~/w10env/bin/activate && cd /kaggle/working && \
  jupyter nbconvert --to notebook --execute $NB --output $OUTNB \
  --ExecutePreprocessor.kernel_name=w10 --ExecutePreprocessor.timeout=-1 --allow-errors > run.log 2>&1; \
  echo FINISHED >> run.log"
echo "Started $NB. Follow progress with:  tail -f /kaggle/working/run.log   (Ctrl-c stops watching, not the run)"
echo "When it says FINISHED, tell Claude first. Then download /kaggle/working/$OUTNB, the week*_for_github.zip and any weights_*.pt, and only then delete the instance"
