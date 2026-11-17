#!/bin/zsh
# Development pipeline (idea.md §6): game data + TE dress rehearsal only. Never runs the WR test.
#   caffeinate -i zsh run_dev.sh        (caffeinate keeps the Mac awake for the multi-hour run)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/opt/miniconda3/envs/bdb/bin/python}
LOG=work/logs
mkdir -p $LOG

$PY -m src.tune grid   2>&1 | tee -a $LOG/tune_grid.log
$PY -m src.tune select 2>&1 | tee -a $LOG/tune_select.log
$PY -m src.dev_eval    2>&1 | tee -a $LOG/dev_eval.log

if $PY -c "import json,sys; d=json.load(open('work/results/dev_results.json')); sys.exit(0 if d['g1_pass'] and d['g2_pass'] else 1)"; then
  $PY -m src.tune final                2>&1 | tee -a $LOG/tune_final.log
  $PY -m src.run_sealed_test --set TE  2>&1 | tee -a $LOG/te_rehearsal.log
  echo "DEV PIPELINE COMPLETE - gates passed, 5 final seeds trained, TE rehearsal done."
else
  echo "GATES FAILED - stopped before the final fit. See work/results/dev_results.json."
fi
