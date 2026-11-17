#!/bin/zsh
# Final stage before the freeze: 5 final models -> in-game checks -> TE practice with the 5-model average. Never runs WR.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/opt/miniconda3/envs/bdb/bin/python}
$PY -m src.tune final                2>&1 | tee -a work/logs/tune_final.log
$PY -m src.dev_eval                  2>&1 | tee -a work/logs/dev_eval.log
$PY -m src.run_sealed_test --set TE  2>&1 | tee -a work/logs/te_rehearsal.log
echo "FINAL STAGE COMPLETE"
