#!/usr/bin/env bash
# Re-run every detector (GPU). PY: environment from requirements-scoring.txt; SUMMAC_PY: from requirements-summac.txt.
# Finished detectors are skipped unless FORCE=1; interrupted runs resume.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}; SUMMAC_PY=${SUMMAC_PY:-$PY}
export AMP=bf16
for ds in "" _falke _helpsteer; do
  export PROC_DIR=data/processed$ds SCORE_DIR=results/scores$ds
  $PY code/score.py mc_roberta mc_deberta mc_ft5 factcg alignscore
  $SUMMAC_PY code/score.py summac_zs
  QWEN_CKPT=Qwen/Qwen2.5-3B-Instruct QWEN_MODE=cached $PY code/score.py qwen_judge
done
# robustness check: 7B judge on the main benchmarks
PROC_DIR=data/processed SCORE_DIR=results/scores SUFFIX=_7b QWEN_CKPT=Qwen/Qwen2.5-7B-Instruct QWEN_MODE=cached $PY code/score.py qwen_judge
