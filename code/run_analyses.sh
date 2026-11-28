#!/usr/bin/env bash
# Run every analysis on the detector scores in results/scores/ and rebuild figures, tables and numbers.
# Usage: PY=/path/to/python bash code/run_analyses.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
$PY analyze_meta.py
$PY analyze_selection.py --agg min                                   # main results (+ K scaling)
$PY analyze_selection.py --agg mean --no_k                           # robustness: mean aggregation
LABEL_VARIANT=lenient $PY analyze_selection.py --agg min --no_k --tag _lenient  # robustness: RAGTruth labels
JUDGE_SUFFIX=_7b $PY analyze_selection.py --agg min --no_k --tag _judge7b        # robustness: Qwen2.5-7B judge
$PY analyze_deletion.py
JUDGE_SUFFIX=_7b OUT_TAG=_judge7b $PY analyze_deletion.py
$PY analyze_budget.py
JUDGE_SUFFIX=_7b OUT_TAG=_judge7b $PY analyze_budget.py
$PY analyze_extra.py
$PY analyze_checks.py
$PY fold_sensitivity.py
$PY simulate_theory.py
$PY analyze_samemodel.py                                             # candidates from one model
$PY check_samemodel.py > ../results/samemodel_check.txt
$PY make_figs_tables.py
