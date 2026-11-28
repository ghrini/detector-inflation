#!/usr/bin/env bash
# Second reimplementation; needs data/processed (prep_data.py) and results/scores. Writes results/replication/numbers.txt
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
mkdir -p ../../results/replication
for s in selection misc deletion budget bca; do $PY $s.py; done
$PY report.py > ../../results/replication/numbers.txt
