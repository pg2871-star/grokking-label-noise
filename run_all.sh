#!/bin/bash
# Runs every experiment in the report, then makes all figures and tables.
#   bash run_all.sh            # core runs (what the main report needs)
#   bash run_all.sh all        # core + long runs + extra seeds
# Finished runs are skipped, so you can stop and restart safely. See experiments.py.
set -e
cd "$(dirname "$0")"
python experiments.py "${1:-core}"
python plot.py results figures
