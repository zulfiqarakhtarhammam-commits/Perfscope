#!/usr/bin/env bash
# Runs every experiment (E1 to E7) and makes the charts.
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || bash setup.sh
.venv/bin/python -m perfscope.bench all "$@"
.venv/bin/python -m perfscope.analyze
echo "Results: results/summary.md and the charts in results/figures"
