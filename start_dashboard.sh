#!/usr/bin/env bash
# Opens the PerfScope dashboard in your browser. Ctrl+C to stop.
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || bash setup.sh
exec .venv/bin/python -m perfscope.app "$@"
