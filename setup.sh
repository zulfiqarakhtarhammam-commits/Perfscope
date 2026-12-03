#!/usr/bin/env bash
# PerfScope setup for Linux and macOS. Running it again only does what is missing.
set -e
cd "$(dirname "$0")"
PY=$(command -v python3.12 || command -v python3.13 || command -v python3.11 || command -v python3)
exec "$PY" install.py "$@"
