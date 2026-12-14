#!/usr/bin/env bash
set -euo pipefail
exec "${BENCH_PYTHON:-python}" "$(cygpath -aw "$(dirname "$0")/bench.py")" "$@"
