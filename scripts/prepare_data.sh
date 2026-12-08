#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
    printf '%s\n' "Usage: $0 DATA_ROOT PLAN.toml [--check]" >&2
    exit 2
fi
data_root=$1
plan=$2
shift 2
exec "${CSM_PYTHON:-python3}" -m csmapping prepare pipeline --data-root "$data_root" --config "$plan" "$@"
