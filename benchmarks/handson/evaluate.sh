#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: evaluate.sh OUTPUT_DIRECTORY POLICY_METADATA" >&2
    exit 2
fi
if [[ ! -f "$2" ]]; then
    echo "Policy metadata not found: $2" >&2
    exit 2
fi

exec "${PYTHON_BIN:-python}" -m handson.evaluation.suite run \
    --track multi_task --output "$1" --per-gpu 1 -- \
    --host "${POLICY_HOST:-127.0.0.1}" --port "${POLICY_PORT:-18600}" \
    --policy-metadata "$2" --action-horizon 16 --render-stride 16
