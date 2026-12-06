#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: spatial_action.sh WORK_DIR NEW_OUTPUT [REQUEST.msgpack]"
    echo "Use the GR00T policy environment. WORK_DIR contains workspace/ and caches the Spatial bundle in inputs/spatial/."
}

if [[ ${1:-} == --help ]]; then
    usage
    exit 0
fi
if [[ $# -lt 2 || $# -gt 3 ]]; then
    usage >&2
    exit 2
fi

work=$1
output=$2
if [[ ! -f "$work/workspace/SOURCE_RECEIPT.json" ]]; then
    echo "Prepare $work/workspace using QUICKSTART.md before running this example." >&2
    exit 1
fi
if [[ -e "$output" || -L "$output" ]]; then
    echo "Choose a new output directory: $output" >&2
    exit 1
fi

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
bundle="$work/inputs/spatial"
python "$repo/gr00t_libero/download_inference.py" --suite spatial --output "$bundle"
request_args=()
if [[ $# == 3 ]]; then request_args=(--request "$3"); fi
exec python "$repo/gr00t_libero/inference.py" \
    --bundle "$bundle" --workspace "$work/workspace" --output "$output" "${request_args[@]}"
