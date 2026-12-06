#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 || ${1:-} == --help ]]; then
    echo 'Usage: bash tools/setup_gr00t.sh WORK_DIR'
    [[ ${1:-} == --help ]] && exit 0
    exit 2
fi

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
mkdir -p -- "$1"
work=$(cd -- "$1" && pwd -P)
cd "$repo"
exec 9>"$work/.setup.lock"
flock -n 9 || { echo "Another setup is using $work" >&2; exit 1; }

if [[ -d "$work/workspace" ]]; then
    python3 -c 'from pathlib import Path; from gr00t_libero.quantize import verify_workspace; import sys; verify_workspace(Path(sys.argv[1]))' "$work/workspace"
else
    if [[ ! -d "$work/Isaac-GR00T/.git" ]]; then
        git clone https://github.com/NVIDIA/Isaac-GR00T.git "$work/Isaac-GR00T"
    fi
    python3 gr00t_libero/pipeline.py prepare --gr00t-checkout "$work/Isaac-GR00T" --workspace "$work/workspace"
fi

build=$(mktemp -d "$work/.wheel.XXXXXXXX")
trap 'rm -rf -- "$build"' EXIT
uv build --wheel --out-dir "$build"
wheel=("$build"/*.whl)
if [[ -e "$work/policy" || -L "$work/policy" ]]; then
    receipt="$work/policy/../build-artifacts/install_receipt.json"
    python3 -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "DEPENDENCIES_INSTALLED")' "$receipt" || {
        echo "Use a new work directory or a completed SACQ policy installation." >&2
        exit 1
    }
    uv pip install --python "$work/policy/bin/python" --no-deps --reinstall "${wheel[0]}"
else
    install_dir=$(mktemp -d "$work/runtime.XXXXXXXX")
    python3 gr00t_libero/environments/install_policy.py --env "$install_dir/policy" \
        --artifacts "$install_dir/build-artifacts" --sacq-wheel "${wheel[0]}"
    ln -s "$(basename "$install_dir")/policy" "$work/policy"
fi
echo "Ready: $work/policy/bin/python"
