#!/usr/bin/env sh
set -eu
if [ "$#" -ne 1 ]; then
    echo "Usage: $0 BOARD_SHARED_ASSETS_ROOT" >&2
    exit 2
fi
script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
exec python3 -B "$script_dir/download_assets.py" runtime --target "$1"
