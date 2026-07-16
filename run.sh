#!/usr/bin/env bash
# Full pipeline: fmftp movie ID -> download -> extract clips -> schedule to Facebook
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
    echo "ERROR: .venv not found. Run once:"
    echo "  python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
    exit 1
fi

source .venv/bin/activate

if [ $# -ge 1 ]; then
    MOVIE_ID="$1"
    shift
else
    printf "Enter fmftp movie ID: "
    read -r MOVIE_ID
fi

python download.py "$MOVIE_ID" "$@"
