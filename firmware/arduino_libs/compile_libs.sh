#!/usr/bin/env bash
# Compiles and checks the 64 KB cache Arduino libraries. Run rebuild_arduino_libs.sh fetch first (already done).
# Files compiled by an earlier run come from ccache. If the checks pass, this replaces
# the libraries in firmware/arduino-libs-64k. It does not flash the board.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WORK="$(cd "$SCRIPT_DIR/../../.." && pwd)/arduino-libs-64k"

usage() { echo "Usage: $(basename "$0") [--work-dir DIR]   (default: $WORK)"; }
while [ $# -gt 0 ]; do
    case "$1" in
        --work-dir) [ $# -ge 2 ] || { usage; exit 2; }; WORK=$(realpath -m "$2"); shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) usage; exit 2 ;;
    esac
done
[ -x "$WORK/bin/jq" ] || { echo "Downloads not found in $WORK. Run rebuild_arduino_libs.sh fetch first." >&2; exit 1; }

# Only one compile at a time: every run uses the same build folder.
exec 9> "$WORK/compile.lock"
flock -n 9 || { echo "Another compile is already running." >&2; exit 1; }

LOG="$WORK/compile.log"
echo "Compiling. Log: $LOG"
if "$SCRIPT_DIR/rebuild_arduino_libs.sh" --work-dir "$WORK" build 2>&1 | tee "$LOG"; then
    echo "DONE in $((SECONDS / 60)) min $((SECONDS % 60)) s. The libraries are ready; nothing was flashed."
else
    echo "FAILED after $((SECONDS / 60)) min $((SECONDS % 60)) s. See the messages above or $LOG" >&2
    exit 1
fi
