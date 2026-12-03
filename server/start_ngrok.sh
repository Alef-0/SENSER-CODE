#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NGROK_DOMAIN="${NGROK_DOMAIN:-kilt-cucumber-superhero.ngrok-free.dev}"

exec python3 "$SCRIPT_DIR/api_server.py" --ngrok --ngrok-domain "$NGROK_DOMAIN" "$@"
