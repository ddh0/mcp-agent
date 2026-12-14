#!/usr/bin/env bash
# Start the memory-browser web UI (memUI).
#
# Uses the same virtualenv and dependencies as the MCP server; created on first
# run if missing. The UI reads/writes the same db.json the server uses.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  echo "[webui] creating virtualenv .venv ..."
  "${PYTHON:-python3}" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo "[webui] installing dependencies (no-op if already satisfied) ..."
python -m pip install -q -r requirements.txt

echo "[webui] starting memUI ..."
exec python webui/server.py