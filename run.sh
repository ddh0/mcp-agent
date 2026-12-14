#!/usr/bin/env bash
# Start the MCP server.
#
# On first run this creates a virtualenv (.venv) and installs the dependencies
# from requirements.txt. Set PYTHON to choose a different interpreter, e.g.
#   PYTHON=python3.12 ./run.sh
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  echo "[run] creating virtualenv .venv ..."
  "${PYTHON:-python3}" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo "[run] installing dependencies (no-op if already satisfied) ..."
python -m pip install -q -r requirements.txt

echo "[run] starting MCP server ..."
exec python -m mcp_agent