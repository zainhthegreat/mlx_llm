#!/usr/bin/env bash
# Start an OpenAI-compatible API server on port 8080.
# Point any OpenAI-compatible client at http://localhost:8080/v1
#
# Usage:  ./scripts/server.sh
#         ./scripts/server.sh 9090
set -euo pipefail

cd "$(dirname "$0")/.."

PORT="${1:-8080}"

# Ensure server dependencies are installed
.venv/bin/pip install -q fastapi uvicorn 2>/dev/null || true

exec .venv/bin/python -c "
import sys
sys.argv = ['server.py']
from server import app
import uvicorn
uvicorn.run(app, host='0.0.0.0', port=$PORT)
"
