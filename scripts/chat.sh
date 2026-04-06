#!/usr/bin/env bash
# Interactive coding chat with TurboQuant KV cache.
# Keeps the model loaded and reuses KV cache across turns.
#
# Usage:  ./scripts/chat.sh
set -euo pipefail

cd "$(dirname "$0")/.."
exec .venv/bin/python -c '
from chat import main
main()
'
