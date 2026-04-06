#!/usr/bin/env bash
# One-shot text generation using the TurboQuant CLI.
# Good for quick prompts without interactive sessions.
#
# Usage:
#   ./scripts/generate.sh "Explain quicksort in Python"
#   ./scripts/generate.sh "Write a REST API in Go" --max-tokens 2048
#   ./scripts/generate.sh "Fix this bug" --backend baseline
set -euo pipefail

cd "$(dirname "$0")/.."

PROMPT="${1:?Usage: ./scripts/generate.sh \"your prompt\" [--max-tokens N] [--backend backend]}"
shift

exec .venv/bin/tqkv generate \
  mlx-community/Qwen3.5-35B-A3B-4bit \
  "$PROMPT" \
  --backend turboquant \
  --max-tokens 4096 \
  "$@"
