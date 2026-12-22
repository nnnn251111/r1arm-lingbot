#!/usr/bin/env bash
LINGBOT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$LINGBOT_ROOT/.env" ]]; then source "$LINGBOT_ROOT/.env"; fi
export PYTHONPATH="$LINGBOT_ROOT/third_party/lerobot/src:$LINGBOT_ROOT/third_party/lingbot-depth${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
# Activate the installed Python environment before sourcing this file.
