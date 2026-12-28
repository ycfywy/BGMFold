#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/train_bprna_packed.sh" p2 "$@"
