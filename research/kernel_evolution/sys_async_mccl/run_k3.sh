#!/usr/bin/env bash
set -euo pipefail
export ARM=k3
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run_wave6_outer.sh" "$@"
