#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ARM="k3"
exec bash "${HERE}/run_cfg_outer.sh"
