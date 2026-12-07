#!/bin/bash
set -e

cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")"
source ../.venv-disks/bin/activate
exec python -m Knobs.DRTuning "$@"
