#!/bin/bash
set -e

if [[ $# == 1 && $1 == *.json ]]; then
    set -- "$(realpath -m -- "$1")"
fi
cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")"
if [[ -f ../.venv-disks/bin/activate ]]; then
    source ../.venv-disks/bin/activate
elif [[ -f "$HOME/rftrack-env/bin/activate" ]]; then
    source "$HOME/rftrack-env/bin/activate"
fi
exec python -m Knobs.DRTuning "$@"
