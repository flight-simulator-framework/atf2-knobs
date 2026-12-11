#!/bin/bash
set -e

cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")"
if [[ -f ../.venv-disks/bin/activate ]]; then
    source ../.venv-disks/bin/activate
else
    source "$HOME/rftrack-env/bin/activate"
fi

exec python -m Knobs.GUIs.Dispersion_GUI "$@"
