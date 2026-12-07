#!/bin/bash
set -e

cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")"
source ../.venv-disks/bin/activate

cd Knobs/GUIs
exec python IPBSM_Opt_GUI.py "$@"
