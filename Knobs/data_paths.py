"""Shared output locations on the ATF operator filesystem."""
from datetime import date
from pathlib import Path


ATF_DATA_ROOT = Path("/atf/data")
FLIGHT_SIMULATOR_DATA_ROOT = ATF_DATA_ROOT / "flight-simulator"
OP_DIRECTORY = ATF_DATA_ROOT / "op"
OP_TEMPFILES_DIRECTORY = ATF_DATA_ROOT / "tempfiles"
DRTUNING_DIRECTORY = FLIGHT_SIMULATOR_DATA_ROOT / "DRTuning"


def year_directory(program: str, year: str | None = None) -> Path:
    return FLIGHT_SIMULATOR_DATA_ROOT / program / (year or str(date.today().year))
