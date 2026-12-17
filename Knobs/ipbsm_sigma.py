"""Read saved IPBSM axis fits and store per-user sigma overrides."""
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


MODES = ("2-8", "30", "174")
Z_AXIS = "Z scan knob"


def settings_path():
    root = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(root) / "atf2-knobs" / "ipbsm-sigma.json"


def read_settings(path, limits):
    """Do not silently clamp corrupt settings to the edge of a scan range."""
    if not path.exists():
        return "30", {}
    settings = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict) or settings.get("mode") not in MODES:
        raise ValueError("Invalid saved sigma mode.")
    overrides = settings.get("sigmas")
    if not isinstance(overrides, dict):
        raise ValueError("Invalid sigma presets.")
    for mode, row in overrides.items():
        if mode not in MODES or not isinstance(row, dict):
            raise ValueError("Invalid sigma presets.")
        for name, value in row.items():
            if (name not in limits or type(value) not in (float, int)
                    or not limits[name][0] <= value <= limits[name][1]):
                raise ValueError(f"Invalid saved sigma for {name} in mode {mode}.")
    return settings["mode"], overrides


def write_settings(path, mode, sigmas):
    payload = json.dumps(dict(mode=mode, sigmas=sigmas), indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8")
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(payload)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def read_gf_run(folder, axes, mode=None):
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or str(cfg.get("method")).upper() not in ("GF", "SEQUENTIAL"):
        raise ValueError("Select a Sequential / GF run.")
    source = str(cfg.get("scan_mode_label"))
    if source not in MODES or (mode and source != mode):
        raise ValueError("Incompatible scan mode.")
    summary = json.loads((folder / "fit_summary.json").read_text(encoding="utf-8"))
    fits = summary.get("axis_fits") if isinstance(summary, dict) else None
    if not isinstance(fits, dict) or not isinstance(cfg.get("params"), list):
        raise ValueError("Missing axis fits or knob names.")
    # fit.cov includes the initial sigma for failed fits. Only axis_fits
    # distinguishes actual estimates from those fallback values.
    values = {}
    for axis in axes:
        fit = fits.get(axis)
        if axis not in cfg["params"] or not isinstance(fit, dict):
            continue
        if axis == Z_AXIS and str(cfg.get("zscan_method", "BO")).upper() != "GF":
            continue
        sigma = fit.get("sigma")
        count = fit.get("n_points", 3)
        if (fit.get("ok", True) and type(count) is int and count >= 3
                and type(sigma) in (int, float) and math.isfinite(sigma) and sigma > 0):
            values[axis] = sigma
    if not values:
        raise ValueError("No usable GF sigma estimates in this run.")
    return source, values


def latest_gf_run(base, axes, mode):
    """The run timestamp in the directory name survives archive copies."""
    folders = list(base.glob("20??????-*"))
    for year in base.glob("20[0-9][0-9]"):
        folders.extend(year.glob("20??????-*"))
    for folder in sorted(folders, key=lambda p: p.name, reverse=True):
        if folder.name.endswith("-ipbsm-bo"):
            continue
        try:
            return folder, *read_gf_run(folder, axes, mode)
        except (ValueError, OSError):
            continue
    return None
