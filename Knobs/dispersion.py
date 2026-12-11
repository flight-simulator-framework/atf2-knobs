"""Two-energy ATF2 extraction-line dispersion measurement (orbit and eta in mm)."""
import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from machine_interfaces.Backend.State import State

from Knobs.data_paths import year_directory


def bpm_axis(interface, bpms):
    names = bpms["names"]
    positions = np.asarray(bpms.get("S", []), dtype=float)
    if positions.shape == (len(names),) and np.isfinite(positions).any():
        return positions, "S [m]"
    indices = getattr(interface, "get_elements_indices", None)
    if indices is not None:
        try:
            positions = np.asarray(indices(names), dtype=float)
        except (TypeError, ValueError, KeyError, NotImplementedError):
            pass
        else:
            if positions.shape == (len(names),) and np.isfinite(positions).all():
                return positions, "Sequence index"
    return np.arange(len(names)), "BPM index"


def target_dispersion_mm(interface, names):
    tx, ty = interface.get_target_dispersion(names)
    scale = {"m": 1000.0, "mm": 1.0}[getattr(interface, "target_dispersion_unit", "m")]
    x = np.asarray(tx, dtype=float).reshape(-1) * scale
    y = np.asarray(ty, dtype=float).reshape(-1) * scale
    if len(set(names)) != len(names):
        raise ValueError("Duplicate BPM names in target dispersion")
    return {name: (dx, dy) for name, dx, dy in zip(names, x, y, strict=True)}


@dataclass
class DispersionMeasurement:
    timestamp: datetime
    names: list[str]
    positions: np.ndarray
    axis_label: str
    dp_over_p: float
    nominal: np.ndarray  # (BPM, plane), mm
    shifted: np.ndarray
    nominal_shots: int
    shifted_shots: int

    @property
    def eta_x(self):
        return (self.shifted[:, 0] - self.nominal[:, 0]) / self.dp_over_p

    @property
    def eta_y(self):
        return (self.shifted[:, 1] - self.nominal[:, 1]) / self.dp_over_p


def measure_dispersion(interface):
    """Acquire filtered nominal and shifted orbits through the BeamTuning interface."""
    timestamp = datetime.now().astimezone()
    interface.reset_energy()
    bpms = interface.get_bpms()
    nominal = State(bpms=bpms).get_orbit()
    names = list(nominal["names"])
    if not names or len(set(names)) != len(names):
        raise ValueError("Nominal orbit needs a nonempty list of unique BPM names")
    positions, label = bpm_axis(interface, bpms)
    try:
        offset = float(interface.change_energy())
        if not np.isfinite(offset) or offset == 0:
            raise ValueError("Dispersion requires a known, nonzero momentum offset")
        shifted = State(bpms=interface.get_bpms()).get_orbit()
    finally:
        try:
            interface.reset_energy()
        except Exception as exc:
            raise RuntimeError(f"Nominal energy restoration failed: {exc}") from exc

    shifted_xy = {name: (x, y) for name, x, y in
                  zip(shifted["names"], shifted["x"], shifted["y"], strict=True)}
    if len(shifted_xy) != len(shifted["names"]):
        raise ValueError("Shifted orbit contains duplicate BPM names")
    aligned = np.asarray([shifted_xy.get(name, (np.nan, np.nan)) for name in names])
    return DispersionMeasurement(timestamp, names, positions, label, offset,
                                 np.column_stack((nominal["x"], nominal["y"])), aligned,
                                 nominal["nshots"], shifted["nshots"])


class _DemoInterface:
    """Deterministic two-energy BPM batches for trying the measurement without a backend."""
    names = ["MB2X", "MQF1X", "MQD2X", "MQF3X", "MQF6X", "MQM16FF", "MQF3FF", "MIPB"]
    target_dispersion_unit = "mm"

    def __init__(self, samples):
        self.samples = samples
        self.offset = 0.

    def reset_energy(self):
        self.offset = 0.

    def change_energy(self):
        self.offset = -0.002
        return self.offset

    def get_target_dispersion(self, names):
        dx = dict(zip(self.names, (120, 280, 560, 420, 170, 85, 12, 0), strict=True))
        return np.asarray([dx[name] for name in names]), np.zeros(len(names))

    def get_bpms(self):
        s = np.array([1., 4., 9., 14., 31., 71., 84., 91.])
        target_x, _ = self.get_target_dispersion(self.names)
        jitter = (np.arange(self.samples) - (self.samples - 1) / 2)[:, None] * 0.0001
        return {"names": self.names, "S": s, "tmit": np.ones((self.samples, len(s))),
                "x": 0.3 + self.offset * (target_x + 18 * np.sin(s)) + jitter,
                "y": 0.1 + self.offset * (8 * np.cos(s)) - jitter}


SOURCES = {"demo": "Offline demo", "rftrack": "EXT / FF · RF-Track", "epics": "EXT / FF · EPICS"}


def acquire(source, samples):
    if samples < 1:
        raise ValueError("Samples per orbit must be positive")
    if source == "demo":
        interface = _DemoInterface(samples)
    elif source == "epics":
        from machine_interfaces_atf2.InterfaceATF2_Ext import InterfaceATF2_Ext
        interface = InterfaceATF2_Ext(nsamples=samples)
    elif source == "rftrack":
        from machine_interfaces_atf2.InterfaceATF2_Ext_RFTrack import InterfaceATF2_Ext_RFTrack
        interface = InterfaceATF2_Ext_RFTrack(nsamples=samples)
    else:
        raise ValueError(f"Unknown interface: {source}")
    result = measure_dispersion(interface)
    try:
        target = target_dispersion_mm(interface, result.names)
    except Exception as exc:
        return result, {}, f"Target dispersion unavailable: {exc}"
    return result, target, ""


def save_csv(directory, source, result, target):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"dispersion_{source}_{result.timestamp:%Y%m%d_%H%M%S_%f}.csv"
    axis_field = {"S [m]": "s_m", "Sequence index": "sequence_index", "BPM index": "bpm_index"}[result.axis_label]
    stream = path.open("x", encoding="utf-8", newline="")
    try:
        with stream:
            writer = csv.writer(stream)
            writer.writerow(["timestamp", "source", "dp_over_p", "nominal_samples", "shifted_samples",
                             "bpm", axis_field, "nominal_x_mm", "nominal_y_mm", "shifted_x_mm",
                             "shifted_y_mm", "eta_x_mm", "eta_y_mm", "target_eta_x_mm", "target_eta_y_mm"])
            for name, pos, nominal, shifted, dx, dy in zip(
                    result.names, result.positions, result.nominal, result.shifted, result.eta_x, result.eta_y, strict=True):
                writer.writerow([result.timestamp.isoformat(), source, result.dp_over_p, result.nominal_shots,
                                 result.shifted_shots, name, pos, *nominal, *shifted, dx, dy,
                                 *target.get(name, (np.nan, np.nan))])
    except BaseException:
        path.unlink()
        raise
    return path


def default_directory(source):
    if source == "demo":
        return Path.cwd() / "dispersion-demo"
    return year_directory("ATF2Dispersion")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=SOURCES, default="demo")
    parser.add_argument("--samples", type=int, default=10, help="BPM samples per orbit")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    result, target, warning = acquire(args.source, args.samples)
    if warning:
        print(warning)
    path = save_csv(args.output_dir or default_directory(args.source), args.source, result, target)
    print(f"Δp/p = {result.dp_over_p:+.6g} · {len(result.names)} BPMs · {path}")


if __name__ == "__main__":
    main()
