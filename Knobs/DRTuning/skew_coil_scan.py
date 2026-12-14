"""One-at-a-time SD/SF trim probes with XSR and RF dispersion measurements."""

from contextlib import contextmanager
import json
import time
from threading import Event

import numpy as np
from PyQt6.QtCore import QLockFile

from Knobs.DRCorrection.backends import MagnetReadbackError
from Knobs.DRCorrection.core import Cancelled, CorrectionService
from Knobs.DRCorrection.dispersion_bpms import vertical_arc_bpms
from .dr_ict import DRICT, DRICTTrip
from .power_pause import restoration
from .qm_checkpoint import SaveAndEnd, prepare_destination, save_checkpoint
from .shift_package import diagnostic, now
from .skew_targets import COILS, SETPOINT_TOLERANCE_A, next_step

DEFAULT_COILS = ("SF1R.6", "SF1R.23", "SF1R.29", "SF1R.32")
STAGES = (("Baseline", 0), ("+", 1), ("−", -1))


def compare_points(points):
    ordered = [points[label] for label, _ in STAGES]
    labels = [label for label, _ in STAGES]
    means = np.array([p["xsr"]["mean"] for p in ordered])
    sem = np.array([p["xsr"]["sem"] for p in ordered])
    best = int(np.argmin(means))
    resolved = all(means[j] - means[best] > 2 * np.hypot(sem[j], sem[best]) for j in range(3) if j != best)
    data = [p["dispersion"] for p in ordered]
    names = data[0]["names"]
    if any(list(d["names"]) != list(names) for d in data):
        raise ValueError("BPM mapping changed between scan points")
    values = np.array([d["values"][1] for d in data], float)
    common = (
        vertical_arc_bpms(names)
        & np.all([d["valid"] for d in data], axis=0)
        & np.isfinite(values).all(axis=0)
    )
    rms = np.sqrt(np.mean(values[:, common] ** 2, axis=1)) if common.any() else []
    lowest = [labels[i] for i, v in enumerate(rms) if np.isclose(v, min(rms), rtol=1e-10, atol=1e-12)]
    return dict(
        xsr_mean_um=means.tolist(),
        xsr_sem_um=sem.tolist(),
        xsr_choice=labels[best] if resolved else "Unresolved",
        common_arc_bpms=np.array(names)[common].tolist(),
        eta_y_rms_mm=list(rms),
        dispersion_choice=(lowest[0] if len(lowest) == 1 else "Tie") if lowest else "No common BPM",
    )


def run_scan(backend, service, path, folder, selected, step, fixed, excluded, progress, update, trouble):
    validate_scan(selected,step)
    prepare_destination(folder / "scan.json")
    with scan_lock(path):
        return _scan(
            backend, service, path, folder, selected, step, fixed, excluded, progress, update, trouble
        )


def validate_scan(selected,step):
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(COILS):
        raise ValueError("Select one or more distinct SD/SF coils")
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Step must be positive")


@contextmanager
def scan_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(path) + ".lock")
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        raise RuntimeError("Another 68-skew operation is running")
    try:
        yield
    finally:
        lock.unlock()


class TrimReadbackError(RuntimeError):
    """The active trim failed its readback check. Restore it before skipping."""


class _ScanSupply:
    """Only this coil is writable. All skew setpoints must match the planned state."""

    def __init__(self, backend, sets, index, name, origin, step, tol, setpoints):
        self.backend = backend
        self.pv = sets[index]
        self.index = index
        self.name = name
        self.origin = origin
        self.base = self.expected = origin[index]
        self.step = step
        self.tol = tol
        self.setpoints = setpoints
        self.reference_read = None
        self.dirty = False

    def verify_sets(self, command):
        desired = self.origin.copy()
        desired[self.index] = command
        if not np.allclose(self.setpoints(), desired, atol=SETPOINT_TOLERANCE_A, rtol=0):
            raise ValueError("Skew setpoints differ from expected settings")

    def settle(self, command, stop):
        # SF/SD outputs can lag the IOC setpoint well beyond the usual 10 s.
        timeout = max(30., float(self.backend.profile["readback_timeout_s"]))
        deadline = time.monotonic() + timeout
        while True:
            if stop.is_set():
                raise Cancelled("Skew scan cancelled")
            try:
                read = float(self.backend.read("skews", [self.name])[0])
                detail = f"{read:g} A"
            except (MagnetReadbackError, TimeoutError) as exc:
                read = np.nan
                detail = str(exc)
            reference = self.reference_read
            relative_ok = reference is None or abs((read - reference) - (command - self.base)) <= min(
                self.tol, self.step * 0.45
            )
            if (
                np.isfinite(read)
                and abs(read - command) <= max(0.1, self.tol)
                and not (read == 0 and abs(command) > self.tol)
                and relative_ok
            ):
                return read
            if time.monotonic() >= deadline:
                raise TrimReadbackError(
                    f"{self.name} readback timeout after {timeout:g} s: {detail}, expected {command:g} A"
                )
            stop.wait(0.2)

    def move_to(self, command, stop):
        current = float(self.backend.get(self.pv))
        if not np.isfinite(current):
            raise ValueError(f"{self.name} invalid current setpoint")
        self.dirty = True
        while abs(current - command) > 1.0e-10:
            if stop.is_set():
                raise Cancelled("Skew scan cancelled")
            current = float(next_step(np.array(current), np.array(command)))
            try:
                self.backend.write_skew_setpoints([self.name], [current], tolerance=SETPOINT_TOLERANCE_A)
            except MagnetReadbackError as exc:
                if exc.names != (self.name,):
                    raise
                raise TrimReadbackError(str(exc)) from exc
        self.expected = command

    @restoration
    def restore(self):
        stop = Event()
        try:
            self.move_to(self.base, stop)
            read = self.settle(self.base, stop)
        except TrimReadbackError as exc:
            raise RuntimeError(f"Trim restoration unconfirmed: {exc}") from exc
        if not np.isclose(float(self.backend.get(self.pv)), self.base, atol=SETPOINT_TOLERANCE_A, rtol=0):
            raise RuntimeError(f"{self.name} baseline setpoint not restored")
        self.dirty = False
        return read


def scan_supplies(b, path, fixed):
    mapping = {n.removeprefix("dr:").removesuffix("$SKEW"): n for n in b.skews}
    if b.unit("skews") != "A" or len(b.skews) != 68 or set(mapping) != set(COILS):
        raise ValueError("Expected 68 mapped skew trim supplies in amperes")
    names = [mapping[n] for n in COILS]
    sets = [b.mapping[n]["set"] for n in names]
    reads = [b.mapping[n]["read"] for n in names]
    if len(set(sets + reads)) != 136:
        raise ValueError("Skew supply PV mapping is ambiguous")
    held = {k for k, n in mapping.items() if n in fixed or k in fixed}
    identity = dict(backend=b.identity, set_pvs=sets, read_pvs=reads)
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["mapping"] != identity:
            raise ValueError("Saved skew supply mapping differs from active mapping")
        held.update(saved.get("excluded_coils", []))

    def setpoints():
        return np.array([b.get(pv) for pv in sets], float)

    start = setpoints()
    if not np.isfinite(start).all():
        raise ValueError("Invalid skew baseline setpoint")
    tol = float(b.profile["current_tolerance_A"])
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("Invalid skew current tolerance")
    return names, sets, held, setpoints, start, tol


def _scan(b, service, path, folder, selected, step, fixed, excluded, progress, update, trouble):
    names, sets, held, setpoints, start, tol = scan_supplies(b,path,fixed)
    reader = CorrectionService(b)
    reader.cancel = service.cancel
    ict = DRICT(b, service.cancel)
    rf_start = b.frequency()
    rf_state = b.frequency_state()
    rf_tol = b.profile["rf"]["tolerance_hz"]
    if not np.isfinite(rf_start):
        raise ValueError("Invalid RF baseline")
    record = dict(
        schema="dr-skew-single-scan-1",
        machine=b.identity,
        started=now(),
        selected=selected,
        step_A=step,
        baseline_set_A=dict(zip(COILS, start)),
        rf_baseline_hz=rf_start,
        rf_span_khz=4.0,
        excluded_bpms=list(excluded),
        stage_order=[s for s, _ in STAGES],
        status="running",
        coils={},
    )

    def save():
        save_checkpoint(folder / "scan.json", record)

    save()
    try:
        for index, coil in enumerate(selected):
            i = COILS.index(coil)
            name = names[i]
            base = start[i]
            entry = record["coils"][coil] = dict(status="Running", baseline_A=base)
            service.check_cancel()
            reason = "Excluded or fixed supply" if coil in held else ""
            while not reason:
                try:
                    lo, hi = np.asarray(b.limits("skews", [name]), float).reshape(2)
                    if (
                        not np.isfinite([lo, hi]).all()
                        or base - step < max(-10.0, lo)
                        or base + step > min(10.0, hi)
                    ):
                        reason = "± step outside current limits"
                    break
                except Cancelled:
                    raise
                except (RuntimeError, OSError, ValueError) as exc:
                    entry.update(status="Paused", error=str(exc))
                    save()
                    update(coil, "Paused · " + str(exc), {})
                    trouble(f"{coil}: cannot read current limits: {exc}\nSaved: {folder}")
                    entry.update(status="Running")
                    entry.pop("error", None)
            if reason:
                entry.update(status="Skipped", reason=reason)
                update(coil, "Skipped · " + reason, {})
                save()
                continue
            entry["file"] = coil + ".json"
            row = dict(coil=coil, baseline_set_A=base, step_A=step, points={}, attempts=[])

            def save_row():
                save_checkpoint(folder / entry["file"], row)

            supply = _ScanSupply(b, sets, i, name, start, step, tol, setpoints)
            save_row()
            save()

            def restore():
                while supply.dirty:
                    try:
                        row["restored_read_A"] = supply.restore()
                    except (RuntimeError, ValueError, OSError) as exc:
                        row.update(restored=False, restore_error=str(exc))
                        entry.update(status="Restore failed", error=str(exc))
                        save_row()
                        save()
                        update(coil, "Restore failed · " + str(exc), {})
                        if service.cancel.is_set():
                            raise
                        trouble(
                            f"{coil}: baseline return to {base:g} A unconfirmed: {exc}\n"
                            f"Resume retries the return. Saved: {folder}"
                        )
                    else:
                        row.update(restored=True, restored_at=now())
                        row.pop("active_command_A", None)
                        row.pop("restore_error", None)
                        entry.update(status="Running")
                        entry.pop("error", None)

            try:
                for j, (label, sign) in enumerate(STAGES):
                    command = base + sign * step
                    while True:
                        service.check_cancel()
                        if service.pause_requested.is_set():
                            restore()
                            save_row()
                            service.pause_checkpoint(progress, int(100 * index / len(selected)))
                        point = dict(stage=label, command_A=command, started=now())
                        try:
                            progress(int(100 * (index + j / 3) / len(selected)), f"{coil} · {label}")
                            supply.verify_sets(supply.expected)
                            if not np.isclose(b.frequency(), rf_start, atol=rf_tol, rtol=0):
                                raise ValueError(
                                    "RF baseline changed; check RF restoration before resuming"
                                )
                            point["ict_before"] = ict.good()
                            if command != supply.expected:
                                row.update(restored=False, active_command_A=command)
                                save_row()
                                supply.move_to(command, service.cancel)
                            point["read_A"] = supply.settle(command, service.cancel)
                            if not sign:
                                supply.reference_read = point["read_A"]
                                row["baseline_read_A"] = point["read_A"]
                            update(coil, label + " · XSR", {})

                            def xsr_sample(sample):
                                point["xsr"] = sample
                                ict.good(fresh=False)

                            x = b.sample_xsr(service.cancel, count=10, callback=xsr_sample)
                            if (
                                x["count"] != 10
                                or not x["update_verified"]
                                or not np.isfinite([x["mean"], x["sem"]]).all()
                                or x["mean"] <= 0
                                or x["sem"] < 0
                            ):
                                raise ValueError("Ten fresh positive XSR measurements required")
                            point["xsr"] = x
                            row["pending"] = point
                            save_row()
                            update(coil, label + " · Vertical dispersion", {label: x["mean"]})

                            def dispersion_frame(frame):
                                point.setdefault("partial_dispersion_frames", []).append(frame)
                                save_row()
                                ict.good(fresh=False)

                            reader.dispersion_point_saved = dispersion_frame
                            try:
                                point["dispersion"] = diagnostic(
                                    reader, "dispersion", None, 4.0, excluded, progress
                                )
                                point.pop("partial_dispersion_frames", None)
                            finally:
                                ensure_rf_restored(b, rf_start, rf_state, rf_tol)
                            point["ict_after"] = ict.good()
                            supply.verify_sets(command)
                            point["final_read_A"] = supply.settle(command, service.cancel)
                            if not np.isclose(b.frequency(), rf_start, atol=rf_tol, rtol=0):
                                raise ValueError("RF baseline not restored")
                            point["finished"] = now()
                        except Cancelled:
                            row["pending"] = point
                            raise
                        except (RuntimeError, ValueError, OSError) as exc:
                            point["error"] = str(exc)
                            row["attempts"].append(point)
                            row.pop("pending", None)
                            restore()
                            save_row()
                            if isinstance(exc, TrimReadbackError):
                                raise
                            entry.update(status="Paused", stage=label, error=str(exc))
                            save()
                            update(coil, "Paused · " + str(exc), {})
                            kwargs = (
                                dict(recovery_check=ict.recovery_check(exc.minimum))
                                if isinstance(exc, DRICTTrip)
                                else {}
                            )
                            trouble(f"{coil} {label}: {exc}\nSaved: {folder}", **kwargs)
                            entry.update(status="Running")
                            entry.pop("error", None)
                            continue
                        row["points"][label] = point
                        row.pop("pending", None)
                        save_row()
                        break
                result = compare_points(row["points"])
            except TrimReadbackError as exc:
                service.check_cancel()
                supply.verify_sets(base)
                entry.update(status="Skipped", reason=str(exc))
                save()
                update(coil, "Skipped · " + str(exc), {})
                continue
            finally:
                try:
                    if entry["status"] != "Restore failed":
                        restore()
                finally:
                    save_row()
            entry.update(status="Done", comparison=result)
            save()
            update(coil, "Done", result)
        record["status"] = "complete"
    except BaseException as exc:
        record.update(
            status="saved_and_ended" if isinstance(exc, SaveAndEnd) else "interrupted", error=str(exc)
        )
        if entry["status"] != "Restore failed":
            entry["status"] = record["status"]
            update(coil, record["status"], {})
        raise
    finally:
        for n in selected:
            if n not in record["coils"]:
                record["coils"][n] = dict(status="Not run")
                update(n, "Not run", {})
        record["finished"] = now()
        save()
    return record


@restoration
def ensure_rf_restored(backend, baseline, state, tolerance):
    # The dispersion reader normally restores RF itself. Retry an incomplete return.
    if not np.isclose(backend.frequency(), baseline, atol=tolerance, rtol=0):
        backend.restore_frequency(state)
        if not np.isclose(backend.frequency(), baseline, atol=tolerance, rtol=0):
            raise RuntimeError("RF baseline restoration failed")
