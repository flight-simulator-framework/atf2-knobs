"""Bipolar steerer scans, then signed SF differences against the frozen SAD model."""
import json
from pathlib import Path

import numpy as np

from Knobs.DRCorrection.probe_quality import mean_variance
from . import power_pause
from .coupling import BumpOptions, CouplingService
from .dr_ict import DRICT
from .model import name
from .qm_checkpoint import SaveAndEnd, prepare_destination, save_checkpoint
from .shift_package import now
from .skew_coil_scan import TrimReadbackError, _ScanSupply, scan_lock, scan_supplies
from .skew_targets import COILS, SETPOINT_TOLERANCE_A

REFERENCE = Path(__file__).with_name("reference_rings") / "sf_cross_20261214.json"
STEERERS = ("ZH12R", "ZH37R", "ZV14R", "ZV41R")
TRIMS = ("SF1R.6", "SF1R.15", "SF1R.23", "SF1R.29")
BASE = "Baseline"
SIGNS = (1, -1, -1, 1)
PROBE = .05
MIN_BPMS = 4


def reference(bpms, excluded):
    data = json.loads(REFERENCE.read_text())
    if tuple(data["steerers"]) != STEERERS or set(data["sf_gradient_mm_per_A2"]) != set(TRIMS):
        raise ValueError("Unexpected SAD response mapping")
    ref = data["bpms"]
    if len(set(ref)) != len(ref) or len(set(bpms)) != len(bpms):
        raise ValueError("Duplicate BPM names")
    enabled = [i for i, n in enumerate(bpms) if n in ref and n not in excluded]
    if len(enabled) < MIN_BPMS:
        raise ValueError("Too few enabled BPMs in the SAD reference")
    ix = [ref.index(bpms[i]) for i in enabled]
    for row in [data["baseline_mm_per_A"], *data["sf_gradient_mm_per_A2"].values()]:
        if np.shape(row) != (len(STEERERS), len(ref)) or not np.isfinite(row).all():
            raise ValueError("Invalid SAD response array")
    return data, enabled, ix


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def compare(meas, pred, var, used):
    """Two independent signed contrasts. Preserve correlated BPM scatter across repeats."""
    a, b = meas[:, used]
    m = pred[used]
    y = (a+b)/2
    spread = rms((a-b)/2)
    sampling = float(np.sqrt(np.mean(var[:, used].sum(axis=0))/4))
    noise = max(spread, sampling)
    signal = rms(y)
    snr = signal/noise if noise > 0 else None
    norm = m @ m
    scale = float((y @ m)/norm) if norm > 0 else None
    cosine = float((y @ m)/(np.linalg.norm(m)*np.linalg.norm(y))) if norm and signal else None
    repeats = [float(r @ m/norm) for r in (a, b)] if norm else []
    if snr is None or snr < 2:
        status = "Low S/N"
    elif cosine is None or abs(cosine) < .6:
        status = "Shape mismatch"
    elif repeats[0]*repeats[1] <= 0:
        status = "Sign uncertain"
    else:
        status = "Reversed" if scale < 0 else "Resolved"
    return dict(measured_um=signal, model_um=rms(m), residual_um=rms(y-m),
                repeat_noise_um=spread, sampling_noise_um=sampling, noise_um=noise,
                snr=snr, scale=scale, cosine=cosine, repeat_scales=repeats, status=status)


def summarize(block, model, enabled, ix):
    """Normalize each pair by measured spans, report µm for the nominal peak-to-peak steps."""
    coil = block["name"]
    base = coil == BASE
    width = 2*PROBE
    rows, errors, main = [], [], []
    for j, n in enumerate(STEERERS):
        obs = [stage["pairs"][n] for stage in block["stages"]]
        axis = int(n.startswith("ZH"))
        slopes = np.array([p["mm_per_A"] for p in obs])[:, :, enabled]
        variances = np.array([p["variance"] for p in obs])[:, axis, enabled]
        cross = slopes[:, axis]
        if base:
            main.append(slopes[:, 1-axis].mean(axis=0)*width*1000)
        else:
            # The order is +, −, −, +. Each contrast is positive minus negative.
            read = np.array([p["sf_read_A"] for p in obs])
            spans = read[[0, 3]] - read[[1, 2]]
            if not np.isfinite(spans).all() or np.any(spans <= block["step_A"]):
                raise ValueError(f"{coil} unresolved readback span")
            factor = 2*block["step_A"]/spans[:, None]
            cross = (cross[[0, 3]] - cross[[1, 2]])*factor
            variances = (variances[[0, 3]] + variances[[1, 2]])*factor**2
        rows.append(cross*width*1000)
        errors.append(variances*(width*1000)**2)
    measured = np.stack(rows, axis=1)
    var = np.stack(errors, axis=1)
    ref = model["baseline_mm_per_A"] if base else model["sf_gradient_mm_per_A2"][coil]
    pred = np.array(ref)[:, ix]*width*1000
    if not base:
        pred *= 2*block["step_A"]
    common = np.isfinite(measured+var).all(axis=(0, 1))
    if base:
        main = np.array(main)
        common &= np.isfinite(main).all(axis=0)
    if common.sum() < MIN_BPMS:
        raise ValueError(f"{coil}: too few common enabled BPMs")
    use = np.broadcast_to(common, pred.shape)
    result = compare(measured, pred, var, use)
    result.update(bpms=np.array(model["bpms"])[ix][common].tolist(), steerers={})
    for j, n in enumerate(STEERERS):
        item = compare(measured[:, j], pred[j], var[:, j], common)
        item.update(data_um=measured[:, j, common].mean(axis=0), prediction_um=pred[j, common])
        if base:
            item["main_um"] = rms(main[j, common])
            if item["main_um"] < 1.e-9:
                raise ValueError(f"{n}: missing main-plane response")
            item["ratio"] = item["measured_um"]/item["main_um"]
        result["steerers"][n] = item
    if base:
        for label, prefix in (("ZH_to_y", "ZH"), ("ZV_to_x", "ZV")):
            result[label] = rms([row["ratio"] for key, row in result["steerers"].items()
                                 if key.startswith(prefix)])
    else:
        result["effective_sad_K1L_per_A"] = (
            model["sad_K1L_per_A"] * result["scale"] if result["status"] in ("Resolved", "Reversed") else None
        )
    return result



class _Measurement:
    def __init__(self, backend, service, lock_path, step, fixed, excluded, progress):
        self.b, self.service, self.progress = backend, service, progress
        self.probe = CouplingService(backend, service.cancel)
        self.opt = BumpOptions(bpm_samples=10)
        self.ict = DRICT(backend, service.cancel)
        self.done = 0
        self.percent = 0
        backend.validate_mode("orbit")
        bpm_names = [name(n) for n in backend.bpm_names]
        excluded = sorted({name(n) for n in excluded})
        self.model, self.enabled, self.ix = reference(bpm_names, excluded)
        names, sets, held, self.setpoints, self.origin, self.tol = scan_supplies(backend, lock_path, fixed)
        self.supplies = {}
        self.centers = {}
        disabled = {name(n) for n in fixed}
        if backend.unit("correctors") != "A":
            raise ValueError("Corrector probes require amperes")
        for n in STEERERS:
            pool = backend.hcorrectors if n.startswith("ZH") else backend.vcorrectors
            if n in disabled or n not in pool:
                raise ValueError(f"{n} is fixed or unavailable")
            pv = backend.mapping[n]["set"]
            center = float(backend.get(pv))
            lo, hi = np.asarray(backend.limits("correctors", [n])).reshape(2)
            if not lo <= center-PROBE < center+PROBE <= hi:
                raise ValueError(f"{n}: insufficient margin for ±{PROBE} A")
            self.centers[n] = center
        pvs = [backend.mapping[n][key] for n in STEERERS for key in ("set", "read")]
        if len(set(pvs)) != len(pvs) or set(pvs).intersection(sets + [backend.mapping[n]["read"] for n in names]):
            raise ValueError("Duplicate corrector PV mapping")
        self.check_start()
        blocks = {BASE: dict(name=BASE, stages=[])}
        for coil in TRIMS:
            i = COILS.index(coil)
            block = blocks[coil] = dict(name=coil, stages=[], center_A=self.origin[i])
            if coil in held or coil in disabled:
                block["skipped"] = "Fixed or excluded"
                continue
            lo, hi = np.asarray(backend.limits("skews", [names[i]]), float).reshape(2)
            block["limits_A"] = [max(-10., lo), min(10., hi)]
            room = min(self.origin[i]-block["limits_A"][0], block["limits_A"][1]-self.origin[i])
            width = min(step, np.floor(room*100+1.e-8)/100)
            if width < .05:
                block["skipped"] = "No symmetric SF margin"
                continue
            block["step_A"] = width
            self.supplies[coil] = _ScanSupply(backend, sets, i, names[i], self.origin, width, self.tol, self.setpoints)
        self.total = len(STEERERS)*(2+len(SIGNS)*len(self.supplies))
        self.record = dict(schema="dr-sf-cross-1", started=now(), status="Running", machine=backend.identity,
                           reference=self.model, bpm_names=bpm_names, excluded_bpms=excluded,
                           baseline_set_A=dict(zip(COILS, self.origin)), corrector_set_A=self.centers,
                           active_pvs={n: backend.mapping[n] for n in (*STEERERS, *TRIMS)},
                           requested_sf_step_A=step, corrector_step_A=PROBE, bpm_samples=self.opt.bpm_samples,
                           blocks=blocks, total_pairs=self.total, completed_pairs=0, skipped_pairs=0,
                           restore_errors=[])

    def update_progress(self):
        self.percent = int(100*(self.done + self.record["skipped_pairs"])/self.total)

    def check_correctors(self):
        for n, center in self.centers.items():
            actual = self.b.get(self.b.mapping[n]["set"])
            read = self.b.read("correctors", [n])[0]
            if not (abs(actual-center) <= SETPOINT_TOLERANCE_A and abs(read-center) <= self.tol):
                raise RuntimeError(f"{n} starting setpoint or readback not confirmed")

    def check_start(self):
        if not np.allclose(self.setpoints(), self.origin, atol=SETPOINT_TOLERANCE_A, rtol=0):
            raise ValueError("Trim settings changed during the scan")
        self.check_correctors()

    @power_pause.restoration
    def restore_corrector(self, n):
        self.b.restore_probe("correctors", n, self.centers[n])
        self.check_correctors()

    def pair(self, stage, n, supply, label):
        center = self.centers[n]
        points = []
        item = stage["pairs"][n] = dict(points=points, restored=False)
        try:
            for sign in (-1, 1):
                current = center+sign*PROBE
                msg = f"{label} · {n} {sign*PROBE:+.2f} A"
                self.progress(self.percent, msg)
                self.probe.move([n], np.array([current]), self.opt)

                def sample(i, count):
                    self.progress(self.percent, f"{msg} · BPM {i}/{count}")

                orbit, valid = self.probe.orbit(self.opt, sample,
                    event=lambda e: self.progress(self.percent, e.get("message", msg)))
                frame = self.probe.reader.orbit_measurements.pop()
                if not frame["freshness_verified"] or list(map(name, frame["names"])) != self.record["bpm_names"]:
                    raise ValueError("BPM mapping changed or updates not verified")
                read = self.b.read("correctors", [n])[0]
                setting = self.b.get(self.b.mapping[n]["set"])
                if not (abs(read-current) <= self.tol and abs(setting-current) <= SETPOINT_TOLERANCE_A):
                    raise RuntimeError(f"{n} setpoint or readback changed during acquisition")
                if supply:
                    sf_read = supply.settle(stage["command_A"], self.service.cancel)
                points.append(dict(command_A=current, read_A=read, time=now(),
                                   sf_read_A=sf_read if supply else None,
                                   orbit_mm=orbit.reshape(2, -1), valid=valid,
                                   variance_mm2=np.stack([mean_variance(frame, a) for a in "xy"]),
                                   timestamps=frame["timestamps"], ict=self.ict.good(fresh=False)))
        finally:
            try:
                self.restore_corrector(n)
                item["restored"] = True
            except Exception as exc:
                self.record["restore_errors"].append(f"{n}: {exc}")
                raise RuntimeError(f"Restore failed for {n}: {exc}") from exc
        minus, plus = points
        span = plus["read_A"] - minus["read_A"]
        if not span > PROBE:
            raise ValueError(f"{n} unresolved readback span")
        item["mm_per_A"] = (plus["orbit_mm"]-minus["orbit_mm"])/span
        item["variance"] = (plus["variance_mm2"]+minus["variance_mm2"])/span**2
        if supply:
            item["sf_read_A"] = (plus["sf_read_A"]+minus["sf_read_A"])/2
        self.done += 1
        self.record["completed_pairs"] = self.done
        self.update_progress()

    def restore_trim(self, supply, stage):
        if supply and supply.dirty:
            try:
                stage["restored_read_A"] = supply.restore()
            except Exception as exc:
                self.record["restore_errors"].append(f"{supply.name}: {exc}")
                raise RuntimeError(f"Restore failed for {supply.name}: {exc}") from exc

    def stage(self, block, sign, label):
        supply = self.supplies.get(block["name"])
        stage = dict(sign=sign, started=now(), pairs={})
        block["stages"].append(stage)
        self.progress(self.percent, label)
        self.check_start()
        if supply:
            supply.reference_read = supply.settle(supply.base, self.service.cancel)
            stage.update(command_A=supply.base+sign*supply.step, starting_read_A=supply.reference_read)
        try:
            for n in STEERERS:
                self.service.check_cancel()
                if self.service.pause_requested.is_set():
                    self.restore_trim(supply, stage)
                    self.service.pause_checkpoint(self.progress, self.percent)
                    self.check_start()
                self.ict.good(fresh=False)
                if supply and not supply.dirty:
                    supply.move_to(stage["command_A"], self.service.cancel)
                    supply.verify_sets(stage["command_A"])
                    stage["read_A"] = supply.settle(stage["command_A"], self.service.cancel)
                self.pair(stage, n, supply, label)
            if supply:
                supply.verify_sets(stage["command_A"])
        finally:
            self.restore_trim(supply, stage)
        self.check_start()
        stage["finished"] = now()


def run_cross(backend, service, lock_path, path, step, fixed, excluded, progress, update):
    if not np.isfinite(step) or not .05 <= step <= 10:
        raise ValueError("Invalid SF half-span")
    prepare_destination(path)
    with scan_lock(lock_path):
        service.check_cancel()
        scan = _Measurement(backend, service, lock_path, step, fixed, excluded, progress)
        record = scan.record
        save_checkpoint(path, record)
        try:
            for key, block in record["blocks"].items():
                if "skipped" in block:
                    update(key, block)
                    continue
                signs = (0, 0) if key == BASE else SIGNS
                first_pair = scan.done
                for index, sign in enumerate(signs, 1):
                    label = f"{key} {index}/{len(signs)}"
                    if sign:
                        label += f" {sign*block['step_A']:+.2f} A"
                    try:
                        scan.stage(block, sign, label)
                    except TrimReadbackError as exc:
                        # stage() restores moved supplies in finally. Never fit a partial block.
                        if key == BASE or record["restore_errors"] or scan.supplies[key].dirty:
                            raise
                        service.check_cancel()
                        scan.check_start()
                        block["skipped"] = str(exc)
                        record["skipped_pairs"] += len(signs)*len(STEERERS) - (scan.done-first_pair)
                        scan.update_progress()
                        progress(scan.percent, f"{key} · Skipped · {exc}")
                        break
                    save_checkpoint(path, record)
                    service.check_cancel()
                else:
                    block["result"] = summarize(block, scan.model, scan.enabled, scan.ix)
                update(key, block)
                save_checkpoint(path, record)
            scan.check_start()
            record["status"] = "Complete"
            progress(100, "Measurement complete · starting currents restored")
        except SaveAndEnd as exc:
            record.update(status="Saved and ended", error=str(exc))
            raise
        except Exception as exc:
            record.update(status="Restore failed" if record["restore_errors"] else "Interrupted", error=str(exc))
            raise
        finally:
            record["finished"] = now()
            save_checkpoint(path, record)
        return record

