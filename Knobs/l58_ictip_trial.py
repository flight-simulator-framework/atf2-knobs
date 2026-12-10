"""Ten-point ICTIP comparison for the L5–8 phase group. Charge units are 10^9 particles."""
import csv
import hashlib
import json
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

PHASES = tuple(f"CM{i}L:phaseWrite" for i in range(5, 9))
WEIGHTS = Path(__file__).with_name("l58_ictip_metric.npz")
FILENAME = "ICTIPProposal_L5-8.json"
TAGS = {"NN": "GBO_ICTIP_NN_CHECK", "local": "GBO_ICTIP_LOCAL_CHECK",
        "shared": "GBO_ICTIP_SHARED_CHECK"}


def phase_key(values):
    return tuple(np.round((np.asarray(values) + 180.) % 360. - 180., 8))


class IctHistory:
    """One timestamped ATF2:monitors update contains both intensities in native e9 units."""
    def __init__(self, pv_factory=None):
        if pv_factory is None:
            from epics import PV
            pv_factory = PV
        self.lock = threading.Lock()
        self.samples = deque(maxlen=512)
        self.pv = pv_factory("ATF2:monitors", form="time", auto_monitor=True,
                             callback=self._receive, connection_callback=self._connection)

    def _connection(self, conn=None, **kwargs):
        if not conn:
            with self.lock:
                self.samples.clear()

    def _receive(self, value=None, timestamp=None, severity=None, **kwargs):
        received = time.time()
        if value is None or timestamp is None or severity not in (0, 1):
            return
        array = np.asarray(value)
        if array.ndim != 1 or len(array) < 620 or not np.isfinite(timestamp) or abs(timestamp - received) >= 1:
            return
        # BPM record = 10 floats, intensity = field 3, EXT ICT slots = 60 and 61.
        ext, ip = array[603], array[613]
        if not np.isfinite([ext, ip]).all():
            return
        with self.lock:
            if not self.samples or timestamp > self.samples[-1][0]:
                self.samples.append((float(timestamp), received, float(ext), float(ip)))

    def window(self, end, seconds, after=0.):
        start = max(after, end - seconds)
        with self.lock:
            samples = [s for s in self.samples if start <= s[0] <= end and start <= s[1] <= end]
        result = dict(start=start, end=end, n=len(samples), ict1x=None, ictip=None)
        if len(samples) >= 2 and end - samples[-1][0] <= 1.5:
            result.update(ict1x=float(np.median([s[2] for s in samples])),
                          ictip=float(np.median([s[3] for s in samples])),
                          first_ioc=samples[0][0], last_ioc=samples[-1][0])
        return result

    def close(self):
        self.pv.disconnect()


def predict_pair(weights, support, decision, pool):
    phases = np.asarray([r["phase"] for r in support])
    charge = np.asarray([r["post"]["ictip"] for r in support])
    history = np.asarray([[r["pre"]["ict1x"], r["pre"]["ictip"]] for r in support])
    state = np.array([decision["ict1x"], decision["ictip"]])
    delta = (pool[:, None] - phases[None, :] + 180.) % 360. - 180.
    squared_distance = (delta ** 2).sum(-1)
    local_mass = 1 / np.maximum(squared_distance, 1e-8)
    local = (local_mass @ charge) / local_mass.sum(1)

    def network(x):
        hidden = np.tanh(x @ weights["w1"].T + weights["b1"])
        return (hidden @ weights["w2"].T + weights["b2"])[..., 0]

    correction = 2 * np.tanh((network(delta / 8) + network(-delta / 8)) / 2)
    logits = -np.log(np.maximum(squared_distance, 1e-6)) + correction
    mass = np.exp(logits - logits.max(axis=1, keepdims=True))
    shift = .4 * np.tanh((state - history) @ weights["history"].ravel())
    return {"NN": (mass @ (charge + shift)) / mass.sum(1), "local": local}


class L58Trial:
    def __init__(self, pvs, directory, log):
        self.pvs = list(pvs)
        if sorted(pvs) != sorted(PHASES):
            raise ValueError("ICTIP model requires exactly L5 through L8")
        with np.load(WEIGHTS, allow_pickle=False) as data:
            self.weights = dict(data)
        self.path = directory / FILENAME
        self.log = log
        self.record = dict(schema="l58-ictip-v1", group="L5-8", phase_order=list(PHASES),
                           phase_unit="degree", unit="1e9 particles", source="ATF2:monitors",
                           detectors={"ict1x": "ICT1X", "ictip": "ICTDUMP"},
                           nn_model="metric_pre_dec9", local_model="inverse squared phase distance",
                           model_sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
                           status="collecting", support=[], proposals={}, measurements={})
        self.checks_measured = 0
        self.summary = ""

    def save(self):
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(self.path)

    def _canonical(self, x):
        return np.asarray(x, dtype=float)[..., [self.pvs.index(pv) for pv in PHASES]]

    def vector(self, phase):
        return np.asarray(phase)[[PHASES.index(pv) for pv in self.pvs]]

    def observe(self, x, result, search_index, candidate_pool, replace_previous=False):
        if self.record["status"] != "collecting":
            return
        phase = self._canonical(x)
        support = self.record["support"]
        if replace_previous and support and phase_key(phase) == phase_key(support[-1]["phase"]):
            support.pop()
        if any(phase_key(phase) == phase_key(r["phase"]) for r in support):
            return
        sample = result.ictip_windows or {}
        if any(sample.get(k, {}).get("ictip") is None for k in ("pre", "post", "decision")):
            self.record.update(status="unavailable", reason="Missing fresh ICT window in initial measurements",
                               failed_search_eval=search_index, failed_windows=sample)
            self.save()
            self.log("[ICTIP] Missing fresh initial ICT data. Group BO continues.")
            return
        support.append(dict(phase=phase.tolist(), time=result.t_iso, pre=sample["pre"],
                            post=sample["post"], search_eval=search_index))
        if len(support) == 10:
            pool, description = candidate_pool()
            pool = self._canonical(pool)
            known = {phase_key(r["phase"]) for r in support}
            pool = np.asarray([v for v in pool if phase_key(v) not in known])
            if len(pool):
                # Canonical order gives both methods the same deterministic tie-break.
                pool = pool[np.lexsort(pool.T[::-1])]
                predicted = predict_pair(self.weights, support, sample["decision"], pool)
                for method, values in predicted.items():
                    if not np.all(np.isfinite(values)):
                        raise ValueError("non-finite ICTIP prediction")
                    i = int(values.argmax())
                    self.record["proposals"][method] = dict(phase=pool[i].tolist(), predicted_ictip=float(values[i]))
                self.record.update(status="frozen", frozen_after_search_eval=search_index,
                                   frozen_at=time.time(), decision=sample["decision"], candidate_pool=description,
                                   candidate_count=len(pool), candidate_sha256=hashlib.sha256(pool.astype("<f8").tobytes()).hexdigest(),
                                   same_setting=self.same_proposals())
                self.log(f"[ICTIP] Frozen NN and local proposals at ten settings: {self.record['proposals']}")
            else:
                self.record.update(status="unavailable", reason="No remaining candidate")
        self.save()

    def save_bo_best(self, settings, result, count):
        # A resumed CSV can contain only comparison rows after a second interruption.
        if "bo_best" in self.record:
            return
        self.record["bo_search_evals"] = count
        self.record["bo_best"] = dict(
            vector=settings, score=float(result.score), t_iso=result.t_iso, group=result.group,
            mode=result.mode, pv_name=result.pv_name, device_label=result.device_label,
            objective_label=result.objective_label,
            ict={k: float(v) for k, v in result.ict.items() if np.isfinite(v)}, note=result.note)
        self.save()

    def save_applied(self, settings, result):
        self.record["applied_bo_best"] = dict(settings=settings, search_score=float(result.score),
                                              search_time=result.t_iso)
        self.save()

    def same_proposals(self):
        p = self.record["proposals"]
        return phase_key(p["NN"]["phase"]) == phase_key(p["local"]["phase"])

    def restore(self, source, allowed, csv_path):
        record = json.loads(source.read_text(encoding="utf-8"))
        if any(record[k] != self.record[k] for k in ("schema", "phase_order", "model_sha256")):
            raise ValueError("incompatible ICTIP checkpoint")
        if not all(allowed(self.vector(p["phase"])) for p in record["proposals"].values()):
            raise ValueError("frozen ICTIP setting outside resumed scan")
        if "bo_best" in record and not allowed([record["bo_best"]["vector"][pv] for pv in self.pvs]):
            raise ValueError("saved BO best outside resumed scan")
        self.record = record
        # A stop can follow the durable CSV write but precede finish() saving the JSON.
        with csv_path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                tag = r["Note"].split("|")[0].strip()
                if r["Group"] != "L5-8" or tag not in TAGS.values():
                    continue
                method = next(k for k, v in TAGS.items() if v == tag)
                label = "NN" if method == "shared" else method
                settings = json.loads(r["Note"][r["Note"].index("{"):])
                if phase_key([settings[k] for k in PHASES]) != phase_key(record["proposals"][label]["phase"]):
                    raise ValueError("CSV comparison setting differs from frozen proposal")
                window = json.loads(r["ICTIP_windows"])["post"]
                record["measurements"][method] = dict(time=r["TimestampISO"], phase=record["proposals"][label]["phase"],
                                                      window=window, ictip=window["ictip"])
        self.save()

    def finish(self, X, results, evaluate, updated_pool):
        if not self.record["proposals"]:
            if self.record["status"] == "collecting":
                self.record.update(status="unavailable", reason="BO ended before ten distinct settings")
                self.save()
            self.log(f"[ICTIP] No frozen pair ({len(self.record['support'])}/10).")
            return
        measurements = self.record["measurements"]
        plan = ["shared"] if self.same_proposals() else ["NN", "local"]
        for idx, method in enumerate(plan, 1):
            if method in measurements:
                continue
            label = "NN" if method == "shared" else method
            phase = self.record["proposals"][label]["phase"]
            x = self.vector(phase)
            r = evaluate(x, TAGS[method], idx)
            window = r.ictip_windows["post"]
            measurements[method] = dict(phase=phase, time=r.t_iso, ictip=window["ictip"], window=window)
            self.checks_measured += 1
            self.save()
        refs = {m: ("shared" if len(plan) == 1 else m) for m in ("NN", "local")}
        nn = measurements[refs["NN"]]["ictip"]
        local = measurements[refs["local"]]["ictip"]
        delta = None if nn is None or local is None else nn - local
        if delta is None:
            outcome = "unavailable"
        elif len(plan) == 1:
            outcome = "same_setting"
        elif delta == 0:
            outcome = "tie"
        else:
            outcome = "NN" if delta > 0 else "local"
        self.record.update(status="complete", observation_for=refs, nn_minus_local_ictip=delta,
                           ictip_outcome=outcome)
        self.save()
        self.summary = f"ICTIP NN={nn}, local={local} (1e9 particles), outcome={outcome}"
        self.log(f"[ICTIP] {self.summary}. Saved {self.path.name}")
