"""One prospective, frozen ICT prediction per Group BO scan."""
import hashlib
import json

import numpy as np

from Knobs.linac_ict_model import DR_MA_PER_MODEL_UNIT, MODEL, ICTPreview

GROUPS = {"L1-4", "L5-8", "QA", "QM", "Timing"}


class FrozenICTTrial:
    def __init__(self, group, pvs, read_setpoint, directory, log):
        self.model = ICTPreview(MODEL)
        self.columns = [self.model.knobs.index(pv) for pv in pvs]
        self.base = np.array([0. if pv in pvs else read_setpoint(pv) for pv in self.model.knobs])
        self.pvs = pvs
        self.group = group
        self.path = directory / f"NNProposal_{group}.json"
        self.log = log
        self.context = []
        self.encoded_settings = set()
        self.observed = []
        self.proposal = None
        self.record = {}
        self.status = "collecting"

    def restore(self, source, allowed):
        record = json.loads(source.read_text(encoding="utf-8"))
        if (record["group"] != self.group or set(record["proposal"]) != set(self.pvs)
                or record["knobs"] != self.model.knobs
                or record["model_sha256"] != hashlib.sha256(MODEL.read_bytes()).hexdigest()):
            raise ValueError("saved group, controls or model differ")
        candidate = np.array([record["proposal"][pv] for pv in self.pvs], dtype=float)
        background = np.ones(len(self.base), dtype=bool)
        background[self.columns] = False
        previous = np.asarray(record["initial_settings"], dtype=float)
        if (previous.shape != (10, len(self.base)) or not allowed(candidate)
                or not np.allclose(previous[:, background], self.base[background], rtol=0., atol=1e-7)):
            raise ValueError("saved candidate or background settings differ from the resumed scan")
        if "nn_check" in record:
            raise ValueError("comparison already measured in the source run")
        self.record = record
        self._save()
        self.proposal = candidate
        self.status = "frozen"
        self.log(f"[NN] {self.group}: restored the original frozen proposal from {source}.")

    def _save(self):
        temp = self.path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(self.record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(self.path)

    def observe(self, x, result, search_index, candidate_pool):
        if self.status != "collecting" or not result.measurement_ok:
            return
        y = [float(result.ict.get(k, np.nan)) for k in ("L0", "LNE", "DR")]
        if not np.all(np.isfinite(y)) or y[0] <= 0 or min(y[1:]) < 0:
            return
        full = self.base.copy()
        full[self.columns] = x
        # Phase is periodic in the model, so 180 and -180 are the same setting.
        encoded = self.model.encode(full[None, :])[0].round(8)
        key = tuple(encoded)
        if key in self.encoded_settings:
            return
        self.encoded_settings.add(key)
        self.context.append(full)
        self.observed.append(y)
        if len(self.context) != 10:
            return
        self.status = "skipped"
        try:
            candidates, description = candidate_pool()
            if not len(candidates):
                self.log(f"[NN] {self.group}: no unmeasured candidate at point 10.")
                return
            full_pool = np.tile(self.base, (len(candidates), 1))
            full_pool[:, self.columns] = candidates
            predictions = self.model.predict(self.group, self.context, self.observed, full_pool)
            if not np.all(np.isfinite(predictions)):
                raise ValueError("non-finite prediction")
            i = int(np.argmax(predictions[:, self.model.outputs.index("DR")]))
            proposed = candidates[i].copy()
            predicted = dict(zip(self.model.outputs, map(float, predictions[i])))
            predicted["DRcurrent_mA"] = predicted["DR"] * DR_MA_PER_MODEL_UNIT
            self.record = dict(group=self.group, model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                               frozen_after_search_eval=search_index, tenth_measurement_time=result.t_iso,
                               knobs=self.model.knobs, outputs=self.model.outputs,
                               initial_settings=np.asarray(self.context).tolist(), initial_ict=self.observed,
                               candidate_pool=description, candidate_count=len(candidates),
                               proposal=dict(zip(self.pvs, proposed.tolist())), predicted=predicted)
            self._save()
            self.proposal = proposed
            self.status = "frozen"
            self.log(f"[NN] {self.group}: frozen at 10 measured settings, predicted DR={predicted['DR']:.6g}, "
                     f"{predicted['DRcurrent_mA']:.4g} mA equivalent. Saved {self.path.name}")
        except (ValueError, OSError, FloatingPointError) as exc:
            self.log(f"[NN] {self.group}: skipped proposal: {exc}")

    def finish(self, X, results, evaluate):
        if self.proposal is None:
            if self.status == "collecting":
                self.log(f"[NN] {self.group}: {len(self.context)}/10 valid fresh settings; no extra measurement.")
            return None
        # The GP score is also the final selection criterion for the trial.
        valid = [i for i, r in enumerate(results) if r.measurement_ok and np.isfinite(r.score)]
        if not valid:
            self.log(f"[NN] {self.group}: no valid BO score for comparison.")
            return None
        i = max(valid, key=lambda j: results[j].score)
        bo = results[i]
        check = evaluate(self.proposal)
        use_nn = bool(check.measurement_ok and np.isfinite(check.score) and check.score > bo.score)

        def measured(x, r):
            def finite(v):
                return float(v) if np.isfinite(v) else None
            return dict(settings=dict(zip(self.pvs, np.atleast_1d(x).tolist())), score=finite(r.score),
                        measured_DR=finite(r.ict.get("DR", np.nan)), valid=bool(r.measurement_ok),
                        timestamp=r.t_iso)

        self.record.update(bo_search_evals=len(results), bo_best=measured(X[i], bo), nn_check=measured(self.proposal, check),
                           winner="NN" if use_nn else "BO")
        try:
            self._save()
        except OSError as exc:
            self.log(f"[NN] Could not update {self.path.name}: {exc}. Measurements are in the run CSV.")
        self.log(f"[NN] {self.group}: measured BO score={bo.score:.6g}, NN score={check.score:.6g}, "
                 f"selected {self.record['winner']}.")
        return (self.proposal, check) if use_nn else (np.atleast_1d(X[i]), bo)
