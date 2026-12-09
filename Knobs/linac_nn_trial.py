"""Prospective ICT proposals using the initial and full Group BO measurements."""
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
        self.checks_measured = 0
        self.summary = ""

    def restore(self, source, allowed, *, restart_checks=False):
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
        if restart_checks:
            # Keep only the frozen proposal when restarting an interrupted comparison.
            for key in ("nn_check", "updated", "updated_skip_reason", "bo_check", "winner",
                        "score_leaders", "comparisons", "matching_bo_evaluations"):
                record.pop(key, None)
        elif "nn_check" in record:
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

    @staticmethod
    def _ict(result):
        y = np.array([result.ict.get(k, np.nan) for k in ("L0", "LNE", "DR")], dtype=float)
        if result.measurement_ok and np.isfinite(y).all() and y[0] > 0 and min(y[1:]) >= 0:
            return y
        return None

    def _predict_best(self, candidates, context, observed):
        full_pool = np.tile(self.base, (len(candidates), 1))
        full_pool[:, self.columns] = candidates
        predictions = self.model.predict(self.group, context, observed, full_pool)
        if not np.all(np.isfinite(predictions)):
            raise ValueError("non-finite prediction")
        index = int(np.argmax(predictions[:, self.model.outputs.index("DR")]))
        predicted = dict(zip(self.model.outputs, map(float, predictions[index])))
        predicted["DRcurrent_mA"] = predicted["DR"] * DR_MA_PER_MODEL_UNIT
        return candidates[index].copy(), predicted

    def observe(self, x, result, search_index, candidate_pool):
        if self.status != "collecting" or not result.measurement_ok:
            return
        y = self._ict(result)
        if y is None:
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
        self.observed.append(y.tolist())
        if len(self.context) != 10:
            return
        self.status = "skipped"
        try:
            candidates, description = candidate_pool()
            if not len(candidates):
                self.log(f"[NN] {self.group}: no unmeasured candidate at point 10.")
                return
            proposed, predicted = self._predict_best(candidates, self.context, self.observed)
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

    def _updated_proposal(self, points, results, pool):
        full = np.tile(self.base, (len(points), 1))
        full[:, self.columns] = np.asarray(points).reshape(len(points), -1)
        encoded = self.model.encode(full).round(8)
        unique = {}
        context, totals, counts = [], [], []
        for setting, key, result in zip(full, encoded, results):
            y = self._ict(result)
            if y is None or "REUSE_INIT" in result.note:
                continue
            key = tuple(key)
            if key in unique:
                idx = unique[key]
                totals[idx] += y
                counts[idx] += 1
            else:
                unique[key] = len(context)
                context.append(setting)
                totals.append(y)
                counts.append(1)
        if not context:
            raise ValueError("no valid calibration settings")
        observed = np.asarray(totals) / np.asarray(counts)[:, None]
        candidates, description = pool(points)
        if not len(candidates):
            raise ValueError("no unmeasured candidate remains")
        proposed, predicted = self._predict_best(candidates, context, observed)
        self.record["updated"] = dict(
            after_eval=len(results), valid_measurements=sum(counts), settings=np.asarray(context).tolist(),
            observed_ict=observed.tolist(), repeat_counts=counts, candidate_pool=description,
            candidate_count=len(candidates), proposal=dict(zip(self.pvs, proposed.tolist())), predicted=predicted)
        self._save()
        self.log(f"[NN] {self.group}: updated using {sum(counts)} readings at {len(context)} settings; "
                 f"predicted DR={predicted['DR']:.6g}. Saved {self.path.name}")
        return proposed

    def finish(self, X, results, evaluate, updated_pool):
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
        check = evaluate(self.proposal, "GBO_NN_CHECK", 1)
        self.checks_measured = 1
        choices = [("NN", self.proposal, check)]

        def measured(x, r):
            def finite(v):
                return float(v) if np.isfinite(v) else None
            return dict(settings=dict(zip(self.pvs, np.atleast_1d(x).tolist())), score=finite(r.score),
                        measured_DR=finite(r.ict.get("DR", np.nan)), valid=bool(r.measurement_ok),
                        timestamp=r.t_iso)

        self.record.update(bo_search_evals=len(results), bo_best=measured(X[i], bo),
                           nn_check=measured(self.proposal, check))
        points = [np.atleast_1d(x) for x in X] + [self.proposal]
        try:
            proposed = self._updated_proposal(points, [*results, check], updated_pool)
        except (ValueError, OSError, FloatingPointError) as exc:
            self.record["updated_skip_reason"] = str(exc)
            self.log(f"[NN] {self.group}: skipping updated check: {exc}")
        else:
            updated = evaluate(proposed, "GBO_NN_UPDATED_CHECK", 2)
            self.checks_measured += 1
            self.record["updated"]["check"] = measured(proposed, updated)
            choices.append(("NN_UPDATED", proposed, updated))

        # The search establishes the BO settings only. Compare fresh scores,
        # keeping the original 10-point and full-context NN proposals unchanged.
        bo_vector = np.atleast_1d(X[i])
        bo_check = evaluate(bo_vector, "GBO_BO_RECHECK", self.checks_measured + 1)
        self.checks_measured += 1
        self.record["bo_check"] = measured(bo_vector, bo_check)
        choices.insert(0, ("BO", bo_vector, bo_check))  # Prefer BO on an exact tie.
        eligible = [item for item in choices if item[2].measurement_ok and np.isfinite(item[2].score)]
        if not eligible:
            self.record["winner"] = None
            self._save()
            raise RuntimeError(f"{self.group}: no valid comparison measurements; cannot select a winner")
        winner, vector, result = max(eligible, key=lambda item: item[2].score)
        leaders = [label for label, _, r in choices if r.measurement_ok and r.score == result.score]
        comparisons = []
        for j, (label, x, r) in enumerate(choices):
            for other, other_x, other_r in choices[:j]:
                same = bool(np.allclose(x, other_x, rtol=0, atol=1e-9))
                delta = None
                outcome = "unavailable"
                if r.measurement_ok and other_r.measurement_ok and np.isfinite([r.score, other_r.score]).all():
                    delta = float(r.score - other_r.score)
                    outcome = label if delta > 0 else other if delta < 0 else "tie"
                comparisons.append(dict(first=label, second=other, same_setting=same,
                                        first_minus_second_score=delta, higher_score=outcome))
                self.log(f"[NN] {self.group}: {label} vs {other}: "
                         f"{'same' if same else 'different'} setting; higher measured score: {outcome}.")

        # Preserve whether BO actually proposed the same grid point, even if another BO point won.
        matches = {}
        for label, x, _ in choices[1:]:
            visits = [dict(index=n, stage=r.note.split("|")[0].strip(), timestamp=r.t_iso)
                      for n, (point, r) in enumerate(zip(X, results), start=1)
                      if np.allclose(x, point, rtol=0, atol=1e-9)]
            matches[label] = visits
            if visits:
                indices = ", ".join(str(v["index"]) for v in visits)
                self.log(f"[NN] {self.group}: {label} also appeared in the BO search at {indices}.")
        self.record.update(score_leaders=leaders, comparisons=comparisons, matching_bo_evaluations=matches)
        self.record["winner"] = winner
        try:
            self._save()
        except OSError as exc:
            self.log(f"[NN] Could not update {self.path.name}: {exc}. Measurements are in the run CSV.")
        scores = ", ".join(f"{label}={r.score:.6g}" for label, _, r in choices)
        coincident = [f"{c['first']}={c['second']}" for c in comparisons if c["same_setting"]]
        self.summary = (f"NN comparison: scores {scores}; leaders={','.join(leaders)}; "
                        f"same settings={','.join(coincident) or 'none'}; selected={winner}")
        self.log(f"[NN] {self.group}: {self.summary}")
        return vector, result
