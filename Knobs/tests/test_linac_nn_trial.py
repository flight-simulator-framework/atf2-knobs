"""Prospective ICT trial through the Group BO workers, using an injected interface."""
import csv
import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from Knobs import Linac_Opt as opt


class FrozenTrialTests(unittest.TestCase):
    def run_scan(self, directory, *, enabled=True, timing=False, budget=14, winner=True,
                 invalid_at=(), stop_at=None, init_count=4, resume=None):
        interface = Mock()
        interface.read_current.return_value = 0.
        group = "Timing" if timing else "QM"
        config = dict(mode="GROUP_BO", settle_sec=0, reuse_initial_eval=False, gbo_nn_trial=enabled,
                      gbo_max_evals=budget, gbo_min_init=init_count, bo_min_init=init_count,
                      gbo_candidate_pool=11, gbo_full_lattice_limit=10, gbo_random_seed=126,
                      gbo_uncertainty_abs_tol=0, gbo_uncertainty_rel_tol=0, bo_ei_tol=-1,
                      bo_stall_iters=99, score_w_ttot=0, score_w_downstream=1)
        w = opt.OptimizationWorker(config, directory, interface=interface)
        if resume:
            w.resume_csv_path = resume
            w._load_resume_rows()
        path = w.run_dir / f"NNProposal_{group}.json"
        frozen_before = []
        def measure():
            frozen_before.append(json.loads(path.read_text()) if path.exists() else None)
            index = len(frozen_before)
            ok = index not in invalid_at
            dr = .2 + index / 100 if index <= budget else (0.8 if winner else 0.1)
            if index == stop_at:
                w.is_running = False
            ict = dict(Ttot=dr, DR=dr, L0=1., LNE=.95)
            return ict, np.nan, dr, "DR", dr, ok, "test" if not ok else ""
        w._measure_objective = measure
        with self.assertRaises(InterruptedError) if stop_at else nullcontext():
            if timing:
                w.perform_1d_scan(group, opt.TIMING_PV, 479466. + np.arange(-10, 11)*11.2, group, "GROUP_BO")
            else:
                w._group_bo_simultaneous(group, [(q, q+":currentWrite", .5, 5) for q in ("QM1L", "QM2L", "QM3L")])
        with w.csv_path.open() as stream:
            rows = list(csv.DictReader(stream))
        return rows, frozen_before, json.loads(path.read_text()) if path.exists() else None

    def test_freeze_before_next_measurement_and_fresh_check_after_bo(self):
        for timing, init_count in ((False, 4), (False, 12), (True, 4)):
            with self.subTest(timing=timing, init=init_count), tempfile.TemporaryDirectory() as d:
                rows, frozen, record = self.run_scan(d, timing=timing, init_count=init_count, invalid_at={2})
                baseline, _, _ = self.run_scan(Path(d)/"baseline", timing=timing, enabled=False,
                                               init_count=init_count, invalid_at={2})
                self.assertEqual([(r["SetValue"], r["Note"]) for r in rows[:-2]],
                                 [(r["SetValue"], r["Note"]) for r in baseline[:-1]])
                self.assertEqual(frozen[:11], [None]*11)
                self.assertEqual(len(frozen[11]["initial_settings"]), 10)
                self.assertEqual(record["frozen_after_search_eval"], 11)
                self.assertTrue(all(r["proposal"] == record["proposal"] for r in frozen[11:]))
                self.assertTrue(rows[-2]["Note"].startswith("GBO_NN_CHECK"))
                self.assertTrue(rows[-1]["Note"].startswith("OPTIMIZED_SET"))
                self.assertEqual(record["winner"], "NN")
                self.assertEqual(record["nn_check"]["settings"], record["proposal"])
                if timing:
                    self.assertAlmostEqual(float(rows[-1]["SetValue"]), record["proposal"][opt.TIMING_PV])
                else:
                    self.assertEqual(json.loads(rows[-1]["Note"].split(" | ")[-1]), record["proposal"])

    def test_comparison_uses_measurements_and_validity(self):
        for winner, invalid in ((False, ()), (True, (15,))):
            with self.subTest(winner=winner, invalid=invalid), tempfile.TemporaryDirectory() as d:
                rows, _, record = self.run_scan(d, winner=winner, invalid_at=invalid)
                self.assertEqual(record["winner"], "BO")
                self.assertEqual(json.loads(rows[-1]["Note"].split(" | ")[-1]), record["bo_best"]["settings"])

    def test_no_extra_measurement_for_short_or_stopped_scan(self):
        for budget, stop in ((9, None), (16, 12)):
            with self.subTest(budget=budget, stop=stop), tempfile.TemporaryDirectory() as d:
                rows, _, record = self.run_scan(d, budget=budget, stop_at=stop)
                self.assertFalse(any("GBO_NN_CHECK" in r["Note"] for r in rows))
                if stop:
                    self.assertIn("proposal", record)
                    self.assertNotIn("nn_check", record)
                else:
                    self.assertIsNone(record)

    def test_resume_uses_original_frozen_proposal(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            _, _, first = self.run_scan(base/"first", stop_at=12)
            resume = next((base/"first").rglob("*.csv"))
            rows, _, record = self.run_scan(base/"resumed", resume=resume)
            for key in ("proposal", "predicted", "initial_settings", "initial_ict"):
                self.assertEqual(first[key], record[key])
            self.assertEqual(sum("GBO_NN_CHECK" in r["Note"] for r in rows), 1)

    def test_resume_after_check_applies_recorded_winner(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            original, _, record = self.run_scan(base/"first")
            resume = next((base/"first").rglob("*.csv"))
            with resume.open("w") as stream:
                writer = csv.DictWriter(stream, fieldnames=original[0].keys())
                writer.writeheader()
                writer.writerows(original[:-1])
            rows, _, _ = self.run_scan(base/"resumed", resume=resume)
            self.assertEqual(len(rows), 1)
            self.assertIn("RESUME_COMPLETED_SET", rows[0]["Note"])
            self.assertEqual(json.loads(rows[0]["Note"].split(" | ")[-1]), record["proposal"])

    def test_remeasure_even_if_bo_later_visits_nn_proposal(self):
        with tempfile.TemporaryDirectory() as d:
            rows, _, record = self.run_scan(d, timing=True, budget=21)
            value = record["proposal"][opt.TIMING_PV]
            self.assertTrue(any(np.isclose(float(r["SetValue"]), value, atol=1e-7, rtol=0)
                                for r in rows[10:-2]))
            self.assertAlmostEqual(float(rows[-2]["SetValue"]), value)
