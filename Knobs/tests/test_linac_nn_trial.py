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
                 invalid_at=(), stop_at=None, init_count=4, resume=None,
                 check_scores=None):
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
            if check_scores and budget < index <= budget + len(check_scores):
                dr = check_scores[index - budget - 1]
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
                self.assertEqual([(r["SetValue"], r["Note"]) for r in rows[:-3]],
                                 [(r["SetValue"], r["Note"]) for r in baseline[:-1]])
                self.assertEqual(frozen[:11], [None]*11)
                self.assertEqual(len(frozen[11]["initial_settings"]), 10)
                self.assertEqual(record["frozen_after_search_eval"], 11)
                self.assertTrue(all(r["proposal"] == record["proposal"] for r in frozen[11:]))
                self.assertTrue(rows[-3]["Note"].startswith("GBO_NN_CHECK"))
                self.assertTrue(rows[-2]["Note"].startswith("GBO_NN_UPDATED_CHECK"))
                self.assertTrue(rows[-1]["Note"].startswith("OPTIMIZED_SET"))
                self.assertEqual(record["winner"], "NN")
                self.assertEqual(record["nn_check"]["settings"], record["proposal"])
                if timing:
                    self.assertAlmostEqual(float(rows[-1]["SetValue"]), record["proposal"][opt.TIMING_PV])
                else:
                    self.assertEqual(json.loads(rows[-1]["Note"].split(" | ")[-1]), record["proposal"])

    def test_comparison_uses_measurements_and_validity(self):
        for winner, invalid in ((False, ()), (True, (15, 16))):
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
                writer.writerows(original[:-2])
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
            visits = record["matching_bo_evaluations"]["NN"]
            self.assertEqual(len(visits), 1)
            self.assertAlmostEqual(float(rows[visits[0]["index"] - 1]["SetValue"]), value)
            self.assertIn(visits[0]["stage"], ("BO_INIT", "BO_EI"))


    def test_60_bo_then_frozen_then_full_context_and_final_set(self):
        with tempfile.TemporaryDirectory() as d:
            rows, before, record = self.run_scan(d, budget=60, invalid_at=(3,),
                                                 check_scores=(.83, .94))
            self.assertEqual(len(rows), 63)
            self.assertEqual([row["Note"].split(" | ")[0] for row in rows[-3:]],
                             ["GBO_NN_CHECK", "GBO_NN_UPDATED_CHECK", "OPTIMIZED_SET"])
            self.assertNotIn("updated", before[60])
            snapshot = before[61]["updated"]
            self.assertEqual(snapshot["after_eval"], 61)
            self.assertEqual(snapshot["valid_measurements"], 60)
            self.assertEqual(sum(snapshot["repeat_counts"]), 60)
            self.assertEqual(before[61]["nn_check"]["measured_DR"], .83)
            self.assertNotIn("check", snapshot)
            self.assertEqual(record["winner"], "NN_UPDATED")
            actual = [json.loads(row["Note"].split(" | ")[-1]) for row in rows]
            self.assertEqual(actual[60], record["proposal"])
            self.assertEqual(actual[61], snapshot["proposal"])
            self.assertNotIn(actual[61], actual[:61])
            self.assertEqual(actual[62], actual[61])
            self.assertIn("selected=NN_UPDATED", rows[-1]["Note"])
            self.assertEqual(before[61]["proposal"], before[60]["proposal"])
            for settings, readings, count in zip(snapshot["settings"], snapshot["observed_ict"],
                                                  snapshot["repeat_counts"]):
                expected = [float(row["ICT_DR"]) for row, vec in zip(rows[:61], actual[:61])
                            if "ICT_INVALID_ZERO" not in row["Note"]
                            and all(settings[record["knobs"].index(k)] == v for k, v in vec.items())]
                self.assertEqual(count, len(expected))
                self.assertAlmostEqual(readings[2], np.mean(expected))
            self.assertEqual(record["updated"]["check"]["score"], .94)

    def test_updated_timing_repeats_and_invalid_check(self):
        with tempfile.TemporaryDirectory() as d:
            # Exhaust all but one or two cells; the frozen point can also occur in BO.
            rows, _, record = self.run_scan(d, timing=True, budget=19,
                                            check_scores=(.8, .95), invalid_at=(21,))
            self.assertEqual(record["winner"], "NN")
            self.assertFalse(record["updated"]["check"]["valid"])
            u = record["updated"]
            self.assertEqual(sum(u["repeat_counts"]), 20)
            points = [float(r["SetValue"]) for r in rows[:20]]
            self.assertEqual(len(u["settings"]), len(set(points)))
            self.assertNotIn(float(rows[20]["SetValue"]), points)
            self.assertAlmostEqual(float(rows[-1]["SetValue"]), points[-1])

    def test_no_updated_check_when_lattice_exhausted(self):
        with tempfile.TemporaryDirectory() as d:
            rows, _, record = self.run_scan(d, timing=True, budget=21)
            self.assertIn("no unmeasured candidate", record["updated_skip_reason"])
            self.assertEqual(len(rows), 23)
            self.assertTrue(rows[-1]["Note"].startswith("OPTIMIZED_SET"))

    def test_stop_during_first_check_does_not_measure_second(self):
        with tempfile.TemporaryDirectory() as d:
            rows, _, _ = self.run_scan(d, stop_at=15)
            self.assertTrue(rows[-1]["Note"].startswith("GBO_NN_CHECK"))
            self.assertEqual(len(rows), 15)

    def test_resume_after_updated_check_uses_three_way_winner(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            rows, _, record = self.run_scan(base/"first", check_scores=(.8, .95))
            resume = next((base/"first").rglob("*.csv"))
            with resume.open("w") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows[:-1])
            resumed, _, _ = self.run_scan(base/"next", resume=resume)
            self.assertEqual(len(resumed), 1)
            self.assertIn("RESUME_COMPLETED_SET", resumed[0]["Note"])
            self.assertEqual(json.loads(resumed[0]["Note"].split(" | ")[-1]), record["updated"]["proposal"])

    def test_equal_scores_at_distinct_settings_are_logged_as_ties(self):
        with tempfile.TemporaryDirectory() as d:
            _, _, record = self.run_scan(d, check_scores=(.9, .9))
            self.assertEqual(record["score_leaders"], ["NN", "NN_UPDATED"])
            self.assertEqual(record["winner"], "NN")
            comparison = next(c for c in record["comparisons"] if c["second"] == "NN")
            self.assertFalse(comparison["same_setting"])
            self.assertEqual(comparison["higher_score"], "tie")
            self.assertEqual(comparison["first_minus_second_score"], 0.)
            self.assertEqual(len(record["comparisons"]), 3)

    def test_same_setting_can_have_different_measured_scores(self):
        from Knobs.linac_nn_trial import FrozenICTTrial
        with tempfile.TemporaryDirectory() as d:
            trial = FrozenICTTrial("QM", ["QM1L:currentWrite"], lambda pv: 0., Path(d), Mock())
            trial.proposal = np.array([2.])
            def result(score):
                return Mock(score=score, measurement_ok=True, ict={"L0": 1., "LNE": .9, "DR": score},
                            note="GBO_EI", t_iso="2026-12-03T12:00:00")
            trial.finish([[1.], [2.]], [result(.2), result(.8)], lambda *args: result(.7),
                         lambda points: (np.empty((0, 1)), "full_lattice"))
            comp, = json.loads(trial.path.read_text())["comparisons"]
            self.assertTrue(comp["same_setting"])
            self.assertEqual(comp["higher_score"], "BO")
            self.assertAlmostEqual(comp["first_minus_second_score"], -.1)
