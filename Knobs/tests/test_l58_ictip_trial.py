"""L5–8 comparison through the LinacOpt Group BO worker, without machine access."""
import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from Knobs import Linac_Opt as opt
from Knobs import l58_ictip_trial as ict


class L58ComparisonTests(unittest.TestCase):
    def scan(self, directory, same=False, stop_after=None, resume=None, budget=12):
        interface = Mock()
        interface.read_current.return_value = 0.
        config = dict(mode="GROUP_BO", gbo_nn_trial=True, settle_sec=0,
                      gbo_max_evals=budget, gbo_min_init=10, gbo_random_seed=29,
                      gbo_uncertainty_abs_tol=0, gbo_uncertainty_rel_tol=0, bo_ei_tol=-1)
        if resume is None:
            # Seed an interrupted historical ICTIP run before its first search row.
            source = Path(directory) / "historical"
            source.mkdir(parents=True)
            ict.L58Trial(ict.PHASES, source, Mock()).save()
            resume = source / "measurements.csv"
            resume.write_text("TimestampISO,Mode,Group,Note\n")
        config["resume_csv_path"] = str(resume)
        reader = Mock()
        count = 0
        def window(end, seconds, after=0.):
            return dict(n=4, start=end-seconds, end=end, ictip=float(count), ict1x=4.)
        reader.window.side_effect = window
        worker = opt.OptimizationWorker(config, directory, interface=interface, l58_reader=reader)
        path = worker.run_dir / ict.FILENAME
        before = []
        def measure():
            nonlocal count
            count += 1
            before.append(json.loads(path.read_text()) if path.exists() else None)
            if stop_after == count:
                worker.is_running = False
            # BO prefers its first setting, ICTIP increases for successive check measurements.
            dr = 1./count
            return dict(L0=1., DR=dr, Ttot=dr), np.nan, dr, "DR", dr, True, ""
        worker._measure_objective = measure
        def predict(weights, support, decision, pool):
            order = np.arange(len(pool), dtype=float)
            return {"NN": -order, "local": -order if same else order}
        # Reverse the PV order to exercise mapping between machine and model coordinates.
        params = [(pv, pv, 1., 2., -2., 2.) for pv in reversed(ict.PHASES)]
        with patch.object(ict, "predict_pair", side_effect=predict), patch("epics.PV", side_effect=AssertionError):
            if stop_after:
                with self.assertRaises(InterruptedError):
                    worker._group_bo_simultaneous("L5-8", params)
            else:
                worker._group_bo_simultaneous("L5-8", params)
        with worker.csv_path.open() as f:
            rows = list(csv.DictReader(f))
        return json.loads(path.read_text()), rows, before, worker.csv_path, interface

    def test_freeze_and_measure_once_per_setting(self):
        for same in (True, False):
            with self.subTest(same=same), tempfile.TemporaryDirectory() as d:
                record, rows, before, _, interface = self.scan(d, same)
                self.assertEqual(len(before), 13 if same else 14)
                self.assertEqual(len(before[9]["support"]), 9)
                self.assertEqual(record["frozen_after_search_eval"], 10)
                self.assertTrue(all(item["proposals"] == record["proposals"] for item in before[10:]))
                self.assertEqual(record["same_setting"], same)
                self.assertEqual(record["ictip_outcome"], "same_setting" if same else "local")
                self.assertEqual(record["nn_minus_local_ictip"], 0. if same else -1.)
                methods = ["shared"] if same else ["NN", "local"]
                checks = [row for row in rows if row["Note"].startswith("GBO_ICTIP_")]
                self.assertEqual(len(checks), len(methods))
                for method, row in zip(methods, checks):
                    self.assertTrue(row["Note"].startswith(ict.TAGS[method]))
                    label = "NN" if same else method
                    phase = record["proposals"][label]["phase"]
                    self.assertEqual(json.loads(row["Note"].split(" | ")[-1]), dict(zip(ict.PHASES, phase)))
                    self.assertEqual(float(row["ICTIP_e9"]), record["measurements"][method]["ictip"])
                    self.assertEqual(record["observation_for"][label], method)
                self.assertEqual(rows[-1]["ICTIP_e9"], "")
                puts = interface.write_setpoints_and_wait.call_args_list
                self.assertEqual(len(puts), len(before) + 1)
                self.assertEqual(puts[-1].args[0], dict.fromkeys(ict.PHASES, 0.))

    def test_resume_after_nn_check_measures_only_local(self):
        with tempfile.TemporaryDirectory() as d:
            old, _, _, source, _ = self.scan(Path(d)/"old", stop_after=13)
            record, rows, before, _, _ = self.scan(Path(d)/"new", resume=source)
            self.assertEqual(len(before), 1)
            self.assertEqual(old["proposals"], record["proposals"])
            self.assertEqual(record["measurements"]["NN"]["ictip"], 13.)
            self.assertEqual(record["measurements"]["local"]["ictip"], 1.)
            self.assertTrue(rows[0]["Note"].startswith(ict.TAGS["local"]))

    def test_resume_twice_after_each_distinct_check(self):
        with tempfile.TemporaryDirectory() as d:
            _, _, _, first, _ = self.scan(Path(d)/"first", stop_after=13)
            _, _, _, second, _ = self.scan(Path(d)/"second", stop_after=1, resume=first)
            record, _, before, _, interface = self.scan(Path(d)/"third", resume=second)
            self.assertEqual(before, [])
            self.assertEqual(record["bo_search_evals"], 12)
            self.assertEqual(record["ictip_outcome"], "NN")
            interface.write_setpoints_and_wait.assert_called_once_with(dict.fromkeys(ict.PHASES, 0.))

    def test_missing_support_window_marks_comparison_unavailable(self):
        with tempfile.TemporaryDirectory() as d:
            trial = ict.L58Trial(ict.PHASES, Path(d), Mock())
            sample = SimpleNamespace(ictip_windows=dict(pre={"ictip": None}))
            trial.observe(np.zeros(4), sample, 1, Mock(side_effect=AssertionError))
            trial.finish([], [], Mock(side_effect=AssertionError), None)
            saved = json.loads(trial.path.read_text())
            self.assertEqual(saved["status"], "unavailable")
            self.assertEqual(saved["failed_search_eval"], 1)
            self.assertEqual(saved["measurements"], {})

    def test_short_run(self):
        with tempfile.TemporaryDirectory() as d:
            record, rows, _, _, _ = self.scan(d, budget=8)
            self.assertFalse(record["proposals"])
            self.assertFalse(any(r["Note"].startswith("GBO_ICTIP_") for r in rows))

    def test_monitor_window(self):
        reader = ict.IctHistory(Mock())
        waveform = np.zeros(1000)
        waveform[603], waveform[613] = 7., 0.
        with patch.object(ict.time, "time", return_value=100.):
            for timestamp, severity in [(99.3, 0), (99.3, 0), (99.5, 1), (99.8, 3), (97., 0)]:
                reader._receive(value=waveform, timestamp=timestamp, severity=severity)
        window = reader.window(100., 2.)
        self.assertEqual((window["n"], window["ict1x"], window["ictip"]), (2, 7., 0.))
        self.assertIsNone(reader.window(100., 2., after=99.4)["ictip"])
        self.assertIsNone(reader.window(102., 4.)["ictip"])
        reader._connection(conn=False)
        self.assertEqual(reader.window(100., 4.)["n"], 0)
