"""Offline single-coil sequence, checkpoints and independent direction readouts."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PyQt6.QtWidgets import QApplication
from Knobs.DRCorrection.backends import DemoBackend
from Knobs.DRCorrection.core import CorrectionService
from Knobs.DRTuning import skew_coil_scan as scan
from Knobs.DRTuning.epics import LiveBackend
from Knobs.DRTuning.hardware import load_hardware_profile
from Knobs.DRTuning.qm_checkpoint import SaveAndEnd
from Knobs.DRTuning.tests.test_skew_targets import CurrentClient


class SingleScanTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        profile = load_hardware_profile()
        profile.update(magnet_settle_s=0.0, skew_confirmation_s=0.0)
        self.client = CurrentClient(profile)
        self.backend = LiveBackend(profile, self.client)
        self.backend.frequency = lambda: 0.0
        self.backend.frequency_state = lambda: 0.0
        self.service = CorrectionService(self.backend)
        self.coils = scan.DEFAULT_COILS[:2]
        self.current = []
        self.states = []
        self.retry = None
        self.enterContext(patch.object(scan.DRICT, "good", return_value=1.0))
        self.measure = self.enterContext(patch.object(scan, "diagnostic", side_effect=self.dispersion))
        self.backend.sample_xsr = self.xsr

    def xsr(self, cancel, count, callback):
        currents = [self.client.values[self.backend.mapping[n]["set"]] for n in self.coils]
        self.current.append(currents)
        x = dict(mean=8.0 + sum(currents), sem=0.001, count=count, update_verified=True)
        callback(x)
        return x

    def dispersion(self, *_):
        if self.retry:
            self.retry()
        return dict(
            names=["MB1R", "MB2R", "MB21R"],
            values=[[0.0] * 3, [2 - sum(self.current[-1]), 10, 100]],
            valid=[True, len(self.current) % 3 != 0, True],
            unit="mm/(dp/p)",
        )

    def run_coils(self, trouble=None, fixed=()):
        return scan.run_scan(
            self.backend,
            self.service,
            self.root / "origin.json",
            self.root / "run",
            self.coils,
            0.05,
            fixed,
            [],
            lambda *_: None,
            lambda *args: self.states.append(args),
            trouble or (lambda *a, **k: self.fail(str(a))),
        )

    def test_sequence_changes_only_selected_and_restores_after_each(self):
        record = self.run_coils()
        self.assertEqual(record["status"], "complete")
        n, m = self.coils
        np.testing.assert_allclose(
            self.current,
            [
                [0.313, 0.313],
                [0.363, 0.313],
                [0.263, 0.313],
                [0.313, 0.313],
                [0.313, 0.363],
                [0.313, 0.263],
            ],
        )
        self.assertEqual(
            self.client.writes, [self.backend.mapping[n]["set"]] * 3 + [self.backend.mapping[m]["set"]] * 3
        )
        for name in self.coils:
            point = json.loads((self.root / "run" / f"{name}.json").read_text())
            self.assertAlmostEqual(point["restored_read_A"], 0.313)
            self.assertEqual(list(point["points"]), ["Baseline", "+", "−"])
            direction = record["coils"][name]["comparison"]
            self.assertEqual((direction["xsr_choice"], direction["dispersion_choice"]), ("−", "+"))
            self.assertEqual(direction["common_arc_bpms"], ["MB1R"])

    def test_resume_repeats_failed_point_from_restored_baseline(self):
        def fault():
            if len(self.current) == 2:
                raise TimeoutError("BPM stalled")

        self.retry = fault

        def resume(msg):
            self.assertIn("BPM stalled", msg)
            self.assertAlmostEqual(self.client.values[self.backend.mapping[self.coils[0]]["set"]], 0.313)
            self.assertTrue((self.root / "run" / (self.coils[0] + ".json")).exists())

        self.run_coils(resume, fixed=self.coils[1:])
        self.assertEqual(len(self.current), 4)
        data = json.loads((self.root / "run" / (self.coils[0] + ".json")).read_text())
        self.assertIn("xsr", data["attempts"][0])
        self.assertEqual(len(data["points"]), 3)
        self.assertEqual(self.states[-1][1].split(" · ")[0], "Skipped")

    def test_end_preserves_completed_baseline_and_partial_point(self):
        def fault():
            if len(self.current) == 2:
                raise TimeoutError("BPM stalled")

        self.retry = fault

        def end(msg):
            raise SaveAndEnd(msg)

        with self.assertRaises(SaveAndEnd):
            self.run_coils(end)
        index = json.loads((self.root / "run" / "scan.json").read_text())
        self.assertEqual(index["status"], "saved_and_ended")
        self.assertEqual(index["coils"][self.coils[1]]["status"], "Not run")
        point = json.loads((self.root / "run" / (self.coils[0] + ".json")).read_text())
        self.assertAlmostEqual(point["restored_read_A"], 0.313)
        self.assertEqual(list(point["points"]), ["Baseline"])

    def test_out_of_range_skips_with_no_probe(self):
        for n in self.coils:
            self.client.values[self.backend.mapping[n]["upper_limit_pv"]] = 0.32
        record = self.run_coils()
        self.assertEqual(self.client.writes, [])
        self.assertTrue(all(v["status"] == "Skipped" for v in record["coils"].values()))

    def test_trim_timeout_restores_and_skips_without_pause(self):
        first, second = self.coils
        settle = scan._ScanSupply.settle

        def stuck(supply, target, stop):
            if supply.name == first and target != supply.base:
                raise scan.TrimReadbackError("slow trim")
            return settle(supply, target, stop)

        with patch.object(scan._ScanSupply, "settle", stuck):
            data = self.run_coils()
        self.assertEqual(data["coils"][first]["status"], "Skipped")
        self.assertEqual(data["coils"][second]["status"], "Done")
        self.assertAlmostEqual(self.current[-1][0], .313)
        row = json.loads((self.root / "run" / (first + ".json")).read_text())
        self.assertTrue(row["restored"])
        self.assertEqual(row["attempts"][-1]["error"], "slow trim")

    def test_restore_failure_resume_retries_return_only(self):
        restore = scan._ScanSupply.restore
        calls = []

        def fail_first(supply):
            calls.append(supply.name)
            if len(calls) == 1:
                raise TimeoutError("missing readback")
            return restore(supply)

        def resume(message):
            self.assertIn("baseline return", message)
            index = json.loads((self.root / "run" / "scan.json").read_text())
            self.assertEqual(index["coils"][self.coils[0]]["status"], "Restore failed")

        with patch.object(scan._ScanSupply, "restore", fail_first):
            self.run_coils(resume, fixed=self.coils[1:])
        self.assertEqual(len(self.current), 3)
        self.assertEqual(len(calls), 2)

    def test_manual_pause_at_plus_returns_to_baseline(self):
        def request_pause():
            if len(self.current) == 2:
                self.service.pause_requested.set()

        self.retry = request_pause
        paused = []

        def pause(_):
            paused.append(self.client.values[self.backend.mapping[self.coils[0]]["set"]])

        self.service.on_manual_pause = pause
        self.run_coils(fixed=self.coils[1:])
        np.testing.assert_allclose(paused, [0.313])
        self.assertEqual(len(self.current), 3)

    def test_full_rf_diagnostic_and_common_bpm_rms(self):
        from Knobs.DRTuning.shift_package import diagnostic

        demo = DemoBackend()
        demo.orbit_samples = lambda count, *_: (demo.orbit() for _ in range(count))
        self.backend.bpm_names = demo.bpm_names
        self.backend.positions_m = demo.positions_m
        for method in (
            "orbit_samples",
            "snapshot",
            "validate_mode",
            "frequency",
            "frequency_state",
            "restore_frequency",
            "validate_frequency_targets",
            "set_frequency",
            "same_settings",
        ):
            setattr(self.backend, method, getattr(demo, method))
        self.measure.side_effect = diagnostic
        record = self.run_coils(fixed=self.coils[1:])
        results = record["coils"][self.coils[0]]["comparison"]
        self.assertEqual(results["dispersion_choice"], "Tie")
        self.assertGreater(len(results["common_arc_bpms"]), 0)
        coil = json.loads((self.root / "run" / (self.coils[0] + ".json")).read_text())
        for point in coil["points"].values():
            frames = point["dispersion"]["raw"]["frames"]
            self.assertEqual([f["rf_offset_hz"] for f in frames], [0.0, -2000.0, 2000.0])
            self.assertEqual([f["nshots"] for f in frames], [10] * 3)
        self.assertEqual(demo.frequency(), 0.0)

    def test_gui_defaults_and_selection(self):
        from Knobs.DRTuning.skew_coil_scan_gui import SkewCoilScanPanel
        from types import SimpleNamespace

        app = QApplication.instance() or QApplication([])
        panel = SkewCoilScanPanel(SimpleNamespace(current_control_available=True))
        self.assertEqual(panel.selected(), list(scan.DEFAULT_COILS))
        self.assertAlmostEqual(panel.step.value(), 0.05)
        panel.select([])
        self.assertFalse(panel.start_button.isEnabled())
        panel.select(scan.COILS)
        self.assertEqual(len(panel.selected()), 68)
        panel.close()

    def test_gui_start_writes_and_displays_both_choices(self):
        from Knobs.DRTuning import skew_coil_scan_gui as gui
        from types import SimpleNamespace

        app = QApplication.instance() or QApplication([])
        def start(work, done, **options):
            self.assertTrue(options["pausable"])
            done(work(lambda *_: None))
            self.assertTrue(options["manual_checkpoint"].is_file())

        controls = SimpleNamespace(options=SimpleNamespace(fixed_actuators=(), excluded_bpms=()))
        owner = SimpleNamespace(backend=self.backend, service=self.service, start=start,
                                log=lambda *_: None, wait_for_measurement_decision=self.fail,
                                panels=dict(orbit=controls, skew=controls, dispersion=controls))
        panel = gui.SkewCoilScanPanel(SimpleNamespace(current_control_available=True, owner=owner,
                                                      path=self.root / "origin.json"))
        panel.select(self.coils)
        with patch.object(gui, "DRTUNING_DIRECTORY", self.root):
            panel.start_button.click()
        self.assertIn("2 measured", panel.file_label.text())
        self.assertEqual([panel.grid.item(0, j).text() for j in (1, 5, 6)], ["Done", "−", "+"])
        panel.close()
