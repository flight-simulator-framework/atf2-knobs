"""Offline Extend BO checks with a temporary archive and no machine interface."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from Knobs.GUIs import IPBSM_Opt_GUI as gui
from Knobs.tests.test_sequential_confirmation import Recorder


class ExtendBOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = gui.QApplication.instance() or gui.QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        with patch.object(gui, "IPBSMInterface", return_value=object()):
            self.w = gui.MainWindow()
        self.addCleanup(self.w.close)
        self.w.output_dir_edit.setText(str(self.root))
        self.w.zay_preset_btn.click()
        self.w.main_sigma_mode_box.setCurrentText("174")
        cfg = self.w._collect_config(defer_z=True)
        base = 9.033721923828125
        self.origin = dict(params=cfg.params, scan_mode_label="174",
                           linear_base_positions={"M": {"x": 0., "y": 1.}},
                           zscan_base_values={"Z scan knob": base})
        self.ctrl = Recorder([.23] * 32)
        self.ctrl.ensure_machine_origin = lambda params: self.origin
        rows = [dict(x={"Ay": (i - 10) * .01, "Z scan knob": base},
                     y=.20 + i * .001, y_err=.01, chosen_by="BO") for i in range(20)]
        self.archive = self.root / "original"
        opt = gui.Optimizer(self.ctrl, cfg, self.archive, warm_start_data=rows)
        self.csv = opt.measurements_csv_path
        self.w.linear_preset_btn.click()
        self.picker = self.enterContext(patch.object(gui.QFileDialog, "getExistingDirectory",
                                                     return_value=str(self.archive)))
        self.make = self.enterContext(patch.object(self.w, "_make_controller", return_value=self.ctrl))
        self.start = self.enterContext(patch.object(gui.OptimizerWorker, "start"))
        self.warning = self.enterContext(patch.object(gui.QMessageBox, "warning"))
        self.critical = self.enterContext(patch.object(gui.QMessageBox, "critical"))

    def test_cancel_keeps_current_selection_and_does_not_start(self):
        def cancel(dialog):
            self.assertEqual(dialog.additional.value(), 10)
            self.assertEqual(dialog.total.text(), "20 saved + 10 new = 30")
            dialog.additional.setValue(30)
            self.assertEqual(dialog.total.text(), "20 saved + 30 new = 50")
            box = dialog.findChild(gui.QDialogButtonBox)
            box.button(gui.QDialogButtonBox.StandardButton.Cancel).click()
            return dialog.result()

        self.w.resume_file_edit.setText("previous.csv")
        with patch.object(gui.ExtendBODialog, "exec", cancel):
            self.w._on_extend_bo()
        self.warning.assert_not_called()
        self.assertEqual(self.picker.call_args.args[-1], str(self.root))
        self.assertEqual(self.w.resume_file_edit.text(), "previous.csv")
        self.assertEqual(self.w._selected_params(), gui.LINEAR_KNOBS)
        self.make.assert_not_called()
        self.start.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [self.archive])

    def extend(self, additional=None):
        def accept(dialog):
            if additional is not None:
                dialog.additional.setValue(additional)
            box = dialog.findChild(gui.QDialogButtonBox)
            next(btn for btn in box.buttons() if btn.text() == "Start extension").click()
            return dialog.result()

        with patch.object(gui.ExtendBODialog, "exec", accept):
            self.w._on_extend_bo()
        self.warning.assert_not_called()
        self.critical.assert_not_called()
        self.start.assert_called_once()
        opt = self.w.worker.optimizer
        self.assertEqual(len(opt.X), 20)
        self.assertIsNone(opt._resume_pending_row)
        self.assertTrue(opt.cfg.bo_stop_on_low_acq)
        self.assertEqual(opt.cfg.acquisition, "EI")
        self.assertEqual(opt.cfg.param_origins["Z scan knob"], self.origin["zscan_base_values"]["Z scan knob"])
        self.assertFalse(self.w.extend_bo_btn.isEnabled())
        opt.cfg.n_bootstrap = 0
        opt.cfg.n_candidates = 60
        opt.rng = np.random.default_rng(123)
        return opt

    def test_extend_30_starts_with_bo_and_keeps_original_archive(self):
        before = {p: p.read_bytes() for p in self.archive.iterdir()}
        opt = self.extend(30)
        self.assertEqual(opt.cfg.bo_max_steps, 50)
        self.assertEqual(self.w.bo_max_steps.value(), 20)
        opt.cfg.bo_low_acq_patience = 31  # Exercise the full budget with EI enabled.
        result = opt.run()
        self.assertEqual(result["n_steps"], 50)
        self.assertEqual(len(self.ctrl.samples), 30)
        self.assertEqual(len(np.unique(np.round(opt.X, 10), axis=0)), 50)
        self.assertTrue(all(rec.chosen_by == "BO" for rec in opt.records[20:]))
        self.assertEqual(result["bo_extension"]["additional_points"], 30)
        self.assertNotEqual(opt.out_dir, self.archive)
        self.assertEqual(before, {p: p.read_bytes() for p in self.archive.iterdir()})
        combined = self.w._load_warm_start_rows(opt.measurements_csv_path)
        self.assertEqual(len(combined), 50)
        for saved, copied in zip(self.w._load_warm_start_rows(self.csv), combined):
            for key in ("step", "x", "y", "y_err", "chosen_by"):
                self.assertEqual(copied[key], saved[key])

    def test_small_linear_grid_limits_budget_and_finds_last_unused_position(self):
        cfg = gui.OptimizerConfig(mode_name="linear", method="BO", acquisition="EI",
                                  params=["Ay"], bounds={"Ay": (-.03, .03)},
                                  init_sigma={"Ay": .01}, knob_step=.01,
                                  bo_extension={"additional_points": 1})
        rows = [dict(step=i+1, x={"Ay": i*.01 - .03}, y=.2, y_err=.01, chosen_by="BO")
                for i in range(6)]
        ctrl = Recorder([])
        opt = gui.Optimizer(ctrl, cfg, self.root / "small", warm_start_data=rows)
        saved = json.loads((opt.out_dir / "config.json").read_text())
        remaining = gui._IPBSM_OPT.bo_extension_capacity(saved, {"scan_mode_label": "30"}, rows)
        self.assertEqual(remaining, 1)
        dialog = gui.ExtendBODialog(self.w, opt.measurements_csv_path, saved, len(rows), remaining)
        self.assertEqual(dialog.additional.value(), 1)
        self.assertEqual(dialog.additional.maximum(), 1)
        opt.rng = np.random.default_rng(123)
        np.testing.assert_allclose(opt._candidate_points(1), [[.03]])

    def test_default_ten_and_ei_can_stop_before_limit(self):
        opt = self.extend()
        self.assertEqual(opt.cfg.bo_max_steps, 30)
        opt.cfg.bo_low_acq_threshold = 1.
        opt.cfg.bo_low_acq_patience = 2
        self.assertEqual(opt.run()["n_steps"], 21)
        self.assertEqual(len(self.ctrl.samples), 1)

    def test_resume_still_remeasures_last_row(self):
        with patch.object(gui.QFileDialog, "getOpenFileName", return_value=(str(self.csv), "")):
            self.w._browse_resume_file()
        with patch.object(self.w, "_start_run") as run:
            self.w._on_run()
        self.warning.assert_not_called()
        cfg, _, kept, pending, _ = run.call_args.args
        self.assertIsNone(cfg.bo_extension)
        self.assertEqual(len(kept), 19)
        self.assertEqual(pending[0]["step"], 20)

    def test_invalid_origin_or_sequential_archive_cannot_start(self):
        with patch.object(gui.ExtendBODialog, "exec") as popup:
            (self.archive / "machine_origin.json").write_text(json.dumps(
                dict(self.origin, linear_base_positions={})))
            self.w._on_extend_bo()
            self.assertIn("linear magnet", self.warning.call_args.args[-1])
            path = self.archive / "config.json"
            path.write_text(json.dumps(dict(json.loads(path.read_text()), method="Sequential")))
            self.w._on_extend_bo()
            self.assertIn("saved BO", self.warning.call_args.args[-1])
            popup.assert_not_called()
        self.make.assert_not_called()
        self.start.assert_not_called()
