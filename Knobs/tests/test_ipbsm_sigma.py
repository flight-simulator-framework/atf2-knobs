"""Saved sigma presets, with no machine interface or operator settings."""
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from Knobs.GUIs import IPBSM_Opt_GUI as gui
from Knobs import ipbsm_sigma as store
from Knobs.tests.test_sequential_confirmation import Recorder
from PyQt6.QtTest import QTest


class SigmaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = gui.QApplication.instance() or gui.QApplication([])

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, XDG_CONFIG_HOME=str(self.root / "prefs")))
        self.enterContext(patch.object(gui, "IPBSMInterface", return_value=object()))
        self.warning = self.enterContext(patch.object(gui.QMessageBox, "warning"))
        self.w = self.window()

    def window(self):
        w = gui.MainWindow()
        self.addCleanup(w.close)
        w.output_dir_edit.setText(str(self.root))
        return w

    def archive(self, tag, fits, mode="30", method="Sequential", z_method="GF"):
        folder = self.root / tag[:4] / (tag + "-ipbsm-seq")
        folder.mkdir(parents=True)
        cfg = dict(scan_mode_label=mode, method=method, params=list(fits), zscan_method=z_method)
        (folder / "config.json").write_text(json.dumps(cfg))
        summary = dict(axis_fits=fits, fit=dict(cov=[[999.]]))
        (folder / "fit_summary.json").write_text(json.dumps(summary))
        return folder

    def test_latest_matching_fit_across_years_and_restart(self):
        self.archive("20251231-235900", {"Ay": {"sigma": .8}})
        self.archive("20260101-000100", {"Ay": {"sigma": .3}, "Ey": {"sigma": .15},
                                         "Coup2": {"sigma": .84}, "Y22": {"sigma": 1.6}})
        self.archive("20260101-000200", {"Ay": {"sigma": .9}}, mode="174")
        self.archive("20260101-000300", {"Ay": {"sigma": .9}}, method="BO")
        self.archive("20260101-000400", {"Ay": None, "Ey": {"sigma": float("nan")}})
        self.w.sigma_boxes["Y24"].setValue(2.2)
        self.w.sigma_boxes["Y24"].editingFinished.emit()

        def apply(dialog):
            self.assertEqual(dialog.proposals["Ay"], {"30": .3, "2-8": .84, "174": .096})
            self.assertEqual(dialog.proposals["Ey"], {"30": .15, "2-8": .45, "174": .045})
            self.assertEqual(dialog.proposals["Coup2"], {"30": .84, "2-8": 1.2, "174": .24})
            self.assertEqual(set(dialog.proposals["Y22"].values()), {1.6})
            dialog.checks["Ey"].click()
            dialog.apply_btn.click()
            return dialog.result()

        with patch.object(gui.GFSigmaDialog, "exec", apply):
            self.w._update_sigma_from_gf()
        self.assertEqual(self.w._collect_config().bounds["Ay"], (-.6, .6))
        self.assertEqual(self.w.sigma_boxes["Y24"].value(), 2.2)
        self.w.main_sigma_mode_box.setCurrentText("174")
        self.w.main_sigma_mode_box.textActivated.emit("174")
        self.assertEqual(self.w._collect_config().init_sigma, {"Ay": .096, "Ey": .06, "Coup2": .24})
        self.w.close()
        w = self.window()
        self.assertEqual(w.sigma_mode_box.currentText(), "174")
        self.assertEqual(w.sigma_boxes["Ay"].value(), .096)
        w.sigma_mode_box.setCurrentText("2-8")
        self.assertEqual(w._collect_config().init_sigma, {"Ay": .84, "Ey": .6, "Coup2": 1.2})
        w.sigma_mode_box.setCurrentText("30")
        self.assertEqual(w.sigma_boxes["Y24"].value(), 2.2)
        self.warning.assert_not_called()

    def test_different_source_mode_and_no_compounding(self):
        run = self.archive("20261216-000000", {"Ay": {"sigma": .112}}, mode="174", method="GF")
        with patch.object(gui.QFileDialog, "getExistingDirectory", return_value=str(run)), \
                patch.object(gui.GFSigmaDialog, "exec", return_value=gui.QDialog.DialogCode.Accepted):
            self.w.gf_sigma_btn.click()
            self.w.gf_sigma_btn.click()
        self.assertEqual(self.w.sigma_boxes["Ay"].value(), .35)
        self.w._set_config_to_ui({"scan_mode_label": "174", "init_sigma": {"Ay": .222}})
        self.assertEqual(self.w.sigma_boxes["Ay"].value(), .222)
        self.w.sigma_boxes["Ay"].editingFinished.emit()
        w = self.window()
        self.assertEqual(w.sigma_mode_box.currentText(), "30")
        w.sigma_mode_box.setCurrentText("174")
        self.assertEqual(w.sigma_boxes["Ay"].value(), .112)

    def test_reset_and_cancel(self):
        self.archive("20261216-000000", {"Ay": {"sigma": .3}})
        with patch.object(gui.GFSigmaDialog, "exec", return_value=gui.QDialog.DialogCode.Rejected):
            self.w.gf_sigma_btn.click()
        self.assertFalse(store.settings_path().exists())
        self.w.sigma_boxes["Ay"].setValue(.4)
        self.w.sigma_boxes["Ay"].editingFinished.emit()
        with patch.object(gui.QMessageBox, "question", return_value=gui.QMessageBox.StandardButton.Yes):
            self.w.reset_sigma_btn.click()
        self.assertEqual(self.window().sigma_boxes["Ay"].value(), .25)

    def test_close_while_typing_and_restart(self):
        self.w.show()
        self.w.tabs.setCurrentWidget(self.w.config_tab)
        self.app.processEvents()
        QTest.keyClick(self.w.sigma_mode_box, gui.Qt.Key.Key_Down)
        box = self.w.sigma_boxes["Ay"]
        box.setFocus()
        box.selectAll()
        QTest.keyClicks(box, "0.111")
        self.w.close()
        self.app.processEvents()
        w = self.window()
        self.assertEqual(w.sigma_mode_box.currentText(), "174")
        self.assertEqual(w.sigma_boxes["Ay"].value(), .111)
        w.main_sigma_mode_box.setCurrentText("30")
        self.assertEqual(w.sigma_boxes["Ay"].value(), .25)

    def test_choose_an_older_run(self):
        older = self.archive("20261215-121212", {"Ay": {"sigma": .4}})
        self.archive("20261216-121212", {"Ay": {"sigma": .3}})
        with patch.object(gui.QFileDialog, "getExistingDirectory", return_value=str(older)), \
                patch.object(gui.GFSigmaDialog, "exec", side_effect=[
                    gui.GFSigmaDialog.CHOOSE_RUN, gui.QDialog.DialogCode.Accepted]):
            self.w.gf_sigma_btn.click()
        self.assertEqual(self.w.sigma_boxes["Ay"].value(), .4)
        self.assertEqual(self.window().sigma_boxes["Ay"].value(), .4)

    def test_ignore_failed_missing_or_out_of_range_axes_and_z_bo(self):
        run = self.archive("20261216-000000", {"Ay": {"sigma": .02}, "Ey": None, "Y22": {"sigma": -1},
                           "Y24": {"sigma": .3, "ok": False}, "Coup2": {"sigma": .8, "n_points": 2},
                           store.Z_AXIS: {"sigma": .001}}, z_method="BO")
        source, fits = store.read_gf_run(run, self.w._sigma_fields)
        self.assertEqual(fits, {"Ay": .02})
        dialog = gui.GFSigmaDialog(self.w, run, source, fits, self.w._sigma_limits)
        self.assertFalse(dialog.checks["Ay"].isEnabled())  # 174 would be below .01
        self.assertFalse(dialog.apply_btn.isEnabled())
        self.assertEqual(dialog.selected(), {})

    def test_saved_z_gf_sigma_does_not_change_bo_range(self):
        self.archive("20261216-000000", {store.Z_AXIS: {"sigma": .0021}})
        with patch.object(gui.GFSigmaDialog, "exec", return_value=gui.QDialog.DialogCode.Accepted):
            self.w.gf_sigma_btn.click()
        w = self.window()
        w.zay_preset_btn.click()
        w.sigma_mode_box.setCurrentText("174")
        self.assertEqual(w.zscan_sigma_box.value(), .0021)
        self.assertEqual(w.zscan_range.value(), gui.ZSCAN_DEFAULT_RANGE)
        self.assertNotEqual(w._collect_config(defer_z=True).init_sigma[store.Z_AXIS], .0021)
        w.method_box.setCurrentText("Sequential")
        w.zscan_method_gf.setChecked(True)
        self.assertEqual(w._collect_config(defer_z=True).init_sigma[store.Z_AXIS], .0021)

    def test_read_real_optimizer_output_format(self):
        self.w._apply_knob_preset(["Ay"])
        self.w.method_box.setCurrentText("Sequential")
        cfg = self.w._collect_config()
        cfg.n_bootstrap = 0
        cfg.gf_axis_max_steps = 3
        ctrl = Recorder([.5, .2, .2])
        opt = gui.Optimizer(ctrl, cfg, self.root / "20261216-112200-ipbsm-seq", gf_export_dir=self.root)
        opt.run()
        _, mode, fits = store.latest_gf_run(self.root, self.w._sigma_fields, "30")
        self.assertEqual(mode, "30")
        self.assertAlmostEqual(fits["Ay"], .25 / (2 * math.log(2.5)) ** .5, places=5)

    def test_read_or_write_failure_does_not_apply_partial_settings(self):
        path = store.settings_path()
        path.parent.mkdir(parents=True)
        path.write_text('{"mode":"30","sigmas":{"30":{"Ay":0.5,"Ey":-1}}}')
        self.assertEqual(self.window().sigma_boxes["Ay"].value(), .25)
        self.archive("20261216-000000", {"Ay": {"sigma": .3}})
        with patch.object(gui.GFSigmaDialog, "exec", return_value=gui.QDialog.DialogCode.Accepted), \
                patch.object(store, "write_settings", side_effect=PermissionError("read-only")):
            self.w.gf_sigma_btn.click()
        self.warning.assert_called_once()
        self.assertEqual(self.w.sigma_boxes["Ay"].value(), .25)
