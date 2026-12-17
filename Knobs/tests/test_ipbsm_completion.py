"""Offline completion/export tests: no machine interface or NAS access."""
import os
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtGui import QColor, QImage
from PyQt6.QtWidgets import QApplication, QMessageBox
from Knobs.GUIs import IPBSM_Opt_GUI as gui
from Knobs.IPBSM_Opt import BaseIPBSMController, Optimizer, OptimizerConfig
from Knobs.ipbsm_opt_plotting import save_plot_montage


class FakeController(BaseIPBSMController):
    def apply_knobs(self, values):
        self.values = values

    def get_ipbsm(self):
        return 0.2, 0.01


def config(**changes):
    settings = dict(mode_name="linear", method="BO", acquisition="EI", params=["Ay"],
                    bounds={"Ay": (-1.0, 1.0)}, init_sigma={"Ay": 0.2},
                    n_init_random=2, bo_max_steps=6, n_bootstrap=0,
                    bo_low_acq_threshold=0.001, bo_low_acq_patience=2)
    settings.update(changes)
    return OptimizerConfig(**settings)


class CompletionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        interface = Mock()
        interface.get_zscan_status.return_value = {"position": 0.0}
        with patch.object(gui, "IPBSMInterface", return_value=interface):
            self.window = gui.MainWindow()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.window.close()
        self.app.processEvents()
        self.tmp.cleanup()

    def test_rf_interrupted_fringe_is_repeated_and_other_errors_still_pause(self):
        from Knobs.linac_power_guard import KlystronPowerGuard, POWER_PVS
        guard = KlystronPowerGuard(pv_factory=Mock())
        guard.started = 100.
        for pv in POWER_PVS:
            guard.update(pv, 100., 101.)
        interface = Mock()
        controller = gui.EPICSIPBSMController(interface)
        pauses = []
        def progress(step, info):
            if info["phase"] == "rf_pause":
                self.window._on_progress(dict(step=step, info=info))
                if info["message"]:
                    self.assertTrue(self.window._rf_popup.isVisible())
                    buttons = self.window._rf_popup.buttons()
                    self.assertNotIn("Resume", [button.text() for button in buttons])
                    self.window._rf_popup.close()
                    guard.update(POWER_PVS[2], 100., 103.)
        def measure(*, checkpoint):
            if interface.get_ipbsm_full.call_count == 1:
                guard.update(POWER_PVS[2], 50., 102.)
                checkpoint()
                return dict(modulation=.95, error=.01)
            if interface.get_ipbsm_full.call_count == 2:
                raise TimeoutError("Fringe scan timeout")
            return dict(modulation=.2, error=.01)
        interface.get_ipbsm_full.side_effect = measure
        def operator_pause(data):
            pauses.append(data["reason"])
            return True
        with patch.object(guard, "start"), patch("Knobs.IPBSM_Opt.KlystronPowerGuard", return_value=guard), \
             patch("Knobs.linac_power_guard.RECOVERY_SECONDS", .02), patch.object(controller, "apply_knobs"):
            opt = Optimizer(controller, config(), self.root, progress_cb=progress, pause_hook=operator_pause)
            opt.run()
        self.assertTrue(guard.closed)
        self.assertIsNone(self.window._rf_popup)
        self.assertEqual(pauses, ["operation_error"])
        self.assertEqual(opt.rf_interruptions, 1)
        self.assertTrue(opt.y)
        self.assertEqual(set(opt.y), {.2})

    def test_z_bo_range_step_config_and_mode_switch(self):
        w, z = self.window, "Z scan knob"
        w._apply_knob_preset([z])
        w.method_box.setCurrentText("BO")
        w.zscan_range.setValue(.006)
        w.zscan_step.setValue(.0004)
        saved = asdict(w._collect_config())
        saved["zscan_sigma"] = .0016
        w.zscan_range.setValue(.0085)
        w.zscan_step.setValue(.0005)
        w._set_config_to_ui(saved)
        for method in ("BO", "Sequential"):
            w.method_box.setCurrentText(method)
            if method == "Sequential":
                w.zscan_method_gf.setChecked(True)
                self.assertIn("Range: -0.003200 – 0.003200 mm", w.zscan_status_lbl.text())
                self.assertNotIn("0.0060", w.zscan_status_lbl.text())
                np.testing.assert_allclose(w._collect_config().bounds[z], [-.0032, .0032])
                w.zscan_method_bo.setChecked(True)
            self.assertFalse(w.zscan_range.isHidden())
            self.assertTrue(w.zscan_gf_range.isHidden())
            self.assertFalse(w.zscan_step.isHidden())
            self.assertTrue(w.zscan_range.isEnabled() and w.zscan_step.isEnabled())
            self.assertGreater(w.zscan_step.minimum(), 0.)
            cfg = w._collect_config()
            self.assertEqual(cfg.zscan_range, .006)
            self.assertEqual(cfg.param_steps[z], .0004)
            np.testing.assert_allclose(cfg.bounds[z], [-.006, .006])

    def test_absolute_z_preview_and_custom_174_resume(self):
        w, z = self.window, "Z scan knob"
        w.interface = Mock()
        w.interface.get_zscan_status.return_value = {"position": 9.033721923828125}
        w._set_config_to_ui(dict(params=["Ay", z], scan_mode_label="174", method="BO",
                                 init_sigma={"Ay": .1, z: .01}, zscan_range=.02, zscan_step=.001))
        cfg = w._collect_config()
        self.assertEqual(cfg.scan_mode_label, "174")
        self.assertEqual(cfg.bounds["Ay"], (-.2, .2))
        self.assertEqual(cfg.zscan_coordinate, "absolute_mm")
        self.assertIn("9.013722", w.zscan_status_lbl.text())
        self.assertIn("9.053722", w.zscan_status_lbl.text())
        self.assertIn("M174LY", w.zscan_status_lbl.text())
        w.last_run_cfg = cfg
        w.last_out_dir = self.root
        w.current_measurements_csv = self.root / "before-first-measurement.csv"
        w._refresh_gf_gallery_live(bo_data_only_1d=True)
        panel = next(panel for panel in w.gallery_widget.panels if panel.axis_metadata["axis"] == z)
        np.testing.assert_allclose(panel.axis_metadata["xlim"], cfg.bounds[z])
        w._set_measurement_position({z: cfg.param_origins[z]})
        self.assertEqual(panel.measurement_value, cfg.param_origins[z])
        self.assertEqual(panel.axis_metadata["unit"], "mm")
        w.resume_file_edit.setText(str(self.root / "measurements.csv"))
        with patch.object(w, "_load_resume_origin_state",
                          return_value={"scan_mode_label": "174", "zscan_base_values": {z: 8.12345}}):
            w._refresh_zscan_status_label()
            self.assertIn("8.123450 mm", w.zscan_status_lbl.text())
            self.assertEqual(w._collect_config().param_origins[z], 8.12345)

    def test_z_default_and_explicit_saved_step(self):
        w = self.window
        z = "Z scan knob"
        w._apply_knob_preset([z])
        self.assertEqual(w.zscan_step.value(), .0005)
        self.assertEqual(w._collect_config().param_steps[z], .0005)
        old = asdict(w._collect_config())
        old["param_steps"][z] = .001
        old.pop("zscan_step")
        w._set_config_to_ui(old)
        self.assertEqual(w._collect_config().param_steps[z], .001)
        old.pop("param_steps")
        old["zscan_step"] = .0007
        w._set_config_to_ui(old)
        self.assertEqual(w._collect_config().param_steps[z], .0007)

    def test_z_gf_status_matches_rounded_scan_bounds_and_reuse_is_not_plotted(self):
        w = self.window
        z = "Z scan knob"
        w._apply_knob_preset([z])
        w.method_box.setCurrentText("Sequential")
        w.zscan_method_gf.setChecked(True)
        w.zscan_sigma_box.setValue(.0014)
        w.zscan_step.setValue(.001)
        w.zscan_range.setValue(.0085)
        w.bounds_sigma_mult.setValue(2.)
        cfg = w._collect_config()
        self.assertEqual(cfg.bounds[z], (-.003, .003))
        self.assertIn("Range: -0.003000 – 0.003000 mm", w.zscan_status_lbl.text())
        self.assertIn("±0.0030", w.zscan_status_lbl.toolTip())
        self.assertTrue(w.zscan_range.isHidden())
        self.assertFalse(w.zscan_gf_range.isHidden())
        self.assertEqual(w.zscan_gf_range.text(), "±2σ")
        self.assertFalse(w.zscan_step.isHidden())
        self.assertFalse(w.zscan_range.isEnabled())
        w.zscan_method_bo.setChecked(True)
        self.assertTrue(w.zscan_range.isEnabled())
        self.assertIn(f"{w._collect_config().bounds[z][1]:.6f} mm", w.zscan_status_lbl.text())

        cfg.gf_axis_max_steps = 3
        cfg.n_bootstrap = 0
        ctl = FakeController()
        ctl.get_ipbsm = Mock(side_effect=[(.5, .01), (.2, .01), (.2, .01)])
        opt = Optimizer(ctl, cfg, self.root, gf_export_dir=self.root, pause_hook=lambda _: False)
        result = opt.run()
        self.assertEqual(result["final_reuse_from_step"], 1)
        rows = w._load_warm_start_rows(opt.measurements_csv_path)
        self.assertEqual(len(rows), 4)
        self.assertEqual(w._split_resume_rows_for_remeasure(rows), (rows, []))
        X, y, _, tags, _ = w._load_measurements_from_csv(opt.measurements_csv_path, cfg)
        self.assertEqual(len(y), 3)
        self.assertEqual(gui.build_gf_axiswise_fit(cfg, X, y, chosen_by=tags).n_points, 3)

    def test_final_apply_error_is_not_reported_as_success(self):
        ctl = FakeController()
        ctl.apply_knobs = Mock(side_effect=[None, None, TimeoutError("final timeout")])
        cfg = config(bo_max_steps=2)
        opt = Optimizer(ctl, cfg, self.root, pause_hook=lambda _: False)
        out = opt.run()
        self.assertFalse(out["best_apply_ok"])
        self.window.last_run_cfg = cfg
        with patch.object(self.window, "_save_tempfiles_export"):
            self.window._on_finished(out)
        self.assertIn("FINAL APPLY FAILED", self.window.status_lbl.text())
        self.assertIn("final timeout", self.window.result_lbl.text())
        self.assertFalse(self.window._run_current_values)

    def test_custom_ei_roundtrip_and_presets(self):
        w = self.window
        w._set_config_to_ui(asdict(config(bo_low_acq_threshold=0.000789, bo_low_acq_patience=4)))
        self.assertEqual(w.ei_stop_mode_box.currentText(), "Custom")
        loaded = w._collect_config()
        self.assertEqual(loaded.bo_low_acq_threshold, 0.000789)
        self.assertEqual(loaded.bo_low_acq_patience, 4)
        for name, pair in gui.EI_STOP_MODES.items():
            w.ei_stop_mode_box.setCurrentText(name)
            actual = w._collect_config()
            self.assertEqual((actual.bo_low_acq_threshold, actual.bo_low_acq_patience), pair)

    def test_bo_budget_switches_by_dimension_without_zay_carryover(self):
        w = self.window

        def check(initial, total):
            cfg = w._collect_config()
            self.assertEqual((cfg.n_init_random, cfg.bo_max_steps, cfg.max_steps),
                             (initial, total, total))

        check(7, 16)
        w.zay_preset_btn.click()
        check(9, 20)
        w.linear_preset_btn.click()
        check(7, 16)
        w.nonlinear_preset_btn.click()
        check(13, 28)
        for dim in range(1, 11):
            w._apply_knob_preset((gui.LINEAR_KNOBS + gui.NONLINEAR_KNOBS + gui.ZSCAN_KNOBS)[:dim])
            check(2 * dim + 1, 4 * dim + 4)

        w._apply_knob_preset(["Ay"])
        w.knob_checks["Z scan knob"].setChecked(True)
        check(9, 20)
        w.knob_checks["Z scan knob"].setChecked(False)
        w.knob_checks["Ey"].setChecked(True)
        check(5, 12)

    def test_bo_budget_edit_reset_and_saved_config(self):
        w = self.window
        w.n_init.setValue(8)
        w.bo_max_steps.setValue(23)
        saved = asdict(w._collect_config())
        self.assertIn("15 further BO steps", w.bo_budget_hint.text())
        w.zay_preset_btn.click()
        w.n_init.setValue(11)
        w.bo_max_steps.setValue(30)
        w.linear_preset_btn.click()
        self.assertEqual((w.n_init.value(), w.bo_max_steps.value()), (8, 23))
        w.bo_defaults_btn.click()
        self.assertEqual((w.n_init.value(), w.bo_max_steps.value()), (7, 16))
        w.zay_preset_btn.click()
        self.assertEqual((w.n_init.value(), w.bo_max_steps.value()), (11, 30))
        w._set_config_to_ui(saved)
        self.assertEqual((w.n_init.value(), w.bo_max_steps.value()), (8, 23))
        w.main_method_box.setCurrentText("Sequential")
        w.main_method_box.setCurrentText("BO")
        self.assertEqual((w.n_init.value(), w.bo_max_steps.value()), (8, 23))
        w.n_init.setValue(25)
        self.assertEqual(w.bo_max_steps.minimum(), 25)
        self.assertEqual(w.bo_max_steps.value(), 25)
        w._set_config_to_ui({"method": "BO", "params": ["Ay"], "max_steps": 6})
        self.assertEqual((w.n_init.value(), w.bo_max_steps.value()), (3, 6))
        w._set_config_to_ui({"method": "BO", "params": ["Ay", "Ey"]})
        self.assertEqual((w.n_init.value(), w.bo_max_steps.value()), (5, 12))

    def test_progress_uses_running_budget_for_init_resume_and_measurement(self):
        w = self.window
        w.last_run_cfg = config(bo_max_steps=20)
        w.bo_max_steps.setValue(99)  # Editing next run must not change current budget.
        with patch.object(w, "_refresh_gf_gallery_live"), patch.object(w, "_redraw_live_plot"):
            for phase, step in (("init", 2), ("resume_remeasure", 8), ("measuring", 9), ("acquisition", 8)):
                info = {"phase": phase, "x": {"Ay": 0.0}, "max_acq": 0.002}
                if phase in {"init", "resume_remeasure"}:
                    info.update(y=0.2, best_y=0.2)
                w._on_progress({"step": step, "info": info})
                self.assertIn(f"step={step}/20", w.status_lbl.text())

    def _plots(self):
        paths = []
        for i, color in enumerate(("red", "green", "blue")):
            image = QImage(100, 50, QImage.Format.Format_RGB32)
            image.fill(QColor(color))
            path = self.root / f"{i}.png"
            self.assertTrue(image.save(str(path)))
            paths.append(path)
        return paths

    def test_montage_contains_all_panels_and_only_one_file(self):
        plots = self._plots()
        output = self.root / "export"
        output.mkdir()
        destination = save_plot_montage(plots + [plots[0]], output / "combined.png")
        image = QImage(str(destination))
        self.assertEqual((image.width(), image.height()), (272, 172))
        for x, y, color in ((30, 30, "red"), (155, 30, "green"), (30, 104, "blue")):
            self.assertEqual(image.pixelColor(x, y), QColor(color))
        self.assertEqual(list(output.iterdir()), [destination])

    def test_wide_panels_are_stacked_without_losing_any_panel(self):
        plots = []
        for i, color in enumerate(("red", "green", "blue")):
            panel = QImage(1600, 400, QImage.Format.Format_RGB32)
            panel.fill(QColor(color))
            path = self.root / f"wide-{i}.png"
            panel.save(str(path))
            plots.append(path)
        result = QImage(str(save_plot_montage(plots, self.root / "wide-combined.png")))
        self.assertEqual((result.width(), result.height()), (1648, 1296))
        for row, color in enumerate(("red", "green", "blue")):
            self.assertEqual(result.pixelColor(30, 30 + row * 424), QColor(color))

    def test_landscape_sheet_switches_to_one_column(self):
        plots = []
        for i in range(2):
            panel = QImage(1600, 1000, QImage.Format.Format_RGB32)
            panel.fill(QColor("white"))
            path = self.root / f"landscape-{i}.png"
            panel.save(str(path))
            plots.append(path)
        result = QImage(str(save_plot_montage(plots, self.root / "stack.png")))
        self.assertLess(result.width(), result.height())

    def test_export_saves_without_confirmation(self):
        plots = self._plots()
        with patch.object(gui, "IPBSM_TEMPFILES_DIR", self.root), \
             patch.object(gui.QMessageBox, "question") as ask, \
             patch.object(gui, "save_plot_montage") as save:
            self.window._save_tempfiles_export(plots, self.root)
        ask.assert_not_called()
        save.assert_called_once()
        self.assertEqual(save.call_args.args[0], plots)
        self.assertEqual(save.call_args.args[1].parent, self.root)

    def test_unavailable_export_keeps_original_plots(self):
        plots = self._plots()
        with patch.object(gui, "IPBSM_TEMPFILES_DIR", self.root / "unmounted"), \
             patch.object(gui.QMessageBox, "warning") as warning:
            self.window._save_tempfiles_export(plots, self.root)
        warning.assert_called_once()
        self.assertTrue(all(p.exists() for p in plots))
        self.assertFalse((self.root / "unmounted").exists())

    def test_normal_and_save_end_completion_generate_one_automatic_png(self):
        for manual_stop in (False, True):
            with self.subTest(manual_stop=manual_stop):
                directory = self.root / str(manual_stop)
                destination = directory / "tempfiles"
                destination.mkdir(parents=True)
                cfg = config(bo_max_steps=2)
                pause = Mock(return_value=False)  # Save and End from pause dialog.
                optimizer = Optimizer(FakeController(), cfg, directory, pause_hook=pause)
                if manual_stop:
                    optimizer.request_manual_pause()
                result = optimizer.run()
                self.assertEqual(result["n_steps"], 1 if manual_stop else 2)
                if manual_stop:
                    self.assertEqual(pause.call_args.args[0]["reason"], "manual_pause")
                self.window.last_run_cfg = cfg
                with patch.object(gui, "IPBSM_TEMPFILES_DIR", destination), \
                     patch.object(gui.QMessageBox, "question") as ask, \
                     patch.object(gui.QMessageBox, "warning") as warning:
                    self.window._on_finished(result)
                ask.assert_not_called()
                warning.assert_not_called()
                self.assertGreater(len(list(directory.glob("*.png"))), 1)
                exported = list(destination.iterdir())
                self.assertEqual(len(exported), 1)
                self.assertEqual(exported[0].suffix, ".png")
                self.assertFalse(QImage(str(exported[0])).isNull())
                self.assertIn(f"step={result['n_steps']}/2", self.window.status_lbl.text())

    def test_save_end_after_first_measurement_error_has_no_fake_plots(self):
        controller = FakeController()
        controller.get_ipbsm = Mock(side_effect=TimeoutError("Remote scan not accepted"))
        cfg = config(n_bootstrap=2)
        pause = Mock(return_value=False)
        optimizer = Optimizer(controller, cfg, self.root, pause_hook=pause)
        result = optimizer.run()
        self.assertEqual(result["n_steps"], 0)
        pause.assert_called_once()
        self.window.last_run_cfg = cfg
        with patch.object(gui.QMessageBox, "question") as ask:
            self.window._on_finished(result)
        ask.assert_not_called()
        self.assertFalse(list(self.root.glob("*.png")))
        self.assertTrue((self.root / "result.json").exists())


class EIStopTests(unittest.TestCase):
    def test_threshold_streak_resets_and_stop_precedes_next_measurement(self):
        # Low, high, low, low: stop on the fourth check, after five evaluations.
        with tempfile.TemporaryDirectory() as directory:
            events = []
            optimizer = Optimizer(FakeController(), config(), Path(directory),
                                  progress_cb=lambda step, info: events.append((step, info)))
            proposals = [(np.array([x]), ei) for x, ei in
                         ((0.4, 0.001), (0.6, 0.1), (0.8, 0.0005), (-0.4, 0.0001))]
            with patch.object(optimizer, "_propose_next_BO", side_effect=proposals):
                result = optimizer.run()
            self.assertEqual(result["n_steps"], 5)
            stop = next(info for _, info in events if info.get("reason") == "low_acquisition_gain")
            self.assertEqual(stop["streak"], 2)
            self.assertEqual(stop["threshold"], 0.001)

    def test_disabled_ei_or_ucb_runs_to_budget(self):
        for acquisition, enabled in (("EI", False), ("UCB", True)):
            with self.subTest(acquisition=acquisition), tempfile.TemporaryDirectory() as directory:
                optimizer = Optimizer(FakeController(), config(acquisition=acquisition, bo_stop_on_low_acq=enabled), Path(directory))
                proposals = [(np.array([x]), 0.0) for x in (0.4, 0.6, 0.8, -0.4)]
                with patch.object(optimizer, "_propose_next_BO", side_effect=proposals):
                    self.assertEqual(optimizer.run()["n_steps"], 6)


if __name__ == "__main__":
    unittest.main()
