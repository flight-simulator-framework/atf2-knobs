"""Offline regressions for fit quality, Z BO selection and resume validation."""
import csv
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from Knobs.IPBSM_Opt import EPICSIPBSMController, Optimizer, OptimizerConfig, validate_resume
from Knobs.ipbsm_opt_math import fit_gf_axis
from Knobs.ipbsm_opt_plotting import build_gf_axiswise_fit
from Knobs.tests.test_sequential_confirmation import Recorder


Z = "Z scan knob"


def config(**overrides):
    args = dict(mode_name="custom", method="Sequential", acquisition="EI", params=[Z],
                bounds={Z: (-.003, .003)}, init_sigma={Z: .0014}, zscan_method="GF",
                gf_axis_max_steps=7, n_bootstrap=0)
    return OptimizerConfig(**dict(args, **overrides))


class FitAndResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.origin = {"zscan_base_values": {Z: 8.36}, "scan_mode_label": "30"}
        self.csv = self.root / "measurements.csv"

    def scan(self, cfg, scores):
        ctl = Recorder(scores)
        opt = Optimizer(ctl, cfg, self.root, gf_export_dir=self.root, pause_hook=lambda _: False)
        opt.rng = np.random.default_rng(123)
        return opt, opt.run()

    def test_gaussian_weighting_and_plot_agree(self):
        x = np.linspace(-.003, .003, 9)
        y = .5 * np.exp(-.5 * ((x - .00035) / .0011)**2)
        y[2] += .35
        err = np.full_like(x, .01)
        err[2] = 1.
        fit = fit_gf_axis(x, y, err)
        self.assertAlmostEqual(fit["mu"], .00035, places=6)
        self.assertGreater(abs(fit_gf_axis(x, y)["mu"] - .00035), .0001)
        figure = build_gf_axiswise_fit(config(), x[:, None], y, [f"GF[{Z}]_mu"] * len(y), yerr=err)
        self.assertAlmostEqual(figure.mu[0], fit["mu"])
        self.assertIsNotNone(fit_gf_axis(x, y, np.full_like(x, np.nan)))
        self.assertIsNone(fit_gf_axis([0, 0, .001], [.1, .1, .3]))

    def test_triplet_cannot_establish_bootstrap_precision(self):
        opt, out = self.scan(config(gf_axis_max_steps=3, n_bootstrap=60), [.5, .2, .2])
        self.assertTrue(np.isnan(out["boot_mu_std"][0]))
        self.assertFalse(opt._bootstrap_gf_axis_1d(Z)["reliable"])

    def test_only_full_rank_resamples_count(self):
        opt, _ = self.scan(config(gf_axis_max_steps=4), [.5, .2, .2, .42, .48])
        opt.cfg.n_bootstrap = 20
        with patch.object(opt, "rng") as rng:
            rng.integers.return_value = np.array([0, 1, 1, 0])
            self.assertEqual(opt._bootstrap_gf_axis_1d(Z)["ok_count"], 0)
        opt.cfg.n_bootstrap = 100
        boot = opt._bootstrap_gf_axis_1d(Z)
        self.assertTrue(boot["reliable"])
        self.assertGreater(boot["mu_std"], 0)

    def test_sequential_z_bo_ignores_available_gaussian_peak(self):
        # Fit peak rounds to +.0005, but the measured maximum is zero.
        cfg = config(zscan_method="BO", zscan_range=.003, gf_axis_max_steps=3)
        opt, out = self.scan(cfg, [.5, .48, .1])
        self.assertGreater(out["fit_mu"][0], .00025)
        self.assertEqual(out["final_x"], {Z: 0.})
        self.assertEqual(out["final_strategy"], "sequential_z_bo_best_measured")
        self.assertEqual(out["final_reuse_from_step"], 1)
        self.assertEqual(len(opt.controller.samples), 3)

    def test_resume_rejects_changed_settings_even_when_points_still_fit(self):
        cfg = config()
        rows = [{"x": {Z: 0.}}]
        (self.root / "config.json").write_text(json.dumps(asdict(cfg)), encoding="utf8")
        validate_resume(config(), self.csv, rows, self.origin)
        for change in (dict(zscan_step=.001), dict(bounds={Z: (-.004, .004)}),
                       dict(zscan_method="BO"), dict(init_sigma={Z: .001})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_resume(config(**change), self.csv, rows, self.origin)
        for x in [.00025, .004, np.nan]:
            with self.subTest(x=x), self.assertRaises(ValueError):
                Optimizer(Recorder([]), cfg, self.root, resume_pending_row={"x": {Z: x}})

    def test_resume_expanded_z_grid(self):
        opt, out = self.scan(config(), [.1, .2, .2, .3, .3, .4, .4])
        rows = [vars(r) for r in opt.records]
        cfg = config()
        validate_resume(cfg, self.csv, rows, self.origin)
        base = self.origin["zscan_base_values"][Z]
        np.testing.assert_allclose(cfg.bounds[Z], np.array(out["gf_effective_bounds"][Z]) + base)
        self.assertAlmostEqual(rows[0]["x"][Z], base)
        self.assertEqual(rows[-1]["x"][Z], opt.records[-1].x[Z] + base)
        ctl = Recorder([])
        resumed = Optimizer(ctl, cfg, self.root / "again", warm_start_data=rows,
                            gf_export_dir=self.root, pause_hook=lambda _: False)
        self.assertAlmostEqual(resumed.run()["final_x"][Z], out["final_x"][Z] + base)
        self.assertEqual(ctl.samples, [])

    def test_legacy_ay_z_and_absolute_resume_preserve_grid_and_origin(self):
        base = 9.033721923828125
        origin = {"zscan_base_values": {Z: base}, "scan_mode_label": "174"}
        def template():
            return config(method="BO", zscan_method="BO", params=["Ay", Z],
                          bounds={"Ay": (-.2, .2), Z: (-.02, .02)},
                          init_sigma={"Ay": .1, Z: .01}, scan_mode_label="174",
                          param_steps={"Ay": .01, Z: .001})
        legacy = asdict(template())
        legacy.pop("zscan_coordinate")
        (self.root / "config.json").write_text(json.dumps(legacy))
        cfg = template()
        rows = [{"x": {"Ay": -.1, Z: -.02}}, {"x": {"Ay": .1, Z: .001}}]
        validate_resume(cfg, self.csv, rows, origin)
        self.assertEqual(cfg.zscan_coordinate, "absolute_mm")
        self.assertEqual(cfg.bounds[Z], (base - .02, base + .02))
        self.assertEqual(rows[0]["x"], {"Ay": -.1, Z: base - .02})
        opt = Optimizer(Recorder([]), cfg, self.root / "new", warm_start_data=rows)
        self.assertTrue(opt._is_duplicate_quantized_point(np.array([.1, base + .001])))
        self.assertEqual(opt._quantize_knob(base + .0006, Z), base + .001)
        self.assertEqual(opt._quantize_knob(base + .0005, Z), base)
        with opt.measurements_csv_path.open() as f:
            values = [float(row[Z]) for row in csv.DictReader(f)]
        self.assertEqual(values, [base - .02, base + .001])
        validate_resume(template(), opt.measurements_csv_path, rows, origin)
        self.assertEqual([row["x"][Z] for row in rows], values)
        for bad in ({}, {Z: base + .001}, {Z: float("nan")}):
            with self.assertRaises(ValueError):
                validate_resume(template(), opt.measurements_csv_path, rows, {"zscan_base_values": bad})

    def test_absolute_z_controller_and_saved_results(self):
        base = 9.029221923828125
        interface = Mock()
        interface.get_linear_knob_names.return_value = []
        interface._linear_magnets_for_knobs.return_value = []
        interface._nonlinear_magnets_for_knobs.return_value = []
        interface.get_nonlinear_knob_names.return_value = []
        interface.get_corrector_knob_names.return_value = []
        interface.get_zscan_knob_names.return_value = [Z]
        interface._zscan_pvs_for_mode.return_value = {"axis": "M174LY"}
        interface.capture_knob_origin.return_value = {"zscan_base_values": {Z: base}, "scan_mode_label": "174"}
        ctl = EPICSIPBSMController(interface, scan_mode_label="174")
        cfg = config(scan_mode_label="174", gf_axis_max_steps=3)
        opt = Optimizer(ctl, cfg, self.root, gf_export_dir=self.root)
        self.assertEqual(cfg.param_origins[Z], base)
        self.assertEqual(ctl.compute_machine_setpoint_values({Z: base + .001}),
                         {"M174LY:Position": base + .001})
        ctl.apply_knobs({Z: base + .001})
        call = interface.apply_zscan_knobs.call_args
        self.assertEqual(call.kwargs["base_values"][Z] + call.args[0][Z], base + .001)
        self.assertEqual(call.kwargs["scan_mode_label"], "174")
        with self.assertRaises(ValueError):
            ctl.apply_knobs({Z: np.nan})
        interface.apply_zscan_knobs.assert_called_once()
        recorded, out = self.scan(cfg, [.5, .2, .2])
        self.assertEqual(out["final_x"][Z], base)
        self.assertEqual(out["zscan_coordinate"], "absolute_mm")
        self.assertAlmostEqual(out["fit_mu"][0], base, places=6)
        dat = Path(recorded.gf_saved_paths[Z]).read_text()
        self.assertIn("absolute mm", dat)
        self.assertIn(f"{base:.8f}", dat)

    def test_bo_z_positions_match_measurements_and_fit_after_translation(self):
        base = 9.033721923828125
        scores = [.4, .1, .15, .2, .3, .25, .5]
        relative = config(method="BO", n_init_random=3, bo_max_steps=len(scores),
                          n_candidates=30, bo_stop_on_low_acq=False)
        _, reference = self.scan(relative, scores)
        absolute = config(method="BO", n_init_random=3, bo_max_steps=len(scores),
                          n_candidates=30, bo_stop_on_low_acq=False)
        ctl = Recorder(scores)
        ctl.ensure_machine_origin = lambda _: {"zscan_base_values": {Z: base}}
        opt = Optimizer(ctl, absolute, self.root / "absolute")
        opt.rng = np.random.default_rng(123)
        result = opt.run()
        with opt.measurements_csv_path.open() as f:
            values = [float(row[Z]) for row in csv.DictReader(f)]
        self.assertEqual(values, [x[Z] for x in ctl.samples])
        self.assertEqual(len(set(values)), len(scores))
        self.assertEqual(values[0], base)
        self.assertEqual(ctl.commands[-1][Z], result["best_x"][Z])
        self.assertAlmostEqual(result["fit_mu"][0], reference["fit_mu"][0] + base)
        self.assertAlmostEqual(result["best_x"][Z], reference["best_x"][Z] + base)
