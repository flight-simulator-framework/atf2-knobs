"""Offline regressions for fit quality, Z BO selection and resume validation."""
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from Knobs.IPBSM_Opt import Optimizer, OptimizerConfig, validate_resume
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
        self.assertEqual(cfg.bounds[Z], out["gf_effective_bounds"][Z])
        ctl = Recorder([])
        resumed = Optimizer(ctl, cfg, self.root / "again", warm_start_data=rows,
                            gf_export_dir=self.root, pause_hook=lambda _: False)
        self.assertEqual(resumed.run()["final_x"], out["final_x"])
        self.assertEqual(ctl.samples, [])
