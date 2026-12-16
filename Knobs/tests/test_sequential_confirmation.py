"""Sequential confirmation regression tests. No live controller or shared output."""
import csv
import tempfile
import unittest
from pathlib import Path

from Knobs.IPBSM_Opt import BaseIPBSMController, Optimizer, OptimizerConfig
from Knobs.mOTR_Opt import MOTROptimizer, OptimizerConfig as MOTRConfig


class Recorder(BaseIPBSMController):
    def __init__(self, scores):
        self.scores = iter(scores)
        self.commands = []
        self.samples = []

    def apply_knobs(self, values):
        self.commands.append(dict(values))

    def get_ipbsm_full(self):
        self.samples.append(self.commands[-1])
        return dict(modulation=next(self.scores), error=.01, filename=f"sample-{len(self.samples)}")


class SequentialConfirmationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def scan(self, cls, cfg, scores, warm=None):
        controller = Recorder(scores)
        opt = cls(controller, cfg, self.root, gf_export_dir=self.root,
                  warm_start_data=warm, pause_hook=lambda _: False)
        result = opt.run()
        self.assertTrue(result["best_apply_ok"])
        self.assertEqual(controller.commands[-1], result["final_x"])
        self.assertEqual(controller.samples[-1], result["final_x"])
        self.assertEqual(opt.records[-1].x, result["final_x"])
        self.assertEqual(opt.records[-1].y, result["final_y"])
        return opt, controller, result

    def test_z_rechecks_peak_instead_of_only_unmeasured_endpoint(self):
        z = "Z scan knob"
        cfg = OptimizerConfig(mode_name="custom", method="Sequential", acquisition="EI",
                              params=[z], bounds={z: (-.003, .003)}, init_sigma={z: .0014},
                              param_steps={z: .001}, zscan_method="GF", gf_axis_max_steps=6,
                              n_bootstrap=0)
        probes = [(0, .403676, "init0"), (.001, .263463, "init+"), (-.001, .512164, "init-"),
                  (-.002, .249171, "mu"), (.002, .032879, "plus_sigma"), (-.003, .178227, "minus_sigma")]
        warm = [dict(x={z: x}, y=y, y_err=.01, chosen_by=f"GF[{z}]_{tag}") for x, y, tag in probes]
        opt, controller, out = self.scan(Optimizer, cfg, [.49], warm)
        self.assertEqual(controller.samples, [{z: -.001}])
        self.assertEqual(out["final_y"], .49)
        self.assertEqual(out["best_measured_y"], .512164)
        self.assertEqual(opt.records[-1].chosen_by, f"GF[{z}]_final")

    def test_next_axis_uses_new_confirmation_not_first_probe(self):
        axes = ["Ay", "Ey", "Coup2"]
        cfg = OptimizerConfig(mode_name="linear", method="Sequential", acquisition="EI",
                              params=axes, bounds={p: (-1., 1.) for p in axes},
                              init_sigma={p: .2 for p in axes}, gf_axis_max_steps=3, n_bootstrap=0)
        opt, controller, out = self.scan(Optimizer, cfg, [.5, .2, .2, .48, .2, .2, .47, .2, .2, .46])
        self.assertEqual(out["final_x"], dict.fromkeys(axes, 0.))
        self.assertEqual(len(controller.samples), 10)
        for i, name in enumerate(axes[1:], 1):
            init = opt.records[4*i]
            self.assertEqual(init.chosen_by, f"GF[{name}]_init0")
            self.assertEqual(init.y, [.48, .47][i-1])
            self.assertEqual(init.dat["filename"], f"sample-{3*i+1}")

    def test_motr_final_row_reports_fit_target_even_if_best_sample_differs(self):
        p = "QK1X"
        cfg = MOTRConfig(mode_name="custom", method="Sequential", acquisition="EI",
                         params=[p], bounds={p: (-1., 1.)}, init_sigma={p: .2},
                         knob_step=.1, gf_axis_max_steps=3, n_bootstrap=0)
        opt, controller, out = self.scan(MOTROptimizer, cfg, [.5, .48, .1, .45])
        self.assertEqual(out["final_x"], {p: .1})
        self.assertEqual(len(controller.samples), 4)
        with opt.measurements_csv_path.open(newline="", encoding="utf-8") as stream:
            last = list(csv.DictReader(stream))[-1]
        self.assertEqual(float(last[f"machine_final[knob:{p}]"]), .1)
