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
        if result["final_reuse_from_step"] is None:
            self.assertEqual(controller.samples[-1], result["final_x"])
        self.assertEqual(opt.records[-1].x, result["final_x"])
        self.assertEqual(opt.records[-1].y, result["final_y"])
        return opt, controller, result

    def test_z_sets_cached_peak_instead_of_only_unmeasured_endpoint(self):
        z = "Z scan knob"
        cfg = OptimizerConfig(mode_name="custom", method="Sequential", acquisition="EI",
                              params=[z], bounds={z: (-.003, .003)}, init_sigma={z: .0014},
                              param_steps={z: .001}, zscan_method="GF", gf_axis_max_steps=6,
                              n_bootstrap=0)
        probes = [(0, .403676, "init0"), (.001, .263463, "init+"), (-.001, .512164, "init-"),
                  (-.002, .249171, "mu"), (.002, .032879, "plus_sigma"), (-.003, .178227, "minus_sigma")]
        warm = [dict(x={z: x}, y=y, y_err=.01, chosen_by=f"GF[{z}]_{tag}") for x, y, tag in probes]
        opt, controller, out = self.scan(Optimizer, cfg, [.49], warm)
        self.assertEqual(controller.samples, [])
        self.assertEqual(controller.commands, [{z: -.001}])
        self.assertEqual(out["final_y"], .512164)
        self.assertEqual(out["final_reuse_from_step"], 3)
        self.assertEqual(out["n_steps"], 6)
        self.assertEqual(opt.records[-1].chosen_by, f"SET[{z}]_reuse_step_3")
        self.assertEqual(len(opt._gf_axis_records(z)), 6)
        self.assertEqual(len(opt._gf_axis_xy(z)[0]), 6)
        # Reference least-squares Gaussian on the raw modulation scale
        # with equal 0.01 errors in this fixture.
        self.assertAlmostEqual(out["fit_mu"][0], -.00068857, places=7)

    def test_set_only_moves_before_next_axis_without_remeasuring(self):
        axes = ["Ay", "Ey", "Coup2"]
        cfg = OptimizerConfig(mode_name="linear", method="Sequential", acquisition="EI",
                              params=axes, bounds={p: (-1., 1.) for p in axes},
                              init_sigma={p: .2 for p in axes}, gf_axis_max_steps=3, n_bootstrap=0)
        opt, controller, out = self.scan(Optimizer, cfg, [.5, .2, .2, .2, .2, .2, .2])
        self.assertEqual(out["final_x"], dict.fromkeys(axes, 0.))
        self.assertEqual(len(controller.samples), 7)
        self.assertEqual([i for i, cmd in enumerate(controller.commands) if cmd == out["final_x"]],
                         [0, 3, 6, 9])
        for i, name in enumerate(axes[1:], 1):
            init = opt.records[4*i]
            self.assertEqual(init.chosen_by, f"GF[{name}]_init0")
            self.assertEqual(init.y, .5)
            self.assertEqual(init.dat["filename"], "sample-1")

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

    def test_only_reuse_if_all_coordinates_match_and_prefer_latest(self):
        cfg = OptimizerConfig(mode_name="custom", method="Sequential", acquisition="EI",
                              params=["Ay", "Ey"], bounds={p: (-1., 1.) for p in ["Ay", "Ey"]},
                              init_sigma={"Ay": .2, "Ey": .2}, n_bootstrap=0)
        warm = [dict(x={"Ay": 0., "Ey": .1}, y=y, y_err=.01,
                     chosen_by="GF[Ey]_mu", dat=dict(filename=name))
                for y, name in [(.4, "old"), (.45, "new")]]
        ctl = Recorder([.52])
        opt = Optimizer(ctl, cfg, self.root, gf_export_dir=self.root, warm_start_data=warm)
        self.assertEqual(opt._measure_at([.2, .1], "GF[Ey]_final")[0], .52)
        self.assertEqual(opt._measure_at([0., .1], "GF[Ey]_final")[0], .45)
        self.assertEqual(opt._last_dat["filename"], "new")
        self.assertEqual(ctl.samples, [{"Ay": .2, "Ey": .1}])

    def test_out_of_range_fit_warns_and_never_commands_outside_bounds(self):
        p = "Ay"
        cfg = OptimizerConfig(mode_name="linear", method="Sequential", acquisition="EI",
                              params=[p], bounds={p: (-.2, .2)}, init_sigma={p: .2},
                              gf_axis_max_steps=3, n_bootstrap=0)
        ctl = Recorder([.3, .5, .15])
        events = []
        opt = Optimizer(ctl, cfg, self.root, gf_export_dir=self.root,
                        progress_cb=lambda step, info: events.append(info), pause_hook=lambda _: False)
        out = opt.run()
        self.assertTrue(any(e.get("reason") == "gf_final_out_of_bounds" for e in events))
        self.assertGreater(out["gf_selections"][p]["target"], .2)
        self.assertEqual(ctl.commands[-1], {p: .2})
        self.assertEqual(len(ctl.samples), 3)
        self.assertTrue(all(abs(cmd[p]) <= .2 for cmd in ctl.commands))

    def test_z_gf_expands_and_records_half_steps_on_failed_fit(self):
        z = "Z scan knob"
        cfg = OptimizerConfig(mode_name="custom", method="Sequential", acquisition="EI",
                              params=[z], bounds={z: (-.003, .003)}, init_sigma={z: .0014},
                              zscan_method="GF", gf_axis_max_steps=7, n_bootstrap=0)
        opt, ctl, out = self.scan(Optimizer, cfg, [.1, .2, .2, .3, .3, .4, .4])
        points = [cmd[z] for cmd in ctl.samples]
        self.assertEqual(points, [0., .0015, -.0015, .003, -.003, .004, -.004])
        self.assertEqual(out["gf_effective_bounds"][z], (-.0055, .0055))
        self.assertEqual(out["gf_selections"][z]["source"], "best_measured_axis")
        self.assertEqual(out["final_x"], {z: .004})
        dat = Path(out["gf_scan_dat_files"][0]).read_text(encoding="utf-8")
        self.assertEqual([float(line.split(",")[2]) for line in dat.splitlines()
                          if line.startswith("Row unmasked ")], points)

    def test_z_gf_stops_forced_probes_as_soon_as_fit_recovers(self):
        z = "Z scan knob"
        cfg = OptimizerConfig(mode_name="custom", method="Sequential", acquisition="EI",
                              params=[z], bounds={z: (-.002, .002)}, init_sigma={z: .001},
                              zscan_method="GF", gf_axis_max_steps=5, n_bootstrap=0)
        opt, ctl, out = self.scan(Optimizer, cfg, [.1, .2, .2, .01, .15, .12])
        self.assertEqual(opt.records[3].chosen_by, f"GF[{z}]_force_plus2sigma")
        self.assertEqual(opt.records[4].chosen_by, f"GF[{z}]_mu")
        self.assertEqual(out["gf_effective_bounds"][z], (-.003, .003))

    def test_z_bo_grid_exhaustion_uses_best_sample(self):
        z = "Z scan knob"
        cfg = OptimizerConfig(mode_name="custom", method="Sequential", acquisition="EI",
                              params=[z], bounds={z: (-.001, .001)}, init_sigma={z: .001},
                              param_steps={z: .001}, zscan_method="BO", zscan_range=.002, gf_axis_max_steps=7,
                              n_bootstrap=0)
        opt, ctl, out = self.scan(Optimizer, cfg, [.1, .3, .2])
        self.assertEqual(out["final_x"], {z: .001})
        self.assertEqual(out["gf_selections"][z]["source"], "bo_best_measured")
        self.assertEqual(len(ctl.samples), 3)

    def test_motr_reuses_measured_target_and_resumes_without_counting_marker(self):
        p = "QK1X"
        cfg = MOTRConfig(mode_name="custom", method="Sequential", acquisition="EI",
                         params=[p], bounds={p: (-1., 1.)}, init_sigma={p: .2},
                         knob_step=.1, gf_axis_max_steps=3, n_bootstrap=0)
        opt, ctl, out = self.scan(MOTROptimizer, cfg, [.5, .2, .2])
        self.assertEqual(out["final_reuse_from_step"], 1)
        self.assertEqual(len(ctl.samples), 3)
        warm = [vars(r) for r in opt.records]
        self.root = self.root / "resume"
        _, ctl, resumed = self.scan(MOTROptimizer, cfg, [], warm)
        self.assertEqual(resumed["n_steps"], 3)
        self.assertEqual(resumed["final_reuse_from_step"], 1)
        self.assertEqual(ctl.samples, [])
        self.assertEqual(ctl.commands, [{p: 0.}])
