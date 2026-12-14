"""No EPICS connection. Simulate calibrated cross-plane response through the live PV mapping."""
import json
from itertools import count
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication

from Knobs.DRCorrection.backends import MagnetReadbackError
from Knobs.DRCorrection.core import CorrectionService, Cancelled
from Knobs.DRTuning import sf_cross as sf
from Knobs.DRTuning import skew_coil_scan as coils
from Knobs.DRTuning.epics import LiveBackend
from Knobs.DRTuning.hardware import load_hardware_profile
from Knobs.DRTuning.tests.test_skew_targets import CurrentClient


class CrossTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root/"result.json"
        profile = load_hardware_profile()
        profile.update(magnet_settle_s=0., skew_confirmation_s=0.)
        self.client = CurrentClient(profile)
        self.b = LiveBackend(profile, self.client)
        self.s = CorrectionService(self.b)
        for n in sf.STEERERS:
            m = self.b.mapping[n]
            self.client.read_for_set[m["set"]] = m["read"]
            self.client.values.update({m["read"]: .3, m["set"]: .3,
                m["lower_limit_pv"]: -5., m["upper_limit_pv"]: 5.})
        self.enterContext(patch.object(sf.DRICT, "good", return_value={"value": .4}))
        self.enterContext(patch.object(sf, "BumpOptions", return_value=sf.BumpOptions(settle_s=0)))
        self.b.bpm_names = list(reversed(self.b.bpm_names))
        self.b.orbit_samples = self.samples
        self.model = json.loads(sf.REFERENCE.read_text())
        self.scale = [-.25, 1., .15, 0.]
        self.ticks = 0
        self.fail = None
        self.freeze = None

    def current(self, n):
        return self.client.values[self.b.mapping[n]["set"]]

    def samples(self, count, cancel, interval):
        bpm = self.b.bpm_names
        mover, = [n for n in sf.STEERERS if abs(self.current(n)-.3) > .001]
        index = sf.STEERERS.index(mover)
        delta = self.current(mover)-.3
        cross = np.array(self.model["baseline_mm_per_A"][index])
        for n, gain in zip(sf.TRIMS, self.scale):
            cross += gain*(self.current(n)-.313)*np.array(self.model["sf_gradient_mm_per_A2"][n][index])
        ref = dict(zip(self.model["bpms"], cross))
        xy = np.ones((2,len(bpm)))*delta
        xy[int(mover.startswith("ZH"))] = np.array([ref.get(n, 0.) for n in bpm])*delta
        for j in range(count):
            self.ticks += 1
            if self.fail:
                self.fail()
            x,y = xy + (j-4.5)*.000002
            if self.freeze:
                x[bpm.index(self.freeze)] = y[bpm.index(self.freeze)] = 0
            yield dict(names=bpm, x=x, y=y, tmit=np.ones(len(bpm)), position_unit="mm",
                       timestamps={"BPM":self.ticks}, freshness_verified=True)

    def scan(self, fixed=(), excluded=()):
        return sf.run_cross(self.b, self.s, self.root/"start.json", self.path, 1., fixed, excluded,
                            lambda *_: None, lambda *_: None)

    def restored(self):
        for n in sf.STEERERS:
            self.assertAlmostEqual(self.current(n), .3)
        for n in sf.TRIMS:
            self.assertAlmostEqual(self.current(n), .313)

    def test_sequence_signed_scale_noise_and_mapping(self):
        self.freeze = "MB4R"
        self.scan(excluded=["MB3R"])
        self.restored()
        d = json.loads(self.path.read_text())
        self.assertEqual(d["completed_pairs"], 72)
        self.assertEqual(self.ticks, 1440)
        b = d["blocks"]
        self.assertEqual(len(b[sf.BASE]["result"]["bpms"]),74)
        for n, factor in zip(sf.TRIMS, self.scale):
            self.assertEqual([q["sign"] for q in b[n]["stages"]], list(sf.SIGNS))
            r = b[n]["result"]
            self.assertNotIn("MB3R", r["bpms"])
            self.assertNotIn("MB4R", r["bpms"])
            self.assertAlmostEqual(r["scale"],factor,places=7)
            if factor:
                self.assertAlmostEqual(r["effective_sad_K1L_per_A"],factor*.004)
                self.assertGreater(r["snr"],2)
            else:
                self.assertEqual(r["status"],"Low S/N")
                self.assertIsNone(r["effective_sad_K1L_per_A"])
        self.assertEqual(b[sf.TRIMS[0]]["result"]["status"],"Reversed")
        self.assertAlmostEqual(b[sf.BASE]["result"]["scale"],1.)
        touched = {self.b.mapping[n]["set"] for n in (*sf.STEERERS, *sf.TRIMS)}
        self.assertEqual(set(self.client.writes), touched)

    def test_cancel_in_second_level_restores_both(self):
        def cancel():
            if self.ticks == 245:
                self.s.cancel.set()
        self.fail = cancel
        with self.assertRaises(Cancelled):
            self.scan()
        self.restored()
        d = json.loads(self.path.read_text())
        self.assertEqual(d["status"],"Interrupted")
        self.assertIn("result",d["blocks"][sf.BASE])
        self.assertEqual(d["completed_pairs"],12)

    def test_slow_trim_still_settles_after_old_deadline(self):
        supply = coils._ScanSupply(self.b, ["unused"], 0, sf.TRIMS[0], [.313], 1., .02, None)
        with patch.object(coils, "time") as clock, patch.object(self.b, "read",
                side_effect=[TimeoutError("slow PV"), [.313], [1.313]]):
            clock.monotonic.side_effect = [0., 11., 25.]
            self.assertAlmostEqual(supply.settle(1.313, self.s.cancel), 1.313)

    def test_trim_timeout_mid_pair_restores_and_skips_partial_block(self):
        initial = self.b.read
        first, second = sf.TRIMS[:2]

        def lag(kind, names):
            if kind == "skews" and names == [first] and self.ticks >= 190:
                return np.array([.313])
            return initial(kind, names)

        with patch.object(coils, "time") as clock, patch.object(self.b, "read", lag):
            clock.monotonic.side_effect = count(0., 31.)
            self.scan(fixed=sf.TRIMS[2:])
        self.restored()
        data = json.loads(self.path.read_text())
        self.assertEqual(data["status"], "Complete")
        block = data["blocks"][first]
        self.assertIn("30 s", block["skipped"])
        self.assertNotIn("result", block)
        self.assertTrue(block["stages"][0]["pairs"][sf.STEERERS[1]]["restored"])
        self.assertIn("restored_read_A", block["stages"][0])
        self.assertIn("result", data["blocks"][second])
        self.assertEqual(data["skipped_pairs"], 15)
        self.assertEqual(data["completed_pairs"], 25)

    def test_trim_restore_timeout_still_stops(self):
        initial = self.b.read
        first, second = sf.TRIMS[:2]

        def stuck(kind, names):
            if kind == "skews" and names == [first] and self.ticks >= 240:
                return np.array([1.313])
            return initial(kind, names)

        with patch.object(coils, "time") as clock, patch.object(self.b, "read", stuck):
            clock.monotonic.side_effect = count(0., 31.)
            with self.assertRaisesRegex(RuntimeError, "Trim restoration unconfirmed"):
                self.scan()
        data = json.loads(self.path.read_text())
        self.assertEqual(data["status"], "Restore failed")
        self.assertTrue(data["restore_errors"])
        self.assertFalse(data["blocks"][second]["stages"])

    def test_exhausted_trim_resends_restore_then_continue(self):
        first, second = sf.TRIMS[:2]
        write = self.b.write_skew_setpoints

        def fail_after_write(names, values, **kwargs):
            write(names, values, **kwargs)
            if names == [first] and values[0] > .32:
                raise MagnetReadbackError(names, "did not settle after 5 resends")

        with patch.object(self.b, "write_skew_setpoints", fail_after_write):
            data = self.scan(fixed=sf.TRIMS[2:])
        self.restored()
        self.assertIn("5 resends", data["blocks"][first]["skipped"])
        self.assertIn("result", data["blocks"][second])

    def test_non_trim_timeout_does_not_skip(self):
        orbit = sf.CouplingService.orbit

        def timeout(probe, *args, **kwargs):
            if self.ticks >= 170:
                raise TimeoutError("BPM unavailable")
            return orbit(probe, *args, **kwargs)
        with patch.object(sf.CouplingService, "orbit", timeout):
            with self.assertRaisesRegex(TimeoutError, "BPM unavailable"):
                self.scan()
        self.restored()
        data = json.loads(self.path.read_text())
        self.assertEqual(data["status"], "Interrupted")
        self.assertNotIn("skipped", data["blocks"][sf.TRIMS[0]])

    def test_restore_failure_reported_and_sf_restored(self):
        original = self.b.restore_probe
        def fail(*args):
            if self.ticks == 180:
                raise RuntimeError("corrector offline")
            return original(*args)
        self.b.restore_probe = fail
        with self.assertRaisesRegex(RuntimeError, "corrector offline"):
            self.scan()
        self.assertAlmostEqual(self.current(sf.TRIMS[0]),.313)
        self.assertEqual(json.loads(self.path.read_text())["status"], "Restore failed")

    def test_unavailable_corrector_no_writes(self):
        with self.assertRaisesRegex(ValueError, "fixed"):
            self.scan(fixed=["ZH12R"])
        self.assertFalse(self.client.writes)
        self.client.values[self.b.mapping["ZH37R"]["upper_limit_pv"]] = .32
        with self.assertRaisesRegex(ValueError, "margin"):
            self.scan()
        self.assertFalse(self.client.writes)

    def test_fixed_trim_clipped_span_and_pause_at_restored_point(self):
        self.client.values[self.b.mapping["SF1R.6"]["upper_limit_pv"]] = .523
        def pause():
            if self.ticks == 163:
                self.s.pause_requested.set()
        self.fail = pause
        pauses = []
        def check(_):
            self.restored()
            pauses.append(True)
        self.s.on_manual_pause = check
        d = self.scan(fixed=sf.TRIMS[1:])
        self.assertEqual(pauses,[True])
        self.assertAlmostEqual(d["blocks"]["SF1R.6"]["step_A"], .21)
        self.assertAlmostEqual(d["blocks"]["SF1R.6"]["result"]["scale"], -.25)
        self.assertIn("skipped",d["blocks"]["SF1R.15"])
        self.assertEqual(self.ticks,480)

    def test_repeat_noise_rejects_inconsistent_patterns(self):
        data = np.array([[2.,3.],[-2.,-3.]])
        r = sf.compare(data,np.array([2.,3.]),np.zeros_like(data),np.array([True,True]))
        self.assertEqual(r["status"],"Low S/N")
        self.assertGreater(r["repeat_noise_um"],2)

    def test_gui_wiring_and_model_plot(self):
        from Knobs.DRTuning.gui import TuningSession
        from Knobs.DRTuning import sf_cross_gui
        app = QApplication.instance() or QApplication([])
        self.b.bpm_names.reverse()
        window = TuningSession(self.b, QSettings(str(self.root/"ui.ini"),QSettings.Format.IniFormat))
        self.addCleanup(window.close)
        panel = window.skew_targets.sf_cross
        window.skew_targets.path = self.root/"start.json"
        def synchronous(work,done,**kwargs):
            self.assertTrue(kwargs["pausable"])
            done(work(lambda *_:None))
        with patch.object(window,"start",synchronous), patch.object(sf_cross_gui,"DRTUNING_DIRECTORY",self.root):
            panel.start()
        app.processEvents()
        self.assertIn("4/4",panel.file.text())
        self.assertIn("ZH",panel.summary.text())
        self.assertEqual(len(panel.plot.figure.axes),4)
        panel.show_plot(0)
        self.assertEqual(len(panel.plot.figure.axes),1)
        self.assertEqual(panel.grid.item(4,10).text(),"Reversed")
        self.restored()

