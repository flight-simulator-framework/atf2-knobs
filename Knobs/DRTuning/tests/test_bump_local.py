"""Linear closed-orbit and UI regression tests for local sextupole suppression."""
import threading
import unittest
from unittest.mock import patch

import numpy as np
from PyQt6.QtWidgets import QApplication

from Knobs.DRCorrection.core import Options
from Knobs.DRTuning.bump_local import distances, helper_count, optics, response_at
from Knobs.DRTuning.bump_maps import BumpGeometryUnavailable
from Knobs.DRTuning.bump_presets import bump_targets, preset_geometry
from Knobs.DRTuning.coupling import BumpOptions, CouplingService
from Knobs.DRTuning.gui import TuningSession
from Knobs.DRTuning.tests.test_bump_presets import PresetBackend


class LocalBackend(PresetBackend):
    def __init__(self):
        super().__init__('SD1R.22')
        bpms = list(optics()['bpms'])
        magnets = list(optics()['actuators'])
        rows = np.array([self.bpm_names.index(b) for b in bpms])
        cols = [list(self.currents).index(n) for n in magnets if n in self.currents]
        self.response[np.ix_(np.r_[rows, rows+len(self.bpm_names)], cols)] = response_at(
            bpms, [n for n in magnets if n in self.currents])


class LocalTests(unittest.TestCase):
    def setUp(self):
        self.beam = LocalBackend()
        self.opt = BumpOptions(localize=True, settle_s=0.)

    def geometry(self, target='SD1R.22', **kw):
        return preset_geometry(self.beam, target, self.beam.valid, self.opt, Options(**kw))

    def test_all_targets_bracketed_with_no_intervening_kicks(self):
        for target in bump_targets():
            with self.subTest(target=target):
                g = preset_geometry(self.beam, target, self.beam.valid, self.opt, Options(), manual=True)
                d = distances(target)
                lo, hi = map(d.get, g['internal_bpms'])
                self.assertLess(lo, 0)
                self.assertGreater(hi, 0)
                self.assertFalse(any(lo < d[n] < hi for n in g['actuators']))
                self.assertLessEqual(helper_count(g), 2)
                self.assertFalse(set(g['outside_indices']) & set(g['internal_indices']))

    def test_missing_nearby_channel_and_fixed_or_saturated_auxiliary(self):
        g = self.geometry(excluded_bpms=('MB57R',), fixed_actuators=('ZV28R',))
        self.assertEqual(g['internal_bpms'], ['MB56R','MB58R'])
        self.assertNotIn('ZV28R', g['actuators'])
        self.assertNotIn('ZV29R', g['actuators'])
        self.assertNotIn('MB57R', g['local_shape']['bpms'])
        self.beam.currents['ZV28R'] = self.beam.limits('correctors',['ZV28R'])[1][0]
        self.assertNotIn('ZV28R', self.geometry()['actuators'])
        with self.assertRaises(BumpGeometryUnavailable):
            self.geometry(excluded_bpms=('MB57R','MB58R','MB59R'))

    def test_calibration_closes_and_logs_estimates(self):
        svc = CouplingService(self.beam, threading.Event())
        before = self.beam.snapshot()
        g = svc.calibrate_target('SD1R.22', self.opt)
        self.assertEqual(g['internal_bpms'], ['MB56R','MB57R'])
        self.assertEqual(g['selection']['shape_helpers'], ['ZV28R','ZV29R'])
        self.assertEqual(self.beam.snapshot(), before)
        for check in g['calibration_checks']:
            h = check['amplitude_mm']
            np.testing.assert_allclose(check['state'], [0,0,h,0], atol=1.e-6)
            self.assertLess(check['outside_max_mm'], .002)
            self.assertLess(abs(check['other_sextupoles_y_mm']['SD1R.21']), abs(h))
            self.assertAlmostEqual(check['other_sextupoles_y_mm']['SF1R.22'], h, places=4)
            self.assertIn('MB55R',check['internal_error_xy_mm'])
            self.assertIn('SF1R.22',check['estimate_bpm_pairs'])
            np.testing.assert_allclose(list(check['internal_error_xy_mm'].values()), 0, atol=1.e-7)

    def test_direct_manual_reuses_matrix_and_restores(self):
        svc = CouplingService(self.beam, threading.Event())
        before = self.beam.snapshot()
        columns = {n: dict(response_mm_per_A=self.beam.response[:,i], readback=dict(magnet=n))
                   for i,n in enumerate(self.beam.currents)}
        svc.response_matrix = dict(columns=columns, measured_unix_s=1)
        svc.matrix_on_current_beam = True
        g = svc.prepare_manual_target('SF1R.30', .05, self.opt, Options(), lambda *_:None, lambda *_:None)
        self.assertEqual(g['shared_columns'], g['actuators'])
        self.assertEqual(self.beam.commands, [])
        state = {}
        obs = svc.set_manual_bump(g,state,.05,lambda *_:None)
        self.assertTrue(obs['closed'])
        self.assertIn('SD1R.29', obs['other_sextupoles_y_mm'])
        svc.restore_manual_bump(g,state)
        self.assertEqual(self.beam.snapshot(),before)

    def test_gui_selects_preview_and_locks_during_manual_step(self):
        app = QApplication.instance() or QApplication([])
        window = TuningSession(self.beam)
        p = window.coupling_panel
        try:
            p.target.setCurrentText('SD1R.22')
            self.assertFalse(p.options().localize)
            p.localize.setChecked(True)
            self.assertTrue(p.options().localize)
            self.assertIn('MB56R, MB57R',p.preset_status.text())
            p.settle.setValue(0.)
            with patch.object(window,'start',side_effect=lambda work,done,**kw:done(work(lambda *_:None))), \
                 patch.object(p,'after_worker',side_effect=lambda work:work()), \
                 patch.object(window,'error', side_effect=AssertionError):
                p.plus_button.click()
                self.assertFalse(p.localize.isEnabled())
                self.assertIn('Largest other',p.closure_status.text())
                self.assertTrue(any('SD/SF' in line.get_label() for line in p.plot.figure.axes[0].lines))
                p.manual_reset.click()
                self.assertTrue(p.localize.isEnabled())
        finally:
            window.close()
            app.processEvents()
