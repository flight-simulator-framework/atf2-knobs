import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from importlib.util import find_spec
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication

from Knobs.DRTuning.emittance_agent import COILS, live_snapshot, recommend, reference
from Knobs.DRTuning.epics import LiveBackend
from Knobs.DRTuning.gui import TuningSession
from Knobs.DRTuning.hardware import load_hardware_profile
from Knobs.DRTuning.tests.test_qm_main import MainFixture


class AgentTests(unittest.TestCase):
    def test_reference_and_shifted_decisions(self):
        shot = recommend()
        self.assertEqual(shot['rows'][0]['delta'], [.5, -.5])
        np.testing.assert_allclose(shot['rows'][0]['absolute'], [[11.41444064,6.96407586],[5.72582581,5.29395499]])
        shifted = recommend((1, -1), step=.375)
        self.assertTrue(all(r['worst']>0 for r in shifted['rows']))
        self.assertTrue(all(r['delta'][0]<=0<=r['delta'][1] for r in shifted['rows']))
        with self.assertRaisesRegex(ValueError,'within'):
            recommend((1.01,0))

    def test_read_only_calibration_and_current_limits(self):
        class Control:
            identity = 'epics:test'
            skews = COILS
            def get(self, pv):
                return {'SAD:SKEWCOR_SFCALIB':-.0025,'SAD:SKEWCOR_SDCALIB':-.001}[pv]
            def read(self, kind, names):
                return list(reference()['reference_current_A'].values())
            def limits(self, kind, names):
                return [-8.6,-3.],[-8.,-1.5]
        snap = live_snapshot(Control())
        out = recommend(snap['center'], snapshot=snap)
        self.assertEqual(out['center'], [0,0])
        self.assertTrue(all(r['delta'][0]<=0 for r in out['rows']))
        tested = next(r for r in out['rows'] if r['delta']==[0,-.5])
        self.assertEqual(tested['delta_A'],[0,.5])

    @unittest.skipUnless(find_spec('at'), 'accelerator-toolbox optional')
    def test_direct_equilibrium_matches_packaged_grid(self):
        calc = recommend(engine='tracking')
        cached = recommend()
        self.assertEqual(calc['rows'][0]['delta'], cached['rows'][0]['delta'])
        np.testing.assert_allclose(calc['baseline'],cached['baseline'],rtol=1e-7)
        for a,b in zip(calc['rows'],cached['rows']):
            self.assertEqual(a['delta'],b['delta'])
            np.testing.assert_allclose(a['absolute'], b['absolute'], rtol=1e-7)

    def test_gui_via_session_navigation(self):
        from PyQt6.QtTest import QTest
        app=QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            window=TuningSession(MainFixture(),QSettings(str(Path(tmp)/'prefs.ini'),QSettings.Format.IniFormat))
            try:
                window.tool_actions['emittance_agent'].trigger()
                page = window.emittance_agent
                self.assertIs(window.tabs.currentWidget(),page)
                page.run.click()
                for _ in range(200):
                    QTest.qWait(10)
                    if page.data and window.tabs.isEnabled():break
                self.assertIsNotNone(page.data)
                self.assertEqual(page.table.rowCount(),8)
                self.assertIn('28/67',page.next_action.text())
                self.assertIn('Compare + and −', page.next_action.text())
                page.step.setValue(.25)
                self.assertIsNone(page.data)
                self.assertEqual(page.table.rowCount(),0)
            finally:
                window.close()
                app.processEvents()

    def test_machine_gui_uses_only_skew_reads_and_lists_feasible_probe_direction(self):
        from PyQt6.QtTest import QTest

        app = QApplication.instance() or QApplication([])
        values = {'SAD:SKEWCOR_SFCALIB': -.0025, 'SAD:SKEWCOR_SDCALIB': -.001}
        profile = load_hardware_profile()
        for name, (lower, upper) in zip(COILS, [(-9., -8.4), (-3., -1.5)], strict=True):
            supply = profile['actuators'][name]
            values[supply['read']] = reference()['reference_current_A'][name]
            values[supply['lower_limit_pv']] = lower
            values[supply['upper_limit_pv']] = upper
        client = Mock(spec=['caget', 'caput'])
        client.caget.side_effect = lambda pv, **_: values[pv]
        backend = LiveBackend(profile, client)
        backend.monitor_klystrons = True
        with TemporaryDirectory() as tmp, patch('Knobs.DRTuning.power_pause.PowerPause') as guard:
            window = TuningSession(backend, QSettings(str(Path(tmp)/'prefs.ini'), QSettings.Format.IniFormat))
            try:
                window.tool_actions['emittance_agent'].trigger()
                page = window.emittance_agent
                page.machine.setChecked(True)
                page.run.click()
                for _ in range(200):
                    QTest.qWait(10)
                    if window.tabs.isEnabled():
                        break
                self.assertIsNotNone(page.data)
                self.assertEqual(page.table.rowCount(), 5)
                self.assertIn('SF1R.24 +0.500', page.next_action.text())
                self.assertIn('with repeated baseline measurements', page.next_action.text())
                self.assertEqual({call.args[0] for call in client.caget.call_args_list}, set(values))
                client.caput.assert_not_called()
                guard.assert_not_called()
            finally:
                window.close()
                app.processEvents()
