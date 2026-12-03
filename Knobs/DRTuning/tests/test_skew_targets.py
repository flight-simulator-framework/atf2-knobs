import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PyQt6.QtCore import QSettings
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from Knobs.DRTuning.epics import LiveBackend
from Knobs.DRTuning.gui import TuningSession
from Knobs.DRTuning.hardware import load_hardware_profile
from Knobs.DRTuning.skew_targets import COILS, operate, target


class CurrentClient:
    def __init__(self, profile):
        self.values, self.read_for_set, self.writes = {}, {}, []
        self.fail = None
        for n in COILS:
            pv = profile['actuators'][n]
            self.read_for_set[pv['set']] = pv['read']
            self.values.update({pv['set']: .313, pv['read']: .315,
                                pv['lower_limit_pv']: -12., pv['upper_limit_pv']: 12.})

    def caget(self, pv, **kwargs):
        return self.values[pv]

    def caput(self, pv, value, **kwargs):
        self.writes.append(pv)
        if self.fail == pv:
            self.fail = None
            return 0
        self.values[pv] = self.values[self.read_for_set[pv]] = value
        return 1


class SkewTargetsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'origin.json'
        profile = load_hardware_profile()
        profile['magnet_settle_s'] = 0.
        self.client = CurrentClient(profile)
        self.backend = LiveBackend(profile, self.client)
        self.backend.skews = list(reversed(self.backend.skews))
        self.goal = target('26-fixed-bump', 'protected-full_target_A')

    def run_action(self, mode, goal=None):
        return operate(self.backend, self.path, mode, self.goal if goal is None else goal, lambda: False)

    def test_step_until_arrival_and_restore_setpoints(self):
        previous = self.run_action('read')[0]
        initial = previous.copy()
        for _ in range(22):
            new, actual, origin = self.run_action('step')
            self.assertLessEqual(abs(new-previous).max(), .5+1e-12)
            self.assertTrue(np.all(abs(self.goal-new) <= abs(self.goal-previous)+1e-12))
            np.testing.assert_allclose(origin, initial)
            previous = new
        np.testing.assert_allclose(actual, self.goal)
        count = len(self.client.writes)
        self.run_action('step')
        self.assertEqual(len(self.client.writes), count)
        self.run_action('apply', target('26-evening','unprotected_target_A'))
        new, actual, origin = self.run_action('restore')
        np.testing.assert_allclose(new, initial)
        np.testing.assert_allclose(actual, initial)
        self.assertIsNone(origin)
        self.assertFalse(self.path.exists())

    def test_no_write_on_invalid_limits_or_unsettled_supply(self):
        for bad in (10.001, np.nan):
            invalid = self.goal.copy()
            invalid[2] = bad
            with self.assertRaises(ValueError):self.run_action('step', invalid)
        pv=self.backend.mapping[COILS[4]]
        self.client.values[pv['lower_limit_pv']] = .1
        with self.assertRaises(ValueError):self.run_action('apply', np.zeros(68))
        self.client.values[pv['read']] = 1.
        with self.assertRaises(ValueError):self.run_action('step', np.ones(68))
        self.assertFalse(self.client.writes)
        self.assertFalse(self.path.exists())

    def test_cancel_during_second_step_restores_pre_click_settings(self):
        previous, _, _ = self.run_action('step')
        writes_before = len(self.client.writes)
        with self.assertRaisesRegex(RuntimeError, 'キャンセル'):
            operate(self.backend, self.path, 'step', self.goal,
                    lambda: len(self.client.writes) > writes_before)
        current, _, origin = self.run_action('read')
        np.testing.assert_allclose(current, previous)
        np.testing.assert_allclose(origin, .313)

    def test_recovery_after_partial_backend_failure(self):
        self.run_action('step')
        snapshot = self.path.read_bytes()
        self.client.fail = self.backend.mapping[COILS[10]]['set']
        with self.assertRaises(RuntimeError):self.run_action('apply')
        self.assertEqual(self.path.read_bytes(), snapshot)
        new, _, _ = self.run_action('restore')
        np.testing.assert_allclose(new, .313)

    def test_three_buttons_through_normal_window(self):
        app=QApplication.instance() or QApplication([])
        window=TuningSession(self.backend, QSettings(str(self.path.with_suffix('.ini')),QSettings.Format.IniFormat))
        try:
            window.tool_actions['skew_targets'].trigger()
            panel=window.skew_targets
            panel.path=self.path
            panel.choice.setCurrentIndex(2)
            self.assertIs(window.tabs.currentWidget(), panel)
            self.assertEqual(panel.grid.rowCount(), 68)
            self.assertFalse(self.client.writes)
            for mode in ('step','apply','restore'):
                self.assertTrue(panel.actions[mode].isEnabled())
                panel.actions[mode].click()
                for _ in range(300):
                    QTest.qWait(10)
                    if window.tabs.isEnabled():break
                self.assertIsNotNone(panel.current,window.operation_status.text())
                if mode=='step':
                    self.assertAlmostEqual(abs(panel.current-.313).max(), .5)
                elif mode=='apply':
                    np.testing.assert_allclose(panel.current,self.goal)
                else:
                    np.testing.assert_allclose(panel.current,.313)
                    self.assertFalse(panel.actions[mode].isEnabled())
        finally:
            window.close()
            app.processEvents()
