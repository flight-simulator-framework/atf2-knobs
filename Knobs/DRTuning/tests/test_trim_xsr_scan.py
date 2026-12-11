"""Offline verification of direct-current XSR minimization and rollback."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from Knobs.DRCorrection.core import Cancelled, CorrectionService
from Knobs.DRTuning.epics import LiveBackend
from Knobs.DRTuning.hardware import load_hardware_profile
from Knobs.DRTuning.skew_coil_scan import DEFAULT_COILS
from Knobs.DRTuning.tests.test_skew_targets import CurrentClient
from Knobs.DRTuning.trim_xsr_scan import initial_offsets, run_trim_scan


class TrimScanTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory()))
        profile=load_hardware_profile()
        profile.update(magnet_settle_s=0.,skew_confirmation_s=0.)
        self.client=CurrentClient(profile)
        self.beam=LiveBackend(profile,self.client)
        self.service=CorrectionService(self.beam)
        self.coils=DEFAULT_COILS[:2]
        self.origin=.313
        self.optimum=[.075,-.13]
        self.seen=[]
        self.hook=lambda:None
        self.enterContext(patch('Knobs.DRTuning.trim_xsr_scan.DRICT.good',return_value=1.))
        self.beam.sample_xsr=self.xsr

    def value(self,n):
        return self.client.values[self.beam.mapping[n]['set']]

    def xsr(self,cancel,count,callback):
        self.assertEqual(count,10)
        x=np.array([self.value(n) for n in self.coils])-self.origin
        self.seen.append(x)
        self.hook()
        mean=np.sqrt(100+10*np.sum((x-self.optimum)**2))
        result=dict(mean=mean,sem=.0001,count=10,update_verified=True,values=[mean]*10)
        callback(result)
        return result

    def scan(self,coils=None):
        return run_trim_scan(self.beam,self.service,self.root/'anchor.json',self.root/'scan.json',
                             coils or self.coils,.2,(),lambda *_:None,lambda *_:None,
                             lambda msg,**_:self.fail(msg))

    def test_sequential_optima_no_orbit_or_rf(self):
        with patch.object(self.beam,'orbit',side_effect=AssertionError),patch.object(self.beam,'frequency',side_effect=AssertionError):
            record=self.scan()
        for i,n in enumerate(self.coils):
            row=record['coils'][n]
            self.assertEqual(row['status'],'Optimum set')
            self.assertAlmostEqual(self.value(n),self.origin+self.optimum[i],places=6)
            np.testing.assert_allclose([p['amplitude_A'] for p in row['points'][:5]],[0,-.4,-.2,.2,.4],atol=1.e-9)
            self.assertEqual(len(row['points']),6)
        np.testing.assert_allclose(np.array(self.seen)[6:,0],self.optimum[0])
        self.assertEqual(json.loads((self.root/'scan.json').read_bytes())['status'],'Complete')

    def test_edge_extends_and_verifies_at_limit(self):
        self.optimum[0]=1.
        n=self.coils[0]
        self.client.values[self.beam.mapping[n]['upper_limit_pv']]=self.origin+.71
        row=self.scan([n])['coils'][n]
        np.testing.assert_allclose([p['amplitude_A'] for p in row['points'][5:]],[.6,.71,.71])
        self.assertAlmostEqual(self.value(n),self.origin+.71)

    def test_cancel_second_restores_only_active_trim(self):
        def cancel():
            if len(self.seen)==8:
                self.service.cancel.set()
        self.hook=cancel
        with self.assertRaises(Cancelled):self.scan()
        self.assertAlmostEqual(self.value(self.coils[0]),self.origin+self.optimum[0])
        self.assertAlmostEqual(self.value(self.coils[1]),self.origin)
        self.assertEqual(json.loads((self.root/'scan.json').read_bytes())['status'],'Interrupted')

    def test_flat_scan_returns_to_start(self):
        def flat(cancel,count,callback):
            result=dict(mean=12.,sem=.05,count=count,update_verified=True)
            callback(result)
            return result
        self.beam.sample_xsr=flat
        n=self.coils[0]
        row=self.scan([n])['coils'][n]
        self.assertEqual(row['status'],'Kept start')
        self.assertAlmostEqual(self.value(n),self.origin)

    def test_bad_verification_returns_to_start(self):
        n=self.coils[0]
        def drift(*args,**kwargs):
            result=self.xsr(*args,**kwargs)
            if len(self.seen)==6:
                result['mean']+=1.
            return result
        self.beam.sample_xsr=drift
        row=self.scan([n])['coils'][n]
        self.assertEqual(row['status'],'Kept start')
        self.assertIn('Verification',row['reason'])
        self.assertAlmostEqual(self.value(n),self.origin)

    def test_window_includes_start_at_hardware_limit(self):
        np.testing.assert_allclose(initial_offsets(.9,-1,.9,.2),[0,-.8,-.6,-.4,-.2])

    def test_navigation_and_default_controls(self):
        from PyQt6.QtWidgets import QApplication
        from Knobs.DRTuning.gui import TuningSession
        app=QApplication.instance() or QApplication([])
        window=TuningSession(self.beam)
        try:
            panel=window.trim_xsr
            self.assertEqual(window.navigation_items[window.tabs.indexOf(panel)].text(0),'SD/SF TRIM scan')
            window.open_tool('trim_xsr')
            self.assertIs(window.tabs.currentWidget(),panel)
            self.assertEqual(panel.selected(),list(DEFAULT_COILS))
            self.assertAlmostEqual(panel.step.value(),.2)
            n=self.coils[0]
            panel.select([n])
            window.skew_targets.path=self.root/'anchor.json'
            with patch('Knobs.DRTuning.trim_xsr_gui.DRTUNING_DIRECTORY',self.root/'data'), \
                 patch('Knobs.DRTuning.trim_xsr_gui.OP_TEMPFILES_DIRECTORY',self.root/'plots'), \
                 patch.object(window,'start',side_effect=lambda work,done,**kw:done(work(lambda *_:None))):
                panel.start_button.click()
            self.assertEqual(panel.grid.item(0,1).text(),'Optimum set')
            self.assertTrue(panel.last_file.is_file())
            self.assertEqual(len(list((self.root/'plots').glob('*.png'))),1)
            self.assertEqual(len(list((self.root/'plots').glob('*.json'))),0)
            panel.select([])
            self.assertFalse(panel.start_button.isEnabled())
        finally:
            window.close()
            app.processEvents()
