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
from Knobs.DRTuning.skew_coil_scan import DEFAULT_COILS, TrimReadbackError, _ScanSupply
from Knobs.DRTuning.tests.test_skew_targets import CurrentClient
from Knobs.DRTuning.trim_xsr_scan import initial_offsets, run_trim_scan, xsr_drift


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

    def test_sd_readback_timeout_skips_just_one_and_continues(self):
        self.coils = ('SD1R.6', 'SF1R.23')
        first, second = self.coils
        settle = _ScanSupply.settle

        def stuck(supply, target, stop):
            if supply.name == first and target != supply.base:
                raise TrimReadbackError('slow SD')
            return settle(supply, target, stop)

        with patch.object(_ScanSupply, 'settle', stuck):
            data = self.scan()
        self.assertEqual(data['coils'][first]['status'], 'Skipped')
        self.assertEqual(data['coils'][first]['reason'], 'slow SD')
        self.assertAlmostEqual(self.value(first), self.origin)
        self.assertEqual(data['coils'][second]['status'], 'Optimum set')

    def test_edge_extends_and_verifies_at_limit(self):
        self.optimum[0]=1.
        n=self.coils[0]
        self.client.values[self.beam.mapping[n]['upper_limit_pv']]=self.origin+.71
        row=self.scan([n])['coils'][n]
        np.testing.assert_allclose([p['amplitude_A'] for p in row['points'][5:]],[.6,.71,.71])
        self.assertAlmostEqual(self.value(n),self.origin+.71)
        self.assertEqual(row['points'][-1]['approach_direction'],'up')
        self.assertEqual(row['points'][-1]['repeat']['previous_point_index'],6)

    def test_return_uses_same_side_and_logs_signed_difference(self):
        n=self.coils[0]
        self.optimum[0]=.2
        def verify(*args,**kwargs):
            result=self.xsr(*args,**kwargs)
            if len(self.seen)==6:
                result['mean']-=.002
                result['values']=[result['mean']]*10
            return result
        self.beam.sample_xsr=verify
        with patch.object(self.client,'caput',wraps=self.client.caput) as writes:
            self.scan([n])
        row=json.loads((self.root/'scan.json').read_bytes())['coils'][n]
        first,final=row['points'][3],row['points'][-1]
        self.assertAlmostEqual(writes.call_args_list[-2].args[1],first['approach_from_A'])
        self.assertAlmostEqual(writes.call_args_list[-1].args[1],first['command_A'])
        self.assertEqual(final['approach_direction'],'up')
        diff=final['repeat']
        self.assertEqual(diff['previous_point_index'],3)
        self.assertEqual(diff['previous_direction'],'up')
        self.assertAlmostEqual(diff['delta_xsr_um'],-.002)
        self.assertAlmostEqual(diff['delta_read_A'],0.)
        self.assertAlmostEqual(diff['combined_sem_um'],np.sqrt(2)*.0001)

    def test_lower_edge_reapproached_from_above_without_crossing_limit(self):
        n=self.coils[0]
        self.optimum[0]=-1.
        lo=self.origin-.4
        self.client.values[self.beam.mapping[n]['lower_limit_pv']]=lo
        with patch.object(self.client,'caput',wraps=self.client.caput) as writes:
            row=self.scan([n])['coils'][n]
        commands=[call.args[1] for call in writes.call_args_list]
        self.assertGreaterEqual(min(commands),lo)
        self.assertGreater(commands[-2],commands[-1])
        self.assertAlmostEqual(commands[-1],lo)
        self.assertEqual(row['points'][-1]['repeat']['previous_direction'],'down')
        self.assertEqual(row['points'][-1]['approach_direction'],'down')

    def test_interpolated_optimum_approached_from_below_is_not_a_repeat(self):
        n=self.coils[0]
        row=self.scan([n])['coils'][n]
        final=row['points'][-1]
        self.assertEqual(final['approach_direction'],'up')
        self.assertNotIn('repeat',final)
        self.assertLess(row['verification_delta_from_start_um'],0.)

    def drifting_batches(self,indices):
        def acquire(*args,**kwargs):
            result=self.xsr(*args,**kwargs)
            if len(self.seen) in indices:
                result['values']=[8.3]*3+[8.2]*4+[8.1]*3
                result['mean']=8.2
            return result
        self.beam.sample_xsr=acquire

    def test_drift_retries_at_fixed_current_and_excludes_bad_batches(self):
        self.drifting_batches({1,3,4,9})
        n=self.coils[0]
        row=self.scan([n])['coils'][n]
        self.assertEqual(row['status'],'Optimum set')
        self.assertEqual([p['extra_batches'] for p in row['points']],[1,2,0,0,0,1])
        self.assertEqual(row['fit']['point_count'],5)
        self.assertEqual([p['point_index'] for p in row['drift_batches']],[0,1,1,5])
        self.assertAlmostEqual(row['drift_batches'][0]['drift_um'],-.2)
        self.assertAlmostEqual(row['points'][0]['vs_previous_batch']['delta_xsr_um'],
                               row['points'][0]['xsr']['mean']-8.2)
        self.assertEqual(len(self.seen),10)
        np.testing.assert_allclose(np.array(self.seen)[:5,0],[0.,0.,-.4,-.4,-.4])
        np.testing.assert_allclose(self.seen[-1],self.seen[-2])
        self.assertAlmostEqual(self.value(n),self.origin+self.optimum[0])

    def test_persistent_drift_restores_only_that_supply_and_continues(self):
        self.drifting_batches({6,7,8})
        first,second=self.coils
        rows=self.scan()['coils']
        self.assertEqual(len(rows[first]['drift_batches']),3)
        self.assertEqual(rows[first]['status'],'Kept start')
        self.assertIn('drift',rows[first]['reason'])
        self.assertAlmostEqual(self.value(first),self.origin)
        self.assertEqual(rows[second]['status'],'Optimum set')

    def test_pause_during_drift_retry_resumes_after_restoring_start(self):
        n=self.coils[0]
        self.drifting_batches({2})
        def request_pause():
            if len(self.seen)==2:self.service.pause_requested.set()
        self.hook=request_pause
        pauses=[]
        def paused(_):
            pauses.append(self.value(n))
            saved=json.loads((self.root/'scan.json').read_bytes())['coils'][n]
            self.assertEqual(len(saved['points']),1)
            self.assertEqual(len(saved['drift_batches']),1)
        self.service.on_manual_pause=paused
        row=self.scan([n])['coils'][n]
        np.testing.assert_allclose(pauses,[self.origin])
        np.testing.assert_allclose(self.seen[1],self.seen[2])
        self.assertEqual(row['status'],'Optimum set')

    def test_cancel_while_setting_verification_approach_restores_start(self):
        n=self.coils[0]
        put=self.client.caput
        def cancel_on_approach(pv,value,**kwargs):
            result=put(pv,value,**kwargs)
            if len(self.seen)==5:self.service.cancel.set()
            return result
        with patch.object(self.client,'caput',side_effect=cancel_on_approach):
            with self.assertRaises(Cancelled):self.scan([n])
        self.assertEqual(len(self.seen),5)
        self.assertAlmostEqual(self.value(n),self.origin)
        row=json.loads((self.root/'scan.json').read_bytes())['coils'][n]
        self.assertEqual(row['status'],'Start restored')

    def test_only_strict_improvements_can_be_kept(self):
        n=self.coils[0]
        for delta in (0.,.005,-.00001):
            with self.subTest(delta=delta):
                self.seen.clear()
                def verify(*args,**kwargs):
                    result=self.xsr(*args,**kwargs)
                    if len(self.seen)==1:
                        self.initial=result['mean']
                    if len(self.seen)==6:
                        result.update(mean=self.initial+delta,values=[self.initial+delta]*10,sem=.1)
                    return result
                self.beam.sample_xsr=verify
                row=self.scan([n])['coils'][n]
                self.assertEqual(row['status'],'Optimum set' if delta<0 else 'Kept start')
                self.assertAlmostEqual(row['verification_delta_from_start_um'],delta)
                self.assertAlmostEqual(self.value(n),self.origin+(self.optimum[0] if delta<0 else 0))

    def test_real_drift_and_incomplete_batch(self):
        data=dict(count=10,mean=7.871,sem=.0362,update_verified=True,
                  values=[7.96,7.92,7.93,7.93,7.94,7.93,7.94,7.80,7.75,7.61])
        self.assertAlmostEqual(xsr_drift(data),-.21666666667)
        with self.assertRaises(ValueError):
            xsr_drift(dict(data,values=data['values'][:-1]))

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
            result=dict(mean=12.,sem=.05,count=count,update_verified=True,values=[12.]*count)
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
