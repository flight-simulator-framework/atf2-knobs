import json
import tempfile
import time
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np

from Knobs.DRCorrection.core import Cancelled
from Knobs.DRTuning import skew_validation as v
from Knobs.DRTuning.epics import LiveBackend
from Knobs.DRTuning.hardware import load_hardware_profile
from Knobs.DRTuning.tests.test_skew_targets import CurrentClient


class FastEvent(Event):
    def wait(self,timeout=None):
        return self.is_set()


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path=self.root/'skew68.json'
        self.dest=self.root/'validation.json'
        profile=load_hardware_profile()
        profile.update(magnet_settle_s=0.,skew_confirmation_s=0.)
        self.client=CurrentClient(profile)
        for set_pv,read_pv in self.client.read_for_set.items():
            self.client.values[read_pv]=self.client.values[set_pv]
        self.client.values.update({'SAD:SKEWCOR_'+f+'CALIB':-.004 for f in ('SD','SF')})
        self.b=LiveBackend(profile,self.client)
        self.anchor=np.array([self.client.values[self.b.mapping[n]['set']] for n in v.COILS])
        self.b.snapshot=lambda:dict(skews=dict(zip(v.COILS,self.b.read('skews',v.COILS))),
                                    correctors={},quadrupoles={},frequency=0.)
        self.b.ramp=None
        self.b.bump_optics_currents=lambda:{}
        self.clock=time.time()
        self.shots=0
        self.current_stage=''
        self.cancel=FastEvent()
        self.trip=False
        self.completed=[]
        self.heldout_predictions=None
        def metadata(pv):
            self.clock+=.001
            vals=self.b.read('skews',v.COILS)
            if pv==v.SINGLE:
                self.shots+=1
                if self.trip and self.current_stage=='Coupling +':
                    self.cancel.set()
                value=13.+2.*float(np.mean(vals-self.anchor))
            else:value=1.
            return dict(timestamp=self.clock,value=value)
        self.b.metadata=metadata
        self.b.raw_metadata=metadata
        def probe(service,axis,mag,*args):
            values=np.ones((2,len(self.b.bpm_names)))
            return dict(names=self.b.bpm_names,valid=np.ones(values.shape[1],bool),values=values)
        self.enterContext(patch.object(v,'refit_response',side_effect=probe))
        self.enterContext(patch.object(v,'diagnostic',side_effect=probe))
        self.enterContext(patch.object(v.TrialOrbitMonitor,'read',return_value=None))

    def run_scan(self):
        def update(stage,msg):
            self.current_stage=stage
            if stage=='Predict both signs' and msg.startswith('Complete'):
                rec=json.loads(self.dest.read_text())
                self.heldout_predictions=rec['predictions']
                self.assertNotIn('Mixed +',rec['stages'])
                np.testing.assert_allclose(self.b.read('skews',v.COILS),self.anchor,atol=.01)
            if msg.startswith('Complete'): self.completed.append(stage)
        return v.run_validation(self.b,self.path,self.dest,self.cancel,set(),(),None,.2,update)

    def test_complete_predicts_before_held_out_and_restores(self):
        result=self.run_scan()
        self.assertEqual(self.completed,list(v.STEPS))
        self.assertEqual(result['status'],'complete')
        self.assertEqual(len(result['baseline_medians_um']),3)
        for stage in ('Mixed +','Mixed −'):
            item=result['stages'][stage]
            self.assertLess(abs(self.heldout_predictions[stage]['XSR']-item['observables']['XSR']),1e-8)
            self.assertLess(item['residuals']['Vertical dispersion']['rms'],1e-8)
            self.assertEqual(len(item['shots']),10)
            self.assertEqual(len({s['time'] for s in item['shots']}),10)
        np.testing.assert_allclose(self.b.read('skews',v.COILS),self.anchor,atol=.01)
        self.assertIn('restored_at',json.loads(self.dest.read_text()))

    def test_cancel_during_probe_restores_and_preserves_partial_file(self):
        self.trip=True
        with self.assertRaises(Cancelled):
            self.run_scan()
        result=json.loads(self.dest.read_text())
        np.testing.assert_allclose(self.b.read('skews',v.COILS),self.anchor,atol=.01)
        self.assertEqual(result['status'],'interrupted')
        self.assertIn('restored_at',result)
        self.assertNotIn('predictions',result)

    def test_failed_prediction_save_prevents_mixed_probe(self):
        real_save = v.save_checkpoint
        def fail_once(path,record):
            if 'predictions' in record and record['status']=='running':
                raise OSError('Prediction archive unavailable')
            real_save(path,record)
        with patch.object(v,'save_checkpoint',side_effect=fail_once), self.assertRaises(OSError):
            self.run_scan()
        record=json.loads(self.dest.read_text())
        self.assertNotIn('Mixed +',record['stages'])
        self.assertEqual(record['status'],'interrupted')
        np.testing.assert_allclose(self.b.read('skews',v.COILS),self.anchor,atol=.001)

    def test_signed_fit_exposes_untrained_interaction_and_ignores_linear_drift(self):
        stages={}
        for i,label in enumerate(v.STEPS[:v.STEPS.index('Predict both signs')]):
            x,y=v.COORDINATES.get(label,(0,0))
            value=13.+.1*i+2*x-3*y+.2*x*x+.4*y*y
            stages[label]=dict(coordinates=(x,y),observables={'XSR':value},times={'XSR':i})
        fit,pred=v.fit_predictions(stages)
        np.testing.assert_allclose(fit['XSR']['slope'],[2,-3])
        np.testing.assert_allclose(fit['XSR']['quadratic'],[.2,.4])
        for stage in pred:
            x,y=v.COORDINATES[stage]
            actual=fit['XSR']['baseline']+2*x-3*y+.2*x*x+.4*y*y+1.6*x*y
            self.assertAlmostEqual(v.residuals(pred[stage],{'XSR':actual})['XSR']['difference'],.4)

    def test_mismatched_physical_readback_never_starts_xsr(self):
        self.client.values[self.b.mapping[v.COILS[0]]['read']]=0.
        with patch.object(v.time,'monotonic',side_effect=[0.,0.,200.]), self.assertRaises(TimeoutError):
            self.run_scan()
        self.assertEqual(self.shots,0)
        self.assertFalse(self.client.writes)

    def test_button_runs_without_manual_preview(self):
        from PyQt6.QtCore import QSettings
        from PyQt6.QtWidgets import QApplication
        from Knobs.DRTuning.gui import TuningSession
        app=QApplication.instance() or QApplication([])
        window=TuningSession(self.b,QSettings(str(self.root/'prefs.ini'),QSettings.Format.IniFormat))
        try:
            panel=window.skew_targets
            def simulate(backend,path,dest,cancel,fixed,excluded,matrix,peak,update):
                self.assertEqual(peak,.2)
                for stage in v.STEPS:
                    update(stage,'Complete · prediction vs measurement')
                return {'status':'complete'}
            with patch.object(window,'start',side_effect=lambda work,done,**kw:done(work(lambda *_:None))), patch('Knobs.DRTuning.skew_targets_gui.run_validation',side_effect=simulate) as run:
                panel.validation_button.click()
                run.assert_called_once()
            self.assertEqual(panel.diagnostic_progress.value(),len(v.STEPS))
            self.assertIn('Mixed −',panel.validation_summary.text())
        finally:
            window.close()
            app.processEvents()

    def test_basis_respects_symmetric_headroom_and_exclusions(self):
        limits=np.tile([[-1.],[1.]],(1,68))
        self.anchor[3]=1.
        basis,_=v.probe_basis(self.anchor,limits,dict(SD=-.004,SF=-.004),[v.COILS[6]],.2)
        self.assertTrue(np.all(basis[:,[3,6]]==0))
        for u in v.COORDINATES.values():
            delta=np.asarray(u)@basis
            self.assertLessEqual(np.max(abs(delta)),.200001)
            np.testing.assert_allclose(delta,np.round(delta,2),atol=1e-10)
