"""Offline trial with two overlapping bump correctors and two signed cross responses."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import numpy as np

from Knobs.DRCorrection.core import Options
from Knobs.DRTuning.coupling import BumpOptions, CouplingService
from Knobs.DRTuning.bump_cross import measure_cross, restore_half, solve_cross
from Knobs.DRTuning.tests.test_bump_dispersion import BumpFixture


class CrossBeam(BumpFixture):
    def vector(self):
        v,w=self.currents['V0'],self.currents['V1']
        h,k=self.currents['H0'],self.currents['H1']
        x=np.arange(1.,9.)*h+np.arange(8.,0.,-1)*k
        y=np.array([v,w,0.,0.,0.,0.,0.,0.])
        y += h*(v+.08)*np.arange(1.,9.) + k*(w-.12)*np.arange(8.,0.,-1)
        return np.r_[x,y]


class CrossTrialTests(unittest.TestCase):
    def setUp(self):
        self.beam=CrossBeam()
        self.service=CouplingService(self.beam,threading.Event())
        self.opt=BumpOptions(settle_s=0.)
        self.directory=tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path=Path(self.directory.name)/'trial.json'
        self.calls=0
        self.service.response_matrix={'fixture':True}
        self.service.prepare_manual_target=self.geometry

    def geometry(self,target,*_):
        i=['A','B'].index(target)
        outside=np.arange(4,8)
        rec=np.zeros((4,16))
        rec[2,8+i]=1
        return dict(target=target,baseline=self.beam.snapshot(),bpm_names=self.beam.bpm_names,
                    actuators=[f'V{i}','V2'],centers=np.zeros(2),limits=[[-1.,-1.],[1.,1.]],
                    internal_indices=[i],outside_indices=outside,outside_rows=np.r_[outside,outside+8],
                    reference_orbit_mm=np.zeros(16),response=np.zeros((16,2)),knob_A_per_mm=np.array([1.,1.]),
                    reconstruction=rec)

    def trial(self):
        with patch.object(self.beam,'set_frequency',side_effect=AssertionError('RF must stay fixed')):
            return measure_cross(self.service,['A','B'],['H0','H1'],self.opt,Options(),
                                 self.path,lambda *_:None,lambda *_:None)

    def test_joint_fit_overlap_half_metric_and_restore(self):
        initial=self.beam.snapshot()
        d=self.trial()
        np.testing.assert_allclose(d['solution']['full_mm'],[-.08,.12],atol=1.e-6)
        np.testing.assert_allclose(d['comparison']['half'],.5*d['comparison']['baseline'],atol=1.e-6)
        self.assertAlmostEqual(self.beam.currents['V2'],.02,places=6)
        self.assertEqual(d['status'],'half held')
        self.assertEqual(json.loads(self.path.read_text())['half_xsr']['count'],10)
        self.beam.offset+=10
        with self.assertRaisesRegex(ValueError,'settings changed'):restore_half(self.beam,d)
        self.beam.offset-=10
        restore_half(self.beam,d)
        self.assertEqual(self.beam.snapshot(),initial)

    def test_failure_during_half_xsr_restores_all_currents(self):
        initial=self.beam.snapshot()
        original=self.beam.sample_xsr
        def xsr(*args,**kw):
            self.calls+=1
            if self.calls==2:raise TimeoutError('XSR stalled')
            return original(*args,**kw)
        with patch.object(self.beam,'sample_xsr',xsr),self.assertRaisesRegex(TimeoutError,'XSR stalled'):
            self.trial()
        self.assertEqual(self.beam.snapshot(),initial)
        self.assertEqual(json.loads(self.path.read_text())['status'],'baseline restored')

    def test_duplicate_steerers_rejected_before_writes(self):
        with self.assertRaisesRegex(ValueError,'distinct'):
            measure_cross(self.service,['A'],['H0','H0'],self.opt,Options(),self.path,print,print)
        self.assertFalse(self.beam.commands)

    def test_joint_current_budget_and_noisy_modes(self):
        data=self.trial()
        size=len(data['actuators'])
        low,high=np.full(size,-1.),np.full(size,1.)
        shared=data['actuators'].index('V2')
        high[shared]=.01
        sol=solve_cross(data,self.opt,low,high)
        self.assertAlmostEqual(sol['full_delta_A'][shared],.01,places=6)
        for col in data['bump_probes']:
            col['plus']['pair']['variance'][:]=1.e5
        with self.assertRaisesRegex(ValueError,'above BPM noise'):
            solve_cross(data,self.opt,low,high)

    def joint_trial(self):
        self.beam.bpm_names=['MB1R','MB2R','MB3R','MB4R','MB64R','MB65R','MB66R','MB19R']
        nominal_vector=CrossBeam.vector.__get__(self.beam)
        def vector():
            result=nominal_vector()
            v=self.beam.currents['V0']
            result[8:] -= self.beam.offset/(self.beam.nominal_frequency_hz*.0021)*(
                np.array([1.,1.,1.,1.,.9,1.6,1.7,999.])*(1.-5*v))
            return result
        with patch.object(self.beam,'vector',vector):
            return measure_cross(self.service,['A','B'],['H0','H1'],self.opt,
                                 Options(frequency_change_khz=4.,excluded_bpms=('MB2R',)),
                                 self.path,lambda *_:None,lambda *_:None,
                                 source_inputs=dict(beta_m=2.8,sigma_delta=.001))

    def test_rf_blocks_and_source_estimate(self):
        original=self.beam.snapshot()
        with patch.object(self.beam,'set_frequency',wraps=self.beam.set_frequency) as rf:
            data=self.joint_trial()
        self.assertEqual([c.args[0] for c in rf.call_args_list],[2000.,-2000.,0.]*2)
        for block in data['rf_blocks']:
            self.assertEqual(len(block['samples']),4)
        self.assertEqual(data['comparison']['arc_mask'].tolist(),[True,False,True,True,True,False,False,False])
        self.assertGreater(data['solution']['full_mm'][0],-.079)
        self.assertEqual(data['source_comparison']['bpms'],['MB64R','MB65R','MB66R'])
        src=data['source_comparison']
        for i,key in enumerate(('baseline','half')):
            self.assertAlmostEqual(src[key]['emittance_pm_rad'],
                 (data[key+'_xsr']['mean']**2-src['dispersion_mm'][i]**2)/2.8)
        restore_half(self.beam,data)
        self.assertEqual(self.beam.snapshot(),original)

    def test_failed_rf_transition_restores_baseline(self):
        original=self.beam.snapshot()
        move=self.beam.set_frequency
        def fail(hz):
            move(hz)
            if hz<0:raise RuntimeError('interrupted ramp')
        with patch.object(self.beam,'set_frequency',side_effect=fail),self.assertRaisesRegex(RuntimeError,'interrupted ramp'):
            self.joint_trial()
        self.assertEqual(original,self.beam.snapshot())
        self.assertEqual(json.loads(self.path.read_text())['status'],'baseline restored')

    def test_panel_displays_measured_joint_comparison(self):
        from PyQt6.QtWidgets import QApplication
        from Knobs.DRTuning.gui import TuningSession
        from Knobs.DRTuning.tests.test_bump_dispersion import DispersionFixture
        app=QApplication.instance() or QApplication([])
        window=TuningSession(DispersionFixture())
        panel=window.coupling_panel
        data=self.joint_trial()
        try:
            with patch.object(window,'start',side_effect=lambda action,done,**kw:done(action(lambda *_:None))), \
                 patch.object(panel,'checked_targets',return_value=['A','B']), \
                 patch('Knobs.DRTuning.correction_gui.measure_cross',return_value=data) as trial:
                panel.run_cross()
                self.assertEqual(trial.call_args.kwargs['source_inputs']['beta_m'],2.8)
                self.assertIn('Arc ηy RMS',panel.cross_summary.text())
                self.assertIn('Effective εy',panel.cross_summary.text())
                self.assertEqual(len(panel.plot.figure.axes),3)
                self.assertTrue(panel.cross_keep.isEnabled())
                self.assertTrue(panel.cross_restore.isEnabled())
        finally:
            window.close()
            app.processEvents()

    def test_panel_shows_half_and_only_requests_dispersion_on_click(self):
        from PyQt6.QtWidgets import QApplication
        from Knobs.DRTuning.gui import TuningSession
        from Knobs.DRTuning.tests.test_bump_dispersion import DispersionFixture
        app=QApplication.instance() or QApplication([])
        window=TuningSession(DispersionFixture())
        panel=window.coupling_panel
        data=self.trial()
        def immediate(action,done,**kwargs):
            done(action(lambda *_:None))
        try:
            with patch.object(window,'start',side_effect=immediate),patch.object(panel,'checked_targets',return_value=['A','B']), \
                 patch('Knobs.DRTuning.correction_gui.measure_cross',return_value=data), \
                 patch.object(window.panels['dispersion'],'update_dispersion') as dispersion:
                panel.run_cross()
                dispersion.assert_not_called()
                self.assertIn('Half amplitude held',panel.cross_summary.text())
                self.assertEqual(panel.table.rowCount(),2)
                self.assertEqual(len(panel.plot.figure.axes),2)
                self.assertTrue(panel.cross_restore.isEnabled())
                panel.cross_dispersion.click()
                dispersion.assert_called_once()
        finally:
            window.close()
            app.processEvents()
