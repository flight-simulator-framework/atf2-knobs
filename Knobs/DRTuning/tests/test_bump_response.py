"""Plane-specific closure and reuse of shared, measured corrector columns."""
import copy
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
from PyQt6.QtWidgets import QApplication, QFileDialog
from Knobs.DRCorrection.core import Options, serial
from Knobs.DRTuning.bump_presets import bump_preset, ranked_closure_helpers
from Knobs.DRTuning.coupling import BumpOptions, CouplingService
from Knobs.DRTuning.gui import TuningSession
from Knobs.DRTuning.tests.test_bump_dispersion import BumpFixture
from Knobs.DRTuning.tests.test_bump_presets import PresetBackend


class DirectManualTests(unittest.TestCase):
    def setUp(self):
        self.backend=PresetBackend()
        self.service=CouplingService(self.backend,threading.Event())
        self.opt=BumpOptions(settle_s=0.)
        self.target='SF1R.2'
        self.events=[]
        self.names=bump_preset(self.target)['actuators']
        all_names=self.backend.hcorrectors+self.backend.vcorrectors
        self.matrix=dict(schema='dr-bump-response-1',machine=self.backend.identity,
            bpm_names=self.backend.bpm_names,measured_unix_s=42.,baseline=self.backend.snapshot(),
            columns={n:dict(response_mm_per_A=self.backend.response[:,all_names.index(n)].copy(),
                            readback=dict(magnet=n,actual=[-.05,.05],
                                          quality=dict(signal_rms=.1,noise_rms=.001))) for n in self.names})
        self.backend.currents[self.names[0]]=.03
        self.original=self.backend.snapshot()

    def step(self,amplitude):
        self.service.use_response_matrix(self.matrix,current_beam=True)
        g=self.service.prepare_manual_target(self.target,amplitude,self.opt,Options(),lambda *_:None,self.events.append)
        state={}
        point=self.service.set_manual_bump(g,state,amplitude,self.events.append)
        return g,state,point

    def test_saved_matrix_corrects_at_requested_amplitude_only_when_needed(self):
        self.backend.response*=1.35
        g,state,point=self.step(-.05)
        observations=[e for e in self.events if e['kind']=='orbit']
        self.assertGreater(len(observations),1)
        self.assertTrue(all(e['amplitude_mm']==-.05 for e in observations))
        self.assertFalse(observations[0]['closed'])
        self.assertTrue(point['closed'])
        self.assertEqual(self.backend.acquisitions,10*(1+len(observations)))
        self.service.restore_manual_bump(g,state)
        self.assertEqual(self.backend.snapshot(),self.original)

    def test_reprobes_only_missing_noisy_and_incomplete_columns(self):
        missing,noisy,incomplete=self.names[:3]
        del self.matrix['columns'][missing]
        self.matrix['columns'][noisy]['readback']['quality']['signal_rms']=.002
        i=self.backend.bpm_names.index(bump_preset(self.target)['internal_bpms'][0])
        self.matrix['columns'][incomplete]['response_mm_per_A'][i]=np.nan
        with patch.object(self.service,'probe_column',wraps=self.service.probe_column) as probe:
            g,state,point=self.step(.05)
        self.assertEqual([c.args[0] for c in probe.call_args_list],[missing,noisy,incomplete])
        self.assertEqual(g['shared_columns'],list(self.names[3:]))
        self.assertEqual(self.backend.acquisitions,10*(1+6+1))
        self.assertTrue(point['closed'])
        self.service.restore_manual_bump(g,state)
        self.assertEqual(self.backend.snapshot(),self.original)

    def test_baseline_restored_if_direct_step_loses_bpm_readout(self):
        self.service.use_response_matrix(self.matrix,current_beam=True)
        g=self.service.prepare_manual_target(self.target,.05,self.opt,Options(),lambda *_:None,self.events.append)
        self.assertFalse(self.backend.commands)
        state={}
        with patch.object(self.service,'observe',side_effect=TimeoutError('BPM readout interrupted')):
            with self.assertRaisesRegex(TimeoutError,'BPM readout interrupted'):
                self.service.set_manual_bump(g,state,.05,self.events.append)
        self.assertFalse(state['restore_pending'])
        self.assertEqual(self.backend.snapshot(),self.original)

    def test_single_target_buttons_set_requested_bump_after_one_baseline(self):
        app=QApplication.instance() or QApplication([])
        window=TuningSession(self.backend);panel=window.coupling_panel
        try:
            panel.target.setCurrentText(self.target);panel.settle.setValue(0.)
            panel.matrix_ready(self.matrix,'saved.json')
            with patch.object(window,'start',side_effect=lambda work,done,**kw:done(work(lambda *_:None))), \
                 patch.object(panel,'after_worker',side_effect=lambda action:action()), \
                 patch.object(panel.service,'calibrate_target',side_effect=AssertionError('two-sign calibration')):
                for button,sign in ((panel.plus_button,1),(panel.minus_button,-1)):
                    self.backend.commands.clear()
                    before=self.backend.acquisitions
                    button.click()
                    self.assertEqual(self.backend.acquisitions-before,20)
                    command,=self.backend.commands
                    self.assertEqual(command[1],list(self.names))
                    self.assertTrue(panel.manual_orbit['closed'])
                    self.assertEqual(panel.manual_orbit['iteration'],0)
                    self.assertEqual(panel.manual_state['amplitude_mm'],sign*.05)
                    self.assertFalse(panel.scan_button.isEnabled())
                    panel.manual_reset.click()
                    self.assertEqual(self.backend.snapshot(),self.original)
        finally:window.close();app.processEvents()

class SharedResponseTests(unittest.TestCase):
    def setUp(self):
        self.b=BumpFixture()
        self.s=CouplingService(self.b,threading.Event())
        self.opt=BumpOptions(settle_s=0.)

    def measure(self,options=None,state=None):
        return self.s.measure_response_matrix(self.opt,options or Options(),state if state is not None else {},
                                              lambda *_:None,lambda _:None)

    def test_shared_matrix_grows_only_weak_column_and_omits_unresolved(self):
        self.b.response[:,0]=.04
        self.b.response[:,1]=0.
        read=self.b.orbit
        def noisy():
            frame=read()
            for axis in ('x','y'):frame[axis]+=.005*(-1 if self.b.acquisitions%2 else 1)
            return frame
        self.opt.max_step_A=.3
        with patch.object(self.b,'orbit',side_effect=noisy):
            matrix=self.measure()
        self.assertGreater(matrix['columns']['H0']['readback']['actual'][1],self.opt.probe_A)
        self.assertEqual(matrix['columns']['V2']['readback']['actual'][1],self.opt.probe_A)
        self.assertIn('below S/N',matrix['skipped']['H1'])
        self.assertNotIn('H1',matrix['columns'])
        self.assertEqual(matrix['baseline'],self.b.snapshot())

    def test_measured_matrix_roundtrip_and_different_steering_baseline(self):
        matrix=json.loads(json.dumps(serial(self.measure()),allow_nan=False))
        self.assertEqual(set(matrix['columns']),set(self.b.currents))
        for j,(n,entry) in enumerate(matrix['columns'].items()):
            np.testing.assert_allclose(entry['response_mm_per_A'],self.b.response[:,j],atol=1e-12)
        self.b.currents['H0']=.012
        g=self.b.geometry()
        g['centers']=self.b.read('correctors',g['actuators'])
        self.s.use_response_matrix(matrix)
        with patch.object(self.s,'probe_column',side_effect=AssertionError('repeated probe')):
            result=self.s.calibrate(g,self.opt)
        self.assertEqual(result['shared_columns'],g['actuators'])
        self.assertEqual(len(result['calibration_checks']),2)
        self.assertEqual(self.b.snapshot(),g['baseline'])
        self.b.offset=1000.
        with self.assertRaisesRegex(ValueError,'Optics or RF'):
            self.s.calibrate(dict(g,baseline=self.b.snapshot()),self.opt)

    def test_current_beam_matrix_reuses_columns_after_optics_change(self):
        matrix=self.measure()
        self.b.offset=500.
        self.b.currents['H0']=.01
        with patch.object(self.b,'snapshot',side_effect=AssertionError):
            self.s.use_response_matrix(matrix,current_beam=True)
        geometry=self.b.geometry()
        geometry['centers']=self.b.read('correctors',geometry['actuators'])
        with patch.object(self.s,'probe_column',side_effect=AssertionError):
            result=self.s.calibrate(geometry,self.opt)
        self.assertEqual(result['baseline'],geometry['baseline'])
        self.assertEqual(result['shared_columns'],geometry['actuators'])
        self.assertEqual(len(result['calibration_checks']),2)

    def test_missing_column_and_invalid_required_row_remeasured(self):
        matrix=self.measure(Options(fixed_actuators=('H0',)))
        self.assertNotIn('H0',matrix['columns'])
        matrix['columns']['V2']['response_mm_per_A'][0]=np.nan
        self.s.use_response_matrix(matrix)
        with patch.object(self.s,'probe_column',wraps=self.s.probe_column) as probe:
            result=self.s.calibrate(self.b.geometry(),self.opt)
        self.assertEqual([call.args[0] for call in probe.call_args_list],['H0','V2'])
        self.assertEqual(len(result['shared_columns']),6)

    def test_same_matrix_used_for_two_targets_after_first_steering_change(self):
        b=PresetBackend('SF1R.2')
        b.response+=PresetBackend('SD1R.16').response
        service=CouplingService(b,threading.Event())
        optics={'QF1R':56.}
        b.bump_optics_currents=lambda:dict(optics)
        matrix=service.measure_response_matrix(self.opt,Options(),{},lambda *_:None,lambda _:None)
        service.use_response_matrix(matrix)
        with patch.object(service,'probe_column',side_effect=AssertionError('repeated probe')):
            for target in ('SF1R.2','SD1R.16'):
                calibration=service.calibrate_target(target,self.opt)
                self.assertEqual(calibration['actuators'],calibration['shared_columns'])
                b.write('correctors',calibration['actuators'],calibration['centers']+.01*calibration['knob_A_per_mm'])
        optics['QF1R']+=1.
        with self.assertRaisesRegex(ValueError,'Optics or RF'):service.use_response_matrix(matrix)

    def test_failed_probe_restores_and_resumes_at_same_supply(self):
        state={}
        orbit=self.b.orbit
        def fail_once():
            if self.b.acquisitions==23:raise ValueError('unavailable')
            return orbit()
        original=self.b.snapshot()
        with patch.object(self.b,'orbit',side_effect=fail_once),self.assertRaisesRegex(ValueError,'unavailable'):
            self.measure(state=state)
        self.assertEqual(self.b.snapshot(),original)
        self.assertEqual(list(state['columns']),['H0'])
        with patch.object(self.s,'probe_column',wraps=self.s.probe_column) as probe:
            self.measure(state=state)
        self.assertEqual(probe.call_count,7)
        self.assertEqual(self.b.snapshot(),original)

    def test_helper_uses_only_violating_plane_and_worst_plane_first(self):
        b=PresetBackend()
        g=CouplingService(b,threading.Event()).prepare('SF1R.2',self.opt)
        rng=np.random.default_rng(10)
        shape=np.sign(rng.normal(size=len(g['outside_indices'])))
        # A 21 µm RMS exceeds 20 µm even when combined XY RMS is below it.
        for h,v,expected in ((.021,.019,b.hcorrectors),(.019,.021,b.vcorrectors),
                             (.05,.04,b.hcorrectors),(.04,.05,b.vcorrectors)):
            ranked=ranked_closure_helpers(b,g,np.r_[h*shape,v*shape],self.opt)
            self.assertTrue(ranked)
            self.assertIn(ranked[0],expected)
            if min(h,v)<.020:self.assertTrue(set(ranked)<=set(expected))
        self.assertFalse(ranked_closure_helpers(b,g,np.r_[.01*shape,.01*shape],self.opt))
        residual=np.r_[.045*shape,0*shape]
        candidates=ranked_closure_helpers(b,g,residual,self.opt)
        preferred=candidates[-1]
        col=np.zeros(2*len(b.bpm_names))
        col[g['outside_indices']]=shape
        measured={n:{'response_mm_per_A':col if n==preferred else col*0} for n in candidates}
        self.assertEqual(ranked_closure_helpers(b,g,residual,self.opt,measured),[preferred])

    def test_panel_measure_save_load_and_disable(self):
        app=QApplication.instance() or QApplication([])
        window=TuningSession(self.b)
        panel=window.coupling_panel
        def synchronous(action,done,label,**kwargs):
            done(action(lambda *_:None))
        try:
            with tempfile.TemporaryDirectory() as tmp,patch.object(panel,'run',side_effect=synchronous):
                panel.run_data_directory=Path(tmp)
                panel.settle.setValue(0.)
                panel.measure_matrix()
                path,=Path(tmp).glob('*/bump_response_*.json')
                self.assertTrue(panel.use_matrix.isChecked())
                panel.use_matrix.setChecked(False)
                self.assertIsNone(panel.service.response_matrix)
                with patch.object(QFileDialog,'getOpenFileName',return_value=(str(path),'')):
                    panel.load_matrix()
                self.assertTrue(panel.use_matrix.isChecked())
                self.assertEqual(len(panel.service.response_matrix['columns']),8)
                wrong=copy.deepcopy(panel.matrix);wrong['bpm_names'].reverse()
                with self.assertRaisesRegex(ValueError,'mapping'):panel.service.use_response_matrix(wrong)
        finally:
            window.close();app.processEvents()
