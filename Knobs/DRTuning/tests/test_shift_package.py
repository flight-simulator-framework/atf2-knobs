import json
import os
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from Knobs.DRCorrection.backends import DemoBackend
from Knobs.DRCorrection.core import CorrectionService
from Knobs.DRTuning.shift_package import (append_point,capture_point,diagnostic,diagnostic_change,
                                        direction,evaluate,expected_state,local_optics_model,open_package)


class Fixture(DemoBackend):
    identity='epics:fixture'
    def __init__(self):
        super().__init__()
        self.mapping={n:{'set':n} for n in self.skews}
        self.stamp=0
        self.width=6.54
    def unit(self,_):return 'A'
    def get(self,pv):
        if pv.startswith('SAD'):return -.001 if 'SDCALIB' in pv else -.0025
        return self.skew_values[pv]
    def limits(self,kind,names=None):
        if names is None:return -5.,5.
        return np.full(len(names),-5.),np.full(len(names),5.)
    def bump_optics_currents(self):return {'main':1.}
    def sample_xsr(self,cancel,count):
        self.stamp+=10
        return dict(mean=self.width,sem=.002,values=[self.width]*10,timestamps=list(range(self.stamp,self.stamp+10)))
    def measure_tunes(self,cancel):return dict(tunes=[.31,.45])
    def metadata(self,pv):return dict(value=.8,timestamp=self.stamp+9)


class ShiftTests(unittest.TestCase):
    def test_skew_diagnostics_retries_charge_after_ict_recovery(self):
        from Knobs.DRTuning.dr_ict import ICT
        from Knobs.DRTuning.skew_diagnostics import measure_package,steerers
        from Knobs.DRTuning.skew_targets import operate
        b=self.b
        b.profile={'current_tolerance_A':.01,'qmod_tunes':{'mode':'pvs'}}
        for magnet in b.skews:b.mapping[magnet]['read']=magnet
        updates=[]
        def metadata(pv):
            b.stamp+=1
            if pv==ICT:updates.append(b.stamp)
            return dict(timestamp=b.stamp,value=0. if pv==ICT and len(updates)<=3 else .8)
        b.metadata=metadata
        def xsr(cancel,count,callback):
            return dict(count=count,mean=6.,sem=.01,update_verified=True)
        b.sample_xsr=xsr
        pauses=[]
        def wait(message,*,recovery_check):
            pauses.append(message)
            self.assertEqual(len(updates),3)
            with patch('Knobs.DRTuning.dr_ict.time.monotonic',side_effect=[1.,3.,6.]):
                self.assertEqual([recovery_check() for _ in range(3)],[False,False,True])
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'origin.json'
            dest=Path(tmp)/'diagnostics.json'
            anchor=operate(b,path,'read_trial',None,lambda:False)[3]
            measure_package(b,path,anchor,threading.Event(),(),steerers(b,()),dest,lambda *_:None,scope='core',on_trouble=wait)
            record=json.loads(dest.read_text())
        self.assertEqual(len(pauses),1)
        self.assertEqual(record['stages']['A']['measurements']['charge']['data'][ICT]['value'],.8)
        self.assertTrue(record['restoration_verified'])

    def test_two_half_round_trips_and_second_probe_interruption(self):
        from Knobs.DRCorrection.core import Cancelled
        from Knobs.DRTuning.skew_diagnostics import REFIT_SCOPE, REFIT_STAGES, measure_package, steerers
        from Knobs.DRTuning.skew_targets import DEC11_JOINT_FOUR_PM, operate, stage_delta
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        b=self.b
        for n in b.skews:b.mapping[n]['read']=n
        b.profile={'current_tolerance_A':.01}
        preview=operate(b,Path(tmp.name)/'origin.json','read_trial',None,lambda:False,proposal=DEC11_JOINT_FOUR_PM)
        anchor,plan=preview[3:]
        half=anchor+stage_delta(plan,.5)
        magnets=steerers(b,())
        cancel=threading.Event()
        dest=Path(tmp.name)/'repeat.json'
        # Small BPM fixture, with MB79R deliberately not at row 79.
        b.bpm_names=['dr:MB79R','dr:MB3R','dr:MB4R']
        b.positions_m=np.array([100.,2.,3.])
        def orbit():
            h=b.currents[magnets['x']];v=b.currents[magnets['y']]
            factor=float(any(b.skew_values.values()))
            if cancel_in_probe and seen_stage==('2.B','y') and v!=0:
                cancel.set()
            x=np.ones(3)*(h+.03*factor*v)
            y=np.ones(3)*(.1-.033*factor+v+.04*factor*h)
            return dict(names=b.bpm_names,x=x,y=y,valid=np.ones(3,bool),tmit=np.ones(3),position_unit='mm')
        b.orbit=orbit
        def sample(cancel,count,callback):
            data=Fixture.sample_xsr(b,cancel,count)
            data.update(count=count,update_verified=True)
            callback(data)
            return data
        b.sample_xsr=sample
        for cancel_in_probe in (False,True):
            seen_stage=None
            visited=[]
            def update(stage,key,status):
                nonlocal seen_stage
                if status=='Measuring':
                    seen_stage=(stage,key)
                    if key=='state':
                        visited.append(stage)
                        expected=half if stage.endswith('.B') else anchor
                        np.testing.assert_allclose(b.read('skews',b.skews),expected)
            def run():
                return measure_package(b,Path(tmp.name)/'origin.json',anchor,cancel,(),magnets,dest,
                                       update,scope=REFIT_SCOPE,plan=plan)
            if cancel_in_probe:
                with self.assertRaises(Cancelled):run()
            else:self.assertEqual(run()[1],'complete')
            record=json.loads(dest.read_bytes())
            self.assertEqual(record['restoration_verified'],True)
            np.testing.assert_allclose(b.read('skews',b.skews),anchor)
            self.assertTrue(all(v==0 for v in b.currents.values()))
            if cancel_in_probe:
                self.assertEqual(visited,list(REFIT_STAGES[:-1]))
                self.assertEqual(record['status'],'interrupted')
                self.assertIn('1',record['cycle_comparisons'])
                self.assertIn('error',record['stages']['2.B']['measurements']['y'])
                continue
            self.assertEqual(record['proposal'],DEC11_JOINT_FOUR_PM)
            self.assertEqual(visited,list(REFIT_STAGES))
            for cycle in ('1','2'):
                totals=record['cycle_comparisons'][cycle]
                self.assertEqual(totals['xsr']['half_minus_start_um'],0)
                self.assertAlmostEqual(totals['mb79r_y']['half_minus_bracket_mean_um'],-33)
                np.testing.assert_allclose(totals['ZH_to_Y']['half_minus_bracket_mean'],.04)
                np.testing.assert_allclose(totals['ZV_to_X']['half_minus_bracket_mean'],.03)
            for stage in record['stages'].values():
                m=stage['measurements']
                self.assertEqual(len(m['cod']['data']['mb79r']['values_y_um']),10)
                self.assertEqual(len(m['xsr']['data']['timestamps']),10)
                frac = stage['fraction'] * plan['field_scale']
                predictions = m['xsr']['data']['predicted_xsr_um']
                self.assertEqual(len(predictions),52)
                self.assertEqual(len(record['priority_models']),5)
                self.assertEqual(set(predictions),set(record['model_replays']))
                for name,replay in record['model_replays'].items():
                    expected = np.interp(frac,[r['fraction'] for r in replay],[r['xsr_um'] for r in replay])
                    self.assertAlmostEqual(predictions[name],expected)
                for key in ('x','y'):
                    self.assertEqual(m[key]['data']['raw']['orbit_measurements'][-1]['nshots'],10)
                    self.assertEqual(m[key]['data']['restored_set_A'],0.)

    def test_december_model_diagnostics_and_partial_checkpoint(self):
        from Knobs.DRTuning.skew_diagnostics import measure_package, steerers
        from Knobs.DRTuning.skew_targets import operate
        b=self.b
        original_get=b.get
        b.get=lambda pv: .0005 if pv=='SAD:SKEWCOR_SDCALIB' else original_get(pv)
        for name in b.skews:
            b.mapping[name]['read']=name
        b.profile={'current_tolerance_A':.01,'qmod_tunes':{'mode':'pvs'}}
        magn=steerers(b,[b.hcorrectors[0]])
        self.assertEqual(magn['x'],b.hcorrectors[1])
        with TemporaryDirectory() as temp:
            path=Path(temp)/'origin.json'
            dest=Path(temp)/'data.json'
            anchor=operate(b,path,'read_trial',None,lambda:False)[3]
            cancel=threading.Event()
            messages=[]
            def update(stage,key,status):
                messages.append((stage,key,status))
                if interrupt and (stage,key,status)==('B','xsr','Measuring'):cancel.set()
            def sample(cancel,count,callback):
                data=dict(count=10,mean=6.,sem=.01,update_verified=True)
                callback(data)
                return data
            from Knobs.DRTuning.shift_package import capture_state
            state_count=0
            def state_with_physical_offset(backend):
                nonlocal state_count
                data=capture_state(backend)
                state_count+=1
                data['skews'][b.skews[0]]+=.05*state_count
                return data
            for scope in ('core','coupling'):
                with patch.object(b,'sample_xsr',side_effect=sample):
                    measure_package(b,path,anchor,cancel,(),magn,dest,lambda *_:None,scope=scope)
                partial=json.loads(dest.read_text())
                expected={'x','y'} if scope=='coupling' else set()
                self.assertEqual(set(partial['response_changes']),expected)
                self.assertEqual(len(partial['planned_measurements']),19 if expected else 15)
                self.assertNotIn('dispersion',partial['stages']['A']['measurements'])
                self.assertTrue(partial['restoration_verified'])
            beta=dict(schema='dr-qmod-xsr-1',sessions=[],skipped=[],status='complete')
            with patch.object(b,'sample_xsr',side_effect=sample), patch('Knobs.DRTuning.skew_diagnostics.run_batch',return_value=beta) as batch:
                measure_package(b,path,anchor,cancel,(),magn,dest,update=lambda *_:None,scope='core',beta_options={'targets':['QM3R.2']})
            batch.assert_called_once()
            self.assertEqual(batch.call_args.kwargs['targets'],['QM3R.2'])
            record=json.loads(dest.read_text())
            self.assertEqual(record['stages']['A']['measurements']['beta']['data'],beta)
            self.assertNotIn('beta',record['stages']['B']['measurements'])
            self.assertTrue(record['restoration_verified'])
            for interrupt in (False,True):
                with patch('Knobs.DRTuning.skew_diagnostics.capture_state',side_effect=state_with_physical_offset), \
                     patch.object(b,'sample_xsr',side_effect=sample),patch.object(b,'measure_tunes',side_effect=TimeoutError('no pair')):
                    args=(b,path,anchor,cancel,(),magn,dest,update)
                    if interrupt:
                        with self.assertRaises(Exception):measure_package(*args)
                    else:
                        self.assertEqual(measure_package(*args)[1],'complete_with_missing')
                record=json.loads(dest.read_text())
                self.assertTrue(record['restoration_verified'])
                np.testing.assert_allclose(operate(b,path,'read',None,lambda:False)[0],anchor)
                if interrupt:
                    self.assertEqual(record['status'],'interrupted')
                    self.assertIn('dispersion',record['stages']['A']['measurements'])
                    self.assertIn(('B','xsr','Interrupted'),messages)
                else:
                    self.assertEqual(set(record['response_changes']),{'dispersion','x','y'})
                    self.assertEqual(sum(msg in ('Missing','Partially missing','Complete') for _,_,msg in messages),21)
                    self.assertEqual(record['xsr_comparison']['A_drift_um'],0)
                    plan=record['calibrated_plan']
                    self.assertEqual(plan['calibration_per_m_per_A']['SD'],.0005)
                    self.assertLess(plan['field_scale'],1.)
                    state=record['stages']['B']['measurements']['state']['data']
                    for name,value in state['skew_set_A'].items():
                        self.assertAlmostEqual(value,.5*plan['delta_A'][name.removesuffix('$SKEW')])
                    tune=record['stages']['A2']['measurements']['tunes']
                    self.assertEqual(tune['status'],'Missing')
                    self.assertEqual(set(tune['data']['tbt_pv_snapshot']['readbacks']),{'TBT:TUNE:H','TBT:TUNE:V'})

    def setUp(self):
        self.b=Fixture()
        self.run=open_package(self.b.identity,'fixed bump test',.004)
        self.prior={p['scale']:p['source_um'] for p in self.run['reference']['predictions']}
    def take(self,ok=True,width=None):
        scale=evaluate(self.run)['next_scale']
        for n in self.b.skews:
            self.b.skew_values[n]=direction(self.run['reference'],scale)[n.removesuffix('$SKEW')]
        self.b.width=self.prior[scale] if width is None else width
        point=capture_point(self.b,threading.Event(),self.run,scale,ok,'shot ID')
        self.run=append_point(self.run,point)
    def test_sequential_predictions_replay_and_direction_switch(self):
        for _ in range(30):self.take()
        result=evaluate(self.run)
        self.assertIsNone(result['next_scale'])
        self.assertEqual(result['best_scale'],2.5)
        self.assertEqual(len(result['cycles']),10)
        self.assertEqual(result,evaluate(json.loads(json.dumps(self.run))))
        self.assertAlmostEqual(result['gain'],1.)
        # The first new direction is validated against the full setting.
        self.assertEqual([p['scale'] for p in self.run['points'][12:15]],[1,1.5,1])
    def test_absolute_ten_amp_limit_with_wider_reported_limits(self):
        self.take()
        names=list(self.run['origin']['skews'])
        supply=next(n for n in names if self.run['reference']['delta_A'][n.removesuffix('$SKEW')]==.2)
        self.run['origin']['skew_set_A'][supply]=9.85
        wide=(np.full(68,-20.),np.full(68,20.))
        self.assertAlmostEqual(expected_state(self.b,self.run,.5,wide)['skew_set_A'][supply],9.95)
        with self.assertRaises(ValueError):
            expected_state(self.b,self.run,1.,wide)
        narrow=(wide[0],np.full(68,9.9))
        with self.assertRaises(ValueError):
            expected_state(self.b,self.run,.5,narrow)

    def test_bad_efficiency_and_duplicate_do_not_train(self):
        self.take()
        with self.assertRaises(ValueError):append_point(self.run,self.run['points'][0])
        self.take(ok=False);self.take()
        result=evaluate(self.run)
        self.assertEqual(result['gain_sd'],1)
        self.assertIsNone(result['next_scale'])
        self.assertFalse(result['cycles'][0]['accepted'])
    def test_unresolved_and_shifted_conditions(self):
        for _ in range(12):self.take(width=6.5)
        self.assertIsNone(evaluate(self.run)['next_scale'])
        self.run=open_package(self.b.identity,'new',.01)
        self.take()
        self.b.offset=10
        with self.assertRaises(ValueError):capture_point(self.b,threading.Event(),self.run,.5,True,'test')
    def test_diagnostics_measure_four_blocks_restore_and_match_masks(self):
        b=DemoBackend();s=CorrectionService(b);before=b.snapshot()
        for kind,mag,amp in [('dispersion',None,1.),('x',b.hcorrectors[0],.05),('y',b.vcorrectors[0],.05)]:
            d=diagnostic(s,kind,mag,amp,b.bpm_names[:1],lambda *_:None)
            self.assertFalse(d['valid'][0])
            comp=diagnostic_change(d,d)
            self.assertEqual(comp['x']['rms'],0)
            self.assertEqual(comp['y']['n'],66 if kind=='dispersion' else 95)
            if kind=='dispersion':
                self.assertEqual(comp['x']['n'],28)
            self.assertTrue(b.same_settings(before,b.snapshot()))

    def test_heldout_orm_and_diagnostic_hold(self):
        s=CorrectionService(DemoBackend())
        d=diagnostic(s,'x',s.backend.hcorrectors[0],.05,(),lambda *_:None)
        def observed(level):
            return {**d,'time':str(level),'scale':level,'values':(np.asarray(d['values'])+level).tolist()}
        a,b,c=map(observed,(0,.5,1))
        model=local_optics_model([a,b],c)['initial']
        np.testing.assert_allclose(model['slope'],1)
        self.assertLess(model['withheld_setting']['residual']['x']['rms'],1e-12)
        self.assertIsNone(local_optics_model([a],{**b,'scale':None}))
        self.assertFalse(local_optics_model([a,b],observed(1.5)))
        self.take()
        self.take()
        self.run['diagnostics']=[{'changed':True,'after_points':2}]
        self.assertEqual(evaluate(self.run)['next_scale'],0)
        self.take()
        self.assertIsNone(evaluate(self.run)['next_scale'])
        self.assertEqual(evaluate(self.run)['gain_sd'],1)

    def test_gui_save_reopen_and_diagnostic_action(self):
        from PyQt6.QtWidgets import QApplication
        from Knobs.DRTuning.gui import TuningSession
        from Knobs.DRTuning import shift_package_gui as g
        app=QApplication.instance() or QApplication([])
        w=TuningSession(DemoBackend())
        try:
            w.tool_actions['shift_package'].trigger()
            panel=w.shift_package
            self.assertIs(w.tabs.currentWidget(),panel)
            with TemporaryDirectory() as t:
                path=str(Path(t)/'measure.json')
                panel.conditions.setText('test')
                with patch.object(g.QFileDialog,'getSaveFileName',return_value=(path,'')):
                    panel.new()
                with patch.object(w,'start',side_effect=lambda fn,done,**kw:done(fn(lambda *_:None))):
                    for button in panel.diag_buttons:button.click()
                with patch.object(g.QFileDialog,'getOpenFileName',return_value=(path,'')):
                    panel.reopen()
                self.assertEqual(len(panel.run['diagnostics']),3)
                self.assertEqual(panel.run['points'],[])
        finally:w.close()
