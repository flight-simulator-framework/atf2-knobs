import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import json

import numpy as np
from PyQt6.QtCore import QSettings
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from Knobs.DRTuning.epics import LiveBackend
from Knobs.DRTuning.gui import TuningSession
from Knobs.DRTuning.hardware import load_hardware_profile
from Knobs.DRTuning.skew_targets import COILS, DEC11_FOUR_PM, DEC11_JOINT_FOUR_PM, DEC11_MINIMUM, FOUR_PM, EMITTANCE, MIN_EMITTANCE, LEGACY_TRIAL, operate, target, trial_model, vector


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
        profile['skew_confirmation_s'] = 0.
        self.client = CurrentClient(profile)
        self.client.values.update({'SAD:SKEWCOR_'+k+'CALIB':v for k,v in trial_model()['calibration_per_m_per_A'].items()})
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
        self.assertFalse(self.client.writes)
        self.assertFalse(self.path.exists())

    def test_persistent_actual_offset_is_only_a_warning_through_trial_and_restore(self):
        self.backend.profile['readback_timeout_s']=0.
        pv=self.backend.mapping[COILS[4]]
        original=self.client.caget
        def read(name,**kwargs):
            if name==pv['read']:return original(pv['set'])+.42
            return original(name)
        means=iter([7.,6.8,7.,6.8,6.6,6.8])
        events=[]
        with patch.object(self.client,'caget',side_effect=read):
            preview=operate(self.backend,self.path,'read_trial',None,lambda:False)
            result=operate(self.backend,self.path,'sequence',None,lambda:False,preview_anchor=preview[3],
                           preview_plan=preview[4],on_warning=events.append,
                           sample=lambda _:dict(count=10,mean=next(means),sem=.01,update_verified=True))
            np.testing.assert_allclose(result[0],preview[3]+vector(preview[4]['delta_A']))
            self.assertAlmostEqual(result[1][4]-result[0][4],.42)
            self.assertIn(pv['set'],self.client.writes)
            self.assertFalse(self.path.with_suffix('.exclusions.jsonl').exists())
            self.run_action('restore')
            self.assertAlmostEqual(read(pv['set']),preview[3][4])
        row=events[0]['warnings'][0]
        self.assertAlmostEqual(row['difference_A'],.42)
        self.assertEqual(row['set_pv'],pv['set'])
        self.assertTrue(self.path.with_suffix('.readback-warnings.jsonl').exists())

    def test_write_ack_without_updated_setpoint_restores_old_setting(self):
        self.backend.profile['readback_timeout_s']=0.
        pv=self.backend.mapping[COILS[4]]
        put=self.client.caput
        self.client.values[pv['read']]=1.
        dropped=[]
        def ignore_command(name,value,**kwargs):
            if name==pv['set'] and value==1.:
                dropped.append(name);return 1
            return put(name,value,**kwargs)
        with patch.object(self.client,'caput',side_effect=ignore_command):
            with self.assertRaisesRegex(RuntimeError,'internalCurrentWrite'):
                self.run_action('apply',np.ones(68))
        self.assertEqual(len(dropped),6)
        np.testing.assert_allclose(self.run_action('read')[0],.313)

    def test_only_mismatched_setpoint_is_resent(self):
        self.backend.profile['readback_timeout_s']=0.
        pv=self.backend.mapping[COILS[4]]['set'];put=self.client.caput;calls=[]
        def miss(name,value,**kw):
            calls.append(name)
            if name==pv and calls.count(pv)<=2:return 1
            return put(name,value,**kw)
        with patch.object(self.client,'caput',side_effect=miss):
            self.run_action('apply',np.ones(68))
        self.assertEqual(len(calls),70)
        self.assertEqual(calls.count(pv),3)

    def test_delayed_zero_after_ack_retries_only_dropped_trim(self):
        self.backend.profile['readback_timeout_s']=0.
        pv=self.backend.mapping['SF1R.2']
        read=self.client.caget
        after_write=0
        def drop(name,**kwargs):
            nonlocal after_write
            if name==pv['read'] and self.client.writes.count(pv['set'])==1:
                after_write+=1
                if after_write>=2:return 0.
            return read(name)
        goal=np.full(68,-.5)
        goal[0]=0.
        with patch.object(self.client,'caget',side_effect=drop):
            _,actual,_=self.run_action('apply',goal)
        np.testing.assert_allclose(actual,goal)
        self.assertEqual(self.client.writes.count(pv['set']),2)
        self.assertEqual(len(self.client.writes),69)

    def test_already_set_with_zero_current_reapplies_only_that_trim(self):
        pv=self.backend.mapping['SD1R.1']
        self.client.values[pv['read']]=0.
        self.run_action('read')
        self.assertFalse(self.client.writes)
        self.run_action('apply',np.full(68,.313))
        self.assertEqual(self.client.writes,[pv['set']])
        self.assertEqual(self.client.values[pv['read']],.313)

    def test_persistent_zero_exhausts_resends_and_restores(self):
        self.backend.profile['readback_timeout_s']=0.
        pv=self.backend.mapping['SD1R.2']
        read=self.client.caget
        def drop(name,**kwargs):
            if name==pv['read'] and read(pv['set'])==-.5:return 0.
            return read(name)
        with patch.object(self.client,'caget',side_effect=drop):
            with self.assertRaisesRegex(RuntimeError,r'SD1R_2:current=0 A'):
                self.run_action('apply',np.full(68,-.5))
        self.assertEqual(self.client.writes.count(pv['set']),7)  # six commands plus rollback
        np.testing.assert_allclose(self.run_action('read')[0],.313)

    def test_unstable_initial_setpoint_is_excluded_and_logged(self):
        self.backend.profile['readback_timeout_s']=0.
        pv=self.backend.mapping[COILS[4]]
        self.client.values[pv['read']]=2.
        original=self.client.caget
        count=0
        def drift(name,**kwargs):
            nonlocal count
            if name==pv['set']:
                count+=1
                if count>1:self.client.values[name]=.4
            return original(name)
        with patch.object(self.client,'caget',side_effect=drift):
            self.run_action('apply',np.ones(68))
            self.run_action('restore')
        self.assertNotIn(pv['set'],self.client.writes)
        row=json.loads(self.path.with_suffix('.exclusions.jsonl').read_text())['excluded'][0]
        self.assertEqual((row['coil'],row['expected_set_A'],row['set_A']),(COILS[4],.313,.4))

    def test_cancel_during_second_step_restores_pre_click_settings(self):
        previous, _, _ = self.run_action('step')
        writes_before = len(self.client.writes)
        with self.assertRaisesRegex(RuntimeError, 'cancelled'):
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

    def test_measured_december_trial_from_live_origin_and_repeat(self):
        proposal=trial_model()
        self.client.values.update({'SAD:SKEWCOR_'+k+'CALIB':v
                                   for k,v in proposal['calibration_per_m_per_A'].items()})
        delta=vector(proposal['delta_A'])
        anchor=operate(self.backend,self.path,'read_trial',delta,lambda:False)[3]
        def trial(factor,means):
            values=iter(means)
            return operate(self.backend,self.path,'trial',factor*delta,lambda:False,
                           preview_anchor=anchor,sample=lambda label:dict(
                               count=10,update_verified=True,mean=next(values),sem=.01))
        first=trial(.5,[7.,6.8,7.02])
        np.testing.assert_allclose(first[0],anchor+.5*delta)
        count=len(self.client.writes)
        repeat=trial(.5,[])
        self.assertIn('already reached',repeat[-1])
        self.assertEqual(count,len(self.client.writes))
        worse=trial(1.,[6.8,7.1,6.79])
        np.testing.assert_allclose(worse[0],first[0])
        with self.assertRaises(StopIteration):trial(1.,[6.8])
        np.testing.assert_allclose(self.run_action('read')[0],first[0])
        restored=self.run_action('restore')
        np.testing.assert_allclose(restored[0],anchor)

    def test_sequence_keeps_last_confirmed_setting_on_rejection_or_failure(self):
        model=trial_model()
        self.client.values.update({'SAD:SKEWCOR_'+k+'CALIB':v for k,v in model['calibration_per_m_per_A'].items()})
        delta=vector(model['delta_A'])
        base=self.run_action('read')[0]
        for widths,fraction,fails in (([7,7.1,7],0,False),
                                      ([7,6.8,7,6.8,6.9,6.8],.5,False),
                                      ([7,7,7],0,False),
                                      ([7,6.999,7,6.998,6.999,7.002],1,False),
                                      ([7,6.8,7,6.8],.5,True)):
            values=iter(widths)
            def run():
                return operate(self.backend,self.path,'sequence',delta,lambda:False,preview_anchor=base,
                               sample=lambda label:dict(count=10,update_verified=True,mean=next(values),sem=.01))
            if fails:
                with self.assertRaises(StopIteration):run()
            else:run()
            np.testing.assert_allclose(self.run_action('read')[0],base+fraction*delta)
            self.run_action('restore')

    def test_weaker_live_gain_limits_the_whole_direction_and_detects_stale_preview(self):
        weak_gain=trial_model()['calibration_per_m_per_A']['SD']/2
        self.client.values['SAD:SKEWCOR_SDCALIB']=weak_gain
        current,_,_,anchor,plan=operate(self.backend,self.path,'read_trial',None,lambda:False)
        nominal=vector(trial_model()['delta_A'])
        delta=vector(plan['delta_A'])
        scale=.2 / (2*max(abs(nominal[:34])))
        self.assertAlmostEqual(plan['field_scale'],scale)
        np.testing.assert_allclose(delta[:34]*.5,nominal[:34]*scale)
        np.testing.assert_allclose(delta[34:],nominal[34:]*scale)
        self.assertLessEqual(max(abs(delta)),.2)
        self.client.values['SAD:SKEWCOR_SDCALIB']=-.0004
        with self.assertRaisesRegex(ValueError,'Calibration or current margin changed'):
            operate(self.backend,self.path,'sequence',delta,lambda:False,preview_anchor=anchor,
                    preview_plan=plan,sample=lambda _:self.fail('stale preview'))
        self.assertFalse(self.client.writes)
        # A changed coefficient during baseline sampling also prevents the candidate write.
        self.client.values['SAD:SKEWCOR_SDCALIB']=weak_gain
        def changed(_):
            self.client.values['SAD:SKEWCOR_SDCALIB']=-.0004
            return dict(count=10,update_verified=True,mean=7.,sem=.01)
        with self.assertRaisesRegex(ValueError,'Calibration changed during'):
            operate(self.backend,self.path,'sequence',delta,lambda:False,preview_anchor=anchor,
                    preview_plan=plan,sample=changed)
        self.assertFalse(self.client.writes)
        np.testing.assert_allclose(self.run_action('read')[0],current)

    def test_live_plan_shrinks_all_currents_to_one_supply_headroom(self):
        nominal=vector(trial_model()['delta_A'])
        index=np.argmax(nominal)
        pv=self.backend.mapping[COILS[index]]['upper_limit_pv']
        self.client.values[pv]=.313+.04
        _,_,_,anchor,plan=operate(self.backend,self.path,'read_trial',None,lambda:False)
        delta=vector(plan['delta_A'])
        np.testing.assert_allclose(delta,nominal*(.04/nominal[index]))
        self.assertAlmostEqual(anchor[index]+delta[index],self.client.values[pv])
        means=iter([7.,6.9,7.])
        accepted=operate(self.backend,self.path,'trial',delta,lambda:False,preview_anchor=anchor,
                         preview_plan=plan,sample=lambda _:dict(count=10,mean=next(means),sem=.01,update_verified=True))
        np.testing.assert_allclose(accepted[0],anchor+delta)
        restored=self.run_action('restore')
        np.testing.assert_allclose(restored[0],anchor)

    def test_four_pm_full_rejected_keeps_calibrated_half_with_live_current_limit(self):
        model = trial_model(FOUR_PM)
        self.assertEqual(model['delta_A']['SF1R.20'], .74)
        self.assertEqual(model['delta_A']['SF1R.23'], -.71)
        self.assertAlmostEqual(model['replay'][-1]['emittance_pm_rad'], 3.99617946)
        index = COILS.index('SF1R.20')
        limit_pv = self.backend.mapping['SF1R.20']['upper_limit_pv']
        self.client.values[limit_pv] = .313 + .37
        _, _, _, anchor, plan = operate(self.backend, self.path, 'read_trial', None,
                                        lambda: False, proposal=FOUR_PM)
        expected = .5 * vector(model['delta_A'])
        np.testing.assert_allclose(vector(plan['delta_A']), expected)
        self.assertAlmostEqual(anchor[index] + expected[index], self.client.values[limit_pv])
        means = iter([7., 6., 7., 6., 6.1, 6.])
        result = operate(self.backend, self.path, 'sequence', expected, lambda: False,
                         proposal=FOUR_PM, preview_anchor=anchor, preview_plan=plan,
                         sample=lambda _:dict(count=10, mean=next(means), sem=.01, update_verified=True))
        np.testing.assert_allclose(result[0], anchor + .5 * expected)
        np.testing.assert_allclose(self.run_action('restore')[0], anchor)
        self.assertTrue(set(self.client.writes) <= set(self.client.read_for_set))

    def test_december_trial_rejects_changed_preview_and_calibration(self):
        proposal=trial_model()
        delta=vector(proposal['delta_A'])
        for family in ('SD','SF'):self.client.values['SAD:SKEWCOR_'+family+'CALIB']=0.
        for anchor in (np.zeros(68),np.full(68,.313)):
            with self.assertRaises(ValueError):
                operate(self.backend,self.path,'trial',delta,lambda:False,
                        preview_anchor=anchor,sample=lambda _:self.fail('unexpected measurement'))
        self.assertFalse(self.client.writes)

    def test_saved_dec9_half_cannot_be_resumed_as_new_candidate(self):
        preview=operate(self.backend,self.path,'read_trial',None,lambda:False,proposal=LEGACY_TRIAL)
        means=iter([7.,6.,7.])
        operate(self.backend,self.path,'trial',.5*vector(preview[4]['delta_A']),lambda:False,
                proposal=LEGACY_TRIAL,preview_anchor=preview[3],preview_plan=preview[4],
                sample=lambda _:dict(count=10,mean=next(means),sem=.01,update_verified=True))
        saved=json.loads(self.path.read_text())
        saved['dec09_plan']=saved.pop('trial_plan')
        saved['dec09_anchor_A']=saved.pop('trial_anchor_A')
        for k in ('proposal','source_model'):saved['dec09_plan'].pop(k)
        self.path.write_text(json.dumps(saved))
        old_writes=len(self.client.writes)
        preview=operate(self.backend,self.path,'read_trial',None,lambda:False,proposal=EMITTANCE)
        with self.assertRaisesRegex(ValueError,'Another skew proposal'):
            operate(self.backend,self.path,'sequence',None,lambda:False,proposal=EMITTANCE,
                    preview_anchor=preview[3],preview_plan=preview[4],sample=lambda _:self.fail())
        self.assertEqual(len(self.client.writes),old_writes)
        restored=self.run_action('restore')
        np.testing.assert_allclose(restored[0],.313)
        preview=operate(self.backend,self.path,'read_trial',None,lambda:False,proposal=EMITTANCE)
        means=iter([7.,6.,7.])
        result=operate(self.backend,self.path,'trial',.5*vector(preview[4]['delta_A']),lambda:False,
                       proposal=EMITTANCE,preview_anchor=preview[3],preview_plan=preview[4],
                       sample=lambda _:dict(count=10,mean=next(means),sem=.01,update_verified=True))
        np.testing.assert_allclose(result[0],.313+.5*vector(trial_model(EMITTANCE)['delta_A']))
        self.assertEqual(json.loads(self.path.read_text())['trial_plan']['proposal'],EMITTANCE)

    def test_december_gui_requires_read_before_showing_live_targets(self):
        app=QApplication.instance() or QApplication([])
        window=TuningSession(self.backend,QSettings(str(self.path.with_suffix('.ini')),QSettings.Format.IniFormat))
        try:
            panel=window.skew_targets
            panel.path=self.path
            window.tool_actions['skew_targets'].trigger()
            tree=window.navigation
            self.assertEqual([tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount())],
                             ['Dispersion Correction','Bump scan','68-skew current settings','Beta measurement'])
            self.assertEqual(panel.optics.currentData(),DEC11_JOINT_FOUR_PM)
            self.assertEqual(panel.choice.currentData(),'half')
            panel.optics.setCurrentIndex(panel.optics.findData(FOUR_PM))
            model = trial_model(FOUR_PM)
            self.assertIs(window.navigation.currentItem(),window.navigation_items[window.tabs.indexOf(panel)])
            self.assertFalse(panel.actions['apply'].isEnabled())
            reversed_gain=-2*model['calibration_per_m_per_A']['SD']
            self.client.values['SAD:SKEWCOR_SDCALIB']=reversed_gain
            panel.actions['read'].click()
            for _ in range(300):
                QTest.qWait(10)
                if panel.trial_anchor is not None and window.tabs.isEnabled():break
            self.assertTrue(panel.actions['apply'].isEnabled())
            expected=vector(model['delta_A'])*np.r_[np.full(34,-.5),np.ones(34)]
            np.testing.assert_allclose(panel.goal(),.313+.5*expected)
            self.assertAlmostEqual(max(abs(panel.goal()-.313)),.37)
            self.assertFalse(self.client.writes)

            self.assertEqual(panel.choice.currentData(),'auto')
            readings=iter([7.,6.8,7.,6.8,6.6,6.8])
            def sample(cancel,count,callback):
                value=next(readings)
                data=dict(count=count,mean=value,sem=.01,values=[value]*count,update_verified=True)
                callback(data)
                return data
            with patch.object(self.backend,'metadata',return_value={'timestamp':15.,'value':.25}),patch.object(
                    self.backend,'sample_xsr',side_effect=sample),patch(
                    'Knobs.DRTuning.skew_targets_gui.DRTUNING_DIRECTORY',Path(self.tmp.name)):
                panel.actions['apply'].click()
                for _ in range(300):
                    QTest.qWait(10)
                    if 'Kept 100% change' in panel.note.text() and window.tabs.isEnabled():break
            self.assertIn('Kept 100% change',panel.note.text())
            record,=Path(self.tmp.name).glob('*/skew_xsr_trial_*.json')
            saved=json.loads(record.read_text())
            self.assertEqual([s['stage'] for s in saved['samples']],[
                'Before test (starting currents)','Testing 50% change','Restored to starting currents',
                'Before test (50% change)','Testing 100% change','Restored to 50% change'])
            for sample in saved['samples']:
                r=sample['tbt_pv_snapshot']['readbacks']
                self.assertEqual(set(r),{'TBT:TUNE:H','TBT:TUNE:V'})
                self.assertEqual(r['TBT:TUNE:V']['ioc_timestamp'],15.)
            self.assertEqual([(v['fraction'],v['accepted']) for v in saved['levels']],[(.5,True),(1.,True)])
            np.testing.assert_allclose(saved['final_settings_A'],panel.goal())
            np.testing.assert_allclose(saved['final_settings_A'],.313+expected)
            self.assertEqual(saved['calibrated_plan']['calibration_per_m_per_A']['SD'],reversed_gain)
            self.assertEqual(saved['proposal'],FOUR_PM)
            self.assertEqual(saved['source_model'],model['lattice_sha256'])
            panel.optics.setCurrentIndex(panel.optics.findData(EMITTANCE))
            self.assertFalse(panel.actions['apply'].isEnabled())
            self.assertEqual(panel.proposal['objective'],'emittance')
            self.assertIn('Vertical emittance',panel.note.text())
            panel.optics.setCurrentIndex(panel.optics.findData(MIN_EMITTANCE))
            self.assertEqual(panel.proposal['current_column'],'best_delta_A')
            self.assertAlmostEqual(panel.proposal['replay'][-1]['emittance_pm_rad'],.12648116)
            self.assertFalse(panel.actions['apply'].isEnabled())
            half_delta = panel.trial_delta()
            self.assertAlmostEqual(half_delta[COILS.index('SD1R.4')], 2.875)
        finally:window.close();app.processEvents()

    def test_today_half_only_keeps_verified_offsets_and_shows_mb79(self):
        app=QApplication.instance() or QApplication([])
        window=TuningSession(self.backend,QSettings(str(self.path.with_suffix('.ini')),QSettings.Format.IniFormat))
        panel=window.skew_targets
        panel.path=self.path
        try:
            window.open_tool('skew_targets')
            panel.optics.setCurrentIndex(panel.optics.findData(DEC11_FOUR_PM))
            self.assertEqual(panel.choice.currentData(),'half')
            self.assertEqual(panel.proposal['delta_A']['SF1R.30'],.84)
            self.assertEqual(panel.proposal['half_delta_A']['SF1R.30'],.42)
            self.assertIn('6.97 to 7.36', panel.note.text())
            panel.optics.setCurrentIndex(panel.optics.findData(DEC11_JOINT_FOUR_PM))
            self.assertEqual(panel.choice.currentData(),'half')
            model=panel.proposal
            half=vector(model['half_delta_A'])
            self.assertEqual(model['delta_A']['SD1R.10'],-3.01)
            self.assertEqual(model['half_delta_A']['SD1R.10'],-1.50)
            self.assertEqual(trial_model('11-dec-4pm')['delta_A']['SF1R.30'],.31)
            self.assertIn('XSR-matched 5: XSR 7.21 to 7.63', panel.note.text())
            self.assertIn('Other 47: XSR 5.58 to 7.14', panel.note.text())
            self.assertIn('-32.1 to -31.7', panel.note.text())
            self.assertGreater(max(abs(half-.5*vector(model['delta_A']))),.004)
            panel.actions['read'].click()
            for _ in range(300):
                QTest.qWait(10)
                if panel.trial_anchor is not None and window.tabs.isEnabled():break
            np.testing.assert_allclose(panel.goal(),.313+half)
            self.assertFalse(self.client.writes)
            self.assertIn('MB79R ΔY',panel.note.text())
            stages=iter([(7.,.1),(6.,.067),(7.,.1)])
            state={'y':.1,'stamp':1}
            def metadata(pv):
                state['stamp']+=1
                return dict(value=.25,timestamp=state['stamp'])
            def sample(cancel,count,callback):
                value,state['y']=next(stages)
                for i in range(1,count+1):
                    data=dict(count=i,mean=value,sem=.01,values=[value]*i,
                              timestamps=list(range(1,i+1)),update_verified=True)
                    callback(data)
                return data
            def orbit(_):
                return dict(names=['MB79R'],y=[state['y']],valid=[True],position_unit='mm')
            with patch.object(self.backend,'metadata',side_effect=metadata),patch.object(
                    self.backend,'orbit',side_effect=orbit),patch.object(self.backend,'sample_xsr',side_effect=sample),patch(
                    'Knobs.DRTuning.skew_targets_gui.DRTUNING_DIRECTORY',Path(self.tmp.name)):
                panel.actions['apply'].click()
                for _ in range(300):
                    QTest.qWait(10)
                    if 'Kept 50% change' in panel.note.text() and window.tabs.isEnabled():break
            self.assertIn('Kept 50% change',panel.note.text())
            record,=Path(self.tmp.name).glob('*/skew_xsr_trial_*.json')
            saved=json.loads(record.read_text())
            self.assertEqual(saved['proposal'],DEC11_JOINT_FOUR_PM)
            np.testing.assert_allclose(saved['final_settings_A'],.313+half)
            self.assertEqual([r['mb79r']['count'] for r in saved['samples']],[10,10,10])
            np.testing.assert_allclose([r['mb79r']['delta_y_um'] for r in saved['samples']],[0,-33,0])
            self.assertIn('ΔY -33.0 µm',panel.measurements.text())
            panel.optics.setCurrentIndex(panel.optics.findData(DEC11_MINIMUM))
            self.assertEqual(panel.choice.currentData(),'half')
            self.assertFalse(panel.actions['apply'].isEnabled())
            self.assertGreater(max(abs(vector(panel.proposal['delta_A']))),7)
        finally:window.close();app.processEvents()

    def test_mb79_ignores_cached_invalid_and_replaced_samples(self):
        from Knobs.DRTuning.skew_diagnostics import TrialOrbitMonitor
        stamps=iter([1,1,2,3,4])
        frames=iter([dict(valid=[False],y=[.42]),dict(valid=[True],y=[.55]),dict(valid=[True],y=[-.01])])
        with patch.object(self.backend,'metadata',side_effect=lambda _:dict(timestamp=next(stamps),value=0)),patch.object(
                self.backend,'orbit',side_effect=lambda _:dict(names=['MB79R'],position_unit='mm',**next(frames))):
            monitor=TrialOrbitMonitor(self.backend)
            for t in range(4):monitor.read(t)
            empty=monitor.result(dict(timestamps=[0,1]),None)
            self.assertIsNone(empty['mean_y_um'])
            result=monitor.result(dict(timestamps=[0,1,3]),20)
            self.assertEqual((result['count'],result['mean_y_um'],result['delta_y_um']),(1,-10.,-30.))

    def test_tune_snapshot_records_stale_and_individually_missing_pvs(self):
        from Knobs.DRTuning.skew_diagnostics import tune_snapshot
        for stamp,inside in [(9.,False),(15.,True)]:
            with patch.object(self.backend,'metadata',side_effect=[dict(value=.31,timestamp=stamp),TimeoutError('missing')]):
                snapshot=tune_snapshot(self.backend,dict(timestamps=[10.,20.]))
            h=snapshot['readbacks']['TBT:TUNE:H']
            self.assertEqual((h['value'],h['within_xsr_window']),(.31,inside))
            self.assertEqual(snapshot['readbacks']['TBT:TUNE:V']['error'],'missing')
            self.assertFalse(snapshot['same_shot_verified'])

    def test_diagnostic_button_can_start_without_reading_and_displays_all_rows(self):
        from Knobs.DRTuning.skew_diagnostics import ITEMS, diagnostic_steps
        app=QApplication.instance() or QApplication([])
        window=TuningSession(self.backend,QSettings(str(self.path.with_suffix('.ini')),QSettings.Format.IniFormat))
        panel=window.skew_targets
        panel.path=self.path
        try:
            window.open_tool('skew_targets')
            self.assertIsNone(panel.trial_anchor)
            def measure(backend,path,anchor,cancel,excluded,magnets,dest,update,*,scope,plan,on_exclude,on_warning,beta_options,on_beta,on_trouble):
                self.assertIsNone(beta_options)
                self.assertEqual(scope,'core')
                for stage,key in diagnostic_steps(scope):
                    update(stage,key,'Measuring')
                    update(stage,key,'Missing' if key=='tunes' else 'Complete')
                return (anchor,anchor,None,anchor),'complete_with_missing'
            with patch('Knobs.DRTuning.skew_targets_gui.measure_package',side_effect=measure) as package:
                panel.diagnose_button.click()
                for _ in range(300):
                    QTest.qWait(10)
                    if window.tabs.isEnabled() and 'Diagnostics complete' in panel.note.text():break
                package.assert_called_once()
            self.assertEqual(panel.diagnostic_progress.value(),15)
            self.assertEqual(panel.diagnostic_table.item(ITEMS.index('tunes'),2).text(),'Missing')
            self.assertIn('missing readings',panel.note.text())
            self.assertEqual(panel.diagnostic_table.item(ITEMS.index('dispersion'),1).text(),'—')
        finally:
            window.close()
            app.processEvents()

    def test_repeat_button_selects_fixed_diagnostic_even_when_full_is_selected(self):
        from Knobs.DRTuning.skew_diagnostics import REFIT_SCOPE, diagnostic_steps
        app=QApplication.instance() or QApplication([])
        window=TuningSession(self.backend,QSettings(str(self.path.with_suffix('.ini')),QSettings.Format.IniFormat))
        panel=window.skew_targets
        panel.path=self.path
        try:
            window.open_tool('skew_targets')
            panel.choice.setCurrentIndex(panel.choice.findData('full'))
            self.assertFalse(panel.repeat_button.isHidden())
            self.assertIsNone(panel.trial_anchor)
            def collect(backend,path,anchor,cancel,excluded,magnets,dest,update,**options):
                self.assertEqual(options['scope'],REFIT_SCOPE)
                self.assertEqual(options['plan']['proposal'],DEC11_JOINT_FOUR_PM)
                self.assertIsNone(options['beta_options'])
                self.assertTrue(dest.name.startswith('skew_4pm_half_diagnostics_'))
                for stage,key in diagnostic_steps(REFIT_SCOPE):
                    update(stage,key,'Measuring')
                    update(stage,key,'Complete · ΔY -33 µm' if key=='cod' else 'Complete')
                return (anchor,anchor,None,anchor),'complete'
            with patch('Knobs.DRTuning.skew_targets_gui.measure_package',side_effect=collect) as task:
                panel.repeat_button.click()
                for _ in range(300):
                    QTest.qWait(10)
                    if window.tabs.isEnabled() and 'Diagnostics complete' in panel.note.text():break
                task.assert_called_once()
            self.assertEqual(panel.diagnostic_progress.value(),30)
            self.assertEqual(panel.diagnostic_table.columnCount(),7)
            self.assertEqual(panel.diagnostic_table.horizontalHeaderItem(6).text(),'2 · Return')
            panel.optics.setCurrentIndex(panel.optics.findData(DEC11_MINIMUM))
            self.assertTrue(panel.repeat_button.isHidden())
        finally:window.close();app.processEvents()

    def test_repeat_diagnostic_never_advances_an_accepted_half_to_full(self):
        preview=operate(self.backend,self.path,'read_trial',None,lambda:False,proposal=DEC11_FOUR_PM)
        anchor,plan=preview[3:]
        means=iter([7.,6.,7.])
        kw=dict(proposal=DEC11_FOUR_PM,preview_anchor=anchor,preview_plan=plan)
        result=operate(self.backend,self.path,'trial',vector(plan['half_delta_A']),lambda:False,
                       sample=lambda _:dict(count=10,mean=next(means),sem=.01,update_verified=True),**kw)
        writes=len(self.client.writes)
        with self.assertRaisesRegex(ValueError,'Restore the trial baseline'):
            operate(self.backend,self.path,'diagnose',None,lambda:False,visit=lambda *_:self.fail(),
                    repeat_half=True,**kw)
        self.assertEqual(writes,len(self.client.writes))
        np.testing.assert_allclose(self.run_action('read')[0],result[0])

    def test_three_buttons_through_normal_window(self):
        app=QApplication.instance() or QApplication([])
        window=TuningSession(self.backend, QSettings(str(self.path.with_suffix('.ini')),QSettings.Format.IniFormat))
        try:
            window.tool_actions['skew_targets'].trigger()
            panel=window.skew_targets
            panel.path=self.path
            panel.optics.setCurrentIndex(panel.optics.findData('26-fixed-bump'))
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
