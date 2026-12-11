import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
import unittest
import numpy as np
from Knobs.DRTuning.qmod_xsr import run_batch,PRESETS,ICT


class Beam:
    label='fixture'
    profile={'update_timeout_s':.01}
    def __init__(self):
        self.orig={n:(a+b)/2 for n,(a,b) in PRESETS.items()}
        self.settings=self.orig.copy()
        self.quadrupoles={n:{'set':n,'limits_A':[-5,5]} for n in PRESETS}
        self.stamp=0;self.writes=[];self.active=None;self.fail=False
    def get(self,n):return self.settings[n]
    quadrupole_current=get
    def quadrupole_tolerance(self,*_):return .02
    def validate_tune_measurement(self):pass
    def validate_quadrupole_targets(self,n,vs):assert all(-5<=v<=5 for v in vs)
    def set_quadrupole_current(self,n,v):
        assert self.active in (None,n)
        self.settings[n]=v;self.active=n;self.writes.append((n,v))
    def restore_quadrupole_current(self,n,v):
        self.set_quadrupole_current(n,v);self.active=None
    def metadata(self,pv):
        assert pv==ICT
        self.stamp+=1
        return dict(timestamp=self.stamp,value=80 if self.active=='QM4R.2' and self.settings[self.active]<-3.9 else 100)
    def measure_tunes(self,cancel):
        if self.fail and self.active and abs(self.settings[self.active]-self.orig[self.active])>.1:raise TimeoutError('tune')
        k=sum(self.settings[n]-self.orig[n] for n in self.settings)*.001
        return dict(tunes=[.283+2*k,.373-k])
    def quadrupole_k1l(self,n,v):return v*.001
    def quadrupole_field_check(self,*_):return None

class BatchTests(unittest.TestCase):
    def test_batch(self):
        with TemporaryDirectory() as d:
            path=Path(d)/'run.json';b=Beam()
            seen=[]
            def tune(name,current,pair):
                self.assertIn(b.active,(name,None))
                self.assertAlmostEqual(current,b.settings[name])
                seen.append((name,tuple(pair)))
            updates=[]
            data=run_batch(b,Event(),path,on_tune=tune,on_points=lambda n,rows:updates.append((n,rows)))
            for session in data['sessions']:
                samples=[rows for n,rows in updates if n==session['name']]
                self.assertEqual([len(rows) for rows in samples[-6:]],[0,1,2,3,4,5])
                self.assertEqual(sorted(r['k1l'] for r in samples[-1]),sorted(r['k1l'] for r in session['rows']))
                self.assertFalse(any(r.get('tune_probe') for r in samples[-1]))
            self.assertEqual(set(name for name,_ in seen),set(PRESETS))
            self.assertGreaterEqual(len(seen),25)
            self.assertEqual(b.orig,b.settings)
            self.assertEqual(data['status'],'complete')
            self.assertEqual(list(PRESETS),[s['name'] for s in data['sessions']])
            for s in data['sessions']:
                self.assertEqual(len(set(r['current_A'] for r in s['rows'])),5)
                self.assertTrue(all(r['after_ict']['value']>=80 for r in s['rows']))
                if s['name']=='QM4R.2':
                    self.assertEqual(s['range_A'][0],-4)
                    self.assertEqual(s['rows'][0]['before_ict']['value'],80)
                    self.assertEqual(s['rows'][0]['after_ict']['value'],80)
            self.assertEqual([r['name'] for r in data['sr_beta']['y']['monitors']],['SR','SR2'])
            saved=json.loads(path.read_text())
            self.assertEqual(saved['status'],'complete')
            self.assertEqual(saved['charge_fraction'],.8)
            self.assertEqual(saved['minimum_ict'],80)

    def test_previous_excursion_follows_current_origin_and_clips_to_supply(self):
        b=Beam()
        name='QM3R.2'
        b.orig[name]=4.8
        b.settings[name]=4.8
        seed=dict(origin_A=1.,targets_A=[.5,1.7],measured_at=1000.,file='prior.json')
        with TemporaryDirectory() as folder:
            data=run_batch(b,Event(),Path(folder)/'scan.json',targets=[name],fit_xsr=False,
                           previous_ranges={name:seed})
        np.testing.assert_allclose(data['presets_A'][name],[4.3,5.5])
        np.testing.assert_allclose(data['limited_ranges_A'][name],[4.3,5.])
        np.testing.assert_allclose([r['target_A'] for r in data['sessions'][0]['rows']],np.linspace(4.3,5.,5))
        self.assertEqual(data['previous_ranges'][name],seed)
        self.assertEqual(b.settings,b.orig)

    def test_refreshes_ict_after_previous_magnet_is_restored(self):
        b=Beam()
        first,second='QM3R.2','QM4R.2'
        read=b.metadata
        def drift(pv):
            sample=read(pv)
            if (first,b.orig[first]) in b.writes and b.active!=first:
                sample['value']=75 if b.active is None else 60
            return sample
        b.metadata=drift
        with TemporaryDirectory() as d:
            path=Path(d)/'run.json'
            run_batch(b,Event(),path,targets=[first,second])
            saved=json.loads(path.read_text())
        references=saved['ict_by_magnet']
        for name,median,minimum in [(first,100,80),(second,75,60)]:
            ref=references[name]
            self.assertEqual([s['value'] for s in ref['baseline_ict']],[median]*3)
            self.assertTrue(np.all(np.diff([s['timestamp'] for s in ref['baseline_ict']])>0))
            self.assertEqual((ref['reference_ict'],ref['minimum_ict']),(median,minimum))
        self.assertEqual([s['name'] for s in saved['sessions']],[first,second])
        self.assertEqual(min(r['after_ict']['value'] for r in saved['sessions'][1]['rows']),60)
        self.assertEqual(b.settings,b.orig)

    def test_retry_cannot_rebaseline_a_persistent_current_loss(self):
        b=Beam();name='QM3R.2';read=b.metadata
        def loss(pv):
            sample=read(pv)
            sample['value']=79 if b.writes else 100
            return sample
        b.metadata=loss
        with TemporaryDirectory() as d:
            path=Path(d)/'run.json'
            with self.assertRaisesRegex(RuntimeError,'ICT did not recover'):
                run_batch(b,Event(),path,targets=[name])
            saved=json.loads(path.read_text())
        self.assertEqual(saved['ict_by_magnet'][name]['reference_ict'],100)
        self.assertEqual(saved['ict_by_magnet'][name]['minimum_ict'],80)
        self.assertEqual(b.settings,b.orig)

    def test_narrow_precise_scan_accepted_without_widening(self):
        b=Beam();name='QM3R.2';origin=b.orig[name]
        b.quadrupoles[name]['limits_A']=[origin-.06,origin+.06]
        with TemporaryDirectory() as d:
            data=run_batch(b,Event(),Path(d)/'run.json',targets=[name])
        self.assertEqual(len(data['attempts']),1)
        session=data['sessions'][0]
        np.testing.assert_allclose(np.diff([r['current_A'] for r in session['rows']]),.03)
        np.testing.assert_allclose(session['fit']['beta_m'],4*np.pi*np.array([2.,1.]))
        self.assertEqual(data['range_adjustments'],[])
        self.assertEqual(b.settings,b.orig)

    def test_loss_then_poor_y_precision_widens_free_side_only(self):
        b=Beam();name='QM3R.2';origin=b.orig[name];read=b.metadata;tunes=b.measure_tunes
        def loss(pv):
            result=read(pv)
            if b.active==name and b.settings[name]>origin+.03:result['value']=79.9
            return result
        def noisy(cancel):
            result=tunes(cancel)
            # Fixed resolution: a larger excursion resolves the vertical slope.
            result['tunes'][1]=round(result['tunes'][1],4)
            return result
        b.metadata=loss;b.measure_tunes=noisy
        with TemporaryDirectory() as d:
            data=run_batch(b,Event(),Path(d)/'run.json',targets=[name],
                           full_span_A=.12,use_presets=False,max_relative_error=.15)
        rejected=next(a for a in data['attempts'] if a.get('reason')=='ICT below 80%')
        cap=(rejected['rejected_A']+origin)/2
        self.assertTrue(data['range_adjustments'])
        first=data['range_adjustments'][0]
        self.assertIn('Y',first['reason'])
        self.assertLess(first['range_A'][0],first['requested_A'][0])
        for change in data['range_adjustments']:
            self.assertLessEqual(change['range_A'][1],cap)
        self.assertTrue(np.all(data['sessions'][0]['fit']['relative_standard_error']<=.15))
        self.assertEqual(b.settings,b.orig)

    def test_nonflat_noisy_slope_uses_selected_relative_error_limit(self):
        from Knobs.DRTuning.qmod_xsr import assess_beta_fit
        rows=[dict(k1l=k,tunes=[.28+k,.37-k+noise]) for k,noise in
              zip(np.linspace(-.001,.001,5),[0.,.0005,-.0005,.0005,0.])]
        strict,reason=assess_beta_fit(rows,.20)
        self.assertGreater(strict['relative_standard_error'][1],.20)
        self.assertIn('Y beta relative error',reason)
        self.assertNotIn('X',reason)
        self.assertEqual(assess_beta_fit(rows,.50)[1],'')

    def test_flat_tunes_or_strength_at_range_limit(self):
        for flat_strength in (True,False):
            with self.subTest(flat_strength=flat_strength), TemporaryDirectory() as d:
                b=Beam();name='QM3R.2';origin=b.orig[name]
                b.quadrupoles[name]['limits_A']=[origin-.06,origin+.06]
                if flat_strength:
                    b.quadrupole_k1l=lambda n,v:0.
                else:
                    b.measure_tunes=lambda cancel:dict(tunes=[.283,.373])
                path=Path(d)/'run.json'
                with self.assertRaisesRegex(ValueError,'K1L span' if flat_strength else 'slope unresolved'):
                    run_batch(b,Event(),path,targets=[name])
                saved=json.loads(path.read_text())
                self.assertEqual(saved['status'],'interrupted')
                self.assertEqual(saved['sessions'],[])
                attempt=saved['attempts'][-1]
                if flat_strength:
                    self.assertEqual(b.writes,[])
                    self.assertNotIn('starting_tune',attempt)
                    self.assertEqual(attempt['planned_k1l'],[0.]*5)
                else:
                    self.assertEqual(len(attempt['rows']),5)
                self.assertEqual(b.settings,b.orig)

    def test_plateau_windows_do_not_acquire_beam_points(self):
        b=Beam();name='QM7R.2';origin=b.orig[name]
        b.quadrupole_k1l=lambda n,v:.001*min(v,origin-.07)
        def tunes(cancel):
            k=b.quadrupole_k1l(name,b.settings[name])
            return dict(tunes=[.283+2*k,.373-k])
        b.measure_tunes=tunes
        with TemporaryDirectory() as d:
            data=run_batch(b,Event(),Path(d)/'run.json',targets=[name],use_presets=False,full_span_A=.04)
        self.assertEqual(len(data['attempts']),1)
        attempt=data['attempts'][0]
        self.assertLess(max(attempt['planned_current_A']),origin-.07)
        self.assertEqual(len(set(attempt['planned_k1l'])),5)
        self.assertEqual(data['status'],'complete')
        self.assertEqual(len(data['sessions'][0]['rows']),5)
        self.assertEqual(b.orig,b.settings)

    def test_identical_readbacks_after_nonflat_plan_do_not_repeat_scan(self):
        b=Beam();name='QM7R.2';origin=b.orig[name]
        b.quadrupole_current=lambda n:b.orig[n]
        with TemporaryDirectory() as d:
            path=Path(d)/'run.json'
            run_batch(b,Event(),path,targets=[name],use_presets=False,full_span_A=.02)
            saved=json.loads(path.read_text())
        self.assertEqual(len(saved['attempts']),1)
        self.assertEqual(saved['status'],'complete')
        self.assertIn('five distinct measured K1L',saved['skipped'][0]['reason'])
        self.assertEqual(saved['sessions'],[])
        attempt=saved['attempts'][0]
        self.assertGreater(np.ptp(attempt['planned_k1l']),0)
        self.assertEqual([r['current_A'] for r in attempt['rows']],[origin]*5)
        self.assertEqual(b.orig,b.settings)

    def test_qm7_skip_continues_and_fits_only_completed_magnets(self):
        names=['QM3R.2','QM7R.2','QM4R.2','QM5R.2','QM6R.2']
        b=Beam();cal=b.quadrupole_k1l
        b.quadrupole_k1l=lambda n,v:0. if n=='QM7R.2' else cal(n,v)
        with TemporaryDirectory() as d:
            path=Path(d)/'run.json';seen=[]
            def recorded(record):
                self.assertEqual(b.settings,b.orig)
                saved=json.loads(path.read_text())
                self.assertEqual(len(saved['sessions'])+len(saved['skipped']),len(seen)+1)
                seen.append(record['name'])
            data=run_batch(b,Event(),path,targets=names,on_magnet=recorded)
        self.assertEqual(seen,names)
        accepted=[n for n in names if n!='QM7R.2']
        self.assertEqual([r['name'] for r in data['sessions']],accepted)
        self.assertEqual([r['name'] for r in data['skipped']],['QM7R.2'])
        for axis in ('x','y'):self.assertEqual(set(data['sr_beta'][axis]['names']),set(accepted))

    def test_qm7_restore_failure_stops_batch(self):
        b=Beam();b.quadrupole_current=lambda n:b.orig[n]
        def fail(n,v):raise RuntimeError('Restoration failed')
        b.restore_quadrupole_current=fail
        with TemporaryDirectory() as d:
            path=Path(d)/'run.json'
            with self.assertRaisesRegex(RuntimeError,'Restoration failed'):
                run_batch(b,Event(),path,targets=['QM7R.2','QM4R.2'],use_presets=False,full_span_A=.02)
            self.assertEqual(json.loads(path.read_text())['skipped'],[])
        self.assertEqual({n for n,_ in b.writes},{'QM7R.2'})

    def test_additional_family_targets_and_full_span(self):
        from Knobs.DRTuning.qmod_reference import BATCH_TARGETS,FAMILY_TARGETS,REFERENCE
        self.assertEqual([len(v) for v in FAMILY_TARGETS.values()],[28,26,23,23])
        self.assertEqual(len(set(BATCH_TARGETS)),100)
        transport=json.loads(REFERENCE.read_text())
        for axis in ('x','y'):
            self.assertEqual([r['name'] for r in transport['planes'][axis]['bpms']],list(BATCH_TARGETS))
        names=['QF1R.28','QF2R.26','QM23R.1','QM23R.2','QM3R.2']
        b=Beam()
        for n in names:
            b.orig[n]=.5
            b.settings[n]=.5
            b.quadrupoles[n]={'set':n,'limits_A':[-5,5]}
        with TemporaryDirectory() as d:
            data=run_batch(b,Event(),Path(d)/'run.json',targets=names,full_span_A=4.,use_presets=False,fit_xsr=False)
        self.assertEqual(data['targets'],names)
        self.assertEqual({s['name'] for s in data['sessions']},set(names))
        self.assertTrue(all(r==[-1.5,2.5] for r in data['limited_ranges_A'].values()))
        self.assertFalse(data['fit_xsr'])
        self.assertNotIn('sr_beta',data)
        self.assertEqual(b.orig,b.settings)

    def test_starting_resonance_blocks_first_write(self):
        for qx,order in ((.5,2),(1/3,3)):
            with self.subTest(order=order), TemporaryDirectory() as d:
                b=Beam();path=Path(d)/'guard.json'
                b.measure_tunes=lambda cancel:dict(tunes=[qx,.381])
                with self.assertRaisesRegex(ValueError,'starting tune'):
                    run_batch(b,Event(),path)
                self.assertEqual(b.writes,[])
                self.assertEqual(json.loads(path.read_text())['attempts'][0]['resonance_at_start']['order'],order)

    def test_predicted_crossing_shrinks_range_without_command(self):
        with TemporaryDirectory() as d:
            b=Beam();path=Path(d)/'guard.json'
            def tunes(cancel):
                delta=sum(b.settings[n]-b.orig[n] for n in b.settings)
                return dict(tunes=[.324+.012*delta,.42-.001*delta])
            b.measure_tunes=tunes
            data=run_batch(b,Event(),path)
            self.assertEqual(data['resonance_orders'],[1,2,3])
            self.assertEqual(data['status'],'complete')
            self.assertEqual(b.settings,b.orig)
            rejected=[(a['name'],p) for a in data['attempts'] for p in a['points']
                      if p.get('command_sent') is False and 'resonance' in p]
            self.assertTrue(rejected)
            self.assertTrue(any(p['resonance']['order']==3 for _,p in rejected))
            for name,p in rejected:
                self.assertNotIn((name,p['target_A']),b.writes)
            self.assertTrue(all(len(s['rows'])==5 for s in data['sessions']))

    def test_measured_pilot_approach_restores_and_retries(self):
        with TemporaryDirectory() as d:
            b=Beam();path=Path(d)/'guard.json';read=b.measure_tunes
            direction=None
            def unexpected(cancel):
                nonlocal direction
                result=read(cancel)
                offset=b.settings['QM3R.2']-b.orig['QM3R.2']
                if b.active=='QM3R.2' and abs(offset)>.04:
                    if direction is None:direction=np.sign(offset)
                    if direction*offset>0:result['tunes'][0]=1/3
                return result
            b.measure_tunes=unexpected
            data=run_batch(b,Event(),path,max_order=4)
            rejected=next(a for a in data['attempts'] if a.get('reason')=='measured resonance approach')
            self.assertTrue(rejected['points'][-1]['tune_probe'])
            self.assertEqual(rejected['points'][-1]['tunes'][0],1/3)
            low,high=data['sessions'][0]['range_A']
            self.assertFalse(low<=rejected['rejected_A']<=high)
            self.assertEqual(b.settings,b.orig)

    def test_a_crossing_between_two_clear_endpoints_is_detected(self):
        from Knobs.DRTuning.tune_resonance import resonance_on_path
        self.assertIsNone(resonance_on_path((.245,.39),(.255,.39),.001))
        hit=resonance_on_path((.32,.41),(.35,.41),.001)
        self.assertEqual((hit['order'],hit['m'],hit['p'],hit['distance']),(3,3,1,0.))
    def test_tune_failure_restores_and_stops(self):
        with TemporaryDirectory() as d:
            path=Path(d)/'run.json';b=Beam();b.fail=True
            with self.assertRaises(TimeoutError):run_batch(b,Event(),path)
            self.assertEqual(b.orig,b.settings)
            self.assertEqual({n for n,v in b.writes},{'QM3R.2'})
            self.assertEqual(json.loads(path.read_text())['status'],'interrupted')
