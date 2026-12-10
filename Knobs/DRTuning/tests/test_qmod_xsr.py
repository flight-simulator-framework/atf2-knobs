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
            data=run_batch(b,Event(),path,on_tune=tune)
            self.assertEqual(set(name for name,_ in seen),set(PRESETS))
            self.assertGreaterEqual(len(seen),25)
            self.assertEqual(b.orig,b.settings)
            self.assertEqual(data['status'],'complete')
            self.assertEqual(list(PRESETS),[s['name'] for s in data['sessions']])
            for s in data['sessions']:
                self.assertEqual(len(set(r['current_A'] for r in s['rows'])),5)
                self.assertTrue(all(r['after_ict']['value']>=90 for r in s['rows']))
                if s['name']=='QM4R.2':self.assertGreater(s['range_A'][0],-4)
            self.assertEqual([r['name'] for r in data['sr_beta']['y']['monitors']],['SR','SR2'])
            self.assertEqual(json.loads(path.read_text())['status'],'complete')
    def test_clipped_initial_window_expands_inside_supply_limits(self):
        b=Beam();name='QM3R.2';origin=b.orig[name]
        b.quadrupoles[name]['limits_A']=[origin-1.,origin+.02]
        with TemporaryDirectory() as d, patch.dict(PRESETS,{name:(origin-.05,origin+.1)}):
            data=run_batch(b,Event(),Path(d)/'run.json')
        adjustment=data['range_adjustments'][0]
        self.assertEqual(adjustment['name'],name)
        self.assertLess(adjustment['range_A'][0],origin-.05)
        self.assertLessEqual(adjustment['range_A'][1],origin+.02)
        points=[r['current_A'] for r in data['sessions'][0]['rows']]
        self.assertTrue(np.all(np.diff(points)>.04))
        self.assertEqual(b.settings,b.orig)

    def test_loss_on_one_side_widens_only_the_other_side(self):
        b=Beam();name='QM3R.2';origin=b.orig[name];read=b.metadata
        def loss(pv):
            result=read(pv)
            if b.active==name and b.settings[name]>origin+.03:result['value']=70
            return result
        b.metadata=loss
        with TemporaryDirectory() as d, patch.dict(PRESETS,{name:(origin-.08,origin+.09)}):
            data=run_batch(b,Event(),Path(d)/'run.json')
        failed=next(a['rejected_A'] for a in data['attempts'] if a.get('reason')=='ICT below 90%')
        saved=data['sessions'][0]['range_A']
        self.assertLess(saved[0],origin-.08)
        self.assertLessEqual(saved[1],(origin+failed)/2)
        self.assertEqual(data['status'],'complete')
        self.assertEqual(b.settings,b.orig)

    def test_no_five_point_window_reports_limits_without_writing(self):
        b=Beam();name='QM3R.2';origin=b.orig[name]
        b.quadrupoles[name]['limits_A']=[origin-.06,origin+.06]
        with TemporaryDirectory() as d:
            path=Path(d)/'run.json'
            with self.assertRaisesRegex(ValueError,'adjacent spacing > 0.04 A'):
                run_batch(b,Event(),path)
            record=json.loads(path.read_text())['range_adjustments'][-1]
        self.assertEqual(record['allowed_A'],b.quadrupoles[name]['limits_A'])
        self.assertEqual(b.writes,[])

    def test_additional_family_targets_and_full_span(self):
        from Knobs.DRTuning.qmod_reference import BATCH_TARGETS,FAMILY_TARGETS,REFERENCE
        self.assertEqual([len(v) for v in FAMILY_TARGETS.values()],[28,26,23])
        self.assertEqual(len(set(BATCH_TARGETS)),82)
        transport=json.loads(REFERENCE.read_text())
        for axis in ('x','y'):
            self.assertEqual([r['name'] for r in transport['planes'][axis]['bpms']],list(BATCH_TARGETS))
        names=['QF1R.28','QF2R.26','QM23R.1']
        b=Beam()
        for n in names:
            b.orig[n]=.5
            b.settings[n]=.5
            b.quadrupoles[n]={'set':n,'limits_A':[-5,5]}
        with TemporaryDirectory() as d:
            data=run_batch(b,Event(),Path(d)/'run.json',targets=names,full_span_A=4.)
        self.assertEqual(data['targets'],names)
        self.assertEqual({s['name'] for s in data['sessions']},set(names))
        self.assertTrue(all(r==[-1.5,2.5] for r in data['limited_ranges_A'].values()))
        self.assertEqual(data['sr_beta']['y']['names'],names)
        self.assertEqual(b.orig,b.settings)

    def test_starting_resonance_blocks_first_write(self):
        with TemporaryDirectory() as d:
            b=Beam();path=Path(d)/'guard.json'
            b.measure_tunes=lambda cancel:dict(tunes=[1/3,.381])
            with self.assertRaisesRegex(ValueError,'starting tune'):
                run_batch(b,Event(),path)
            self.assertEqual(b.writes,[])
            self.assertEqual(json.loads(path.read_text())['attempts'][0]['resonance_at_start']['order'],3)

    def test_predicted_crossing_shrinks_range_without_command(self):
        with TemporaryDirectory() as d:
            b=Beam();path=Path(d)/'guard.json'
            def tunes(cancel):
                delta=sum(b.settings[n]-b.orig[n] for n in b.settings)
                return dict(tunes=[.324+.012*delta,.42-.001*delta])
            b.measure_tunes=tunes
            data=run_batch(b,Event(),path)
            self.assertEqual(data['status'],'complete')
            self.assertEqual(b.settings,b.orig)
            rejected=[(a['name'],p) for a in data['attempts'] for p in a['points']
                      if p.get('command_sent') is False and 'resonance' in p]
            self.assertTrue(rejected)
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
            data=run_batch(b,Event(),path)
            rejected=next(a for a in data['attempts'] if a.get('reason')=='measured resonance approach')
            self.assertTrue(rejected['points'][-1]['tune_probe'])
            self.assertEqual(rejected['points'][-1]['tunes'][0],1/3)
            low,high=data['sessions'][0]['range_A']
            self.assertFalse(low<=rejected['rejected_A']<=high)
            self.assertEqual(b.settings,b.orig)

    def test_a_crossing_between_two_clear_endpoints_is_detected(self):
        from Knobs.DRTuning.tune_resonance import resonance_on_path
        hit=resonance_on_path((.32,.41),(.35,.41),.001)
        self.assertEqual((hit['order'],hit['m'],hit['p'],hit['distance']),(3,3,1,0.))
    def test_tune_failure_restores_and_stops(self):
        with TemporaryDirectory() as d:
            path=Path(d)/'run.json';b=Beam();b.fail=True
            with self.assertRaises(TimeoutError):run_batch(b,Event(),path)
            self.assertEqual(b.orig,b.settings)
            self.assertEqual({n for n,v in b.writes},{'QM3R.2'})
            self.assertEqual(json.loads(path.read_text())['status'],'interrupted')
