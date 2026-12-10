import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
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
        if self.fail and abs(self.settings[self.active]-self.orig[self.active])>.1:raise TimeoutError('tune')
        k=self.quadrupole_k1l(self.active,self.settings[self.active])
        return dict(tunes=[.3+2*k,.4-k])
    def quadrupole_k1l(self,n,v):return v*.001
    def quadrupole_field_check(self,*_):return None

class BatchTests(unittest.TestCase):
    def test_batch(self):
        with TemporaryDirectory() as d:
            path=Path(d)/'run.json';b=Beam()
            seen=[]
            def tune(name,current,pair):
                self.assertEqual(name,b.active)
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
    def test_tune_failure_restores_and_stops(self):
        with TemporaryDirectory() as d:
            path=Path(d)/'run.json';b=Beam();b.fail=True
            with self.assertRaises(TimeoutError):run_batch(b,Event(),path)
            self.assertEqual(b.orig,b.settings)
            self.assertEqual({n for n,v in b.writes},{'QM3R.2'})
            self.assertEqual(json.loads(path.read_text())['status'],'interrupted')
