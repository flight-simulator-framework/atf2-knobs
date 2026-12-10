from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from Knobs.DRCorrection.backends import DemoBackend
from Knobs.DRCorrection.core import Cancelled,CorrectionService,Options
from Knobs.DRTuning.dispersion_archive import measure_and_archive
from Knobs.DRTuning.zv_checkpoint import open_zv_checkpoint
from Knobs.DRTuning.zv_rf_scan import measure_all_zvs


class ResumeTests(unittest.TestCase):
    def test_full_and_selected_scan_resume_inside_rf_block(self):
        for full in (True, False):
            with self.subTest(full=full), tempfile.TemporaryDirectory() as directory:
                b=DemoBackend()
                baseline=b.snapshot()
                chosen=b.vcorrectors[:3]
                opt=Options(bpm_samples=2,selection_method='all' if full else 'greedy',
                            fixed_actuators=tuple(b.vcorrectors[3:]),frequency_change_khz=4.)
                proposal=dict(mode='dispersion',options=dict(asdict(opt),response_source='rftrack_nominal'),
                              selected=chosen,backend_id=b.identity,actuators=b.vcorrectors,baseline=baseline)
                def measure(service,progress,checkpoint=None):
                    if full:return measure_all_zvs(service,opt,progress,checkpoint=checkpoint)
                    return service.measure_selected_zvs(proposal,progress,group_rf=True,checkpoint=checkpoint)
                reference=measure(CorrectionService(b),lambda *_:None)
                first=CorrectionService(b)
                def cancel(pct,msg):
                    if b.offset<0 and chosen[1]+' (' in msg:first.cancel.set()
                path=Path(directory)/'zv.checkpoint.sqlite'
                with open_zv_checkpoint(path,dict(options=asdict(opt))) as db:
                    with self.assertRaises(Cancelled):measure(first,cancel,db)
                self.assertEqual(b.snapshot(),baseline)
                with open_zv_checkpoint(path) as db:
                    tx=db.get('state')['transaction']
                    self.assertEqual(list(tx['partial']['pairs']),chosen[:1])
                    self.assertEqual(len(tx['blocks']),1)
                    b.currents[chosen[0]]=.2
                    with patch.object(b,'write',side_effect=AssertionError), self.assertRaisesRegex(ValueError,'Settings changed|settings, ZVs'):
                        measure(CorrectionService(b),lambda *_:None,db)
                    b.currents[chosen[0]]=0.
                    writes=[]
                    original=b.write
                    def record(kind,names,values):
                        writes.append((b.offset,names[0]))
                        original(kind,names,values)
                    with patch.object(b,'write',side_effect=record):
                        result=measure(CorrectionService(b),lambda *_:None,db)
                    self.assertFalse(any(offset==0. for offset,n in writes))
                    self.assertNotIn((-2000.,chosen[0]),writes)
                    np.testing.assert_allclose(reference['full_response'],result['full_response'])
                    self.assertEqual(len(result['baseline_orbit_measurements']),3)
                    self.assertEqual(b.snapshot(),baseline)

    def test_resume_adaptive_retry_keeps_strong_column_and_cached_nominal_pair(self):
        b=DemoBackend()
        strong,weak=b.vcorrectors[:2]
        b.dispr[:,0]=20.
        b.dispr[:,1]=4.
        b.orm['y'][:,0]=.001
        b.orm['y'][:,1]=1.
        opt=Options(selection_method='all',frequency_change_khz=4.,bpm_samples=10,
                    adaptive_probe=True,fixed_actuators=tuple(b.vcorrectors[2:]))
        orbit=b.orbit
        def sample():
            frame=orbit()
            frame['y']+=.0005*(-1 if b.acquisitions%2 else 1)
            return frame
        with tempfile.TemporaryDirectory() as directory, patch.object(b,'orbit',side_effect=sample):
            path=Path(directory)/'adaptive.checkpoint.sqlite'
            service=CorrectionService(b)
            def stop(pct,msg):
                if 'retry 2' in msg:service.cancel.set()
            with open_zv_checkpoint(path,dict(options=asdict(opt))) as db, self.assertRaises(Cancelled):
                measure_all_zvs(service,opt,stop,checkpoint=db)
            with open_zv_checkpoint(path) as db, patch.object(b,'write',wraps=b.write) as writes:
                state=db.get('state')
                self.assertEqual(list(state['columns']),[strong])
                self.assertEqual(list(state['cached']),[weak])
                data=measure_all_zvs(CorrectionService(b),opt,lambda *_:None,checkpoint=db)
                self.assertEqual({name for call in writes.call_args_list for name in call.args[1]},{weak})
                self.assertTrue(data['probe_history'][-1]['nominal_reused'])
                np.testing.assert_allclose(data['response'][:96],b.dispr[:,:2],atol=1.e-9)

    def test_standalone_partial_json_restores_rf(self):
        with tempfile.TemporaryDirectory() as directory:
            b=DemoBackend();service=CorrectionService(b);opt=Options(bpm_samples=2)
            original=b.orbit
            def stop():
                if b.offset:raise Cancelled('stop at second frequency')
                return original()
            with patch.object(b,'orbit',side_effect=stop), self.assertRaises(Cancelled):
                measure_and_archive(service,opt,'vertical',directory,lambda:service.observe_current_beam('dispersion',opt))
            path,=Path(directory).glob('dispersion_measurement_vertical_*.json')
            record=json.loads(path.read_text())
            self.assertEqual(record['status'],'interrupted')
            self.assertEqual([f['rf_offset_hz'] for f in record['frames']],[0.])
            self.assertNotIn('full_measured',record)
            self.assertEqual(b.offset,0.)
