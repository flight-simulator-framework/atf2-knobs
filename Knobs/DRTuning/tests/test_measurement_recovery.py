"""Faults during a real scan loop, using simulated readbacks and Qt controls."""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PyQt6.QtWidgets import QApplication
from Knobs.DRCorrection.backends import DemoBackend
from Knobs.DRTuning.gui import TuningSession
from Knobs.DRTuning.qmod_xsr import run_batch
from Knobs.DRTuning.tests.test_qmod_xsr import Beam


class MeasurementRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def until(self,condition):
        deadline=time.monotonic()+8
        while not condition():
            self.app.processEvents()
            if time.monotonic()>=deadline:self.fail('Worker did not reach expected state')
            time.sleep(.005)
        self.app.processEvents()

    def test_invalid_ict_resume_or_save_after_two_points(self):
        for end in (False,True):
            with self.subTest(end=end), tempfile.TemporaryDirectory() as tmp:
                b=Beam()
                w=TuningSession(DemoBackend())
                path=Path(tmp)/'qmod.json'
                fault=False
                injected=False
                done=[]
                measured=[]
                names=['QM3R.2','QM4R.2']
                def points(name,rows):
                    nonlocal fault,injected
                    if not injected and name==names[1] and len(rows)==2:
                        fault=injected=True
                read=b.metadata
                def metadata(pv):
                    sample=read(pv)
                    if fault:sample['value']=float('nan')
                    return sample
                b.metadata=metadata
                def work(progress):
                    return run_batch(b,w.service.cancel,path,progress,targets=names,
                                     on_points=points,on_magnet=lambda r:measured.append(r['name']),
                                     **w.qmod.beta_fit_options())
                try:
                    w.start(work,done.append,monitor_rf=False)
                    self.until(lambda:w._measurement_reply is not None)
                    first=json.loads(path.read_text())
                    rows=first['attempts'][-1]['rows']
                    self.assertEqual((first['status'],len(rows),measured),('paused',2,names[:1]))
                    self.assertEqual(b.settings,b.orig)
                    self.assertTrue(w.resume_button.isEnabled())
                    self.assertFalse(w.save_end_button.isHidden())
                    self.assertIn('Invalid DR ICT',w.operation_status.text())
                    writes=list(b.writes)
                    w.resume_button.click()  # still invalid: pause again before a probe
                    self.until(lambda:w._measurement_reply is not None)
                    self.assertEqual(b.writes,writes)
                    self.assertEqual(measured,names[:1])
                    fault=False
                    if end:w.save_end_button.click()
                    else:w.resume_button.click()
                    self.until(lambda:w.task.isFinished() and w.tabs.isEnabled())
                    saved=json.loads(path.read_text())
                    self.assertEqual(b.settings,b.orig)
                    self.assertFalse(w._failed,w.messages.toPlainText())
                    self.assertTrue(w.save_end_button.isHidden())
                    if end:
                        self.assertEqual(saved['status'],'saved_and_ended')
                        self.assertIn('Saved and ended',w.operation_status.text())
                        self.assertEqual(saved['sessions'],first['sessions'])
                        self.assertEqual(saved['attempts'][-2]['rows'],rows)
                        self.assertEqual(b.writes,writes)
                    else:
                        self.assertEqual(saved['status'],'complete')
                        self.assertEqual(measured,names)
                        self.assertEqual(saved['sessions'][0],first['sessions'][0])
                        accepted=saved['sessions'][1]['rows']
                        self.assertEqual(len(accepted),5)
                        self.assertTrue(all(r in accepted for r in rows))
                        self.assertTrue(done)
                finally:
                    w.service.cancel.set()
                    if w.task:w.task.wait(8000)
                    w.close()
                    self.app.processEvents()
