"""Faults during a real scan loop, using simulated readbacks and Qt controls."""
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PyQt6.QtWidgets import QApplication,QLabel,QPushButton
from Knobs.DRCorrection.backends import DemoBackend
from Knobs.DRCorrection.core import CorrectionService, Options
from Knobs.DRTuning.dispersion_archive import measure_and_archive
from Knobs.DRTuning.dr_ict import DRICT,DRICTTrip
from Knobs.DRTuning.gui import TuningSession
from Knobs.DRTuning.optics import QModService
from Knobs.DRTuning.qmod_xsr import run_batch
from Knobs.DRTuning.tests.test_qmod_xsr import Beam
from Knobs.DRTuning.tests.test_tuning import QuadFixture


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

    def test_ict_counts_distinct_consecutive_updates_and_restarts_recovery_clock(self):
        b=Beam()
        b.profile={'update_timeout_s':15.}
        samples=iter([(1,70),(1,70),(2,70),(3,80),(4,0),(5,float('nan')),(6,79)])
        def read(_):
            stamp,value=next(samples)
            return dict(timestamp=stamp,value=value)
        b.metadata=read
        guard=DRICT(b,threading.Event())
        self.assertEqual(guard.good(80),dict(timestamp=3,value=80,preceding_bad_updates=2))
        with self.assertRaises(DRICTTrip) as trip:
            guard.good(80)
        self.assertEqual(trip.exception.minimum,80)
        ready=guard.recovery_check(80)
        samples=iter([(7,80),(8,80),(9,79),(10,80),(10,80),(11,81),(12,82),(13,80)])
        with patch('Knobs.DRTuning.dr_ict.time.monotonic',side_effect=[1.,5.9,6.,7.,12.,12.1,15.,17.2]):
            self.assertEqual([ready() for _ in range(8)],[False]*7+[True])

    def test_two_low_updates_repeat_tune_without_pausing_or_changing_grid(self):
        b=Beam()
        read_tunes,read_ict=b.measure_tunes,b.metadata
        injected_at=[]
        tune_currents=[]
        bad=0
        def tunes(cancel):
            nonlocal bad
            current=b.settings['QM3R.2']
            tune_currents.append(current)
            if b.active and not injected_at:
                injected_at.append(current)
                bad=2
            return read_tunes(cancel)
        def metadata(pv):
            nonlocal bad
            sample=read_ict(pv)
            if bad:
                sample['value']=70
                bad-=1
            return sample
        b.metadata,b.measure_tunes=metadata,tunes
        with tempfile.TemporaryDirectory() as tmp:
            result=run_batch(b,threading.Event(),Path(tmp)/'qm.json',targets=['QM3R.2'],on_trouble=self.fail)
        self.assertEqual(tune_currents.count(injected_at[0]),2)
        self.assertEqual(len(result['attempts']),1)
        self.assertEqual(len(result['sessions'][0]['rows']),5)

    def test_confirmed_low_probe_restores_and_preserves_narrower_range_on_resume(self):
        b=Beam()
        name='QM3R.2'
        origin=b.orig[name]
        metadata=b.metadata
        def low_on_upper_side(pv):
            sample=metadata(pv)
            if b.settings[name]>origin+.06:sample['value']=79.
            return sample
        b.metadata=low_on_upper_side
        pauses=[]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'qm.json'
            def pause(reason,*,recovery_check):
                self.assertEqual(b.settings,b.orig)
                saved=json.loads(path.read_text())
                pauses.append(saved['attempts'][-1]['rejected_A'])
                self.assertFalse(recovery_check())
            result=run_batch(b,threading.Event(),path,targets=[name],full_span_A=.2,use_presets=False,on_trouble=pause)
        self.assertEqual(len(pauses),1)
        self.assertLess(result['sessions'][0]['range_A'][1],pauses[0])
        self.assertEqual(len(result['sessions'][0]['rows']),5)

    def test_orbit_response_retries_second_magnet_after_restoration(self):
        b=DemoBackend()
        service=CorrectionService(b)
        options=Options(plane='y',fixed_actuators=tuple(b.vcorrectors[2:]),adaptive_probe=False)
        first,second=b.vcorrectors[:2]
        baseline=b.snapshot()
        read=b.orbit
        injected=False
        def orbit():
            nonlocal injected
            if not injected and b.currents[second]!=baseline['correctors'][second]:
                injected=True
                raise TimeoutError('BPM timed out')
            return read()
        b.orbit=orbit
        partials=[]
        def pause(partial):
            self.assertEqual(b.snapshot(),baseline)
            self.assertEqual(partial['actuators'],[first])
            self.assertEqual(partial['active_magnet'],second)
            partials.append(partial)
        service.on_response_trouble=pause
        data=service.acquire('orbit',options)
        self.assertEqual(len(partials),1)
        self.assertEqual(data['actuators'],[first,second])
        self.assertEqual(b.snapshot(),baseline)

    def test_single_quadrupole_retries_only_failed_point(self):
        backend=QuadFixture()
        service=QModService(backend,threading.Event())
        name='QF1R.1'
        recorded=[]
        read=backend.measure_tunes
        def tunes(**kwargs):
            recorded.append(backend.q[name])
            if len(recorded)==2:raise TimeoutError('Tune monitor')
            return read(**kwargs)
        backend.measure_tunes=tunes
        pauses=[]
        def pause(reason,record):
            self.assertEqual(backend.q[name],1.)
            self.assertEqual([r['current_A'] for r in record['rows']],[.8])
            pauses.append(reason)
        result=service.scan(name,[.8,1.,1.2],on_trouble=pause)
        self.assertEqual(pauses,['Tune monitor'])
        self.assertEqual(recorded,[.8,1.,1.,1.2])
        self.assertEqual(len(result['rows']),3)
        self.assertEqual(backend.q[name],1.)

    def test_qm_checkpoint_uses_local_recovery_if_output_is_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(Path,'home',return_value=Path(tmp)):
            blocked=Path(tmp)/'unavailable'
            blocked.touch()
            result=run_batch(Beam(),threading.Event(),blocked/'scan.json',targets=['QM3R.2'],on_trouble=self.fail)
            saved=json.loads(Path(result['recovery_file']).read_text())
            self.assertEqual(saved['status'],'complete')
            self.assertEqual(len(saved['sessions'][0]['rows']),5)

    def test_reopen_saved_partial_quadrupole_points(self):
        rows=[dict(current_A=v,k1l=.01*v,tunes=[.2+v*.001,.3-v*.001]) for v in (.8,1.,1.2)]
        name='QF1R.1'
        window=TuningSession(QuadFixture())
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'partial.json'
                path.write_text(json.dumps(dict(schema='dr-qmod-partial-1',status='saved_and_ended',name=name,rows=rows)))
                window.qmod.load_results(path)
            points=window.qmod.points[name]
            self.assertEqual(points[:3],rows)
            self.assertTrue(all(p['current_A'] is None for p in points[3:]))
            self.assertNotIn(name,window.qmod.sessions)
            self.assertIn('Saved and ended',window.qmod.xsr_status.text())
        finally:
            window.close()

    def test_invalid_ict_resume_or_save_after_two_points(self):
        for end in (False,True):
            with self.subTest(end=end), tempfile.TemporaryDirectory() as tmp:
                b=Beam()
                b.profile=dict(update_timeout_s=2.)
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
                    self.assertFalse(w.resume_button.isEnabled())
                    self.assertFalse(w.save_end_button.isHidden())
                    self.assertIn('Invalid DR ICT',w.operation_status.text())
                    box=w._pause_popup
                    self.assertTrue(box.isVisible())
                    self.assertTrue(any('Invalid DR ICT' in label.text() and str(path) in label.text()
                                        for label in box.findChildren(QLabel)))
                    popup_resume=box.findChild(QPushButton,'popupResume')
                    w.show_rf_pause(None,'RF power low')
                    self.assertFalse(popup_resume.isEnabled())
                    popup_resume.click()
                    self.assertIsNotNone(w._measurement_reply)
                    w.show_rf_pause(None,'')
                    self.assertFalse(popup_resume.isEnabled())
                    self.assertFalse(w.resume_button.isEnabled())
                    self.assertIn('Invalid DR ICT',w.operation_status.text())
                    writes=list(b.writes)
                    w.resume_button.click()
                    self.until(lambda:w._measurement_reply is not None)
                    self.assertEqual(b.writes,writes)
                    self.assertEqual(measured,names[:1])
                    self.assertTrue(w._pause_popup.isVisible())
                    recovery_start=time.monotonic()
                    if end:
                        next(button for button in box.findChildren(QPushButton) if button.text()=='Save and end').click()
                    else:
                        box.reject()
                        fault=False
                    self.until(lambda:w.task.isFinished() and w.tabs.isEnabled())
                    saved=json.loads(path.read_text())
                    self.assertEqual(b.settings,b.orig)
                    self.assertFalse(w._failed,w.messages.toPlainText())
                    self.assertTrue(w.save_end_button.isHidden())
                    self.assertIsNone(w._pause_popup)
                    if end:
                        self.assertEqual(saved['status'],'saved_and_ended')
                        self.assertIn('Saved and ended',w.operation_status.text())
                        self.assertEqual(saved['sessions'],first['sessions'])
                        self.assertEqual(saved['attempts'][-1]['rows'],rows)
                        self.assertEqual(b.writes,writes)
                    else:
                        self.assertGreaterEqual(time.monotonic()-recovery_start,5.)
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

    def test_manual_qm_pause_restores_then_resumes_from_popup(self):
        b=Beam()
        w=TuningSession(DemoBackend())
        acquired,release=threading.Event(),threading.Event()
        def points(name,rows):
            if len(rows)==2 and not acquired.is_set():
                acquired.set()
                if not release.wait(5):raise AssertionError('Pause request timed out')
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'qm.json'
                def work(progress):
                    return run_batch(b,w.service.cancel,path,progress,targets=['QM3R.2'],on_points=points,
                                     pause_requested=w.service.pause_requested,**w.qmod.beta_fit_options())
                w.start(work,lambda _:None,pausable=True,monitor_rf=False)
                self.until(acquired.is_set)
                w.pause_button.click()
                release.set()
                self.until(lambda:w._pause_popup is not None)
                self.assertEqual(b.settings,b.orig)
                saved=json.loads(path.read_text())
                rows=saved['attempts'][-1]['rows']
                self.assertEqual((saved['status'],len(rows)),('paused',2))
                w._pause_popup.findChild(QPushButton,'popupResume').click()
                self.until(lambda:w.task.isFinished() and w.tabs.isEnabled())
                saved=json.loads(path.read_text())
                self.assertEqual(saved['status'],'complete')
                self.assertTrue(all(r in saved['sessions'][0]['rows'] for r in rows))
        finally:
            release.set();w.service.cancel.set()
            if w.task:w.task.wait(5000)
            w.close()

    def test_standalone_dispersion_keeps_frames_and_checks_rf_before_retry(self):
        backend=DemoBackend()
        reader=CorrectionService(backend)
        backend.profile={'rf':{'tolerance_hz':.25}}
        states=iter([TimeoutError('RF unavailable'), 0., 2., .1])
        def read_rf():
            value=next(states)
            if isinstance(value,Exception):raise value
            return {'enabled':True,'offset_hz':0.,'read_hz':value}
        backend.frequency_state=read_rf
        attempts=[]
        def measure():
            attempts.append(1)
            reader.dispersion_point_saved({'rf_offset_hz':0.})
            if len(attempts)==1:raise TimeoutError('BPM timeout')
            return {'fit':1}
        with tempfile.TemporaryDirectory() as directory:
            pauses=[]
            def pause(message):
                path,=Path(directory).glob('*.json')
                self.assertEqual(json.loads(path.read_text())['status'],'paused')
                pauses.append(message)
            _,path=measure_and_archive(reader,Options(),'vertical',directory,measure,on_trouble=pause)
            record=json.loads(path.read_text())
            self.assertEqual(len(pauses),3)
            self.assertEqual(len(attempts),2)
            self.assertEqual(record['status'],'complete')
            self.assertEqual(record['interrupted_attempts'][1]['frames'],[{'rf_offset_hz':0.}])
