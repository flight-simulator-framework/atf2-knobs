import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import numpy as np
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication

from Knobs.DRTuning.beamtime_agent import BeamtimeEnsemble, COILS, read_snapshot
from Knobs.DRTuning.beamtime_agent_gui import BeamtimePanel


class BeamtimeTests(unittest.TestCase):
    def setUp(self):
        self.e=BeamtimeEnsemble()
        self.run_data=self.e.session('test')

    def test_paired_replay_and_unseen_coil(self):
        e,run=self.e,self.run_data
        w,_=e.posterior(run)
        rows=e.probes(run,w,[0.,0.],.1,.06)
        self.assertEqual(max(rows,key=lambda r:r['separation'])['coil'],COILS[0])
        self.assertAlmostEqual(rows[0]['top_median_um'],.066185,places=5)
        i=np.flatnonzero(e.ids==2060)[0]
        for n,row in enumerate(rows):
            points=row['points']
            widths=e.predict(run,points)[:,i,0]
            run['observations'].append(dict(points=[dict(offset_A=a,xsr_um=float(b)+1.5) for a,b in zip(points,widths)],
                                            contrast_uncertainty_um=.025,holdout=bool(n)))
            updated,checks=e.posterior(run)
            if not n:
                self.assertGreater(updated[i],w[i])
                fitted=updated
            else:
                np.testing.assert_allclose(updated,fitted)
                self.assertLess(abs(checks[-1]['residual_um']),abs(checks[-1]['measured_um']-checks[-1]['equal_weight_prediction_um']))
        run['observations'][-1]['points'][1]['xsr_um']+=5
        self.assertTrue(e.posterior(run)[1][-1]['outside'])

    def test_live_limits_and_roundoff(self):
        backend=Mock(spec=['skews','read','limits','get'])
        backend.skews=['dr:'+n+'$SKEW' for n in COILS]
        backend.read.return_value=[-6.,-5.]
        backend.limits.return_value=([-6.04,-6.],[-5.,-4.])
        backend.get.return_value=-.0025
        run=self.e.session('live',**read_snapshot(backend))
        weights,_=self.e.posterior(run)
        rows=self.e.probes(run,weights,[0.,0.],.1,.06)
        self.assertAlmostEqual(rows[0]['points'][0][0],-.04)
        self.assertAlmostEqual(rows[0]['points'][1][0],.1)
        with self.assertRaises(ValueError):
            self.e.predict(run,[[-.1,0.]])
        with self.assertRaises(ValueError):
            self.e.predict(run,[[0.,.401]])

    def test_operator_session_save_restore_collision_and_read_only_capture(self):
        app=QApplication.instance() or QApplication([])
        owner=Mock()
        b=owner.backend
        b.identity='epics:test'
        b.skews=list(COILS)
        b.get.return_value=-.0025
        b.limits.return_value=([-10.,-10.],[10.,10.])
        state=np.array([-5.,-4.])
        b.read.side_effect=lambda *_:state.copy()
        b.sample_xsr.return_value=dict(mean=7.,values=np.full(10,7.),timestamps=list(range(10)))
        b.metadata.return_value=dict(value=.6,timestamp=10.)
        owner.service.cancel=threading.Event()
        owner.start.side_effect=lambda work,done,**kw:done(work(None))
        page=BeamtimePanel(owner)
        with TemporaryDirectory() as folder:
            owner.correction_data_directory.return_value=folder
            path=Path(folder)/'beam.json'
            page.snapshot()
            page.charge.setChecked(True)
            state[0]-=.1
            page.capture(0)
            state[0]+=.2
            b.sample_xsr.return_value=dict(mean=7.07,values=np.full(10,7.07),timestamps=list(range(12,22)))
            page.capture(1)
            with patch('Knobs.DRTuning.beamtime_agent_gui.QFileDialog.getSaveFileName',return_value=(str(path),'')):
                page.add()
            raw=path.read_bytes()
            data=json.loads(raw)
            self.assertEqual(len(data['weights_by_id']),67)
            self.assertEqual(data['observations'][0]['points'][0]['charge_snapshot']['BIM:BTE:nparticles']['value'],.6)
            self.assertEqual(page.width[0].value(),0)
            page.new()
            with patch('Knobs.DRTuning.beamtime_agent_gui.QFileDialog.getOpenFileName',return_value=(str(path),'')):
                page.open()
            self.assertEqual(page.history.rowCount(),1)
            self.assertEqual(page.ranking.rowCount(),67)
            page.copy_summary()
            self.assertIn('measured ΔXSR',app.clipboard().text())
            path.write_bytes(raw+b'\n')
            page.undo()
            self.assertEqual(page.history.rowCount(),1)
            self.assertIn('changed',page.feedback.text())
            path.write_bytes(raw)
            page.undo()
            self.assertEqual(json.loads(path.read_bytes())['observations'],[])
            b.put.assert_not_called()
        page.close()

    def test_normal_navigation(self):
        from Knobs.DRTuning.gui import TuningSession
        from Knobs.DRTuning.tests.test_qm_main import MainFixture
        app=QApplication.instance() or QApplication([])
        with TemporaryDirectory() as folder:
            window=TuningSession(MainFixture(),QSettings(str(Path(folder)/'prefs.ini'),QSettings.Format.IniFormat))
            try:
                window.tool_actions['beamtime_agent'].trigger()
                panel=window.beamtime_agent
                self.assertIs(window.tabs.currentWidget(),panel)
                self.assertEqual(panel.active['coil'],'SF1R.1')
                self.assertEqual(panel.ranking.rowCount(),67)
                self.assertFalse(panel.baseline.isEnabled())
            finally:
                window.close()
                app.processEvents()
