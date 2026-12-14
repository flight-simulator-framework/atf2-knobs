import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import copy
import json
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from Knobs.DRTuning.optics import fit_qmod,phase_beta,QModService
from Knobs.DRTuning.acquisition import TBTController
from Knobs.DRTuning.sr_beta import fit_sr_beta
from Knobs.DRCorrection.backends import DemoBackend


class QuadFixture(DemoBackend):
    def __init__(self):
        super().__init__();self.q={'QF1R.1':1.,'QF2R.1':1.,'QM1R.1':1.,'QM1R.2':1.}
        self.quadrupoles={n:dict(family=f) for n,f in zip(self.q,['QF1R','QF2R','QMTRIM1','QMTRIM2'])}
        self.active='QF1R.1';self.fail=False;self.commands=[]
    def quadrupole_current(self,n):return self.q[n]
    def quadrupole_k1l(self,n,value):return value*.01
    def validate_quadrupole_targets(self,n,v):
        if not np.isfinite(v).all() or np.max(abs(np.asarray(v)))>2:raise ValueError('limit')
    def set_quadrupole_current(self,n,v):
        self.validate_quadrupole_targets(n,[v]);self.q[n]=v;self.active=n;self.commands.append((n,v))
    def measure_tunes(self,cancel=None):
        if self.fail:raise RuntimeError('detector failed')
        k=self.quadrupole_k1l(self.active,self.q[self.active]);return dict(tunes=[.2+8*k/(4*np.pi),.4-3*k/(4*np.pi)])


class OpticsTests(unittest.TestCase):
    def test_qmod_fit_and_covariance(self):
        k=np.linspace(-.001,.001,5);q=np.column_stack([.2+8*k/(4*np.pi),.4-3*k/(4*np.pi)])
        r=fit_qmod(k,q);np.testing.assert_allclose(r['beta_m'],[8,3],rtol=1e-9)
        q[-1]=np.nan;r=fit_qmod(k,q,[True,True,True,True,False]);np.testing.assert_allclose(r['beta_m'],[8,3])
        with self.assertRaises(ValueError):fit_qmod(np.zeros(5),np.zeros((5,2)))
        with self.assertRaises(ValueError):fit_qmod(k,q)
    def test_scan_restores_and_limits_precede_writes(self):
        b=QuadFixture();service=QModService(b,threading.Event());r=service.scan('QF1R.1',[.8,1,1.2])
        self.assertTrue(r['restored']);self.assertEqual(b.q['QF1R.1'],1.);np.testing.assert_allclose(r['fit']['beta_m'],[8,3])
        b.commands=[]
        with self.assertRaises(ValueError):service.scan('QF1R.1',[1,2,3])
        self.assertEqual(b.commands,[])
    def test_scan_restores_on_failure_and_cancel(self):
        b=QuadFixture();b.fail=True;cancel=threading.Event();service=QModService(b,cancel)
        with self.assertRaises(RuntimeError):service.scan('QF1R.1',[.8,1,1.2])
        self.assertEqual(b.q['QF1R.1'],1.)
        b.fail=False
        with self.assertRaisesRegex(RuntimeError,'cancelled'):
            service.scan('QF1R.1',[.8,1,1.2],lambda *_:cancel.set())
        self.assertEqual(b.q['QF1R.1'],1.)
    def test_phase_beta_independent_of_amplitude(self):
        beta=7.;alpha=.4;phi=np.array([.2,.8,1.5]);cot=1/np.tan(phi[1:]-phi[0])
        cal=dict(schema='dr-phase-optics-1',source='independent test',planes={'x':[dict(names=['a','b','c'],m11_m12=((cot+alpha)/beta).tolist(),phase_sign=1)]})
        est=dict(names=['a','b','c'],planes=dict(x=dict(valid=True,phase_rad=phi,valid_bpms=[True]*3),y=dict(valid=False)))
        r=phase_beta(est,cal);self.assertAlmostEqual(r['planes']['x'][0]['beta_m'],beta)
        est['planes']['x']['valid_bpms'][1]=False
        self.assertFalse(phase_beta(est,cal)['planes']['x'][0]['valid'])
    def test_sr_fit_recovers_monitor_beta(self):
        names=['a','b','c','d'];drifts=np.array([0.,1.,2.,3.]);beta=4.;alpha=.2;gamma=(1+alpha*alpha)/beta
        measured=beta-2*alpha*drifts+gamma*drifts**2
        c=dict(schema='dr-sr-beta-1',source='independent test',bpms=[dict(name=n,r11=1.,r12_m=d) for n,d in zip(names,drifts)],monitors=[dict(name='SR',r11=1.,r12_m=1.5)])
        r=fit_sr_beta(names,measured,c);self.assertAlmostEqual(r['monitors'][0]['beta_m'],beta-3*alpha+2.25*gamma,places=6)
        c['bpms']=[dict(name=n,r11=1.,r12_m=0.) for n in names]
        with self.assertRaisesRegex(ValueError,'Degenerate'):fit_sr_beta(names,measured,c)


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.values=dict(mode='Repetitive 3Hz',shot=0,turn=1,generation=12);self.commands=[]
        self.config=dict(completion_confirmed=True,generation_pv='generation',mode_pv='mode',shot_mode_pv='shot',turn_pv='turn',snap_pv='snap',timeout_s=.03,arm_settle_s=0.)
        self.complete=True;self.cancel=threading.Event()
    def get(self,pv):return self.values[pv]
    def put(self,pv,v):
        self.commands.append((pv,v));self.values[pv]=v
        if pv=='snap' and self.complete:self.values['generation']+=1
    def reader(self):return dict(turns=list(range(1,17)))
    def check_restored(self):
        self.assertEqual(self.values['mode'],'Repetitive 3Hz');self.assertEqual(self.values['shot'],0);self.assertEqual(self.values['turn'],1)
    def test_fresh_shot_and_restoration(self):
        r=TBTController(self.get,self.put,self.config).acquire(self.reader,start_turn=30)
        self.assertTrue(r['fresh_acquisition']);self.assertEqual(r['turns'][0],30);self.check_restored()
    def test_unknown_completion_never_writes(self):
        self.config['completion_confirmed']=False
        with self.assertRaises(ValueError):TBTController(self.get,self.put,self.config).acquire(self.reader)
        self.assertEqual(self.commands,[])
    def test_timeout_restores_modes(self):
        self.complete=False
        with self.assertRaises(TimeoutError):TBTController(self.get,self.put,self.config).acquire(self.reader)
        self.check_restored()
    def test_generation_change_during_read_rejected(self):
        def mixed():self.values['generation']+=1;return self.reader()
        with self.assertRaisesRegex(RuntimeError,'generation changed'):TBTController(self.get,self.put,self.config).acquire(mixed)
        self.check_restored()
    def test_reader_failure_and_cancel_restore_modes(self):
        def fail():raise RuntimeError('read failure')
        with self.assertRaises(RuntimeError):TBTController(self.get,self.put,self.config).acquire(fail)
        self.check_restored();self.complete=False;self.cancel.set()
        with self.assertRaisesRegex(RuntimeError,'cancelled'):TBTController(self.get,self.put,self.config).acquire(self.reader,cancel=self.cancel)
        self.check_restored()


class GuiTests(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch
        directory=tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.plot_directory=Path(directory.name)
        override=patch('Knobs.DRTuning.gui.OP_TEMPFILES_DIRECTORY',self.plot_directory)
        override.start();self.addCleanup(override.stop)
    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication
        cls.app=QApplication.instance() or QApplication([])
    def wait(self,window):
        deadline=time.monotonic()+20
        while window.task is not None and window.task.isRunning():
            self.app.processEvents();time.sleep(.01)
            if time.monotonic()>deadline:raise AssertionError('Qt task timeout')
        self.app.processEvents()
    def test_grouped_navigation_and_resizable_dispersion_views(self):
        from Knobs.DRTuning.gui import TuningSession
        window=TuningSession(QuadFixture())
        try:
            window.resize(1440,900);window.show();self.app.processEvents()
            tree=window.navigation
            self.assertEqual([tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount())],
                             ['Dispersion Correction','Beta measurement'])
            self.assertFalse(tree.topLevelItem(1).isExpanded())
            self.assertIs(window.tabs.currentWidget(),window.qm_dispersion)
            tree.setCurrentItem(tree.topLevelItem(0).child(1));self.app.processEvents()
            panel=window.panels['dispersion']
            self.assertIs(window.tabs.currentWidget(),panel)
            self.assertEqual(panel.splitter.widget(0).horizontalScrollBar().maximum(),0)
            before=panel.result_tabs.height()
            panel.result_splitter.setSizes([300,300]);self.app.processEvents()
            self.assertGreater(panel.result_tabs.height(),before)
            self.assertGreaterEqual(panel.plot.height(),230)
            window.resize(850,750);self.app.processEvents()
            self.assertTrue(panel.splitter.views.isVisible())
            panel.splitter.views.setCurrentIndex(1);self.app.processEvents()
            self.assertGreater(panel.plot.width(),450)
            window.open_tool('model')
            self.assertIs(window.tabs.currentWidget(),window.model_panel)
            self.assertIsNone(tree.currentItem())
            tree.setCurrentItem(tree.topLevelItem(1).child(0))
            self.assertIs(window.tabs.currentWidget(),window.tbt)
        finally:window.close()

    def test_calc_pause_resume_and_cancel_controls(self):
        from Knobs.DRTuning.gui import TuningSession
        from PyQt6.QtWidgets import QPushButton
        for choice in ('Resume','Cancel','Save and end'):
            with self.subTest(choice=choice),patch('Knobs.DRTuning.gui.year_directory',return_value=self.plot_directory):
                backend=QuadFixture();window=TuningSession(backend);window.open_tool('orbit');window.show()
                original=backend.orbit;reading=threading.Event();release=threading.Event()
                initial=backend.snapshot()
                def orbit():
                    if not reading.is_set():
                        reading.set()
                        if not release.wait(5):raise RuntimeError('test read timeout')
                    return original()
                backend.orbit=orbit
                try:
                    self.assertFalse(window.pause_button.isEnabled())
                    panel=window.panels['orbit'];panel.options.fixed_actuators=tuple(backend.vcorrectors[2:])
                    panel.calculate();self.assertTrue(reading.wait(5))
                    self.assertTrue(window.pause_button.isEnabled());window.pause_button.click()
                    self.assertEqual(window.pause_button.text(),'Pause')
                    self.assertTrue(window.resume_button.isEnabled())
                    self.assertFalse(window.pause_button.isEnabled())
                    release.set();deadline=time.monotonic()+5
                    while window._pause_popup is None:
                        self.app.processEvents();time.sleep(.01)
                        if time.monotonic()>deadline:self.fail(window.messages.toPlainText())
                    self.assertEqual(backend.snapshot(),initial)
                    self.assertFalse(window.tabs.isEnabled())
                    self.assertTrue(window._pause_popup.isVisible())
                    if choice=='Cancel':window.cancel_button.click()
                    else:next(b for b in window._pause_popup.findChildren(QPushButton) if b.text()==choice).click()
                    self.wait(window)
                    self.assertFalse(window.pause_button.isEnabled())
                    self.assertFalse(window.resume_button.isEnabled())
                    self.assertFalse(window.service.pause_requested.is_set())
                    self.assertEqual(backend.snapshot(),initial)
                    self.assertIsNone(window._pause_popup)
                    if choice=='Resume':self.assertIsNotNone(panel.data,window.messages.toPlainText())
                    else:self.assertIsNone(panel.data)
                    if choice=='Save and end':
                        partial=json.loads(window._response_partial_path.read_text())
                        self.assertEqual(partial['status'],'saved_and_ended')
                        self.assertTrue(partial['orbit_measurements'])
                finally:
                    release.set();window.service.cancel.set();window.service.pause_requested.clear()
                    self.wait(window);window.close()
    def test_ramp_worker_trace_is_available_in_detailed_log(self):
        from Knobs.DRTuning.gui import TuningSession
        from Knobs.DRCorrection.ramp import DeltaRamp
        backend=QuadFixture();backend.ramp=DeltaRamp(None,None,{})
        window=TuningSession(backend);window.show()
        try:
            window.start(lambda progress:backend.ramp.trace('command RAMP:PL1:ONOFF_SW=1'),
                         lambda result:None,label='Test RF trace')
            self.wait(window)
            self.assertIn('DeltaFRamp: command RAMP:PL1:ONOFF_SW=1',window.messages.toPlainText())
            self.assertFalse(window._failed)
        finally:window.close()
    def test_zoom_toolbar_works_during_acquisition(self):
        from Knobs.DRTuning.gui import TuningSession
        backend=QuadFixture()
        backend.profile=dict(getattr(backend,'profile',{}),qmod_tunes={'mode':'pvs'})
        window=TuningSession(backend)
        release=threading.Event()
        try:
            window.open_tool('qf1')
            panel=window.qmod
            window.tabs.setCurrentWidget(panel)
            panel.start_diagram()
            window.start(lambda progress:release.wait(timeout=10),lambda _:None)
            self.assertTrue(window.task.isRunning())
            self.assertFalse(panel.scan_button.isEnabled())
            diagram=panel.tune_diagram
            toolbar=diagram.canvas.toolbar
            self.assertTrue(toolbar.isEnabled())
            self.assertTrue(diagram.canvas.isEnabled())
            toolbar.zoom()
            self.assertTrue(toolbar.mode)
            diagram.axes.set_xlim(.22,.24)
            diagram.axes.set_ylim(.38,.40)
            panel.tune_measured.emit('QF1R.1',.5,[.23,.61])
            self.assertEqual(diagram.axes.get_xlim(),(.22,.24))
            self.assertEqual(diagram.axes.get_ylim(),(.38,.40))
            self.assertIn('Qx',diagram.axes.get_xlabel())
            self.assertIn('Qy',diagram.axes.get_ylabel())
            np.testing.assert_allclose(diagram.latest.get_data(),[[.23],[.39]])
            np.testing.assert_allclose(diagram.history.get_data(),[[.23],[.39]])
            self.assertIn('Qx 0.23000   Qy 0.39000',diagram.axes.get_title())
            for order,collection in enumerate(diagram.axes.collections,1):
                lines=[line for line in diagram.lines if line[0]==order]
                self.assertEqual(len(collection.get_segments()),len(lines))
                for coords,(_,m,n,p,_) in zip(collection.get_segments(),lines):
                    np.testing.assert_allclose(m*coords[:,0]+n*coords[:,1],p,atol=1.e-12)
            # Browse another family while the scan keeps its original worker.
            other=window.qmod
            other.family_tabs.setCurrentIndex(1)
            self.assertEqual(other.family,'qf2')
            self.assertIs(window.tabs.currentWidget(),other)
            self.assertFalse(other.scan_button.isEnabled())
            self.assertFalse(other.point_table.cellWidget(0,4).isEnabled())
            self.assertFalse(other.summary.cellWidget(0,1).isEnabled())
            self.assertTrue(other.selected.isEnabled())
            self.assertTrue(other.summary.isEnabled())
            other.result_tabs.setCurrentWidget(other.plot)
            name=other.selected.currentText()
            rows=[dict(current_A=i,k1l=.001*i,tunes=[.2+.001*i,.4-.001*i]) for i in range(3)]
            panel.fit_points.emit(name,rows)
            self.assertIn('3/5',other.plot.figure._suptitle.get_text())
            self.assertEqual(len(other.plot.figure.axes[0].lines),1)
            self.assertNotIn(name,other.sessions)
            panel.fit_points.emit(name,[])
            self.assertEqual(len(other.plot.figure.axes[0].lines),0)
            toolbar.zoom()
        finally:
            release.set()
            self.wait(window)
            window.close()

    @patch.dict(os.environ, DRTUNING_SAD_EXE='/missing/sad1.exe')
    def test_qmod_magnet_updates_and_saved_partial_fit(self):
        from Knobs.DRTuning.gui import TuningSession
        from Knobs.DRTuning.tests.test_qmod_xsr import Beam
        from Knobs.DRTuning.qmod_xsr import run_batch, PRESETS
        backend=QuadFixture()
        backend.quadrupoles.update({n:dict(family='QMTRIM2') for n in PRESETS})
        window=TuningSession(backend)
        try:
            window.open_tool('qm2')
            panel=window.qmod
            with tempfile.TemporaryDirectory() as temp:
                path=Path(temp)/'scan.json'
                run_batch(Beam(),threading.Event(),path)
                partial=json.loads(path.read_text())
            session=partial['sessions'][0]
            selection=panel.selected.currentText()
            window.qmod.magnet_finished.emit(session)
            png,=self.plot_directory.glob(f"tune_fit_{session['name']}_*.png")
            self.assertTrue(png.read_bytes().startswith(b'\x89PNG'))
            self.assertEqual(panel.selected.currentText(),selection)
            row=next(r for r,n in panel.rows.items() if n==session['name'])
            self.assertAlmostEqual(float(panel.summary.item(row-1,2).text()),session['fit']['beta_m'][0],places=3)
            partial['sessions'].pop()
            partial.pop('sr_beta')
            partial.update(status='interrupted',skipped=[dict(name='QM7R.2',status='skipped',reason='No usable span')])
            self.assertIsNone(panel.xsr_view)
            with tempfile.TemporaryDirectory() as temp:
                result_file=Path(temp)/'partial.json'
                result_file.write_text(json.dumps(partial))
                panel.load_results(result_file)
            self.assertFalse(list(self.plot_directory.glob('xsr_beta_fit_*.png')))
            panel.show_batch(partial,update_magnets=False)
            xsr_png,=self.plot_directory.glob('xsr_beta_fit_*.png')
            self.assertTrue(xsr_png.read_bytes().startswith(b'\x89PNG'))
            skipped_row=next(r for r,n in panel.rows.items() if n=='QM7R.2')
            self.assertEqual(panel.summary.item(skipped_row-1,2).text(),'Skipped')
            self.assertEqual(panel.summary.item(skipped_row-1,2).toolTip(),'No usable span')
            self.assertNotIn('QM7R.2',window.latest_sr_beta['x']['names'])
            self.assertIn('SR2',panel.xsr_status.text())
            self.assertIs(panel.result_tabs.currentWidget(),panel.xsr_view)
            for ax,(axis,fit) in zip(panel.xsr_view.plot.figure.axes,window.latest_sr_beta.items()):
                self.assertEqual([t.get_text() for t in ax.get_xticklabels()],fit['names'])
                np.testing.assert_allclose(ax.lines[0].get_ydata(),fit['measured_beta_m'])
                np.testing.assert_allclose(ax.lines[1].get_ydata(),fit['fitted_beta_m'])
                self.assertEqual({m['name'] for m in fit['monitors']},{'SR','SR2'})
                for m in fit['monitors']:
                    name='XSR (SR1)' if m['name']=='SR' else 'SR2'
                    value=f"{name} β{axis} = {m['beta_m']:.4g} m"
                    self.assertIn(value,panel.xsr_status.text())
                    if m['name']=='SR' and axis=='y':
                        self.assertEqual(panel.xsr_view.primary_beta.text(),value)
                        self.assertTrue(panel.xsr_view.primary_beta.font().bold())
                        self.assertFalse(panel.xsr_view.primary_beta.isHidden())
                    else:
                        self.assertIn(value,panel.xsr_view.monitors.text())
            panel.start_diagram()
            diagram=panel.tune_diagram
            lines=list(diagram.axes.collections)
            self.assertEqual(len(lines),4)
            colors=[line.get_colors()[0,:3] for line in lines]
            np.testing.assert_allclose(colors[:3],[(1,0,0),(1,0,1),(0,0,1)])
            self.assertEqual(np.ptp(colors[3]),0)
            self.assertGreater(colors[3][0],.7)
            dashes=[line.get_linestyles()[0][1] for line in lines]
            self.assertEqual(dashes[:3],[None,None,None])
            self.assertIsNotNone(dashes[3])
            diagram.show_point('QM7R.2',1.,[1/3,.38])
            self.assertEqual(panel.resonance_order.currentData(),3)
            self.assertIn('3Qx = 1',diagram.axes.get_title())
            diagram.show_point('QM7R.2',1.,[.25,.38])
            self.assertNotIn('4Qx = 1',diagram.axes.get_title())
            panel.resonance_order.setCurrentIndex(panel.resonance_order.findData(4))
            self.assertIn('4Qx = 1',diagram.axes.get_title())
            self.assertEqual(list(diagram.axes.collections),lines)
            with tempfile.TemporaryDirectory() as temp:
                diagnostic=Path(temp)/'skew_model_diagnostics.json'
                def save_diagnostic(batch):
                    diagnostic.write_text(json.dumps(dict(schema='dr-skew-model-diagnostics-1',
                        stages={'A':{'measurements':{'beta':{'data':batch}}}})))
                save_diagnostic(dict(partial,sessions=partial['sessions'][:1],skipped=[]))
                panel.load_results(diagnostic)
                self.assertIsNone(panel.xsr_view)
                self.assertIn('at least three',panel.xsr_status.text())
                save_diagnostic(partial)
                panel.load_results(diagnostic)
                self.assertIs(panel.result_tabs.currentWidget(),panel.xsr_view)
                self.assertEqual(set(self.plot_directory.iterdir()),{png,xsr_png})
        finally:window.close()

    @patch.dict(os.environ, DRTUNING_SAD_EXE='/missing/sad1.exe')
    def test_tbt_imports_saved_and_displayed_qm_fit_without_waveform(self):
        from unittest.mock import patch
        from PyQt6.QtWidgets import QFileDialog,QPushButton
        from Knobs.DRTuning.gui import TuningSession
        from Knobs.DRTuning.tests.test_qmod_xsr import Beam
        from Knobs.DRTuning.qmod_xsr import run_batch
        path=self.plot_directory/'qm.json'
        run_batch(Beam(),threading.Event(),path)
        expected=json.loads(path.read_text())['sr_beta']
        window=TuningSession(QuadFixture())
        self.addCleanup(window.close)
        with patch.object(window.tbt,'analyze',side_effect=AssertionError('QM import ran TBT analysis')):
            window.tbt.sr_beta()
            dialog=window.tbt.sr_dialog
            buttons={b.text():b for b in dialog.findChildren(QPushButton)}
            with patch.object(QFileDialog,'getOpenFileName',return_value=(str(path),'JSON')):
                buttons['Open QM results…'].click()
            self.app.processEvents()
            self.assertEqual(dialog.results,expected)
            self.assertIn('SAD unavailable',dialog.result_label.text())
            self.assertIn(path.name,dialog.result_label.text())
            self.assertIn('SR2',dialog.fit_view.monitors.text())
            window.qmod.load_results(path)
            buttons['Use displayed QM fit'].click()
            self.app.processEvents()
            self.assertEqual(window.latest_sr_beta,expected)
            self.assertIn('Q modulation',dialog.result_label.text())
            self.assertIsNone(window.tbt.estimate)
            self.assertFalse(list(self.plot_directory.glob('*.png')))

    def test_startup_history_uses_latest_finished_magnet_and_plots_without_writes(self):
        from Knobs.DRCorrection.core import serial
        from Knobs.DRTuning.gui import TuningSession
        backend=QuadFixture()
        name='QM1R.2'
        values=[.8,.9,1.,1.1,1.2]
        record=serial(QModService(backend,threading.Event()).scan(name,values))
        backend.commands.clear()
        for i,row in enumerate(record['rows']):
            row['measurement']['timestamps']=[100+i,101+i]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); year=root/'2026';year.mkdir()
            def save(file,rec):
                (year/file).write_text(json.dumps(dict(schema='dr-qmod-xsr-1',status='interrupted',sessions=[rec])))
            save('qmod_xsr_first.json',record)
            old=copy.deepcopy(record)
            for row in old['rows']:row['measurement']['timestamps']=[50,51]
            save('qmod_xsr_last.json',old)
            for file,overrides in [('partial',dict(rows=record['rows'][:3])),('foreign',dict(backend_id='other'))]:
                other=copy.deepcopy(record);other.update(overrides)
                other['rows'][0]['measurement']['timestamps']=[200,201]
                save('qmod_xsr_'+file+'.json',other)
            (year/'qmod_bad.json').write_text('{')
            with patch('Knobs.data_paths.DRTUNING_DIRECTORY',root):
                window=TuningSession(backend)
            self.addCleanup(window.close)
            panel=window.qmod
            self.assertEqual(panel.selected.currentText(),name)
            self.assertIs(panel.result_tabs.currentWidget(),panel.plot)
            self.assertEqual(len(panel.plot.figure.axes[0].collections[0].get_offsets()),5)
            self.assertEqual(panel.point_table.item(4,1).text(),'1.2')
            self.assertEqual(panel.beta_fit_options()['previous_ranges'][name]['measured_at'],105)
            self.assertIn('qmod_xsr_first.json',panel.range_note.toolTip())
            panel.use_history.setChecked(False)
            self.assertEqual(panel.beta_fit_options()['previous_ranges'],{})
            self.assertFalse(backend.commands)

    def test_batch_scope_uses_enabled_magnets_from_each_family(self):
        from unittest.mock import patch
        from Knobs.DRTuning.gui import TuningSession
        backend=QuadFixture()
        for n in ('QM3R.2','QM4R.2','QM23R.2'):
            backend.quadrupoles[n]=dict(family='QMTRIM2')
        backend.metadata=backend.restore_quadrupole_current=backend.validate_tune_measurement=lambda *_:None
        window=TuningSession(backend)
        try:
            window.open_tool('qf1')
            panel=window.qmod
            panel.family_tabs.setCurrentIndex(1);panel.toggle(1);panel.family_tabs.setCurrentIndex(0)
            with patch.object(panel,'start_guarded_scan') as start:
                panel.batch_button.click()
                start.assert_called_with(['QF1R.1'],4.)
                window.open_tool('qm2')
                panel.toggle(3)  # QM4R.2
                panel.batch_button.click()
                start.assert_called_with(['QM1R.2','QM3R.2','QM23R.2'],4.)
                panel.batch_scope.setCurrentIndex(1)
                panel.batch_button.click()
                start.assert_called_with(['QF1R.1','QM1R.1','QM1R.2','QM3R.2','QM23R.2'],4.)
                window.open_tool('qf1')
                panel.xsr_batch_button.click()
                start.assert_called_with(['QM3R.2'],None,fit_xsr=True)
        finally:window.close()

    def test_original_qmod_buttons_scan_calculate_save(self):
        from Knobs.DRTuning.gui import TuningSession
        window=TuningSession(QuadFixture());window.show()
        try:
            with tempfile.TemporaryDirectory() as temp:
                p=window.qmod
                for key in p.groups:
                    window.open_tool(key);p.scan_button.click();self.wait(window)
                    self.assertIn(p.selected.currentText(),p.sessions,window.messages.toPlainText())
                    self.assertIs(p.result_tabs.currentWidget(),p.tune_diagram)
                    self.assertEqual(len(p.tune_diagram.points),5)
                    ax=p.tune_diagram.axes
                    self.assertEqual(ax.get_xlim(),(0.,.5) if key=='qf1' else (.15,.25))
                    self.assertEqual(ax.get_ylim(),(0.,.5) if key=='qf1' else (.35,.45))
                    ax.set_xlim(.15,.25);ax.set_ylim(.35,.45)
                    p.tune_diagram.show_point(p.selected.currentText(),1.,[.211,.402])
                    self.assertEqual(ax.get_xlim(),(.15,.25))
                    self.assertEqual(ax.get_ylim(),(.35,.45))
                    np.testing.assert_allclose(p.tune_diagram.latest.get_data(),[[.211],[.402]])
                    self.assertIn('Last measured',p.tune_diagram.axes.get_title())
                    p.form.pushButtonCALC.click();p.save(temp)
                    self.assertTrue((Path(temp)/f'qmod_{key}.json').exists())
                    self.assertEqual(float(p.summary.item(0,2).text()),8.)
                    self.assertEqual(p.point_table.rowCount(),5)
                window.tbt.turns.setValue(64);window.tbt.legacy.pushButtonUpdate.click();self.wait(window)
                window.tbt.legacy.pushButtonFFTcalc.click();window.tbt.save(temp)
                saved,=Path(temp).glob('tbt_*.json')
                self.assertRegex(saved.stem,r'^tbt_\d{8}_\d{6}_\d{6}$')
                for ext in ('.npz','.png','.pdf'):self.assertTrue(saved.with_suffix(ext).exists())
                self.assertNotIn('ERROR:',window.messages.toPlainText())
        finally:window.close()
    def test_tbt_new_shot_reads_live_controls_before_acquiring(self):
        from Knobs.DRTuning.epics import LiveBackend
        from Knobs.DRTuning.gui import TuningSession
        from Knobs.DRTuning.hardware import load_hardware_profile
        backend=LiveBackend(load_hardware_profile(),client=object())
        window=TuningSession(backend)
        self.addCleanup(window.close)
        panel=window.tbt
        self.assertEqual(panel.start_acquisition.value(),369350)
        panel.fresh.setChecked(True)
        panel.turns.setValue(64)
        panel.start_acquisition.setValue(21)
        config=backend.profile['tbt']['acquisition']
        controls=[config[key] for key in ('orbit_mode_pv','mode_pv','shot_mode_pv','turn_pv')]
        reads=[]
        def acquire(turns,start,**kwargs):
            self.assertEqual(reads,controls)
            self.assertTrue(kwargs['allow_waveform_fallback'])
            self.assertEqual((turns,start),(64,21))
            wave=DemoBackend().tbt(turns)
            wave.update(turns=list(range(start,start+turns)),fresh_acquisition=True)
            return wave
        def run(work,done,*,label):
            self.assertEqual(label,'TBT new shot')
            done(work(lambda *_:None))
        with patch.object(backend,'get',side_effect=reads.append), \
             patch.object(backend,'tbt_acquire',side_effect=acquire) as trigger, \
             patch.object(window,'start',run), \
             patch.object(window,'correction_data_directory',return_value=self.plot_directory):
            panel.acquire()
        trigger.assert_called_once()
        self.assertEqual(panel.wave['turns'][0],21)
        self.assertIn('64 turns',panel.acquisition_status.text())

    def test_update_shows_failure_then_success_and_is_read_only_by_default(self):
        from Knobs.DRTuning.gui import TuningSession
        class Backend(DemoBackend):
            label='EPICS test'
            fail=True
            def read_tbt(self,turns,*,cancel=None,progress=lambda *_:None):
                progress(0,'bpm01.WPSH (1/288)')
                if self.fail:raise RuntimeError('bpm01.WPSH: disconnected')
                return self.tbt(turns)
            def tbt_acquire(self,*args,**kwargs):raise AssertionError('Unexpected fresh trigger')
        backend=Backend();window=TuningSession(backend);window.show();window.tabs.setCurrentWidget(window.tbt)
        try:
            self.assertFalse(window.tbt.fresh.isChecked())
            window.tbt.turns.setValue(64)
            with patch.object(window,'correction_data_directory',return_value=str(self.plot_directory)):
                window.tbt.update_button.click()
                deadline=time.monotonic()+5
                while window._measurement_reply is None:
                    self.app.processEvents();time.sleep(.01)
                    self.assertLess(time.monotonic(),deadline)
            self.assertIn('bpm01.WPSH',window.operation_status.text())
            self.assertIn('Paused',window.tbt.acquisition_status.text())
            self.assertTrue(window.resume_button.isEnabled())
            backend.fail=False;window.resume_button.click();self.wait(window)
            self.assertIn('complete',window.operation_status.text());self.assertIn('64 turns',window.tbt.acquisition_status.text())
            self.assertTrue(window.tabs.isEnabled());self.assertEqual(len(window.tbt.plot.figure.axes),1)
        finally:window.close()

    def test_update_cancel_is_responsive_and_keeps_previous_waveform(self):
        from Knobs.DRTuning.gui import TuningSession
        class Backend(DemoBackend):
            label='EPICS test'
            def read_tbt(self,turns,*,cancel=None,progress=lambda *_:None):
                progress(5,'bpm02.WPSH')
                if not cancel.wait(5):raise AssertionError('Cancel was not delivered')
                raise RuntimeError('TBT read cancelled')
        b=Backend();window=TuningSession(b);window.show();window.tabs.setCurrentWidget(window.tbt)
        try:
            wave=b.tbt(32);window.tbt.received(wave);window.tbt.update_button.click()
            self.app.processEvents();self.assertTrue(window.cancel_button.isEnabled());self.assertFalse(window.tabs.isEnabled())
            window.cancel_button.click();self.wait(window)
            self.assertIs(window.tbt.wave,wave);self.assertIn('cancelled',window.operation_status.text())
            self.assertTrue(window.tabs.isEnabled())
        finally:
            window.service.cancel.set();self.wait(window);window.close()

    def test_measured_cod_skew_reuse_current_beam_and_tbt_exclusions(self):
        from unittest.mock import patch
        from Knobs.DRTuning.gui import TuningSession
        backend=DemoBackend();w=TuningSession(backend)
        try:
            for mode in ('orbit','skew'):
                panel=w.panels[mode];opt=panel.options
                names=backend.vcorrectors if mode=='orbit' else backend.skews
                opt.fixed_actuators=tuple(names[1:])
                opt.adaptive_probe=True
                panel.calculate();self.wait(w)
                self.assertIsNotNone(panel.data,w.messages.toPlainText())
                self.assertEqual(len(panel.data['probe_history']),1)
                self.assertTrue(panel.data['probe_history'][0]['quality']['usable'])
                matrix=panel.data['response'].copy()
                kind=panel.data['kind']
                backend.write(kind,names[:1],[.01 if mode=='orbit' else .00005])
                current=backend.snapshot()
                before=backend.acquisitions
                with patch.object(backend,'write',wraps=backend.write) as write:
                    panel.current_beam_button.click();self.wait(w)
                    self.assertEqual(backend.acquisitions-before,10 if mode=='orbit' else 40)
                    if mode=='orbit':write.assert_not_called()
                    else:self.assertEqual({c.args[1][0] for c in write.call_args_list},{opt.probe1,opt.probe2})
                np.testing.assert_equal(panel.data['response'],matrix)
                self.assertEqual(panel.data['baseline'],current)
                self.assertEqual(backend.snapshot(),current)
            t=w.tbt;t.received(backend.tbt(128));t.analyze()
            self.assertTrue(t.estimate['planes']['x']['valid_bpms'][0])
            raw=t.wave['valid'].copy()
            w.set_bpm_selection([backend.bpm_names[0]])
            self.assertIsNone(t.estimate)
            t.analysis_button.click()
            self.assertFalse(t.estimate['planes']['x']['valid_bpms'][0])
            np.testing.assert_equal(t.wave['valid'],raw)
        finally:w.close()

    def test_redesigned_corrections_measure_apply_restore_and_small_window(self):
        from Knobs.DRTuning.gui import TuningSession
        window=TuningSession(DemoBackend());window.resize(1024,768);window.show();self.app.processEvents()
        try:
            self.assertLessEqual(window.width(),1024);self.assertLessEqual(window.height(),768)
            baseline=window.backend.snapshot()
            for mode,panel in window.panels.items():
                window.tabs.setCurrentWidget(panel)
                if mode=='dispersion':
                    root=self.enterContext(tempfile.TemporaryDirectory())
                    panel.data_directory=lambda:root
                    # Use an independent deterministic model for RFTrack screening.
                    model=DemoBackend();model.match_report={}
                    manager=window.service.model_manager
                    def prepare(options,cancel,progress):
                        manager.baseline=window.backend.snapshot()
                        manager.settings={'raw_pvs':{}}
                        return model
                    manager.prepare=prepare
                    panel.screening.setCurrentIndex(panel.screening.findData('imported'))
                    panel.find_button.click();self.wait(window)
                    self.assertIsNotNone(panel.data,window.messages.toPlainText())
                    self.assertFalse(panel.apply_button.isEnabled())
                    shortlist=set(panel.data['selected'])
                    panel.measure_button.click();self.wait(window)
                    self.assertEqual(set(panel.data['actuators']),shortlist)
                    self.assertTrue(panel.apply_button.isEnabled())
                    panel.apply_button.click();self.wait(window)
                    self.assertTrue(panel.data['applied'])
                    axes=panel.plot.figure.axes
                    self.assertEqual([ax.get_title() for ax in axes],['Dispersion X','Dispersion Y','COD X','COD Y'])
                    self.assertIn('Measured after SET',axes[1].get_legend_handles_labels()[1])
                    self.assertFalse(panel.apply_button.isEnabled())
                    panel.undo_button.click();self.wait(window)
                else:
                    panel.form.pushButtonCalc.click();self.wait(window)
                    self.assertIsNotNone(panel.data,window.messages.toPlainText())
                    panel.form.pushButtonSet.click();self.wait(window);self.assertTrue(panel.data['applied'])
                    panel.form.pushButtonReset.click();self.wait(window)
                self.assertEqual(window.backend.snapshot(),baseline)
                self.assertNotIn('Failed',window.operation_status.text())
        finally:window.close()
    def test_selector_opens_main_window_and_tools_share_one_interface(self):
        from unittest.mock import patch
        from PyQt6.QtCore import QTimer
        from PyQt6.QtWidgets import QDialog
        from Knobs.DRTuning.gui import DRTuningWindow
        selector=DRTuningWindow();selector.interface_buttons['DEMO'].setChecked(True)
        QTimer.singleShot(0,selector.connect_button.click)
        try:
            self.assertEqual(selector.exec(),QDialog.DialogCode.Accepted)
            self.wait(selector)
            window=selector.session;backend=window.backend
            self.assertTrue(window.isVisible());self.assertFalse(selector.isVisible())
            for key in ('orbit','dispersion','skew','tbt','qmod'):
                window.tool_actions[key].trigger();self.app.processEvents()
                panel=window.panels.get(key) or (window.qmod if key=='qmod' else window.tbt)
                self.assertIs(window.tabs.currentWidget(),panel)
                self.assertIs(backend,window.backend)
            for key in ('buffers','selection','frequency_dialog'):
                with patch.object(window,key) as action:
                    window.tool_actions[key].trigger();action.assert_called_once_with()
            with patch.object(backend,'close') as close:
                window.close();close.assert_called_once_with()
            self.assertFalse(window.isVisible())
        finally:
            if selector.session:selector.session.close()
            selector.close()

    def test_live_selector_uses_defaults_without_file_picker_or_pv_access(self):
        from unittest.mock import patch
        from PyQt6.QtWidgets import QLabel,QPushButton
        from Knobs.DRTuning.gui import DRTuningWindow
        from Knobs.DRTuning.epics import LiveBackend
        from Knobs.DRTuning.hardware import load_hardware_profile
        class NoIO:
            def __getattr__(self,name):raise AssertionError('Unexpected EPICS access: '+name)
        captured=[]
        def offline_backend(profile):
            captured.append(profile)
            return LiveBackend(profile,client=NoIO())
        selector=DRTuningWindow();selector.interface_buttons['Machine (EPICS)'].setChecked(True)
        try:
            with patch('Knobs.DRTuning.epics.LiveBackend',side_effect=offline_backend):
                selector.connect_button.click();self.wait(selector)
                self.assertIsNotNone(selector.session,selector.status.text())
                self.assertEqual(captured[-1],load_hardware_profile())
                self.assertEqual(len(selector.session.backend.quadrupoles),100)
                self.assertTrue(selector.session.isVisible())
                self.assertFalse(hasattr(selector,'profile'))
                texts=[w.text() for cls in (QLabel,QPushButton) for w in selector.findChildren(cls)]
                self.assertFalse(any('JSON' in t or 'Initialize' in t for t in texts))
        finally:
            if selector.session:selector.session.close()
            selector.close()

    def test_selector_cancel_and_failed_initialization_retry(self):
        from unittest.mock import patch
        from PyQt6.QtWidgets import QDialogButtonBox
        from Knobs.DRTuning.gui import DRTuningWindow
        selector=DRTuningWindow()
        with patch('Knobs.DRTuning.rftrack.RFTrackBackend') as factory:
            selector.button_box.button(QDialogButtonBox.StandardButton.Cancel).click()
            factory.assert_not_called();self.assertIsNone(selector.session)
        selector=DRTuningWindow();selector.interface_buttons['DEMO'].setChecked(True)
        try:
            with patch('Knobs.DRTuning.gui.DemoBackend',side_effect=RuntimeError('Unavailable test backend')):
                selector.connect_button.click();self.wait(selector)
            self.assertIsNone(selector.session);self.assertIn('Unavailable test backend',selector.status.text())
            self.assertTrue(selector.connect_button.isEnabled())
            selector.connect_button.click();self.wait(selector)
            self.assertIsNotNone(selector.session,selector.status.text())
        finally:
            if selector.session:selector.session.close()
            selector.close()

    def test_correction_plot_labels_missing_geometry_as_index(self):
        from Knobs.DRCorrection.gui import Plot
        plot=Plot()
        data=dict(mode='orbit',source='test',names=['MB96R','MB98R'],positions_m=[137.,None],
                  valid=[True,True],signal_labels=['COD'],measured=[[.1,.2]],target=[[0.,0.]])
        try:
            plot.correction(data)
            self.assertEqual(plot.figure.axes[0].get_xlabel(),'BPM index (measurement order)')
            np.testing.assert_equal(plot.figure.axes[0].collections[0].get_offsets()[:,0],[1,2])
            self.assertIsNone(data['positions_m'][1])
        finally:plot.close()


class HardwareDefaultsTests(unittest.TestCase):
    def test_read_tbt_reports_pv_progress_and_cancel_without_writes(self):
        from Knobs.DRTuning.hardware import load_hardware_profile
        from Knobs.DRTuning.epics import LiveBackend
        class NoIO:
            def __getattr__(self,name):raise AssertionError('Unexpected EPICS call '+name)
        b=LiveBackend(load_hardware_profile(),NoIO());calls=[];updates=[]
        def metadata(pv):calls.append(pv);return dict(value=np.ones(32),timestamp=1.)
        b.metadata=metadata
        wave=b.read_tbt(32,progress=lambda n,s:updates.append((n,s)))
        self.assertEqual(len(calls),288);self.assertEqual(updates[-1][0],100)
        self.assertFalse(wave['fresh_acquisition']);self.assertFalse(wave['same_shot_verified'])
        cancel=threading.Event();cancel.set();calls.clear()
        with self.assertRaisesRegex(RuntimeError,'cancelled'):b.read_tbt(32,cancel=cancel)
        self.assertEqual(calls,[])
        b.metadata=lambda pv:dict(value=np.ones(8),timestamp=2.)
        with self.assertRaisesRegex(ValueError,'bpm01.WPSH'):b.read_tbt(32)
    def test_default_reads_full_98_slot_waveform_and_uses_live_limits(self):
        from Knobs.DRTuning.hardware import load_hardware_profile
        from Knobs.DRTuning.epics import LiveBackend
        p=load_hardware_profile();raw=np.zeros((98,10));columns=p['orbit']['columns']
        raw[:,columns['x']]=np.arange(1,99)*1000.
        raw[:,columns['status']]=p['orbit']['valid_status'];raw[:,columns['tmit']]=1.
        values={p['orbit']['packed_pv']:raw.ravel(),p['orbit']['mode_read']:p['orbit']['required_mode']}
        for n in ['ZH1R','SD1R.1']:
            values[p['actuators'][n]['lower_limit_pv']]=-8.
            values[p['actuators'][n]['upper_limit_pv']]=7.
        class ReadOnly:
            def caget(self,pv,**kwargs):return values[pv]
            def caput(self,*args,**kwargs):raise AssertionError('Unexpected write')
        b=LiveBackend(p,client=ReadOnly());r=b.orbit()
        self.assertEqual(r['names'][-2:],['MB97R','MB98R'])
        np.testing.assert_equal(r['x'][-2:],[97.,98.])
        np.testing.assert_equal(b.limits('correctors',['ZH1R']),[[-5.],[5.]])
        np.testing.assert_equal(b.limits('skews',['SD1R.1']),[[-8.],[7.]])

    def test_default_mapping_limits_and_missing_geometry(self):
        from Knobs.DRTuning.hardware import load_hardware_profile
        from Knobs.DRCorrection.backends import profile_issues
        p=load_hardware_profile()
        self.assertEqual(profile_issues(p),[])
        self.assertEqual(p['bpm_names'][-2:],['MB97R','MB98R'])
        self.assertEqual(p['orbit']['row_indices'][-2:],[96,97])
        self.assertEqual(p['positions_m'][-2:],[None,None])
        self.assertEqual(p['tbt']['names'][19],'MB20R')
        self.assertEqual(p['tbt']['names'][-1],'MB96R')
        self.assertEqual(p['rf']['mode'],'delta_ramp')
        self.assertEqual(p['rf']['hz_per_unit'],1e6)
        self.assertFalse(p['rf']['verify_frequency_readback'])
        self.assertEqual(p['quadrupoles']['QM7R.1']['calibration']['main_current_pv'],'QM7AR:internalCurrentWrite')
        for n,a in p['actuators'].items():
            self.assertEqual(a['lower_limit_pv'],n.replace('.','_')+':parameter.A')
            self.assertEqual(a['upper_limit_pv'],n.replace('.','_')+':parameter.B')
        # Opting into missing geometry must not permit infinity or bad arrays.
        p['positions_m'][0]=float('inf')
        self.assertIn('Invalid positions_m array',profile_issues(p))

    def test_missing_override_is_not_replaced_and_defaults_are_independent(self):
        from Knobs.DRTuning.hardware import load_hardware_profile
        p=load_hardware_profile();p['rf']['settle_s']=0.
        self.assertEqual(load_hardware_profile()['rf']['settle_s'],5.)
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):load_hardware_profile(Path(temp)/'missing.json')


class ReadbackAcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.values={'mode':'Repetitive 3Hz','shot':0,'turn':1};self.event=1.;self.updated=False
        self.config=dict(mode_pv='mode',shot_mode_pv='shot',turn_pv='turn',snap_pv='snap',timeout_s=.03,arm_settle_s=0.,readout_settle_s=0.,stable_read_interval_s=0.)
    def put(self,pv,value):
        self.values[pv]=value
        if pv=='snap':self.updated=True;self.event+=1
    def snapshot(self):
        n=2 if self.updated else 1
        return dict(turns=list(range(1,17))),{'x':dict(timestamp=float(n),sha256=str(n)),'y':dict(timestamp=float(n),sha256=str(n))}
    def controller(self):
        from Knobs.DRTuning.acquisition import ReadbackTBTController
        return ReadbackTBTController(self.values.__getitem__,self.put,lambda:self.event,self.config)
    def test_provisional_readback_checks_do_not_claim_common_shot(self):
        r=self.controller().acquire(self.snapshot)
        self.assertTrue(r['readback_update_verified']);self.assertFalse(r['same_shot_verified']);self.assertFalse(r['fresh_acquisition'])
        self.assertEqual(self.values['mode'],'Repetitive 3Hz');self.assertEqual(self.values['shot'],0)
    def test_missing_event_strict_mode_still_requires_event(self):
        controller=self.controller()
        controller.event_timestamp=lambda:1.
        with self.assertRaisesRegex(TimeoutError,'No post-SNAP'):
            controller.acquire(self.snapshot)
        self.assertEqual(self.values['turn'],1)
        self.assertEqual(self.values['shot'],0)

    def test_manual_fallback_requires_updates_on_both_axes_and_stable_reads(self):
        for failure in ('none','stale','partial','no beam','unchanged','unstable'):
            with self.subTest(failure=failure):
                self.setUp()
                controller=self.controller()
                controller.event_timestamp=lambda:1.
                def snapshot():
                    wave,meta=self.snapshot()
                    wave.update(names=['one','two'],valid=np.ones((16,2),bool))
                    for axis in ('x','y'):
                        wave[axis]=np.full((16,2),float(self.updated))
                    if self.updated:
                        if failure=='stale':meta['x']['timestamp']=1.
                        if failure=='partial':wave['y'][:,1]=0
                        if failure=='no beam':wave['valid'][:]=False
                        if failure=='unchanged':wave['x'][:]=wave['y'][:]=0
                        if failure=='unstable':meta['x']['sha256']=str(time.monotonic_ns())
                    return wave,meta
                if failure=='none':
                    result=controller.acquire(snapshot,allow_waveform_fallback=True)
                    self.assertFalse(result['tune_event_updated'])
                    self.assertFalse(result['fresh_acquisition'])
                    self.assertFalse(result['same_shot_verified'])
                    self.assertTrue(result['readback_update_verified'])
                else:
                    with self.assertRaisesRegex(TimeoutError,'No post-SNAP'):
                        controller.acquire(snapshot,allow_waveform_fallback=True)
                self.assertEqual(self.values['shot'],0)
                self.assertEqual(self.values['turn'],1)
                self.assertEqual(self.values['mode'],'Repetitive 3Hz')
    def test_stale_and_partially_updated_waveforms_rejected(self):
        for partial in (False,True):
            self.setUp()
            def snapshot():
                wave,evidence=self.snapshot()
                evidence['y']=dict(timestamp=1.,sha256='1')
                if not partial:evidence['x']=dict(timestamp=1.,sha256='1')
                return wave,evidence
            with self.assertRaisesRegex(TimeoutError,r'stale/missing PVs=.*y'):self.controller().acquire(snapshot)
            self.assertEqual(self.values['shot'],0)
    def test_processing_timestamp_alone_not_accepted(self):
        def snapshot():
            wave,evidence=self.snapshot()
            for v in evidence.values():v['sha256']='unchanged'
            return wave,evidence
        with self.assertRaisesRegex(TimeoutError,'content_changed=False'):self.controller().acquire(snapshot)
    def test_stable_new_payload_with_advancing_record_timestamps(self):
        calls=0
        def snapshot():
            nonlocal calls
            calls+=1;wave,evidence=self.snapshot()
            for v in evidence.values():v['timestamp']=float(calls)
            return wave,evidence
        r=self.controller().acquire(snapshot)
        self.assertEqual(r['timestamp_only_updates'],['x','y'])
        self.assertTrue(r['readback_update_verified']);self.assertFalse(r['same_shot_verified'])
        self.assertFalse(r['fresh_acquisition'])
    def test_advancing_timestamps_with_old_payload_reports_no_new_shot(self):
        calls=0
        def snapshot():
            nonlocal calls
            calls+=1;wave,evidence=self.snapshot()
            for v in evidence.values():v.update(timestamp=float(calls),sha256='old')
            return wave,evidence
        with self.assertRaises(TimeoutError) as caught:self.controller().acquire(snapshot)
        self.assertIn('unstable PVs=0',str(caught.exception))
        self.assertIn('timestamp-only updates=2',str(caught.exception))
        self.assertIn('New shot NOT verified',str(caught.exception))
        self.assertEqual(self.values['shot'],0)
    def test_changing_payload_is_still_rejected(self):
        calls=0
        def snapshot():
            nonlocal calls
            calls+=1;wave,evidence=self.snapshot()
            evidence['y']['sha256']=str(calls)
            return wave,evidence
        with self.assertRaisesRegex(TimeoutError,r'unstable PVs=1 \[y\]'):self.controller().acquire(snapshot)
    def test_timestamp_regression_is_still_rejected(self):
        calls=0
        def snapshot():
            nonlocal calls
            calls+=1;wave,evidence=self.snapshot()
            for v in evidence.values():v['timestamp']=1. if calls==1 else 3. if calls%2==0 else 2.
            return wave,evidence
        with self.assertRaisesRegex(TimeoutError,'timestamp regressions=2'):self.controller().acquire(snapshot)
    def test_external_turn_or_shot_mode_change_is_reported_and_restored(self):
        for pv in ('turn','shot'):
            self.setUp()
            def snapshot():
                if self.updated:self.values[pv]=777
                return self.snapshot()
            with self.assertRaisesRegex(RuntimeError,'TBT control changed: '+pv):self.controller().acquire(snapshot)
            self.assertEqual(self.values['turn'],1);self.assertEqual(self.values['shot'],0)
    def test_cancellation_restores_legacy_modes(self):
        cancel=threading.Event();cancel.set()
        with self.assertRaisesRegex(RuntimeError,'cancelled'):self.controller().acquire(self.snapshot,cancel=cancel)
        self.assertEqual(self.values['mode'],'Repetitive 3Hz')


class OrbitModeAcquisitionTests(unittest.TestCase):
    def setup_live(self,original=2):
        from Knobs.DRTuning.epics import LiveBackend
        b=LiveBackend.__new__(LiveBackend)
        config=dict(mode='readback_checks',mode_pv='crate-mode',shot_mode_pv='shot',
                    turn_pv='turn',snap_pv='snap',event_pv='event',timeout_s=.03,
                    arm_settle_s=0.,readout_settle_s=0.,stable_read_interval_s=0.,
                    orbit_mode_pv='orbit-mode',orbit_mode_settle_s=0.,orbit_mode_timeout_s=.03)
        b.profile={'tbt':dict(mapping_confirmed=True,acquisition=config)}
        values={'orbit-mode':original,'crate-mode':'Repetitive 3Hz','shot':0,'turn':99,'event':1.}
        commands=[]
        def put(pv,value):
            commands.append((pv,value));values[pv]=value
            if pv=='snap':values['event']+=1
        b.get=values.__getitem__;b.put=put;b.metadata=lambda pv:dict(timestamp=values[pv])
        def snapshot(turns,**kwargs):
            self.assertEqual(values['orbit-mode'],0)
            n=values['event']
            return dict(turns=list(range(1,turns+1))),{'bpm01.WPSH':dict(timestamp=n,sha256=str(n))}
        b.tbt_snapshot=snapshot
        return b,values,commands
    def test_new_shot_restores_each_original_mode(self):
        for original in (0,1,2,3):
            with self.subTest(original=original):
                b,values,commands=self.setup_live(original)
                r=b.tbt_acquire(16,start_turn=21)
                self.assertEqual(values['orbit-mode'],original)
                self.assertEqual((values['crate-mode'],values['shot'],values['turn']),('Repetitive 3Hz',0,99))
                self.assertEqual(r['turns'][0],21);self.assertTrue(r['orbit_mode_control']['restored'])
                if original:
                    self.assertEqual(commands[0],('orbit-mode',0));self.assertEqual(commands[-1],('orbit-mode',original))
                else:self.assertNotIn('orbit-mode',[pv for pv,_ in commands])
    def test_manual_waveform_fallback_processes_once_and_restores_modes(self):
        b,values,commands=self.setup_live()
        b.profile['tbt']['acquisition']['process_pvs']=['bpm.PROC']
        b.metadata=lambda pv:dict(timestamp=1.)
        def snapshot(turns,**kwargs):
            n=1+commands.count(('bpm.PROC',1))
            xy=np.full((turns,1),float(n))
            data=dict(names=['MB1R'],turns=list(range(turns)),x=xy,y=-xy,valid=xy>0)
            return data,{pv:dict(timestamp=n,sha256=str(n)) for pv in ('bpm.WPSH','bpm.WPSV')}
        b.tbt_snapshot=snapshot
        result=b.tbt_acquire(16,start_turn=21,allow_waveform_fallback=True)
        self.assertEqual(commands.count(('snap',1)),1)
        self.assertEqual(commands.count(('bpm.PROC',1)),1)
        self.assertFalse(result['tune_event_updated'])
        self.assertFalse(result['same_shot_verified'])
        self.assertTrue(result['orbit_mode_control']['restored'])
        self.assertEqual((values['orbit-mode'],values['shot'],values['turn']),(2,0,99))
    def test_manual_capture_can_use_waveforms_if_tune_pv_is_unavailable(self):
        from Knobs.DRTuning.fresh import AcquisitionUnavailable
        b,values,commands=self.setup_live()
        def unavailable(pv):raise AcquisitionUnavailable(pv)
        b.metadata=unavailable
        def snapshot(turns,**kwargs):
            n=values['event']
            a=np.full((turns,1),n)
            return dict(names=['MB1R'],turns=list(range(turns)),x=a,y=a,valid=a>0),{'x':dict(timestamp=n,sha256=str(n))}
        b.tbt_snapshot=snapshot
        result=b.tbt_acquire(16,allow_waveform_fallback=True)
        self.assertIsNone(result['tune_event_updated'])
        self.assertEqual(result['tune_event_unavailable'],'event')
        self.assertEqual(commands.count(('snap',1)),1)
        with self.assertRaises(AcquisitionUnavailable):b.tbt_acquire(16)
        self.assertEqual(commands.count(('snap',1)),1)
        self.assertEqual(values['orbit-mode'],2)
    def test_waveform_timeout_restores_orbit_and_crate_modes(self):
        b,values,commands=self.setup_live()
        b.tbt_snapshot=lambda turns,**kwargs:(dict(turns=list(range(1,turns+1))),{'bpm02.WPSV':dict(timestamp=1.,sha256='old')})
        with self.assertRaisesRegex(TimeoutError,'bpm02.WPSV'):b.tbt_acquire(16)
        self.assertEqual(values['orbit-mode'],2);self.assertEqual(values['shot'],0);self.assertEqual(values['turn'],99)
        self.assertEqual(commands[-1],('orbit-mode',2))
    def test_mode_readback_mismatch_never_triggers_shot(self):
        b,values,commands=self.setup_live()
        original_put=b.put
        def put(pv,value):
            if pv=='orbit-mode' and value==0:commands.append((pv,value))
            else:original_put(pv,value)
        b.put=put
        with self.assertRaisesRegex(TimeoutError,'orbit-mode: expected 0, read 2'):b.tbt_acquire(16)
        self.assertEqual(commands,[('orbit-mode',0),('orbit-mode',2)])
    def test_cancellation_after_mode_write_still_restores(self):
        b,values,commands=self.setup_live(3);cancel=threading.Event();original_put=b.put
        def put(pv,value):
            original_put(pv,value)
            if pv=='orbit-mode' and value==0:cancel.set()
        b.put=put
        with self.assertRaisesRegex(RuntimeError,'cancelled'):b.tbt_acquire(16,cancel=cancel)
        self.assertEqual(values['orbit-mode'],3);self.assertNotIn('snap',[pv for pv,_ in commands])
    def test_failed_write_may_have_applied_and_is_restored(self):
        b,values,commands=self.setup_live();original_put=b.put
        def put(pv,value):
            original_put(pv,value)
            if pv=='orbit-mode' and value==0:raise RuntimeError('write reply lost')
        b.put=put
        with self.assertRaisesRegex(RuntimeError,'write reply lost'):b.tbt_acquire(16)
        self.assertEqual(values['orbit-mode'],2);self.assertNotIn('snap',[pv for pv,_ in commands])
    def test_restoration_failure_is_not_reported_as_success(self):
        b,values,commands=self.setup_live();original_put=b.put
        def put(pv,value):
            if pv=='orbit-mode' and value==2:return  # simulate accepted but ineffective restore
            original_put(pv,value)
        b.put=put
        with self.assertRaisesRegex(RuntimeError,'ORBIT_MODE restoration failed'):b.tbt_acquire(16)
        self.assertEqual(values['orbit-mode'],0)
    def test_completion_counter_path_also_selects_and_restores_orbit_mode(self):
        b,values,commands=self.setup_live(1);a=b.profile['tbt']['acquisition']
        a.update(mode='completion',completion_confirmed=True,generation_pv='event')
        def read(turns,**kwargs):
            self.assertEqual(values['orbit-mode'],0);return dict(turns=list(range(1,turns+1)))
        b.read_tbt=read;r=b.tbt_acquire(16)
        self.assertTrue(r['orbit_mode_control']['restored']);self.assertEqual(values['orbit-mode'],1)


class LiveQuadTests(unittest.TestCase):
    def setup_backend(self):
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'DRCorrection/tests'))
        from test_corrections import fake_profile,FakeEpics
        from Knobs.DRTuning.epics import LiveBackend
        p=fake_profile();p['quadrupoles']={'Q':dict(family='QF1R',mapping_confirmed=True,set='Q',read='Q',lower_limit_pv='low',upper_limit_pv='high',settle_s=0.,calibration=dict(kind='polynomial',confirmed=True,coefficients=[0.,.01]))}
        client=FakeEpics();client.values.update(Q=0.,low=-.3,high=.3)
        return LiveBackend(p,client),client
    def test_live_quad_limits_and_stale_settings_include_quads(self):
        b,c=self.setup_backend();before=b.snapshot();b.set_quadrupole_current('Q',.2)
        self.assertFalse(b.same_settings(before,b.snapshot()));b.restore(before);self.assertTrue(b.same_settings(before,b.snapshot()))
        with self.assertRaises(ValueError):b.set_quadrupole_current('Q',.4)
        self.assertEqual(c.values['Q'],0.)
    def test_unknown_tbt_mapping_prevents_first_scan_write(self):
        b,c=self.setup_backend()
        with self.assertRaises(ValueError):QModService(b,threading.Event()).scan('Q',[-.1,0,.1])
        self.assertEqual(c.values['Q'],0.)
    def test_field_pv_check_keeps_explicit_units(self):
        b,c=self.setup_backend();c.values['BL']=2.
        b.quadrupoles['Q']['field_check']=dict(read_pv='BL',k1l_per_unit=.001,tolerance_per_m=1e-9)
        self.assertTrue(b.quadrupole_field_check('Q',.2)['within_tolerance'])
        self.assertFalse(b.quadrupole_field_check('Q',.1)['within_tolerance'])

class TunePVTests(unittest.TestCase):
    def test_tune_values_may_stay_equal_but_timestamps_must_advance(self):
        b,_=LiveQuadTests().setup_backend();b.profile['qmod_tunes']=dict(mode='pvs',x='tx',y='ty',timeout_s=.03,max_timestamp_skew_s=.01)
        calls=[]
        def metadata(pv):
            calls.append(pv);return dict(value=.2 if pv=='tx' else .4,timestamp=1. if len(calls)<=2 else 2.)
        b.metadata=metadata;r=b.measure_tunes();self.assertEqual(r['tunes'],[.2,.4]);self.assertFalse(r['same_shot_verified'])
    def test_stale_tune_values_rejected(self):
        b,_=LiveQuadTests().setup_backend();b.profile['qmod_tunes']=dict(mode='pvs',x='tx',y='ty',timeout_s=.03,max_timestamp_skew_s=.01)
        b.metadata=lambda pv:dict(value=.2,timestamp=1.)
        with self.assertRaises(TimeoutError) as caught:b.measure_tunes()
        self.assertIn('H tx: value=0.2, updated=False, valid_0_to_1=True',str(caught.exception))
        self.assertIn('V ty: value=0.2, updated=False, valid_0_to_1=True',str(caught.exception))
    def test_tune_timeout_distinguishes_invalid_values_and_timestamp_skew(self):
        for invalid in (True,False):
            with self.subTest(invalid=invalid):
                b,_=LiveQuadTests().setup_backend();b.profile['qmod_tunes']=dict(mode='pvs',x='tx',y='ty',timeout_s=.001,max_timestamp_skew_s=.1)
                calls=[]
                def metadata(pv):
                    calls.append(pv)
                    return dict(value=0. if invalid else .2,
                        timestamp=1. if len(calls)<=2 else 2. if pv=='tx' or invalid else 3.)
                b.metadata=metadata
                with self.assertRaises(TimeoutError) as caught:b.measure_tunes()
                text=str(caught.exception);self.assertIn('updated=True',text)
                self.assertIn('valid_0_to_1=False' if invalid else 'H/V timestamp skew=1 s (limit 0.1 s)',text)
    def test_unconfigured_quads_do_not_break_other_tools(self):
        b,c=LiveQuadTests().setup_backend()
        from Knobs.DRTuning.epics import LiveBackend
        p=copy.deepcopy(b.profile);p['quadrupoles']['unknown']=dict(mapping_confirmed=False)
        backend=LiveBackend(p,c);self.assertNotIn('unknown',backend.quadrupoles);backend.snapshot()

if __name__=='__main__':unittest.main()
