"""No EPICS connection or external data are needed for these tests."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from Knobs.DRCorrection.tbt import analyze_tbt
from Knobs.DRTuning.acquisition import ReadbackTBTController
from Knobs.DRTuning.tbt_io import bundle_stem,load_waveform


class Turn1024Tests(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file=Path(folder.name)/'20261215_054823_TBT_ALLDATA-X-Y-Wint_sTurn369350_1024turn.dat'
        self.header=' '.join(f'bpm{i:02d}_{k}' for i in range(1,97) for k in ('x','y','wint'))
        t=np.arange(1024)[:,None]
        phase=np.arange(96)[None,:]*.1
        self.values=np.ones((1024,288))
        for i,q in enumerate((.44564,.19303)):
            self.values[:,i::3]=30*np.cos(2*np.pi*q*t+phase)*np.exp(-t/2500)+20*np.cos(2*np.pi*.044*t)
        self.values[:,0]=999999
        self.values[512:,4]*=-1

    def write(self,extra=False):
        v=self.values
        if extra:v=np.vstack((v,np.roll(v[0],-3)))
        np.savetxt(self.file,v,header=self.header,comments='',fmt='%.6f')

    def test_bundle_timestamp_is_in_jst_and_repeated_saves_do_not_overwrite(self):
        wave=dict(waveform_evidence={'b':dict(timestamp=1797281646.25),'a':dict(timestamp=1797281644.)})
        root=self.file.parent
        prefix='tbt_20261215_055406_250000'
        self.assertEqual(bundle_stem(root,wave),prefix)
        (root/(prefix+'.npz')).touch()
        self.assertEqual(bundle_stem(root,wave),prefix+'_02')
        self.assertEqual(bundle_stem(root,dict(received_at='2026-12-14T20:54:06.250000+00:00')),prefix+'_02')

    def test_alldata_and_split_window_fit(self):
        self.write(True)
        w=load_waveform(self.file)
        self.assertEqual((w['turns'][0],w['turns'][-1]),(369350,370373))
        self.assertEqual(w['names'][1],'MB2R')
        self.assertAlmostEqual(w['x'][0,1],self.values[0,3]/1000)
        self.assertFalse(w['valid'][:,0].any())
        self.assertFalse(w['same_shot_verified'])
        self.assertEqual(w['dropped_trailing_rows'],1)
        old=analyze_tbt(w,start_turn=369352)
        self.assertFalse(old['planes']['x']['valid'])
        fit=analyze_tbt(w,start_turn=369352,check_line=True,excluded_bpms=['MB3R'])
        for axis,tune in [('x',.44564),('y',.19303)]:
            plane=fit['planes'][axis]
            self.assertAlmostEqual(plane['tune'],tune,places=4)
            self.assertTrue(plane['valid_bpms'][3:].all())
            self.assertFalse(plane['valid_bpms'][2])
            self.assertFalse(plane['valid_bpms'][0])
            self.assertAlmostEqual(np.nanmean(plane['relative_beta']),1.)
        self.assertFalse(fit['planes']['y']['valid_bpms'][1])

    def test_ambiguous_line_and_malformed_data(self):
        self.values[:,1::3]=self.values[:,0::3]
        self.write()
        w=load_waveform(self.file)
        self.assertEqual(w['dropped_trailing_rows'],0)
        fit=analyze_tbt(w,start_turn=369352,check_line=True)
        self.assertFalse(fit['planes']['x']['valid'])
        self.assertIn('overlap',fit['planes']['y']['reason'])
        with self.file.open('a') as out:out.write('0 '*288+'\n')
        with self.assertRaisesRegex(ValueError,'extra row'):load_waveform(self.file)
        self.file.write_text(self.header.replace('bpm01_x','bpm02_x'))
        with self.assertRaisesRegex(ValueError,'ordered'):load_waveform(self.file)

    def test_panel_opens_combined_file(self):
        from PyQt6.QtWidgets import QApplication
        from Knobs.DRTuning.gui import TuningSession
        from Knobs.DRCorrection.backends import DemoBackend
        app=QApplication.instance() or QApplication([])
        self.write(True)
        window=TuningSession(DemoBackend())
        try:
            panel=window.tbt
            with patch('PyQt6.QtWidgets.QFileDialog.getOpenFileName',return_value=(str(self.file),'')):
                panel.load()
            self.assertEqual(panel.start_turn.value(),369352)
            panel.analyze()
            self.assertEqual(panel.graph.currentText(),'Beta')
            self.assertIn('MB 1–24',panel.note.text())
            self.assertEqual(len(panel.estimate['planes']['x']['valid_per_24_bpms']),4)
            root=self.file.parent
            with patch.object(panel.plot,'save'):
                panel.save(root)
                panel.phase_result={'planes':{'x':[],'y':[]}}
                panel.save(root)
            for stem in ('tbt_20261215_054823','tbt_20261215_054823_02'):
                self.assertTrue((root/(stem+'.npz')).is_file())
                self.assertEqual(load_waveform(root/(stem+'.json'))['turns'][0],369350)
            self.assertTrue((root/'tbt_20261215_054823_02_phase_beta.json').is_file())
            app.processEvents()
        finally:window.close();app.processEvents()


class CrateTests(unittest.TestCase):
    def test_manual_pre_and_post_snap_checks(self):
        for failure in ('before','after','none'):
            with self.subTest(failure=failure):
                config=dict(mode_pv='bpm:crate1.MODE',turn_pv='bpm:crate1.TURN',shot_mode_pv='shot',
                    snap_pv='snap',timeout_s=.03,arm_settle_s=0.,readout_settle_s=0.,
                    stable_read_interval_s=0.,process_pvs=['bpm01.PROC'])
                commands=[]
                state={'shot':0,'bpm:crate1.MODE':'Repetitive 3 Hz','bpm:crate1.TURN':1}
                def get(pv):
                    if pv=='bpm:crate3.TURN' and failure==('after' if 'snap' in state else 'before'):return 1
                    return state[pv.replace('crate2','crate1').replace('crate3','crate1').replace('crate4','crate1')]
                def put(pv,value):
                    commands.append((pv,value))
                    state[pv]=value
                def snapshot():
                    n=1+int('snap' in state)
                    a=np.ones((16,1))*n
                    return dict(turns=list(range(16)),names=['MB1R'],x=a,y=a,valid=a>0),{'x':dict(timestamp=n,sha256=str(n))}
                def event():
                    self.assertTrue('snap' not in state or 'bpm01.PROC' in state,'unexpected tune wait')
                    return 1.
                ctl=ReadbackTBTController(get,put,event,config)
                if failure=='none':
                    r=ctl.acquire(snapshot,allow_waveform_fallback=True,start_turn=369350)
                    self.assertEqual(len(r['crate_readbacks']['After read']),4)
                    self.assertEqual(commands.count(('bpm01.PROC',9)),1)
                    self.assertFalse(r['same_shot_verified'])
                else:
                    with self.assertRaisesRegex(RuntimeError,'crate3'):
                        ctl.acquire(snapshot,allow_waveform_fallback=True,start_turn=369350)
                self.assertEqual(commands.count(('snap',1)),int(failure!='before'))
                self.assertEqual(commands.count(('bpm:crate1.MODE','One-shot')),3)
                self.assertEqual(state['bpm:crate1.MODE'],'Repetitive 3 Hz')
                self.assertEqual(state['bpm:crate1.TURN'],1)
                self.assertEqual(state['shot'],0)
