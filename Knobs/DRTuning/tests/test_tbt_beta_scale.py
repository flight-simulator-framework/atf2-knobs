import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import numpy as np
from PyQt6.QtWidgets import QApplication

from Knobs.DRTuning.gui import TuningSession
from Knobs.DRTuning.qmod_reference import PRESETS
from Knobs.DRTuning.tbt_beta_scale import TRANSPORT, calibrate_tbt, load_qm_reference, phase_reference
from Knobs.DRTuning.tests.test_tuning import QuadFixture


class BetaScaleTests(unittest.TestCase):
    def setUp(self):
        self.directory=TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path=Path(self.directory.name)/'qm.json'
        optics=json.loads(TRANSPORT.read_text())
        records={n:dict(name=n,schema='dr-qmod-1',fit=dict(beta_m=[])) for n in PRESETS}
        bpms=['MB63R','MB64R','MB65R','MB66R','MB67R','MB68R','MB72R']
        self.wave=dict(names=['dr:'+n for n in bpms],turns=list(range(1,257)),
                       tmit=np.ones((256,7)),valid=np.ones((256,7),bool),position_unit='mm')
        self.expected={}
        for axis,(beta,alpha,q) in zip(('x','y'),[(3.,.2,.23),(5.,-.3,.37)]):
            plane=optics['planes'][axis]
            twiss=np.array([beta,alpha,(1+alpha**2)/beta])
            for row in plane['bpms']:
                if row['name'] in records:records[row['name']]['fit']['beta_m'].append(row['beta_transport']@twiss)
            targets={r['name']:np.array([r['r11']**2,-2*r['r11']*r['r12_m'],r['r12_m']**2])@twiss
                     for r in plane['monitors']}
            self.expected[axis]=np.array([targets[n] for n in bpms])
            self.wave[axis]=np.sqrt(self.expected[axis]/4)*np.cos(
                2*np.pi*q*np.arange(256)[:,None]+np.arange(7)[None,:]*.2)
        self.path.write_text(json.dumps(list(records.values())))
        self.wave['valid'][:,1]=False

    def test_open_qm_in_tbt_before_waveform_and_save(self):
        app=QApplication.instance() or QApplication([])
        window=TuningSession(QuadFixture())
        try:
            panel=window.tbt
            with patch('PyQt6.QtWidgets.QFileDialog.getOpenFileName',return_value=(str(self.path),'')):
                panel.open_qm_reference()
            self.assertEqual(panel.scale_mode.currentData(),'qm')
            panel.received(self.wave)
            self.assertEqual(panel.graph.currentText(),'Beta')
            for axis in ('x','y'):
                plane=panel.estimate['planes'][axis]
                info=plane['amplitude_calibration']
                self.assertAlmostEqual(info['scale_m_per_mm2'],4.,places=4)
                self.assertLess(info['std_m_per_mm2'],1.e-4)
                refs=[r['bpm'] for r in info['references']]
                self.assertNotIn('dr:MB64R',refs);self.assertNotIn('dr:MB72R',refs)
                self.assertGreaterEqual(len(refs),2)
                self.assertTrue(np.isnan(plane['beta_m'][1]))
                np.testing.assert_allclose(plane['beta_m'][-1],self.expected[axis][-1],rtol=1.e-5)
            self.assertEqual(panel.plot.figure.axes[0].get_ylabel(),'Beta [m]')
            self.assertGreater(panel.scale_table.rowCount(),3)
            panel.save(self.directory.name)
            saved=json.loads(next(Path(self.directory.name).glob('tbt_*.json')).read_text())['estimate']
            self.assertEqual(saved['scale_reference']['file'],str(self.path))
            self.assertIn('references',saved['planes']['y']['amplitude_calibration'])
            panel.scale_mode.setCurrentIndex(panel.scale_mode.findData('phase'))
            self.assertEqual(panel.estimate['scale_reference']['method'],'Three-BPM phase')
            panel.scale_mode.setCurrentIndex(0)
            self.assertIsNone(panel.estimate['planes']['y']['beta_m'])
        finally:window.close();app.processEvents()

    def test_phase_scale_units_and_missing_plane(self):
        phi=np.array([0.,.4,.8,1.2])
        names=['dr:MB%dR'%i for i in range(1,5)]
        beta=np.array([2.,4.,8.,3.])
        data=dict(names=names,planes=dict(x=dict(valid=False),y=dict(valid=True,
                  valid_bpms=[True]*4,phase_rad=phi,amplitude_mm=np.sqrt(beta/6))))
        rows=[]
        for i in (0,1):
            angles=phi[i+1:i+3]-phi[i]
            ratio=(1/np.tan(angles[0])-1/np.tan(angles[1]))/beta[i]
            rows.append(dict(names=[n[3:] for n in names[i:i+3]],m11_m12=[ratio,0.],phase_sign=1))
        model=dict(schema='dr-phase-optics-1',source='test transport',planes={'y':rows+[rows[0]]})
        ref=phase_reference(data,model)
        calibrate_tbt(data,ref)
        fit=data['planes']['y']['amplitude_calibration']
        self.assertAlmostEqual(fit['scale_m_per_mm2'],6.)
        self.assertEqual(len(fit['references']),2)
        np.testing.assert_allclose(data['planes']['y']['beta_m'],beta)
        self.assertIsNone(data['planes']['x']['beta_m'])
        data['planes']['y']['valid_bpms'][1]=False
        calibrate_tbt(data,ref)
        self.assertIsNone(data['planes']['y']['beta_m'])
        self.assertIn('at least two',data['planes']['y']['amplitude_calibration']['reason'])

    def test_phase_mode_without_qm_file(self):
        app=QApplication.instance() or QApplication([])
        window=TuningSession(QuadFixture())
        try:
            panel=window.tbt
            # The waveform advances by 0.2 rad per BPM; MB64R has no signal.
            rows=[]
            for i in (2,3):
                delta_cot=1/np.tan(.2)-1/np.tan(.4)
                rows.append(dict(names=self.wave['names'][i:i+3],
                                 m11_m12=[delta_cot/self.expected['y'][i],0.],phase_sign=1))
            panel.phase_model=dict(schema='dr-phase-optics-1',source='Synthetic optics',planes={'y':rows})
            panel.received(self.wave)
            panel.scale_mode.setCurrentIndex(panel.scale_mode.findData('phase'))
            self.assertIsNone(panel.qm_reference)
            self.assertIsNone(panel.estimate['planes']['x']['beta_m'])
            np.testing.assert_allclose(panel.estimate['planes']['y']['beta_m'][-1],
                                       self.expected['y'][-1],rtol=1.e-5)
            self.assertEqual(panel.scale_table.rowCount(),2)
        finally:window.close();app.processEvents()

    def test_sr_sizes_alone_cannot_calibrate_bpm_waveform(self):
        self.path.write_text(json.dumps({'y':{'monitors':[dict(name='SR',beta_m=5.)]}}))
        with self.assertRaisesRegex(ValueError,'three'):load_qm_reference(self.path)

    def test_weak_waveform_explains_empty_comparison_in_plot(self):
        from Knobs.DRCorrection.tbt import analyze_tbt
        from Knobs.DRTuning.tbt_beta_scale import compare_tbt_beta, plot_tbt_comparison
        from matplotlib.figure import Figure
        self.wave['bpm_noise_rms_mm']=100.
        estimate=analyze_tbt(self.wave)
        model=dict(schema='dr-phase-optics-1',source='test',planes={})
        estimate['beta_comparison']=compare_tbt_beta(estimate,load_qm_reference(self.path),model)
        figure=Figure()
        plot_tbt_comparison(figure,estimate)
        for axis in figure.axes:
            self.assertFalse(axis.lines)
            self.assertIn('0/6 BPMs pass amplitude/noise > 5.',axis.texts[0].get_text())
            self.assertIn('fitted tune',axis.texts[0].get_text())

    def test_compare_two_scales_one_waveform_and_export(self):
        from Knobs.DRCorrection.tbt import analyze_tbt
        app=QApplication.instance() or QApplication([])
        window=TuningSession(QuadFixture())
        try:
            panel=window.tbt
            window.beta_plot_directory=Path(self.directory.name)/'tempfiles'
            planes={}
            factors={'x':1.2,'y':.8}
            for axis,factor in factors.items():
                rows=[]
                for i in (2,3):
                    ratio=(1/np.tan(.2)-1/np.tan(.4))/(factor*self.expected[axis][i])
                    rows.append(dict(names=self.wave['names'][i:i+3],m11_m12=[ratio,0.],phase_sign=1))
                planes[axis]=rows
            panel.phase_model=dict(schema='dr-phase-optics-1',source='Synthetic comparison',planes=planes)
            panel.scale_mode.setCurrentIndex(panel.scale_mode.findData('compare'))
            panel.received(self.wave)
            self.assertFalse(window.beta_plot_directory.exists())
            with patch('PyQt6.QtWidgets.QFileDialog.getOpenFileName',return_value=(str(self.path),'')), \
                 patch('Knobs.DRCorrection.tbt.analyze_tbt',wraps=analyze_tbt) as analyze:
                panel.open_qm_reference()
                analyze.assert_called_once()
            self.assertEqual(panel.scale_mode.currentData(),'compare')
            comparison=panel.estimate['beta_comparison']
            self.assertEqual(panel.comparison_table.rowCount(),len(self.wave['names']))
            for j,(axis,factor) in enumerate(factors.items()):
                delta=comparison['differences'][axis]
                self.assertTrue(np.isnan(delta['delta_m'][1]))
                self.assertEqual(panel.comparison_table.item(1,3+4*j).text(),'—')
                self.assertAlmostEqual(delta['delta_m'][-1],(factor-1)*self.expected[axis][-1],places=5)
                self.assertAlmostEqual(delta['percent_of_qm'][-1],100*(factor-1),places=4)
                self.assertEqual(len(panel.plot.figure.axes[j].lines),2)
            png,=window.beta_plot_directory.iterdir()
            self.assertTrue(png.name.startswith('tbt_beta_comparison_'))
            self.assertTrue(png.read_bytes().startswith(b'\x89PNG'))
            panel.graph.setCurrentIndex(0);panel.graph.setCurrentIndex(2)
            self.assertEqual(list(window.beta_plot_directory.iterdir()),[png])
            panel.save(self.directory.name)
            saved=json.loads(next(Path(self.directory.name).glob('tbt_*.json')).read_text())
            self.assertIsNone(saved['estimate']['beta_comparison']['differences']['x']['delta_m'][1])
            panel.phase_model['planes']={}
            panel.analyze()
            self.assertEqual(list(window.beta_plot_directory.iterdir()),[png])
            self.assertIn('at least two',panel.note.text())
            self.assertEqual(panel.comparison_table.item(2,3).text(),'—')
        finally:window.close();app.processEvents()
