"""Adaptive XSR decisions on measured positions and resumed scans."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

from Knobs.DRTuning.bump_fit import historical_sem_floor, next_xsr_point
from Knobs.DRTuning.coupling import BumpOptions, CouplingService
from Knobs.DRTuning.tests.test_bump_dispersion import BumpFixture


class AdaptiveXSRTests(unittest.TestCase):
    def setUp(self):
        self.b=BumpFixture()
        self.s=CouplingService(self.b,threading.Event())
        self.opt=BumpOptions(settle_s=0.)
        self.g=self.s.calibrate(self.b.geometry(),self.opt)

    def test_interior_valley_goes_directly_to_center_across_uncertainties(self):
        read=self.b.sample_xsr
        for sem in (.01,.13,.17):
            with self.subTest(sem=sem):
                def sample(*args,**kwargs):
                    return dict(read(*args,**kwargs),sem=sem)
                with patch.object(self.b,'sample_xsr',side_effect=sample):
                    result=self.s.scan(self.g,self.opt)
                self.assertEqual([p['phase'] for p in result['points']],['coarse']*5+['final verification'])
                self.assertEqual(result['final']['xsr']['count'],10)
                self.assertEqual(result['points'][-1]['phase'],'final verification')
                self.assertAlmostEqual(result['final_amplitude_mm'],.13,places=5)
                self.s.reset(result)

    def test_shallow_five_point_valleys_verify_at_baseline_or_fitted_current(self):
        self.s.xsr_history_floor_um=.080709
        read=self.b.sample_xsr
        for minimum,keep in ((-.0024,True),(-.052,False)):
            with self.subTest(minimum=minimum):
                def shallow(*args,**kwargs):
                    data=read(*args,**kwargs)
                    return dict(data,mean=np.sqrt(49+12*(self.b.vector()[8]-minimum)**2),sem=.007)
                with patch.object(self.b,'sample_xsr',side_effect=shallow):
                    result=self.s.scan(self.g,self.opt)
                self.assertEqual(len(result['points']),6)
                self.assertAlmostEqual(result['fits'][-1]['best_mm'],minimum)
                self.assertAlmostEqual(result['sem_floor_um'],.0080709)
                self.assertEqual(result['kept_baseline'],keep)
                self.assertEqual(result['applied'],not keep)
                self.assertNotIn('skip_reason',result)
                self.assertAlmostEqual(result['final_amplitude_mm'],0 if keep else minimum)
                self.assertEqual(result['final']['xsr']['count'],10)
                if keep:np.testing.assert_array_equal(result['final_currents_A'],self.g['centers'])
                self.s.reset(result)

    def test_plot_replaces_fit_curve_and_minimum_marker_and_keeps_points(self):
        from matplotlib.figure import Figure
        from Knobs.DRTuning.correction_gui import CouplingPanel
        points=[dict(amplitude_mm=x,xsr=dict(mean=7+x*x,sem=.01)) for x in [-.4,-.2,0,.2,.4]]
        grid=np.linspace(-.4,.4,101)
        fits=[dict(best_mm=b,bracketed=True,amplitude_mm=grid,size_um=7+(grid-b)**2) for b in (.1,.02)]
        ax=Figure().subplots()
        CouplingPanel.draw_xsr(ax,'SD1R.16',points,fits,[])
        curves=[line for line in ax.lines if line.get_label().startswith('Fit')]
        self.assertEqual(len(curves),1)
        np.testing.assert_allclose(curves[0].get_ydata(),fits[-1]['size_um'])
        markers=[line for line in ax.lines if len(line.get_xdata())==2]
        self.assertEqual(len(markers),1)
        np.testing.assert_allclose(markers[0].get_xdata(),fits[-1]['best_mm'])
        self.assertEqual(len(ax.containers),len(points))

    def test_both_edges_extend_by_point_two_and_verify_fitted_minimum(self):
        for minimum in (-.46,.46):
            self.b.minimum=minimum
            result=self.s.scan(self.g,self.opt)
            np.testing.assert_allclose(result['xsr_bounds_mm'],[-.6,.4] if minimum<0 else [-.4,.6])
            np.testing.assert_allclose(result['refinement_mm'],[np.sign(minimum)*.6],atol=1e-6)
            self.assertAlmostEqual(result['final_amplitude_mm'],minimum,places=5)
            self.assertTrue(all(p['orbit']['closed'] for p in result['points']))
            self.s.reset(result)

    def test_restarts_at_failed_expansion_without_repeating_coarse_points(self):
        self.b.minimum=.46
        read=self.b.sample_xsr
        calls=[]
        def failed_once(*args,**kwargs):
            calls.append(self.b.vector()[8])
            if len(calls)==6:raise TimeoutError('XSR update')
            return read(*args,**kwargs)
        with patch.object(self.b,'sample_xsr',side_effect=failed_once):
            with self.assertRaises(TimeoutError):self.s.scan(self.g,self.opt)
            saved=self.s.last_result
            result=self.s.scan(self.g,self.opt,resume=saved)
        np.testing.assert_allclose(calls,[-.4,-.2,0,.2,.4,.6,.6,.46],atol=1e-6)
        self.assertTrue(result['applied'])

    def test_flat_scan_skips_after_five_and_restores_verified_currents(self):
        original=self.b.snapshot()
        read=self.b.sample_xsr
        def flat(*args,**kwargs):
            self.b.minimum=self.b.vector()[8]
            return read(*args,**kwargs)
        with patch.object(self.b,'sample_xsr',side_effect=flat):
            result=self.s.scan(self.g,self.opt)
        self.assertIn('Flat XSR',result['skip_reason'])
        self.assertTrue(result['restored']);self.assertFalse(result['applied'])
        self.assertEqual(len(result['points']),5)
        self.assertEqual(self.b.snapshot(),original)

    def test_prior_noise_floor_rejects_other_machines(self):
        with tempfile.TemporaryDirectory() as root:
            folder=Path(root)
            for index,machine in enumerate(['demo']*3+['plant']):
                data=dict(schema='dr-bump-xsr-history-1',machine=machine,median_sem_um=.01,
                          verification_error_um=.22 if machine=='demo' else 7.)
                (folder/f'bump_SD1R.1_20261125_120000_{index}.xsr.json').write_text(json.dumps(data))
            self.assertAlmostEqual(historical_sem_floor(folder,'demo'),1.4826*.22/np.sqrt(2))
            self.assertEqual(historical_sem_floor(folder,'unknown'),0.)

    def test_edge_needs_a_measured_downturn_to_extend(self):
        for concave_fit,sizes,expected in (
                (False,[15,12,10,11,14],None),
                (False,[15,12,10,9,9],None),
                (False,[15,12,10,9,8],(.6,'edge')),
                (True,[15,12,10,11,14],(0.,'measured optimum'))):
            with self.subTest(sizes=sizes,concave_fit=concave_fit):
                points=[dict(amplitude_mm=x,requested_amplitude_mm=x,xsr=dict(mean=y))
                        for x,y in zip(np.linspace(-.4,.4,5),sizes)]
                decision=next_xsr_point(dict(flat=False,bracketed=not concave_fit),points,[])
                if expected is None:self.assertIsNone(decision)
                else:
                    self.assertAlmostEqual(decision[0],expected[0])
                    self.assertEqual(decision[1],expected[1])

    def test_failed_center_verification_restores_starting_currents(self):
        original=self.b.snapshot()
        read=self.b.sample_xsr
        def size(*args,**kwargs):
            result=read(*args,**kwargs)
            if len(self.s.last_result['points'])==5:result['mean']+=10.
            return result
        with patch.object(self.b,'sample_xsr',side_effect=size) as samples:
            with self.assertRaisesRegex(ValueError,'Verified optimum is worse'):
                self.s.scan(self.g,self.opt)
        self.assertEqual(samples.call_count,6)
        self.assertEqual(self.b.snapshot(),original)

    def test_width_limited_result_is_saved_and_advances_queue(self):
        from PyQt6.QtWidgets import QApplication
        from Knobs.DRTuning.gui import TuningSession
        self.b.minimum=1.3
        limits=np.abs(self.g['knob_A_per_mm'])*1.01
        self.g['limits']=[-limits,limits]
        result=self.s.scan(self.g,self.opt)
        app=QApplication.instance() or QApplication([])
        window=TuningSession(self.b)
        try:
            with tempfile.TemporaryDirectory() as root:
                panel=window.coupling_panel
                panel.tempfiles_directory=Path(root)/'tempfiles'
                panel.run_data_directory=Path(root)/'data'
                panel.running_queue=True
                panel.queue=[self.g['target'],'SD1R.2']
                with patch.object(panel,'after_worker') as after:
                    panel.finish_scan(result)
                after.assert_called_once_with(panel.next_target)
                self.assertEqual(panel.queue,['SD1R.2'])
                path,=panel.run_data_directory.glob('*/*.xsr.json')
                record=json.loads(path.read_text())
                self.assertEqual(record['optimum_source'],'measured')
                last=record['scan_decisions'][-1]
                self.assertEqual(last['action'],'measured optimum')
                self.assertIn('current / step bounds',last['right_blocker']['reason'])
                self.assertTrue(record['edge_rejections'])
                self.assertAlmostEqual(record['final_amplitude_mm'],1.)
                self.assertAlmostEqual(record['verification_error_um'],0.)
        finally:
            window.close();app.processEvents()

    def test_export_contains_replayable_points_and_supplies_next_scan_floor(self):
        from PyQt6.QtWidgets import QApplication
        from Knobs.DRTuning.gui import TuningSession
        result=self.s.scan(self.g,self.opt)
        app=QApplication.instance() or QApplication([])
        window=TuningSession(self.b)
        try:
            with tempfile.TemporaryDirectory() as root:
                panel=window.coupling_panel
                panel.tempfiles_directory=Path(root)/'tempfiles'
                panel.run_data_directory=Path(root)/'data'
                panel.finish_scan(result)
                path,=panel.run_data_directory.glob('*/*.xsr.json')
                data=json.loads(path.read_text())
                self.assertEqual(len(data['points']),6)
                self.assertEqual(len(data['fits'][0]['ci95_mm']),2)
                png,=panel.tempfiles_directory.iterdir()
                self.assertEqual(png.name,path.name.removesuffix('.xsr.json')+'.png')
                self.assertGreater(historical_sem_floor(panel.run_data_directory,self.b.identity),0.)
                self.assertGreater(historical_sem_floor(Path(root)/'empty',self.b.identity,legacy_directory=path.parent),0.)
        finally:
            window.close();app.processEvents()
