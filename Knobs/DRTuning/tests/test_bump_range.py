"""Measured range search: shifted full width, half-width fallback, and hard failures."""
import copy
import threading
import unittest
from unittest.mock import patch
import numpy as np

from Knobs.DRCorrection.core import Cancelled
from Knobs.DRTuning.coupling import BumpOptions,CouplingService,BumpRangeUnavailable
from Knobs.DRTuning.tests.test_bump_dispersion import BumpFixture


class AdaptiveBumpRangeTests(unittest.TestCase):
    def setUp(self):
        self.b=BumpFixture();self.cancel=threading.Event();self.s=CouplingService(self.b,self.cancel)
        self.opt=BumpOptions(settle_s=0.)
        self.g=self.s.calibrate(self.b.geometry(),self.opt)
        self.baseline=self.b.snapshot();self.b.commands=[]

    def current_window(self,low,high):
        # The linear fixture has eight independent local/orbit constraints.
        # Bound each current so its calibrated knob can reach this interval.
        k=np.asarray(self.g['knob_A_per_mm']);ends=np.array([low*k,high*k])
        self.g['limits']=[ends.min(axis=0)-1.e-8,ends.max(axis=0)+1.e-8]

    def test_coarse_points_read_xsr_before_the_next_bump_move(self):
        trace=[]
        def observed(event):
            if event['kind']=='orbit' and event['closed']:
                trace.append(('closed',round(event['amplitude_mm'],5)))
            if event['kind']=='point':
                trace.append(('xsr',round(event['point']['requested_amplitude_mm'],5)))
        result=self.s.scan(self.g,self.opt,event=observed)
        expected=[(kind,round(point['requested_amplitude_mm'],5))
                  for point in result['points'] for kind in ('closed','xsr')]
        self.assertEqual(trace,expected)

    def test_shifted_full_width_respects_currents_and_fits_beyond_original_half_range(self):
        self.current_window(-.25,.65);self.b.minimum=.5;events=[]
        result=self.s.scan(self.g,self.opt,event=events.append)
        np.testing.assert_allclose(result['scan_range']['bounds_mm'],[-.2,.6])
        self.assertEqual(result['scan_range']['width_mm'],.8)
        self.assertTrue(result['scan_range']['shifted']);self.assertFalse(result['scan_range']['fallback'])
        self.assertAlmostEqual(result['final_amplitude_mm'],.5,places=5)
        np.testing.assert_allclose(result['refinement_mm'],[.65],atol=1.e-6)
        self.assertEqual(sum(e['kind']=='sample' for e in events),70)
        self.assertTrue(any(e['kind']=='range' for e in events))
        lo,hi=np.asarray(self.g['limits'])
        for _,names,values in self.b.commands:
            indices=[self.g['actuators'].index(n) for n in names]
            self.assertTrue(np.all(np.asarray(values)>=lo[indices]-1.e-9))
            self.assertTrue(np.all(np.asarray(values)<=hi[indices]+1.e-9))
        self.s.reset(result);self.assertEqual(self.b.snapshot(),self.baseline)

    def test_expansion_hits_current_limit_and_verifies_best_measured_command(self):
        self.current_window(-.41,.65)
        self.b.minimum=.9
        result=self.s.scan(self.g,self.opt)
        self.assertEqual(result['optimum_source'],'measured')
        self.assertAlmostEqual(result['final_amplitude_mm'],.65)
        self.assertAlmostEqual(self.b.vector()[8],.65)
        self.assertTrue(result['applied'])
        self.assertEqual(result['final']['phase'],'final verification')
        self.assertEqual(result['final']['xsr']['count'],10)
        self.assertTrue(result['edge_rejections'])
        self.assertTrue(all(p['requested_amplitude_mm']<=.65+1.e-9 for p in result['points']))

    def test_cod_limited_range_falls_back_to_total_width_point_four(self):
        close=self.s.close_at
        def limited(*args):
            observed=close(*args)
            if abs(args[4])>.200001:raise BumpRangeUnavailable('Measured COD cannot close at this amplitude')
            return observed
        with patch.object(self.s,'close_at',side_effect=limited):result=self.s.scan(self.g,self.opt)
        np.testing.assert_allclose(result['scan_range']['bounds_mm'],[-.2,.2])
        self.assertEqual(result['scan_range']['width_mm'],.4)
        self.assertTrue(result['scan_range']['fallback']);self.assertFalse(result['scan_range']['shifted'])
        self.assertEqual(result['refinement_mm'],[])
        self.assertAlmostEqual(result['final_amplitude_mm'],.13,places=5)
        amplitudes=[check['amplitude_mm'] for check in result['range_checks']]
        self.assertEqual(len(amplitudes),len(set(amplitudes)))
        self.assertTrue(any(not check['success'] for check in result['range_checks']))
        self.assertLessEqual(max(abs(a) for a in amplitudes),.4)

    def test_half_width_can_also_shift(self):
        self.current_window(-.01,.41);self.b.minimum=.25
        result=self.s.scan(self.g,self.opt)
        np.testing.assert_allclose(result['scan_range']['bounds_mm'],[0.,.4])
        self.assertTrue(result['scan_range']['fallback']);self.assertTrue(result['scan_range']['shifted'])
        self.assertAlmostEqual(result['final_amplitude_mm'],.25,places=5)

    def test_supply_aligned_window_between_center_grid_steps_keeps_full_width(self):
        self.current_window(-.35,.45);self.b.minimum=.3
        result=self.s.scan(self.g,self.opt)
        np.testing.assert_allclose(result['scan_range']['bounds_mm'],[-.35,.45],atol=1.e-6)
        self.assertFalse(result['scan_range']['fallback']);self.assertEqual(result['scan_range']['width_mm'],.8)
        self.assertAlmostEqual(result['final_amplitude_mm'],.3,places=5)

    def test_quarter_width_can_scan_and_apply(self):
        self.current_window(-.15,.15)
        self.b.minimum=.03
        result=self.s.scan(self.g,self.opt)
        np.testing.assert_allclose(result['scan_range']['bounds_mm'],[-.1,.1])
        self.assertTrue(result['applied'])
        self.assertAlmostEqual(result['final_amplitude_mm'],.03,places=5)

    def test_no_feasible_minimum_width_restores_and_never_reads_xsr(self):
        self.current_window(-.075,.075)
        with patch.object(self.b,'sample_xsr',side_effect=AssertionError('XSR before feasible range')):
            with self.assertRaisesRegex(BumpRangeUnavailable,'No closed scan window'):self.s.scan(self.g,self.opt)
        self.assertEqual(self.b.snapshot(),self.baseline);self.assertTrue(self.s.last_result['restored'])
        self.assertFalse(self.s.last_result['applied']);self.assertEqual(self.s.last_result['points'],[])

    def test_measurement_or_hardware_faults_stop_without_range_fallback(self):
        for exc in (TimeoutError('stale acquisition'),ValueError('Required bump BPM lost validity'),RuntimeError('readback mismatch')):
            with self.subTest(exc=str(exc)):
                with patch.object(self.s,'close_at',side_effect=exc) as close:
                    with self.assertRaises(type(exc)):self.s.scan(self.g,self.opt)
                self.assertEqual(close.call_count,1)
                self.assertEqual(len(self.s.last_result['range_attempts']),1)
                self.assertEqual(self.b.snapshot(),self.baseline)

    def test_cancel_during_range_checks_restores_before_any_xsr(self):
        def event(value):
            if value['kind']=='orbit':self.cancel.set()
        with patch.object(self.b,'sample_xsr',side_effect=AssertionError('XSR after cancellation')):
            with self.assertRaises(Cancelled):self.s.scan(self.g,self.opt,event=event)
        self.assertEqual(self.b.snapshot(),self.baseline);self.assertTrue(self.s.last_result['restored'])

    def test_changed_cod_after_preflight_still_stops_measurement(self):
        original=self.s.select_scan_range
        def drift(*args):
            selected=original(*args)
            self.b.nonlinear=1000.
            return selected
        with patch.object(self.s,'select_scan_range',side_effect=drift):
            with self.assertRaises(ValueError):self.s.scan(self.g,self.opt)
        self.assertEqual(self.b.snapshot(),self.baseline);self.assertFalse(self.s.last_result['applied'])

    def test_prepare_uses_saved_preset_without_model_preparation(self):
        candidate=copy.deepcopy(self.b.geometry())
        with patch('Knobs.DRTuning.model.ModelManager.prepare',side_effect=AssertionError('RFTrack must not run')) as model,\
             patch('Knobs.DRTuning.coupling.preset_geometry',return_value=candidate) as preset:
            geometry=self.s.prepare('SF1R.1',self.opt)
        model.assert_not_called();preset.assert_called_once()
        self.assertEqual(geometry['baseline'],self.b.snapshot());self.assertEqual(self.b.commands,[])


class BumpRangeGuiTests(unittest.TestCase):
    def test_clicking_either_plane_toggles_the_bpm_and_keeps_a_grey_marker(self):
        from matplotlib.backend_bases import MouseEvent
        from PyQt6.QtWidgets import QApplication
        from Knobs.DRTuning.gui import TuningSession
        app=QApplication.instance() or QApplication([])
        backend=BumpFixture();window=TuningSession(backend)
        try:
            panel=window.coupling_panel
            panel.geometry=backend.geometry()
            panel.last_orbit=dict(amplitude_mm=.1,outside_max_mm=.02,outside_rms_mm=.01,
                                  outside=np.linspace(-.02,.02,12))
            panel.redraw()
            def click(plane):
                canvas=panel.plot.canvas;canvas.draw()
                line,names=next((line,names) for line,names in panel.orbit_markers
                                if 'B2' in names and (line.get_label()==plane or line.get_color()=='0.78'))
                x,y=line.axes.transData.transform(line.get_xydata()[list(names).index('B2')])
                canvas.callbacks.process('button_press_event',MouseEvent('button_press_event',canvas,x,y,button=1))
            click('Outside ΔY')
            self.assertEqual(panel.service.ignored_outside_bpms,{'B2'})
            panel.last_orbit['outside'][[0,6]]=np.nan
            panel.redraw()
            self.assertEqual(sum('B2' in names and line.get_color()=='0.78' for line,names in panel.orbit_markers),2)
            click('Outside ΔX')
            self.assertFalse(panel.service.ignored_outside_bpms)
        finally:window.close();app.processEvents()

    def test_bump_calibrates_directly_without_selection_or_tune_controls(self):
        from PyQt6.QtWidgets import QApplication,QPushButton
        from Knobs.DRTuning.gui import TuningSession
        from Knobs.DRTuning.tests.test_bump_dispersion import DispersionFixture
        app=QApplication.instance() or QApplication([]);window=TuningSession(DispersionFixture())
        try:
            panel=window.coupling_panel;shared=window.panels['dispersion'].options
            shared.model_match_tunes=True;shared.fixed_actuators=('unmapped',)
            self.assertFalse(hasattr(panel,'match_tunes'));self.assertFalse(hasattr(panel,'select_button'))
            self.assertFalse(any('Select BPMs' in b.text() for b in panel.findChildren(QPushButton)))
            self.assertTrue(panel.calibrate_button.isEnabled())
            with patch.object(window,'start') as start,patch.object(panel.service,'calibrate_target') as calibrate:
                panel.calibrate();start.call_args.args[0](lambda *_:None)
                options=calibrate.call_args.args[2]
                self.assertFalse(options.model_match_tunes)
                self.assertEqual(options.fixed_actuators,('unmapped',));self.assertTrue(shared.model_match_tunes)
                result=dict(target='SD1R.1',actuators=[f'ZV{i}' for i in range(8)],
                            centers=np.arange(8.)/10,knob_A_per_mm=np.arange(8.)/100)
                # Exercise the actual completion callback: it passes zip rows
                # to the table after calibration has already finished.
                start.call_args.args[1](result)
                self.assertIs(panel.calibration,result)
                self.assertTrue(panel.scan_button.isEnabled())
                self.assertEqual(panel.table.rowCount(),8)
                self.assertEqual(panel.table.item(7,0).text(),'ZV7')
                self.assertEqual(panel.table.item(7,2).text(),'0.07')
        finally:window.close();app.processEvents()

    def test_full_width_control_and_selected_range_are_explicit(self):
        from PyQt6.QtWidgets import QApplication
        from Knobs.DRTuning.gui import TuningSession
        from Knobs.DRTuning.tests.test_bump_dispersion import DispersionFixture
        app=QApplication.instance() or QApplication([]);window=TuningSession(DispersionFixture())
        try:
            panel=window.coupling_panel
            self.assertEqual(panel.amplitude.value(),.8);self.assertEqual(panel.options().amplitude_mm,.4)
            self.assertEqual(panel.step.value(),2.)
            self.assertEqual(panel.options().outside_max_mm,.030)
            self.assertEqual(panel.options().outside_rms_mm,.020)
            panel.on_update(dict(kind='range',scan_range=dict(bounds_mm=[-.2,.6],width_mm=.8,fallback=False)))
            self.assertIn('-0.200 to +0.600',panel.range_status.text())
            panel.on_update(dict(kind='range',scan_range=dict(bounds_mm=[-.2,.2],width_mm=.4,fallback=True)))
            self.assertIn('width 0.400',panel.range_status.text());self.assertIn('reduced',panel.range_status.text())
        finally:window.close();app.processEvents()
