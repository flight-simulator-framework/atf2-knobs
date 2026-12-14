"""Offline grouped direction tests, SVD noise filtering and vertical defaults."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication
from Knobs.DRCorrection.backends import DemoBackend
from Knobs.DRCorrection.core import Cancelled, CorrectionService, Options, serial
from Knobs.DRTuning.zv_checkpoint import open_zv_checkpoint
from Knobs.DRTuning.zv_direction import verify_direction
from Knobs.DRTuning.zv_quality import attach_noise, initial_widths
from Knobs.DRTuning.zv_rf_scan import measure_all_zvs


def quiet(*args):
    pass


class DirectionTests(unittest.TestCase):
    def setUp(self):
        self.b=DemoBackend()
        self.s=CorrectionService(self.b)
        self.opt=Options(bpm_samples=10,frequency_change_khz=2.,selection_method='all',
                         adaptive_probe=True,preserve_vertical_dispersion_orbit=True,
                         dispersion_target_snr=10.,zv_mode_min_snr=5.,
                         dispersion_weight=1.,orbit_weight=.05)
        self.data=measure_all_zvs(self.s,self.opt,quiet)
        self.before=self.b.snapshot()

    def test_gain_with_changed_optics_and_explicit_apply(self):
        b=self.b
        b.dispr*=2
        count=b.acquisitions
        with patch.object(b,'set_frequency',wraps=b.set_frequency) as rf:
            result=verify_direction(self.s,self.data,quiet)
            self.assertEqual([c.args[0] for c in rf.call_args_list],[-1000.,1000.,0.])
        t=result['direction_check']
        self.assertEqual(b.acquisitions-count,120)
        self.assertEqual(b.snapshot(),self.before)
        self.assertFalse(self.s.undo)
        self.assertAlmostEqual(t['cosine'],1.)
        arc,cod=self.data['fit_bpm_regions']
        change=(self.data['predicted']-self.data['measured'])
        dy=2*change[0,arc]
        dc=self.opt.orbit_weight*change[1,cod]
        expected=-(self.data['measured'][0,arc]@dy)/(dy@dy+dc@dc)
        self.assertAlmostEqual(t['gain'],expected,places=9)
        self.assertLess(t['predicted_rms_mm'],t['before_rms_mm'])
        json.dumps(serial(result),allow_nan=False)
        with patch.object(self.s.cancel,'wait',return_value=False):
            self.s.apply(result)
        np.testing.assert_allclose(result['after'],result['predicted'],atol=1.e-10)
        self.assertNotIn('direction_check',self.s.recalculate(result,self.opt))
        self.s.reset()
        self.assertEqual(b.snapshot(),self.before)

    def test_linear_drift_and_bpm_retry(self):
        original=self.b.orbit
        count=0
        def drifting():
            nonlocal count
            f=original()
            # Linear drift, plus an independent RF-dependent offset in slope.
            f['y']+=(1+self.b.offset/2000.)*.001*(count//10)
            count+=1
            return f
        with patch.object(self.b,'orbit',side_effect=drifting),patch('Knobs.DRTuning.zv_direction.time') as clock:
            clock.monotonic.side_effect=range(24)
            t=verify_direction(self.s,self.data,quiet)['direction_check']
        self.assertGreater(t['return_drift_rms_mm'],1.)
        self.assertLess(t['mismatch_rms_mm'],1.e-8)
        count=0
        def transient():
            nonlocal count
            f=original()
            if self.b.offset<0 and count<10:
                f['valid'][:]=False
                count+=1
            return f
        with patch.object(self.b,'orbit',side_effect=transient),patch.object(self.s.cancel,'wait',return_value=False) as wait:
            t=verify_direction(self.s,self.data,quiet)['direction_check']
        wait.assert_called_once_with(3.)
        self.assertIn('retry_of',t['blocks'][1][0])
        self.assertEqual(self.b.snapshot(),self.before)

    def test_changed_mask_during_probe_restores(self):
        excluded=()
        self.s.dispersion_exclusions=lambda:excluded
        def update(percent,message):
            nonlocal excluded
            if 'direction' in message:
                excluded=(self.b.bpm_names[0],)
        with self.assertRaisesRegex(ValueError,'selection changed'):
            verify_direction(self.s,self.data,update)
        self.assertEqual(self.b.snapshot(),self.before)

    def test_wrong_direction_and_noise_do_not_propose_a_set(self):
        self.b.dispr*=-1
        result=verify_direction(self.s,self.data,quiet)
        self.assertIn('No predicted improvement',result['direction_check']['reason'])
        self.assertFalse(result['delta'].any())
        self.b.dispr[:]=0
        result=verify_direction(self.s,self.data,quiet)
        self.assertIn('S/N too low',result['direction_check']['reason'])
        self.assertFalse(result['delta'].any())
        self.assertEqual(self.b.snapshot(),self.before)

    def test_restore_after_cancel_and_partial_write(self):
        def cancel(percent,message):
            if self.b.offset<0 and 'direction' in message:self.s.cancel.set()
        with self.assertRaises(Cancelled):
            verify_direction(self.s,self.data,cancel)
        self.assertEqual(self.b.snapshot(),self.before)
        self.s.cancel.clear()
        write=self.b.write
        def partial(kind,names,values):
            if self.b.offset>0 and np.any(values):
                write(kind,names[:1],values[:1])
                raise RuntimeError('partial write')
            write(kind,names,values)
        with patch.object(self.b,'write',side_effect=partial),self.assertRaisesRegex(RuntimeError,'partial write'):
            verify_direction(self.s,self.data,quiet)
        self.assertEqual(self.b.snapshot(),self.before)

    def test_stale_and_margin(self):
        self.b.currents[self.b.vcorrectors[0]]=.1
        with self.assertRaisesRegex(ValueError,'Settings changed'),patch.object(self.b,'write',side_effect=AssertionError):
            verify_direction(self.s,self.data,quiet)
        self.b.currents[self.b.vcorrectors[0]]=0.
        margin=max(abs(self.data['delta']))*.4
        def limits(kind,names=None):
            return (-margin,margin) if names is None else (np.full(len(names),-margin),np.full(len(names),margin))
        with patch.object(self.b,'limits',side_effect=limits):
            result=verify_direction(self.s,self.data,quiet)
        self.assertAlmostEqual(result['direction_check']['probe_scale'],.4)
        self.assertLessEqual(max(abs(result['delta'])),margin+1.e-12)
        self.assertEqual(self.b.snapshot(),self.before)

    def test_recover_noise_from_old_frames_and_refit_on_mask(self):
        data=json.loads(json.dumps(serial(self.data)))
        expected=data.pop('zv_response_sem')
        attach_noise(data,self.b)
        np.testing.assert_allclose(data['zv_response_sem'],expected)
        data['zv_response_sem'][0,:]=1.e4
        filtered=self.s.recalculate(data,self.opt)
        self.assertEqual(filtered['rank'],0)
        self.assertFalse(filtered['delta'].any())
        self.opt.excluded_bpms=(self.b.bpm_names[0],)
        recovered=self.s.recalculate(filtered,self.opt)
        self.assertGreater(recovered['rank'],0)
        self.assertEqual(recovered['rank'],sum(m['used'] for m in recovered['zv_modes']))

    def test_seed_widths_in_grouped_acquisition(self):
        rows=self.data['probe_history']
        rows[0].update(amplitude=.1,quality={'snr':5.})
        rows[1].update(amplitude=.22,quality={'snr':11.})
        rows[2].update(amplitude=.4,quality={'snr':5.})
        rows[3]['used_for_response']=False
        seeds=initial_widths(self.data,self.opt)
        with tempfile.TemporaryDirectory() as root:
            with open_zv_checkpoint(Path(root)/'test.sqlite',dict(initial_widths=seeds)) as db:
                data=measure_all_zvs(self.s,self.opt,quiet,checkpoint=db)
        np.testing.assert_allclose([r['amplitude'] for r in data['probe_history'][:4]],[.26,.22,.5,.05])


class DirectionGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def test_vertical_mask_history_check_apply_and_reload(self):
        from Knobs.DRTuning.gui import TuningSession
        root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        settings=QSettings(str(root/'prefs.ini'),QSettings.Format.IniFormat)
        w=TuningSession(DemoBackend(),settings)
        self.addCleanup(w.close)
        panel=w.panels['dispersion']
        panel.data_directory=lambda:str(root)
        panel.tempfiles_directory=root/'plots'
        self.assertEqual(panel.options.dispersion_target_snr,10)
        self.assertEqual(set(panel.calculation_options().excluded_bpms),{'dr:MB81R','dr:MB38R'})
        self.assertEqual(set(w.qm_dispersion.options().excluded_bpms),{'dr:MB81R','dr:MB38R'})
        panel.plot.bpm_clicked.emit('dr:MB81R')
        self.assertEqual(set(w.qm_dispersion.options().excluded_bpms),{'dr:MB38R'})
        w.save_bpm_selection()
        def run(action,finished,**kwargs):finished(action(quiet))
        with patch.object(w,'start',side_effect=run),patch.object(w.service.cancel,'wait',return_value=False):
            panel.full_measure_button.click()
            self.assertTrue(panel.direction_button.isEnabled())
            self.assertGreater(panel.mode_table.rowCount(),0)
            panel.direction_button.click()
            self.assertTrue(panel.apply_button.isEnabled())
            self.assertFalse(panel.direction_button.isEnabled())
            self.assertIn('Test S/N',panel.proposal_summary.text())
            panel.apply_button.click()
            self.assertTrue(panel.data['applied'])
            self.assertEqual(len(list(root.glob('zv_direction_*.json'))),2)
            self.assertFalse(panel.apply_button.isEnabled())
            panel.recalculate_button.click()
            self.assertNotIn('direction_check',panel.data)
        w.close()
        reopened=TuningSession(DemoBackend(),settings)
        self.addCleanup(reopened.close)
        self.assertEqual(set(reopened.panels['dispersion'].options.excluded_bpms),{'dr:MB38R'})
